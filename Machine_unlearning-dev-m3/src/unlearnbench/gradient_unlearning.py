"""Gradient-based approximate unlearning methods for the sklearn MLP pipeline (NumPy only).

Every method:
- works on a copy of the original parameters; the input pipeline is never modified;
- touches only X[retain_idx] and X[forget_idx] (no test or audit rows are ever read);
- is deterministic given `seed` (minibatch order is drawn from numpy Generators seeded by it);
- returns (new_pipeline, info) where info records every hyperparameter, the sample
  bookkeeping per loss term, the divergence-guard outcome, a per-epoch loss trajectory
  and the wall-clock runtime.

Methods (see docs/methodology/UNLEARNING_METHODS.md):
- neggrad_plus     descent on retain CE combined with ascent on forget CE (NegGrad+).
- gradient_ascent  ascent on forget CE only; a diagnostic variant without retain repair.
- scrub            SCRUB (Kurmanji et al., NeurIPS 2023): alternating max-steps on the forget
                   set (move away from the original teacher) and min-steps on the retain set
                   (stay close to the teacher, fit the labels).

Divergence guard (all methods). Before each update the mean cross-entropy of the current
forget minibatch under the current parameters is checked. If it exceeds `max_forget_loss`
(default 10 * ln(n_classes)), or any loss, gradient or parameter becomes non-finite, then
with on_divergence="stop" training stops and the last parameters that passed the guard are
returned, with info["diverged"] = True and the reason recorded; with on_divergence="raise" a
DivergenceError is raised. Non-finite parameters are never returned. Note the guard is
evaluated on minibatches, so the returned parameters may still have a full-forget-set loss
somewhat above the cap; info["trajectory"] records full-set losses per epoch.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
from sklearn.pipeline import Pipeline

from . import mlp_numpy as mn
from .data import index_hash

BatchHook = Callable[[str, np.ndarray], None]


class DivergenceError(RuntimeError):
    """Raised by a method with on_divergence='raise' when the guard trips."""


# ---------------------------------------------------------------- helpers


def _check_indices(n: int, retain_idx, forget_idx, need_retain: bool):
    r = np.asarray(retain_idx)
    f = np.asarray(forget_idx)
    for name, idx in (("retain_idx", r), ("forget_idx", f)):
        if idx.ndim != 1 or (idx.size and not np.issubdtype(idx.dtype, np.integer)):
            raise ValueError(f"{name} must be a 1-D integer array")
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"{name} has duplicate indices")
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise ValueError(f"{name} out of range")
    if f.size == 0:
        raise ValueError("forget_idx must be non-empty")
    if need_retain and r.size == 0:
        raise ValueError("retain_idx must be non-empty")
    if np.intersect1d(r, f).size:
        raise ValueError("retain_idx and forget_idx overlap")
    return r.astype(np.int64), f.astype(np.int64)


def _check_seed(seed) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative int")
    return int(seed)


def _check_pipeline(original: Pipeline) -> None:
    mn.check_supported(original)
    scalers = [s for _, s in original.steps[:-1]]
    if any(s.__class__.__name__ != "ConstantScaler" for s in scalers):
        raise ValueError(
            "gradient unlearning requires data-independent preprocessing (ConstantScaler); "
            "a fitted StandardScaler would retain forget-set statistics"
        )


class _Stream:
    """Endless minibatches over `idx`, reshuffled every pass by a seeded Generator."""

    def __init__(self, idx: np.ndarray, batch_size: int, rng: np.random.Generator):
        self.idx, self.bs, self.rng = idx, int(batch_size), rng
        self.perm = rng.permutation(idx)
        self.pos = 0
        self.seen = 0

    def next(self) -> np.ndarray:
        if self.pos >= len(self.perm):
            self.perm = self.rng.permutation(self.idx)
            self.pos = 0
        b = self.perm[self.pos:self.pos + self.bs]
        self.pos += self.bs
        self.seen += len(b)
        return b

    def epoch(self) -> list[np.ndarray]:
        """One full pass in a fresh random order (used by SCRUB)."""
        perm = self.rng.permutation(self.idx)
        out = [perm[i:i + self.bs] for i in range(0, len(perm), self.bs)]
        self.seen += len(perm)
        return out


class _Optimizer:
    """Adam (sklearn/Kingma-Ba form with bias correction) or SGD with momentum."""

    def __init__(self, params, kind: str, lr: float, momentum: float = 0.9,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        if kind not in ("adam", "sgd"):
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        if not lr > 0:
            raise ValueError("lr must be > 0")
        self.kind, self.lr, self.mom, self.b1, self.b2, self.eps = kind, lr, momentum, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        if self.kind == "sgd":
            self.m = [self.mom * m - self.lr * g for m, g in zip(self.m, grads)]
            return [p + m for p, m in zip(params, self.m)]
        self.m = [self.b1 * m + (1 - self.b1) * g for m, g in zip(self.m, grads)]
        self.v = [self.b2 * v + (1 - self.b2) * g * g for v, g in zip(self.v, grads)]
        lr_t = self.lr * math.sqrt(1 - self.b2**self.t) / (1 - self.b1**self.t)
        return [p - lr_t * m / (np.sqrt(v) + self.eps) for p, m, v in zip(params, self.m, self.v)]


def _global_norm(grads) -> float:
    return float(math.sqrt(sum(float(np.dot(g.ravel(), g.ravel())) for g in grads)))


def _clip(grads, clip_norm):
    norm = _global_norm(grads)
    if clip_norm is not None and norm > clip_norm:
        return [g * (clip_norm / norm) for g in grads], norm, True
    return grads, norm, False


def _finite(arrs) -> bool:
    return all(np.all(np.isfinite(a)) for a in arrs)


class _Guard:
    def __init__(self, max_forget_loss: float, on_divergence: str):
        if on_divergence not in ("stop", "raise"):
            raise ValueError("on_divergence must be 'stop' or 'raise'")
        if not max_forget_loss > 0:
            raise ValueError("max_forget_loss must be > 0")
        self.cap, self.mode = float(max_forget_loss), on_divergence
        self.diverged, self.reason, self.step = False, None, None

    def trip(self, reason: str, step: int) -> None:
        self.diverged, self.reason, self.step = True, reason, step
        if self.mode == "raise":
            raise DivergenceError(f"step {step}: {reason}")

    def check_forget_loss(self, value: float, step: int) -> bool:
        if not np.isfinite(value):
            self.trip("non-finite forget loss", step)
        elif value > self.cap:
            self.trip(f"forget minibatch loss {value:.4g} > max_forget_loss {self.cap:.4g}", step)
        return not self.diverged


def _defaults(original: Pipeline, l2_alpha, max_forget_loss):
    clf = original.steps[-1][1]
    l2 = float(clf.alpha if l2_alpha is None else l2_alpha)
    cap = float(10.0 * math.log(len(clf.classes_)) if max_forget_loss is None else max_forget_loss)
    return l2, cap


def _full_ce(params, Xs, yi) -> float:
    return float(mn.per_sample_ce(params, Xs, yi).mean())


def _finish(original, params, info, guard, t0, opt, streams, n_clipped, traj, retain_idx, forget_idx):
    if not _finite(params):  # unreachable by construction; never return NaNs
        raise DivergenceError("non-finite parameters at the end of unlearning")
    info.update(
        runtime_seconds=time.perf_counter() - t0,
        steps=int(opt.t),
        samples_seen_retain=int(streams.get("retain").seen if "retain" in streams else 0),
        samples_seen_forget=int(streams["forget"].seen),
        n_clipped_steps=int(n_clipped),
        diverged=bool(guard.diverged),
        stop_reason=guard.reason,
        stopped_at_step=guard.step,
        trajectory=traj,
        retain_indices_sha256=index_hash(retain_idx),
        forget_indices_sha256=index_hash(forget_idx),
        n_retain=int(len(retain_idx)),
        n_forget=int(len(forget_idx)),
    )
    return mn.with_params(original, params), info


# ---------------------------------------------------------------- NegGrad+ and gradient ascent


def _neggrad_core(original, X, y, retain_idx, forget_idx, seed, *, method, beta, epochs, lr,
                  batch_size, forget_batch_size, optimizer, momentum, clip_norm, l2_alpha,
                  max_forget_loss, on_divergence, _batch_hook):
    clf_orig = original.steps[-1][1]
    if clf_orig.__class__.__name__ == "AmplitudeVQCClassifier":
        from .qml_unlearning import neggrad_core_vqc

        return neggrad_core_vqc(
            original, X, y, retain_idx, forget_idx, seed, method=method, beta=beta,
            epochs=epochs, lr=lr, batch_size=batch_size, forget_batch_size=forget_batch_size,
            optimizer=optimizer, momentum=momentum, clip_norm=clip_norm, l2_alpha=l2_alpha,
            max_forget_loss=max_forget_loss, on_divergence=on_divergence, _batch_hook=_batch_hook,
        )
    if clf_orig.__class__.__name__ in ("ProjectedQuantumKernelClassifier", "RBFKernelLogRegClassifier"):
        from .qml_unlearning import neggrad_core_kernel

        return neggrad_core_kernel(
            original, X, y, retain_idx, forget_idx, seed, method=method, beta=beta,
            epochs=epochs, lr=lr, batch_size=batch_size, forget_batch_size=forget_batch_size,
            optimizer=optimizer, momentum=momentum, clip_norm=clip_norm, l2_alpha=l2_alpha,
            max_forget_loss=max_forget_loss, on_divergence=on_divergence, _batch_hook=_batch_hook,
        )
    seed = _check_seed(seed)
    _check_pipeline(original)
    use_retain = beta > 0
    r_idx, f_idx = _check_indices(len(X), retain_idx, forget_idx, need_retain=use_retain)
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    if beta == 1:
        raise ValueError("beta=1 has no forget term; use unlearning.finetune instead")
    if not (isinstance(epochs, (int, np.integer)) and epochs >= 0):
        raise ValueError("epochs must be a non-negative int")
    forget_batch_size = batch_size if forget_batch_size is None else forget_batch_size
    if batch_size < 1 or forget_batch_size < 1:
        raise ValueError("batch sizes must be >= 1")
    l2, cap = _defaults(original, l2_alpha, max_forget_loss)
    info = {
        "method": method, "seed": seed, "beta": float(beta), "epochs": int(epochs), "lr": float(lr),
        "batch_size": int(batch_size), "forget_batch_size": int(forget_batch_size),
        "optimizer": optimizer, "momentum": float(momentum) if optimizer == "sgd" else None,
        "clip_norm": None if clip_norm is None else float(clip_norm), "l2_alpha": l2,
        "max_forget_loss": cap, "on_divergence": on_divergence,
        "epoch_definition": ("one pass over the retain set" if use_retain
                             else "one pass over the forget set"),
    }
    t0 = time.perf_counter()
    params = mn.get_params(original)
    Xr = mn.transform_inputs(original, X[r_idx]) if use_retain else None
    Xf = mn.transform_inputs(original, X[f_idx])
    yr = mn.class_indices(original, y[r_idx]) if use_retain else None
    yf = mn.class_indices(original, y[f_idx])
    pos_r = {int(g): i for i, g in enumerate(r_idx)}
    pos_f = {int(g): i for i, g in enumerate(f_idx)}

    streams = {"forget": _Stream(f_idx, forget_batch_size, np.random.default_rng([seed, 1]))}
    if use_retain:
        streams["retain"] = _Stream(r_idx, batch_size, np.random.default_rng([seed, 0]))
        steps_per_epoch = math.ceil(len(r_idx) / batch_size)
    else:
        steps_per_epoch = math.ceil(len(f_idx) / forget_batch_size)
    opt = _Optimizer(params, optimizer, lr, momentum)
    guard = _Guard(cap, on_divergence)
    n_clipped = 0
    prev = params
    traj = [{"epoch": 0, "forget_ce": _full_ce(params, Xf, yf),
             **({"retain_ce": _full_ce(params, Xr, yr)} if use_retain else {})}]
    step = 0
    for ep in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            fb = streams["forget"].next()
            if _batch_hook:
                _batch_hook("forget_ascent", fb)
            fi = np.fromiter((pos_f[int(g)] for g in fb), np.int64, len(fb))
            # Ascent: minimise -(1-beta) * mean CE(forget batch).
            lf, gf, _ = mn.ce_loss_grad(params, Xf[fi], yf[fi])
            if not guard.check_forget_loss(lf, step):
                params = prev  # last parameters whose forget minibatch passed the guard
                break
            grads = [-(1 - beta) * g for g in gf]
            if use_retain:
                rb = streams["retain"].next()
                if _batch_hook:
                    _batch_hook("retain_descent", rb)
                ri = np.fromiter((pos_r[int(g)] for g in rb), np.int64, len(rb))
                lr_, gr, _ = mn.ce_loss_grad(params, Xr[ri], yr[ri])
                grads = [a + beta * g for a, g in zip(grads, gr)]
                if not np.isfinite(lr_):
                    guard.trip("non-finite retain loss", step)
                    break
            if l2:
                n_l2 = len(rb) if use_retain else len(fb)
                _, g2 = mn.l2_penalty_and_grad(params, l2, n_l2)
                grads = [a + g for a, g in zip(grads, g2)]
            grads, _, clipped = _clip(grads, clip_norm)
            n_clipped += clipped
            if not _finite(grads):
                guard.trip("non-finite gradient", step)
                break
            new = opt.step(params, grads)
            if not _finite(new):
                guard.trip("non-finite parameters after update", step)
                break
            prev, params = params, new
            step += 1
        traj.append({"epoch": ep, "forget_ce": _full_ce(params, Xf, yf),
                     **({"retain_ce": _full_ce(params, Xr, yr)} if use_retain else {})})
        if guard.diverged:
            break
    return _finish(original, params, info, guard, t0, opt, streams, n_clipped, traj, r_idx, f_idx)


def neggrad_plus(
    original: Pipeline, X: np.ndarray, y: np.ndarray, retain_idx: np.ndarray,
    forget_idx: np.ndarray, seed: int, *, beta: float = 0.9, epochs: int = 2,
    lr: float = 1e-3, batch_size: int = 64, forget_batch_size: int | None = None,
    optimizer: str = "adam", momentum: float = 0.9, clip_norm: float | None = 5.0,
    l2_alpha: float | None = None, max_forget_loss: float | None = None,
    on_divergence: str = "stop", _batch_hook: BatchHook | None = None,
) -> tuple[Pipeline, dict]:
    """NegGrad+: minimise  beta * CE(retain batch) - (1 - beta) * CE(forget batch) + L2.

    One epoch = ceil(n_retain / batch_size) steps; each step draws the next retain batch and
    the next forget batch (forget set cycled, reshuffled every pass). l2_alpha=None uses the
    original model's alpha in sklearn's convention (normalised by the retain batch size).
    """
    return _neggrad_core(original, X, y, retain_idx, forget_idx, seed, method="neggrad_plus",
                         beta=beta, epochs=epochs, lr=lr, batch_size=batch_size,
                         forget_batch_size=forget_batch_size, optimizer=optimizer,
                         momentum=momentum, clip_norm=clip_norm, l2_alpha=l2_alpha,
                         max_forget_loss=max_forget_loss, on_divergence=on_divergence,
                         _batch_hook=_batch_hook)


def gradient_ascent(
    original: Pipeline, X: np.ndarray, y: np.ndarray, retain_idx: np.ndarray,
    forget_idx: np.ndarray, seed: int, *, epochs: int = 5, lr: float = 1e-3,
    batch_size: int = 32, optimizer: str = "adam", momentum: float = 0.9,
    clip_norm: float | None = 5.0, l2_alpha: float | None = None,
    max_forget_loss: float | None = None, on_divergence: str = "stop",
    _batch_hook: BatchHook | None = None,
) -> tuple[Pipeline, dict]:
    """Plain gradient ascent on forget CE (no retain repair). DIAGNOSTIC variant.

    retain_idx is accepted for interface parity and checked for disjointness only; no
    retain sample is read. One epoch = one pass over the forget set.
    """
    return _neggrad_core(original, X, y, retain_idx, forget_idx, seed, method="gradient_ascent",
                         beta=0.0, epochs=epochs, lr=lr, batch_size=batch_size,
                         forget_batch_size=batch_size, optimizer=optimizer, momentum=momentum,
                         clip_norm=clip_norm, l2_alpha=l2_alpha, max_forget_loss=max_forget_loss,
                         on_divergence=on_divergence, _batch_hook=_batch_hook)


# ---------------------------------------------------------------- SCRUB


def scrub(
    original: Pipeline, X: np.ndarray, y: np.ndarray, retain_idx: np.ndarray,
    forget_idx: np.ndarray, seed: int, *, epochs: int = 5, max_epochs: int = 3,
    lr: float = 5e-3, batch_size: int = 64, forget_batch_size: int = 8,
    kl_weight: float = 1.0, ce_weight: float = 1.0, forget_weight: float = 1.0,
    temperature: float = 1.0, optimizer: str = "adam", momentum: float = 0.9,
    clip_norm: float | None = 5.0, l2_alpha: float | None = None,
    max_forget_loss: float | None = None, on_divergence: str = "stop",
    _batch_hook: BatchHook | None = None,
) -> tuple[Pipeline, dict]:
    """SCRUB (Kurmanji, Triantafillou, Hayes, Triantafillou; NeurIPS 2023).

    Teacher = the original model (frozen). Student initialised at the original. For epoch
    e = 1..epochs:
      if e <= max_epochs: max-pass over the forget set, minimising
          -forget_weight * T^2 * KL(p_T^teacher || q_T^student)          (forget batch)
      min-pass over the retain set, minimising
          kl_weight * T^2 * KL(p_T^teacher || q_T^student) + ce_weight * CE + L2  (retain batch)
    A single optimizer (state shared across both passes) is used, as in the reference code.
    """
    clf_orig = original.steps[-1][1]
    if clf_orig.__class__.__name__ == "AmplitudeVQCClassifier":
        from .qml_unlearning import scrub_vqc

        return scrub_vqc(
            original, X, y, retain_idx, forget_idx, seed, epochs=epochs, max_epochs=max_epochs,
            lr=lr, batch_size=batch_size, forget_batch_size=forget_batch_size,
            kl_weight=kl_weight, ce_weight=ce_weight, forget_weight=forget_weight,
            temperature=temperature, optimizer=optimizer, momentum=momentum,
            clip_norm=clip_norm, l2_alpha=l2_alpha, max_forget_loss=max_forget_loss,
            on_divergence=on_divergence, _batch_hook=_batch_hook,
        )
    seed = _check_seed(seed)
    _check_pipeline(original)
    r_idx, f_idx = _check_indices(len(X), retain_idx, forget_idx, need_retain=True)
    for name, v in (("epochs", epochs), ("max_epochs", max_epochs)):
        if not (isinstance(v, (int, np.integer)) and v >= 0):
            raise ValueError(f"{name} must be a non-negative int")
    if max_epochs > epochs:
        raise ValueError("max_epochs must be <= epochs")
    if min(kl_weight, ce_weight, forget_weight) < 0 or batch_size < 1 or forget_batch_size < 1:
        raise ValueError("weights must be >= 0 and batch sizes >= 1")
    l2, cap = _defaults(original, l2_alpha, max_forget_loss)
    info = {
        "method": "scrub", "seed": seed, "epochs": int(epochs), "max_epochs": int(max_epochs),
        "lr": float(lr), "batch_size": int(batch_size), "forget_batch_size": int(forget_batch_size),
        "kl_weight": float(kl_weight), "ce_weight": float(ce_weight),
        "forget_weight": float(forget_weight), "temperature": float(temperature),
        "optimizer": optimizer, "momentum": float(momentum) if optimizer == "sgd" else None,
        "clip_norm": None if clip_norm is None else float(clip_norm), "l2_alpha": l2,
        "max_forget_loss": cap, "on_divergence": on_divergence,
        "epoch_definition": "optional max-pass over forget, then one min-pass over retain",
    }
    t0 = time.perf_counter()
    params = mn.get_params(original)
    teacher = [p.copy() for p in params]
    Xr = mn.transform_inputs(original, X[r_idx])
    Xf = mn.transform_inputs(original, X[f_idx])
    yr = mn.class_indices(original, y[r_idx])
    yf = mn.class_indices(original, y[f_idx])
    pr_T = mn.tempered_proba(teacher, Xr, temperature)
    pf_T = mn.tempered_proba(teacher, Xf, temperature)
    pos_r = {int(g): i for i, g in enumerate(r_idx)}
    pos_f = {int(g): i for i, g in enumerate(f_idx)}
    streams = {"retain": _Stream(r_idx, batch_size, np.random.default_rng([seed, 0])),
               "forget": _Stream(f_idx, forget_batch_size, np.random.default_rng([seed, 1]))}
    opt = _Optimizer(params, optimizer, lr, momentum)
    guard = _Guard(cap, on_divergence)
    n_clipped = 0
    step = 0

    def snapshot(ep):
        return {"epoch": ep, "forget_ce": _full_ce(params, Xf, yf), "retain_ce": _full_ce(params, Xr, yr),
                "forget_kl_T": float(mn.kl_loss_grad(params, Xf, pf_T, temperature)[0])}

    traj = [snapshot(0)]
    prev = params

    def update(grads):
        nonlocal params, prev, n_clipped, step
        grads, _, clipped = _clip(grads, clip_norm)
        n_clipped += clipped
        if not _finite(grads):
            guard.trip("non-finite gradient", step)
            return False
        new = opt.step(params, grads)
        if not _finite(new):
            guard.trip("non-finite parameters after update", step)
            return False
        prev, params = params, new
        step += 1
        return True

    for ep in range(1, epochs + 1):
        if ep <= max_epochs:
            for fb in streams["forget"].epoch():
                if _batch_hook:
                    _batch_hook("forget_max", fb)
                fi = np.fromiter((pos_f[int(g)] for g in fb), np.int64, len(fb))
                lf = float(mn.per_sample_ce(params, Xf[fi], yf[fi]).mean())
                if not guard.check_forget_loss(lf, step):
                    params = prev  # last parameters whose forget minibatch passed the guard
                    break
                _, gk, _ = mn.kl_loss_grad(params, Xf[fi], pf_T[fi], temperature)
                if not update([-forget_weight * g for g in gk]):
                    break
        if not guard.diverged:
            for rb in streams["retain"].epoch():
                if _batch_hook:
                    _batch_hook("retain_min", rb)
                ri = np.fromiter((pos_r[int(g)] for g in rb), np.int64, len(rb))
                lk, gk, _ = mn.kl_loss_grad(params, Xr[ri], pr_T[ri], temperature)
                lc, gc, _ = mn.ce_loss_grad(params, Xr[ri], yr[ri])
                if not (np.isfinite(lk) and np.isfinite(lc)):
                    guard.trip("non-finite retain loss", step)
                    break
                _, g2 = mn.l2_penalty_and_grad(params, l2, len(rb))
                if not update([kl_weight * a + ce_weight * b + c for a, b, c in zip(gk, gc, g2)]):
                    break
        traj.append(snapshot(ep))
        if guard.diverged:
            break
    return _finish(original, params, info, guard, t0, opt, streams, n_clipped, traj, r_idx, f_idx)


def exact_retrain(
    original: Pipeline, X: np.ndarray, y: np.ndarray, retain_idx: np.ndarray,
    forget_idx: np.ndarray, seed: int, *, _batch_hook: BatchHook | None = None,
) -> tuple[Pipeline, dict]:
    """Exact retain-set refitting from scratch (supports PQK, RBF-LogReg, VQC, MLP)."""
    from .qml_unlearning import exact_retrain as _exact_retrain

    return _exact_retrain(
        original, X, y, retain_idx, forget_idx, seed, _batch_hook=_batch_hook
    )


METHODS = {
    "neggrad_plus": neggrad_plus,
    "gradient_ascent": gradient_ascent,
    "scrub": scrub,
    "exact_retrain": exact_retrain,
}
