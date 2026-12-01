"""Unlearning methods for Quantum ML (VQC, PQK) and RBF-Kernel Logistic Regression pipelines.

Enforces the exact same reproducibility, leakage-prevention, and divergence-guard invariants
as `unlearnbench.gradient_unlearning` and `unlearnbench.unlearning`:
- Never mutates the input `original` pipeline.
- Reads only `X[retain_idx]` and `X[forget_idx]` (never test or audit indices).
- Deterministic given `seed`.
- Tracks `circuit_evals` and `gradient_evals` alongside wall-clock runtime and step counts.
- Supports `finetune`, `neggrad_plus`, `gradient_ascent`, `scrub`, and `exact_retrain`.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable

import numpy as np
from sklearn.pipeline import Pipeline

from .data import index_hash
from .qml_backend import make_quantum_autograd_layer, normalize_amplitudes, resolve_quantum_backend
from .qml_models import (
    AmplitudeVQCClassifier,
    ProjectedQuantumKernelClassifier,
    RBFKernelLogRegClassifier,
)

BatchHook = Callable[[str, np.ndarray], None]


def _check_constant_scaler(original: Pipeline, context: str) -> None:
    scalers = [s for _, s in original.steps[:-1]]
    if any(s.__class__.__name__ != "ConstantScaler" for s in scalers):
        raise ValueError(
            f"{context} requires data-independent preprocessing (ConstantScaler); "
            "a fitted StandardScaler would retain forget-set statistics"
        )


def _transform_inputs(original: Pipeline, X: np.ndarray) -> np.ndarray:
    Xt = np.asarray(X, dtype=np.float64)
    for _, step in original.steps[:-1]:
        Xt = step.transform(Xt)
    return np.asarray(Xt, dtype=np.float64)


def _class_indices(classes: np.ndarray, y: np.ndarray) -> np.ndarray:
    y_arr = np.asarray(y)
    pos = np.clip(np.searchsorted(classes, y_arr), 0, len(classes) - 1)
    if not np.array_equal(classes[pos], y_arr):
        raise ValueError("labels not seen by the classifier")
    return pos.astype(np.int64)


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


class _Stream:
    def __init__(self, idx: np.ndarray, batch_size: int, rng: np.random.Generator):
        self.idx, self.bs, self.rng = idx, int(batch_size), rng
        self.perm = rng.permutation(idx)
        self.pos = 0
        self.seen = 0

    def next(self) -> np.ndarray:
        if self.pos >= len(self.perm):
            self.perm = self.rng.permutation(self.idx)
            self.pos = 0
        b = self.perm[self.pos : self.pos + self.bs]
        self.pos += self.bs
        self.seen += len(b)
        return b

    def epoch(self) -> list[np.ndarray]:
        perm = self.rng.permutation(self.idx)
        out = [perm[i : i + self.bs] for i in range(0, len(perm), self.bs)]
        self.seen += len(perm)
        return out


class _Guard:
    def __init__(self, max_forget_loss: float, on_divergence: str):
        if on_divergence not in ("stop", "raise"):
            raise ValueError("on_divergence must be 'stop' or 'raise'")
        if not max_forget_loss > 0:
            raise ValueError("max_forget_loss must be > 0")
        self.cap, self.mode = float(max_forget_loss), on_divergence
        self.diverged, self.reason, self.step = False, None, None

    def trip(self, reason: str, step: int) -> None:
        from .gradient_unlearning import DivergenceError

        self.diverged, self.reason, self.step = True, reason, step
        if self.mode == "raise":
            raise DivergenceError(f"step {step}: {reason}")

    def check_forget_loss(self, value: float, step: int) -> bool:
        if not np.isfinite(value):
            self.trip("non-finite forget loss", step)
        elif value > self.cap:
            self.trip(f"forget minibatch loss {value:.4g} > max_forget_loss {self.cap:.4g}", step)
        return not self.diverged


def _vqc_eval_ce(q_apply, amps_t, y_t, theta_t, W_t, b_t) -> float:
    import torch

    with torch.no_grad():
        exps = q_apply(amps_t, theta_t)
        logits = exps @ W_t + b_t
        return float(torch.nn.functional.cross_entropy(logits, y_t).item())


def _vqc_setup(original: Pipeline, seed: int):
    import torch

    model = copy.deepcopy(original)
    clf: AmplitudeVQCClassifier = model.named_steps["clf"]
    if not isinstance(clf, AmplitudeVQCClassifier):
        raise TypeError(f"expected AmplitudeVQCClassifier, got {type(clf).__name__}")
    _check_constant_scaler(original, "VQC unlearning")
    torch.manual_seed(seed)
    shot_rng = np.random.default_rng([seed, 202])
    spec = resolve_quantum_backend(
        target=clf.target,
        noise_prob=clf.noise_prob,
        shots=clf.shots,
        seed=seed,
        grad_method=clf._effective_grad_method(),
        strict_cudaq=clf.strict_cudaq,
    )
    counter = {"circuit_evals": 0, "gradient_evals": 0}
    q_apply = make_quantum_autograd_layer(
        spec,
        n_qubits=clf.n_qubits,
        n_layers=clf.n_layers,
        entanglement=clf.entanglement,
        observables=clf.observables,
        counter=counter,
        shot_rng=shot_rng,
    )
    th0, W0, b0 = clf.get_param_arrays()
    theta_t = torch.nn.Parameter(torch.tensor(th0, dtype=torch.float64))
    W_t = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float64))
    b_t = torch.nn.Parameter(torch.tensor(b0, dtype=torch.float64))
    return model, clf, q_apply, counter, (theta_t, W_t, b_t)


def _make_torch_optimizer(params, kind: str, lr: float, momentum: float):
    import torch

    if kind == "adam":
        return torch.optim.Adam(params, lr=float(lr))
    if kind == "sgd":
        return torch.optim.SGD(params, lr=float(lr), momentum=float(momentum))
    raise ValueError("optimizer must be 'adam' or 'sgd'")


def _snapshot_tensors(params) -> list[np.ndarray]:
    return [p.detach().cpu().numpy().copy() for p in params]


def _restore_tensors(params, arrays: list[np.ndarray]) -> None:
    import torch

    with torch.no_grad():
        for p, arr in zip(params, arrays):
            p.copy_(torch.as_tensor(arr, dtype=p.dtype, device=p.device))


def _all_finite_tensors(params) -> bool:
    import torch

    return all(bool(torch.isfinite(p).all().item()) for p in params)


# ---------------------------------------------------------------- VQC Fine-Tuning


def finetune_vqc(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[Pipeline, dict[str, Any]]:
    """Fine-tune a copy of an AmplitudeVQCClassifier pipeline on X[retain_idx]."""
    import torch

    if epochs < 0:
        raise ValueError("epochs must be >= 0")
    seed = _check_seed(seed)
    model, clf, q_apply, counter, (theta_t, W_t, b_t) = _vqc_setup(original, seed)
    info: dict[str, Any] = {
        "epochs": int(epochs),
        "n_retain": int(len(retain_idx)),
        "fit_seconds": 0.0,
        "circuit_evals": 0,
        "gradient_evals": 0,
    }
    if epochs == 0:
        return model, info

    Xr = _transform_inputs(original, X[retain_idx])
    yr = _class_indices(clf.classes_, y[retain_idx])
    amps_r = torch.as_tensor(normalize_amplitudes(Xr, clf.n_qubits), dtype=torch.float64)
    yr_t = torch.as_tensor(yr, dtype=torch.long)

    opt = torch.optim.Adam([theta_t, W_t, b_t], lr=float(clf.lr))
    ce_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng([seed, 0])
    n_r = len(retain_idx)
    bs = min(int(clf.batch_size), n_r)

    t0 = time.perf_counter()
    seen = 0
    for _ in range(int(epochs)):
        perm = rng.permutation(n_r)
        for start in range(0, n_r, bs):
            b_idx = perm[start : start + bs]
            opt.zero_grad()
            exps = q_apply(amps_r[b_idx], theta_t)
            logits = exps @ W_t + b_t
            loss = ce_fn(logits, yr_t[b_idx])
            if clf.alpha > 0.0:
                loss = loss + 0.5 * float(clf.alpha) * (
                    torch.sum(theta_t ** 2) + torch.sum(W_t ** 2)
                ) / float(len(b_idx))
            loss.backward()
            opt.step()
            seen += len(b_idx)

    clf.set_param_arrays(_snapshot_tensors([theta_t, W_t, b_t]))
    clf.circuit_evals_ = int(counter["circuit_evals"])
    clf.gradient_evals_ = int(counter["gradient_evals"])
    info["fit_seconds"] = time.perf_counter() - t0
    info["samples_seen"] = int(seen)
    info["circuit_evals"] = int(counter["circuit_evals"])
    info["gradient_evals"] = int(counter["gradient_evals"])
    return model, info


# ---------------------------------------------------------------- VQC NegGrad+ / Gradient Ascent


def neggrad_core_vqc(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    forget_idx: np.ndarray,
    seed: int,
    *,
    method: str,
    beta: float,
    epochs: int,
    lr: float,
    batch_size: int,
    forget_batch_size: int | None,
    optimizer: str,
    momentum: float,
    clip_norm: float | None,
    l2_alpha: float | None,
    max_forget_loss: float | None,
    on_divergence: str,
    _batch_hook: BatchHook | None,
) -> tuple[Pipeline, dict[str, Any]]:
    import torch

    seed = _check_seed(seed)
    use_retain = beta > 0.0
    r_idx, f_idx = _check_indices(len(X), retain_idx, forget_idx, need_retain=use_retain)
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    if beta == 1.0:
        raise ValueError("beta=1 has no forget term; use unlearning.finetune instead")
    if not (isinstance(epochs, (int, np.integer)) and epochs >= 0):
        raise ValueError("epochs must be a non-negative int")
    forget_batch_size = batch_size if forget_batch_size is None else forget_batch_size
    if batch_size < 1 or forget_batch_size < 1:
        raise ValueError("batch sizes must be >= 1")

    model, clf, q_apply, counter, params = _vqc_setup(original, seed)
    theta_t, W_t, b_t = params
    l2 = float(clf.alpha if l2_alpha is None else l2_alpha)
    cap = float(10.0 * math.log(len(clf.classes_)) if max_forget_loss is None else max_forget_loss)

    info: dict[str, Any] = {
        "method": method, "seed": seed, "beta": float(beta), "epochs": int(epochs),
        "lr": float(lr), "batch_size": int(batch_size),
        "forget_batch_size": int(forget_batch_size), "optimizer": optimizer,
        "momentum": float(momentum) if optimizer == "sgd" else None,
        "clip_norm": None if clip_norm is None else float(clip_norm), "l2_alpha": l2,
        "max_forget_loss": cap, "on_divergence": on_divergence,
        "epoch_definition": ("one pass over the retain set" if use_retain
                             else "one pass over the forget set"),
    }

    t0 = time.perf_counter()
    Xr = _transform_inputs(original, X[r_idx]) if use_retain else None
    Xf = _transform_inputs(original, X[f_idx])
    yr = _class_indices(clf.classes_, y[r_idx]) if use_retain else None
    yf = _class_indices(clf.classes_, y[f_idx])
    amps_r = torch.as_tensor(normalize_amplitudes(Xr, clf.n_qubits), dtype=torch.float64) if use_retain else None
    amps_f = torch.as_tensor(normalize_amplitudes(Xf, clf.n_qubits), dtype=torch.float64)
    yr_t = torch.as_tensor(yr, dtype=torch.long) if use_retain else None
    yf_t = torch.as_tensor(yf, dtype=torch.long)
    pos_r = {int(g): i for i, g in enumerate(r_idx)}
    pos_f = {int(g): i for i, g in enumerate(f_idx)}

    streams = {"forget": _Stream(f_idx, forget_batch_size, np.random.default_rng([seed, 1]))}
    if use_retain:
        streams["retain"] = _Stream(r_idx, batch_size, np.random.default_rng([seed, 0]))
        steps_per_epoch = math.ceil(len(r_idx) / batch_size)
    else:
        steps_per_epoch = math.ceil(len(f_idx) / forget_batch_size)

    opt = _make_torch_optimizer(params, optimizer, lr, momentum)
    guard = _Guard(cap, on_divergence)
    n_clipped = 0
    step = 0
    prev = _snapshot_tensors(params)

    traj = [{
        "epoch": 0,
        "forget_ce": _vqc_eval_ce(q_apply, amps_f, yf_t, theta_t, W_t, b_t),
        **({"retain_ce": _vqc_eval_ce(q_apply, amps_r, yr_t, theta_t, W_t, b_t)} if use_retain else {}),
    }]

    for ep in range(1, int(epochs) + 1):
        for _ in range(steps_per_epoch):
            fb = streams["forget"].next()
            if _batch_hook:
                _batch_hook("forget_ascent", fb)
            fi = [pos_f[int(g)] for g in fb]

            opt.zero_grad()
            exps_f = q_apply(amps_f[fi], theta_t)
            logits_f = exps_f @ W_t + b_t
            lf_t = torch.nn.functional.cross_entropy(logits_f, yf_t[fi])
            lf_val = float(lf_t.item())
            if not guard.check_forget_loss(lf_val, step):
                _restore_tensors(params, prev)
                break

            total_loss = -(1.0 - beta) * lf_t
            if use_retain:
                rb = streams["retain"].next()
                if _batch_hook:
                    _batch_hook("retain_descent", rb)
                ri = [pos_r[int(g)] for g in rb]
                exps_r = q_apply(amps_r[ri], theta_t)
                logits_r = exps_r @ W_t + b_t
                lr_t = torch.nn.functional.cross_entropy(logits_r, yr_t[ri])
                if not np.isfinite(float(lr_t.item())):
                    guard.trip("non-finite retain loss", step)
                    _restore_tensors(params, prev)
                    break
                total_loss = total_loss + beta * lr_t
                n_l2 = len(rb)
            else:
                n_l2 = len(fb)

            if l2 > 0.0:
                total_loss = total_loss + 0.5 * l2 * (
                    torch.sum(theta_t ** 2) + torch.sum(W_t ** 2)
                ) / float(n_l2)

            total_loss.backward()
            grads = [p.grad for p in params]
            if any(g is None or not bool(torch.isfinite(g).all().item()) for g in grads):
                guard.trip("non-finite gradient", step)
                _restore_tensors(params, prev)
                break
            if clip_norm is not None:
                norm_before = float(torch.nn.utils.clip_grad_norm_(params, float(clip_norm)).item())
                if norm_before > float(clip_norm):
                    n_clipped += 1
            opt.step()
            if not _all_finite_tensors(params):
                guard.trip("non-finite parameters after update", step)
                _restore_tensors(params, prev)
                break
            prev = _snapshot_tensors(params)
            step += 1

        traj.append({
            "epoch": ep,
            "forget_ce": _vqc_eval_ce(q_apply, amps_f, yf_t, theta_t, W_t, b_t),
            **({"retain_ce": _vqc_eval_ce(q_apply, amps_r, yr_t, theta_t, W_t, b_t)} if use_retain else {}),
        })
        if guard.diverged:
            break

    clf.set_param_arrays(_snapshot_tensors(params))
    clf.circuit_evals_ = int(counter["circuit_evals"])
    clf.gradient_evals_ = int(counter["gradient_evals"])
    info.update(
        runtime_seconds=time.perf_counter() - t0,
        steps=int(step),
        samples_seen_retain=int(streams["retain"].seen if "retain" in streams else 0),
        samples_seen_forget=int(streams["forget"].seen),
        n_clipped_steps=int(n_clipped),
        diverged=bool(guard.diverged),
        stop_reason=guard.reason,
        stopped_at_step=guard.step,
        trajectory=traj,
        retain_indices_sha256=index_hash(r_idx),
        forget_indices_sha256=index_hash(f_idx),
        n_retain=int(len(r_idx)),
        n_forget=int(len(f_idx)),
        circuit_evals=int(counter["circuit_evals"]),
        gradient_evals=int(counter["gradient_evals"]),
    )
    return model, info


# ---------------------------------------------------------------- VQC SCRUB


def scrub_vqc(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    forget_idx: np.ndarray,
    seed: int,
    *,
    epochs: int = 5,
    max_epochs: int = 3,
    lr: float = 5e-3,
    batch_size: int = 64,
    forget_batch_size: int = 8,
    kl_weight: float = 1.0,
    ce_weight: float = 1.0,
    forget_weight: float = 1.0,
    temperature: float = 1.0,
    optimizer: str = "adam",
    momentum: float = 0.9,
    clip_norm: float | None = 5.0,
    l2_alpha: float | None = None,
    max_forget_loss: float | None = None,
    on_divergence: str = "stop",
    _batch_hook: BatchHook | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    import torch

    seed = _check_seed(seed)
    r_idx, f_idx = _check_indices(len(X), retain_idx, forget_idx, need_retain=True)
    for name, v in (("epochs", epochs), ("max_epochs", max_epochs)):
        if not (isinstance(v, (int, np.integer)) and v >= 0):
            raise ValueError(f"{name} must be a non-negative int")
    if max_epochs > epochs:
        raise ValueError("max_epochs must be <= epochs")
    if min(kl_weight, ce_weight, forget_weight) < 0 or batch_size < 1 or forget_batch_size < 1:
        raise ValueError("weights must be >= 0 and batch sizes >= 1")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    model, clf, q_apply, counter, params = _vqc_setup(original, seed)
    theta_t, W_t, b_t = params
    l2 = float(clf.alpha if l2_alpha is None else l2_alpha)
    cap = float(10.0 * math.log(len(clf.classes_)) if max_forget_loss is None else max_forget_loss)

    info: dict[str, Any] = {
        "method": "scrub", "seed": seed, "epochs": int(epochs), "max_epochs": int(max_epochs),
        "lr": float(lr), "batch_size": int(batch_size),
        "forget_batch_size": int(forget_batch_size), "kl_weight": float(kl_weight),
        "ce_weight": float(ce_weight), "forget_weight": float(forget_weight),
        "temperature": float(temperature), "optimizer": optimizer,
        "momentum": float(momentum) if optimizer == "sgd" else None,
        "clip_norm": None if clip_norm is None else float(clip_norm), "l2_alpha": l2,
        "max_forget_loss": cap, "on_divergence": on_divergence,
        "epoch_definition": "optional max-pass over forget, then one min-pass over retain",
    }

    t0 = time.perf_counter()
    Xr = _transform_inputs(original, X[r_idx])
    Xf = _transform_inputs(original, X[f_idx])
    yr = _class_indices(clf.classes_, y[r_idx])
    yf = _class_indices(clf.classes_, y[f_idx])
    amps_r = torch.as_tensor(normalize_amplitudes(Xr, clf.n_qubits), dtype=torch.float64)
    amps_f = torch.as_tensor(normalize_amplitudes(Xf, clf.n_qubits), dtype=torch.float64)
    yr_t = torch.as_tensor(yr, dtype=torch.long)
    yf_t = torch.as_tensor(yf, dtype=torch.long)

    # Frozen teacher tempered probabilities (computed once)
    with torch.no_grad():
        tr_logits = q_apply(amps_r, theta_t) @ W_t + b_t
        tf_logits = q_apply(amps_f, theta_t) @ W_t + b_t
        pr_T = torch.softmax(tr_logits / float(temperature), dim=1)
        pf_T = torch.softmax(tf_logits / float(temperature), dim=1)

    pos_r = {int(g): i for i, g in enumerate(r_idx)}
    pos_f = {int(g): i for i, g in enumerate(f_idx)}
    streams = {
        "retain": _Stream(r_idx, batch_size, np.random.default_rng([seed, 0])),
        "forget": _Stream(f_idx, forget_batch_size, np.random.default_rng([seed, 1])),
    }
    opt = _make_torch_optimizer(params, optimizer, lr, momentum)
    guard = _Guard(cap, on_divergence)
    n_clipped = 0
    step = 0
    prev = _snapshot_tensors(params)

    def _kl_t2(logits, p_teacher):
        logq = torch.log_softmax(logits / float(temperature), dim=1)
        logp = torch.where(p_teacher > 0, torch.log(torch.clamp(p_teacher, min=1e-30)), torch.zeros_like(p_teacher))
        kl = torch.sum(p_teacher * (logp - logq), dim=1).mean()
        return (float(temperature) ** 2) * kl

    def _snapshot(ep: int) -> dict[str, Any]:
        with torch.no_grad():
            lf = _vqc_eval_ce(q_apply, amps_f, yf_t, theta_t, W_t, b_t)
            lr_ = _vqc_eval_ce(q_apply, amps_r, yr_t, theta_t, W_t, b_t)
            fkl = float(_kl_t2(q_apply(amps_f, theta_t) @ W_t + b_t, pf_T).item())
        return {"epoch": ep, "forget_ce": lf, "retain_ce": lr_, "forget_kl_T": fkl}

    def _apply_step(loss_t) -> bool:
        nonlocal prev, n_clipped, step
        opt.zero_grad()
        loss_t.backward()
        grads = [p.grad for p in params]
        if any(g is None or not bool(torch.isfinite(g).all().item()) for g in grads):
            guard.trip("non-finite gradient", step)
            _restore_tensors(params, prev)
            return False
        if clip_norm is not None:
            norm_before = float(torch.nn.utils.clip_grad_norm_(params, float(clip_norm)).item())
            if norm_before > float(clip_norm):
                n_clipped += 1
        opt.step()
        if not _all_finite_tensors(params):
            guard.trip("non-finite parameters after update", step)
            _restore_tensors(params, prev)
            return False
        prev = _snapshot_tensors(params)
        step += 1
        return True

    traj = [_snapshot(0)]
    for ep in range(1, int(epochs) + 1):
        if ep <= max_epochs:
            for fb in streams["forget"].epoch():
                if _batch_hook:
                    _batch_hook("forget_max", fb)
                fi = [pos_f[int(g)] for g in fb]
                logits_f = q_apply(amps_f[fi], theta_t) @ W_t + b_t
                lf_val = float(torch.nn.functional.cross_entropy(logits_f, yf_t[fi]).item())
                if not guard.check_forget_loss(lf_val, step):
                    _restore_tensors(params, prev)
                    break
                loss_max = -float(forget_weight) * _kl_t2(logits_f, pf_T[fi])
                if not _apply_step(loss_max):
                    break
        if not guard.diverged:
            for rb in streams["retain"].epoch():
                if _batch_hook:
                    _batch_hook("retain_min", rb)
                ri = [pos_r[int(g)] for g in rb]
                logits_r = q_apply(amps_r[ri], theta_t) @ W_t + b_t
                lk = _kl_t2(logits_r, pr_T[ri])
                lc = torch.nn.functional.cross_entropy(logits_r, yr_t[ri])
                if not (np.isfinite(float(lk.item())) and np.isfinite(float(lc.item()))):
                    guard.trip("non-finite retain loss", step)
                    _restore_tensors(params, prev)
                    break
                loss_min = float(kl_weight) * lk + float(ce_weight) * lc
                if l2 > 0.0:
                    loss_min = loss_min + 0.5 * l2 * (
                        torch.sum(theta_t ** 2) + torch.sum(W_t ** 2)
                    ) / float(len(rb))
                if not _apply_step(loss_min):
                    break
        traj.append(_snapshot(ep))
        if guard.diverged:
            break

    clf.set_param_arrays(_snapshot_tensors(params))
    clf.circuit_evals_ = int(counter["circuit_evals"])
    clf.gradient_evals_ = int(counter["gradient_evals"])
    info.update(
        runtime_seconds=time.perf_counter() - t0,
        steps=int(step),
        samples_seen_retain=int(streams["retain"].seen),
        samples_seen_forget=int(streams["forget"].seen),
        n_clipped_steps=int(n_clipped),
        diverged=bool(guard.diverged),
        stop_reason=guard.reason,
        stopped_at_step=guard.step,
        trajectory=traj,
        retain_indices_sha256=index_hash(r_idx),
        forget_indices_sha256=index_hash(f_idx),
        n_retain=int(len(r_idx)),
        n_forget=int(len(f_idx)),
        circuit_evals=int(counter["circuit_evals"]),
        gradient_evals=int(counter["gradient_evals"]),
    )
    return model, info


# ---------------------------------------------------------------- Track B: PQK / RBF-LogReg unlearning


def finetune_kernel_classifier(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[Pipeline, dict[str, Any]]:
    """Retain-only fine-tuning of the classical logistic readout for PQK / RBFKernelLogReg.

    Performs `epochs` Adam passes over retain-set kernel features starting from the original
    linear readout weights (without re-fitting PCA or kernel centers). For exact retain-set
    refitting (including split-local PCA + kernel centers), use `exact_retrain`.
    """
    import torch

    if epochs < 0:
        raise ValueError("epochs must be >= 0")
    seed = _check_seed(seed)
    _check_constant_scaler(original, "kernel finetune")
    model = copy.deepcopy(original)
    clf = model.named_steps["clf"]
    if not isinstance(clf, (ProjectedQuantumKernelClassifier, RBFKernelLogRegClassifier)):
        raise TypeError(f"unsupported kernel classifier {type(clf).__name__}")
    info: dict[str, Any] = {
        "epochs": int(epochs),
        "n_retain": int(len(retain_idx)),
        "fit_seconds": 0.0,
        "circuit_evals": 0,
        "gradient_evals": 0,
    }
    if epochs == 0:
        return model, info

    t0 = time.perf_counter()
    Xr = _transform_inputs(original, X[retain_idx])
    Kr = clf.kernel_features(Xr)
    yr = _class_indices(clf.classes_, y[retain_idx])

    W_t = torch.nn.Parameter(torch.tensor(clf.logreg_.coef_.T.copy(), dtype=torch.float64))
    b_t = torch.nn.Parameter(torch.tensor(clf.logreg_.intercept_.copy(), dtype=torch.float64))
    Kr_t = torch.as_tensor(Kr, dtype=torch.float64)
    yr_t = torch.as_tensor(yr, dtype=torch.long)

    opt = torch.optim.Adam([W_t, b_t], lr=1e-2)
    rng = np.random.default_rng([seed, 0])
    bs = min(64, len(retain_idx))
    l2 = 1.0 / max(float(clf.C), 1e-8)
    seen = 0
    for _ in range(int(epochs)):
        perm = rng.permutation(len(retain_idx))
        for start in range(0, len(retain_idx), bs):
            bi = perm[start : start + bs]
            opt.zero_grad()
            logits = Kr_t[bi] @ W_t + b_t
            loss = torch.nn.functional.cross_entropy(logits, yr_t[bi]) + 0.5 * l2 * torch.sum(W_t ** 2) / float(len(bi))
            loss.backward()
            opt.step()
            seen += len(bi)

    clf.logreg_.coef_ = W_t.detach().cpu().numpy().T.astype(np.float64)
    clf.logreg_.intercept_ = b_t.detach().cpu().numpy().astype(np.float64)
    info["fit_seconds"] = time.perf_counter() - t0
    info["samples_seen"] = int(seen)
    return model, info


def neggrad_core_kernel(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    forget_idx: np.ndarray,
    seed: int,
    *,
    method: str,
    beta: float,
    epochs: int,
    lr: float,
    batch_size: int,
    forget_batch_size: int | None,
    optimizer: str,
    momentum: float,
    clip_norm: float | None,
    l2_alpha: float | None,
    max_forget_loss: float | None,
    on_divergence: str,
    _batch_hook: BatchHook | None,
) -> tuple[Pipeline, dict[str, Any]]:
    """NegGrad+ / Gradient Ascent on the classical readout weights of PQK / RBFKernelLogReg."""
    import torch

    seed = _check_seed(seed)
    _check_constant_scaler(original, "kernel gradient unlearning")
    use_retain = beta > 0.0
    r_idx, f_idx = _check_indices(len(X), retain_idx, forget_idx, need_retain=use_retain)
    forget_batch_size = batch_size if forget_batch_size is None else forget_batch_size

    model = copy.deepcopy(original)
    clf = model.named_steps["clf"]
    l2 = float((1.0 / max(float(clf.C), 1e-8)) if l2_alpha is None else l2_alpha)
    cap = float(10.0 * math.log(len(clf.classes_)) if max_forget_loss is None else max_forget_loss)

    info: dict[str, Any] = {
        "method": method, "seed": seed, "beta": float(beta), "epochs": int(epochs),
        "lr": float(lr), "batch_size": int(batch_size),
        "forget_batch_size": int(forget_batch_size), "optimizer": optimizer,
        "momentum": float(momentum) if optimizer == "sgd" else None,
        "clip_norm": None if clip_norm is None else float(clip_norm), "l2_alpha": l2,
        "max_forget_loss": cap, "on_divergence": on_divergence,
        "epoch_definition": ("one pass over the retain set" if use_retain
                             else "one pass over the forget set"),
    }

    t0 = time.perf_counter()
    Kr = clf.kernel_features(_transform_inputs(original, X[r_idx])) if use_retain else None
    Kf = clf.kernel_features(_transform_inputs(original, X[f_idx]))
    yr = _class_indices(clf.classes_, y[r_idx]) if use_retain else None
    yf = _class_indices(clf.classes_, y[f_idx])
    Kr_t = torch.as_tensor(Kr, dtype=torch.float64) if use_retain else None
    Kf_t = torch.as_tensor(Kf, dtype=torch.float64)
    yr_t = torch.as_tensor(yr, dtype=torch.long) if use_retain else None
    yf_t = torch.as_tensor(yf, dtype=torch.long)
    pos_r = {int(g): i for i, g in enumerate(r_idx)}
    pos_f = {int(g): i for i, g in enumerate(f_idx)}

    W_t = torch.nn.Parameter(torch.tensor(clf.logreg_.coef_.T.copy(), dtype=torch.float64))
    b_t = torch.nn.Parameter(torch.tensor(clf.logreg_.intercept_.copy(), dtype=torch.float64))
    params = (W_t, b_t)

    streams = {"forget": _Stream(f_idx, forget_batch_size, np.random.default_rng([seed, 1]))}
    if use_retain:
        streams["retain"] = _Stream(r_idx, batch_size, np.random.default_rng([seed, 0]))
        steps_per_epoch = math.ceil(len(r_idx) / batch_size)
    else:
        steps_per_epoch = math.ceil(len(f_idx) / forget_batch_size)

    opt = _make_torch_optimizer(params, optimizer, lr, momentum)
    guard = _Guard(cap, on_divergence)
    n_clipped, step = 0, 0
    prev = _snapshot_tensors(params)

    def _ce(Kt, yt):
        with torch.no_grad():
            return float(torch.nn.functional.cross_entropy(Kt @ W_t + b_t, yt).item())

    traj = [{"epoch": 0, "forget_ce": _ce(Kf_t, yf_t),
             **({"retain_ce": _ce(Kr_t, yr_t)} if use_retain else {})}]

    for ep in range(1, int(epochs) + 1):
        for _ in range(steps_per_epoch):
            fb = streams["forget"].next()
            if _batch_hook:
                _batch_hook("forget_ascent", fb)
            fi = [pos_f[int(g)] for g in fb]
            opt.zero_grad()
            lf_t = torch.nn.functional.cross_entropy(Kf_t[fi] @ W_t + b_t, yf_t[fi])
            if not guard.check_forget_loss(float(lf_t.item()), step):
                _restore_tensors(params, prev)
                break
            loss = -(1.0 - beta) * lf_t
            if use_retain:
                rb = streams["retain"].next()
                if _batch_hook:
                    _batch_hook("retain_descent", rb)
                ri = [pos_r[int(g)] for g in rb]
                lr_t = torch.nn.functional.cross_entropy(Kr_t[ri] @ W_t + b_t, yr_t[ri])
                if not np.isfinite(float(lr_t.item())):
                    guard.trip("non-finite retain loss", step)
                    _restore_tensors(params, prev)
                    break
                loss = loss + beta * lr_t
                n_l2 = len(rb)
            else:
                n_l2 = len(fb)
            if l2 > 0.0:
                loss = loss + 0.5 * l2 * torch.sum(W_t ** 2) / float(n_l2)
            loss.backward()
            if clip_norm is not None:
                if float(torch.nn.utils.clip_grad_norm_(params, float(clip_norm)).item()) > float(clip_norm):
                    n_clipped += 1
            opt.step()
            if not _all_finite_tensors(params):
                guard.trip("non-finite parameters after update", step)
                _restore_tensors(params, prev)
                break
            prev = _snapshot_tensors(params)
            step += 1
        traj.append({"epoch": ep, "forget_ce": _ce(Kf_t, yf_t),
                     **({"retain_ce": _ce(Kr_t, yr_t)} if use_retain else {})})
        if guard.diverged:
            break

    clf.logreg_.coef_ = W_t.detach().cpu().numpy().T.astype(np.float64)
    clf.logreg_.intercept_ = b_t.detach().cpu().numpy().astype(np.float64)
    info.update(
        runtime_seconds=time.perf_counter() - t0,
        steps=int(step),
        samples_seen_retain=int(streams["retain"].seen if "retain" in streams else 0),
        samples_seen_forget=int(streams["forget"].seen),
        n_clipped_steps=int(n_clipped),
        diverged=bool(guard.diverged),
        stop_reason=guard.reason,
        stopped_at_step=guard.step,
        trajectory=traj,
        retain_indices_sha256=index_hash(r_idx),
        forget_indices_sha256=index_hash(f_idx),
        n_retain=int(len(r_idx)),
        n_forget=int(len(f_idx)),
        circuit_evals=0,
        gradient_evals=0,
    )
    return model, info


def exact_retrain(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    forget_idx: np.ndarray,
    seed: int,
    *,
    _batch_hook: BatchHook | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Exact retain-set refitting from scratch (for PQK, RBF-LogReg, VQC, or MLP).

    Reads only `X[retain_idx]` and `y[retain_idx]`; `forget_idx` is verified disjoint
    and never accessed. For PQK, cached per-sample embeddings keep refitting purely
    in classical linear algebra when embeddings already exist in cache.
    """
    seed = _check_seed(seed)
    _check_constant_scaler(original, "exact_retrain")
    r_idx, f_idx = _check_indices(len(X), retain_idx, forget_idx, need_retain=True)
    if _batch_hook:
        _batch_hook("retain_exact_retrain", r_idx)

    model = copy.deepcopy(original)
    clf = model.named_steps["clf"]
    if hasattr(clf, "set_params"):
        clf.set_params(random_state=seed)
    t0 = time.perf_counter()
    model.fit(X[r_idx], y[r_idx])
    runtime = time.perf_counter() - t0

    fitted_clf = model.named_steps["clf"]
    info: dict[str, Any] = {
        "method": "exact_retrain",
        "seed": seed,
        "runtime_seconds": runtime,
        "steps": int(getattr(fitted_clf, "n_iter_", 1)),
        "samples_seen_retain": int(len(r_idx)),
        "samples_seen_forget": 0,
        "n_clipped_steps": 0,
        "diverged": False,
        "stop_reason": None,
        "stopped_at_step": None,
        "retain_indices_sha256": index_hash(r_idx),
        "forget_indices_sha256": index_hash(f_idx),
        "n_retain": int(len(r_idx)),
        "n_forget": int(len(f_idx)),
        "circuit_evals": int(getattr(fitted_clf, "circuit_evals_", 0)),
        "gradient_evals": int(getattr(fitted_clf, "gradient_evals_", 0)),
        "cache_hits": int(getattr(fitted_clf, "cache_hits_", 0)),
        "cache_misses": int(getattr(fitted_clf, "cache_misses_", 0)),
    }
    return model, info
