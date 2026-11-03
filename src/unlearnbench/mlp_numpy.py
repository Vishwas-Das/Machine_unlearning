"""Exact NumPy forward/backward pass for a fitted sklearn MLPClassifier inside a Pipeline.

Scope (anything else raises a clear error):
- hidden activation 'relu', any number of hidden layers;
- softmax output, i.e. a multiclass classifier with >= 3 classes. sklearn uses a single
  logistic output unit for 2 classes; that case is not supported.

Parameters are handled as a flat list ``[W_0, ..., W_{L-1}, b_0, ..., b_{L-1}]`` (sklearn's
``coefs_ + intercepts_``); gradients use the same layout.

Loss conventions. For per-sample terms l_i and weights w_i (any sign),

    loss = sum_i w_i * l_i / normalizer   (+ 0.5 * l2_alpha * sum_k ||W_k||^2 / l2_normalizer)

normalizer defaults to the number of rows, so w = None gives the mean. The optional L2 term
reproduces sklearn's convention (_backprop: ``loss += 0.5 * alpha * sum(W**2) / n_samples``,
coefs only, intercepts not penalised; ``n_samples`` is the minibatch size during fitting).

Nothing in this module mutates a pipeline. ``with_params`` writes parameters into a deep copy.
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


def _clf(pipeline: Pipeline) -> MLPClassifier:
    clf = pipeline.steps[-1][1]
    if not isinstance(clf, MLPClassifier):
        raise TypeError(f"expected an MLPClassifier as the last pipeline step, got {type(clf).__name__}")
    if not hasattr(clf, "coefs_"):
        raise ValueError("the MLPClassifier is not fitted")
    if clf.activation != "relu":
        raise NotImplementedError(f"only activation='relu' is supported, got {clf.activation!r}")
    if clf.out_activation_ != "softmax":
        raise NotImplementedError(
            f"only softmax output (>= 3 classes) is supported; got out_activation_="
            f"{clf.out_activation_!r} (sklearn uses a logistic unit for binary problems)"
        )
    return clf


def check_supported(pipeline: Pipeline) -> None:
    """Raise if the pipeline is not a fitted relu/softmax MLPClassifier pipeline."""
    _clf(pipeline)


def get_params(pipeline: Pipeline) -> list[np.ndarray]:
    """Copies of the network parameters as [W_0..W_{L-1}, b_0..b_{L-1}] (float64)."""
    clf = _clf(pipeline)
    return [np.array(a, dtype=np.float64, copy=True) for a in clf.coefs_ + clf.intercepts_]


def n_layers(params: list[np.ndarray]) -> int:
    if len(params) % 2:
        raise ValueError("params must hold one weight matrix and one bias per layer")
    return len(params) // 2


def with_params(pipeline: Pipeline, params: list[np.ndarray]) -> Pipeline:
    """Deep copy of `pipeline` whose MLP holds `params`. The input pipeline is not modified."""
    clf = _clf(pipeline)
    L = n_layers(params)
    if L != len(clf.coefs_):
        raise ValueError(f"expected {len(clf.coefs_)} layers, got {L}")
    for new, old in zip(params, clf.coefs_ + clf.intercepts_):
        if new.shape != old.shape:
            raise ValueError(f"parameter shape {new.shape} != {old.shape}")
        if not np.all(np.isfinite(new)):
            raise ValueError("refusing to write non-finite parameters into a model")
    out = copy.deepcopy(pipeline)
    oclf = out.steps[-1][1]
    oclf.coefs_ = [np.array(p, dtype=np.float64, copy=True) for p in params[:L]]
    oclf.intercepts_ = [np.array(p, dtype=np.float64, copy=True) for p in params[L:]]
    return out


def transform_inputs(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Apply every pipeline step before the classifier."""
    _clf(pipeline)
    Xt = np.asarray(X)
    for _, step in pipeline.steps[:-1]:
        Xt = step.transform(Xt)
    return np.asarray(Xt, dtype=np.float64)


def class_indices(pipeline: Pipeline, y: np.ndarray) -> np.ndarray:
    """Map labels to column indices of predict_proba; raise on unknown labels."""
    classes = _clf(pipeline).classes_
    y = np.asarray(y)
    pos = np.searchsorted(classes, y)
    pos = np.clip(pos, 0, len(classes) - 1)
    if not np.array_equal(classes[pos], y):
        raise ValueError("labels not seen by the classifier")
    return pos.astype(np.int64)


# ---------------------------------------------------------------- forward / backward


def forward(params: list[np.ndarray], Xs: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Return (layer inputs [Xs, h_1, ..., h_{L-1}], output logits)."""
    L = n_layers(params)
    acts = [Xs]
    h = Xs
    for k in range(L - 1):
        h = np.maximum(h @ params[k] + params[L + k], 0.0)
        acts.append(h)
    logits = h @ params[L - 1] + params[2 * L - 1]
    return acts, logits


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_proba(params: list[np.ndarray], Xs: np.ndarray) -> np.ndarray:
    return softmax(forward(params, Xs)[1])


def backward(params: list[np.ndarray], acts: list[np.ndarray], dlogits: np.ndarray) -> list[np.ndarray]:
    """Gradients of a scalar loss w.r.t. all parameters, given dloss/dlogits (rows = samples)."""
    L = n_layers(params)
    gW: list[np.ndarray] = [None] * L  # type: ignore[list-item]
    gb: list[np.ndarray] = [None] * L  # type: ignore[list-item]
    delta = dlogits
    for k in range(L - 1, -1, -1):
        gW[k] = acts[k].T @ delta
        gb[k] = delta.sum(axis=0)
        if k > 0:
            delta = (delta @ params[k].T) * (acts[k] > 0)
    return gW + gb


def _weights(n: int, weights, normalizer) -> tuple[np.ndarray, float]:
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,):
        raise ValueError(f"weights must have shape ({n},)")
    norm = float(n if normalizer is None else normalizer)
    if not norm > 0:
        raise ValueError("normalizer must be > 0")
    return w, norm


def l2_penalty_and_grad(params: list[np.ndarray], l2_alpha: float, l2_normalizer: float):
    """sklearn's penalty 0.5 * alpha * sum_k ||W_k||^2 / n (coefs only) and its gradient."""
    L = n_layers(params)
    if l2_alpha == 0:
        return 0.0, [np.zeros_like(p) for p in params]
    pen = 0.5 * l2_alpha * sum(float(np.dot(W.ravel(), W.ravel())) for W in params[:L]) / l2_normalizer
    grads = [l2_alpha * W / l2_normalizer for W in params[:L]] + [np.zeros_like(b) for b in params[L:]]
    return pen, grads


def per_sample_ce(params: list[np.ndarray], Xs: np.ndarray, yi: np.ndarray) -> np.ndarray:
    """Per-sample cross-entropy -log p(y_i | x_i) (exact log-softmax, no clipping)."""
    logp = log_softmax(forward(params, Xs)[1])
    return -logp[np.arange(len(yi)), yi]


def ce_loss_grad(
    params: list[np.ndarray],
    Xs: np.ndarray,
    yi: np.ndarray,
    weights: np.ndarray | None = None,
    normalizer: float | None = None,
    l2_alpha: float = 0.0,
    l2_normalizer: float | None = None,
) -> tuple[float, list[np.ndarray], np.ndarray]:
    """Weighted cross-entropy sum_i w_i CE_i / normalizer (+ optional sklearn L2).

    Returns (loss, grads, per-sample CE). With weights=None, normalizer=None and
    l2_alpha=clf.alpha this is exactly sklearn's minibatch objective.
    """
    n = len(yi)
    w, norm = _weights(n, weights, normalizer)
    acts, z = forward(params, Xs)
    logp = log_softmax(z)
    ce = -logp[np.arange(n), yi]
    loss = float(np.dot(w, ce) / norm)
    d = np.exp(logp)
    d[np.arange(n), yi] -= 1.0
    d *= (w / norm)[:, None]
    grads = backward(params, acts, d)
    if l2_alpha:
        pen, g2 = l2_penalty_and_grad(params, l2_alpha, float(n if l2_normalizer is None else l2_normalizer))
        loss += pen
        grads = [a + b for a, b in zip(grads, g2)]
    return loss, grads, ce


def kl_loss_grad(
    params: list[np.ndarray],
    Xs: np.ndarray,
    teacher_proba: np.ndarray,
    temperature: float = 1.0,
    weights: np.ndarray | None = None,
    normalizer: float | None = None,
    scale_by_t2: bool = True,
) -> tuple[float, list[np.ndarray], np.ndarray]:
    """Distillation loss sum_i w_i KL(p_T(x_i) || q_T(x_i)) / normalizer.

    q_T = softmax(student_logits / T); `teacher_proba` must already be the teacher's
    tempered probabilities (use `tempered_proba`). With scale_by_t2 the loss is multiplied
    by T^2 (Hinton et al. 2015), the convention of SCRUB's reference code.
    Returns (loss, grads, per-sample KL).
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    n = len(Xs)
    w, norm = _weights(n, weights, normalizer)
    p = np.asarray(teacher_proba, dtype=np.float64)
    if p.shape[0] != n:
        raise ValueError("teacher_proba must have one row per sample")
    acts, z = forward(params, Xs)
    logq = log_softmax(z / temperature)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    kl = plogp.sum(axis=1) - (p * logq).sum(axis=1)
    c = temperature**2 if scale_by_t2 else 1.0
    loss = float(c * np.dot(w, kl) / norm)
    # d KL / d z = (q - p) / T
    d = (np.exp(logq) - p) * (c / temperature) * (w / norm)[:, None]
    return loss, backward(params, acts, d), kl


def tempered_proba(params: list[np.ndarray], Xs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return softmax(forward(params, Xs)[1] / temperature)
