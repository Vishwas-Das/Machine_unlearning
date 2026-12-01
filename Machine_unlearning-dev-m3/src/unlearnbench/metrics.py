"""Classification metrics and simple model-comparison metrics.

Comparison metrics (prediction agreement, total-variation distance) describe how
similar two models' outputs are on a given set of inputs. Similarity to a
retrained reference model is NOT evidence that information was removed.
"""

from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

PROB_EPS = 1e-12


def aligned_proba(model, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """predict_proba with columns ordered as `labels`.

    Classes the model never saw (e.g. a forgotten class) get probability 0.
    """
    proba = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    unknown = np.setdiff1d(classes, labels)
    if unknown.size:
        raise ValueError(f"model has classes not in label set: {unknown}")
    out = np.zeros((len(X), len(labels)), dtype=np.float64)
    col = {lab: i for i, lab in enumerate(labels.tolist())}
    for j, c in enumerate(classes.tolist()):
        out[:, col[c]] = proba[:, j]
    return out


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, labels: np.ndarray) -> dict:
    """Accuracy, macro-F1, log-loss and confusion matrix from aligned probabilities."""
    if len(y_true) == 0:
        raise ValueError("empty evaluation set")
    y_pred = labels[np.argmax(proba, axis=1)]
    clipped = np.clip(proba, PROB_EPS, 1.0)
    clipped /= clipped.sum(axis=1, keepdims=True)
    return {
        "n": int(len(y_true)),
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        # Macro over the labels present in y_true. The label set depends only on the
        # evaluation subset, so two models evaluated on the same subset are averaged over
        # the same labels; predictions into other labels still lower recall/precision.
        "macro_f1": float(
            skm.f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)
        ),
        # Probabilities are clipped at PROB_EPS; a true class given probability 0 (e.g. a
        # class the model never saw) contributes -log(PROB_EPS) ~= 27.63, an artefact of the clip.
        "log_loss": float(skm.log_loss(y_true, clipped, labels=labels)),
        "log_loss_clip_eps": PROB_EPS,
        "confusion_matrix": skm.confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def prediction_agreement(proba_a: np.ndarray, proba_b: np.ndarray) -> float:
    """Fraction of inputs where two models predict the same label."""
    return float(np.mean(np.argmax(proba_a, axis=1) == np.argmax(proba_b, axis=1)))


def mean_total_variation(proba_a: np.ndarray, proba_b: np.ndarray) -> float:
    """Mean over inputs of 0.5 * L1 distance between predictive distributions (range [0, 1])."""
    return float(np.mean(0.5 * np.abs(proba_a - proba_b).sum(axis=1)))


def mean_std(values: list[float]) -> dict:
    """Mean and sample std (ddof=1; 0.0 for a single value) across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "n": int(len(arr))}
