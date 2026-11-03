"""Model factory and training.

Every model is an sklearn Pipeline(StandardScaler, classifier), so preprocessing
statistics are fitted only on the indices the model is trained on.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig

_DEFAULTS = {
    "logreg": {"C": 1.0, "max_iter": 2000},
    "mlp": {"hidden_layer_sizes": (64,), "max_iter": 300, "early_stopping": False},
}


class ConstantScaler(TransformerMixin, BaseEstimator):
    """Divide inputs by a fixed constant.

    Uses no statistics of the training data, so a model derived from another model
    (e.g. by fine-tuning) inherits no data-dependent preprocessing state.
    """

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def fit(self, X, y=None):
        # Recorded only for parity with StandardScaler's sample-count check in evaluate.py.
        self.n_samples_seen_ = len(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64) / self.scale


def build_model(cfg: ModelConfig, seed: int) -> Pipeline:
    params = {**_DEFAULTS[cfg.kind], **cfg.params}
    if cfg.kind == "logreg":
        clf = LogisticRegression(random_state=seed, **params)
    elif cfg.kind == "mlp":
        if "hidden_layer_sizes" in params:
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        clf = MLPClassifier(random_state=seed, **params)
    else:
        raise ValueError(f"unknown model kind {cfg.kind!r}")
    if cfg.preprocessing == "constant":
        scaler = ConstantScaler(cfg.input_scale)
    else:
        scaler = StandardScaler()
    return Pipeline([("scaler", scaler), ("clf", clf)])


def train_model(
    cfg: ModelConfig, X: np.ndarray, y: np.ndarray, indices: np.ndarray, seed: int
) -> tuple[Pipeline, float]:
    """Fit a fresh model on X[indices]; return (model, wall-clock seconds)."""
    model = build_model(cfg, seed)
    start = time.perf_counter()
    model.fit(X[indices], y[indices])
    return model, time.perf_counter() - start
