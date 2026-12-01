"""Unlearning conditions applied to an already-trained original model.

- unchanged_control: the original model returned unchanged while an unlearning request is
  asserted. A control condition for the evaluation pipeline, NOT an unlearning algorithm.
- finetune: continue training a copy of the original on the retain set only. A common,
  simple baseline. Whether it removes the forget set's influence is unknown; it is an
  object of study here, not an assumed-correct method.

Neither function ever modifies the original model passed in.
"""

from __future__ import annotations

import copy
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


def unchanged_control(original: Pipeline) -> Pipeline:
    """Return an independent copy of `original` with identical parameters."""
    return copy.deepcopy(original)


def finetune(
    original: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    retain_idx: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[Pipeline, dict]:
    """Fine-tune a copy of an MLP pipeline on X[retain_idx] for exactly `epochs` epochs.

    - Starts from the original weights (warm start); preprocessing is reused unchanged,
      so it must be data-independent (ConstantScaler) for the result to carry no
      forget-set statistics outside the network weights.
    - All hyperparameters (learning rate, batch size, L2 alpha) are those of the original.
    - A fresh Adam optimizer state is created; shuffling is seeded by `seed`.
    - Early stopping on training-loss plateaus is disabled so that exactly `epochs`
      passes are made; this is verified via the sample counter t_.
    """
    if epochs < 0:
        raise ValueError("epochs must be >= 0")
    clf_orig = original.named_steps["clf"]
    if not isinstance(clf_orig, MLPClassifier):
        from .qml_models import (
            AmplitudeVQCClassifier,
            ProjectedQuantumKernelClassifier,
            RBFKernelLogRegClassifier,
        )
        from .qml_unlearning import finetune_kernel_classifier, finetune_vqc

        if isinstance(clf_orig, AmplitudeVQCClassifier):
            return finetune_vqc(original, X, y, retain_idx, epochs, seed)
        if isinstance(clf_orig, (ProjectedQuantumKernelClassifier, RBFKernelLogRegClassifier)):
            return finetune_kernel_classifier(original, X, y, retain_idx, epochs, seed)
        raise TypeError("finetune supports MLPClassifier, VQC, PQK, or RBFKernelLogReg pipelines only")
    model = copy.deepcopy(original)
    clf = model.named_steps["clf"]
    if model.named_steps["scaler"].__class__.__name__ != "ConstantScaler":
        raise ValueError(
            "finetune requires data-independent preprocessing (preprocessing='constant'); "
            "a fitted StandardScaler would retain forget-set statistics"
        )
    info = {"epochs": epochs, "n_retain": int(len(retain_idx)), "fit_seconds": 0.0}
    if epochs == 0:
        return model, info

    t_before = clf.t_
    clf.set_params(warm_start=True, max_iter=epochs, random_state=seed,
                   n_iter_no_change=10**9, early_stopping=False)
    Xr = model.named_steps["scaler"].transform(X[retain_idx])
    start = time.perf_counter()
    with warnings.catch_warnings():
        # max_iter is reached by design.
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(Xr, y[retain_idx])
    info["fit_seconds"] = time.perf_counter() - start
    seen = clf.t_ - t_before
    if seen != epochs * len(retain_idx):
        raise RuntimeError(f"fine-tuning saw {seen} samples, expected {epochs * len(retain_idx)}")
    info["samples_seen"] = int(seen)
    return model, info
