"""Dataset loading and deterministic train/test/forget/retain splitting.

All datasets are bundled with scikit-learn, so nothing is downloaded.
Splits are represented as sorted int64 index arrays into the full dataset.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn import datasets as skdatasets
from sklearn.model_selection import train_test_split

from .config import DataConfig

_LOADERS = {
    "digits": skdatasets.load_digits,
    "iris": skdatasets.load_iris,
    "wine": skdatasets.load_wine,
    "breast_cancer": skdatasets.load_breast_cancer,
}

SPLIT_NAMES = ("train", "test", "forget", "retain")
# Optional membership-audit splits; omitted everywhere when empty (milestone-1 behaviour).
AUDIT_NAMES = ("audit_cal", "audit_eval")


def _empty() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (X float64, y int64) for a bundled sklearn dataset."""
    if name not in _LOADERS:
        raise ValueError(f"unknown dataset {name!r}")
    X, y = _LOADERS[name](return_X_y=True)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


@dataclass(frozen=True)
class Splits:
    train: np.ndarray
    test: np.ndarray
    forget: np.ndarray
    retain: np.ndarray
    audit_cal: np.ndarray = field(default_factory=_empty)
    audit_eval: np.ndarray = field(default_factory=_empty)

    @property
    def has_audit(self) -> bool:
        return len(self.audit_cal) > 0 or len(self.audit_eval) > 0

    def as_dict(self) -> dict[str, np.ndarray]:
        names = SPLIT_NAMES + (AUDIT_NAMES if self.has_audit else ())
        return {name: getattr(self, name) for name in names}

    def validate(self, n_samples: int) -> None:
        """Raise if the index sets violate the required set relations."""
        for name, idx in self.as_dict().items():
            if idx.dtype != np.int64 or idx.ndim != 1:
                raise ValueError(f"{name}: expected 1-D int64 indices")
            if len(np.unique(idx)) != len(idx):
                raise ValueError(f"{name}: duplicate indices")
            if len(idx) and (idx.min() < 0 or idx.max() >= n_samples):
                raise ValueError(f"{name}: index out of range")
        top = [self.train, self.test]
        if self.has_audit:
            if len(self.audit_cal) == 0 or len(self.audit_eval) == 0:
                raise ValueError("audit_cal and audit_eval must both be non-empty")
            top += [self.audit_cal, self.audit_eval]
        joined = np.concatenate(top)
        if len(np.unique(joined)) != len(joined):
            raise ValueError("train/test/audit splits overlap")
        if len(joined) != n_samples:
            raise ValueError("train ∪ test ∪ audit does not cover the dataset")
        if np.intersect1d(self.forget, self.retain).size:
            raise ValueError("forget and retain overlap")
        if not np.array_equal(np.union1d(self.forget, self.retain), np.sort(self.train)):
            raise ValueError("forget ∪ retain != train")
        if len(self.forget) == 0 or len(self.retain) == 0:
            raise ValueError("forget and retain must both be non-empty")

    def hash(self) -> str:
        h = hashlib.sha256()
        for name, idx in self.as_dict().items():
            h.update(name.encode())
            h.update(np.ascontiguousarray(idx, dtype="<i8").tobytes())
        return h.hexdigest()


def make_splits(y: np.ndarray, cfg: DataConfig, seed: int) -> Splits:
    """Deterministically split indices given labels, a data config and a seed.

    0. If cfg.audit_size > 0: a stratified audit pool is removed first and split into
       audit_cal / audit_eval. No model is trained on it.
    1. Stratified train/test split of the (remaining) dataset; test_size is a fraction of
       the whole dataset.
    2. Forget set chosen from train only (random subset, or every train sample of one class).
    3. Retain = train minus forget.

    With audit_size == 0 the result is identical to milestone 1 for the same seed.
    """
    n = len(y)
    all_idx = np.arange(n, dtype=np.int64)
    audit_cal = audit_eval = _empty()
    if cfg.audit_size > 0:
        s_audit, s_cal = (int(v) for v in np.random.SeedSequence([seed, 2]).generate_state(2))
        pool, audit = train_test_split(
            all_idx, test_size=cfg.audit_size, random_state=s_audit, stratify=y, shuffle=True
        )
        audit_eval, audit_cal = train_test_split(
            audit, test_size=cfg.audit_cal_fraction, random_state=s_cal,
            stratify=y[audit], shuffle=True,
        )
        audit_cal, audit_eval = np.sort(audit_cal), np.sort(audit_eval)
        test_size = cfg.test_size / (1.0 - cfg.audit_size)
    else:
        pool, test_size = all_idx, cfg.test_size
    train, test = train_test_split(
        pool, test_size=test_size, random_state=seed, stratify=y[pool], shuffle=True
    )
    train, test = np.sort(train), np.sort(test)

    if cfg.forget_mode == "random":
        n_forget = int(round(cfg.forget_fraction * len(train)))
        if not 0 < n_forget < len(train):
            raise ValueError(f"forget_fraction gives {n_forget} of {len(train)} samples")
        # Separate stream from the train/test split so changing one does not reuse the other.
        rng = np.random.default_rng([seed, 1])
        forget = np.sort(rng.choice(train, size=n_forget, replace=False))
    elif cfg.forget_mode == "weighted":
        n_forget = int(round(cfg.forget_fraction * len(train)))
        w = np.asarray(cfg.forget_class_weights, dtype=np.float64)
        if len(w) != int(y.max()) + 1:
            raise ValueError("forget_class_weights must have exactly one weight per label")
        p = w[y[train]]
        if np.count_nonzero(p) < n_forget or not 0 < n_forget < len(train):
            raise ValueError("forget_class_weights leave too few eligible training samples")
        rng = np.random.default_rng([seed, 1])
        forget = np.sort(rng.choice(train, size=n_forget, replace=False, p=p / p.sum()))
    elif cfg.forget_mode == "class":
        if cfg.forget_class not in set(y.tolist()):
            raise ValueError(f"forget_class {cfg.forget_class} not present in labels")
        forget = train[y[train] == cfg.forget_class]
    else:
        raise ValueError(f"unknown forget_mode {cfg.forget_mode!r}")

    retain = np.setdiff1d(train, forget, assume_unique=True)
    splits = Splits(
        train=train.astype(np.int64),
        test=test.astype(np.int64),
        forget=forget.astype(np.int64),
        retain=retain.astype(np.int64),
        audit_cal=audit_cal.astype(np.int64),
        audit_eval=audit_eval.astype(np.int64),
    )
    splits.validate(n)
    return splits


def index_hash(idx: np.ndarray) -> str:
    """SHA-256 of an index array (little-endian int64)."""
    return hashlib.sha256(np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest()


def save_splits(splits: Splits, path: str | Path) -> None:
    np.savez(path, **splits.as_dict())


def load_splits(path: str | Path) -> Splits:
    with np.load(path, allow_pickle=False) as f:
        # No dtype coercion here, so Splits.validate() can reject a malformed file.
        present = [name for name in SPLIT_NAMES + AUDIT_NAMES if name in f.files]
        return Splits(**{name: f[name] for name in present})
