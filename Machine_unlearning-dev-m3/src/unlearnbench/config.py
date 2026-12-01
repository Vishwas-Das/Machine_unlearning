"""Typed experiment configuration loaded from YAML.

Unknown keys are rejected so that typos fail loudly instead of being ignored.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DATASETS = ("digits", "iris", "wine", "breast_cancer")
FORGET_MODES = ("random", "class", "weighted")
MODEL_KINDS = ("logreg", "mlp", "vqc", "pqk", "rbf_logreg")
PREPROCESSING = ("standard", "constant")

# Fields added after milestone 1. They are omitted from to_dict()/hash() while at their
# default, so milestone-1 config hashes (and therefore existing runs) stay valid.
_OMIT_IF_DEFAULT = {
    "data": {"audit_size": 0.0, "audit_cal_fraction": 0.5, "forget_class_weights": None},
    "model": {"preprocessing": "standard", "input_scale": None},
}


def compact_section(section: str, d: dict[str, Any]) -> dict[str, Any]:
    defaults = _OMIT_IF_DEFAULT.get(section, {})
    return {k: v for k, v in d.items() if not (k in defaults and v == defaults[k])}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class DataConfig:
    name: str = "digits"
    test_size: float = 0.25
    forget_mode: str = "random"
    # Fraction of the *training* set to forget (forget_mode="random").
    forget_fraction: float = 0.1
    # Label to forget entirely (forget_mode="class").
    forget_class: int | None = None
    # Fraction of the whole dataset held out as a membership-audit pool that no model
    # is trained on (0 = no audit split, milestone-1 behaviour).
    audit_size: float = 0.0
    # Fraction of the audit pool used to calibrate attack thresholds; the rest is for evaluation.
    audit_cal_fraction: float = 0.5
    # forget_mode="weighted": per-class sampling weights (index = label) for drawing the forget
    # set from train. Creates a class-mix difference between forget and the audit pool
    # (a controlled distribution-shift experiment). Within a class the draw stays uniform.
    forget_class_weights: tuple[float, ...] | None = None

    def validate(self) -> None:
        if self.name not in DATASETS:
            raise ValueError(f"data.name must be one of {DATASETS}, got {self.name!r}")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("data.test_size must be in (0, 1)")
        if self.forget_mode not in FORGET_MODES:
            raise ValueError(f"data.forget_mode must be one of {FORGET_MODES}")
        if self.forget_mode in ("random", "weighted") and not 0.0 < self.forget_fraction < 1.0:
            raise ValueError("data.forget_fraction must be in (0, 1)")
        w = self.forget_class_weights
        if self.forget_mode == "weighted":
            if not w or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                            or not math.isfinite(v) or v < 0 for v in w) or sum(w) <= 0:
                raise ValueError("data.forget_class_weights (non-negative, not all zero) required "
                                 "for forget_mode='weighted'")
        elif w is not None:
            raise ValueError("data.forget_class_weights is only valid with forget_mode='weighted'")
        if self.forget_mode == "class" and not _is_int(self.forget_class):
            raise ValueError("data.forget_class (int) is required when forget_mode='class'")
        if self.forget_mode != "class" and self.forget_class is not None:
            raise ValueError("data.forget_class is only valid when forget_mode='class'")
        if not 0.0 <= self.audit_size < 1.0 or self.test_size + self.audit_size >= 1.0:
            raise ValueError("data.audit_size must be in [0, 1) with test_size + audit_size < 1")
        if not 0.0 < self.audit_cal_fraction < 1.0:
            raise ValueError("data.audit_cal_fraction must be in (0, 1)")


@dataclass(frozen=True)
class ModelConfig:
    kind: str = "logreg"
    # Passed verbatim to the sklearn estimator constructor.
    params: dict[str, Any] = field(default_factory=dict)
    # "standard": StandardScaler fitted on the model's training data (milestone-1 default).
    # "constant": divide by input_scale, which uses no data statistics.
    preprocessing: str = "standard"
    input_scale: float | None = None

    def validate(self) -> None:
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"model.kind must be one of {MODEL_KINDS}, got {self.kind!r}")
        if self.preprocessing not in PREPROCESSING:
            raise ValueError(f"model.preprocessing must be one of {PREPROCESSING}")
        if self.preprocessing == "constant":
            ok = isinstance(self.input_scale, (int, float)) and not isinstance(self.input_scale, bool)
            if not ok or self.input_scale <= 0:
                raise ValueError("model.input_scale (> 0) is required for preprocessing='constant'")
        elif self.input_scale is not None:
            raise ValueError("model.input_scale is only valid with preprocessing='constant'")
        if "random_state" in self.params:
            raise ValueError("set model seeds via 'model_seeds', not model.params.random_state")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    split_seed: int
    model_seeds: tuple[int, ...]
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output_dir: str = "runs"

    def validate(self) -> None:
        if not self.name or any(c in self.name for c in r'\/:*?"<>| '):
            raise ValueError("name must be non-empty and filesystem-safe (no spaces/slashes)")
        if not all(_is_int(s) for s in (self.split_seed, *self.model_seeds)):
            raise ValueError("split_seed and model_seeds must be integers")
        if not self.model_seeds:
            raise ValueError("model_seeds must contain at least one seed")
        if len(set(self.model_seeds)) != len(self.model_seeds):
            raise ValueError("model_seeds must be unique")
        self.data.validate()
        self.model.validate()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model_seeds"] = list(self.model_seeds)
        d["data"] = compact_section("data", d["data"])
        d["model"] = compact_section("model", d["model"])
        return d

    def hash(self) -> str:
        """SHA-256 of the canonical JSON form; identical configs give identical hashes."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def _build(cls, raw: dict[str, Any], section: str):
    allowed = {f.name for f in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown keys in {section}: {sorted(unknown)}")
    return cls(**raw)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    raw = dict(raw)
    data = _build(DataConfig, raw.pop("data", {}) or {}, "data")
    model = _build(ModelConfig, raw.pop("model", {}) or {}, "model")
    if "model_seeds" in raw:
        raw["model_seeds"] = tuple(raw["model_seeds"])
    cfg = _build(ExperimentConfig, {**raw, "data": data, "model": model}, "top level")
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return config_from_dict(raw)
