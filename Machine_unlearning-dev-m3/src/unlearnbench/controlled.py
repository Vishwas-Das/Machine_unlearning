"""Controlled unlearning experiment: several conditions per replicate, each replicate with
its own data split and model seeds.

Usage:
    python -m unlearnbench.controlled --config configs/controlled/digits_mlp.yaml

Conditions (per replicate, all on the same split and evaluation inputs):
    original           trained on retain + forget                  influence: present
    reference_a        trained from scratch on retain only         influence: absent
    reference_b        as reference_a, independent seed            influence: absent
    unchanged_control  original returned as if "unlearned"         influence: present
                       (control condition, NOT an unlearning algorithm)
    finetune_k{k}      original fine-tuned on retain for k epochs  influence: unknown
    dup{f}_stress      trained on retain + forget repeated f times influence: present, amplified
                       (membership-attack stress test; changed training distribution)
"""

from __future__ import annotations

import argparse
import json
import time
import os
import traceback
import warnings
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.exceptions import ConvergenceWarning

from .audit import (
    bootstrap_mean_ci,
    calibrate_threshold,
    member_test,
    membership_auc,
    nominal_fpr,
    per_sample_loss,
    threshold_attack,
    wilson_interval,
)
from . import audit_family
from .checkpoint import save_checkpoint
from .config import DataConfig, ModelConfig, _build, _is_int, compact_section
from .data import index_hash, load_dataset, make_splits, save_splits
from .metrics import aligned_proba, classification_metrics, mean_total_variation, prediction_agreement
from .models import train_model
from .runlog import code_sha256, environment_info, new_run_dir, utc_timestamp, write_json
from .train import dataset_hash
from .unlearning import finetune, unchanged_control

EVAL_SPLITS = ("retain", "forget", "test")
REFERENCE = "reference_a"


class LeakageError(RuntimeError):
    """A model's training data overlaps data it must never see."""


# Protocol amendment A3 (pre-specified before the confirmatory run).
UTILITY_GATE_MAX_DROP = 0.02   # absolute accuracy drop vs the replicate's original (test or retain)
EXTREME_FLAG_P = 0.01          # null probability bound for the extreme-forget-loss flag
GATED_PREFIXES = ("finetune_k",)


def _utility_gate(name: str, row: dict, orig_acc: dict, info: dict) -> dict:
    """Derived ('unlearned') models fail the gate if the divergence guard tripped or test or
    retain accuracy dropped by more than UTILITY_GATE_MAX_DROP vs the same replicate's original.
    Freshly trained models (original, references, stress) are not gated."""
    applies = (name == "unchanged_control" or name.startswith(GATED_PREFIXES)
               or ground_truth(name) == "unknown")
    diverged = bool(info.get("diverged", False))
    test_drop = orig_acc.get("test", row["test_accuracy"]) - row["test_accuracy"]
    retain_drop = orig_acc.get("retain", row["retain_accuracy"]) - row["retain_accuracy"]
    failed = applies and (diverged or test_drop > UTILITY_GATE_MAX_DROP
                          or retain_drop > UTILITY_GATE_MAX_DROP)
    return {"applies": bool(applies), "diverged": diverged, "test_drop": float(test_drop),
            "retain_drop": float(retain_drop), "failed": bool(failed)}


def _extreme_forget_flag(forget_loss: np.ndarray, cal_loss: np.ndarray) -> dict:
    """Diagnostic flag for 'sacrificed' forget samples (adversarial review F5).

    Under exchangeability of forget and calibration losses, the probability that the k
    largest of F u C all come from F is prod_{i<k} (n_F - i) / (n_F + n_C - i). k* is the
    smallest k with probability <= EXTREME_FLAG_P; the flag is raised if the top k* losses
    all come from the forget set. Not part of the Holm families."""
    n_f, n_c = len(forget_loss), len(cal_loss)
    prob, k_star = 1.0, None
    for i in range(n_f):
        prob *= (n_f - i) / (n_f + n_c - i)
        if prob <= EXTREME_FLAG_P:
            k_star = i + 1
            break
    pooled = np.concatenate([forget_loss, cal_loss])
    is_f = np.r_[np.ones(n_f, bool), np.zeros(n_c, bool)]
    order = np.argsort(-pooled, kind="stable")
    run = int(np.argmin(is_f[order])) if not is_f.all() else n_f  # leading forget-only run
    return {"k_star": k_star, "top_run_from_forget": run,
            "flag": bool(k_star is not None and run >= k_star)}


@dataclass(frozen=True)
class UnlearningConfig:
    finetune_epochs: tuple[int, ...] = (1, 5, 20)
    # Forget set repeated this many times in the stress-test condition.
    duplicate_factor: int = 3
    # Additional unlearning methods (milestone 3). Each entry:
    #   {name: <condition name>, function: <public function in unlearnbench.gradient_unlearning>,
    #    params: {<hyperparameters passed as keyword arguments>}}
    # The function is called as fn(original, X, y, retain_idx, forget_idx, seed, **params)
    # and must return (model, info). It never receives test or audit indices.
    methods: tuple[dict, ...] = ()


@dataclass(frozen=True)
class AuditConfig:
    # Significance level of the model-level membership test.
    alpha: float = 0.05
    # Target false-positive rate of the sample-level threshold attack.
    sample_fpr: float = 0.1
    # "legacy": milestone-2 audit only. "m3_holm_two_family_v1": additionally run the frozen
    # M3 confirmatory family (docs/methodology/statistics/STATISTICAL_PROTOCOL.md).
    protocol: str = "legacy"
    n_permutations: int = 9999
    stratify_by_class: bool = True
    # Secondary family (reference-access auditor): the same tests applied to
    # d_i = loss_audited(i) - loss_auditor_reference(i), with reference_b as the auditor's
    # independently retrained reference. Reported separately; never combined with the primary.
    reference_calibrated_family: bool = False


_AUDIT_OMIT_IF_DEFAULT = {"protocol": "legacy", "n_permutations": 9999, "stratify_by_class": True,
                          "reference_calibrated_family": False}
AUDITOR_REFERENCE = "reference_b"
PROTOCOLS = ("legacy", "m3_holm_two_family_v1")


@dataclass(frozen=True)
class ControlledConfig:
    name: str
    base_seed: int
    replicates: int
    data: DataConfig
    model: ModelConfig
    unlearning: UnlearningConfig = field(default_factory=UnlearningConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    output_dir: str = "runs"
    save_checkpoints: bool = True
    bootstrap_samples: int = 10_000

    def validate(self) -> None:
        if not self.name or any(c in self.name for c in r'\/:*?"<>| '):
            raise ValueError("name must be non-empty and filesystem-safe")
        if not _is_int(self.base_seed) or not _is_int(self.replicates) or self.replicates < 1:
            raise ValueError("base_seed must be an int and replicates an int >= 1")
        self.data.validate()
        self.model.validate()
        if self.data.audit_size <= 0:
            raise ValueError("controlled experiments need data.audit_size > 0")
        if self.model.kind not in ("mlp", "vqc", "pqk", "rbf_logreg") or self.model.preprocessing != "constant":
            raise ValueError(
                "controlled experiments need model.kind in ('mlp', 'vqc', 'pqk', 'rbf_logreg') "
                "with constant preprocessing"
            )
        ks = self.unlearning.finetune_epochs
        if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
            raise ValueError("unlearning.finetune_epochs must be unique positive ints")
        if not _is_int(self.unlearning.duplicate_factor) or self.unlearning.duplicate_factor < 2:
            raise ValueError("unlearning.duplicate_factor must be an int >= 2")
        builtin = {"original", "reference_a", "reference_b", "unchanged_control"}
        seen = set()
        for m in self.unlearning.methods:
            if not isinstance(m, dict) or set(m) - {"name", "function", "params"}:
                raise ValueError("each unlearning.methods entry needs only name/function/params")
            name, fn = m.get("name"), m.get("function")
            if not isinstance(name, str) or not name.isidentifier() or name in builtin or name in seen:
                raise ValueError(f"invalid or duplicate unlearning method name {name!r}")
            if name.startswith(("finetune_k", "dup")) or name.endswith("_stress"):
                raise ValueError(f"method name {name!r} clashes with a built-in condition pattern")
            if not isinstance(fn, str) or not fn.isidentifier() or fn.startswith("_"):
                raise ValueError(f"invalid function name {fn!r}")
            if not isinstance(m.get("params", {}), dict):
                raise ValueError("unlearning.methods[].params must be a mapping")
            seen.add(name)
        if self.audit.protocol not in PROTOCOLS:
            raise ValueError(f"audit.protocol must be one of {PROTOCOLS}")
        if not isinstance(self.audit.stratify_by_class, bool) or \
                not isinstance(self.audit.reference_calibrated_family, bool):
            raise ValueError("audit.stratify_by_class and audit.reference_calibrated_family must be booleans")
        if not isinstance(self.save_checkpoints, bool):
            raise ValueError("save_checkpoints must be a boolean")
        if not _is_int(self.bootstrap_samples) or self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be an int >= 100")
        if self.unlearning.methods:
            _validate_method_specs(self.unlearning.methods)
        if self.audit.reference_calibrated_family and self.audit.protocol == "legacy":
            raise ValueError("audit.reference_calibrated_family requires the m3 protocol")
        if not _is_int(self.audit.n_permutations) or self.audit.n_permutations < 99:
            raise ValueError("audit.n_permutations must be an int >= 99")
        if self.data.forget_mode not in ("random", "weighted"):
            raise ValueError("controlled experiments support forget_mode 'random' or 'weighted'")
        if not 0 < self.audit.alpha < 1 or not 0 < self.audit.sample_fpr < 1:
            raise ValueError("audit.alpha and audit.sample_fpr must be in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["data"] = compact_section("data", d["data"])
        d["model"] = compact_section("model", d["model"])
        d["audit"] = {a: v for a, v in d["audit"].items()
                      if not (a in _AUDIT_OMIT_IF_DEFAULT and v == _AUDIT_OMIT_IF_DEFAULT[a])}
        if d["data"].get("forget_class_weights") is not None:
            d["data"]["forget_class_weights"] = list(d["data"]["forget_class_weights"])
        d["unlearning"]["finetune_epochs"] = list(self.unlearning.finetune_epochs)
        # Omitted while empty so milestone-2 config hashes stay unchanged.
        if self.unlearning.methods:
            d["unlearning"]["methods"] = [
                {"name": m["name"], "function": m["function"], "params": dict(m.get("params", {}))}
                for m in self.unlearning.methods
            ]
        else:
            d["unlearning"].pop("methods")
        return d

    def hash(self) -> str:
        import hashlib

        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    @property
    def conditions(self) -> list[str]:
        return (
            ["original", "reference_a", "reference_b", "unchanged_control"]
            + [f"finetune_k{k}" for k in self.unlearning.finetune_epochs]
            + [m["name"] for m in self.unlearning.methods]
            + [f"dup{self.unlearning.duplicate_factor}_stress"]
        )

    @property
    def method_names(self) -> set[str]:
        return {m["name"] for m in self.unlearning.methods}


def _validate_method_specs(methods) -> None:
    """QA-2: the function must be a registered unlearning method and the params must bind."""
    import inspect

    from . import gradient_unlearning

    registry = getattr(gradient_unlearning, "METHODS", {})
    for m in methods:
        fn = registry.get(m["function"])
        if fn is None:
            raise ValueError(f"unknown unlearning function {m['function']!r}; "
                             f"registered: {sorted(registry)}")
        params = dict(m.get("params", {}))
        if any(str(key).startswith("_") for key in params):
            raise ValueError("private hyperparameters (leading underscore) are not allowed")
        try:
            inspect.signature(fn).bind(None, None, None, None, None, 0, **params)
        except TypeError as exc:
            raise ValueError(f"invalid params for {m['function']}: {exc}") from None


GROUND_TRUTH = {
    "original": "present",
    "reference_a": "absent",
    "reference_b": "absent",
    "unchanged_control": "present",
}


def ground_truth(condition: str) -> str:
    """Known influence of the forget set on a condition's model.

    Fine-tuning and all configured unlearning methods are objects of study: "unknown".
    """
    if condition.startswith("finetune_") or condition not in GROUND_TRUTH and not condition.endswith("_stress"):
        return "unknown"
    if condition.endswith("_stress"):
        return "present_amplified"
    return GROUND_TRUTH[condition]


def controlled_config_from_dict(raw: dict[str, Any]) -> ControlledConfig:
    raw = dict(raw)
    data = _build(DataConfig, raw.pop("data", {}) or {}, "data")
    model = _build(ModelConfig, raw.pop("model", {}) or {}, "model")
    un = dict(raw.pop("unlearning", {}) or {})
    if "finetune_epochs" in un:
        un["finetune_epochs"] = tuple(un["finetune_epochs"])
    if "methods" in un:
        un["methods"] = tuple(dict(m) for m in (un["methods"] or []))
    unlearning = _build(UnlearningConfig, un, "unlearning")
    if isinstance(data.forget_class_weights, list):
        from dataclasses import replace

        data = replace(data, forget_class_weights=tuple(data.forget_class_weights))
    audit = _build(AuditConfig, raw.pop("audit", {}) or {}, "audit")
    cfg = _build(
        ControlledConfig,
        {**raw, "data": data, "model": model, "unlearning": unlearning, "audit": audit},
        "top level",
    )
    cfg.validate()
    return cfg


def load_controlled_config(path: str | Path) -> ControlledConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return controlled_config_from_dict(raw)


def replicate_seeds(base_seed: int, replicates: int) -> list[dict[str, int]]:
    """Independent seeds per replicate via SeedSequence.spawn (stable prefix: replicate r
    gets the same seeds regardless of the total number of replicates)."""
    # Appending names keeps earlier seeds unchanged (generate_state is prefix-stable).
    names = ("split", "original", "reference_a", "reference_b", "stress", "finetune", "unlearn")
    out = []
    for child in np.random.SeedSequence(base_seed).spawn(replicates):
        state = child.generate_state(len(names))
        out.append({n: int(v) for n, v in zip(names, state)})
    return out


def _fit(cfg: ModelConfig, X, y, idx, seed):
    c0 = time.process_time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model, seconds = train_model(cfg, X, y, idx, seed)
    clf = model.named_steps["clf"]
    out = {
        "fit_seconds": seconds,
        "fit_cpu_seconds": time.process_time() - c0,  # unaffected by machine sleep
        "n_iter": int(clf.n_iter_),
        "hit_max_iter": bool(clf.n_iter_ >= clf.max_iter),
        "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
    }
    for attr, key in (
        ("circuit_evals_", "circuit_evals"),
        ("gradient_evals_", "gradient_evals"),
        ("n_trainable_params_", "n_trainable_params"),
        ("backend_used_", "backend_used"),
        ("cudaq_target_", "cudaq_target"),
        ("cache_hits_", "cache_hits"),
        ("cache_misses_", "cache_misses"),
    ):
        if hasattr(clf, attr):
            val = getattr(clf, attr)
            out[key] = int(val) if isinstance(val, (int, np.integer)) else val
    return model, out


def _per_class(y_true, y_pred, labels) -> dict:
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()}


def run_replicate(cfg: ControlledConfig, X, y, labels, r: int, seeds: dict, run_dir: Path):
    """Train all conditions for one replicate and return one result row per condition."""
    splits = make_splits(y, cfg.data, seeds["split"])
    rep_dir = run_dir / "replicates" / f"r{r:03d}"
    rep_dir.mkdir(parents=True, exist_ok=False)
    save_splits(splits, rep_dir / "splits.npz")
    forbidden = np.concatenate([splits.test, splits.audit_cal, splits.audit_eval])
    factor = cfg.unlearning.duplicate_factor
    stress_idx = np.concatenate([splits.retain, np.repeat(splits.forget, factor)])

    models: dict[str, Any] = {}
    info: dict[str, dict] = {}
    train_sets = {
        "original": splits.train,
        "reference_a": splits.retain,
        "reference_b": splits.retain,
        f"dup{factor}_stress": stress_idx,
    }
    seed_of = {"original": seeds["original"], "reference_a": seeds["reference_a"],
               "reference_b": seeds["reference_b"], f"dup{factor}_stress": seeds["stress"]}
    for name, idx in train_sets.items():
        # Leakage guards (explicit errors, not asserts, so they survive `python -O`):
        # no model ever trains on test/audit; references never on forget.
        if np.intersect1d(idx, forbidden).size:
            raise LeakageError(f"{name}: training indices overlap test/audit splits")
        if name.startswith("reference") and np.intersect1d(idx, splits.forget).size:
            raise LeakageError(f"{name}: reference training indices overlap the forget set")
        models[name], info[name] = _fit(cfg.model, X, y, idx, seed_of[name])
        info[name].update(trained_on_indices_sha256=index_hash(idx), n_train=int(len(idx)),
                          seed=seed_of[name])

    models["unchanged_control"] = unchanged_control(models["original"])
    info["unchanged_control"] = {"fit_seconds": 0.0, "fit_cpu_seconds": 0.0, "algorithm": "none",
                                 "is_control": True,
                                 "derived_from": "original"}
    for k in cfg.unlearning.finetune_epochs:
        name = f"finetune_k{k}"
        c0 = time.process_time()
        models[name], ft = finetune(models["original"], X, y, splits.retain, k, seeds["finetune"])
        info[name] = {**ft, "fit_cpu_seconds": time.process_time() - c0,
                      "algorithm": "finetune_on_retain", "derived_from": "original",
                      "seed": seeds["finetune"],
                      "finetuned_on_indices_sha256": index_hash(splits.retain)}

    if cfg.unlearning.methods:
        from . import gradient_unlearning  # imported lazily; only needed for these methods

        for spec in cfg.unlearning.methods:
            # Name is allow-listed against gradient_unlearning.METHODS at config load (QA-2);
            # resolved here via the module attribute.
            fn = getattr(gradient_unlearning, spec["function"], None)
            if fn is None or not callable(fn):
                raise ValueError(f"unknown unlearning function {spec['function']!r}")
            name = spec["name"]
            t_m, c_m = time.perf_counter(), time.process_time()
            models[name], m_info = fn(models["original"], X, y, splits.retain, splits.forget,
                                      seeds["unlearn"], **dict(spec.get("params", {})))
            info[name] = {"fit_seconds": time.perf_counter() - t_m,
                          "fit_cpu_seconds": time.process_time() - c_m, **m_info,
                          "algorithm": spec["function"], "derived_from": "original",
                          "seed": seeds["unlearn"], "hyperparameters": dict(spec.get("params", {}))}

    proba = {name: aligned_proba(m, X, labels) for name, m in models.items()}
    sets = {"retain": splits.retain, "forget": splits.forget, "test": splits.test}

    rows = []
    orig_acc: dict[str, float] = {}
    for name in cfg.conditions:
        p = proba[name]
        row: dict[str, Any] = {
            "replicate": r, "condition": name, "status": "ok",
            "ground_truth_influence": ground_truth(name),
            "split_sha256": splits.hash(), "seeds": seeds, **{f"info_{k}": v for k, v in info[name].items()},
        }
        for split, idx in sets.items():
            m = classification_metrics(y[idx], p[idx], labels)
            for key in ("accuracy", "macro_f1", "log_loss"):
                row[f"{split}_{key}"] = m[key]
            if split in ("forget", "test"):
                y_pred = labels[np.argmax(p[idx], axis=1)]
                row[f"{split}_per_class"] = _per_class(y[idx], y_pred, labels)

        if name == "original":
            orig_acc = {"test": row["test_accuracy"], "retain": row["retain_accuracy"]}
        row["utility_gate"] = _utility_gate(name, row, orig_acc, info[name])

        loss = per_sample_loss(p, y, labels)
        member, cal, ev = loss[splits.forget], loss[splits.audit_cal], loss[splits.audit_eval]
        row["extreme_forget_loss"] = _extreme_forget_flag(member, cal)
        row["forget_mean_loss"] = float(member.mean())
        row["audit_eval_mean_loss"] = float(ev.mean())
        row["forget_mean_true_conf"] = float(np.exp(-member).mean())
        row["mia_auc"] = membership_auc(member, ev)
        test = member_test(member, ev)
        row["mia_p_value"] = test["p_value"]
        row["mia_flagged"] = bool(test["p_value"] < cfg.audit.alpha)
        thr = calibrate_threshold(cal, cfg.audit.sample_fpr)
        att = threshold_attack(thr, member, ev)
        row["attack_threshold"], row["attack_tpr"], row["attack_fpr"] = att["threshold"], att["tpr"], att["fpr"]
        row["attack_nominal_fpr"] = nominal_fpr(len(cal), cfg.audit.sample_fpr)
        row["frac_zero_loss_forget"] = float(np.mean(member == 0.0))

        if cfg.audit.protocol == "m3_holm_two_family_v1":
            perm_seed = [seeds["split"], 7]  # shared by all conditions of the replicate
            fam = audit_family.audit(
                member, ev, cal, y[splits.forget], y[splits.audit_eval], seed=perm_seed,
                n_perm=cfg.audit.n_permutations, stratify=cfg.audit.stratify_by_class)
            row["family_verdict"] = fam.verdict
            row["family_perm_seed"] = perm_seed
            row["family_p_under"] = fam.p_under
            row["family_p_over"] = fam.p_over
            row["family_holm_under"] = fam.holm_under
            row["family_holm_over"] = fam.holm_over
            row["family_effects"] = fam.effects
            row["family_diagnostics"] = fam.diagnostics
            row["audit_outcome"] = (UTILITY_FAILURE if row["utility_gate"]["failed"] else fam.verdict)

        if cfg.audit.reference_calibrated_family and name != AUDITOR_REFERENCE:
            # d_i: audited loss minus the auditor reference's loss on the same sample. Under
            # H0 (audited model and auditor reference both depend on the data only through
            # retain), d is within-class exchangeable over forget u audit -> exact test.
            d = loss - per_sample_loss(proba[AUDITOR_REFERENCE], y, labels)
            rc_seed = [seeds["split"], 13]
            rc = audit_family.audit(
                d[splits.forget], d[splits.audit_eval], d[splits.audit_cal],
                y[splits.forget], y[splits.audit_eval], seed=rc_seed,
                n_perm=cfg.audit.n_permutations, stratify=cfg.audit.stratify_by_class)
            row["rc_verdict"] = rc.verdict
            row["rc_perm_seed"] = rc_seed
            row["rc_p_under"] = rc.p_under
            row["rc_p_over"] = rc.p_over
            row["rc_holm_under"] = rc.holm_under
            row["rc_holm_over"] = rc.holm_over
            row["rc_effects"] = rc.effects

        if name != REFERENCE:
            ref = proba[REFERENCE]
            ref_loss = per_sample_loss(ref, y, labels)
            for split in ("forget", "test"):
                idx = sets[split]
                row[f"{split}_agreement_vs_ref"] = prediction_agreement(p[idx], ref[idx])
                row[f"{split}_tv_vs_ref"] = mean_total_variation(p[idx], ref[idx])
                row[f"{split}_abs_loss_diff_vs_ref"] = float(np.abs(loss[idx] - ref_loss[idx]).mean())

        if cfg.save_checkpoints and name != "unchanged_control":
            meta = save_checkpoint(models[name], rep_dir / f"{name}.joblib",
                                   {"condition": name, "replicate": r, **info[name]})
            row["checkpoint_sha256"] = meta["sha256"]
        rows.append(row)
    if cfg.save_checkpoints:
        uc = next(x for x in rows if x["condition"] == "unchanged_control")
        orig = next(x for x in rows if x["condition"] == "original")
        # The control is the original model; it is not stored twice.
        uc["checkpoint_sha256"] = orig["checkpoint_sha256"]
    return splits, rows


SUMMARY_METRICS = (
    "retain_accuracy", "forget_accuracy", "test_accuracy", "test_macro_f1",
    "forget_mean_loss", "audit_eval_mean_loss", "forget_mean_true_conf",
    "mia_auc", "attack_tpr", "attack_fpr",
    "forget_agreement_vs_ref", "forget_tv_vs_ref", "forget_abs_loss_diff_vs_ref",
    "test_agreement_vs_ref", "test_tv_vs_ref", "info_fit_seconds", "info_fit_cpu_seconds",
    "info_circuit_evals", "info_gradient_evals",
)
PAIRED_VS_REFERENCE = ("forget_accuracy", "forget_mean_loss", "mia_auc", "attack_tpr")
PAIRED_VS_REFERENCE_B = ("forget_tv_vs_ref", "forget_abs_loss_diff_vs_ref", "forget_agreement_vs_ref")


def summarize(cfg: ControlledConfig, rows: list[dict]) -> dict:
    ok = [x for x in rows if x.get("status") == "ok"]
    failed = sorted({x["replicate"] for x in rows if x.get("status") != "ok"})
    reps = sorted({x["replicate"] for x in ok} - set(failed))
    by = {(x["replicate"], x["condition"]): x for x in ok if x["replicate"] in reps}
    B = cfg.bootstrap_samples
    if not reps:
        return {
            "n_replicates_ok": 0,
            "failed_replicates": failed,
            "protocol": cfg.audit.protocol,
            "per_condition": {},
            "validation": {},
            "note": "No replicate completed successfully; nothing to summarise.",
        }

    def stat(values):
        v = np.asarray(values, dtype=float)
        lo, hi = bootstrap_mean_ci(v, n_boot=B, seed=0)
        out = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
               "ci95": [lo, hi], "n": int(len(v))}
        if len(v) > 1:
            # Student-t interval: primary for means of replicate quantities under the M3
            # protocol (the percentile bootstrap "ci95" under-covers at small n).
            out["ci95_t"] = list(audit_family.t_interval(v)) if v.std() > 0 else [float(v.mean())] * 2
        return out

    per_condition = {}
    for c in cfg.conditions:
        cond_rows = [by[(r, c)] for r in reps]
        entry = {"ground_truth_influence": ground_truth(c)}
        for m in SUMMARY_METRICS:
            if m in cond_rows[0]:
                entry[m] = stat([x[m] for x in cond_rows])
        k = sum(x["mia_flagged"] for x in cond_rows)
        lo, hi = wilson_interval(k, len(cond_rows))
        entry["mia_flag_rate"] = {"k": k, "n": len(cond_rows), "rate": k / len(cond_rows),
                                  "wilson95": [lo, hi]}
        if c != REFERENCE:
            entry["paired_minus_reference_a"] = {
                m: stat([by[(r, c)][m] - by[(r, REFERENCE)][m] for r in reps])
                for m in PAIRED_VS_REFERENCE
            }
        if c not in (REFERENCE, "reference_b"):
            entry["paired_minus_reference_b_distance"] = {
                m: stat([by[(r, c)][m] - by[(r, "reference_b")][m] for r in reps])
                for m in PAIRED_VS_REFERENCE_B
            }
        if cfg.audit.protocol == "m3_holm_two_family_v1":
            entry["family"] = _family_rates(cond_rows)
            entry["outcome"] = _outcome_rates(cond_rows)
        if cfg.audit.reference_calibrated_family and c != AUDITOR_REFERENCE:
            entry["rc_family"] = _family_rates(cond_rows, prefix="rc")
        per_condition[c] = entry

    absent = [c for c in cfg.conditions if ground_truth(c) == "absent"]
    present = [c for c in cfg.conditions if ground_truth(c).startswith("present")]
    family_validation = None
    if cfg.audit.protocol == "m3_holm_two_family_v1":
        family_validation = _family_validation(per_condition, [by[(r, REFERENCE)] for r in reps])
        if cfg.audit.reference_calibrated_family:
            fr = per_condition[REFERENCE]["rc_family"]["any_non_none"]
            family_validation["reference_calibrated"] = {
                "criterion": "one-sided Clopper-Pearson 95% upper bound of reference_a RC "
                             "false-verdict rate < 0.10 (auditor reference = reference_b)",
                "reference_a_false_verdict": fr,
                "criterion_met": bool(fr["cp_one_sided_upper95"] < 0.10),
            }
    return {
        "n_replicates_ok": len(reps),
        "failed_replicates": failed,
        "protocol": cfg.audit.protocol,
        "family_validation": family_validation,
        "alpha": cfg.audit.alpha,
        "sample_fpr_target": cfg.audit.sample_fpr,
        "per_condition": per_condition,
        "validation": {
            "false_positive_rate_on_absent": {c: per_condition[c]["mia_flag_rate"] for c in absent},
            "detection_rate_on_present": {c: per_condition[c]["mia_flag_rate"] for c in present},
            # The null check for the sample-level attack: on a model that never saw the
            # forget set, the fraction of forget samples flagged should be ~ nominal FPR.
            "sample_attack_tpr_on_forget_for_absent": {
                c: per_condition[c]["attack_tpr"] for c in absent
            },
            # FPR on audit_eval only confirms the threshold calibration (non-members for
            # every condition); it says nothing about membership.
            "sample_attack_fpr_on_audit_eval": {
                c: per_condition[c]["attack_fpr"] for c in cfg.conditions
            },
            "nominal_sample_fpr": ok[0]["attack_nominal_fpr"] if ok else None,
            "dependence_notes": [
                "unchanged_control is the original model: identical outputs, not independent evidence.",
                "reference_a and reference_b share retain/forget/audit sets within a replicate: "
                "do not pool them as independent trials.",
                "finetune_k* conditions all derive from the same original model per replicate.",
            ],
        },
        "note": (
            "Rates and intervals are conditional on the digits dataset, this MLP, these split "
            "sizes and this design. Failure to flag membership is not evidence of forgetting. "
            "Percentile bootstrap intervals under-cover for small n (e.g. n=5): treat as descriptive."
        ),
    }


VERDICTS = (audit_family.VERDICT_UNDER, audit_family.VERDICT_OVER,
            audit_family.VERDICT_BOTH, audit_family.VERDICT_NONE)
UTILITY_FAILURE = "FAILED_UTILITY"
OUTCOMES = (UTILITY_FAILURE,) + VERDICTS


def _outcome_rates(cond_rows: list[dict]) -> dict:
    """Pre-specified per-model outcome (protocol amendment A3): FAILED_UTILITY overrides the
    verdict for gated conditions; divergence and extreme-loss flags are reported alongside."""
    n = len(cond_rows)
    out = {o: _rate(sum(x.get("audit_outcome") == o for x in cond_rows), n) for o in OUTCOMES}
    out["diverged"] = _rate(sum(bool(x["utility_gate"]["diverged"]) for x in cond_rows), n)
    out["utility_gate_failed"] = _rate(sum(bool(x["utility_gate"]["failed"]) for x in cond_rows), n)
    out["extreme_forget_loss_flag"] = _rate(sum(bool(x["extreme_forget_loss"]["flag"]) for x in cond_rows), n)
    return out


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    cp_lo, cp_hi = audit_family.clopper_pearson_interval(k, n)
    from scipy import stats as _st

    cp_upper_one_sided = 1.0 if k == n else float(_st.beta.ppf(0.95, k + 1, n - k))
    return {"k": k, "n": n, "rate": k / n, "wilson95": [lo, hi],
            "clopper_pearson95": [cp_lo, cp_hi], "cp_one_sided_upper95": cp_upper_one_sided}


def _family_rates(cond_rows: list[dict], prefix: str = "family") -> dict:
    n = len(cond_rows)
    out = {"verdicts": {v: _rate(sum(x[f"{prefix}_verdict"] == v for x in cond_rows), n) for v in VERDICTS}}
    out["any_non_none"] = _rate(sum(x[f"{prefix}_verdict"] != audit_family.VERDICT_NONE for x in cond_rows), n)
    for fam in ("under", "over"):
        out[f"holm_{fam}_rejects"] = _rate(
            sum(any(v["reject"] for v in x[f"{prefix}_holm_{fam}"].values()) for x in cond_rows), n)
    if prefix != "family":
        return out
    out["option_minP_any_non_none"] = _rate(
        sum(x["family_diagnostics"]["option_minP_verdict"] != audit_family.VERDICT_NONE
            for x in cond_rows), n)
    return out


def _family_validation(per_condition: dict, ref_rows: list[dict]) -> dict:
    """Pre-specified validity check (protocol section 7.2) plus uniformity diagnostics."""
    from scipy import stats as _st

    fr = per_condition[REFERENCE]["family"]["any_non_none"]
    ks = {}
    for stat_name in ("mw_rank", "capped_mean"):
        for fam in ("under", "over"):
            p = [x[f"family_p_{fam}"][stat_name] for x in ref_rows]
            ks[f"{stat_name}_{fam}"] = float(_st.kstest(p, "uniform").pvalue) if len(p) > 1 else None
    return {
        "criterion": "one-sided Clopper-Pearson 95% upper bound of reference_a false-verdict rate < 0.10",
        "reference_a_false_verdict": fr,
        "criterion_met": bool(fr["cp_one_sided_upper95"] < 0.10),
        "reference_b_false_verdict_replication": per_condition["reference_b"]["family"]["any_non_none"],
        "ks_uniformity_reference_a_pvalues": ks,
        "note": "T3 (high_tail) is discrete and conservative; its p-values are not uniform by design.",
    }


def _replicate_job(job):
    """Top-level (picklable) worker: one replicate in a subprocess, BLAS limited to 1 thread."""
    cfg, r, s, run_dir = job
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        X, y = load_dataset(cfg.data.name)
        return _run_one(cfg, X, y, np.unique(y), r, s, Path(run_dir))


def _run_one(cfg, X, y, labels, r, s, run_dir):
    t_rep, c_rep = time.perf_counter(), time.process_time()
    try:
        splits, rep_rows = run_replicate(cfg, X, y, labels, r, s, run_dir)
        entry = {"replicate": r, "seeds": s, "split_sha256": splits.hash(),
                 "sizes": {k: int(len(v)) for k, v in splits.as_dict().items()},
                 "status": "ok"}
    except Exception as exc:  # record, never silently drop
        rep_rows = [{"replicate": r, "status": "failed", "error": repr(exc),
                     "traceback": traceback.format_exc()}]
        entry = {"replicate": r, "seeds": s, "status": "failed", "error": repr(exc)}
    entry["seconds"] = time.perf_counter() - t_rep
    entry["cpu_seconds"] = time.process_time() - c_rep  # wall time includes any machine sleep
    return entry, rep_rows


class _KeepAwake:
    """Ask Windows not to idle-sleep while a run is in progress (no-op elsewhere).
    Uses SetThreadExecutionState; the request ends when the run ends. Changes no settings."""
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __enter__(self):
        self.active = False
        if os.name == "nt":
            try:
                import ctypes

                self._k = ctypes.windll.kernel32
                self.active = bool(self._k.SetThreadExecutionState(
                    self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED))
            except Exception:  # best effort only; never fails a run
                self.active = False
        return self

    def __exit__(self, *exc):
        if self.active:
            self._k.SetThreadExecutionState(self.ES_CONTINUOUS)
        return False


RESERVED_CONFIRMATORY_SEEDS = (0, 1, 2)
FREEZE_FILE = Path(__file__).resolve().parents[2] / "docs" / "methodology" / "statistics" / "PROTOCOL_FREEZE.json"


def check_confirmatory_freeze(cfg: ControlledConfig, freeze_file: Path = FREEZE_FILE) -> dict:
    """A confirmatory run requires a freeze record whose protocol hash and config hash match."""
    import hashlib

    if not freeze_file.exists():
        raise RuntimeError(f"protocol not frozen: {freeze_file} missing")
    rec = json.loads(freeze_file.read_text(encoding="utf-8"))
    proto = freeze_file.parent / rec["protocol_file"]
    actual = hashlib.sha256(proto.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if actual != rec["protocol_sha256"]:
        raise RuntimeError("frozen protocol file has changed since the freeze")
    if cfg.hash() not in rec["config_sha256"].values():
        raise RuntimeError(f"config {cfg.name} (sha {cfg.hash()[:12]}) is not in the freeze record")
    return rec


def run_controlled(cfg: ControlledConfig, run_dir: str | Path | None = None,
                   workers: int = 1, single_thread: bool = False,
                   confirmatory: bool = False) -> Path:
    """Run all replicates. workers > 1 runs replicates in subprocesses, each with BLAS
    limited to one thread; single_thread=True applies the same limit in-process, so serial
    and parallel runs give identical numbers."""
    t0 = time.perf_counter()
    cfg_hash = cfg.hash()
    freeze = None
    if cfg.base_seed in RESERVED_CONFIRMATORY_SEEDS:
        if not confirmatory:
            raise RuntimeError(f"base_seed {cfg.base_seed} is reserved for confirmatory runs "
                               "(DECISION_LOG D1/D8); pass confirmatory=True / --confirmatory")
        freeze = check_confirmatory_freeze(cfg)
    elif confirmatory:
        raise RuntimeError("--confirmatory is only valid with a reserved base_seed")
    if run_dir is None:
        run_dir = new_run_dir(cfg.output_dir, cfg.name, cfg_hash)
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=True), encoding="utf-8")

    X, y = load_dataset(cfg.data.name)
    labels = np.unique(y)
    seeds = replicate_seeds(cfg.base_seed, cfg.replicates)
    manifest = {
        "created_utc": utc_timestamp(),
        "config": cfg.to_dict(),
        "config_sha256": cfg_hash,
        "code_sha256": code_sha256(),
        "environment": environment_info(),
        "dataset": {"name": cfg.data.name, "n_samples": int(len(y)), "sha256": dataset_hash(X, y)},
        "conditions": {c: ground_truth(c) for c in cfg.conditions},
        "execution": {"workers": workers, "blas_threads_limited_to_1": bool(workers > 1 or single_thread),
                      "keep_awake_requested": os.name == "nt"},
        "confirmatory_freeze": freeze,
        "replicates": [],
    }
    rows: list[dict] = []
    awake = _KeepAwake().__enter__()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_replicate_job, [(cfg, r, s, str(run_dir)) for r, s in enumerate(seeds)])
    else:
        pool = None
        if single_thread:
            from threadpoolctl import threadpool_limits

            limiter = threadpool_limits(1)
        results = (_run_one(cfg, X, y, labels, r, s, run_dir) for r, s in enumerate(seeds))
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as out:
        for r, (entry, rep_rows) in enumerate(results):  # map() preserves replicate order
            manifest["replicates"].append(entry)
            for row in rep_rows:
                out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
            rows.extend(rep_rows)
            print(f"[controlled] replicate {r + 1}/{cfg.replicates} {entry['status']} "
                  f"({entry['seconds']:.1f}s)", flush=True)
    if pool is not None:
        pool.shutdown()
    elif single_thread:
        limiter.unregister()
    awake.__exit__(None, None, None)

    manifest["total_seconds"] = time.perf_counter() - t0
    write_json(run_dir / "manifest.json", manifest)  # provenance first, even if summarize fails
    summary = summarize(cfg, rows)
    summary["total_seconds"] = time.perf_counter() - t0
    write_json(run_dir / "summary.json", summary)
    print(f"[controlled] wrote {run_dir} ({summary['n_replicates_ok']} ok, "
          f"{len(summary['failed_replicates'])} failed, {summary['total_seconds']:.0f}s)")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", default=None, help="explicit output dir (must not exist)")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel replicate processes (BLAS limited to 1 thread each)")
    p.add_argument("--single-thread", action="store_true",
                   help="limit BLAS to 1 thread in-process (numbers match --workers > 1)")
    p.add_argument("--confirmatory", action="store_true",
                   help="required for reserved base seeds; checks the protocol freeze record")
    args = p.parse_args(argv)
    run_controlled(load_controlled_config(args.config), args.run_dir,
                   workers=args.workers, single_thread=args.single_thread,
                   confirmatory=args.confirmatory)


if __name__ == "__main__":
    main()
