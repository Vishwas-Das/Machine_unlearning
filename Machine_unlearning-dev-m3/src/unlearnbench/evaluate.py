"""Evaluate the checkpoints of a training run. Reads only what is on disk.

Usage:
    python -m unlearnbench.evaluate --run-dir runs/<run>
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .checkpoint import load_checkpoint
from .config import config_from_dict
from .data import index_hash, load_dataset, load_splits
from .metrics import (
    aligned_proba,
    classification_metrics,
    mean_std,
    mean_total_variation,
    prediction_agreement,
)
from .runlog import code_sha256, environment_info, read_json, utc_timestamp, write_json
from .train import ROLES, dataset_hash

EVAL_SPLITS = ("retain", "forget", "test")
SCALAR_METRICS = ("accuracy", "macro_f1", "log_loss")


def run_evaluation(run_dir: str | Path) -> dict:
    t0 = time.perf_counter()
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "manifest.json")

    cfg = config_from_dict(manifest["config"])
    if cfg.hash() != manifest["config_sha256"]:
        raise RuntimeError("config hash mismatch: manifest config was modified")

    X, y = load_dataset(cfg.data.name)
    if dataset_hash(X, y) != manifest["dataset"]["sha256"]:
        raise RuntimeError("dataset differs from the one used for training")
    labels = np.asarray(manifest["dataset"]["labels"], dtype=np.int64)

    splits = load_splits(run_dir / manifest["splits"]["path"])
    if splits.hash() != manifest["splits"]["sha256"]:
        raise RuntimeError("splits.npz does not match manifest hash")
    splits.validate(len(y))

    eval_sets = {name: getattr(splits, name) for name in EVAL_SPLITS}
    if cfg.data.forget_mode == "class":
        # A reference model that never saw the forgotten class cannot predict it, so pooled
        # test accuracy mixes "class removed" with "performance on other classes". Report both.
        in_class = y[splits.test] == cfg.data.forget_class
        eval_sets["test_forgotten_class"] = splits.test[in_class]
        eval_sets["test_other_classes"] = splits.test[~in_class]

    # per_seed[seed][role][split] -> metrics; proba kept for comparisons
    per_seed: dict[int, dict] = defaultdict(dict)
    proba: dict[tuple[int, str, str], np.ndarray] = {}
    for entry in manifest["models"]:
        # Role and seed come from the hashed manifest, not the editable sidecar.
        seed, role = int(entry["seed"]), entry["role"]
        if role not in ROLES:
            raise RuntimeError(f"unknown role {role!r} in manifest")
        if role in per_seed[seed]:
            raise RuntimeError(f"duplicate checkpoint for seed={seed} role={role}")
        model, meta = load_checkpoint(run_dir / entry["path"], expected_sha256=entry["sha256"])
        if (int(meta["seed"]), meta["role"]) != (seed, role):
            raise RuntimeError(f"{entry['path']}: sidecar seed/role disagree with manifest")
        train_idx = getattr(splits, ROLES[role])
        if meta["train_indices_sha256"] != index_hash(train_idx):
            raise RuntimeError(f"{entry['path']}: not trained on the '{ROLES[role]}' split")
        if model.named_steps["scaler"].n_samples_seen_ != len(train_idx):
            raise RuntimeError(f"{entry['path']}: scaler sample count != '{ROLES[role]}' size")
        per_seed[seed][role] = {}
        for split, idx in eval_sets.items():
            p = aligned_proba(model, X[idx], labels)
            proba[(seed, role, split)] = p
            per_seed[seed][role][split] = classification_metrics(y[idx], p, labels)

    for seed, roles in per_seed.items():
        if set(roles) != set(ROLES):
            raise RuntimeError(f"seed {seed}: expected roles {sorted(ROLES)}, got {sorted(roles)}")
    if sorted(per_seed) != sorted(cfg.model_seeds):
        raise RuntimeError("checkpoint seeds do not match config model_seeds")

    comparisons: dict[int, dict] = {}
    for seed in per_seed:
        comparisons[seed] = {}
        for split in eval_sets:
            pa, pb = proba[(seed, "original", split)], proba[(seed, "reference", split)]
            comparisons[seed][split] = {
                "prediction_agreement": prediction_agreement(pa, pb),
                "mean_total_variation": mean_total_variation(pa, pb),
                "accuracy_gap_original_minus_reference": (
                    per_seed[seed]["original"][split]["accuracy"]
                    - per_seed[seed]["reference"][split]["accuracy"]
                ),
            }

    seeds = sorted(per_seed)
    summary = {
        role: {
            split: {m: mean_std([per_seed[s][role][split][m] for s in seeds]) for m in SCALAR_METRICS}
            for split in eval_sets
        }
        for role in ("original", "reference")
    }
    comparison_summary = {
        split: {
            k: mean_std([comparisons[s][split][k] for s in seeds])
            for k in comparisons[seeds[0]][split]
        }
        for split in eval_sets
    }

    result = {
        "evaluated_utc": utc_timestamp(),
        "run_dir": run_dir.name,
        "config_sha256": manifest["config_sha256"],
        "splits_sha256": manifest["splits"]["sha256"],
        "eval_code_sha256": code_sha256(),
        "train_code_sha256": manifest.get("code_sha256"),
        "eval_environment": environment_info(),
        "eval_splits": {k: int(len(v)) for k, v in eval_sets.items()},
        "seeds": seeds,
        "note": (
            "Comparison metrics measure output similarity between the original and the "
            "retrained reference model. They are descriptive only and are not evidence of forgetting."
        ),
        "per_seed": {str(s): per_seed[s] for s in seeds},
        "comparisons_per_seed": {str(s): comparisons[s] for s in seeds},
        "summary": summary,
        "comparison_summary": comparison_summary,
        "eval_seconds": time.perf_counter() - t0,
    }
    write_json(run_dir / "metrics.json", result)
    print(format_summary(result))
    return result


def format_summary(result: dict) -> str:
    n = len(result["seeds"])
    lines = [f"Run {result['run_dir']}  (mean +/- sample std over {n} model seed(s))", ""]
    lines.append(f"{'model':10s} {'split':20s} " + " ".join(f"{m:>17s}" for m in SCALAR_METRICS))
    for role, by_split in result["summary"].items():
        for split, ms in by_split.items():
            cells = " ".join(f"{ms[m]['mean']:>9.4f} +/- {ms[m]['std']:.4f}" for m in SCALAR_METRICS)
            lines.append(f"{role:10s} {split:20s} {cells}")
    lines += ["", "original vs reference:"]
    for split, ms in result["comparison_summary"].items():
        cells = "  ".join(f"{k}={v['mean']:.4f}+/-{v['std']:.4f}" for k, v in ms.items())
        lines.append(f"  {split:20s} {cells}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run-dir", required=True)
    run_evaluation(p.parse_args(argv).run_dir)


if __name__ == "__main__":
    main()
