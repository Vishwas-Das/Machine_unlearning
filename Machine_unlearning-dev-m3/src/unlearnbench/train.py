"""Train original (full train set) and reference (retain set only) models.

Usage:
    python -m unlearnbench.train --config configs/digits_mlp_random.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np
import yaml
from sklearn.exceptions import ConvergenceWarning

from .checkpoint import save_checkpoint
from .config import ExperimentConfig, load_config
from .data import index_hash, load_dataset, make_splits, save_splits
from .models import train_model
from .runlog import code_sha256, environment_info, new_run_dir, utc_timestamp, write_json

# role -> name of the split the model is trained on
ROLES = {"original": "train", "reference": "retain"}


def dataset_hash(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(y, dtype="<i8").tobytes())
    return h.hexdigest()


def _convergence(model) -> dict:
    clf = model.named_steps["clf"]
    n_iter = int(np.max(clf.n_iter_))
    return {"n_iter": n_iter, "max_iter": int(clf.max_iter), "hit_max_iter": n_iter >= clf.max_iter}


def run_training(cfg: ExperimentConfig, run_dir: str | Path | None = None) -> Path:
    t0 = time.perf_counter()
    cfg_hash = cfg.hash()
    if run_dir is None:
        run_dir = new_run_dir(cfg.output_dir, cfg.name, cfg_hash)
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=True), encoding="utf-8"
    )

    X, y = load_dataset(cfg.data.name)
    splits = make_splits(y, cfg.data, cfg.split_seed)
    save_splits(splits, run_dir / "splits.npz")
    labels = np.unique(y)

    models = []
    for seed in cfg.model_seeds:
        for role, split_name in ROLES.items():
            idx = getattr(splits, split_name)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model, fit_seconds = train_model(cfg.model, X, y, idx, seed)
            conv = _convergence(model)
            conv["convergence_warning"] = any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )
            rel = Path("checkpoints") / f"{role}_seed{seed}.joblib"
            meta = save_checkpoint(
                model,
                run_dir / rel,
                {
                    "role": role,
                    "seed": seed,
                    "trained_on": split_name,
                    "n_train": int(len(idx)),
                    "train_indices_sha256": index_hash(idx),
                    "fit_seconds": fit_seconds,
                    **conv,
                },
            )
            models.append({**meta, "path": rel.as_posix()})
            print(
                f"[train] {role:9s} seed={seed} n_train={len(idx)} "
                f"fit={fit_seconds:.2f}s n_iter={conv['n_iter']}"
                + (" (hit max_iter)" if conv["hit_max_iter"] else "")
                + (" [ConvergenceWarning]" if conv["convergence_warning"] else "")
            )

    manifest = {
        "created_utc": utc_timestamp(),
        "config": cfg.to_dict(),
        "config_sha256": cfg_hash,
        "code_sha256": code_sha256(),
        "environment": environment_info(),
        "dataset": {
            "name": cfg.data.name,
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "labels": labels.tolist(),
            "sha256": dataset_hash(X, y),
        },
        "splits": {
            "path": "splits.npz",
            "sha256": splits.hash(),
            "sizes": {k: int(len(v)) for k, v in splits.as_dict().items()},
            "class_counts": {
                k: np.bincount(y[v], minlength=len(labels)).tolist()
                for k, v in splits.as_dict().items()
            },
        },
        "models": models,
        "train_seconds_total": time.perf_counter() - t0,
    }
    write_json(run_dir / "manifest.json", manifest)
    print(f"[train] wrote {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, help="experiment YAML")
    p.add_argument("--run-dir", default=None, help="explicit output dir (must not exist)")
    args = p.parse_args(argv)
    run_training(load_config(args.config), args.run_dir)


if __name__ == "__main__":
    main()
