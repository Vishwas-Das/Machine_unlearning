"""Milestone-3 EXPLORATORY hyperparameter sweep for gradient-based unlearning methods.

Usage (from the repository root):
    python experiments/m3_unlearning_sweep.py --method all
    python experiments/m3_unlearning_sweep.py --method scrub --replicates 2

Seed registry (binding): base_seed 0 is reserved for the confirmatory run; 1000 and 2000 are used
elsewhere; this sweep accepts base seeds in [3000, 3999] only. The audit_cal / audit_eval splits are
never read. The selection criterion is fixed in docs/methodology/UNLEARNING_METHODS.md and
implemented in `select()` below.

Outputs (gitignored): runs/m3_sweep_<method>/{manifest.json, results.jsonl, summary.json, table.md}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from unlearnbench import gradient_unlearning as gu
from unlearnbench import mlp_numpy as mn
from unlearnbench.controlled import load_controlled_config, replicate_seeds
from unlearnbench.data import index_hash, load_dataset, make_splits
from unlearnbench.models import train_model
from unlearnbench.runlog import code_sha256, environment_info, utc_timestamp, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "controlled" / "digits_mlp.yaml"

# Small grids. Pre-sweep smoke runs on seed 3001 only were used to set the ranges.
GRIDS: dict[str, list[dict]] = {
    "neggrad_plus": [
        {"beta": b, "epochs": e, "lr": 1e-3} for b in (0.8, 0.9, 0.95, 0.98) for e in (2, 5)
    ],
    "gradient_ascent": [{"epochs": e, "lr": 1e-3} for e in (1, 2, 3, 5)],
    "scrub": (
        [{"max_epochs": m, "epochs": e, "lr": lr, "forget_batch_size": 8, "temperature": 4.0}
         for (m, e) in ((2, 4), (3, 5)) for lr in (2e-3, 3e-3, 5e-3)]
        + [{"max_epochs": 3, "epochs": 5, "lr": lr, "forget_batch_size": 8, "temperature": 1.0}
           for lr in (5e-3, 1e-2)]
    ),
}
MAX_RETAIN_DROP = 0.01
MAX_TEST_DROP = 0.01
TIE = 0.005


def _metrics(model, X, y, idx) -> dict:
    P = mn.get_params(model)
    Xs = mn.transform_inputs(model, X[idx])
    ce = mn.per_sample_ce(P, Xs, mn.class_indices(model, y[idx]))
    acc = float(np.mean(model.classes_[np.argmax(mn.predict_proba(P, Xs), axis=1)] == y[idx]))
    return {"ce": float(ce.mean()), "acc": acc}


def _eval(model, X, y, s) -> dict:
    out = {}
    for name in ("retain", "forget", "test"):  # never audit_cal / audit_eval
        m = _metrics(model, X, y, getattr(s, name))
        out[f"{name}_ce"], out[f"{name}_acc"] = m["ce"], m["acc"]
    return out


def config_key(hp: dict) -> str:
    return ",".join(f"{k}={hp[k]}" for k in sorted(hp))


def select(rows: list[dict]) -> dict:
    """Pre-registered criterion (see UNLEARNING_METHODS.md)."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)
    table = []
    for key, rs in by.items():
        reps = sorted({r["replicate"] for r in rs})
        # Ordering sensitivity: within-replicate std over shuffle seeds, pooled (RMS) over replicates.
        def pooled_sd(metric):
            v = [np.var([r[metric] for r in rs if r["replicate"] == q], ddof=1) for q in reps]
            return float(np.sqrt(np.mean(v)))
        e = {
            "config": key, "hyperparams": rs[0]["hyperparams"], "n_runs": len(rs),
            "n_diverged": int(sum(r["diverged"] for r in rs)),
            "retain_drop": float(np.mean([r["orig_retain_acc"] - r["retain_acc"] for r in rs])),
            "test_drop": float(np.mean([r["orig_test_acc"] - r["test_acc"] for r in rs])),
            "forget_ce": float(np.mean([r["forget_ce"] for r in rs])),
            "forget_acc": float(np.mean([r["forget_acc"] for r in rs])),
            "test_acc": float(np.mean([r["test_acc"] for r in rs])),
            "retain_acc": float(np.mean([r["retain_acc"] for r in rs])),
            "ref_forget_ce": float(np.mean([r["ref_forget_ce"] for r in rs])),
            "ref_forget_acc": float(np.mean([r["ref_forget_acc"] for r in rs])),
            "orig_forget_ce": float(np.mean([r["orig_forget_ce"] for r in rs])),
            "gap_forget_ce": float(np.mean([abs(r["forget_ce"] - r["ref_forget_ce"]) for r in rs])),
            "signed_gap_forget_ce": float(np.mean([r["forget_ce"] - r["ref_forget_ce"] for r in rs])),
            "gap_forget_acc": float(np.mean([r["forget_acc"] - r["ref_forget_acc"] for r in rs])),
            "sd_order_forget_ce": pooled_sd("forget_ce"),
            "sd_order_test_acc": pooled_sd("test_acc"),
            "steps": float(np.mean([r["steps"] for r in rs])),
            "runtime_s": float(np.mean([r["runtime_seconds"] for r in rs])),
        }
        e["admissible"] = (e["n_diverged"] == 0 and e["retain_drop"] <= MAX_RETAIN_DROP
                           and e["test_drop"] <= MAX_TEST_DROP)
        table.append(e)
    adm = sorted((e for e in table if e["admissible"]), key=lambda e: e["gap_forget_ce"])
    chosen = None
    if adm:
        best = adm[0]["gap_forget_ce"]
        near = [e for e in adm if e["gap_forget_ce"] - best < TIE]
        chosen = min(near, key=lambda e: (e["steps"], e["gap_forget_ce"]))["config"]
    return {"criterion": {"max_retain_drop": MAX_RETAIN_DROP, "max_test_drop": MAX_TEST_DROP,
                          "objective": "min mean |forget_ce - ref_forget_ce|",
                          "tie": TIE, "tie_break": "fewer optimizer steps"},
            "chosen": chosen, "configs": table}


def markdown(method: str, sel: dict) -> str:
    cols = ["config", "adm", "div", "forget_ce", "ref_f_ce", "gap_ce", "forget_acc", "ref_f_acc",
            "retain_drop_pp", "test_drop_pp", "sd_ord_f_ce", "sd_ord_test_pp", "steps", "sec"]
    lines = [f"### {method}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for e in sel["configs"]:
        mark = " **(chosen)**" if e["config"] == sel["chosen"] else ""
        lines.append("| " + " | ".join([
            f"`{e['config']}`{mark}", "yes" if e["admissible"] else "no", f"{e['n_diverged']}/{e['n_runs']}",
            f"{e['forget_ce']:.3f}", f"{e['ref_forget_ce']:.3f}", f"{e['gap_forget_ce']:.3f}",
            f"{e['forget_acc']:.3f}", f"{e['ref_forget_acc']:.3f}",
            f"{100 * e['retain_drop']:+.2f}", f"{100 * e['test_drop']:+.2f}",
            f"{e['sd_order_forget_ce']:.3f}", f"{100 * e['sd_order_test_acc']:.2f}",
            f"{e['steps']:.0f}", f"{e['runtime_s']:.2f}"]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", default="all", choices=["all", *GRIDS])
    ap.add_argument("--base-seed", type=int, default=3000)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--shuffle-seeds", type=int, default=3)
    ap.add_argument("--output-dir", default=str(ROOT / "runs"))
    args = ap.parse_args(argv)
    if not 3000 <= args.base_seed <= 3999:
        raise SystemExit("seed registry: exploratory base seeds must be in [3000, 3999]")
    methods = list(GRIDS) if args.method == "all" else [args.method]

    cfg = dataclasses.replace(load_controlled_config(CONFIG), base_seed=args.base_seed)
    X, y = load_dataset(cfg.data.name)
    seeds = replicate_seeds(args.base_seed, args.replicates)
    t_all = time.perf_counter()

    reps = []
    for r, sd in enumerate(seeds):
        s = make_splits(y, cfg.data, sd["split"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            orig, t_o = train_model(cfg.model, X, y, s.train, sd["original"])
            ref, t_r = train_model(cfg.model, X, y, s.retain, sd["reference_a"])
        reps.append({"r": r, "seeds": sd, "splits": s, "orig": orig, "ref": ref,
                     "orig_m": _eval(orig, X, y, s), "ref_m": _eval(ref, X, y, s),
                     "fit_seconds": {"original": t_o, "reference_a": t_r}})
        print(f"replicate {r}: original {reps[-1]['orig_m']}, reference {reps[-1]['ref_m']}", flush=True)

    for method in methods:
        out = Path(args.output_dir) / f"m3_sweep_{method}"
        out.mkdir(parents=True, exist_ok=True)
        fn = gu.METHODS[method]
        rows = []
        t_m = time.perf_counter()
        for hp in GRIDS[method]:
            for rep in reps:
                s = rep["splits"]
                for j in range(args.shuffle_seeds):
                    useed = int(np.random.SeedSequence([args.base_seed, rep["r"], j]).generate_state(1)[0])
                    model, info = fn(rep["orig"], X, y, s.retain, s.forget, useed, **hp)
                    m = _eval(model, X, y, s)
                    rows.append({
                        "method": method, "config": config_key(hp), "hyperparams": hp,
                        "replicate": rep["r"], "shuffle_index": j, "unlearn_seed": useed,
                        "split_sha256": s.hash(), **m,
                        **{f"orig_{k}": v for k, v in rep["orig_m"].items()},
                        **{f"ref_{k}": v for k, v in rep["ref_m"].items()},
                        "diverged": info["diverged"], "stop_reason": info["stop_reason"],
                        "steps": info["steps"], "runtime_seconds": info["runtime_seconds"],
                        "info": info,
                    })
        sel = select(rows)
        with open(out / "results.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        write_json(out / "summary.json", sel)
        (out / "table.md").write_text(markdown(method, sel), encoding="utf-8")
        write_json(out / "manifest.json", {
            "created_utc": utc_timestamp(), "purpose": "EXPLORATORY hyperparameter sweep (milestone 3)",
            "method": method, "grid": GRIDS[method], "base_seed": args.base_seed,
            "replicates": args.replicates, "shuffle_seeds": args.shuffle_seeds,
            "replicate_seeds": seeds, "config": cfg.to_dict(), "code_sha256": code_sha256(),
            "environment": environment_info(), "audit_splits_read": False,
            "split_sha256": [rep["splits"].hash() for rep in reps],
            "forget_indices_sha256": [index_hash(rep["splits"].forget) for rep in reps],
            "fit_seconds": [rep["fit_seconds"] for rep in reps],
            "method_seconds": time.perf_counter() - t_m,
        })
        print(markdown(method, sel))
        print(f"chosen: {sel['chosen']}  ({time.perf_counter() - t_m:.1f} s)", flush=True)
    print(f"total {time.perf_counter() - t_all:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
