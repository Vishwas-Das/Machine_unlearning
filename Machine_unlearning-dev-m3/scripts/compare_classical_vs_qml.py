"""Aggregate Classical ML vs. Quantum ML (QML) unlearning benchmark runs into comparative
Markdown, JSON, and CSV reports.

Usage:
    python scripts/compare_classical_vs_qml.py --runs-root runs --out-dir runs/comparative_report
    python scripts/compare_classical_vs_qml.py \
        --run classical_mlp64=runs/classical_demo_mlp64 \
        --run classical_mlp_matched=runs/classical_mlp_matched_pilot \
        --run qml_vqc_pilot=runs/qml_vqc_pilot \
        --run qml_pqk_pilot=runs/qml_pqk_pilot \
        --out-dir runs/comparative_report
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

NONE_VERDICT = "NO_EVIDENCE_OF_DIFFERENCE"
UNDER_VERDICTS = {"RESIDUAL_MEMBERSHIP_DETECTED", "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS"}


def _classify_run(cfg: dict[str, Any]) -> tuple[str, str]:
    kind = cfg.get("model", {}).get("kind", "unknown")
    params = cfg.get("model", {}).get("params", {})
    noise = float(params.get("noise_prob", 0.0) or 0.0)
    shots = int(params.get("shots", 0) or 0)
    if kind == "vqc":
        if noise > 0.0 or shots > 0:
            return "Quantum", "Noise Ablation (VQC)"
        return "Quantum", "Track A (VQC)"
    if kind == "pqk":
        return "Quantum", "Track B (PQK)"
    if kind == "rbf_logreg":
        return "Classical", "Track B (RBF-LogReg)"
    if kind == "mlp":
        hidden = params.get("hidden_layer_sizes", [64])
        if hidden == [2] or (isinstance(hidden, list) and sum(hidden) <= 4):
            return "Classical", "Track A (Matched MLP)"
        return "Classical", "Classical Reference (MLP-64)"
    return "Classical", f"Classical ({kind})"


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _quantiles(vals: list[float]) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"median": None, "q25": None, "q75": None, "mean": None}
    arr = np.asarray(clean, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75), "mean": float(arr.mean())}


def _load_run(label: str, run_dir: Path) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    raw_rows = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [r for r in raw_rows if r.get("status") == "ok"]
    cfg = manifest["config"]
    paradigm, track = _classify_run(cfg)

    by = {(r["replicate"], r["condition"]): r for r in rows}
    reps = sorted({r["replicate"] for r in rows})
    conditions = list(summary.get("per_condition", {}).keys())

    # Extract backend & parameter telemetry from original condition rows
    orig_rows = [by[(r, "original")] for r in reps if (r, "original") in by]
    sample_orig = orig_rows[0] if orig_rows else {}
    n_params = sample_orig.get("info_n_trainable_params")
    if n_params is None and cfg.get("model", {}).get("kind") == "mlp":
        hidden = cfg["model"].get("params", {}).get("hidden_layer_sizes", [64])
        dims = [64, *hidden, 10]
        n_params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))

    # Reference baseline compute & utility
    ref_rows = [by[(r, "reference_a")] for r in reps if (r, "reference_a") in by]
    ref_fit_mean, _ = _mean_std([r.get("info_fit_seconds") for r in ref_rows])
    ref_circ_mean, _ = _mean_std([r.get("info_circuit_evals") for r in ref_rows])
    ref_grad_mean, _ = _mean_std([r.get("info_gradient_evals") for r in ref_rows])

    per_cond: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        crows = [by[(r, cond)] for r in reps if (r, cond) in by]
        if not crows:
            continue
        pc_sum = summary["per_condition"][cond]
        n = len(crows)

        # 1) Statistical audit pass rates & p-value distributions
        fam = pc_sum.get("family", {})
        rc_fam = pc_sum.get("rc_family", {})
        outcome = pc_sum.get("outcome", {})
        prim_non_none = fam.get("any_non_none", {}).get("rate")
        prim_pass_rate = (1.0 - prim_non_none) if prim_non_none is not None else None
        prim_under_rate = sum(1 for r in crows if r.get("family_verdict") in UNDER_VERDICTS) / n
        prim_over_rate = sum(1 for r in crows if r.get("family_verdict") == "OVER_FORGETTING_DETECTED") / n
        rc_non_none = rc_fam.get("any_non_none", {}).get("rate") if rc_fam else None
        rc_under_rate = (
            sum(1 for r in crows if r.get("rc_verdict") in UNDER_VERDICTS) / n
            if all("rc_verdict" in r for r in crows) else None
        )
        gated_pass_rate = outcome.get(NONE_VERDICT, {}).get("rate") if outcome else None
        failed_util_rate = outcome.get("FAILED_UTILITY", {}).get("rate") if outcome else None
        diverged_rate = outcome.get("diverged", {}).get("rate") if outcome else None

        p_mw_under = _quantiles([r.get("family_p_under", {}).get("mw_rank") for r in crows])
        p_cap_under = _quantiles([r.get("family_p_under", {}).get("capped_mean") for r in crows])
        rc_p_mw_under = _quantiles([r.get("rc_p_under", {}).get("mw_rank") for r in crows])

        # 2) Utility preservation (absolute + paired deltas vs original and reference_a)
        ret_acc_m, ret_acc_s = _mean_std([r.get("retain_accuracy") for r in crows])
        test_acc_m, test_acc_s = _mean_std([r.get("test_accuracy") for r in crows])
        ret_ll_m, ret_ll_s = _mean_std([r.get("retain_log_loss") for r in crows])
        test_ll_m, test_ll_s = _mean_std([r.get("test_log_loss") for r in crows])
        fgt_ll_m, fgt_ll_s = _mean_std([r.get("forget_mean_loss") for r in crows])

        d_ret_acc, _ = _mean_std([
            by[(r, cond)]["retain_accuracy"] - by[(r, "original")]["retain_accuracy"]
            for r in reps if (r, cond) in by and (r, "original") in by
        ])
        d_test_acc, _ = _mean_std([
            by[(r, cond)]["test_accuracy"] - by[(r, "original")]["test_accuracy"]
            for r in reps if (r, cond) in by and (r, "original") in by
        ])
        d_ret_ll, _ = _mean_std([
            by[(r, cond)]["retain_log_loss"] - by[(r, "original")]["retain_log_loss"]
            for r in reps if (r, cond) in by and (r, "original") in by
        ])
        d_test_ll, _ = _mean_std([
            by[(r, cond)]["test_log_loss"] - by[(r, "original")]["test_log_loss"]
            for r in reps if (r, cond) in by and (r, "original") in by
        ])
        d_fgt_ll_ref, _ = _mean_std([
            by[(r, cond)]["forget_mean_loss"] - by[(r, "reference_a")]["forget_mean_loss"]
            for r in reps if (r, cond) in by and (r, "reference_a") in by
        ])

        # 3) MIA AUC & computational cost relative to full retraining
        auc_m, auc_s = _mean_std([r.get("mia_auc") for r in crows])
        fit_m, fit_s = _mean_std([r.get("info_fit_seconds") for r in crows])
        cpu_m, _ = _mean_std([r.get("info_fit_cpu_seconds") for r in crows])
        circ_m, _ = _mean_std([r.get("info_circuit_evals") for r in crows])
        grad_m, _ = _mean_std([r.get("info_gradient_evals") for r in crows])
        cache_hits_m, _ = _mean_std([r.get("info_cache_hits") for r in crows])
        cache_misses_m, _ = _mean_std([r.get("info_cache_misses") for r in crows])

        rel_time = (fit_m / ref_fit_mean) if (fit_m is not None and ref_fit_mean and ref_fit_mean > 0) else None
        rel_circ = (circ_m / ref_circ_mean) if (circ_m is not None and ref_circ_mean and ref_circ_mean > 0) else None
        rel_grad = (grad_m / ref_grad_mean) if (grad_m is not None and ref_grad_mean and ref_grad_mean > 0) else None

        per_cond[cond] = {
            "ground_truth": pc_sum.get("ground_truth_influence"),
            "n_replicates": n,
            "primary_any_verdict_rate": prim_non_none,
            "primary_pass_rate": prim_pass_rate,
            "primary_under_rate": prim_under_rate,
            "primary_over_rate": prim_over_rate,
            "primary_cp95_upper": fam.get("any_non_none", {}).get("cp_one_sided_upper95"),
            "rc_any_verdict_rate": rc_non_none,
            "rc_under_rate": rc_under_rate,
            "rc_cp95_upper": rc_fam.get("any_non_none", {}).get("cp_one_sided_upper95") if rc_fam else None,
            "gated_pass_rate": gated_pass_rate,
            "failed_utility_rate": failed_util_rate,
            "diverged_rate": diverged_rate,
            "p_mw_under": p_mw_under,
            "p_capped_under": p_cap_under,
            "rc_p_mw_under": rc_p_mw_under,
            "mia_auc_mean": auc_m,
            "mia_auc_std": auc_s,
            "retain_acc_mean": ret_acc_m,
            "retain_acc_std": ret_acc_s,
            "test_acc_mean": test_acc_m,
            "test_acc_std": test_acc_s,
            "retain_logloss_mean": ret_ll_m,
            "retain_logloss_std": ret_ll_s,
            "test_logloss_mean": test_ll_m,
            "test_logloss_std": test_ll_s,
            "forget_logloss_mean": fgt_ll_m,
            "forget_logloss_std": fgt_ll_s,
            "delta_retain_acc_vs_orig": d_ret_acc,
            "delta_test_acc_vs_orig": d_test_acc,
            "delta_retain_logloss_vs_orig": d_ret_ll,
            "delta_test_logloss_vs_orig": d_test_ll,
            "delta_forget_logloss_vs_ref": d_fgt_ll_ref,
            "fit_seconds_mean": fit_m,
            "fit_seconds_std": fit_s,
            "fit_cpu_seconds_mean": cpu_m,
            "rel_runtime_vs_retrain": rel_time,
            "circuit_evals_mean": circ_m,
            "gradient_evals_mean": grad_m,
            "rel_circuit_evals_vs_retrain": rel_circ,
            "rel_gradient_evals_vs_retrain": rel_grad,
            "cache_hits_mean": cache_hits_m,
            "cache_misses_mean": cache_misses_m,
        }

    fv = summary.get("family_validation") or {}
    return {
        "label": label,
        "run_dir": str(run_dir),
        "config_name": cfg.get("name"),
        "paradigm": paradigm,
        "track": track,
        "model_kind": cfg.get("model", {}).get("kind"),
        "n_trainable_params": n_params,
        "backend_used": sample_orig.get("info_backend_used"),
        "cudaq_target": sample_orig.get("info_cudaq_target"),
        "noise_prob": float(cfg.get("model", {}).get("params", {}).get("noise_prob", 0.0) or 0.0),
        "shots": int(cfg.get("model", {}).get("params", {}).get("shots", 0) or 0),
        "base_seed": cfg.get("base_seed"),
        "n_replicates_ok": summary.get("n_replicates_ok", 0),
        "failed_replicates": summary.get("failed_replicates", []),
        "forget_mode": cfg.get("data", {}).get("forget_mode"),
        "forget_fraction": cfg.get("data", {}).get("forget_fraction"),
        "stratify_by_class": cfg.get("audit", {}).get("stratify_by_class", True),
        "null_calibration": {
            "primary_ref_a_false_rate": fv.get("reference_a_false_verdict", {}).get("rate"),
            "primary_ref_a_cp95_upper": fv.get("reference_a_false_verdict", {}).get("cp_one_sided_upper95"),
            "primary_criterion_met": fv.get("criterion_met"),
            "primary_ref_b_false_rate": fv.get("reference_b_false_verdict_replication", {}).get("rate"),
            "ks_uniformity": fv.get("ks_uniformity_reference_a_pvalues", {}),
            "rc_ref_a_false_rate": fv.get("reference_calibrated", {}).get("reference_a_false_verdict", {}).get("rate"),
            "rc_ref_a_cp95_upper": fv.get("reference_calibrated", {}).get("reference_a_false_verdict", {}).get("cp_one_sided_upper95"),
            "rc_criterion_met": fv.get("reference_calibrated", {}).get("criterion_met"),
        },
        "conditions": per_cond,
    }


def _fmt(val: float | None, digits: int = 3, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _write_csv(runs: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "label", "paradigm", "track", "model_kind", "n_trainable_params", "backend_used",
        "cudaq_target", "noise_prob", "shots", "n_replicates_ok", "forget_mode", "forget_fraction",
        "condition", "ground_truth", "primary_any_verdict_rate", "primary_pass_rate",
        "primary_under_rate", "primary_over_rate", "primary_cp95_upper",
        "rc_any_verdict_rate", "rc_under_rate", "gated_pass_rate", "failed_utility_rate",
        "diverged_rate", "p_mw_under_median", "p_capped_under_median", "rc_p_mw_under_median",
        "mia_auc_mean", "retain_acc_mean", "test_acc_mean", "retain_logloss_mean",
        "test_logloss_mean", "forget_logloss_mean", "delta_retain_acc_vs_orig",
        "delta_test_acc_vs_orig", "delta_retain_logloss_vs_orig", "delta_test_logloss_vs_orig",
        "delta_forget_logloss_vs_ref", "fit_seconds_mean", "fit_cpu_seconds_mean",
        "rel_runtime_vs_retrain", "circuit_evals_mean", "gradient_evals_mean",
        "rel_circuit_evals_vs_retrain", "rel_gradient_evals_vs_retrain",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for run in runs:
            for cond, c in run["conditions"].items():
                w.writerow({
                    "label": run["label"],
                    "paradigm": run["paradigm"],
                    "track": run["track"],
                    "model_kind": run["model_kind"],
                    "n_trainable_params": run["n_trainable_params"],
                    "backend_used": run["backend_used"],
                    "cudaq_target": run["cudaq_target"],
                    "noise_prob": run["noise_prob"],
                    "shots": run["shots"],
                    "n_replicates_ok": run["n_replicates_ok"],
                    "forget_mode": run["forget_mode"],
                    "forget_fraction": run["forget_fraction"],
                    "condition": cond,
                    "ground_truth": c["ground_truth"],
                    "primary_any_verdict_rate": c["primary_any_verdict_rate"],
                    "primary_pass_rate": c["primary_pass_rate"],
                    "primary_under_rate": c["primary_under_rate"],
                    "primary_over_rate": c["primary_over_rate"],
                    "primary_cp95_upper": c["primary_cp95_upper"],
                    "rc_any_verdict_rate": c["rc_any_verdict_rate"],
                    "rc_under_rate": c["rc_under_rate"],
                    "gated_pass_rate": c["gated_pass_rate"],
                    "failed_utility_rate": c["failed_utility_rate"],
                    "diverged_rate": c["diverged_rate"],
                    "p_mw_under_median": c["p_mw_under"]["median"],
                    "p_capped_under_median": c["p_capped_under"]["median"],
                    "rc_p_mw_under_median": c["rc_p_mw_under"]["median"],
                    "mia_auc_mean": c["mia_auc_mean"],
                    "retain_acc_mean": c["retain_acc_mean"],
                    "test_acc_mean": c["test_acc_mean"],
                    "retain_logloss_mean": c["retain_logloss_mean"],
                    "test_logloss_mean": c["test_logloss_mean"],
                    "forget_logloss_mean": c["forget_logloss_mean"],
                    "delta_retain_acc_vs_orig": c["delta_retain_acc_vs_orig"],
                    "delta_test_acc_vs_orig": c["delta_test_acc_vs_orig"],
                    "delta_retain_logloss_vs_orig": c["delta_retain_logloss_vs_orig"],
                    "delta_test_logloss_vs_orig": c["delta_test_logloss_vs_orig"],
                    "delta_forget_logloss_vs_ref": c["delta_forget_logloss_vs_ref"],
                    "fit_seconds_mean": c["fit_seconds_mean"],
                    "fit_cpu_seconds_mean": c["fit_cpu_seconds_mean"],
                    "rel_runtime_vs_retrain": c["rel_runtime_vs_retrain"],
                    "circuit_evals_mean": c["circuit_evals_mean"],
                    "gradient_evals_mean": c["gradient_evals_mean"],
                    "rel_circuit_evals_vs_retrain": c["rel_circuit_evals_vs_retrain"],
                    "rel_gradient_evals_vs_retrain": c["rel_gradient_evals_vs_retrain"],
                })


def _build_markdown(runs: list[dict[str, Any]]) -> str:
    L = [
        "# Classical ML vs. Quantum ML (QML) Machine Unlearning Comparative Report",
        "",
        "Aggregated by `scripts/compare_classical_vs_qml.py` using the M3 statistical audit protocol (`m3_holm_two_family_v1`).",
        "",
        "> **Interpretation guard:** `NO_EVIDENCE_OF_DIFFERENCE` is **not** a certificate of forgetting; "
        "audit pass rates must always be read alongside empirical audit power on `original` / `unchanged_control` / `dup3_stress` "
        "and utility-gate outcomes (`FAILED_UTILITY`).",
        "",
        "## 1. Run Overview & Null-Distribution Calibration (`reference_a` vs. `reference_b`)",
        "",
        "| Run | Track | Model | Params | Backend / Target | Noise / Shots | R | Ref-A False Rate (Prim) | CP95 Upper (<0.10) | Ref-B False Rate | Ref-A RC False Rate | KS p (MW_U / Cap_U) |",
        "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in runs:
        nc = r["null_calibration"]
        ks = nc.get("ks_uniformity") or {}
        ks_str = f"{_fmt(ks.get('mw_rank_under'))} / {_fmt(ks.get('capped_mean_under'))}"
        tgt = r["backend_used"] or "classical"
        if r["cudaq_target"]:
            tgt = f"{tgt} ({r['cudaq_target']})"
        noise_str = f"p={r['noise_prob']}, S={r['shots']}" if (r["noise_prob"] > 0 or r["shots"] > 0) else "noiseless"
        met = "PASS" if nc.get("primary_criterion_met") else ("FAIL" if nc.get("primary_criterion_met") is False else "—")
        L.append(
            f"| `{r['label']}` | {r['track']} | `{r['model_kind']}` | {r['n_trainable_params'] or '—'} | "
            f"{tgt} | {noise_str} | {r['n_replicates_ok']} | {_fmt(nc.get('primary_ref_a_false_rate'))} | "
            f"{_fmt(nc.get('primary_ref_a_cp95_upper'))} ({met}) | {_fmt(nc.get('primary_ref_b_false_rate'))} | "
            f"{_fmt(nc.get('rc_ref_a_false_rate'))} | {ks_str} |"
        )

    L += [
        "",
        "## 2. Empirical Audit Power (Detection on Deliberately Under-Unlearned Checkpoints)",
        "",
        "| Run | Track | Original Detect (Prim / RC) | Unchanged Ctrl (Prim) | Finetune-k1 Detect (Prim / RC) | Dup3 Stress Detect (Prim / RC) | Original MIA AUC | Median p_MW_U (Orig / Ref-A) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in runs:
        cs = r["conditions"]
        orig = cs.get("original", {})
        uc = cs.get("unchanged_control", {})
        ft1 = cs.get("finetune_k1", {})
        dup = next((v for k, v in cs.items() if k.endswith("_stress")), {})
        ref_a = cs.get("reference_a", {})
        L.append(
            f"| `{r['label']}` | {r['track']} | "
            f"{_fmt(orig.get('primary_any_verdict_rate'))} / {_fmt(orig.get('rc_any_verdict_rate'))} | "
            f"{_fmt(uc.get('primary_any_verdict_rate'))} | "
            f"{_fmt(ft1.get('primary_any_verdict_rate'))} / {_fmt(ft1.get('rc_any_verdict_rate'))} | "
            f"{_fmt(dup.get('primary_any_verdict_rate'))} / {_fmt(dup.get('rc_any_verdict_rate'))} | "
            f"{_fmt(orig.get('mia_auc_mean'))} | "
            f"{_fmt((orig.get('p_mw_under') or {}).get('median'))} / {_fmt((ref_a.get('p_mw_under') or {}).get('median'))} |"
        )

    L += [
        "",
        "## 3. Unlearning Condition Comparison: Audit Pass Rate, Utility Preservation & Compute Cost",
        "",
    ]
    for r in runs:
        L += [
            f"### `{r['label']}` — {r['track']} (`{r['model_kind']}`, R={r['n_replicates_ok']})",
            "",
            "| Condition | Truth | Gated Pass (NONE) | Prim Non-NONE | RC Non-NONE | Failed Util | Test Acc (Δ vs Orig) | Test Log-Loss (Δ) | Retain Acc (Δ) | Forget Loss (Δ vs Ref-A) | Fit s (× Retrain) | Circuit / Grad Evals (× Retrain) |",
            "|---|---|---:|---:|---:|---:|---|---|---|---|---|---|",
        ]
        for cond, c in r["conditions"].items():
            ta = f"{_fmt(c['test_acc_mean'], 4)} ({_fmt(c['delta_test_acc_vs_orig'], 4, True)})"
            tl = f"{_fmt(c['test_logloss_mean'], 4)} ({_fmt(c['delta_test_logloss_vs_orig'], 4, True)})"
            ra = f"{_fmt(c['retain_acc_mean'], 4)} ({_fmt(c['delta_retain_acc_vs_orig'], 4, True)})"
            fl = f"{_fmt(c['forget_logloss_mean'], 4)} ({_fmt(c['delta_forget_logloss_vs_ref'], 4, True)})"
            ft = f"{_fmt(c['fit_seconds_mean'], 2)}s ({_fmt(c['rel_runtime_vs_retrain'], 2)}×)"
            if c["circuit_evals_mean"] is not None:
                ce = f"{c['circuit_evals_mean']:.0f} / {(c['gradient_evals_mean'] or 0):.0f} ({_fmt(c['rel_circuit_evals_vs_retrain'], 2)}×)"
            else:
                ce = "—"
            L.append(
                f"| `{cond}` | {c['ground_truth']} | {_fmt(c['gated_pass_rate'])} | "
                f"{_fmt(c['primary_any_verdict_rate'])} | {_fmt(c['rc_any_verdict_rate'])} | "
                f"{_fmt(c['failed_utility_rate'])} | {ta} | {tl} | {ra} | {fl} | {ft} | {ce} |"
            )
        L.append("")

    return "\n".join(L) + "\n"


def discover_runs(runs_root: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if not runs_root.exists():
        return found
    for manifest in sorted(runs_root.rglob("manifest.json")):
        d = manifest.parent
        if (d / "summary.json").exists() and (d / "results.jsonl").exists():
            rel = d.relative_to(runs_root).as_posix()
            found.append((rel, d))
    return found


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs-root", type=Path, default=None, help="Directory to scan recursively for controlled runs")
    p.add_argument("--run", action="append", default=[], help="Explicit label=path run specification (repeatable)")
    p.add_argument("--out-dir", type=Path, default=Path("runs/comparative_report"), help="Output directory")
    args = p.parse_args(argv)

    targets: list[tuple[str, Path]] = []
    if args.runs_root is not None:
        targets.extend(discover_runs(args.runs_root))
    for item in args.run:
        if "=" not in item:
            path = Path(item)
            targets.append((path.name, path))
        else:
            lbl, path_s = item.split("=", 1)
            targets.append((lbl, Path(path_s)))

    if not targets:
        raise SystemExit("No controlled runs found. Pass --runs-root or one or more --run label=path arguments.")

    # Deduplicate by resolved path while preserving order
    seen: set[Path] = set()
    unique: list[tuple[str, Path]] = []
    for lbl, d in targets:
        rp = d.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append((lbl, d))

    runs = [_load_run(lbl, d) for lbl, d in unique]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "classical_vs_qml_summary.json"
    csv_path = args.out_dir / "classical_vs_qml_table.csv"
    md_path = args.out_dir / "classical_vs_qml_report.md"

    json_path.write_text(json.dumps({"runs": runs}, indent=2, sort_keys=True), encoding="utf-8")
    _write_csv(runs, csv_path)
    md_path.write_text(_build_markdown(runs), encoding="utf-8", newline="\n")

    print(f"Wrote comparative report for {len(runs)} run(s):")
    print(f"  Markdown: {md_path}")
    print(f"  JSON:     {json_path}")
    print(f"  CSV:      {csv_path}")


if __name__ == "__main__":
    main()
