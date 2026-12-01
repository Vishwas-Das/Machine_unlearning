"""Pre-registered confirmatory analysis for milestone 3.

Usage:
    python -m unlearnbench.confirmatory_analysis --runs-root runs/m3_confirmatory \
        --out docs/experiments/M3_CONFIRMATORY_RESULTS.json

This file is hashed in docs/methodology/statistics/PROTOCOL_FREEZE.json BEFORE any
confirmatory run. It reads the run directories and computes, without any choice left open:

Confirmatory claims (protocol amendment A4). There are five claims, so a Bonferroni level of
0.05 / 5 = 0.01 applies to each claim's one-sided Clopper-Pearson bound:
  CH1 c1: primary family valid:          CP99 upper(reference_a false verdict) < 0.10
  CH2 c1: primary detects original:      CP99 lower(original non-NONE verdict) > 0.05
  CH3 c2: primary detects original:      CP99 lower(original non-NONE verdict) > 0.05
  CH4 c3_weighted_strat: valid under class-mix shift: CP99 upper(reference_a false) < 0.10
  CH5 c1: reference-calibrated family valid: CP99 upper(reference_a RC false) < 0.10

Secondary analyses (descriptive, never used to support a confirmatory claim):
  S1 per experiment, per unlearning condition vs original: exact McNemar test on the paired
     binary outcome "RESIDUAL_MEMBERSHIP_DETECTED (or BOTH)", Holm across conditions.
  S2 paired utility: test-accuracy difference vs original; forget-mean-loss difference vs
     reference_a (Student-t 95% CI and median).
  S3 outcome rates incl. FAILED_UTILITY and divergence (Wilson 95%).
  S4 c1: RC vs primary family on original (exact McNemar, two-sided).
  S5 c3: unstratified vs stratified false-verdict rate on reference_a (paired by replicate,
     exact McNemar, two-sided).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from . import audit_family

CLAIM_ALPHA = 0.01  # 0.05 / 5 claims
EXPERIMENTS = ("c1_main", "c2_forget20", "c3_weighted_strat", "c3_weighted_unstrat")
UNDER = {"RESIDUAL_MEMBERSHIP_DETECTED", "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS"}
NONE = "NO_EVIDENCE_OF_DIFFERENCE"


def cp_one_sided(k: int, n: int, alpha: float, side: str) -> float:
    """One-sided Clopper-Pearson bound at level 1 - alpha."""
    if side == "upper":
        return 1.0 if k == n else float(stats.beta.ppf(1 - alpha, k + 1, n - k))
    return 0.0 if k == 0 else float(stats.beta.ppf(alpha, k, n - k + 1))


def mcnemar_exact(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> dict:
    """Exact McNemar test on paired booleans a, b (binomial test on discordant pairs)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n10 + n01
    p = 1.0 if n == 0 else float(stats.binomtest(n10, n, 0.5, alternative=alternative).pvalue)
    return {"a_only": n10, "b_only": n01, "p_value": p}


def _rows(run_dir: Path) -> list[dict]:
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r.get("status") == "ok"]


def _by(rows: list[dict]) -> dict:
    return {(r["replicate"], r["condition"]): r for r in rows}


def _rate_claim(k: int, n: int, side: str, threshold: float) -> dict:
    bound = cp_one_sided(k, n, CLAIM_ALPHA, side)
    met = bound < threshold if side == "upper" else bound > threshold
    return {"k": k, "n": n, "rate": k / n, f"cp99_{side}": bound, "threshold": threshold,
            "wilson95": list(audit_family.wilson_interval(k, n)), "met": bool(met)}


def _t_ci(x: np.ndarray) -> list[float]:
    if len(x) < 2 or np.std(x) == 0:
        return [float(np.mean(x))] * 2
    return list(audit_family.t_interval(x))


def analyse(runs_root: Path) -> dict:
    data = {e: _rows(runs_root / e) for e in EXPERIMENTS if (runs_root / e / "results.jsonl").exists()}
    missing = [e for e in EXPERIMENTS if e not in data]
    out: dict = {"claim_alpha_each": CLAIM_ALPHA, "missing_experiments": missing, "claims": {}, "secondary": {}}

    def verdicts(e, cond, key="family_verdict"):
        by = _by(data[e])
        reps = sorted({r for (r, c) in by if c == cond})
        return np.array([by[(r, cond)][key] for r in reps]), reps

    if "c1_main" in data:
        v, _ = verdicts("c1_main", "reference_a")
        out["claims"]["CH1_c1_primary_valid"] = _rate_claim(int(np.sum(v != NONE)), len(v), "upper", 0.10)
        v, _ = verdicts("c1_main", "original")
        out["claims"]["CH2_c1_primary_detects_original"] = _rate_claim(int(np.sum(v != NONE)), len(v), "lower", 0.05)
        v, _ = verdicts("c1_main", "reference_a", "rc_verdict")
        out["claims"]["CH5_c1_rc_valid"] = _rate_claim(int(np.sum(v != NONE)), len(v), "upper", 0.10)
    if "c2_forget20" in data:
        v, _ = verdicts("c2_forget20", "original")
        out["claims"]["CH3_c2_primary_detects_original"] = _rate_claim(int(np.sum(v != NONE)), len(v), "lower", 0.05)
    if "c3_weighted_strat" in data:
        v, _ = verdicts("c3_weighted_strat", "reference_a")
        out["claims"]["CH4_c3_primary_valid_under_class_shift"] = _rate_claim(int(np.sum(v != NONE)), len(v), "upper", 0.10)

    # ---------------- secondary
    for e, rows in data.items():
        by = _by(rows)
        conds = sorted({c for (_, c) in by})
        reps = sorted({r for (r, _) in by})
        sec = {}
        orig_under = np.array([by[(r, "original")]["family_verdict"] in UNDER for r in reps])
        derived = [c for c in conds if by[(reps[0], c)]["ground_truth_influence"] == "unknown"]
        s1 = {}
        for c in derived:
            cu = np.array([by[(r, c)]["family_verdict"] in UNDER for r in reps])
            s1[c] = mcnemar_exact(orig_under, cu, "two-sided")
        if s1:
            names = list(s1)
            _, adj = audit_family.holm([s1[n]["p_value"] for n in names], 0.05)
            for n, a in zip(names, adj):
                s1[n]["holm_adjusted_p"] = float(a)
        sec["S1_mcnemar_under_vs_original"] = s1
        s2 = {}
        for c in conds:
            dt = np.array([by[(r, c)]["test_accuracy"] - by[(r, "original")]["test_accuracy"] for r in reps])
            dl = np.array([by[(r, c)]["forget_mean_loss"] - by[(r, "reference_a")]["forget_mean_loss"] for r in reps])
            s2[c] = {"test_acc_minus_original": {"mean": float(dt.mean()), "t95": _t_ci(dt), "median": float(np.median(dt))},
                     "forget_loss_minus_reference_a": {"mean": float(dl.mean()), "t95": _t_ci(dl), "median": float(np.median(dl))}}
        sec["S2_paired_utility"] = s2
        s3 = {}
        for c in conds:
            oc = [by[(r, c)].get("audit_outcome", by[(r, c)]["family_verdict"]) for r in reps]
            n = len(oc)
            s3[c] = {o: {"k": oc.count(o), "wilson95": list(audit_family.wilson_interval(oc.count(o), n))}
                     for o in ("FAILED_UTILITY", "RESIDUAL_MEMBERSHIP_DETECTED", "OVER_FORGETTING_DETECTED",
                               "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS", NONE)}
            s3[c]["diverged"] = int(sum(bool(by[(r, c)]["utility_gate"]["diverged"]) for r in reps))
            s3[c]["n"] = n
        sec["S3_outcomes"] = s3
        out["secondary"][e] = sec

    if "c1_main" in data:
        by = _by(data["c1_main"])
        reps = sorted({r for (r, _) in by})
        prim = np.array([by[(r, "original")]["family_verdict"] != NONE for r in reps])
        rc = np.array([by[(r, "original")]["rc_verdict"] != NONE for r in reps])
        out["secondary"]["S4_c1_rc_vs_primary_on_original"] = {
            "primary_rate": float(prim.mean()), "rc_rate": float(rc.mean()), **mcnemar_exact(rc, prim)}
    if "c3_weighted_strat" in data and "c3_weighted_unstrat" in data:
        bs, bu = _by(data["c3_weighted_strat"]), _by(data["c3_weighted_unstrat"])
        reps = sorted({r for (r, c) in bs if c == "reference_a"} & {r for (r, c) in bu if c == "reference_a"})
        s = np.array([bs[(r, "reference_a")]["family_verdict"] != NONE for r in reps])
        u = np.array([bu[(r, "reference_a")]["family_verdict"] != NONE for r in reps])
        out["secondary"]["S5_c3_unstratified_vs_stratified_false_rate"] = {
            "stratified_rate": float(s.mean()), "unstratified_rate": float(u.mean()), **mcnemar_exact(u, s)}
    return out


def to_markdown(res: dict) -> str:
    L = ["# M3 confirmatory results (generated by `unlearnbench.confirmatory_analysis`)", "",
         f"Claim level: one-sided Clopper–Pearson at α = {res['claim_alpha_each']} each (Bonferroni over 5).",
         f"Missing experiments: {res['missing_experiments'] or 'none'}", "",
         "| claim | k / n | rate | Wilson 95% | CP99 bound | threshold | met |", "|---|---|---|---|---|---|---|"]
    for name, c in res["claims"].items():
        bound = c.get("cp99_upper", c.get("cp99_lower"))
        side = "upper" if "cp99_upper" in c else "lower"
        L.append(f"| {name} | {c['k']}/{c['n']} | {c['rate']:.3f} | [{c['wilson95'][0]:.3f}, {c['wilson95'][1]:.3f}] | "
                 f"{side} {bound:.3f} | {'<' if side == 'upper' else '>'} {c['threshold']} | **{'YES' if c['met'] else 'NO'}** |")
    L += ["", "## Secondary (descriptive)", ""]
    for e, sec in res["secondary"].items():
        if not isinstance(sec, dict) or "S3_outcomes" not in sec:
            continue
        L += [f"### {e}", "", "| condition | n | FAILED_UTILITY | diverged | under | over | both | NONE | "
              "Δ test acc vs original (t95) | Δ forget loss vs reference_a (t95) | McNemar vs original (Holm p) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, o in sec["S3_outcomes"].items():
            u = sec["S2_paired_utility"][c]
            m = sec["S1_mcnemar_under_vs_original"].get(c)
            mc = f"{m['holm_adjusted_p']:.3g} ({m['a_only']}/{m['b_only']})" if m else "—"
            ta, fl = u["test_acc_minus_original"], u["forget_loss_minus_reference_a"]
            L.append(f"| {c} | {o['n']} | {o['FAILED_UTILITY']['k']} | {o['diverged']} | "
                     f"{o['RESIDUAL_MEMBERSHIP_DETECTED']['k']} | {o['OVER_FORGETTING_DETECTED']['k']} | "
                     f"{o['DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS']['k']} | {o[NONE]['k']} | "
                     f"{ta['mean']:+.4f} [{ta['t95'][0]:+.4f}, {ta['t95'][1]:+.4f}] | "
                     f"{fl['mean']:+.4f} [{fl['t95'][0]:+.4f}, {fl['t95'][1]:+.4f}] | {mc} |")
        L.append("")
    for key in ("S4_c1_rc_vs_primary_on_original", "S5_c3_unstratified_vs_stratified_false_rate"):
        if key in res["secondary"]:
            L += [f"- **{key}**: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                               for k, v in res["secondary"][key].items())]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out", required=True, help="JSON output path; a .md twin is written alongside")
    args = p.parse_args(argv)
    res = analyse(Path(args.runs_root))
    out = Path(args.out)
    out.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    out.with_suffix(".md").write_text(to_markdown(res), encoding="utf-8", newline="\n")
    print(to_markdown(res))


if __name__ == "__main__":
    main()
