"""Results aggregation and figures for a controlled run (M3 protocol).

Usage:
    python -m unlearnbench.report --run-dir runs/<run>

Writes <run>/report/report.md and PNG figures. Every figure has a table with the same
numbers in report.md (table view). Requires matplotlib (optional extra: pip install -e ".[report]").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Reference palette, light mode, first three categorical slots (validated all-pairs; the
# third is < 3:1 contrast, relieved by direct labels and the tables in report.md).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

VERDICT_LABELS = {
    "RESIDUAL_MEMBERSHIP_DETECTED": "residual membership (under-forgetting)",
    "OVER_FORGETTING_DETECTED": "over-forgetting",
    "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS": "both directions",
}
TRUTH_ORDER = ("absent", "present", "present_amplified", "unknown")


def _pyplot():
    """Headless rendering: never pick an interactive (Tk) backend from a report generator."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _load(run_dir: Path):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return summary, [r for r in rows if r.get("status") == "ok"], manifest


def _ordered_conditions(summary: dict) -> list[str]:
    pc = summary["per_condition"]
    return sorted(pc, key=lambda c: (TRUTH_ORDER.index(pc[c]["ground_truth_influence"]), list(pc).index(c)))


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_verdicts(summary: dict, out: Path) -> None:
    plt = _pyplot()

    conds = _ordered_conditions(summary)
    pc = summary["per_condition"]
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(conds) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(conds))[::-1]
    left = np.zeros(len(conds))
    for (key, label), color in zip(VERDICT_LABELS.items(), SERIES):
        vals = np.array([pc[c]["family"]["verdicts"][key]["rate"] for c in conds])
        ax.barh(y, vals, left=left, height=0.6, color=color, label=label,
                edgecolor=SURFACE, linewidth=1.5)
        left += vals
    any_rate = [pc[c]["family"]["any_non_none"] for c in conds]
    lo = [a["rate"] - a["wilson95"][0] for a in any_rate]
    hi = [a["wilson95"][1] - a["rate"] for a in any_rate]
    ax.errorbar([a["rate"] for a in any_rate], y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1,
                capsize=2)
    ax.axvline(0.05, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.052, y[0] + 0.55, "0.05 (family level)", color=INK_2, fontsize=7, va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  [{pc[c]['ground_truth_influence']}]" for c in conds], color=INK, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of replicates with this verdict (bar = any non-NONE, 95% Wilson)",
                  color=INK_2, fontsize=8)
    n = summary["n_replicates_ok"]
    ax.set_title(f"Audit verdicts by condition (R = {n} replicates)", color=INK, fontsize=10, loc="left")
    ax.legend(loc="lower right", fontsize=7, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_tradeoff(summary: dict, rows: list[dict], out: Path) -> None:
    """Median and inter-quartile range over replicates (not means: per-replicate forget loss
    is heavy-tailed and a few collapsed replicates would drag a mean; adversarial review F8)."""
    plt = _pyplot()

    pc = summary["per_condition"]
    groups = {"absent": SERIES[0], "present": SERIES[1], "unknown": SERIES[2]}
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    _style(ax)
    seen = set()
    # Staggered label offsets (points) so neighbouring labels do not collide.
    offsets = [(6, 6), (6, -12), (-6, 14), (-6, -20), (8, 22), (8, -28)]
    for i, c in enumerate(_ordered_conditions(summary)):
        e = pc[c]
        g = "present" if e["ground_truth_influence"].startswith("present") else e["ground_truth_influence"]
        cr = [r for r in rows if r["condition"] == c]
        xs = np.array([r["forget_mean_loss"] for r in cr])
        ys = np.array([r["test_accuracy"] for r in cr])
        qx, qy = np.percentile(xs, [25, 50, 75]), np.percentile(ys, [25, 50, 75])
        xe = np.array([[qx[1] - qx[0]], [qx[2] - qx[1]]])
        ye = np.array([[qy[1] - qy[0]], [qy[2] - qy[1]]])
        ax.errorbar(qx[1], qy[1], xerr=xe, yerr=ye, fmt="o", ms=6, color=groups[g],
                    mec=SURFACE, mew=1.5, elinewidth=1, label=None if g in seen else f"influence {g}")
        n_fail = sum(bool(r.get("utility_gate", {}).get("failed")) for r in cr)
        x, yv = {"mean": qx[1]}, {"mean": qy[1]}
        seen.add(g)
        dx, dy = offsets[i % len(offsets)]
        label = c + (f" (gate failed {n_fail}/{len(cr)})" if n_fail else "")
        ax.annotate(label, (x["mean"], yv["mean"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7, color=INK_2, ha="left" if dx > 0 else "right",
                    arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.6})
    ax.set_xscale("log")
    ax.set_xlabel("mean forget-set loss (log scale; reference models ≈ 'what forgetting looks like')",
                  color=INK_2, fontsize=8)
    ax.set_ylabel("held-out test accuracy", color=INK_2, fontsize=8)
    ax.set_title("Forgetting vs utility (median and inter-quartile range over replicates)", color=INK,
                 fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_null_pvalues(rows: list[dict], out: Path) -> None:
    plt = _pyplot()

    ref = [r for r in rows if r["condition"] == "reference_a"]
    panels = [("mw_rank", "under"), ("capped_mean", "under"), ("mw_rank", "over"), ("capped_mean", "over")]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.4), facecolor=SURFACE, sharey=True)
    for ax, (stat, fam) in zip(axes, panels):
        _style(ax)
        p = [r[f"family_p_{fam}"][stat] for r in ref]
        ax.hist(p, bins=np.linspace(0, 1, 11), color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        ax.axhline(len(p) / 10, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(f"{stat}, {fam}", fontsize=8, color=INK, loc="left")
        ax.set_xlabel("p-value", fontsize=7, color=INK_2)
    axes[0].set_ylabel("replicates", fontsize=7, color=INK_2)
    fig.suptitle("reference_a p-values (null true): flat = calibrated; dashed = uniform expectation",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _fmt_rate(r: dict) -> str:
    return f"{r['k']}/{r['n']} = {r['rate']:.3f} [{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}]"


def _fmt_mean(m: dict, digits: int = 4) -> str:
    ci = m.get("ci95_t", [m["mean"], m["mean"]])
    return f"{m['mean']:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def build_report(run_dir: str | Path, figures: bool = True) -> Path:
    run_dir = Path(run_dir)
    summary, rows, manifest = _load(run_dir)
    if summary.get("n_replicates_ok", 0) == 0:
        raise ValueError(f"no successful replicates in {run_dir} (failed: {summary.get('failed_replicates')})")
    if summary.get("protocol") != "m3_holm_two_family_v1":
        raise ValueError("report requires a run with audit.protocol = m3_holm_two_family_v1")
    out_dir = run_dir / "report"
    out_dir.mkdir(exist_ok=True)
    if figures:
        fig_verdicts(summary, out_dir / "verdicts.png")
        fig_tradeoff(summary, rows, out_dir / "tradeoff.png")
        fig_null_pvalues(rows, out_dir / "null_pvalues.png")

    pc = summary["per_condition"]
    conds = _ordered_conditions(summary)
    fv = summary["family_validation"]
    cfg = manifest["config"]
    L = [
        f"# Controlled audit report: `{cfg['name']}`",
        "",
        f"- Replicates OK: **{summary['n_replicates_ok']}**; failed: {summary['failed_replicates'] or 'none'}",
        f"- base_seed {cfg['base_seed']}; config sha256 `{manifest['config_sha256'][:16]}…`; "
        f"code sha256 `{manifest['code_sha256'][:16]}…`",
        f"- forget_mode {cfg['data']['forget_mode']}, forget_fraction {cfg['data']['forget_fraction']}; "
        f"stratified family: {cfg['audit'].get('stratify_by_class', True)}; "
        f"permutations {cfg['audit'].get('n_permutations', 9999)}",
        "",
        "> Rates and intervals are conditional on the digits dataset, this MLP, these split sizes and "
        "this design. `NO_EVIDENCE_OF_DIFFERENCE` is **not** evidence of forgetting.",
        "",
        "## Validity check (pre-specified)",
        "",
        f"- Criterion: {fv['criterion']}",
        f"- reference_a false-verdict rate: {_fmt_rate(fv['reference_a_false_verdict'])}; "
        f"one-sided CP upper 95% = {fv['reference_a_false_verdict']['cp_one_sided_upper95']:.3f} "
        f"→ **criterion {'MET' if fv['criterion_met'] else 'NOT MET'}**",
        f"- reference_b (replication): {_fmt_rate(fv['reference_b_false_verdict_replication'])}",
        "- KS uniformity of reference_a p-values: "
        + ", ".join(f"{k} p={v:.3f}" for k, v in fv["ks_uniformity_reference_a_pvalues"].items() if v is not None),
        "",
        "## Verdict rates by condition",
        "",
        "| condition | ground truth | any verdict (Wilson 95%) | under | over | both | min-P option (diagnostic) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in conds:
        f = pc[c]["family"]
        v = f["verdicts"]
        L.append(
            f"| {c} | {pc[c]['ground_truth_influence']} | {_fmt_rate(f['any_non_none'])} | "
            f"{v['RESIDUAL_MEMBERSHIP_DETECTED']['rate']:.3f} | {v['OVER_FORGETTING_DETECTED']['rate']:.3f} | "
            f"{v['DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS']['rate']:.3f} | "
            f"{f['option_minP_any_non_none']['rate']:.3f} |")
    if "reference_calibrated" in fv:
        rcv = fv["reference_calibrated"]
        L += ["", "## Secondary family: reference-calibrated (auditor has an independent retrain)", "",
              "Same tests on d = loss(audited) − loss(reference_b). Reported separately; not combined "
              "with the primary verdict.", "",
              f"- Validity: reference_a RC false-verdict rate {_fmt_rate(rcv['reference_a_false_verdict'])}; "
              f"one-sided CP upper 95% = {rcv['reference_a_false_verdict']['cp_one_sided_upper95']:.3f} → "
              f"**criterion {'MET' if rcv['criterion_met'] else 'NOT MET'}**", "",
              "| condition | ground truth | any RC verdict (Wilson 95%) | under | over | both |",
              "|---|---|---|---|---|---|"]
        for c in conds:
            if "rc_family" not in pc[c]:
                continue
            f = pc[c]["rc_family"]
            v = f["verdicts"]
            L.append(f"| {c} | {pc[c]['ground_truth_influence']} | {_fmt_rate(f['any_non_none'])} | "
                     f"{v['RESIDUAL_MEMBERSHIP_DETECTED']['rate']:.3f} | "
                     f"{v['OVER_FORGETTING_DETECTED']['rate']:.3f} | "
                     f"{v['DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS']['rate']:.3f} |")
    L += ["", "## Pre-specified outcome per audited model (utility gate overrides the verdict)", "",
          "Gate: derived models fail if the divergence guard tripped or test/retain accuracy fell "
          "> 2 pp below the replicate's original. A NONE verdict on a gate-failed model is not a pass.", "",
          "| condition | FAILED_UTILITY | diverged | under | over | both | NONE | extreme-forget-loss flag |",
          "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        o = pc[c].get("outcome")
        if not o:
            continue
        L.append(f"| {c} | {o['FAILED_UTILITY']['k']}/{o['FAILED_UTILITY']['n']} | {o['diverged']['k']} | "
                 f"{o['RESIDUAL_MEMBERSHIP_DETECTED']['k']} | {o['OVER_FORGETTING_DETECTED']['k']} | "
                 f"{o['DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS']['k']} | {o['NO_EVIDENCE_OF_DIFFERENCE']['k']} | "
                 f"{o['extreme_forget_loss_flag']['k']} |")
    L += ["", "![verdicts](verdicts.png)", "",
          "## Utility and forgetting (mean [95% t-interval] over replicates; collapsed replicates included — "
          "see the outcome table)", "",
          "| condition | retain acc | test acc | test macro-F1 | forget acc | forget mean loss | "
          "TV to reference_a (forget) | legacy MW flag rate | fit s (wall) | fit s (CPU) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        e = pc[c]
        tv = _fmt_mean(e["forget_tv_vs_ref"]) if "forget_tv_vs_ref" in e else "—"
        # CPU time is unaffected by machine sleep; absent in runs made before it was recorded.
        cpu = f"{e['info_fit_cpu_seconds']['mean']:.2f}" if "info_fit_cpu_seconds" in e else "—"
        L.append(f"| {c} | {_fmt_mean(e['retain_accuracy'])} | {_fmt_mean(e['test_accuracy'])} | "
                 f"{_fmt_mean(e['test_macro_f1'])} | {_fmt_mean(e['forget_accuracy'])} | "
                 f"{_fmt_mean(e['forget_mean_loss'])} | {tv} | {e['mia_flag_rate']['rate']:.3f} | "
                 f"{e['info_fit_seconds']['mean']:.2f} | {cpu} |")
    L += ["", "![tradeoff](tradeoff.png)", "",
          "## Null calibration", "", "![null p-values](null_pvalues.png)", "",
          "## Notes", "",
          "- Within a replicate, conditions share splits; unchanged_control is the original model; "
          "reference_a/b are not independent trials.",
          "- Fine-tuning and unlearning-method conditions have **unknown** ground truth; their verdict "
          "rates describe the audit's response, not whether the method 'worked'.",
          "- The min-P column is a post-hoc diagnostic, not part of the frozen decision rule.", ""]
    path = out_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)
    print(build_report(args.run_dir, figures=not args.no_figures))


if __name__ == "__main__":
    main()
