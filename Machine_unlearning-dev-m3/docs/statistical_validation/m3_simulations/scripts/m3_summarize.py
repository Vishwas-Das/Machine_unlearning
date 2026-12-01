"""Summarise M3 synthetic and real p-values: rejection rates with Wilson 95% intervals,
Holm-family verdict rates, and KS uniformity of null p-values.
Writes ../results/synth_rates.csv, ../results/real_rates.csv and prints markdown tables.
"""
from __future__ import annotations

import csv
import glob
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3_synth as ms  # noqa: E402

ri = ms.ri
RES = HERE.parent / "results"
CANDS = ms.CANDS
IDX = {c: i for i, c in enumerate(CANDS)}
FAM = ("mw_rank", "capped_mean", "high_tail")
A = 0.05


def wil(k, n):
    lo, hi = ri.wilson_interval(int(k), int(n))
    return lo, hi


def fmt(k, n):
    lo, hi = wil(k, n)
    return f"{k / n:.3f} [{lo:.3f},{hi:.3f}]"


def holm_any(P, alpha):
    """P: (n, m). Holm rejects at least one hypothesis iff min p <= alpha/m."""
    return P.min(axis=1) <= alpha / P.shape[1]


def family(pu, po, mode="strat", a_u=0.025, a_o=0.025):
    cols = [IDX[f"{c}|{mode}"] for c in FAM]
    u = holm_any(pu[:, cols], a_u)
    o = holm_any(po[:, cols], a_o)
    return u, o


def rows_for(name, pu, po, legacy, n_f=None):
    n = len(pu)
    out = []
    for c in CANDS:
        i = IDX[c]
        ku, ko = int(np.sum(pu[:, i] <= A)), int(np.sum(po[:, i] <= A))
        out.append(dict(scenario=name, n_f=n_f, stat=c, n=n, rej_under=ku / n,
                        under_lo=wil(ku, n)[0], under_hi=wil(ku, n)[1], rej_over=ko / n,
                        over_lo=wil(ko, n)[0], over_hi=wil(ko, n)[1]))
    for mode, au, ao, tag in (("strat", .025, .025, "FAMILY_strat_0.025x2"),
                              ("unstrat", .025, .025, "FAMILY_unstrat_0.025x2"),
                              ("strat", .05, .05, "FAMILY_strat_0.05x2")):
        u, o = family(pu, po, mode, au, ao)
        ku, ko, ka = int(u.sum()), int(o.sum()), int((u | o).sum())
        out.append(dict(scenario=name, n_f=n_f, stat=tag, n=n, rej_under=ku / n,
                        under_lo=wil(ku, n)[0], under_hi=wil(ku, n)[1], rej_over=ko / n,
                        over_lo=wil(ko, n)[0], over_hi=wil(ko, n)[1], rej_any=ka / n,
                        any_lo=wil(ka, n)[0], any_hi=wil(ka, n)[1]))
    if legacy is not None:
        k = int(np.sum(legacy <= A))
        out.append(dict(scenario=name, n_f=n_f, stat="legacy_scipy_mw_less", n=n, rej_under=k / n,
                        under_lo=wil(k, n)[0], under_hi=wil(k, n)[1]))
    return out


def load_synth():
    data = {}
    for f in glob.glob(str(RES / "synth_pvalues" / "*.npz")):
        scen, nf, _ = Path(f).stem.split("__")
        d = np.load(f)
        key = (scen, int(nf[1:]))
        data.setdefault(key, []).append((d["pu"], d["po"], d["legacy_mw"]))
    return {k: tuple(np.concatenate(z) for z in zip(*v)) for k, v in data.items()}


SHOW = ["mw_rank|unstrat", "raw_mean|unstrat", "welch_t|unstrat", "trimmed10|unstrat",
        "capped_mean|unstrat", "high_tail|unstrat", "low_tail|unstrat",
        "mw_rank|strat", "raw_mean|strat", "capped_mean|strat", "high_tail|strat",
        "capped_q90|strat", "capped_q99|strat"]
SHORT = {"mw_rank": "MW", "raw_mean": "Mean", "welch_t": "Welch", "trimmed10": "Trim10",
         "capped_mean": "Cap95", "high_tail": "HiTail", "low_tail": "LoTail",
         "capped_q90": "Cap90", "capped_q99": "Cap99"}


def short(c):
    s, m = c.split("|")
    return SHORT[s] + ("-s" if m == "strat" else "")


def table(rowsets, direction, title, with_ci_for=("FAMILY_strat_0.025x2",)):
    print(f"\n### {title}\n")
    hdr = ["scenario", "n_F"] + [short(c) for c in SHOW] + ["FAM(dir)", "FAM(any)", "FAM-unstrat(dir)", "FAM 0.05x2(dir)"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    key = "rej_under" if direction == "U" else "rej_over"
    lo, hi = ("under_lo", "under_hi") if direction == "U" else ("over_lo", "over_hi")
    for (name, nf), rows in rowsets:
        by = {r["stat"]: r for r in rows}
        cells = [name, str(nf)] + [f"{by[c][key]:.3f}" for c in SHOW]
        f = by["FAMILY_strat_0.025x2"]
        cells.append(f"**{f[key]:.3f}** [{f[lo]:.3f},{f[hi]:.3f}]")
        cells.append(f"{f['rej_any']:.3f} [{f['any_lo']:.3f},{f['any_hi']:.3f}]")
        cells.append(f"{by['FAMILY_unstrat_0.025x2'][key]:.3f}")
        cells.append(f"{by['FAMILY_strat_0.05x2'][key]:.3f}")
        print("| " + " | ".join(cells) + " |")


def ks_line(name, pu, po):
    parts = []
    for c in ("mw_rank|strat", "capped_mean|strat", "high_tail|strat", "raw_mean|strat"):
        parts.append(f"{short(c)} U:{stats.kstest(pu[:, IDX[c]], 'uniform').pvalue:.2f}"
                     f" O:{stats.kstest(po[:, IDX[c]], 'uniform').pvalue:.2f}")
    print(f"  KS uniformity {name}: " + "; ".join(parts))


def synth():
    data = load_synth()
    allrows = []
    groups = {}
    for (scen, nf), (pu, po, leg) in sorted(data.items(), key=lambda t: (list(ms.SCEN).index(t[0][0]), t[0][1])):
        rows = rows_for(scen, pu, po, leg, nf)
        allrows += rows
        groups.setdefault(scen, []).append(((scen, nf), rows))
    with open(RES / "synth_rates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in allrows for k in r}))
        w.writeheader(); w.writerows(allrows)
    print("# SYNTHETIC (one-sided per-test rate at alpha=0.05; FAM = Holm family, stratified, 0.025 per direction)")
    nulls = [s for s in ms.SCEN if ms.SCEN[s]["kind"] == "null"]
    for d in ("U", "O"):
        table([x for s in nulls for x in groups[s]], d,
              f"Null scenarios: false rejection, direction {'UNDER (F lower)' if d == 'U' else 'OVER (F higher)'}")
    table([x for s in ms.SCEN if ms.SCEN[s]["kind"] == "U" for x in groups[s]], "U", "Under-forgetting alternatives: power (UNDER direction)")
    table([x for s in ms.SCEN if ms.SCEN[s]["kind"] == "U" for x in groups[s]], "O", "Under-forgetting alternatives: WRONG-direction rate (OVER)")
    table([x for s in ms.SCEN if ms.SCEN[s]["kind"] == "O" for x in groups[s]], "O", "Over-forgetting alternatives: power (OVER direction)")
    table([x for s in ms.SCEN if ms.SCEN[s]["kind"] == "O" for x in groups[s]], "U", "Over-forgetting alternatives: WRONG-direction rate (UNDER)")
    print()
    for nf in ms.SIZES:
        pu, po, _ = data[("H0", nf)]
        ks_line(f"H0 n_F={nf}", pu, po)
        pu, po, _ = data[("H0_logn", nf)]
        ks_line(f"H0_logn n_F={nf}", pu, po)
    # correlation of family members' p-values under H0 (redundancy check, K4)
    pu, po, _ = data[("H0", 108)]
    cols = [IDX[f"{c}|strat"] for c in FAM]
    rho = stats.spearmanr(pu[:, cols]).statistic
    print(f"\n  Spearman correlation of family p_under under H0 (n_F=108), MW/Cap95/HiTail:\n{np.round(rho, 2)}")


def real():
    f = RES / "real_pvalues.npz"
    if not f.exists():
        print("no real_pvalues.npz yet"); return
    d = np.load(f)
    keys = sorted({k.rsplit("__", 1)[0] for k in d.files if "__" in k})
    allrows, groups = [], {}
    for key in keys:
        pu, po = d[f"{key}__pu"], d[f"{key}__po"]
        rows = rows_for(key, pu, po, d[f"{key}__legacy"])
        # protocol-as-implemented (exact stratified tail) verdicts
        v = d[f"{key}__verdict"]; vu = d[f"{key}__verdict_unstrat"]
        n = len(v)
        for tag, arr in (("PROTOCOL_audit()", v), ("PROTOCOL_audit(unstrat)", vu)):
            ku = int(np.isin(arr, [ri.VERDICT_UNDER, ri.VERDICT_BOTH]).sum())
            ko = int(np.isin(arr, [ri.VERDICT_OVER, ri.VERDICT_BOTH]).sum())
            ka = int((arr != ri.VERDICT_NONE).sum())
            rows.append(dict(scenario=key, stat=tag, n=n, rej_under=ku / n, under_lo=wil(ku, n)[0],
                             under_hi=wil(ku, n)[1], rej_over=ko / n, over_lo=wil(ko, n)[0],
                             over_hi=wil(ko, n)[1], rej_any=ka / n, any_lo=wil(ka, n)[0], any_hi=wil(ka, n)[1]))
        rows.append(dict(scenario=key, stat="attack_tpr_minus_fpr_mean", n=n,
                         rej_under=float(np.mean(d[f"{key}__tpr"] - d[f"{key}__fpr"]))))
        allrows += rows
        groups[key] = rows
    with open(RES / "real_rates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in allrows for k in r}))
        w.writeheader(); w.writerows(allrows)
    print("\n# REAL (exploratory). hard classes:", d["hard"].tolist())
    main_keys = [k for k in keys if "seed_" not in k]
    for direction in ("U", "O"):
        table([((k, ""), groups[k]) for k in main_keys], direction,
              f"Real losses: rate in direction {'UNDER' if direction == 'U' else 'OVER'}")
    print("\n### Protocol as implemented (audit(), exact stratified tail count, B=1999)\n")
    print("| config | n | UNDER verdict | OVER verdict | any verdict | unstratified any | legacy MW<0.05 | mean(TPR-FPR) attack |")
    print("|---|---|---|---|---|---|---|---|")
    for k in main_keys:
        by = {r["stat"]: r for r in groups[k]}
        p, pu_ = by["PROTOCOL_audit()"], by["PROTOCOL_audit(unstrat)"]
        n = p["n"]
        print(f"| {k} | {n} | {p['rej_under']:.3f} [{p['under_lo']:.3f},{p['under_hi']:.3f}] | "
              f"{p['rej_over']:.3f} [{p['over_lo']:.3f},{p['over_hi']:.3f}] | "
              f"{p['rej_any']:.3f} [{p['any_lo']:.3f},{p['any_hi']:.3f}] | {pu_['rej_any']:.3f} | "
              f"{by['legacy_scipy_mw_less']['rej_under']:.3f} | {by['attack_tpr_minus_fpr_mean']['rej_under']:+.3f} |")
    for k in ("v2000__ref_n108", "r3000__ref250"):
        if f"{k}__pu" in d.files:
            ks_line(k, d[f"{k}__pu"], d[f"{k}__po"])
    # seed sensitivity of protocol verdicts (reps 0..9, 5 model seeds each)
    print("\n### Model-seed sensitivity (V-REAL reps 0-9, 5 seeds per role)")
    for role in ("ref", "orig"):
        V = np.stack([d[f"v2000__seed_{role}_s{s}__verdict"] for s in range(5)], axis=1)
        n_dis = sum(len(set(row)) > 1 for row in V)
        frac = np.mean(V != ri.VERDICT_NONE)
        print(f"  {role}: replicates whose verdict changes across seeds: {n_dis}/10; "
              f"fraction of (rep, seed) with a non-null verdict: {frac:.2f}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "synth"):
        synth()
    if which in ("all", "real"):
        real()
