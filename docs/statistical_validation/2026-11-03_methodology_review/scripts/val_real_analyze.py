"""Validation experiment V-REAL analysis (exploratory; review only).

Reads per-sample losses saved by val_real_train.py (150 replicates, base_seed 2000).
Reference = never trained on forget (null true). Original = trained on forget (alternative).
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, r"V:\PROJECTS\Projects_5th_sem\AIML_PROJECT\src")
from unlearnbench.audit import (  # noqa: E402
    calibrate_threshold, member_test, nominal_fpr, threshold_attack, wilson_interval,
)

D = Path(__file__).parent / "real"
REPS = [np.load(p) for p in sorted(D.glob("rep*.npz"))]
RNG = np.random.default_rng(7)
ALPHA, B = 0.05, 2000


def perm_mean_p(m, e, cls_m=None, cls_e=None):
    """One-sided permutation test on mean(e)-mean(m). If classes are given, permute within class."""
    pool = np.r_[m, e]
    k, n = len(m), len(pool)
    obs = e.mean() - m.mean()
    if cls_m is None:
        idx = np.argsort(RNG.random((B, n)), axis=1)
    else:
        cls = np.r_[cls_m, cls_e]
        idx = np.tile(np.arange(n), (B, 1))
        for c in np.unique(cls):
            pos = np.flatnonzero(cls == c)
            idx[:, pos] = pos[np.argsort(RNG.random((B, len(pos))), axis=1)]
    perm = pool[idx]
    stat = perm[:, k:].mean(1) - perm[:, :k].mean(1)
    return (np.sum(stat >= obs - 1e-12) + 1) / (B + 1)


def tail_p(m, e, cal):
    tau = np.quantile(cal, 0.9)
    a, b = int(np.sum(m > tau)), int(np.sum(e > tau))
    return stats.fisher_exact([[a, len(m) - a], [b, len(e) - b]], alternative="less").pvalue


def tests(L, r, forget=None, ev=None, cal=None, e_loss=None, cal_loss=None):
    """All statistics for one model's losses L on one replicate's splits."""
    f = r["forget"] if forget is None else forget
    ev = r["audit_eval"] if ev is None else ev
    cal = r["audit_cal"] if cal is None else cal
    y = r["y"]
    m = L[f]
    e = L[ev] if e_loss is None else e_loss
    c = L[cal] if cal_loss is None else cal_loss
    thr = calibrate_threshold(c, 0.1)
    att = threshold_attack(thr, m, e)
    return {
        "mw": member_test(m, e)["p_value"],
        "perm_mean": perm_mean_p(m, e),
        "perm_mean_strat": perm_mean_p(m, e, y[f], y[ev]) if e_loss is None else np.nan,
        "tail_fisher": tail_p(m, e, c),
        "attack_tpr": att["tpr"],
        "attack_fpr_eval": att["fpr"],
    }


def rate_line(ps):
    ps = np.asarray(ps)
    k = int(np.sum(ps < ALPHA))
    lo, hi = wilson_interval(k, len(ps))
    return f"{k:3d}/{len(ps)} = {k / len(ps):.3f} [{lo:.3f},{hi:.3f}]"


def report(title, rows, keys=("mw", "perm_mean", "perm_mean_strat", "tail_fisher")):
    print(title)
    for key in keys:
        vals = [x[key] for x in rows if not np.isnan(x[key])]
        if vals:
            ks = stats.kstest(vals, "uniform").pvalue
            print(f"   {key:16s} reject@0.05 {rate_line(vals)}   KS-uniform p={ks:.3f}")


def main():
    n = len(REPS)
    print(f"V-REAL: {n} replicates; sizes forget={len(REPS[0]['forget'])} "
          f"eval={len(REPS[0]['audit_eval'])} cal={len(REPS[0]['audit_cal'])}")
    print("n_iter (ref, orig) distinct values:",
          sorted({int(r['ref_s0_n_iter']) for r in REPS}), sorted({int(r['orig_s0_n_iter']) for r in REPS}))

    ref = [tests(r["ref_s0_loss"], r) for r in REPS]
    orig = [tests(r["orig_s0_loss"], r) for r in REPS]
    report("[A] NULL: reference model (never saw forget) -> empirical FPR", ref)
    report("[B] POWER: original model (trained on forget) -> detection rate", orig)
    for name, rows in (("reference", ref), ("original", orig)):
        tpr = np.array([x["attack_tpr"] for x in rows])
        fpr = np.array([x["attack_fpr_eval"] for x in rows])
        print(f"   threshold attack {name:9s}: TPR(forget) mean {tpr.mean():.4f} sd {tpr.std(ddof=1):.4f};"
              f" FPR(eval) mean {fpr.mean():.4f} sd {fpr.std(ddof=1):.4f}; nominal {nominal_fpr(180, 0.1):.4f}")

    # Class composition of forget vs stratified audit_eval.
    dev = []
    for r in REPS:
        y = r["y"]
        pf = np.bincount(y[r["forget"]], minlength=10) / len(r["forget"])
        pe = np.bincount(y[r["audit_eval"]], minlength=10) / len(r["audit_eval"])
        dev.append(np.abs(pf - pe).max())
    print(f"[C] class composition: max |p_forget(c) - p_eval(c)| mean {np.mean(dev):.3f}, max {np.max(dev):.3f}")
    # Does over-representation of a class in forget raise the reference's forget loss?
    corr = []
    for r in REPS:
        y, L = r["y"], r["ref_s0_loss"]
        f, e = r["forget"], r["audit_eval"]
        excess = np.bincount(y[f], minlength=10) / len(f) - np.bincount(y[e], minlength=10) / len(e)
        cls_loss = np.array([L[e][y[e] == c].mean() for c in range(10)])
        corr.append(np.sum(excess * cls_loss))
    print(f"    composition-induced shift in reference forget mean loss: mean {np.mean(corr):+.4f}, sd {np.std(corr):.4f}")

    print("[D] SAMPLE SIZE: random subsets of forget (eval unchanged)")
    for k in (25, 50):
        sub = [RNG.choice(r["forget"], size=k, replace=False) for r in REPS]
        rr = [tests(r["ref_s0_loss"], r, forget=s) for r, s in zip(REPS, sub)]
        oo = [tests(r["orig_s0_loss"], r, forget=s) for r, s in zip(REPS, sub)]
        for key in ("mw", "perm_mean", "tail_fisher"):
            print(f"   |forget|={k:3d} {key:12s} FPR(ref) {rate_line([x[key] for x in rr])}  "
                  f"power(orig) {rate_line([x[key] for x in oo])}")

    print("[E] OUTLIER: one forget loss replaced by 27.63 (= -log 1e-12)")
    for name in ("ref", "orig"):
        rows = []
        for r in REPS:
            L = r[f"{name}_s0_loss"].copy()
            L[r["forget"][0]] = 27.63
            rows.append(tests(L, r))
        for key in ("mw", "perm_mean", "tail_fisher"):
            print(f"   {name:4s} {key:12s} reject {rate_line([x[key] for x in rows])}")

    print("[F] DISTRIBUTION SHIFT: non-member pool (eval and cal) given Gaussian pixel noise; members clean")
    for sig in ("noise1", "noise2"):
        rows = [tests(r["ref_s0_loss"], r, e_loss=r[f"ref_s0_loss_{sig}"][r["audit_eval"]],
                      cal_loss=r[f"ref_s0_loss_{sig}"][r["audit_cal"]]) for r in REPS]
        print(f"   {sig}: reference (null of 'no membership' is TRUE)")
        for key in ("mw", "perm_mean", "tail_fisher"):
            print(f"      {key:12s} false-positive {rate_line([x[key] for x in rows])}")
    # Class-mix shift: eval pool restricted to the 5 classes with highest cal loss (selected on cal).
    rows = []
    for r in REPS:
        y, L = r["y"], r["ref_s0_loss"]
        cal = r["audit_cal"]
        hard = np.argsort([-L[cal][y[cal] == c].mean() for c in range(10)])[:5]
        ev = r["audit_eval"][np.isin(y[r["audit_eval"]], hard)]
        rows.append(tests(L, r, ev=ev))
    print("   class-mix shift: non-member eval pool = 5 hardest classes only")
    for key in ("mw", "perm_mean", "tail_fisher"):
        print(f"      {key:12s} false-positive {rate_line([x[key] for x in rows])}")

    print("[G] MODEL-SEED SENSITIVITY: 10 replicates x 5 seeds (same split)")
    for name in ("ref", "orig"):
        flips = {k: 0 for k in ("mw", "perm_mean", "tail_fisher")}
        sds = {k: [] for k in flips}
        for r in [r for r in REPS if f"{name}_s4_loss" in r.files]:
            res = [tests(r[f"{name}_s{j}_loss"], r) for j in range(5)]
            for key in flips:
                ps = np.array([x[key] for x in res])
                flips[key] += int(0 < np.sum(ps < ALPHA) < 5)
                sds[key].append(np.log10(ps).std())
        print(f"   {name:4s} replicates where seeds disagree on the decision: "
              + ", ".join(f"{k}={v}/10" for k, v in flips.items())
              + "; mean sd(log10 p) across seeds: "
              + ", ".join(f"{k}={np.mean(v):.2f}" for k, v in sds.items()))


if __name__ == "__main__":
    main()
