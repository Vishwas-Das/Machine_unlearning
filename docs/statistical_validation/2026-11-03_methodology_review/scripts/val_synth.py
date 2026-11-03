"""Validation experiment V-SYNTH (exploratory; review only).

Synthetic per-sample losses shaped like the pilot: a log-normal "body" centred near 1e-3
plus a heavy "tail" (misclassified / hard samples). Non-members have tail mass 0.11.
All tests are one-sided "members have lower loss".
"""
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, r"V:\PROJECTS\Projects_5th_sem\AIML_PROJECT\src")
from unlearnbench.audit import bootstrap_mean_ci, calibrate_threshold, nominal_fpr  # noqa: E402

RNG = np.random.default_rng(20261103)
ALPHA = 0.05
N_CAL, N_EVAL = 180, 180


def draw(n, tail, body_scale=1.0):
    body = 10 ** RNG.normal(-3.0, 0.5, n) * body_scale
    is_tail = RNG.random(n) < tail
    tail_loss = RNG.exponential(1.0, n) + 0.1
    return np.where(is_tail, tail_loss, body)


def perm_mean_p(m, e, B=1000):
    """Vectorised one-sided permutation test on mean(e) - mean(m); Phipson-Smyth p-value."""
    pool = np.r_[m, e]
    k = len(m)
    obs = e.mean() - m.mean()
    idx = np.argsort(RNG.random((B, len(pool))), axis=1)
    perm = pool[idx]
    stat = perm[:, k:].mean(1) - perm[:, :k].mean(1)
    return (np.sum(stat >= obs - 1e-12) + 1) / (B + 1)


def mw_p(m, e):
    return stats.mannwhitneyu(m, e, alternative="less").pvalue


def tail_fisher_p(m, e, cal):
    """Count of high-loss samples (tau = 90th pct of the calibration non-members)."""
    tau = np.quantile(cal, 0.9)
    a, b = int(np.sum(m > tau)), int(np.sum(e > tau))
    table = [[a, len(m) - a], [b, len(e) - b]]
    return stats.fisher_exact(table, alternative="less").pvalue


def run_scenario(n_trials, n_forget, tail_m, tail_e=0.11, body_scale_m=1.0, outlier=None):
    rej = {"mw": 0, "perm_mean": 0, "tail_fisher": 0}
    for _ in range(n_trials):
        m = draw(n_forget, tail_m, body_scale_m)
        if outlier is not None:
            m[0] = outlier
        e, cal = draw(N_EVAL, tail_e), draw(N_CAL, tail_e)
        rej["mw"] += mw_p(m, e) < ALPHA
        rej["perm_mean"] += perm_mean_p(m, e) < ALPHA
        rej["tail_fisher"] += tail_fisher_p(m, e, cal) < ALPHA
    return {k: v / n_trials for k, v in rej.items()}


def wilson(p, n):
    z = 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"[{max(0, c - h):.3f},{min(1, c + h):.3f}]"


def main():
    t0 = time.perf_counter()
    print("S1 NULL (exchangeable; tail 0.11 both), n_forget=108, 2000 trials:")
    r = run_scenario(2000, 108, 0.11)
    print("   ", {k: f"{v:.3f} {wilson(v, 2000)}" for k, v in r.items()})

    print("S1b NULL with forget n=25, 2000 trials:")
    r = run_scenario(2000, 25, 0.11)
    print("   ", {k: f"{v:.3f} {wilson(v, 2000)}" for k, v in r.items()})

    print("S2 POWER vs tail-mass difference (members tail p_m vs 0.11), n_forget=108, 1000 trials:")
    for p_m in (0.08, 0.05, 0.02):
        r = run_scenario(1000, 108, p_m)
        print(f"   p_m={p_m}:", {k: f"{v:.3f}" for k, v in r.items()})

    print("S2b POWER vs body shift only (member body losses x0.5, equal tails), n=108, 1000 trials:")
    r = run_scenario(1000, 108, 0.11, body_scale_m=0.5)
    print("   ", {k: f"{v:.3f}" for k, v in r.items()})

    print("S3 SAMPLE SIZE (p_m=0.02 vs 0.11), 1000 trials:")
    for n in (25, 50, 108, 250):
        r = run_scenario(1000, n, 0.02)
        print(f"   n_forget={n}:", {k: f"{v:.3f}" for k, v in r.items()})

    print("S4 OUTLIER: one member loss set to 27.63 (=-log 1e-12), p_m=0.02, n=108, 1000 trials:")
    r = run_scenario(1000, 108, 0.02, outlier=27.63)
    print("   ", {k: f"{v:.3f}" for k, v in r.items()})
    print("S4b OUTLIER under NULL (one member loss 27.63), 2000 trials:")
    r = run_scenario(2000, 108, 0.11, outlier=27.63)
    print("   ", {k: f"{v:.3f} {wilson(v, 2000)}" for k, v in r.items()})

    print("S5 STREISAND (members have MORE high-loss: p_m=0.25 vs 0.11), one-sided tests, 1000 trials:")
    r = run_scenario(1000, 108, 0.25)
    print("   ", {k: f"{v:.3f}" for k, v in r.items()}, "(a two-sided test would be needed)")

    print("S6 THRESHOLD: conditional FPR given one calibration set (uniform scores, n_cal=180, fpr=0.1):")
    cond = np.array([calibrate_threshold(RNG.random(N_CAL), 0.1) for _ in range(20000)])
    k = int(np.floor(0.1 * (N_CAL + 1)))
    a, b = k, N_CAL + 1 - k
    print(f"    mean {cond.mean():.4f} (nominal {nominal_fpr(N_CAL, 0.1):.4f}); sd {cond.std():.4f} "
          f"(Beta({a},{b}) sd {np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))):.4f}); "
          f"P(cond FPR > 0.13) = {np.mean(cond > 0.13):.3f}")

    print("S7 BOOTSTRAP percentile CI coverage of the mean (2000 sims, B=2000):")
    for dist in ("normal", "lognormal"):
        for n in (5, 50):
            hits = 0
            for i in range(2000):
                v = RNG.normal(0, 1, n) if dist == "normal" else RNG.lognormal(0, 1, n)
                mu = 0.0 if dist == "normal" else np.exp(0.5)
                lo, hi = bootstrap_mean_ci(v, n_boot=2000, seed=i)
                hits += lo <= mu <= hi
            print(f"    {dist:9s} n={n:2d}: coverage {hits / 2000:.3f} (target 0.95)")
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
