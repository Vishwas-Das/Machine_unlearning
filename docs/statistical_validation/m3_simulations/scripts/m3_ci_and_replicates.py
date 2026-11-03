"""M3: coverage of reporting intervals, and the replicate-count calculation.

Part A (exact, no simulation): coverage of the Wilson and Clopper-Pearson 95% intervals for a
         binomial rate, for n in 5..500 and p over a grid.
Part B (Monte Carlo): coverage of 95% CIs for a mean (percentile bootstrap, Student t, BCa)
         at n in {5, 10, 20, 50, 100, 200} for four replicate-level distributions.
         RNG: SeedSequence([20261105, dist, n]).
Part C (exact): replicate counts for (a) a Wilson upper bound excluding 0.10 when the true
         Type I rate is <= 0.05, and (b) a given half-width for detection rates.
Writes ../results/ci_coverage.json and ../results/replicate_count.json; prints the tables.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "results"
Z = stats.norm.ppf(0.975)


def wilson(k, n):
    k = np.asarray(k, float)
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    lo = np.where(k == 0, 0.0, np.maximum(0, c - h))
    hi = np.where(k == n, 1.0, np.minimum(1, c + h))
    return lo, hi


def clopper(k, n):
    k = np.asarray(k, float)
    lo = np.where(k == 0, 0.0, stats.beta.ppf(0.025, np.maximum(k, 1e-9), n - k + 1))
    hi = np.where(k == n, 1.0, stats.beta.ppf(0.975, k + 1, np.maximum(n - k, 1e-9)))
    return lo, hi


def exact_coverage(method, n, p):
    k = np.arange(n + 1)
    lo, hi = method(k, n)
    pmf = stats.binom.pmf(k, n, p)
    cov = float(np.sum(pmf * ((lo <= p) & (p <= hi))))
    width = float(np.sum(pmf * (hi - lo)))
    return cov, width


def part_a():
    grid = np.round(np.arange(0.01, 0.991, 0.01), 2)
    rows = []
    for n in (5, 10, 20, 30, 50, 100, 150, 200, 300, 500):
        for name, m in (("wilson", wilson), ("clopper_pearson", clopper)):
            covs = np.array([exact_coverage(m, n, p)[0] for p in grid])
            rows.append({
                "n": n, "method": name,
                "cov_p0.05": exact_coverage(m, n, 0.05)[0],
                "cov_p0.50": exact_coverage(m, n, 0.50)[0],
                "cov_p0.90": exact_coverage(m, n, 0.90)[0],
                "min_cov_grid": float(covs.min()), "mean_cov_grid": float(covs.mean()),
                "frac_grid_below_0.93": float(np.mean(covs < 0.93)),
                "mean_width_p0.05": exact_coverage(m, n, 0.05)[1],
                "mean_width_p0.50": exact_coverage(m, n, 0.50)[1],
            })
    return rows


DISTS = {
    "normal": (lambda r, s: r.normal(0, 1, s), 0.0),
    "lognormal_s1": (lambda r, s: r.lognormal(0, 1, s), math.exp(0.5)),
    "beta_2_8": (lambda r, s: r.beta(2, 8, s), 0.2),
    # replicate-level mean-loss-like: 90% near 0, 10% Exp(1)+0.1 tail
    "loss_mixture": (lambda r, s: np.where(r.random(s) < 0.1, r.exponential(1, s) + 0.1,
                                            r.lognormal(-6.9, 1.15, s)),
                     0.1 * 1.1 + 0.9 * math.exp(-6.9 + 1.15 ** 2 / 2)),
}


def part_b():
    rows = []
    for di, (dname, (draw, mu)) in enumerate(DISTS.items()):
        for n in (5, 10, 20, 50, 100, 200):
            rng = np.random.default_rng(np.random.SeedSequence([20261105, di, n]))
            n_sim = 2000 if n <= 50 else 1000
            nb = 1999
            hit = {"percentile": 0, "t": 0, "bca": 0}
            width = {"percentile": 0.0, "t": 0.0, "bca": 0.0}
            for _ in range(n_sim):
                x = draw(rng, n)
                bm = x[rng.integers(0, n, size=(nb, n))].mean(axis=1)
                th = x.mean()
                lo, hi = np.quantile(bm, [0.025, 0.975])
                hit["percentile"] += lo <= mu <= hi; width["percentile"] += hi - lo
                s = x.std(ddof=1)
                h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
                hit["t"] += th - h <= mu <= th + h; width["t"] += 2 * h
                prop = (np.sum(bm < th) + 0.5 * np.sum(bm == th)) / nb
                z0 = stats.norm.ppf(min(max(prop, 1e-10), 1 - 1e-10))
                jack = (x.sum() - x) / (n - 1)
                d = jack.mean() - jack
                den = 6.0 * np.sum(d ** 2) ** 1.5
                a = np.sum(d ** 3) / den if den > 0 else 0.0
                qs = [stats.norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq))) for zq in (-Z, Z)]
                lo, hi = np.quantile(bm, qs)
                hit["bca"] += lo <= mu <= hi; width["bca"] += hi - lo
            for k in hit:
                rows.append({"dist": dname, "n": n, "method": k, "n_sim": n_sim,
                             "coverage": hit[k] / n_sim, "mean_width": width[k] / n_sim})
            print(f"  B {dname:13s} n={n:3d} " + "  ".join(
                f"{k}={hit[k] / n_sim:.3f}" for k in hit), flush=True)
    return rows


def part_c():
    out = {"typeI": [], "halfwidth": [], "inflation_detect": []}
    for n in (50, 100, 150, 200, 250, 300, 400, 500, 600):
        k = np.arange(n + 1)
        lo, hi = wilson(k, n)
        row = {"n": n}
        for p in (0.025, 0.04, 0.05):
            row[f"P(UB<0.10 | p={p})"] = float(np.sum(stats.binom.pmf(k, n, p) * (hi < 0.10)))
        k05 = int(round(0.05 * n))
        row["UB_at_k=0.05n"] = float(hi[k05])
        out["typeI"].append(row)
        # detection of an inflated rate: P(Wilson LB > 0.05 | p = 0.10)
        out["inflation_detect"].append({"n": n, "P(LB>0.05 | p=0.10)":
                                        float(np.sum(stats.binom.pmf(k, n, 0.10) * (lo > 0.05)))})
        hw = {}
        for p in (0.5, 0.8, 0.9, 0.95):
            kk = int(round(p * n))
            l2, h2 = wilson(kk, n)
            hw[f"p={p}"] = float((h2 - l2) / 2)
        out["halfwidth"].append({"n": n, **hw})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Part A: exact coverage of 95% rate intervals")
    a = part_a()
    print(f"{'n':>4} {'method':16s} {'cov@.05':>8} {'cov@.5':>8} {'cov@.9':>8} {'min(grid)':>9} {'mean(grid)':>10} {'w@.05':>7} {'w@.5':>7}")
    for r in a:
        print(f"{r['n']:4d} {r['method']:16s} {r['cov_p0.05']:8.3f} {r['cov_p0.50']:8.3f} {r['cov_p0.90']:8.3f} "
              f"{r['min_cov_grid']:9.3f} {r['mean_cov_grid']:10.3f} {r['mean_width_p0.05']:7.3f} {r['mean_width_p0.50']:7.3f}")
    print("\nPart B: Monte Carlo coverage of 95% CIs for a mean")
    b = part_b()
    json.dump({"rates": a, "means": b}, open(OUT / "ci_coverage.json", "w"), indent=1)
    print("\nPart C: replicate counts")
    c = part_c()
    for r in c["typeI"]:
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    for r in c["inflation_detect"]:
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    for r in c["halfwidth"]:
        print("  half-width " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    json.dump(c, open(OUT / "replicate_count.json", "w"), indent=1)


if __name__ == "__main__":
    main()
