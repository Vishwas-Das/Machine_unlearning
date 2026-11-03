"""Supplement to Part C: one-sided Clopper-Pearson 95% upper bound (guaranteed coverage)."""
import numpy as np
from scipy import stats
for n in (100, 150, 200, 250, 300, 400, 500):
    k = np.arange(n + 1)
    ub = np.where(k == n, 1.0, stats.beta.ppf(0.95, k + 1, np.maximum(n - k, 1e-9)))
    row = [f"P(CP1s-UB<0.10|p={p})={np.sum(stats.binom.pmf(k, n, p) * (ub < 0.10)):.3f}" for p in (0.025, 0.035, 0.05)]
    print(f"n={n}  " + "  ".join(row) + f"  CP1s-UB at k=0.05n: {ub[round(0.05*n)]:.3f}")
