"""Loss-threshold membership-inference baseline and supporting statistics.

Setup (assumptions and failure modes: docs/statistical_validation/
2026-11-03_methodology_review/AUDIT_METHODOLOGY_REVIEW.md):
- Score: per-sample cross-entropy loss of the audited model; lower loss = "more member-like".
- Members: the forget set (samples the ORIGINAL model was trained on).
- Non-members: audit_eval samples, never trained on by any model.
- Threshold: chosen from audit_cal (non-members only), never from evaluated samples.
- Model-level decision: one-sided Mann-Whitney test of "forget losses are stochastically
  smaller than audit_eval losses". For a model never trained on the forget set, forget and
  audit_eval samples are APPROXIMATELY exchangeable: the forget set is a simple random
  sample of train while the audit pool is class-stratified, so their class mixes differ
  slightly (measured effect negligible on digits; see the review). Validity also requires
  the non-member pool to come from the same distribution as the forget set; under
  distribution shift these tests detect the shift, not membership.

A non-significant result does not show that a model has forgotten anything; the test may
simply lack power.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .metrics import PROB_EPS


def per_sample_loss(proba: np.ndarray, y: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Cross-entropy of each sample's true label under label-aligned probabilities."""
    col = np.clip(np.searchsorted(labels, y), 0, len(labels) - 1)
    if not np.array_equal(labels[col], y):
        raise ValueError("y contains labels not in the label set")
    p_true = proba[np.arange(len(y)), col]
    return -np.log(np.clip(p_true, PROB_EPS, 1.0))


def membership_auc(member_loss: np.ndarray, nonmember_loss: np.ndarray) -> float:
    """P(member loss < non-member loss) + 0.5 * P(tie). 0.5 = no separation.

    Computed from mid-ranks (O(n log n) memory/time instead of an n_m x n_n matrix).
    """
    m = np.asarray(member_loss, dtype=np.float64)
    n = np.asarray(nonmember_loss, dtype=np.float64)
    ranks = stats.rankdata(np.r_[m, n])  # average ranks for ties
    # Sum over members of #{non-members with larger loss} + 0.5 * #{ties} equals
    # n_m * n_n - (R_m - n_m (n_m + 1) / 2), where R_m is the members' rank sum.
    u_greater = ranks[: len(m)].sum() - len(m) * (len(m) + 1) / 2
    return float(1.0 - u_greater / (len(m) * len(n)))


def member_test(member_loss: np.ndarray, nonmember_loss: np.ndarray) -> dict:
    """One-sided Mann-Whitney U test: are member losses stochastically smaller?"""
    res = stats.mannwhitneyu(member_loss, nonmember_loss, alternative="less")
    return {"U": float(res.statistic), "p_value": float(res.pvalue)}


def calibrate_threshold(cal_nonmember_loss: np.ndarray, fpr: float) -> float:
    """Threshold t such that flagging `loss < t` has expected FPR <= fpr on fresh,
    exchangeable non-members.

    Uses the k-th smallest calibration loss with k = floor(fpr * (n + 1)): for a new
    exchangeable non-member, P(loss < k-th order statistic) <= k / (n + 1) <= fpr
    (equality without ties; ties make it conservative). Returns -inf if k = 0.
    """
    if not 0.0 < fpr < 1.0:
        raise ValueError("fpr must be in (0, 1)")
    s = np.sort(np.asarray(cal_nonmember_loss))
    k = math.floor(fpr * (len(s) + 1))
    return -math.inf if k == 0 else float(s[k - 1])


def nominal_fpr(n_cal: int, fpr: float) -> float:
    """Expected FPR of calibrate_threshold for continuous scores: k / (n + 1)."""
    return math.floor(fpr * (n_cal + 1)) / (n_cal + 1)


def threshold_attack(threshold: float, member_loss: np.ndarray, nonmember_loss: np.ndarray) -> dict:
    return {
        "threshold": threshold,
        "tpr": float(np.mean(np.asarray(member_loss) < threshold)),
        "fpr": float(np.mean(np.asarray(nonmember_loss) < threshold)),
    }


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n, n > 0")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return float(lo), float(hi)


def bootstrap_mean_ci(
    values, n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of independent replicate values."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
