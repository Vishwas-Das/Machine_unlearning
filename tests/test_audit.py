import math

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score

from unlearnbench.audit import (
    bootstrap_mean_ci,
    calibrate_threshold,
    member_test,
    membership_auc,
    nominal_fpr,
    per_sample_loss,
    threshold_attack,
    wilson_interval,
)

LABELS = np.array([0, 1, 2])


def test_per_sample_loss():
    proba = np.array([[0.5, 0.25, 0.25], [0.0, 1.0, 0.0], [0.2, 0.3, 0.5]])
    y = np.array([0, 1, 2])
    np.testing.assert_allclose(per_sample_loss(proba, y, LABELS), -np.log([0.5, 1.0, 0.5]))


def test_per_sample_loss_clips_zero_probability():
    loss = per_sample_loss(np.array([[1.0, 0.0, 0.0]]), np.array([2]), LABELS)
    assert loss[0] == pytest.approx(-math.log(1e-12))


def test_per_sample_loss_rejects_unknown_label():
    with pytest.raises(ValueError):
        per_sample_loss(np.ones((1, 3)) / 3, np.array([5]), LABELS)


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    m = np.round(rng.exponential(0.5, 40), 1)
    n = np.round(rng.exponential(1.0, 60), 1)  # rounding creates ties
    expected = roc_auc_score(np.r_[np.ones(40), np.zeros(60)], -np.r_[m, n])
    assert membership_auc(m, n) == pytest.approx(expected)


def test_auc_extremes():
    assert membership_auc([0.1, 0.2], [0.5, 0.9]) == 1.0
    assert membership_auc([0.5, 0.9], [0.1, 0.2]) == 0.0
    assert membership_auc([0.3, 0.3], [0.3]) == 0.5


def test_member_test_matches_scipy_and_auc():
    rng = np.random.default_rng(1)
    m, n = rng.normal(0, 1, 50), rng.normal(0.5, 1, 70)
    out = member_test(m, n)
    ref = stats.mannwhitneyu(m, n, alternative="less")
    assert out["p_value"] == pytest.approx(ref.pvalue)
    # U counts pairs where member > non-member, so AUC = 1 - U / (n1 n0) without ties.
    assert membership_auc(m, n) == pytest.approx(1 - out["U"] / (50 * 70))


def test_member_test_null_rejection_rate():
    """Statistical check with a fixed seed: under exchangeability the test fires at <= alpha."""
    rng = np.random.default_rng(2)
    trials, alpha = 2000, 0.05
    rejections = sum(
        member_test(rng.normal(size=108), rng.normal(size=180))["p_value"] < alpha
        for _ in range(trials)
    )
    lo, hi = stats.binom.ppf([0.0005, 0.9995], trials, alpha)
    assert lo <= rejections <= hi


def test_member_test_detects_shift():
    rng = np.random.default_rng(3)
    assert member_test(rng.normal(-1, 1, 100), rng.normal(0, 1, 100))["p_value"] < 1e-6


def test_calibrate_threshold_order_statistic():
    cal = np.arange(1, 20, dtype=float)  # n = 19 -> k = floor(0.1 * 20) = 2
    assert calibrate_threshold(cal, 0.1) == 2.0
    assert nominal_fpr(19, 0.1) == pytest.approx(0.1)
    assert calibrate_threshold(np.arange(5.0), 0.1) == -math.inf  # k = 0


def test_calibrated_threshold_controls_fpr_on_fresh_nonmembers():
    """Realised FPR averaged over many calibrations matches k/(n+1) for continuous scores."""
    rng = np.random.default_rng(4)
    fprs = []
    for _ in range(3000):
        t = calibrate_threshold(rng.normal(size=180), 0.1)
        fprs.append(threshold_attack(t, np.array([0.0]), rng.normal(size=180))["fpr"])
    assert np.mean(fprs) == pytest.approx(nominal_fpr(180, 0.1), abs=0.005)


def test_threshold_attack_rates():
    out = threshold_attack(0.5, np.array([0.1, 0.2, 0.9, 1.0]), np.array([0.4, 0.6, 0.7, 0.8]))
    assert out == {"threshold": 0.5, "tpr": 0.5, "fpr": 0.25}


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(5, 50)
    assert (lo, hi) == (pytest.approx(0.0435, abs=1e-4), pytest.approx(0.2136, abs=1e-4))
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    v = np.random.default_rng(5).normal(1.0, 0.2, 40)
    lo, hi = bootstrap_mean_ci(v, seed=0)
    assert lo < v.mean() < hi
    assert (lo, hi) == bootstrap_mean_ci(v, seed=0)
    assert all(math.isnan(x) for x in bootstrap_mean_ci([1.0]))
