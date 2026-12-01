"""Tests for the M3 confirmatory audit family (unlearnbench.audit_family)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from unlearnbench import audit_family as af

REF_PATH = Path(__file__).parents[1] / "docs" / "methodology" / "statistics" / "REFERENCE_IMPLEMENTATION.py"


def _reference_module():
    spec = importlib.util.spec_from_file_location("reference_impl", REF_PATH)
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["reference_impl"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def _losses(rng, n, tail):
    return np.where(rng.random(n) < tail, rng.exponential(1, n) + 0.1, 10 ** rng.normal(-3, 0.5, n))


def test_reference_self_checks_pass():
    af._self_check()


def test_port_matches_reference_implementation():
    ref = _reference_module()
    rng = np.random.default_rng(0)
    for t in range(5):
        lab = rng.integers(0, 10, 468)
        loss = _losses(rng, 468, 0.11)
        loss[:108] = _losses(rng, 108, 0.02 + 0.05 * t)
        args = (loss[:108], loss[108:288], loss[288:], lab[:108], lab[108:288])
        a = af.audit(*args, seed=t, n_perm=499)
        b = ref.audit(*args, seed=t, n_perm=499)
        assert a.verdict == b.verdict
        assert a.p_under == b.p_under and a.p_over == b.p_over
        assert a.holm_under == b.holm_under and a.holm_over == b.holm_over
        assert a.diagnostics == b.diagnostics


def test_constants_match_frozen_protocol_section_10():
    assert af.CONFIRMATORY == ("mw_rank", "capped_mean", "high_tail")
    assert (af.CAP_QUANTILE, af.TAIL_QUANTILE) == (0.95, 0.90)
    assert (af.ALPHA_UNDER, af.ALPHA_OVER, af.N_PERM) == (0.025, 0.025, 9999)


def test_calibration_constants_depend_on_cal_only():
    rng = np.random.default_rng(1)
    cal = rng.exponential(size=180)
    lab = rng.integers(0, 10, 288)
    f, e = rng.exponential(size=108), rng.exponential(size=180)
    a = af.audit(f, e, cal, lab[:108], lab[108:], seed=0, n_perm=99)
    b = af.audit(f * 3, e + 5, cal, lab[:108], lab[108:], seed=0, n_perm=99)
    assert a.diagnostics["cap"] == b.diagnostics["cap"]
    assert a.diagnostics["tau_high"] == b.diagnostics["tau_high"]


def test_holm_monotone_and_bounded():
    rej, adj = af.holm([0.2, 0.001, 0.01, 0.5], 0.05)
    assert np.all(adj <= 1) and np.all(adj >= [0.2, 0.001, 0.01, 0.5])
    order = np.argsort([0.2, 0.001, 0.01, 0.5])
    assert np.all(np.diff(adj[order]) >= 0)
    assert rej.tolist() == [False, True, True, False]


def test_verdict_table():
    assert af.verdict(True, False) == af.VERDICT_UNDER
    assert af.verdict(False, True) == af.VERDICT_OVER
    assert af.verdict(True, True) == af.VERDICT_BOTH
    assert af.verdict(False, False) == af.VERDICT_NONE


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        af.audit(np.array([np.nan]), np.ones(3), np.ones(3), [0], [0, 0, 0], seed=0, n_perm=9)
    with pytest.raises(ValueError):
        af.audit(np.ones(2), np.ones(3), np.ones(3), [0], [0, 0, 0], seed=0, n_perm=9)


def test_stratification_controls_class_mix_shift():
    """Classes differ in loss level; non-members over-represent hard classes. The stratified
    family should not inflate false verdicts much; the unstratified one does."""
    rng = np.random.default_rng(3)
    false_strat = false_unstrat = 0
    trials = 150
    for t in range(trials):
        yf = rng.integers(0, 10, 108)
        ye = rng.choice(10, 180, p=np.r_[np.full(5, 0.04), np.full(5, 0.16)])
        yc = rng.integers(0, 10, 180)

        def loss_for(y):
            tail = 0.02 + 0.03 * y  # harder classes have more high-loss samples
            return np.where(rng.random(len(y)) < tail, rng.exponential(1, len(y)) + 0.1,
                            10 ** rng.normal(-3, 0.5, len(y)))

        f, e, c = loss_for(yf), loss_for(ye), loss_for(yc)
        false_strat += af.audit(f, e, c, yf, ye, seed=t, n_perm=199).verdict != af.VERDICT_NONE
        false_unstrat += af.audit(f, e, c, yf, ye, seed=t, n_perm=199,
                                  stratify=False).verdict != af.VERDICT_NONE
    assert false_strat / trials <= 0.10
    assert false_unstrat > false_strat


def test_interval_helpers():
    lo, hi = af.t_interval(np.array([1.0, 2.0, 3.0]))
    assert lo < 2.0 < hi
    assert af.clopper_pearson_interval(0, 300)[0] == 0.0
    assert af.clopper_pearson_interval(300, 300)[1] == 1.0
