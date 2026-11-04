"""QA: edge cases of the M3 confirmatory family (src/unlearnbench/audit_family.py).

Seeds used here are in 3600-3699 (0, 1, 2 are reserved for the confirmatory run).
"""

import numpy as np
import pytest
from scipy import stats

from unlearnbench import audit_family as af


def _all_p(res):
    return list(res.p_under.values()) + list(res.p_over.values()) + [
        v["adj_p"] for v in list(res.holm_under.values()) + list(res.holm_over.values())
    ] + [res.diagnostics["option_minP_family_p_under"], res.diagnostics["option_minP_family_p_over"]]


def _in_bounds(res):
    return all(0.0 < p <= 1.0 for p in _all_p(res))


def _data(seed, nf=20, ne=30, nc=60, k=3):
    rng = np.random.default_rng(seed)
    return (rng.exponential(1, nf), rng.exponential(1, ne), rng.exponential(1, nc),
            rng.integers(0, k, nf), rng.integers(0, k, ne))


# ---------------------------------------------------------------- edge cases
def test_n_forget_one():
    lf, le, lc, yf, ye = _data(3600)
    res = af.audit(lf[:1], le, lc, yf[:1], ye, seed=3600, n_perm=99)
    assert _in_bounds(res) and res.n["forget"] == 1
    assert res.verdict in (af.VERDICT_UNDER, af.VERDICT_OVER, af.VERDICT_BOTH, af.VERDICT_NONE)


def test_all_losses_tied_gives_p_one_and_no_verdict():
    res = af.audit(np.ones(7), np.ones(9), np.ones(30), np.arange(7) % 3, np.arange(9) % 3,
                   seed=3601, n_perm=99)
    assert all(p == 1.0 for p in res.p_under.values())
    assert all(p == 1.0 for p in res.p_over.values())
    assert res.verdict == af.VERDICT_NONE


def test_class_only_in_forget_is_held_fixed_under_stratified_permutation():
    # class 9 appears only in F: its F items can never move, so it carries no information.
    strata = np.array([0, 0, 9, 9, 1, 0, 0, 1, 1])
    perm = af.stratified_permutations(strata, 200, np.random.default_rng(3602))
    assert np.all(strata[perm] == strata[None, :])
    # with F = positions 0..3, the class-9 items only swap with each other and stay in F
    assert set(np.unique(perm[:, [2, 3]])) == {2, 3}
    lf, le, lc, yf, ye = _data(3602)
    yf = yf.copy(); yf[:3] = 9
    res = af.audit(lf, le, lc, yf, ye, seed=3602, n_perm=99)
    assert _in_bounds(res)


def test_class_only_in_eval_does_not_change_exact_tail_test():
    lf, le, lc, yf, ye = _data(3603)
    tau = af.calibration_quantile(lc, af.TAIL_QUANTILE)
    base = af.stratified_tail_count_exact(lf > tau, le > tau, yf, ye)
    le2 = np.concatenate([le, [5.0, 0.0, 9.0]])
    ye2 = np.concatenate([ye, [7, 7, 7]])  # stratum 7 has no forget items
    assert af.stratified_tail_count_exact(lf > tau, le2 > tau, yf, ye2) == pytest.approx(base, abs=1e-12)


def test_extreme_values_give_valid_pvalues():
    rng = np.random.default_rng(3604)
    lf = np.full(10, 1e300)
    le = rng.exponential(1e-300, 15)
    lc = np.concatenate([rng.exponential(1, 30), [1e-300, 1e300]])
    res = af.audit(lf, le, lc, np.zeros(10), np.zeros(15), seed=3604, n_perm=199)
    assert _in_bounds(res)
    assert res.verdict == af.VERDICT_OVER  # forget losses all far above eval


@pytest.mark.parametrize("b", [1, 9, 99])
def test_very_small_n_perm_bounds(b):
    lf, le, lc, yf, ye = _data(3605)
    res = af.audit(lf, le, lc, yf, ye, seed=3605, n_perm=b, exact_tail=False)
    assert _in_bounds(res)
    for p in list(res.p_under.values()) + list(res.p_over.values()):
        assert p >= 1.0 / (b + 1) - 1e-15
        assert abs(p * (b + 1) - round(p * (b + 1))) < 1e-9  # lattice k/(B+1)


@pytest.mark.parametrize("seed", range(3610, 3625))
def test_pvalues_always_in_unit_interval(seed):
    lf, le, lc, yf, ye = _data(seed, nf=int(3 + seed % 7), ne=int(5 + seed % 11))
    for stratify in (True, False):
        res = af.audit(lf, le, lc, yf, ye, seed=seed, n_perm=99, stratify=stratify)
        assert _in_bounds(res)


def test_determinism_and_seed_dependence():
    lf, le, lc, yf, ye = _data(3606)
    seed = [3606, 7, 12345]  # the list form used by the controlled runner
    a = af.audit(lf, le, lc, yf, ye, seed=seed, n_perm=199)
    b = af.audit(lf, le, lc, yf, ye, seed=list(seed), n_perm=199)
    assert a == b
    c = af.audit(lf, le, lc, yf, ye, seed=[3606, 7, 12346], n_perm=199, exact_tail=False)
    d = af.audit(lf, le, lc, yf, ye, seed=seed, n_perm=199, exact_tail=False)
    assert c.p_under != d.p_under or c.p_over != d.p_over


def test_exact_tail_pvalues_complementary():
    # p_under + p_over = 1 + P(X = x) >= 1 for a discrete exact test.
    rng = np.random.default_rng(3607)
    for _ in range(20):
        ff, ef = rng.random(25) < 0.3, rng.random(40) < 0.2
        sf, se = rng.integers(0, 4, 25), rng.integers(0, 4, 40)
        pu, po = af.stratified_tail_count_exact(ff, ef, sf, se)
        assert 0 < pu <= 1 and 0 < po <= 1 and pu + po >= 1 - 1e-12


@pytest.mark.parametrize("seed,k", [(3630, 2), (3631, 4), (3632, 6)])
def test_exact_tail_matches_permutation_for_many_strata(seed, k):
    rng = np.random.default_rng(seed)
    nf, ne = 40, 70
    sf, se = rng.integers(0, k, nf), rng.integers(0, k, ne)
    ff = rng.random(nf) < 0.05 + 0.05 * sf
    ef = rng.random(ne) < 0.10 + 0.03 * se
    ex = af.stratified_tail_count_exact(ff, ef, sf, se)
    flags = np.concatenate([ff, ef]).astype(float)
    perm = af.stratified_permutations(np.concatenate([sf, se]), 19999, np.random.default_rng(seed))
    mc = af.perm_pvalues(flags[:nf].sum(), flags[perm[:, :nf]].sum(axis=1))
    se_mc = 3 * np.sqrt(0.25 / 19999) + 1e-3
    assert abs(ex[0] - mc[0]) < se_mc and abs(ex[1] - mc[1]) < se_mc


def test_unstratified_mw_matches_scipy_exact():
    rng = np.random.default_rng(3633)
    f, e = rng.normal(0.3, 1, 12), rng.normal(0, 1, 14)
    r = stats.rankdata(np.concatenate([f, e]))
    perm = af.stratified_permutations(np.zeros(26), 19999, np.random.default_rng(3633))
    _, po = af.perm_pvalues(r[:12].sum(), r[perm[:, :12]].sum(axis=1))
    ref = stats.mannwhitneyu(f, e, alternative="greater", method="exact").pvalue
    assert abs(po - ref) < 0.012


def test_string_and_noncontiguous_strata():
    strata = np.array(["b", "z", "b", "a", "z", "a", "a"])
    perm = af.stratified_permutations(strata, 300, np.random.default_rng(3634))
    assert np.all(strata[perm] == strata[None, :])
    assert all(np.array_equal(np.sort(row), np.arange(7)) for row in perm)


# ---------------------------------------------------------------- Holm
def _holm_reference(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    for j, i in enumerate(order):
        adj[i] = max(min(1.0, (m - k) * p[order[k]]) for k in range(j + 1))
    return adj


@pytest.mark.parametrize("p,expected", [
    ([0.01, 0.01, 0.04], [0.03, 0.03, 0.04]),
    ([0.02, 0.02, 0.02], [0.06, 0.06, 0.06]),
    ([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
    ([0.0004, 1.0, 0.0004], [0.0012, 1.0, 0.0012]),
])
def test_holm_ties(p, expected):
    rej, adj = af.holm(p, 0.025)
    np.testing.assert_allclose(adj, expected)
    assert rej.tolist() == [a <= 0.025 for a in expected]


def test_holm_matches_reference_and_is_permutation_equivariant():
    rng = np.random.default_rng(3635)
    for _ in range(200):
        p = rng.choice([0.001, 0.01, 0.0125, 0.02, 0.3, 1.0], size=3)  # many ties
        rej, adj = af.holm(p, 0.025)
        np.testing.assert_allclose(adj, _holm_reference(p))
        assert np.all(adj >= p) and np.all(adj <= 1)
        idx = rng.permutation(3)
        np.testing.assert_allclose(af.holm(p[idx], 0.025)[1], adj[idx])


# ---------------------------------------------------------------- bugs
def test_exact_tail_pvalue_never_zero():
    _, po = af.stratified_tail_count_exact(np.ones(600, bool), np.zeros(600, bool),
                                           np.zeros(600), np.zeros(600))
    assert po > 0.0


def test_audit_rejects_zero_permutations():
    lf, le, lc, yf, ye = _data(3636)
    with pytest.raises(ValueError):
        af.audit(lf, le, lc, yf, ye, seed=3636, n_perm=0)
