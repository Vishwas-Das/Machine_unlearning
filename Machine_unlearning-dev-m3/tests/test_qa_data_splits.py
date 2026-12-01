"""QA: data-split integrity for the audit split and weighted forget sampling."""

import math

import numpy as np
import pytest

from unlearnbench.config import DataConfig
from unlearnbench.data import load_dataset, load_splits, make_splits, save_splits

SEEDS = (3600, 3601, 3602, 3603)


@pytest.fixture(scope="module")
def y():
    return load_dataset("digits")[1]


def _cfg(**kw):
    base = dict(test_size=0.2, audit_size=0.2, forget_fraction=0.1)
    base.update(kw)
    d = DataConfig(**base)
    d.validate()
    return d


WEIGHTED = dict(forget_mode="weighted", forget_class_weights=(1,) * 8 + (4, 4))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("audit_size", (0.1, 0.2, 0.3))
@pytest.mark.parametrize("mode", ({}, WEIGHTED))
def test_disjoint_cover_and_forget_inside_train(y, seed, audit_size, mode):
    s = make_splits(y, _cfg(audit_size=audit_size, **mode), seed)
    parts = [s.train, s.test, s.audit_cal, s.audit_eval]
    joined = np.concatenate(parts)
    assert len(joined) == len(np.unique(joined)) == len(y)
    assert np.all(np.isin(s.forget, s.train))
    assert not np.intersect1d(s.forget, np.concatenate([s.test, s.audit_cal, s.audit_eval])).size
    np.testing.assert_array_equal(np.union1d(s.forget, s.retain), s.train)
    assert len(s.forget) == round(0.1 * len(s.train))
    assert abs(len(s.audit_cal) + len(s.audit_eval) - audit_size * len(y)) <= 1


@pytest.mark.parametrize("mode", ({}, WEIGHTED))
def test_deterministic_and_seed_dependent(y, mode):
    a = make_splits(y, _cfg(**mode), 3604)
    b = make_splits(y, _cfg(**mode), 3604)
    c = make_splits(y, _cfg(**mode), 3605)
    assert a.hash() == b.hash() and a.hash() != c.hash()


def test_audit_and_test_do_not_depend_on_forget_choice(y):
    """Changing forget mode/fraction must not move audit/test samples (separate RNG streams)."""
    ref = make_splits(y, _cfg(), 3606)
    for kw in (dict(forget_fraction=0.2), WEIGHTED,
               dict(forget_mode="weighted", forget_class_weights=(1,) * 10)):
        s = make_splits(y, _cfg(**kw), 3606)
        for name in ("train", "test", "audit_cal", "audit_eval"):
            np.testing.assert_array_equal(getattr(s, name), getattr(ref, name))


def test_audit_roundtrip_preserves_hash(y, tmp_path):
    s = make_splits(y, _cfg(**WEIGHTED), 3607)
    save_splits(s, tmp_path / "s.npz")
    t = load_splits(tmp_path / "s.npz")
    assert t.hash() == s.hash()
    t.validate(len(y))


@pytest.mark.parametrize("seed", SEEDS)
def test_zero_weight_classes_never_forgotten(y, seed):
    w = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
    s = make_splits(y, _cfg(forget_mode="weighted", forget_class_weights=w), seed)
    assert set(np.unique(y[s.forget])) <= {1, 3, 5, 7, 9}
    assert set(np.unique(y[s.retain])) == set(range(10))  # zero-weight classes stay in retain


def test_single_nonzero_class(y):
    w = (0,) * 9 + (1,)
    s = make_splits(y, _cfg(forget_mode="weighted", forget_class_weights=w, forget_fraction=0.05), 3608)
    assert set(np.unique(y[s.forget])) == {9}


def test_single_class_too_small_rejected(y):
    w = (0,) * 9 + (1,)  # class 9 has ~108 train samples; 20% of train is ~216
    with pytest.raises(ValueError):
        make_splits(y, _cfg(forget_mode="weighted", forget_class_weights=w, forget_fraction=0.2), 3609)


def test_uniform_weights_cover_all_classes(y):
    s = make_splits(y, _cfg(forget_mode="weighted", forget_class_weights=(1,) * 10), 3610)
    assert set(np.unique(y[s.forget])) == set(range(10))


def test_weighted_overrepresents_heavy_classes(y):
    s = make_splits(y, _cfg(forget_fraction=0.2, **WEIGHTED), 3611)
    frac_heavy_forget = np.isin(y[s.forget], [8, 9]).mean()
    frac_heavy_eval = np.isin(y[s.audit_eval], [8, 9]).mean()
    assert frac_heavy_forget > 1.8 * frac_heavy_eval


def test_too_short_weight_vector_rejected_at_split_time(y):
    with pytest.raises(ValueError):
        make_splits(y, _cfg(forget_mode="weighted", forget_class_weights=(1,) * 9), 3612)


@pytest.mark.parametrize("w", [
    None, (), (-1,) + (1,) * 9, (0,) * 10, (True,) * 10, ("1",) * 10, "abc",
])
def test_invalid_weight_vectors_rejected(w):
    with pytest.raises((ValueError, TypeError)):
        _cfg(forget_mode="weighted", forget_class_weights=w)


@pytest.mark.parametrize("mode", ("random", "class"))
def test_weights_only_valid_in_weighted_mode(mode):
    kw = {"forget_class": 3} if mode == "class" else {}
    with pytest.raises(ValueError):
        _cfg(forget_mode=mode, forget_class_weights=(1,) * 10, **kw)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_weights_rejected_by_validate(bad):
    with pytest.raises(ValueError):
        _cfg(forget_mode="weighted", forget_class_weights=(bad,) + (1,) * 9)


def test_too_long_weight_vector_rejected(y):
    with pytest.raises(ValueError):
        make_splits(y, _cfg(forget_mode="weighted", forget_class_weights=(1,) * 12), 3613)
