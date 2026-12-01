import numpy as np
import pytest

from unlearnbench.config import DataConfig
from unlearnbench.data import load_dataset, load_splits, make_splits, save_splits

CFG = DataConfig(test_size=0.2, audit_size=0.2, forget_fraction=0.1)


@pytest.fixture(scope="module")
def y():
    return load_dataset("digits")[1]


def test_audit_splits_disjoint_and_cover(y):
    s = make_splits(y, CFG, seed=0)
    parts = [s.train, s.test, s.audit_cal, s.audit_eval]
    joined = np.concatenate(parts)
    assert len(joined) == len(np.unique(joined)) == len(y)
    for audit in (s.audit_cal, s.audit_eval):
        assert np.intersect1d(audit, s.forget).size == 0
        assert np.intersect1d(audit, s.retain).size == 0


def test_audit_split_sizes(y):
    s = make_splits(y, CFG, seed=0)
    n = len(y)
    assert abs(len(s.audit_cal) + len(s.audit_eval) - 0.2 * n) <= 1
    assert abs(len(s.test) - 0.2 * n) <= 2
    assert abs(len(s.audit_cal) - len(s.audit_eval)) <= 1


def test_audit_splits_deterministic_and_seed_dependent(y):
    assert make_splits(y, CFG, 3).hash() == make_splits(y, CFG, 3).hash()
    assert make_splits(y, CFG, 3).hash() != make_splits(y, CFG, 4).hash()


def test_audit_splits_stratified(y):
    s = make_splits(y, CFG, seed=0)
    full = np.bincount(y) / len(y)
    for part in (s.audit_cal, s.audit_eval, s.test):
        frac = np.bincount(y[part], minlength=10) / len(part)
        assert np.abs(frac - full).max() < 0.02


def test_audit_roundtrip(y, tmp_path):
    s = make_splits(y, CFG, seed=0)
    save_splits(s, tmp_path / "s.npz")
    loaded = load_splits(tmp_path / "s.npz")
    assert loaded.hash() == s.hash() and loaded.has_audit
    loaded.validate(len(y))


def test_audit_split_changes_hash_relative_to_no_audit(y):
    assert make_splits(y, CFG, 0).hash() != make_splits(y, DataConfig(test_size=0.2), 0).hash()


@pytest.mark.parametrize(
    "kwargs", [{"audit_size": 0.8, "test_size": 0.25}, {"audit_size": -0.1},
               {"audit_size": 0.2, "audit_cal_fraction": 1.0}],
)
def test_invalid_audit_config(kwargs):
    with pytest.raises(ValueError):
        DataConfig(**kwargs).validate()
