import numpy as np
import pytest

from unlearnbench.config import DataConfig
from unlearnbench.data import Splits, load_dataset, load_splits, make_splits, save_splits


@pytest.fixture(scope="module")
def digits():
    return load_dataset("digits")


def test_load_dataset_shapes(digits):
    X, y = digits
    assert X.shape == (1797, 64) and y.shape == (1797,)
    assert X.dtype == np.float64 and y.dtype == np.int64


def test_splits_are_deterministic(digits):
    _, y = digits
    cfg = DataConfig(forget_fraction=0.1)
    a, b = make_splits(y, cfg, seed=7), make_splits(y, cfg, seed=7)
    for name, idx in a.as_dict().items():
        np.testing.assert_array_equal(idx, getattr(b, name))
    assert a.hash() == b.hash()


def test_different_seeds_give_different_splits(digits):
    _, y = digits
    cfg = DataConfig()
    assert make_splits(y, cfg, 0).hash() != make_splits(y, cfg, 1).hash()


def test_random_forget_set_relations(digits):
    X, y = digits
    s = make_splits(y, DataConfig(test_size=0.25, forget_fraction=0.1), seed=0)
    n = len(y)
    assert len(s.train) + len(s.test) == n
    assert np.intersect1d(s.train, s.test).size == 0
    assert np.intersect1d(s.forget, s.test).size == 0
    assert np.intersect1d(s.forget, s.retain).size == 0
    np.testing.assert_array_equal(np.union1d(s.forget, s.retain), s.train)
    assert len(s.forget) == round(0.1 * len(s.train))


def test_train_test_split_is_stratified(digits):
    _, y = digits
    s = make_splits(y, DataConfig(test_size=0.25), seed=0)
    full = np.bincount(y) / len(y)
    test = np.bincount(y[s.test], minlength=len(full)) / len(s.test)
    assert np.abs(full - test).max() < 0.01


def test_class_forget_contains_exactly_one_class(digits):
    _, y = digits
    s = make_splits(y, DataConfig(forget_mode="class", forget_class=3), seed=0)
    assert set(y[s.forget].tolist()) == {3}
    assert 3 not in set(y[s.retain].tolist())
    # every training sample of class 3 is forgotten
    assert (y[s.train] == 3).sum() == len(s.forget)
    # class 3 still appears in the test set
    assert (y[s.test] == 3).sum() > 0


def test_class_forget_unknown_class_rejected(digits):
    _, y = digits
    with pytest.raises(ValueError):
        make_splits(y, DataConfig(forget_mode="class", forget_class=99), seed=0)


def test_validate_detects_overlap():
    s = Splits(
        train=np.array([0, 1, 2], dtype=np.int64),
        test=np.array([2, 3], dtype=np.int64),
        forget=np.array([0], dtype=np.int64),
        retain=np.array([1, 2], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="overlap"):
        s.validate(4)


def _s(train, test, forget, retain):
    a = lambda v: np.array(v, dtype=np.int64)  # noqa: E731
    return Splits(train=a(train), test=a(test), forget=a(forget), retain=a(retain))


@pytest.mark.parametrize(
    "splits, match",
    [
        (_s([0, 1, 2], [3], [0], [1]), "forget"),  # forget U retain != train
        (_s([0, 1, 2], [3], [], [0, 1, 2]), "non-empty"),
        (_s([0, 1, 2], [3], [0], [0, 1, 2]), "overlap"),
        (_s([0, 1, 9], [3], [0], [1, 9]), "range"),
        (_s([0, 1], [3], [0], [1]), "cover"),
        (_s([0, 0, 1, 2], [3], [0], [1, 2]), "duplicate"),
    ],
)
def test_validate_rejects_bad_splits(splits, match):
    with pytest.raises(ValueError, match=match):
        splits.validate(4)


def test_validate_rejects_wrong_dtype():
    s = Splits(train=np.array([0, 1.0]), test=np.array([2], dtype=np.int64),
               forget=np.array([0], dtype=np.int64), retain=np.array([1], dtype=np.int64))
    with pytest.raises(ValueError, match="int64"):
        s.validate(3)


def test_save_load_roundtrip(digits, tmp_path):
    _, y = digits
    s = make_splits(y, DataConfig(), seed=3)
    save_splits(s, tmp_path / "splits.npz")
    loaded = load_splits(tmp_path / "splits.npz")
    assert loaded.hash() == s.hash()
