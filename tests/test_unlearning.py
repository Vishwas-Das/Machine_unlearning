import warnings

import numpy as np
import pytest

from unlearnbench.config import DataConfig, ModelConfig
from unlearnbench.data import load_dataset, make_splits
from unlearnbench.models import train_model
from unlearnbench.unlearning import finetune, unchanged_control

MLP = ModelConfig(kind="mlp", params={"hidden_layer_sizes": [16], "max_iter": 40},
                  preprocessing="constant", input_scale=16.0)


@pytest.fixture(scope="module")
def setup():
    X, y = load_dataset("digits")
    s = make_splits(y, DataConfig(test_size=0.2, audit_size=0.2), seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original, _ = train_model(MLP, X, y, s.train, seed=0)
    return X, y, s, original


def _params(model):
    clf = model.named_steps["clf"]
    return [w.copy() for w in clf.coefs_ + clf.intercepts_]


def test_unchanged_control_is_identical_copy(setup):
    X, _, _, original = setup
    u = unchanged_control(original)
    assert u is not original
    np.testing.assert_array_equal(u.predict_proba(X), original.predict_proba(X))
    for a, b in zip(_params(u), _params(original)):
        np.testing.assert_array_equal(a, b)


def test_finetune_zero_epochs_equals_original(setup):
    X, y, s, original = setup
    ft, info = finetune(original, X, y, s.retain, epochs=0, seed=1)
    np.testing.assert_array_equal(ft.predict_proba(X), original.predict_proba(X))
    assert info["epochs"] == 0


def test_finetune_sees_exactly_retain_for_k_epochs(setup):
    X, y, s, original = setup
    t0 = original.named_steps["clf"].t_
    ft, info = finetune(original, X, y, s.retain, epochs=3, seed=1)
    assert ft.named_steps["clf"].t_ - t0 == 3 * len(s.retain)
    assert info["samples_seen"] == 3 * len(s.retain)


def test_finetune_starts_from_original_weights(setup):
    """One epoch must move weights only slightly from the original, unlike a fresh init."""
    X, y, s, original = setup
    ft, _ = finetune(original, X, y, s.retain, epochs=1, seed=1)
    before, after = _params(original)[0], _params(ft)[0]
    assert not np.array_equal(before, after)
    rel_change = np.linalg.norm(after - before) / np.linalg.norm(before)
    assert rel_change < 0.2


def test_finetune_does_not_modify_original(setup):
    X, y, s, original = setup
    before = _params(original)
    proba_before = original.predict_proba(X)
    finetune(original, X, y, s.retain, epochs=2, seed=1)
    for a, b in zip(before, _params(original)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(proba_before, original.predict_proba(X))
    assert original.named_steps["clf"].warm_start is False


def test_finetune_reproducible_and_seed_dependent(setup):
    X, y, s, original = setup
    a, _ = finetune(original, X, y, s.retain, epochs=2, seed=1)
    b, _ = finetune(original, X, y, s.retain, epochs=2, seed=1)
    c, _ = finetune(original, X, y, s.retain, epochs=2, seed=2)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert not np.array_equal(a.predict_proba(X), c.predict_proba(X))


def test_finetune_rejects_fitted_standard_scaler(setup):
    X, y, s, _ = setup
    cfg = ModelConfig(kind="mlp", params={"hidden_layer_sizes": [8], "max_iter": 5})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, _ = train_model(cfg, X, y, s.train, seed=0)
    with pytest.raises(ValueError, match="data-independent"):
        finetune(m, X, y, s.retain, epochs=1, seed=0)


def test_finetune_rejects_non_mlp(setup):
    X, y, s, _ = setup
    cfg = ModelConfig(kind="logreg", preprocessing="constant", input_scale=16.0)
    m, _ = train_model(cfg, X, y, s.train, seed=0)
    with pytest.raises(TypeError):
        finetune(m, X, y, s.retain, epochs=1, seed=0)
