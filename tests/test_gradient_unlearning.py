import inspect
import pickle
import warnings

import numpy as np
import pytest

from unlearnbench import gradient_unlearning as gu
from unlearnbench import mlp_numpy as mn
from unlearnbench.config import DataConfig, ModelConfig
from unlearnbench.data import index_hash, load_dataset, make_splits
from unlearnbench.models import train_model

MLP = ModelConfig(kind="mlp", params={"hidden_layer_sizes": [32], "max_iter": 200},
                  preprocessing="constant", input_scale=16.0)
FAST = {"neggrad_plus": {"epochs": 2}, "gradient_ascent": {"epochs": 2},
        "scrub": {"epochs": 2, "max_epochs": 1}}


@pytest.fixture(scope="module")
def setup():
    X, y = load_dataset("digits")
    s = make_splits(y, DataConfig(test_size=0.2, audit_size=0.2), seed=3999)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original, _ = train_model(MLP, X, y, s.train, seed=0)
    return X, y, s, original


def _params(model):
    return mn.get_params(model)


def _forget_ce(model, X, y, idx):
    return float(mn.per_sample_ce(_params(model), mn.transform_inputs(model, X[idx]),
                                  mn.class_indices(model, y[idx])).mean())


@pytest.mark.parametrize("name", list(gu.METHODS))
def test_original_is_not_mutated(setup, name):
    X, y, s, original = setup
    before = pickle.dumps(original)
    new, _ = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=1, **FAST[name])
    assert pickle.dumps(original) == before
    assert new is not original
    assert not np.array_equal(_params(new)[0], _params(original)[0])


@pytest.mark.parametrize("name", list(gu.METHODS))
def test_deterministic_given_seed(setup, name):
    X, y, s, original = setup
    a, ia = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=7, **FAST[name])
    b, ib = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=7, **FAST[name])
    c, _ = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=8, **FAST[name])
    for p, q in zip(_params(a), _params(b)):
        np.testing.assert_array_equal(p, q)
    assert ia["trajectory"] == ib["trajectory"]
    assert any(not np.array_equal(p, q) for p, q in zip(_params(a), _params(c)))


@pytest.mark.parametrize("name", list(gu.METHODS))
def test_only_retain_and_forget_rows_are_read(setup, name):
    """Poison every row outside retain ∪ forget (test, audit) with NaN: result must be identical."""
    X, y, s, original = setup
    Xp = X.copy()
    other = np.setdiff1d(np.arange(len(X)), np.concatenate([s.retain, s.forget]))
    assert np.intersect1d(other, np.concatenate([s.test, s.audit_cal, s.audit_eval])).size == len(other)
    Xp[other] = np.nan
    yp = y.copy()
    yp[other] = -1  # unknown label: class_indices would raise if any were read
    a, _ = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=3, **FAST[name])
    b, _ = gu.METHODS[name](original, Xp, yp, s.retain, s.forget, seed=3, **FAST[name])
    for p, q in zip(_params(a), _params(b)):
        np.testing.assert_array_equal(p, q)


@pytest.mark.parametrize("name", list(gu.METHODS))
def test_forget_samples_only_in_forget_term(setup, name):
    X, y, s, original = setup
    seen: dict[str, list[np.ndarray]] = {}
    _, info = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=4,
                               _batch_hook=lambda term, idx: seen.setdefault(term, []).append(idx.copy()),
                               **FAST[name])
    forget_terms = {t for t in seen if t.startswith("forget")}
    retain_terms = {t for t in seen if t.startswith("retain")}
    assert len(forget_terms) == 1
    f_rows = np.concatenate([b for t in forget_terms for b in seen[t]])
    assert np.isin(f_rows, s.forget).all()
    assert len(f_rows) == info["samples_seen_forget"] > 0
    if name == "gradient_ascent":
        assert not retain_terms and info["samples_seen_retain"] == 0
    else:
        assert len(retain_terms) == 1
        r_rows = np.concatenate([b for t in retain_terms for b in seen[t]])
        assert np.isin(r_rows, s.retain).all()
        assert len(r_rows) == info["samples_seen_retain"] > 0
        # Retain repair covers the whole retain set each epoch.
        assert set(r_rows.tolist()) == set(s.retain.tolist())
    assert info["forget_indices_sha256"] == index_hash(s.forget)
    assert info["retain_indices_sha256"] == index_hash(s.retain)


def test_neggrad_plus_sample_counts(setup):
    X, y, s, original = setup
    _, info = gu.neggrad_plus(original, X, y, s.retain, s.forget, seed=0, epochs=3, batch_size=64,
                              forget_batch_size=16)
    steps = 3 * int(np.ceil(len(s.retain) / 64))
    assert info["steps"] == steps
    # Forget set is cycled; the last batch of each pass over it is partial.
    sizes = [min(16, len(s.forget) - i) for i in range(0, len(s.forget), 16)]
    expected = sum(sizes[k % len(sizes)] for k in range(steps))
    assert info["samples_seen_forget"] == expected
    assert info["samples_seen_retain"] == 3 * len(s.retain)


@pytest.mark.parametrize("name", list(gu.METHODS))
def test_hyperparameters_recorded(setup, name):
    X, y, s, original = setup
    fn = gu.METHODS[name]
    _, info = fn(original, X, y, s.retain, s.forget, seed=5, **FAST[name])
    kw = [p for p, v in inspect.signature(fn).parameters.items()
          if v.kind is inspect.Parameter.KEYWORD_ONLY and not p.startswith("_")]
    for p in kw:
        if name == "gradient_ascent" and p == "momentum":
            continue
        if p == "momentum":
            assert info["momentum"] is None  # recorded as not applicable for Adam
            continue
        assert p in info, p
    for key in ("method", "seed", "runtime_seconds", "steps", "diverged", "stop_reason",
                "trajectory", "n_retain", "n_forget", "l2_alpha", "max_forget_loss"):
        assert key in info
    assert info["seed"] == 5 and info["runtime_seconds"] > 0
    assert info["l2_alpha"] == original.named_steps["clf"].alpha
    assert info["max_forget_loss"] == pytest.approx(10 * np.log(10))


@pytest.mark.parametrize("name,kw", [
    ("neggrad_plus", {"beta": 0.8, "epochs": 3}),
    ("gradient_ascent", {"epochs": 3}),
    ("scrub", {"epochs": 4, "max_epochs": 3, "lr": 5e-3, "forget_batch_size": 8}),
])
def test_each_method_increases_forget_loss(setup, name, kw):
    X, y, s, original = setup
    new, info = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=2, **kw)
    assert not info["diverged"]
    before, after = _forget_ce(original, X, y, s.forget), _forget_ce(new, X, y, s.forget)
    assert after > 1.2 * before
    assert info["trajectory"][0]["forget_ce"] == pytest.approx(before)
    assert info["trajectory"][-1]["forget_ce"] == pytest.approx(after)


@pytest.mark.parametrize("name", ["gradient_ascent", "neggrad_plus", "scrub"])
def test_divergence_guard_stops_and_returns_finite(setup, name):
    X, y, s, original = setup
    kw = dict(lr=0.05, clip_norm=None, max_forget_loss=3.0)
    kw.update({"neggrad_plus": {"beta": 0.2, "epochs": 20}, "gradient_ascent": {"epochs": 50},
               "scrub": {"epochs": 20, "max_epochs": 20, "forget_weight": 50.0}}[name])
    new, info = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=0, **kw)
    assert info["diverged"] and "max_forget_loss" in info["stop_reason"]
    assert info["stopped_at_step"] is not None
    assert all(np.isfinite(p).all() for p in _params(new))
    assert np.isfinite(new.predict_proba(X[s.test])).all()
    with pytest.raises(gu.DivergenceError):
        gu.METHODS[name](original, X, y, s.retain, s.forget, seed=0, on_divergence="raise", **kw)


def test_non_finite_update_is_caught_not_returned(setup):
    X, y, s, original = setup
    # An absurd learning rate with plain SGD overflows; the guard must catch it.
    with np.errstate(all="ignore"):
        new, info = gu.gradient_ascent(original, X, y, s.retain, s.forget, seed=0, epochs=5,
                                       lr=1e300, optimizer="sgd", clip_norm=None,
                                       max_forget_loss=1e308)
    assert info["diverged"]
    assert all(np.isfinite(p).all() for p in _params(new))


def test_clipping_is_applied_and_counted(setup):
    X, y, s, original = setup
    _, info = gu.gradient_ascent(original, X, y, s.retain, s.forget, seed=0, epochs=1, clip_norm=1e-6)
    assert info["n_clipped_steps"] == info["steps"] > 0


def test_zero_epochs_returns_identical_copy(setup):
    X, y, s, original = setup
    for name in gu.METHODS:
        kw = {"epochs": 0} if name != "scrub" else {"epochs": 0, "max_epochs": 0}
        new, info = gu.METHODS[name](original, X, y, s.retain, s.forget, seed=0, **kw)
        np.testing.assert_array_equal(new.predict_proba(X), original.predict_proba(X))
        assert info["steps"] == 0


def test_input_validation(setup):
    X, y, s, original = setup
    with pytest.raises(ValueError):
        gu.neggrad_plus(original, X, y, s.retain, np.concatenate([s.forget, s.retain[:1]]), seed=0)
    with pytest.raises(ValueError):
        gu.neggrad_plus(original, X, y, s.retain, s.forget, seed=True)
    with pytest.raises(ValueError):
        gu.neggrad_plus(original, X, y, s.retain, s.forget, seed=0, beta=1.0)
    with pytest.raises(ValueError):
        gu.scrub(original, X, y, s.retain, s.forget, seed=0, epochs=1, max_epochs=2)
    with pytest.raises(ValueError):
        gu.scrub(original, X, y, s.retain, s.forget[:0], seed=0)
    std = ModelConfig(kind="mlp", params={"hidden_layer_sizes": [8], "max_iter": 5})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m, _ = train_model(std, X, y, s.train, seed=0)
    with pytest.raises(ValueError, match="data-independent"):
        gu.scrub(m, X, y, s.retain, s.forget, seed=0)
