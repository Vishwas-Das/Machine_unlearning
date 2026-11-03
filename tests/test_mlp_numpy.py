import pickle
import warnings

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from unlearnbench import mlp_numpy as mn
from unlearnbench.data import load_dataset
from unlearnbench.models import ConstantScaler


def _fit(X, y, hidden, seed=0, activation="relu", max_iter=60):
    clf = MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=seed,
                        activation=activation, alpha=1e-3)
    pipe = Pipeline([("scaler", ConstantScaler(16.0)), ("clf", clf)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    return pipe


@pytest.fixture(scope="module")
def digits():
    X, y = load_dataset("digits")
    return X, y


@pytest.fixture(scope="module")
def tiny(digits):
    """Two hidden layers (to exercise the multi-layer path), small enough for finite differences."""
    X, y = digits
    idx = np.arange(300)
    return _fit(X[idx], y[idx], (6, 5)), X[:40], y[:40]


def test_predict_proba_matches_sklearn_exactly(digits):
    X, y = digits
    for hidden in [(64,), (7, 5)]:
        pipe = _fit(X[:500], y[:500], hidden)
        P = mn.get_params(pipe)
        ours = mn.predict_proba(P, mn.transform_inputs(pipe, X))
        np.testing.assert_allclose(ours, pipe.predict_proba(X), rtol=0, atol=1e-13)


def _flat(arrs):
    return np.concatenate([a.ravel() for a in arrs])


def _fd_check(loss_fn, params, n_probe=60, eps=1e-6, seed=0):
    """Central finite differences on a random subset of coordinates of every parameter array."""
    rng = np.random.default_rng(seed)
    _, grads = loss_fn(params)
    for k, p in enumerate(params):
        flat_idx = rng.choice(p.size, size=min(n_probe, p.size), replace=False)
        for j in flat_idx:
            plus = [q.copy() for q in params]
            minus = [q.copy() for q in params]
            plus[k].flat[j] += eps
            minus[k].flat[j] -= eps
            fd = (loss_fn(plus)[0] - loss_fn(minus)[0]) / (2 * eps)
            assert abs(fd - grads[k].flat[j]) < 1e-6 + 1e-5 * abs(fd), (k, j, fd, grads[k].flat[j])


def test_ce_gradient_finite_differences_mean_and_l2(tiny):
    pipe, X, y = tiny
    P = mn.get_params(pipe)
    Xs, yi = mn.transform_inputs(pipe, X), mn.class_indices(pipe, y)
    _fd_check(lambda p: mn.ce_loss_grad(p, Xs, yi, l2_alpha=0.3)[:2], P)


def test_ce_gradient_finite_differences_signed_weights(tiny):
    pipe, X, y = tiny
    P = mn.get_params(pipe)
    Xs, yi = mn.transform_inputs(pipe, X), mn.class_indices(pipe, y)
    w = np.random.default_rng(1).normal(size=len(yi))  # positive and negative weights
    assert (w < 0).any() and (w > 0).any()
    _fd_check(lambda p: mn.ce_loss_grad(p, Xs, yi, weights=w, normalizer=7.0)[:2], P)


def test_kl_gradient_finite_differences(tiny):
    pipe, X, y = tiny
    P = mn.get_params(pipe)
    Xs = mn.transform_inputs(pipe, X)
    # Teacher: a perturbed copy, so KL and its gradient are non-zero.
    rng = np.random.default_rng(2)
    T = [p + 0.3 * rng.normal(size=p.shape) for p in P]
    for temp in (1.0, 4.0):
        pt = mn.tempered_proba(T, Xs, temp)
        _fd_check(lambda p: mn.kl_loss_grad(p, Xs, pt, temperature=temp)[:2], P)
    w = rng.normal(size=len(Xs))
    _fd_check(lambda p: mn.kl_loss_grad(p, Xs, mn.tempered_proba(T, Xs), weights=w)[:2], P)


def test_kl_is_zero_against_itself_and_matches_definition(tiny):
    pipe, X, _ = tiny
    P = mn.get_params(pipe)
    Xs = mn.transform_inputs(pipe, X)
    loss, grads, kl = mn.kl_loss_grad(P, Xs, mn.tempered_proba(P, Xs, 2.0), temperature=2.0)
    assert abs(loss) < 1e-12 and np.abs(_flat(grads)).max() < 1e-12
    q = np.full_like(mn.predict_proba(P, Xs), 1 / len(pipe.classes_))
    _, _, kl = mn.kl_loss_grad(P, Xs, q, scale_by_t2=False)
    p = mn.predict_proba(P, Xs)
    np.testing.assert_allclose(kl, (q * (np.log(q) - np.log(p))).sum(axis=1), rtol=1e-10)


def test_ce_matches_sklearn_backprop_including_l2(tiny):
    """Loss and gradients equal sklearn's own _backprop (internal API; skipped if it changes)."""
    pipe, X, y = tiny
    clf = pipe.named_steps["clf"]
    Xs, yi = mn.transform_inputs(pipe, X), mn.class_indices(pipe, y)
    Y = clf._label_binarizer.transform(y).astype(np.float64)
    n = len(Xs)
    acts = [Xs] + [None] * (clf.n_layers_ - 1)
    deltas = [None] * (len(acts) - 1)
    cg = [np.empty_like(W) for W in clf.coefs_]
    ig = [np.empty_like(b) for b in clf.intercepts_]
    try:
        sk_loss, cg, ig = clf._backprop(Xs, Y, None, acts, deltas, cg, ig)
    except TypeError:
        pytest.skip("sklearn _backprop signature changed")
    loss, grads, _ = mn.ce_loss_grad(mn.get_params(pipe), Xs, yi, l2_alpha=clf.alpha)
    assert loss == pytest.approx(sk_loss, rel=1e-12)
    for a, b in zip(grads, cg + ig):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14)
    assert n == len(yi)


def test_with_params_never_mutates_input(tiny):
    pipe, X, _ = tiny
    before = pickle.dumps(pipe)
    P = mn.get_params(pipe)
    P2 = [p + 1.0 for p in P]
    out = mn.with_params(pipe, P2)
    assert pickle.dumps(pipe) == before
    assert out is not pipe
    np.testing.assert_allclose(out.predict_proba(X), mn.predict_proba(P2, mn.transform_inputs(pipe, X)),
                               atol=1e-13)
    # get_params returns copies: editing them does not touch the model.
    P[0][:] = 0
    assert pickle.dumps(pipe) == before


def test_with_params_rejects_bad_input(tiny):
    pipe, _, _ = tiny
    P = mn.get_params(pipe)
    with pytest.raises(ValueError):
        mn.with_params(pipe, P[:-2])
    bad = [p.copy() for p in P]
    bad[0][0, 0] = np.nan
    with pytest.raises(ValueError):
        mn.with_params(pipe, bad)


def test_unsupported_models_raise(digits):
    X, y = digits
    with pytest.raises(NotImplementedError):
        mn.get_params(_fit(X[:200], y[:200], (5,), activation="tanh", max_iter=5))
    binary = y[:200] < 5
    with pytest.raises(NotImplementedError):
        mn.get_params(_fit(X[:200], binary, (5,), max_iter=5))
    with pytest.raises(TypeError):
        mn.get_params(Pipeline([("s", StandardScaler())]))


def test_class_indices_rejects_unknown_labels(tiny):
    pipe, _, _ = tiny
    np.testing.assert_array_equal(mn.class_indices(pipe, pipe.classes_), np.arange(len(pipe.classes_)))
    with pytest.raises(ValueError):
        mn.class_indices(pipe, np.array([99]))
