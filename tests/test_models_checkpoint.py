import json

import numpy as np
import pytest

from unlearnbench.checkpoint import ChecksumError, load_checkpoint, save_checkpoint
from unlearnbench.config import DataConfig, ModelConfig
from unlearnbench.data import load_dataset, make_splits

MLP_SMALL = ModelConfig(kind="mlp", params={"hidden_layer_sizes": [16], "max_iter": 50})


@pytest.fixture(scope="module")
def setup():
    X, y = load_dataset("digits")
    splits = make_splits(y, DataConfig(forget_fraction=0.1), seed=0)
    return X, y, splits


def _train(cfg, X, y, idx, seed):
    from unlearnbench.models import train_model

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ConvergenceWarning for the tiny MLP
        return train_model(cfg, X, y, idx, seed)[0]


@pytest.mark.parametrize("cfg", [ModelConfig(kind="logreg"), MLP_SMALL], ids=["logreg", "mlp"])
def test_training_is_reproducible(setup, cfg):
    X, y, s = setup
    m1 = _train(cfg, X, y, s.train, seed=0)
    m2 = _train(cfg, X, y, s.train, seed=0)
    np.testing.assert_array_equal(m1.predict_proba(X[s.test]), m2.predict_proba(X[s.test]))


def test_mlp_seed_changes_model(setup):
    X, y, s = setup
    m1 = _train(MLP_SMALL, X, y, s.train, seed=0)
    m2 = _train(MLP_SMALL, X, y, s.train, seed=1)
    assert not np.array_equal(m1.predict_proba(X[s.test]), m2.predict_proba(X[s.test]))


def test_reference_preprocessing_never_sees_forget_set(setup):
    """Leakage guard: the reference model's scaler statistics come from retain only."""
    X, y, s = setup
    ref = _train(ModelConfig(kind="logreg"), X, y, s.retain, seed=0)
    scaler = ref.named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(s.retain)
    np.testing.assert_allclose(scaler.mean_, X[s.retain].mean(axis=0))
    assert not np.allclose(scaler.mean_, X[s.train].mean(axis=0))


def test_checkpoint_roundtrip(setup, tmp_path):
    X, y, s = setup
    model = _train(ModelConfig(kind="logreg"), X, y, s.train, seed=0)
    path = tmp_path / "ckpt" / "m.joblib"
    meta = save_checkpoint(model, path, {"role": "original", "seed": 0})
    loaded, loaded_meta = load_checkpoint(path, expected_sha256=meta["sha256"])
    np.testing.assert_array_equal(model.predict_proba(X), loaded.predict_proba(X))
    assert loaded_meta["role"] == "original" and loaded_meta["sha256"] == meta["sha256"]


def test_checkpoint_tamper_detected(setup, tmp_path):
    X, y, s = setup
    model = _train(ModelConfig(kind="logreg"), X, y, s.train, seed=0)
    path = tmp_path / "m.joblib"
    save_checkpoint(model, path, {})
    with open(path, "ab") as f:
        f.write(b"\x00")
    with pytest.raises(ChecksumError):
        load_checkpoint(path)


def test_checkpoint_manifest_hash_mismatch(setup, tmp_path):
    X, y, s = setup
    model = _train(ModelConfig(kind="logreg"), X, y, s.train, seed=0)
    path = tmp_path / "m.joblib"
    save_checkpoint(model, path, {})
    with pytest.raises(ChecksumError):
        load_checkpoint(path, expected_sha256="0" * 64)


def test_checkpoint_rejects_wrong_suffix(tmp_path):
    with pytest.raises(ValueError):
        save_checkpoint(object(), tmp_path / "m.pkl", {})


def test_sidecar_is_valid_json(setup, tmp_path):
    X, y, s = setup
    model = _train(ModelConfig(kind="logreg"), X, y, s.retain, seed=0)
    save_checkpoint(model, tmp_path / "m.joblib", {"n_train": int(len(s.retain))})
    meta = json.loads((tmp_path / "m.json").read_text())
    assert meta["n_train"] == len(s.retain) and len(meta["sha256"]) == 64
