"""Milestone-1 behaviour that milestone-2 changes must not alter.

Hashes below were recorded from the milestone-1 code before milestone-2 changes.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from unlearnbench.config import DataConfig, ModelConfig, config_from_dict, load_config
from unlearnbench.data import load_dataset, make_splits
from unlearnbench.evaluate import run_evaluation

ROOT = Path(__file__).parents[1]

M1_CONFIG_HASHES = {
    "digits_mlp_random": "777fa84bf7a8355ac52c32031497365ed60129ca2e03f6a050232458913ae83f",
    "digits_logreg_class": "1ee7e068c54b2148a3469f792e4550f7efbe77df8ddf1c6ff5f68839ce3d6343",
}
M1_SPLIT_HASHES = {  # DataConfig() defaults on digits
    0: "059c373f9cf8714c395ef204d5cc4a6af5acc86e292f7be350eb5aa9e6ff7824",
    1: "dfb41b4027c7a83ab315d3dc301a311549046fa183b60724db15325d0de7b9c7",
    7: "60a5483538ddcb0a721317fbb7c264ff9fc18cf3f3ad03a7153a3d180a31f419",
}


@pytest.mark.parametrize("name", sorted(M1_CONFIG_HASHES))
def test_m1_config_hashes_unchanged(name):
    assert load_config(ROOT / "configs" / f"{name}.yaml").hash() == M1_CONFIG_HASHES[name]


@pytest.mark.parametrize("seed", sorted(M1_SPLIT_HASHES))
def test_m1_split_hashes_unchanged(seed):
    _, y = load_dataset("digits")
    s = make_splits(y, DataConfig(), seed)
    assert not s.has_audit
    assert s.hash() == M1_SPLIT_HASHES[seed]


def test_new_fields_at_default_are_omitted_from_dict():
    d = config_from_dict({"name": "t", "split_seed": 0, "model_seeds": [0]}).to_dict()
    assert "audit_size" not in d["data"] and "preprocessing" not in d["model"]


def test_new_fields_change_hash_when_set():
    base = {"name": "t", "split_seed": 0, "model_seeds": [0]}
    a = config_from_dict(base)
    b = config_from_dict({**base, "data": {"audit_size": 0.2}})
    c = config_from_dict({**base, "model": {"preprocessing": "constant", "input_scale": 16}})
    assert len({a.hash(), b.hash(), c.hash()}) == 3


@pytest.mark.parametrize("name", sorted(M1_CONFIG_HASHES))
def test_m1_example_runs_still_evaluate_identically(name, tmp_path):
    """Re-evaluating a stored milestone-1 run gives the same metrics as stored."""
    run = ROOT / "runs" / f"example_{name}"
    if not (run / "manifest.json").exists():
        pytest.skip("example run not present")
    import shutil

    copy = tmp_path / run.name
    shutil.copytree(run, copy)
    stored = json.loads((run / "metrics.json").read_text())
    fresh = run_evaluation(copy)
    for key in ("per_seed", "comparisons_per_seed", "summary", "comparison_summary"):
        assert json.loads(json.dumps(fresh[key])) == stored[key], key


def test_constant_preprocessing_uses_no_data_statistics():
    from unlearnbench.models import build_model

    X, y = load_dataset("digits")
    cfg = ModelConfig(kind="logreg", preprocessing="constant", input_scale=16.0)
    m1 = build_model(cfg, 0).fit(X[:500], y[:500])
    np.testing.assert_allclose(m1.named_steps["scaler"].transform(X[:3]), X[:3] / 16.0)


@pytest.mark.parametrize(
    "model",
    [
        {"preprocessing": "constant"},
        {"preprocessing": "constant", "input_scale": 0},
        {"preprocessing": "standard", "input_scale": 16},
        {"preprocessing": "minmax"},
    ],
)
def test_invalid_preprocessing_rejected(model):
    with pytest.raises(ValueError):
        config_from_dict({"name": "t", "split_seed": 0, "model_seeds": [0], "model": model})
