import json

import numpy as np
import pytest

from unlearnbench.config import config_from_dict
from unlearnbench.data import load_splits
from unlearnbench.evaluate import run_evaluation
from unlearnbench.train import run_training

RAW = {
    "name": "e2e",
    "split_seed": 0,
    "model_seeds": [0, 1],
    "data": {"name": "iris", "test_size": 0.3, "forget_mode": "random", "forget_fraction": 0.2},
    "model": {"kind": "mlp", "params": {"hidden_layer_sizes": [8], "max_iter": 200}},
}

TIMING_KEYS = {"eval_seconds", "evaluated_utc", "run_dir"}


def _strip(result):
    return {k: v for k, v in result.items() if k not in TIMING_KEYS}


def test_train_then_evaluate(tmp_path):
    cfg = config_from_dict(RAW)
    run = run_training(cfg, tmp_path / "run")
    manifest = json.loads((run / "manifest.json").read_text())

    assert {m["role"] for m in manifest["models"]} == {"original", "reference"}
    assert len(manifest["models"]) == 4
    splits = load_splits(run / "splits.npz")
    for m in manifest["models"]:
        expected = len(splits.train) if m["role"] == "original" else len(splits.retain)
        assert m["n_train"] == expected

    result = run_evaluation(run)
    assert (run / "metrics.json").exists()
    assert result["seeds"] == [0, 1]
    assert result["summary"]["original"]["forget"]["accuracy"]["n"] == 2
    assert "test_forgotten_class" not in result["eval_splits"]  # random mode


def test_rerun_reproduces_metrics(tmp_path):
    cfg = config_from_dict(RAW)
    r1 = run_evaluation(run_training(cfg, tmp_path / "a"))
    r2 = run_evaluation(run_training(cfg, tmp_path / "b"))
    assert _strip(r1) == _strip(r2)


def test_evaluation_rejects_modified_splits(tmp_path):
    cfg = config_from_dict(RAW)
    run = run_training(cfg, tmp_path / "run")
    s = load_splits(run / "splits.npz")
    np.savez(run / "splits.npz", train=s.train, test=s.test, forget=s.retain, retain=s.forget)
    with pytest.raises(RuntimeError, match="splits"):
        run_evaluation(run)


def test_run_dir_must_not_exist(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        run_training(config_from_dict(RAW), tmp_path / "run")


def test_each_seed_is_used_and_comparisons_pair_by_seed(tmp_path):
    from unlearnbench.checkpoint import load_checkpoint
    from unlearnbench.data import load_dataset
    from unlearnbench.metrics import aligned_proba, prediction_agreement

    run = run_training(config_from_dict(RAW), tmp_path / "run")
    result = run_evaluation(run)
    X, y = load_dataset("iris")
    labels = np.unique(y)
    s = load_splits(run / "splits.npz")
    for seed in RAW["model_seeds"]:
        orig, _ = load_checkpoint(run / "checkpoints" / f"original_seed{seed}.joblib")
        ref, _ = load_checkpoint(run / "checkpoints" / f"reference_seed{seed}.joblib")
        assert orig.named_steps["clf"].random_state == seed
        assert ref.named_steps["clf"].random_state == seed
        pa, pb = aligned_proba(orig, X[s.forget], labels), aligned_proba(ref, X[s.forget], labels)
        stored = result["comparisons_per_seed"][str(seed)]["forget"]["prediction_agreement"]
        assert stored == prediction_agreement(pa, pb)
        acc = float(np.mean(labels[pa.argmax(1)] == y[s.forget]))
        assert result["per_seed"][str(seed)]["original"]["forget"]["accuracy"] == acc


def test_class_mode_end_to_end(tmp_path):
    raw = {**RAW, "model": {"kind": "logreg"},
           "data": {"name": "iris", "test_size": 0.3, "forget_mode": "class", "forget_class": 1}}
    run = run_training(config_from_dict(raw), tmp_path / "run")
    result = run_evaluation(run)
    ref = result["summary"]["reference"]
    # Reference never saw class 1 -> cannot predict it.
    assert ref["forget"]["accuracy"]["mean"] == 0.0
    assert ref["test_forgotten_class"]["accuracy"]["mean"] == 0.0
    sizes = result["eval_splits"]
    assert sizes["test_forgotten_class"] + sizes["test_other_classes"] == sizes["test"]
    assert sizes["test_forgotten_class"] > 0


def _edit_json(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


def test_evaluation_rejects_swapped_roles_in_sidecar(tmp_path):
    run = run_training(config_from_dict(RAW), tmp_path / "run")
    _edit_json(run / "checkpoints" / "original_seed0.json", lambda d: d.update(role="reference"))
    with pytest.raises(RuntimeError, match="disagree"):
        run_evaluation(run)


def test_evaluation_rejects_swapped_checkpoint_files(tmp_path):
    """Manifest says original but file was trained on retain -> training-index check fails."""
    run = run_training(config_from_dict(RAW), tmp_path / "run")

    def swap(m):
        a, b = m["models"][0], m["models"][1]  # original_seed0, reference_seed0
        a["role"], b["role"] = b["role"], a["role"]
    _edit_json(run / "manifest.json", swap)
    # Make the sidecars agree too, so only the training-index check can catch it.
    ck = run / "checkpoints"
    _edit_json(ck / "original_seed0.json", lambda d: d.update(role="reference"))
    _edit_json(ck / "reference_seed0.json", lambda d: d.update(role="original"))
    with pytest.raises(RuntimeError, match="not trained on"):
        run_evaluation(run)


def test_evaluation_rejects_modified_config(tmp_path):
    run = run_training(config_from_dict(RAW), tmp_path / "run")
    _edit_json(run / "manifest.json", lambda m: m["config"].update(split_seed=1))
    with pytest.raises(RuntimeError, match="config hash"):
        run_evaluation(run)


def test_evaluation_rejects_missing_checkpoint_entry(tmp_path):
    run = run_training(config_from_dict(RAW), tmp_path / "run")
    _edit_json(run / "manifest.json", lambda m: m["models"].pop())
    with pytest.raises(RuntimeError, match="roles"):
        run_evaluation(run)


def test_manifest_records_code_hash(tmp_path):
    run = run_training(config_from_dict(RAW), tmp_path / "run")
    m = json.loads((run / "manifest.json").read_text())
    assert len(m["code_sha256"]) == 64
    assert run_evaluation(run)["eval_code_sha256"] == m["code_sha256"]
