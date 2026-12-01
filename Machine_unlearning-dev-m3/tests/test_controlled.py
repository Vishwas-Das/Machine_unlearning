import json
from pathlib import Path

import numpy as np
import pytest

from unlearnbench import controlled
from unlearnbench.controlled import (
    controlled_config_from_dict,
    load_controlled_config,
    replicate_seeds,
    run_controlled,
)
from unlearnbench.data import load_splits

RAW = {
    "name": "ctl",
    "base_seed": 5,
    "replicates": 2,
    "save_checkpoints": True,
    "bootstrap_samples": 200,
    "data": {"name": "digits", "test_size": 0.2, "audit_size": 0.2, "forget_fraction": 0.1},
    "model": {"kind": "mlp", "preprocessing": "constant", "input_scale": 16.0,
              "params": {"hidden_layer_sizes": [16], "max_iter": 30}},
    "unlearning": {"finetune_epochs": [1, 2], "duplicate_factor": 3},
    "audit": {"alpha": 0.05, "sample_fpr": 0.1},
}
TIMING = ("seconds", "fit_seconds")


def _rows(run):
    return [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]


def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items()
                if not any(t in k for t in TIMING) and k != "total_seconds"}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return run_controlled(controlled_config_from_dict(RAW), tmp_path_factory.mktemp("c") / "run")


def test_rows_and_conditions(run):
    rows = _rows(run)
    cfg = controlled_config_from_dict(RAW)
    assert cfg.conditions == ["original", "reference_a", "reference_b", "unchanged_control",
                              "finetune_k1", "finetune_k2", "dup3_stress"]
    assert len(rows) == 2 * len(cfg.conditions)
    assert all(r["status"] == "ok" for r in rows)


def test_all_conditions_share_split_within_replicate(run):
    rows = _rows(run)
    for rep in (0, 1):
        hashes = {r["split_sha256"] for r in rows if r["replicate"] == rep}
        assert len(hashes) == 1
        assert load_splits(run / "replicates" / f"r{rep:03d}" / "splits.npz").hash() in hashes
    assert rows[0]["split_sha256"] != rows[-1]["split_sha256"]


def test_unchanged_control_matches_original_exactly(run):
    rows = {(r["replicate"], r["condition"]): r for r in _rows(run)}
    for rep in (0, 1):
        o, u = rows[(rep, "original")], rows[(rep, "unchanged_control")]
        assert u["info_is_control"] is True and u["info_algorithm"] == "none"
        assert u["checkpoint_sha256"] == o["checkpoint_sha256"]
        for k in ("forget_accuracy", "test_accuracy", "mia_auc", "mia_p_value", "forget_tv_vs_ref"):
            assert u[k] == o[k]


def test_training_sets_recorded_correctly(run):
    rows = {(r["replicate"], r["condition"]): r for r in _rows(run)}
    s = load_splits(run / "replicates" / "r000" / "splits.npz")
    from unlearnbench.data import index_hash

    assert rows[(0, "reference_a")]["info_n_train"] == len(s.retain)
    assert rows[(0, "reference_a")]["info_trained_on_indices_sha256"] == index_hash(s.retain)
    assert rows[(0, "original")]["info_trained_on_indices_sha256"] == index_hash(s.train)
    assert rows[(0, "dup3_stress")]["info_n_train"] == len(s.retain) + 3 * len(s.forget)
    assert rows[(0, "finetune_k2")]["info_samples_seen"] == 2 * len(s.retain)


def test_reference_has_no_self_comparison_and_others_do(run):
    rows = {(r["replicate"], r["condition"]): r for r in _rows(run)}
    assert "forget_tv_vs_ref" not in rows[(0, "reference_a")]
    assert "forget_tv_vs_ref" in rows[(0, "reference_b")]


def test_summary_structure(run):
    summary = json.loads((run / "summary.json").read_text())
    assert summary["n_replicates_ok"] == 2 and summary["failed_replicates"] == []
    v = summary["validation"]
    assert set(v["false_positive_rate_on_absent"]) == {"reference_a", "reference_b"}
    assert set(v["detection_rate_on_present"]) == {"original", "unchanged_control", "dup3_stress"}
    fr = summary["per_condition"]["original"]["mia_flag_rate"]
    assert fr["n"] == 2 and 0 <= fr["wilson95"][0] <= fr["rate"] <= fr["wilson95"][1] <= 1
    assert summary["per_condition"]["finetune_k1"]["ground_truth_influence"] == "unknown"


def test_rerun_is_reproducible(run, tmp_path):
    again = run_controlled(controlled_config_from_dict(RAW), tmp_path / "again")
    assert _strip(_rows(run)) == _strip(_rows(again))
    s1 = json.loads((run / "summary.json").read_text())
    s2 = json.loads((again / "summary.json").read_text())
    assert _strip(s1) == _strip(s2)


def test_failed_replicate_is_recorded_not_dropped(tmp_path, monkeypatch):
    real = controlled.run_replicate

    def flaky(cfg, X, y, labels, r, seeds, run_dir):
        if r == 1:
            raise RuntimeError("injected failure")
        return real(cfg, X, y, labels, r, seeds, run_dir)

    monkeypatch.setattr(controlled, "run_replicate", flaky)
    run = run_controlled(controlled_config_from_dict(RAW), tmp_path / "run")
    rows = _rows(run)
    failed = [r for r in rows if r["status"] == "failed"]
    assert len(failed) == 1 and "injected failure" in failed[0]["error"]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["failed_replicates"] == [1] and summary["n_replicates_ok"] == 1


def test_replicate_seeds_stable_prefix_and_distinct():
    a, b = replicate_seeds(0, 3), replicate_seeds(0, 10)
    assert a == b[:3]
    assert replicate_seeds(1, 3) != a
    assert len({tuple(s.values()) for s in b}) == 10


@pytest.mark.parametrize(
    "patch",
    [
        {"data": {**RAW["data"], "audit_size": 0.0}},
        {"data": {**RAW["data"], "forget_mode": "class", "forget_class": 3}},
        {"model": {**RAW["model"], "preprocessing": "standard", "input_scale": None}},
        {"model": {"kind": "logreg", "preprocessing": "constant", "input_scale": 16.0}},
        {"unlearning": {"finetune_epochs": [0, 1]}},
        {"unlearning": {"finetune_epochs": [1, 1]}},
        {"unlearning": {"duplicate_factor": 1}},
        {"audit": {"alpha": 1.5}},
        {"replicates": 0},
        {"typo": 1},
    ],
)
def test_invalid_controlled_configs(patch):
    with pytest.raises(ValueError):
        controlled_config_from_dict({**RAW, **patch})


def test_example_controlled_configs_load():
    root = Path(__file__).parents[1] / "configs" / "controlled"
    pilot = load_controlled_config(root / "digits_mlp_pilot.yaml")
    full = load_controlled_config(root / "digits_mlp.yaml")
    assert pilot.base_seed != full.base_seed
    # Pilot and full differ only in name, seed and replicate count.
    a, b = pilot.to_dict(), full.to_dict()
    for d in (a, b):
        for k in ("name", "base_seed", "replicates"):
            d.pop(k)
    assert a == b


def test_no_model_trains_on_audit_or_test(run):
    """Every trained-from-scratch condition's training-index hash corresponds to a set
    disjoint from test and audit (checked against the stored splits)."""
    from unlearnbench.data import index_hash

    rows = {(r["replicate"], r["condition"]): r for r in _rows(run)}
    s = load_splits(run / "replicates" / "r001" / "splits.npz")
    allowed = {index_hash(s.train), index_hash(s.retain),
               index_hash(np.concatenate([s.retain, np.repeat(s.forget, 3)]))}
    for c in ("original", "reference_a", "reference_b", "dup3_stress"):
        assert rows[(1, c)]["info_trained_on_indices_sha256"] in allowed


def test_summarize_with_zero_successful_replicates():
    cfg = controlled_config_from_dict(RAW)
    rows = [{"replicate": 0, "status": "failed", "error": "x"},
            {"replicate": 1, "status": "failed", "error": "y"}]
    s = controlled.summarize(cfg, rows)
    assert s["n_replicates_ok"] == 0 and s["failed_replicates"] == [0, 1]


def test_leakage_guard_is_explicit_error(monkeypatch, tmp_path):
    """Corrupt make_splits so a reference trains on forget: must raise even under -O."""
    import unlearnbench.data as data_mod

    real = data_mod.make_splits

    def bad(y, cfg, seed):
        s = real(y, cfg, seed)
        return type(s)(train=s.train, test=s.test, forget=s.forget,
                       retain=np.union1d(s.retain, s.forget[:3]),
                       audit_cal=s.audit_cal, audit_eval=s.audit_eval)

    monkeypatch.setattr(controlled, "make_splits", bad)
    run = run_controlled(controlled_config_from_dict({**RAW, "replicates": 1}), tmp_path / "r")
    rows = _rows(run)
    assert rows[0]["status"] == "failed" and "LeakageError" in rows[0]["error"]


def test_validation_block_reports_reference_attack_tpr(run):
    v = json.loads((run / "summary.json").read_text())["validation"]
    assert set(v["sample_attack_tpr_on_forget_for_absent"]) == {"reference_a", "reference_b"}
    assert v["dependence_notes"]


def _fake_gradient_module(monkeypatch, calls):
    import sys
    import types

    from unlearnbench.unlearning import unchanged_control as _copy

    mod = types.ModuleType("unlearnbench.gradient_unlearning")

    def fake_method(original, X, y, retain_idx, forget_idx, seed, strength=1.0):
        calls.append({"retain": retain_idx.copy(), "forget": forget_idx.copy(),
                      "seed": seed, "strength": strength})
        return _copy(original), {"steps": 0}

    mod.fake_method = fake_method
    mod.METHODS = {"fake_method": fake_method}
    monkeypatch.setitem(sys.modules, "unlearnbench.gradient_unlearning", mod)
    import unlearnbench

    monkeypatch.setattr(unlearnbench, "gradient_unlearning", mod, raising=False)


def test_configured_methods_run_with_retain_and_forget_only(monkeypatch, tmp_path):
    calls = []
    _fake_gradient_module(monkeypatch, calls)
    raw = {**RAW, "replicates": 1,
           "unlearning": {**RAW["unlearning"],
                          "methods": [{"name": "fake_m", "function": "fake_method",
                                       "params": {"strength": 2.5}}]}}
    cfg = controlled_config_from_dict(raw)
    assert "fake_m" in cfg.conditions and controlled.ground_truth("fake_m") == "unknown"
    run = run_controlled(cfg, tmp_path / "r")
    rows = {r["condition"]: r for r in _rows(run)}
    assert rows["fake_m"]["status"] == "ok"
    assert rows["fake_m"]["info_hyperparameters"] == {"strength": 2.5}
    s = load_splits(run / "replicates" / "r000" / "splits.npz")
    (c,) = calls
    np.testing.assert_array_equal(c["retain"], s.retain)
    np.testing.assert_array_equal(c["forget"], s.forget)
    assert c["strength"] == 2.5 and c["seed"] == rows["fake_m"]["seeds"]["unlearn"]
    # identity method -> same outputs as original
    assert rows["fake_m"]["mia_auc"] == rows["original"]["mia_auc"]


@pytest.mark.parametrize("methods", [
    [{"name": "original", "function": "f"}],
    [{"name": "a", "function": "f"}, {"name": "a", "function": "g"}],
    [{"name": "finetune_k3", "function": "f"}],
    [{"name": "a", "function": "_private"}],
    [{"name": "a", "function": "f", "extra": 1}],
    [{"name": "a", "function": "f", "params": [1]}],
])
def test_invalid_method_specs(methods):
    with pytest.raises(ValueError):
        controlled_config_from_dict({**RAW, "unlearning": {**RAW["unlearning"], "methods": methods}})


def test_methods_field_does_not_change_existing_hash():
    a = controlled_config_from_dict(RAW)
    b = controlled_config_from_dict({**RAW, "unlearning": {**RAW["unlearning"], "methods": []}})
    assert a.hash() == b.hash() and "methods" not in a.to_dict()["unlearning"]
