"""Integration of the M3 audit family, gradient unlearning methods, weighted forget sampling
and parallel execution into the controlled runner."""

import json
import os

import numpy as np
import pytest

from unlearnbench.config import DataConfig
from unlearnbench.controlled import controlled_config_from_dict, run_controlled
from unlearnbench.data import load_dataset, make_splits

RAW = {
    "name": "m3", "base_seed": 3901, "replicates": 2, "save_checkpoints": False,
    "bootstrap_samples": 200,
    "data": {"name": "digits", "test_size": 0.2, "audit_size": 0.2, "forget_fraction": 0.1},
    "model": {"kind": "mlp", "preprocessing": "constant", "input_scale": 16.0,
              "params": {"hidden_layer_sizes": [16], "max_iter": 30}},
    "unlearning": {"finetune_epochs": [1], "duplicate_factor": 3, "methods": [
        {"name": "neggrad_plus", "function": "neggrad_plus", "params": {"epochs": 1}},
        {"name": "scrub", "function": "scrub", "params": {"epochs": 2, "max_epochs": 1}},
    ]},
    "audit": {"alpha": 0.05, "sample_fpr": 0.1, "protocol": "m3_holm_two_family_v1",
              "n_permutations": 199},
}


def _rows(run):
    return [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if "seconds" not in k}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


@pytest.fixture(scope="module")
def serial_run(tmp_path_factory):
    return run_controlled(controlled_config_from_dict(RAW), tmp_path_factory.mktemp("m3") / "s",
                          single_thread=True)


def test_family_fields_present_for_every_condition(serial_run):
    rows = _rows(serial_run)
    assert all(r["status"] == "ok" for r in rows)
    conds = {r["condition"] for r in rows}
    assert {"neggrad_plus", "scrub"} <= conds
    for r in rows:
        assert r["family_verdict"] in {"RESIDUAL_MEMBERSHIP_DETECTED", "OVER_FORGETTING_DETECTED",
                                       "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS",
                                       "NO_EVIDENCE_OF_DIFFERENCE"}
        assert set(r["family_p_under"]) >= {"mw_rank", "capped_mean", "high_tail"}
        assert r["ground_truth_influence"] == ("unknown" if r["condition"] in ("neggrad_plus", "scrub")
                                               else r["ground_truth_influence"])


def test_unlearning_methods_record_hyperparameters(serial_run):
    rows = {(r["replicate"], r["condition"]): r for r in _rows(serial_run)}
    assert rows[(0, "neggrad_plus")]["info_hyperparameters"] == {"epochs": 1}
    assert rows[(0, "scrub")]["info_algorithm"] == "scrub"


def test_summary_has_family_validation(serial_run):
    s = json.loads((serial_run / "summary.json").read_text())
    fv = s["family_validation"]
    assert fv["reference_a_false_verdict"]["n"] == 2
    assert isinstance(fv["criterion_met"], bool)
    fam = s["per_condition"]["original"]["family"]
    assert set(fam["verdicts"]) == {"RESIDUAL_MEMBERSHIP_DETECTED", "OVER_FORGETTING_DETECTED",
                                    "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS",
                                    "NO_EVIDENCE_OF_DIFFERENCE"}
    assert "ci95_t" in s["per_condition"]["original"]["test_accuracy"]


def test_parallel_matches_single_thread_serial(serial_run, tmp_path):
    par = run_controlled(controlled_config_from_dict(RAW), tmp_path / "p", workers=2)
    assert _strip(_rows(par)) == _strip(_rows(serial_run))
    m = json.loads((par / "manifest.json").read_text())
    assert m["execution"] == {"workers": 2, "blas_threads_limited_to_1": True,
                                 "keep_awake_requested": os.name == "nt"}


def test_permutation_stream_shared_within_replicate(serial_run):
    """F9 (adversarial review): one permutation stream per replicate, so identical models
    (original and unchanged_control) always receive identical verdicts and p-values."""
    rows = [r for r in _rows(serial_run) if r["replicate"] == 0]
    assert len({tuple(r["family_perm_seed"]) for r in rows}) == 1
    by = {r["condition"]: r for r in _rows(serial_run) if r["replicate"] == 0}
    assert by["original"]["family_p_under"] == by["unchanged_control"]["family_p_under"]
    assert by["original"]["family_verdict"] == by["unchanged_control"]["family_verdict"]


def test_legacy_protocol_has_no_family_fields(tmp_path):
    raw = {**RAW, "replicates": 1, "audit": {"alpha": 0.05, "sample_fpr": 0.1},
           "unlearning": {"finetune_epochs": [1], "duplicate_factor": 3}}
    run = run_controlled(controlled_config_from_dict(raw), tmp_path / "l")
    assert all("family_verdict" not in r for r in _rows(run))
    assert "protocol" not in controlled_config_from_dict(raw).to_dict()["audit"]


# ---------------------------------------------------------------- weighted forget sampling
W = (5.0, 1, 1, 1, 1, 1, 1, 1, 1, 1)


def test_weighted_forget_over_represents_weighted_class():
    _, y = load_dataset("digits")
    s = make_splits(y, DataConfig(test_size=0.2, audit_size=0.2, forget_mode="weighted",
                                  forget_class_weights=W), seed=0)
    frac0 = np.mean(y[s.forget] == 0)
    assert frac0 > 0.25  # ~5/14 expected vs ~0.1 under uniform sampling
    np.testing.assert_array_equal(np.union1d(s.forget, s.retain), s.train)


def test_weighted_forget_config_validation():
    with pytest.raises(ValueError):
        DataConfig(forget_mode="weighted").validate()
    with pytest.raises(ValueError):
        DataConfig(forget_mode="random", forget_class_weights=W).validate()
    with pytest.raises(ValueError):
        DataConfig(forget_mode="weighted", forget_class_weights=(0.0,) * 10).validate()


def test_weighted_forget_in_controlled_config_roundtrip():
    raw = {**RAW, "data": {**RAW["data"], "forget_mode": "weighted", "forget_class_weights": list(W)}}
    cfg = controlled_config_from_dict(raw)
    assert cfg.to_dict()["data"]["forget_class_weights"] == list(W)
    assert controlled_config_from_dict(cfg.to_dict()).hash() == cfg.hash()


def test_report_builds(serial_run):
    pytest.importorskip("matplotlib")
    from unlearnbench.report import build_report

    path = build_report(serial_run)
    text = path.read_text(encoding="utf-8")
    assert "Validity check" in text and "not** evidence of forgetting" in text
    for f in ("verdicts.png", "tradeoff.png", "null_pvalues.png"):
        assert (path.parent / f).stat().st_size > 1000


def test_reference_calibrated_family(tmp_path):
    raw = {**RAW, "audit": {**RAW["audit"], "reference_calibrated_family": True}}
    run = run_controlled(controlled_config_from_dict(raw), tmp_path / "rc", single_thread=True)
    rows = _rows(run)
    assert all("rc_verdict" in r for r in rows if r["condition"] != "reference_b")
    assert all("rc_verdict" not in r for r in rows if r["condition"] == "reference_b")
    s = json.loads((run / "summary.json").read_text())
    assert "reference_calibrated" in s["family_validation"]
    assert "rc_family" not in s["per_condition"]["reference_b"]
    # primary family unchanged by enabling the secondary family
    base = {(r["replicate"], r["condition"]): r["family_p_under"] for r in rows}
    run2 = run_controlled(controlled_config_from_dict(RAW), tmp_path / "base", single_thread=True)
    assert base == {(r["replicate"], r["condition"]): r["family_p_under"] for r in _rows(run2)}


def test_reference_calibrated_requires_m3():
    raw = {**RAW, "audit": {"reference_calibrated_family": True}}
    with pytest.raises(ValueError):
        controlled_config_from_dict(raw)
