"""Stage-8 safeguards: utility gate, extreme-forget-loss flag, reserved-seed / freeze guard."""

import json
import math

import numpy as np
import pytest

from unlearnbench import controlled
from unlearnbench.controlled import (
    _extreme_forget_flag,
    _utility_gate,
    check_confirmatory_freeze,
    controlled_config_from_dict,
    run_controlled,
)
from test_m3_integration import RAW


def test_utility_gate_logic():
    orig = {"test": 0.97, "retain": 1.0}
    ok = {"test_accuracy": 0.96, "retain_accuracy": 0.995}
    bad = {"test_accuracy": 0.94, "retain_accuracy": 1.0}
    assert not _utility_gate("scrub", ok, orig, {})["failed"]
    assert _utility_gate("scrub", bad, orig, {})["failed"]
    assert _utility_gate("scrub", ok, orig, {"diverged": True})["failed"]
    # freshly trained models are never gated
    assert not _utility_gate("reference_a", bad, orig, {})["applies"]
    assert _utility_gate("finetune_k5", bad, orig, {})["failed"]
    assert _utility_gate("unchanged_control", ok, orig, {})["applies"]


def test_extreme_flag_threshold_matches_exact_probability():
    n_f, n_c = 108, 180
    res = _extreme_forget_flag(np.zeros(n_f), np.ones(n_c))
    k = res["k_star"]
    p = math.prod((n_f - i) / (n_f + n_c - i) for i in range(k))
    p_prev = math.prod((n_f - i) / (n_f + n_c - i) for i in range(k - 1))
    assert p <= 0.01 < p_prev
    assert res["top_run_from_forget"] == 0 and not res["flag"]


def test_extreme_flag_raised_by_sacrificed_samples():
    rng = np.random.default_rng(3700)
    f, c = rng.exponential(size=108), rng.exponential(size=180)
    f[:6] = 50.0  # six forget samples pushed far above every calibration loss
    assert _extreme_forget_flag(f, c)["flag"]


def test_extreme_flag_null_rate_bounded():
    rng = np.random.default_rng(3701)
    hits = sum(_extreme_forget_flag(rng.exponential(size=108), rng.exponential(size=180))["flag"]
               for _ in range(3000))
    assert hits / 3000 <= 0.01 + 3 * math.sqrt(0.01 * 0.99 / 3000)


def test_outcome_fields_and_summary(tmp_path):
    run = run_controlled(controlled_config_from_dict(RAW), tmp_path / "r", single_thread=True)
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines()]
    for r in rows:
        assert r["audit_outcome"] in controlled.OUTCOMES
        if r["utility_gate"]["failed"]:
            assert r["audit_outcome"] == "FAILED_UTILITY"
    s = json.loads((run / "summary.json").read_text())
    out = s["per_condition"]["scrub"]["outcome"]
    assert {"FAILED_UTILITY", "diverged", "utility_gate_failed", "extreme_forget_loss_flag"} <= set(out)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reserved_seeds_refused_without_confirmatory_flag(seed, tmp_path):
    with pytest.raises(RuntimeError, match="reserved"):
        run_controlled(controlled_config_from_dict({**RAW, "base_seed": seed}), tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_confirmatory_flag_rejected_for_unreserved_seed(tmp_path):
    with pytest.raises(RuntimeError, match="only valid"):
        run_controlled(controlled_config_from_dict(RAW), tmp_path / "x", confirmatory=True)


def test_freeze_check(tmp_path):
    import hashlib

    cfg = controlled_config_from_dict({**RAW, "base_seed": 0})
    proto = tmp_path / "PROTO.md"
    proto.write_bytes(b"protocol text\n")
    rec = {"protocol_file": "PROTO.md",
           "protocol_sha256": hashlib.sha256(b"protocol text\n").hexdigest(),
           "config_sha256": {"c": cfg.hash()}}
    freeze = tmp_path / "PROTOCOL_FREEZE.json"
    freeze.write_text(json.dumps(rec))
    assert check_confirmatory_freeze(cfg, freeze)["protocol_sha256"] == rec["protocol_sha256"]
    proto.write_bytes(b"protocol text, edited\n")
    with pytest.raises(RuntimeError, match="changed"):
        check_confirmatory_freeze(cfg, freeze)
    proto.write_bytes(b"protocol text\n")
    other = controlled_config_from_dict({**RAW, "base_seed": 1})
    with pytest.raises(RuntimeError, match="not in the freeze"):
        check_confirmatory_freeze(other, freeze)
    with pytest.raises(RuntimeError, match="missing"):
        check_confirmatory_freeze(cfg, tmp_path / "nope.json")


def test_cpu_time_recorded_and_keep_awake_harmless(tmp_path):
    # CPU time is recorded next to wall time (wall time includes any machine sleep).
    cfg = controlled_config_from_dict({**RAW, "replicates": 1})
    run_dir = run_controlled(cfg, tmp_path / "run")
    man = json.loads((run_dir / "manifest.json").read_text())
    assert man["replicates"][0]["cpu_seconds"] >= 0.0
    assert "keep_awake_requested" in man["execution"]
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text().splitlines()]
    assert all(r["info_fit_cpu_seconds"] >= 0.0 for r in rows)
    with controlled._KeepAwake():  # enter/exit must never raise
        pass
