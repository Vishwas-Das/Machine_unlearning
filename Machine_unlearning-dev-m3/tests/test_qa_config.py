"""QA: validation of milestone-3 config fields and stability of existing config hashes."""

import hashlib
import json
from pathlib import Path

import pytest

from unlearnbench.config import load_config
from unlearnbench.controlled import controlled_config_from_dict, load_controlled_config

ROOT = Path(__file__).parents[1]

BASE = {
    "name": "qa", "base_seed": 3620, "replicates": 1, "bootstrap_samples": 100,
    "data": {"name": "digits", "test_size": 0.2, "audit_size": 0.2, "forget_fraction": 0.1},
    "model": {"kind": "mlp", "preprocessing": "constant", "input_scale": 16.0,
              "params": {"hidden_layer_sizes": [8], "max_iter": 20}},
    "unlearning": {"finetune_epochs": [1]},
}
M3 = {"protocol": "m3_holm_two_family_v1"}


def _with(section, **kw):
    raw = json.loads(json.dumps(BASE))
    raw.setdefault(section, {}).update(kw)
    return raw


def _methods(*methods):
    return _with("unlearning", methods=list(methods))


# ---------------------------------------------------------------- accepted
def test_valid_m3_config_accepted():
    cfg = controlled_config_from_dict(_with("audit", **M3, n_permutations=99,
                                            stratify_by_class=False, reference_calibrated_family=True))
    assert cfg.audit.n_permutations == 99 and cfg.audit.stratify_by_class is False


def test_explicit_defaults_do_not_change_hash():
    a = controlled_config_from_dict(BASE)
    b = controlled_config_from_dict(_with("audit", protocol="legacy", n_permutations=9999,
                                          stratify_by_class=True, reference_calibrated_family=False))
    assert a.hash() == b.hash()


def test_each_new_field_changes_hash_when_set():
    hashes = {controlled_config_from_dict(BASE).hash()}
    for raw in (_with("audit", **M3), _with("audit", n_permutations=999),
                _with("audit", stratify_by_class=False),
                _with("audit", **M3, reference_calibrated_family=True),
                _methods({"name": "ng", "function": "neggrad_plus"}),
                _with("data", forget_mode="weighted", forget_class_weights=[1] * 10)):
        hashes.add(controlled_config_from_dict(raw).hash())
    assert len(hashes) == 7


# ---------------------------------------------------------------- rejected (current behaviour)
@pytest.mark.parametrize("audit", [
    {"protocol": "m3"}, {"protocol": ""}, {"protocol": None}, {"protocol": "M3_HOLM_TWO_FAMILY_V1"},
    {"n_permutations": 98}, {"n_permutations": 0}, {"n_permutations": -1},
    {"n_permutations": 99.0}, {"n_permutations": True}, {"n_permutations": "999"},
    {"reference_calibrated_family": True},  # requires the m3 protocol
    {"alpha": 0}, {"alpha": 1}, {"sample_fpr": 1.5}, {"unknown_key": 1},
])
def test_bad_audit_values_rejected(audit):
    with pytest.raises((ValueError, TypeError)):
        controlled_config_from_dict(_with("audit", **audit))


@pytest.mark.parametrize("methods", [
    [{"name": "a-b", "function": "neggrad_plus"}],
    [{"name": "", "function": "neggrad_plus"}],
    [{"name": 3, "function": "neggrad_plus"}],
    [{"name": "dup2", "function": "neggrad_plus"}],
    [{"name": "x_stress", "function": "neggrad_plus"}],
    [{"name": "reference_b", "function": "neggrad_plus"}],
    [{"name": "a", "function": 3}],
    [{"name": "a", "function": "gradient_unlearning.scrub"}],
    [{"name": "a"}],
    ["neggrad_plus"],
])
def test_bad_methods_rejected(methods):
    with pytest.raises(ValueError):
        controlled_config_from_dict(_methods(*methods))


@pytest.mark.parametrize("data", [
    {"forget_mode": "weighted"},
    {"forget_mode": "weighted", "forget_class_weights": [0] * 10},
    {"forget_mode": "weighted", "forget_class_weights": [-1] + [1] * 9},
    {"forget_class_weights": [1] * 10},  # random mode
    {"forget_mode": "class", "forget_class": 3},  # not supported by the controlled runner
])
def test_bad_weighted_data_rejected(data):
    with pytest.raises(ValueError):
        controlled_config_from_dict(_with("data", **data))


# ---------------------------------------------------------------- bugs
@pytest.mark.parametrize("audit", [
    {"stratify_by_class": "no"}, {"stratify_by_class": None}, {"stratify_by_class": 0},
    {**M3, "reference_calibrated_family": "false"},
])
def test_audit_flags_must_be_bool(audit):
    with pytest.raises(ValueError):
        controlled_config_from_dict(_with("audit", **audit))


@pytest.mark.parametrize("method", [
    {"name": "x", "function": "does_not_exist"},
    {"name": "x", "function": "Pipeline"},       # a class imported into gradient_unlearning
    {"name": "x", "function": "index_hash"},     # a helper imported into gradient_unlearning
    {"name": "x", "function": "neggrad_plus", "params": {"no_such_param": 1}},
    {"name": "x", "function": "neggrad_plus", "params": {"retain_idx": [1]}},
])
def test_method_function_and_params_validated(method):
    with pytest.raises(ValueError):
        controlled_config_from_dict(_methods(method))


@pytest.mark.parametrize("patch", [{"bootstrap_samples": 0}, {"bootstrap_samples": -5},
                                   {"save_checkpoints": "no"}])
def test_top_level_runner_fields_validated(patch):
    with pytest.raises(ValueError):
        controlled_config_from_dict({**BASE, **patch})


# ---------------------------------------------------------------- hash pins
M1_HASHES = {
    "configs/digits_logreg_class.yaml": "1ee7e068c54b2148a3469f792e4550f7efbe77df8ddf1c6ff5f68839ce3d6343",
    "configs/digits_mlp_random.yaml": "777fa84bf7a8355ac52c32031497365ed60129ca2e03f6a050232458913ae83f",
}
CONTROLLED_HASHES = {  # recorded 2026-11-04; pilot/e* cross-checked against stored run manifests
    "configs/controlled/digits_mlp.yaml": "37b2708129cdda46630185689e1f5e1a191bc31a0b40df06e890beed6842b2ae",  # re-pinned after QA-9 fix (D9)
    "configs/controlled/digits_mlp_pilot.yaml": "1a33c505ff03d2b98249ae11536f9187ca7f40ffca54536b67d8523a240f055a",
    "configs/m3/confirmatory/c1_main.yaml": "6d2456c2942d5853d8387713a05c9d5936233c9ca2cc54da71d43d72c8e2a65c",
    "configs/m3/confirmatory/c2_forget20.yaml": "128a1674be924137859c163047943bcb08af792a16d1afda1eedfea103af38f7",
    "configs/m3/confirmatory/c3_weighted_strat.yaml": "b121f823c705e2212efe29dcdf24ffec1fe61426f5a5722a5bc75ab4c68b85eb",
    "configs/m3/confirmatory/c3_weighted_unstrat.yaml": "cf004aa5b8297e1dd9e1177ed95984fb612596889de9c594d49cf6cff3ffe211",
    "configs/m3/exploratory/e1_main.yaml": "587fdae856670be13827be49c28c20d75dbbc47cd8d4b83fc7e675ab11afd231",
    "configs/m3/exploratory/e2_forget20.yaml": "f580e5e1a04df1b23f0e62e8ba15c5bba1615ce0492a76ecb640bfeddd0482fb",
    "configs/m3/exploratory/e2_forget5.yaml": "62785ecc281e8fb662d3d720ed54d92844e92597d6b79d548886cdbe1288609e",
    "configs/m3/exploratory/e3_weighted_strat.yaml": "9fd3e81b6bd853586ebad670bbdf4728a5e5285fa582fb7c0af3fc1a0483d617",
    "configs/m3/exploratory/e3_weighted_unstrat.yaml": "2f952c6dcb42c635906d19ce1b7bb416e8e666549d771e697d431b27709b3627",
}
# Demonstration configs (DECISION_LOG D11; seeds 5000-5099; never evidence). Pinned separately
# so the confirmatory/exploratory pins above stay byte-identical (D12, recorded 2026-11-23).
DEMO_HASHES = {
    "configs/demo/demo_small.yaml": "4018300019c6d25017c8b58d9980e8b9fb68884fb403af213c5d559a25931cfb",
}
# QML comparative benchmark configs (QML_PROTOCOL_ADDENDUM.md; seeds 5100+, 6000+, 7000-7002).
# Pinned separately so M1/M2/M3 pins stay byte-identical.
QML_HASHES = {
    "configs/qml/confirmatory/c1_main.yaml": "5b8cf3a14e83f5507fb082b22f90a59bfc4d33316c1c06f2ab4a20ddba69a632",
    "configs/qml/confirmatory/c2_forget20.yaml": "d4a18d71cbe14fd8580ec6744003ab5ac900f3cb105cdc120bfbc7f7f27b19b9",
    "configs/qml/confirmatory/c3_weighted_strat.yaml": "00e55200b3c08b7d1ca0a7c4172f7f902ff11492ac1ad7c8cf558224d2406feb",
    "configs/qml/confirmatory/c3_weighted_unstrat.yaml": "f5f8cd52390ddcf08cc0fb495eed9840fe3522c68b015af741735477bc30fe19",
    "configs/qml/demo_vqc.yaml": "13c4f607229ed34b8e50448db89d40e818370eaad9320e2bc68105d870d2a722",
    "configs/qml/digits_mlp_matched_pilot.yaml": "d73ab33183256c82a75deff93c7faf0157e656a1c08fb8f8f94acec8ca45cd2d",
    "configs/qml/digits_pqk_pilot.yaml": "34b1c791321d5004aaba338c00af04c31a8140d532346d2e0969e7cfdbaa63e9",
    "configs/qml/digits_rbf_logreg_pilot.yaml": "7ec81ccd1c393840f09de9b3539089afa980830379fbe9e200b7356300090291",
    "configs/qml/digits_vqc_noisy_ablation.yaml": "ddb2c5d85da1125bfd4d009e4b261309d4cda84029b0ccffe8868b69de5ee2a9",
    "configs/qml/digits_vqc_pilot.yaml": "a8b3a76cb883fbe9c44929fae73f9a6f55a56419f4d3aebf8cfb02389916a77d",
    "configs/qml/exploratory/e1_main.yaml": "c5e004cc2b508309984258bc38428ceb4184f59882207f6c98bf73cefa953dba",
    "configs/qml/exploratory/e2_forget20.yaml": "92b605ddefd5d92a23a61a0f1409a149f35a51738eff46cdb9d23542f3cef04c",
    "configs/qml/exploratory/e2_forget5.yaml": "a0eb2e61748a6a9b5d3547ec67c37cc63c8ec0f7bd86de1de7b29a39490cd428",
    "configs/qml/exploratory/e3_weighted_strat.yaml": "00022d38b554159412ada93996a75c9d8e5e40d77ddd05b694c4b8b8cd501a2e",
    "configs/qml/exploratory/e3_weighted_unstrat.yaml": "b9a2cbae004705def436e45a22471508d516e1b3ca734a72ea0b3c9a3ac187cf",
}
MANIFESTS = {
    "configs/controlled/digits_mlp_pilot.yaml": ["runs/pilot_a", "runs/pilot_b", "runs/pilot_regression_m3"],
    "configs/m3/exploratory/e1_main.yaml": ["runs/m3_exploratory/e1_main"],
    "configs/m3/exploratory/e2_forget20.yaml": ["runs/m3_exploratory/e2_forget20"],
    "configs/m3/exploratory/e2_forget5.yaml": ["runs/m3_exploratory/e2_forget5"],
    "configs/m3/exploratory/e3_weighted_strat.yaml": ["runs/m3_exploratory/e3_weighted_strat"],
    "configs/m3/exploratory/e3_weighted_unstrat.yaml": ["runs/m3_exploratory/e3_weighted_unstrat"],
}


def test_every_config_file_is_pinned():
    found = {p.relative_to(ROOT).as_posix() for p in (ROOT / "configs").rglob("*.yaml")}
    assert found == set(M1_HASHES) | set(CONTROLLED_HASHES) | set(DEMO_HASHES) | set(QML_HASHES)


@pytest.mark.parametrize("path", sorted(QML_HASHES))
def test_qml_config_hash_and_seed_separation(path):
    cfg = load_controlled_config(ROOT / path)
    assert cfg.hash() == QML_HASHES[path]
    # QML configs must never collide with frozen classical M3 confirmatory seeds (0, 1, 2).
    assert cfg.base_seed not in (0, 1, 2)


@pytest.mark.parametrize("path", sorted(DEMO_HASHES))
def test_demo_config_hash_and_seed_range(path):
    cfg = load_controlled_config(ROOT / path)
    assert cfg.hash() == DEMO_HASHES[path]
    assert 5000 <= cfg.base_seed <= 5099  # D11 demonstration range


@pytest.mark.parametrize("path", sorted(M1_HASHES))
def test_m1_config_hash(path):
    assert load_config(ROOT / path).hash() == M1_HASHES[path]


@pytest.mark.parametrize("path", sorted(CONTROLLED_HASHES))
def test_controlled_config_hash(path):
    assert load_controlled_config(ROOT / path).hash() == CONTROLLED_HASHES[path]


@pytest.mark.parametrize("path", sorted(MANIFESTS))
def test_config_hash_matches_stored_run_manifest(path):
    h = load_controlled_config(ROOT / path).hash()
    checked = 0
    for run in MANIFESTS[path]:
        m = ROOT / run / "manifest.json"
        if m.exists():
            assert json.loads(m.read_text(encoding="utf-8"))["config_sha256"] == h
            checked += 1
    if not checked:
        pytest.skip("no stored run")


def test_m2_config_files_unchanged_since_baseline_inventory():
    inv = ROOT / "docs" / "engineering_reports" / "baseline_inventory_2026-11-03.json"
    if not inv.exists():
        pytest.skip("inventory missing")
    sha = json.loads(inv.read_text(encoding="utf-8"))["sha256"]
    # Deliberate, logged changes since the baseline (DECISION_LOG D9: QA-9 reserved-seed fix).
    changed_on_purpose = {"configs/controlled/digits_mlp.yaml"}
    for rel, h in sha.items():
        if rel.startswith("configs/") and rel not in changed_on_purpose:
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel


def test_reserved_seed_collision_is_real():
    """Why QA-9 matters: replicate seeds depend only on base_seed and are prefix-stable, so a
    50-replicate run at base_seed 0 reproduces the first 50 confirmatory c1 replicates exactly."""
    from unlearnbench.controlled import replicate_seeds

    m2 = load_controlled_config(ROOT / "configs/controlled/digits_mlp.yaml")
    c1 = load_controlled_config(ROOT / "configs/m3/confirmatory/c1_main.yaml")
    if m2.base_seed != c1.base_seed:
        pytest.skip("no collision any more")
    # prefix stability, shown on a QA seed (reserved seeds are not evaluated here)
    assert replicate_seeds(3640, m2.replicates) == replicate_seeds(3640, c1.replicates)[:m2.replicates]


def test_confirmatory_configs_use_reserved_seed_range_only():
    """Only confirmatory configs may use base_seed 0..2 (DECISION_LOG D1/D8)."""
    for path in CONTROLLED_HASHES:
        cfg = load_controlled_config(ROOT / path)
        if cfg.base_seed in (0, 1, 2):
            assert "/confirmatory/" in path, path
