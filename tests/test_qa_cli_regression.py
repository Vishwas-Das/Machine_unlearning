"""QA: milestone-1/2 command-line entry points still work end to end (QA seeds 3600-3699)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
PY = sys.executable


def _cli(*args):
    p = subprocess.run([PY, "-m", *args], capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


@pytest.mark.parametrize("name", ["digits_logreg_class", "digits_mlp_random"])
def test_m1_train_and_evaluate_cli(name, tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
    raw.update(split_seed=3670, model_seeds=[3670, 3671], output_dir=str(tmp_path))
    cfg = tmp_path / f"{name}.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    runs = []
    for tag in ("a", "b"):
        run = tmp_path / f"run_{tag}"
        _cli("unlearnbench.train", "--config", str(cfg), "--run-dir", str(run))
        _cli("unlearnbench.evaluate", "--run-dir", str(run))
        for f in ("manifest.json", "metrics.json", "splits.npz", "config.yaml"):
            assert (run / f).exists(), f
        runs.append(json.loads((run / "metrics.json").read_text(encoding="utf-8")))
    for key in ("per_seed", "comparisons_per_seed", "summary", "comparison_summary"):
        assert runs[0][key] == runs[1][key], key


def test_m2_legacy_controlled_cli(tmp_path):
    raw = yaml.safe_load((ROOT / "configs/controlled/digits_mlp_pilot.yaml").read_text(encoding="utf-8"))
    raw.update(name="qa_m2", base_seed=3675, replicates=2, bootstrap_samples=200)
    raw["model"]["params"].update(hidden_layer_sizes=[8], max_iter=25)
    raw["unlearning"]["finetune_epochs"] = [1]
    cfg = tmp_path / "m2.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    run = tmp_path / "run"
    _cli("unlearnbench.controlled", "--config", str(cfg), "--run-dir", str(run))
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["status"] for r in rows} == {"ok"}
    assert not any(k.startswith(("family_", "rc_")) for r in rows for k in r)  # legacy protocol
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert s["protocol"] == "legacy" and s["family_validation"] is None


def test_cli_rejects_existing_run_dir(tmp_path):
    (tmp_path / "exists").mkdir()
    p = subprocess.run([PY, "-m", "unlearnbench.train", "--config",
                        str(ROOT / "configs/digits_logreg_class.yaml"), "--run-dir", str(tmp_path / "exists")],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert p.returncode != 0 and "FileExistsError" in p.stderr
