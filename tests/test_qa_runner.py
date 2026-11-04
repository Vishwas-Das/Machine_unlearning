"""QA: leakage protections, failure recovery, checkpoints and reproducibility of the controlled
runner. All real-model runs use base seeds 3600-3699 and tiny MLPs."""

import copy
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from unlearnbench import controlled, gradient_unlearning
from unlearnbench.checkpoint import ChecksumError, load_checkpoint
from unlearnbench.config import ModelConfig
from unlearnbench.controlled import controlled_config_from_dict, run_controlled
from unlearnbench.data import load_dataset, load_splits, make_splits
from unlearnbench.metrics import aligned_proba
from unlearnbench.models import train_model

ROOT = Path(__file__).parents[1]
PY = sys.executable

RAW = {
    "name": "qa_runner", "base_seed": 3650, "replicates": 2, "save_checkpoints": True,
    "bootstrap_samples": 200,
    "data": {"name": "digits", "test_size": 0.2, "audit_size": 0.2, "forget_fraction": 0.1},
    "model": {"kind": "mlp", "preprocessing": "constant", "input_scale": 16.0,
              "params": {"hidden_layer_sizes": [8], "max_iter": 25}},
    "unlearning": {"finetune_epochs": [1], "duplicate_factor": 2, "methods": [
        {"name": "neggrad_plus", "function": "neggrad_plus", "params": {"epochs": 1}},
        {"name": "scrub", "function": "scrub", "params": {"epochs": 1, "max_epochs": 1}},
        {"name": "gradient_ascent", "function": "gradient_ascent", "params": {"epochs": 1}},
    ]},
    "audit": {"protocol": "m3_holm_two_family_v1", "n_permutations": 99,
              "reference_calibrated_family": True},
}
METHODS = ("neggrad_plus", "scrub", "gradient_ascent")


def _rows(run):
    return [json.loads(x) for x in (Path(run) / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if "seconds" not in k}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _params(model):
    clf = model.named_steps["clf"]
    return [a.copy() for a in clf.coefs_ + clf.intercepts_]


# ---------------------------------------------------------------- spied run
@pytest.fixture(scope="module")
def spied_run(tmp_path_factory):
    """Real run whose unlearning methods are wrapped by a spy that records what they receive."""
    calls = []
    with pytest.MonkeyPatch.context() as mp:
        for name in METHODS:
            real = getattr(gradient_unlearning, name)

            def spy(original, X, y, retain_idx, forget_idx, seed, _real=real, _name=name, **kw):
                before = _params(original)
                out = _real(original, X, y, retain_idx, forget_idx, seed, **kw)
                after = _params(original)
                calls.append({"fn": _name, "retain": np.array(retain_idx), "forget": np.array(forget_idx),
                              "n_X": len(X), "original_unchanged":
                              all(np.array_equal(a, b) for a, b in zip(before, after))})
                return out

            mp.setattr(gradient_unlearning, name, spy)
        run = run_controlled(controlled_config_from_dict(RAW),
                             tmp_path_factory.mktemp("qa") / "run", single_thread=True)
    return run, calls


def test_methods_never_receive_test_or_audit_indices(spied_run):
    run, calls = spied_run
    assert len(calls) == len(METHODS) * RAW["replicates"]
    for i, c in enumerate(calls):
        s = load_splits(run / "replicates" / f"r{i // len(METHODS):03d}" / "splits.npz")
        forbidden = np.concatenate([s.test, s.audit_cal, s.audit_eval])
        np.testing.assert_array_equal(c["retain"], s.retain)
        np.testing.assert_array_equal(c["forget"], s.forget)
        assert not np.intersect1d(np.concatenate([c["retain"], c["forget"]]), forbidden).size


def test_methods_do_not_mutate_original(spied_run):
    _, calls = spied_run
    assert all(c["original_unchanged"] for c in calls)


def test_all_conditions_ok_and_rc_family_present(spied_run):
    run, _ = spied_run
    rows = _rows(run)
    assert {r["status"] for r in rows} == {"ok"}
    for r in rows:
        assert ("rc_verdict" in r) == (r["condition"] != "reference_b")
        for k in ("family_p_under", "family_p_over"):
            assert all(0 < p <= 1 for p in r[k].values())


@pytest.mark.parametrize("fn", METHODS)
def test_real_methods_read_only_retain_and_forget_rows(fn):
    """Poison every test/audit row with NaN and a wrong label: output must be unchanged."""
    X, y = load_dataset("digits")
    from unlearnbench.config import DataConfig

    s = make_splits(y, DataConfig(test_size=0.2, audit_size=0.2, forget_fraction=0.1), 3655)
    cfg = ModelConfig(kind="mlp", preprocessing="constant", input_scale=16.0,
                      params={"hidden_layer_sizes": [8], "max_iter": 20})
    orig, _ = train_model(cfg, X, y, s.train, 3655)
    kw = {"epochs": 1, "max_epochs": 1} if fn == "scrub" else {"epochs": 1}
    f = getattr(gradient_unlearning, fn)
    clean, _ = f(orig, X, y, s.retain, s.forget, 3655, **kw)
    forbidden = np.concatenate([s.test, s.audit_cal, s.audit_eval])
    Xp, yp = X.copy(), y.copy()
    Xp[forbidden] = np.nan
    yp[forbidden] = (yp[forbidden] + 1) % 10
    poisoned, _ = f(orig, Xp, yp, s.retain, s.forget, 3655, **kw)
    for a, b in zip(_params(clean), _params(poisoned)):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- leakage under python -O
LEAK_SCRIPT = textwrap.dedent("""
    import json, sys, tempfile
    from pathlib import Path
    import numpy as np
    from unlearnbench import controlled as c
    from unlearnbench.data import load_dataset
    raw, case = json.loads(sys.argv[1]), sys.argv[2]
    cfg = c.controlled_config_from_dict(raw)
    X, y = load_dataset("digits")
    real = c.make_splits
    def bad(y_, d, seed):
        s = real(y_, d, seed)
        extra = {"test": s.test[:2], "audit": s.audit_eval[:2], "forget": s.forget[:2]}[case]
        train = np.union1d(s.train, extra) if case != "forget" else s.train
        retain = np.union1d(s.retain, extra)
        return type(s)(train=train, test=s.test, forget=s.forget, retain=retain,
                       audit_cal=s.audit_cal, audit_eval=s.audit_eval)
    c.make_splits = bad
    try:
        c.run_replicate(cfg, X, y, np.unique(y), 0, c.replicate_seeds(cfg.base_seed, 1)[0],
                        Path(tempfile.mkdtemp()))
        print("NO_ERROR")
    except c.LeakageError as e:
        print("LEAKAGE_ERROR", sys.flags.optimize, e)
""")


@pytest.mark.parametrize("case", ["test", "audit", "forget"])
def test_leakage_error_raised_under_python_O(case):
    raw = {**RAW, "replicates": 1, "save_checkpoints": False,
           "unlearning": {"finetune_epochs": [1]}, "audit": {}}
    out = subprocess.run([PY, "-O", "-c", LEAK_SCRIPT, json.dumps(raw), case],
                         capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("LEAKAGE_ERROR 1"), out.stdout + out.stderr


def test_leakage_error_is_not_an_assertion():
    assert issubclass(controlled.LeakageError, RuntimeError)
    assert not issubclass(controlled.LeakageError, AssertionError)


# ---------------------------------------------------------------- failure recovery
@pytest.fixture(scope="module")
def partial_failure_run(tmp_path_factory):
    raw = {**RAW, "replicates": 3, "save_checkpoints": False}
    cfg = controlled_config_from_dict(raw)
    bad_seed = controlled.replicate_seeds(cfg.base_seed, 3)[1]["unlearn"]
    real = gradient_unlearning.scrub

    def flaky(original, X, y, retain_idx, forget_idx, seed, **kw):
        if seed == bad_seed:
            raise FloatingPointError("QA injected failure inside scrub")
        return real(original, X, y, retain_idx, forget_idx, seed, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gradient_unlearning, "scrub", flaky)
        run = run_controlled(cfg, tmp_path_factory.mktemp("fail") / "run", single_thread=True)
    return run


def test_method_failure_recorded_and_run_continues(partial_failure_run):
    rows = _rows(partial_failure_run)
    failed = [r for r in rows if r["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["replicate"] == 1
    assert "QA injected failure inside scrub" in failed[0]["error"]
    assert "scrub" in failed[0]["traceback"]
    assert {r["replicate"] for r in rows if r["status"] == "ok"} == {0, 2}
    m = json.loads((partial_failure_run / "manifest.json").read_text(encoding="utf-8"))
    assert [e["status"] for e in m["replicates"]] == ["ok", "failed", "ok"]


def test_summary_with_partial_failure(partial_failure_run):
    s = json.loads((partial_failure_run / "summary.json").read_text(encoding="utf-8"))
    assert s["failed_replicates"] == [1] and s["n_replicates_ok"] == 2
    for c, e in s["per_condition"].items():
        assert e["family"]["any_non_none"]["n"] == 2, c
        assert e["test_accuracy"]["n"] == 2


@pytest.mark.parametrize("figures", [False, True])
def test_report_on_run_with_failures(partial_failure_run, figures, tmp_path):
    if figures:
        pytest.importorskip("matplotlib")
    from unlearnbench.report import build_report

    run = tmp_path / "copy"
    shutil.copytree(partial_failure_run, run)
    text = build_report(run, figures=figures).read_text(encoding="utf-8")
    assert "failed: [1]" in text and "Replicates OK: **2**" in text


@pytest.fixture(scope="module")
def all_failed_run(tmp_path_factory):
    """Every replicate fails (invalid method hyperparameter), with 2 worker processes."""
    raw = {**RAW, "save_checkpoints": False, "unlearning": {
        "finetune_epochs": [1], "methods": [{"name": "ng", "function": "neggrad_plus",
                                             "params": {"lr": -1.0}}]}}
    return run_controlled(controlled_config_from_dict(raw),
                          tmp_path_factory.mktemp("allfail") / "run", workers=2)


def test_all_failed_parallel_run_still_writes_summary(all_failed_run):
    rows = _rows(all_failed_run)
    assert len(rows) == 2 and all(r["status"] == "failed" for r in rows)
    assert all("lr must be > 0" in r["error"] for r in rows)
    s = json.loads((all_failed_run / "summary.json").read_text(encoding="utf-8"))
    assert s["n_replicates_ok"] == 0 and s["failed_replicates"] == [0, 1]


def test_report_on_all_failed_run_raises_value_error(all_failed_run):
    from unlearnbench.report import build_report

    with pytest.raises(ValueError):
        build_report(all_failed_run, figures=False)


def test_all_failed_summary_keeps_protocol(all_failed_run):
    s = json.loads((all_failed_run / "summary.json").read_text(encoding="utf-8"))
    assert s.get("protocol") == "m3_holm_two_family_v1"


# ---------------------------------------------------------------- checkpoints
def test_runner_checkpoints_verify_and_reproduce_metrics(spied_run):
    run, _ = spied_run
    X, y = load_dataset("digits")
    labels = np.unique(y)
    for r in _rows(run):
        rep = run / "replicates" / f"r{r['replicate']:03d}"
        cond = "original" if r["condition"] == "unchanged_control" else r["condition"]
        model, meta = load_checkpoint(rep / f"{cond}.joblib", expected_sha256=r["checkpoint_sha256"])
        assert meta["sha256"] == r["checkpoint_sha256"] and meta["replicate"] == r["replicate"]
        s = load_splits(rep / "splits.npz")
        p = aligned_proba(model, X, labels)
        acc = float(np.mean(labels[np.argmax(p[s.forget], axis=1)] == y[s.forget]))
        assert acc == pytest.approx(r["forget_accuracy"], abs=1e-12)


def test_tampered_runner_checkpoint_detected(spied_run, tmp_path):
    run, _ = spied_run
    row = next(r for r in _rows(run) if r["condition"] == "neggrad_plus")
    src = run / "replicates" / "r000" / "neggrad_plus.joblib"
    dst = tmp_path / "neggrad_plus.joblib"
    shutil.copy(src, dst)
    shutil.copy(src.with_suffix(".json"), dst.with_suffix(".json"))
    data = bytearray(dst.read_bytes())
    data[len(data) // 2] ^= 0xFF
    dst.write_bytes(bytes(data))
    with pytest.raises(ChecksumError):
        load_checkpoint(dst)
    # attacker also rewrites the sidecar: the manifest/results hash still catches it
    from unlearnbench.checkpoint import file_sha256

    meta = json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))
    meta["sha256"] = file_sha256(dst)
    dst.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ChecksumError):
        load_checkpoint(dst, expected_sha256=row["checkpoint_sha256"])


# ---------------------------------------------------------------- reproducibility via the CLI
@pytest.fixture(scope="module")
def cli_runs(tmp_path_factory):
    import yaml

    base = tmp_path_factory.mktemp("cli")
    cfg_path = base / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump({**RAW, "base_seed": 3660, "name": "qa_cli"}), encoding="utf-8")
    out = {}
    for name, extra in (("serial", []), ("st", ["--single-thread"]), ("st_again", ["--single-thread"]),
                        ("w2", ["--workers", "2"])):
        p = subprocess.run([PY, "-m", "unlearnbench.controlled", "--config", str(cfg_path),
                            "--run-dir", str(base / name), *extra],
                           capture_output=True, text=True, timeout=600, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        out[name] = base / name
    return out


def test_single_thread_rerun_identical(cli_runs):
    a, b = cli_runs["st"], cli_runs["st_again"]
    assert _strip(_rows(a)) == _strip(_rows(b))
    sa = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((b / "summary.json").read_text(encoding="utf-8"))
    assert _strip(sa) == _strip(sb)


def test_workers2_identical_to_single_thread(cli_runs):
    a, b = cli_runs["st"], cli_runs["w2"]
    assert _strip(_rows(a)) == _strip(_rows(b))
    sa = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((b / "summary.json").read_text(encoding="utf-8"))
    assert _strip(sa) == _strip(sb)
    mb = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
    assert mb["execution"] == {"workers": 2, "blas_threads_limited_to_1": True,
                                 "keep_awake_requested": os.name == "nt"}


def test_unlimited_serial_matches_within_rounding(cli_runs):
    """Plain serial (BLAS threads unlimited) is NOT guaranteed bit-identical (documented);
    it must agree to floating-point rounding, and every checkpoint and verdict must match."""
    a, b = _strip(_rows(cli_runs["serial"])), _strip(_rows(cli_runs["st"]))

    def close(x, y):
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
        if isinstance(x, list):
            return len(x) == len(y) and all(close(u, v) for u, v in zip(x, y))
        if isinstance(x, float) and isinstance(y, float):
            return x == pytest.approx(y, rel=1e-9, abs=1e-12)
        return x == y

    assert close(a, b)
    for x, z in zip(a, b):
        assert x.get("checkpoint_sha256") == z.get("checkpoint_sha256")
        assert x["family_verdict"] == z["family_verdict"]


def test_checkpoints_identical_across_execution_modes(cli_runs):
    ref = sorted((p.name, p.read_bytes()) for p in (cli_runs["st"] / "replicates").rglob("*.joblib"))
    for mode in ("serial", "w2", "st_again"):
        other = sorted((p.name, p.read_bytes()) for p in (cli_runs[mode] / "replicates").rglob("*.joblib"))
        assert [n for n, _ in ref] == [n for n, _ in other]
        assert all(x == y for (_, x), (_, y) in zip(ref, other)), mode


def test_report_cli(cli_runs, tmp_path):
    run = tmp_path / "r"
    shutil.copytree(cli_runs["st"], run)
    p = subprocess.run([PY, "-m", "unlearnbench.report", "--run-dir", str(run), "--no-figures"],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    assert (run / "report" / "report.md").exists()
