"""M3 closure driver (DECISION_LOG D12). Runs the four frozen confirmatory configs in order,
checks the package hash against the freeze record before and after every run, checks every
manifest, and runs the pre-specified c1 reproducibility check before continuing.
Stops (exit 1) on the first problem; never deletes or overwrites anything."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"v:\PROJECTS\Projects_5th_sem\AIML_PROJECT")
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
OUT = ROOT / "runs" / "m3_confirmatory_rerun"
INTERRUPTED = ROOT / "runs" / "m3_confirmatory" / "c1_main" / "results.jsonl"
FREEZE = json.loads((ROOT / "docs/methodology/statistics/PROTOCOL_FREEZE.json").read_text(encoding="utf-8"))
FROZEN_CODE = FREEZE["code_sha256"]
EXPS = [("c1_main", 300), ("c2_forget20", 300), ("c3_weighted_strat", 300), ("c3_weighted_unstrat", 300)]
TIMING = {"info_fit_seconds", "info_fit_cpu_seconds", "info_runtime_seconds"}

sys.path.insert(0, str(ROOT / "src"))


def code_hash() -> str:
    # fresh interpreter, so nothing cached in this process can mask a change on disk
    return subprocess.check_output([PY, "-c", "from unlearnbench.runlog import code_sha256; print(code_sha256())"],
                                   cwd=ROOT, text=True).strip()


def say(msg):
    print(f"[m3_close] {msg}", flush=True)


def fail(msg):
    say("STOP: " + msg)
    sys.exit(1)


def strip(row):
    return {k: v for k, v in row.items() if k not in TIMING}


say(f"frozen code_sha256 = {FROZEN_CODE}")
OUT.mkdir(parents=True, exist_ok=True)
for exp, R in EXPS:
    run_dir = OUT / exp
    if run_dir.exists():
        fail(f"{run_dir} already exists; refusing to overwrite")
    h = code_hash()
    say(f"{exp}: code hash BEFORE = {h} match={h == FROZEN_CODE}")
    if h != FROZEN_CODE:
        fail("code hash differs from freeze before run")
    cmd = [PY, "-m", "unlearnbench.controlled", "--config", f"configs/m3/confirmatory/{exp}.yaml",
           "--run-dir", str(run_dir), "--workers", "6", "--confirmatory"]
    say(f"{exp}: running {' '.join(cmd)}")
    with open(OUT / f"{exp}.log", "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    h = code_hash()
    say(f"{exp}: exit={rc}; code hash AFTER = {h} match={h == FROZEN_CODE}")
    if rc != 0:
        fail(f"{exp} runner exited with {rc}; outputs preserved in {run_dir}")
    if h != FROZEN_CODE:
        fail("code hash differs from freeze after run")
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    statuses = [e["status"] for e in man["replicates"]]
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    reps = sorted({r["replicate"] for r in rows})
    say(f"{exp}: manifest code_sha256 match={man['code_sha256'] == FROZEN_CODE}; "
        f"freeze recorded={man['confirmatory_freeze'] is not None}; replicates={len(statuses)} "
        f"ok={statuses.count('ok')}; rows={len(rows)}; distinct replicates={len(reps)}")
    if man["code_sha256"] != FROZEN_CODE or man["confirmatory_freeze"] is None:
        fail("manifest provenance check failed")
    if statuses.count("ok") != R or reps != list(range(R)):
        fail(f"{exp}: expected {R} ok replicates 0..{R - 1}")
    keys = [(r["replicate"], r["condition"]) for r in rows]
    if len(keys) != len(set(keys)):
        fail(f"{exp}: duplicate (replicate, condition) records")
    if exp == "c1_main":
        old = [json.loads(x) for x in INTERRUPTED.read_text(encoding="utf-8").splitlines()]
        new = {(r["replicate"], r["condition"]): strip(r) for r in rows}
        diffs = []
        for o in old:
            k = (o["replicate"], o["condition"])
            if k not in new:
                diffs.append((k, "missing in rerun"))
            elif strip(o) != new[k]:
                fields = sorted(f for f in set(strip(o)) | set(new[k]) if strip(o).get(f) != new[k].get(f))
                diffs.append((k, fields))
        say(f"c1 reproducibility check: {len(old)} interrupted rows compared; {len(diffs)} differ")
        if diffs:
            for d in diffs[:20]:
                say(f"  diff {d}")
            fail("c1 rerun does not reproduce the interrupted replicates")
say("all four confirmatory runs completed and passed the checks")
