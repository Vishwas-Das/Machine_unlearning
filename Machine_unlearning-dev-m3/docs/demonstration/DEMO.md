# Demonstration: auditing machine unlearning from a clean setup

This walkthrough takes about 10 minutes on a laptop CPU. It installs the workbench, unlearns a random 10% of the digits training set with four methods, audits every resulting model with the M3 protocol, and builds the report.

> **The demo is not evidence.** It uses 3 replicates and B = 999 permutations, with base seed 5000 (demo range, DECISION_LOG D11). Expect its numbers to differ from the confirmatory results; three replicates cannot estimate a rate. For the evidence, see `docs/experiments/M3_CONFIRMATORY_RESULTS.md`.

## 1. Set up (clean checkout)

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Windows (Git Bash):    source .venv/Scripts/activate
# Linux/macOS:           source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e ".[test]"
```

- **Platform:** tested on Windows 11 with Python 3.12.10. CPU only.
- **Downloads:** none beyond pip packages; the digits dataset ships with scikit-learn.

## 2. Check the installation (about 1 minute)

```bash
python -m pytest tests/test_audit_family.py tests/test_m3_safeguards.py
```

These tests cover:
- the audit family against the frozen reference implementation;
- the utility gate;
- the reserved-seed and freeze guard.

The full suite (`python -m pytest`, about 400 tests) takes 10–60 minutes, depending on the machine.

## 3. Run the controlled experiment (about 5 minutes with 4 workers)

```bash
python -m unlearnbench.controlled --config configs/demo/demo_small.yaml --run-dir runs/demo --workers 4
```

Each replicate:
1. Draws a fresh split: train, then forget ⊂ train and retain = train − forget, plus audit-calibration, audit-evaluation and test sets.
2. Trains and audits these conditions:

| Condition | What it is | What the audit should say |
|---|---|---|
| `original` | trained on all of train, forget set included | residual membership (if the audit has power) |
| `reference_a`, `reference_b` | retrained from scratch on retain only (ground truth "forgotten") | no evidence (a verdict here is a false alarm) |
| `unchanged_control` | the original, relabelled as "unlearned" | same as `original` |
| `finetune_k1/5/20` | original fine-tuned on retain for 1/5/20 epochs | method under test |
| `neggrad_plus`, `scrub` | gradient-based unlearning (frozen defaults) | method under test |
| `gradient_ascent` | ascent on the forget loss (diagnostic) | usually FAILED_UTILITY |
| `dup3_stress` | forget set duplicated 3× in training | strong residual membership |

`runs/demo` must not exist yet: runs are never overwritten. Pass `--run-dir runs/demo2` to repeat.

## 4. Build the report

```bash
python -m unlearnbench.report --run-dir runs/demo
```

Open `runs/demo/report/report.md`. It contains:
- **A validity check:** how often the reference models, which truly forgot, received a verdict.
- **Outcome table:** per condition, the final audit outcome counts:
  - `RESIDUAL_MEMBERSHIP_DETECTED`: forget samples still look like training members (under-forgetting).
  - `OVER_FORGETTING_DETECTED`: forget samples look *worse* than non-members (a forget-specific anomaly; this can itself leak membership).
  - `DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS`
  - `NO_EVIDENCE_OF_DIFFERENCE`: not a certificate (see `docs/limitations/LIMITATIONS.md` §1).
  - `FAILED_UTILITY`: the model diverged or lost more than 2 pp of test or retain accuracy. This overrides the verdict, because a broken model can "pass" a membership audit.
- **Utility table:** retain, test and forget accuracy, macro-F1, forget loss, distance to the reference, and wall and CPU fit time.
- **Figures:**
  - `verdicts.png`: outcome rates with Wilson intervals;
  - `tradeoff.png`: forgetting against utility;
  - `null_pvalues.png`: p-values on the reference models, which should be roughly uniform.
- **Reference-calibrated (RC) family:** a secondary analysis that needs an auditor-trained reference model.

## 5. What to look for

- **dup3_stress and original** should get RESIDUAL verdicts in most replicates.
- **The references** should mostly get NONE.
- **gradient_ascent** is usually FAILED_UTILITY. Its verdict is often NONE, which is exactly why the utility gate exists.
- **Variation between replicates is large.** That is why the confirmatory study uses 300.

## 6. Raw outputs

| File | Contents |
|---|---|
| `runs/demo/results.jsonl` | one row per (replicate, condition): every metric, p-values, Holm decisions, gate, diagnostics |
| `runs/demo/summary.json` | per-condition rates with Wilson and Clopper–Pearson intervals, means with t-intervals, family validity |
| `runs/demo/manifest.json` | config and code hashes, environment, dataset hash, split hashes per replicate, CPU and wall times |

## 7. The confirmatory runs (for reference; do not repeat casually)

```bash
python -m unlearnbench.controlled --config configs/m3/confirmatory/c1_main.yaml \
    --run-dir runs/m3_confirmatory/c1_main --workers 6 --confirmatory
python -m unlearnbench.confirmatory_analysis --runs-root runs/m3_confirmatory \
    --out docs/experiments/M3_CONFIRMATORY_RESULTS.json
```

The runner refuses base seeds 0, 1 and 2 unless `--confirmatory` is given and the config and protocol hashes match `docs/methodology/statistics/PROTOCOL_FREEZE.json`.
