# Architecture: milestone 3 (unlearning auditor)

This extends `docs/ARCHITECTURE.md` (milestone 1), which still describes `train` and `evaluate`.

## Modules

```
src/unlearnbench/
├── config.py              typed configs (+ audit split, constant preprocessing, weighted forget)
├── data.py                deterministic splits: train/test/forget/retain/audit_cal/audit_eval
├── models.py              Pipeline(ConstantScaler | StandardScaler, MLP | LogisticRegression)
├── checkpoint.py          joblib + SHA-256 sidecar
├── metrics.py             accuracy, macro-F1, log-loss, confusion, agreement, TV distance
├── unlearning.py          unchanged_control, finetune (retain-only warm start)
├── mlp_numpy.py           exact NumPy forward/backward for the sklearn MLP (verified vs sklearn)
├── gradient_unlearning.py NegGrad+, gradient ascent (diagnostic), SCRUB
├── audit.py               legacy: loss score, threshold attack, MW, AUC, Wilson, bootstrap
├── audit_family.py        M3 confirmatory family: stratified permutation T1–T3, Holm, verdicts
├── controlled.py          replicate runner: conditions, audits, summaries, parallel workers
├── report.py              report.md + figures for a controlled run
├── runlog.py              environment capture, code hash, JSON I/O
├── train.py / evaluate.py milestone-1 CLIs (unchanged behaviour)
```

## One replicate (`controlled.run_replicate`)

```
                    digits (1797)
                         │  make_splits(split_seed)      class-stratified except the forget draw
     ┌───────────────┬───┴──────────┬────────────────┐
  audit_cal(180)  audit_eval(180)  test(360)        train(1077)
  (thresholds)    (non-members)    (utility only)    ├── forget (n_F)
                                                     └── retain
 Models (all from the same split):
   original        = fit(train)                 forget influence: present
   reference_a/b   = fit(retain), two seeds     forget influence: absent
   unchanged_ctrl  = copy(original)             present (control)
   finetune_k      = original + k epochs on retain      unknown
   neggrad_plus, scrub, gradient_ascent = f(original, retain, forget)   unknown
   dup3_stress     = fit(retain + 3×forget)     present, amplified
 For each model:
   utility metrics on retain / forget / test
   per-sample loss ℓ
   legacy audit (MW, threshold attack, AUC)
   PRIMARY family: audit_family.audit(ℓ_F, ℓ_E, ℓ_C, classes)
        → p-values for T1–T3 in both directions, Holm → verdict
   SECONDARY family: the same on d = ℓ − ℓ_reference_b
        (auditor holds an independent retrain)
```

Leakage guards are explicit errors (`LeakageError`):
- no model trains on test or audit samples;
- reference models never train on forget samples.

Unlearning methods receive only retain and forget indices.

## Experiment level (`run_controlled` → `summarize` → `report`)

```
config.yaml ──► replicate_seeds(base_seed)
                  │
                  ├─► R replicates (ProcessPool; BLAS = 1 thread; ordered results)
                  │
                  ▼
results.jsonl (one row per replicate × condition)
                  │
                  ▼
summary.json
  ├─ verdict rates per condition: Wilson + Clopper–Pearson intervals
  ├─ validity check: CP upper bound of reference_a false-verdict rate < 0.10
  ├─ utility means: Student-t intervals
  └─ paired differences vs reference_a
                  │
                  ▼
report/report.md + verdicts.png, tradeoff.png, null_pvalues.png
```

## Reproducibility contract

- **Recorded:** the config SHA-256, the code SHA-256 over `src/unlearnbench/*.py` (line-ending-insensitive), the environment, and every seed, including per-condition permutation seeds.
- **Identical numbers:** `--workers > 1` and `--single-thread` produce identical numbers (tested). A default serial run uses multi-threaded BLAS and may differ in the last bits.
- **Hashes:** milestone-1 and milestone-2 config hashes are pinned by tests. New config fields are left out of hashes while they are at their defaults.
