# QA report: milestone 3 (branch `dev/m3`), 2026-11-04

Role: QA and reliability engineer. I wrote new test files only (`tests/test_qa_*.py`) and changed no existing file. Every real-model run used base seeds 3600–3699; the reserved seeds 0, 1 and 2 were not used.

## Summary

| Item | Result |
|---|---|
| Existing suite before QA | 195 passed |
| New QA tests | 6 files: 169 passing + 20 strict-xfail cases covering 10 findings (QA-1 … QA-10) |
| Full suite after QA | **364 passed, 20 xfailed** (215 s, cold) |
| Milestone-1 CLI (`train` / `evaluate` on both `configs/digits_*.yaml`) | Reproduces the stored `runs/example_*` metrics **exactly** (all four metric blocks) |
| Milestone-2 controlled CLI (legacy protocol) | OK |
| `tests/test_backward_compat.py` pins | Hold |
| Config hashes (all 13 YAML files) | Unchanged. They match every stored run manifest (pilot_a/b, pilot_regression_m3, e1–e3) and the baseline-inventory file hashes |
| `--single-thread` vs `--workers 2` vs rerun | Bit-identical rows, summaries and checkpoint bytes |
| Plain serial (BLAS threads not limited) | Identical checkpoints and verdicts; one float differs by 1 ulp (expected, see R-1) |
| `assert` used for runtime checks in `src/` | **None** (AST scan) |
| Undeclared direct dependencies | `joblib` and `threadpoolctl` (QA-10) |

## Commands

```
.venv/Scripts/python -m pytest -q                                   # full suite
.venv/Scripts/python -m pytest -q tests/test_qa_*.py -rx            # QA tests + xfail reasons
python -m unlearnbench.train    --config configs/<cfg>.yaml --run-dir <scratch>/m1_<cfg>
python -m unlearnbench.evaluate --run-dir <scratch>/m1_<cfg>        # compared with runs/example_<cfg>/metrics.json
python -m unlearnbench.controlled --config <tiny.yaml> --run-dir <d> [--single-thread | --workers 2]
python -m unlearnbench.report --run-dir <d> --no-figures
```

I ran the manual M1 commands with the shipped configs (split_seed 0, model_seeds 0–4). Those are milestone-1 seeds, not controlled base seeds, so they don't touch the reserved confirmatory seed space. The pytest versions use seeds 3670/3671.

## What was tested (by file)

- **`tests/test_qa_audit_family.py`**:
  - Edge cases: n_F = 1; all losses tied (every p = 1, no verdict); a class present only in F (held fixed by the stratified permutation); a class present only in E (no effect on the exact tail test); extreme magnitudes (1e±300); n_perm ∈ {1, 9, 99} (lattice k/(B+1), minimum 1/(B+1)).
  - p-values lie in (0, 1] over 15 random designs, stratified and unstratified.
  - Determinism with the runner's list-seed form.
  - The two exact p-values satisfy p_under + p_over ≥ 1.
  - The exact stratified tail test agrees with 19,999 permutations for 2, 4 and 6 strata (within 3 SE).
  - The unstratified permutation MW agrees with scipy's exact MW.
  - String and non-contiguous strata are handled.
  - Holm with ties matches a brute-force reference on 200 tie-heavy vectors and is permutation-equivariant.
- **`tests/test_qa_data_splits.py`**:
  - Disjointness, coverage, forget ⊆ train and size checks for 4 seeds × 3 audit sizes × {random, weighted}.
  - Determinism.
  - Audit and test splits do not move when the forget mode or fraction changes.
  - npz round-trip.
  - Zero-weight classes are never forgotten; a single non-zero class works; a too-small eligible pool is rejected.
  - Heavy classes are over-represented.
  - Invalid weight vectors are rejected.
- **`tests/test_qa_config.py`**:
  - Every new field rejects bad values: protocol, n_permutations (98, 0, −1, 99.0, True, "999"), reference_calibrated_family without m3, malformed method specs, and weighted-data combinations.
  - Explicit default values leave the hash unchanged, and each new field changes the hash.
  - All 13 config hashes are pinned and cross-checked against stored manifests.
- **`tests/test_qa_runner.py`**:
  - A real 2-replicate M3 run (three gradient methods plus the reference-calibrated (RC) family) with a spy around each method. Methods receive exactly retain/forget, never test/audit, and never mutate `original`.
  - Each real method gives bit-identical parameters when every test/audit row of X is NaN and has a wrong label, so they read no other rows.
  - `LeakageError` is raised under `python -O` (subprocess with `sys.flags.optimize == 1`) for test→train, audit→train and forget→reference leaks. It is not an `AssertionError`.
  - An exception injected inside `scrub` on replicate 1 of 3 is recorded with its traceback and the run continues. The manifest reads ok/failed/ok, the summary uses n = 2, and `report.py` builds with and without figures.
  - An all-failed run with `--workers 2` still writes `summary.json`.
  - Every runner checkpoint loads against the results-row hash and reproduces `forget_accuracy`. A byte flip is detected; so is a byte flip plus a rewritten sidecar (caught by the results/manifest hash).
  - CLI reproducibility tests (see the summary table) and the report CLI.
- **`tests/test_qa_cli_regression.py`**:
  - M1 `train` + `evaluate` CLI twice per config, giving identical metrics.
  - M2 legacy controlled CLI.
  - An existing `--run-dir` is refused.
- **`tests/test_qa_static.py`**:
  - Imports compared with `pyproject.toml` and the lock file.
  - Installed versions equal the lock.
  - The lock satisfies the pyproject lower bounds.
  - matplotlib is optional and imported lazily.
  - No `assert` or `__debug__` in `src/`.

## Findings

Severity: **High** means confirmatory results could be wrong, **Medium** means wasted runs or a silent misconfiguration is plausible, **Low** means robustness or hygiene.

| ID | Sev. | Finding | Location | Strict-xfail test(s) |
|---|---|---|---|---|
| QA-9 | **Medium** (methodology) | `configs/controlled/digits_mlp.yaml` (M2 full run, 50 replicates) uses `base_seed: 0`, the reserved confirmatory seed. `replicate_seeds` depends only on base_seed and is prefix-stable, so running this config would reproduce exactly the splits and model seeds of c1_main replicates 0–49. No such run exists on disk today. | `configs/controlled/digits_mlp.yaml:8`, `controlled.py:245` | `test_qa_config.py::test_confirmatory_configs_use_reserved_seed_range_only` |
| QA-2 | **Medium** | `unlearning.methods[].function` is only checked for identifier syntax. Unknown names (`does_not_exist`) and non-method callables imported into `gradient_unlearning` (`Pipeline`, `index_hash`) are accepted. Unknown or positional-clashing `params` (`no_such_param`, `retain_idx`) are also accepted. The error appears per replicate after the expensive training, so every replicate is recorded as failed. | `controlled.py:130-142` (validate), `controlled.py:324` (resolved at run time) | `test_qa_config.py::test_method_function_and_params_validated[*]` (5 cases) |
| QA-1 | **Medium** | `audit.stratify_by_class` and `audit.reference_calibrated_family` accept any truthy or falsy value. The quoted string `"false"` *enables* the RC family; `None` or `0` silently disables stratification. | `controlled.py:143-148` | `test_qa_config.py::test_audit_flags_must_be_bool[*]` (4 cases) |
| QA-3 | **Medium** | `bootstrap_samples` and `save_checkpoints` are not validated. `bootstrap_samples: 0` passes validation, all replicates run, then `summarize()` crashes (`IndexError` in `bootstrap_mean_ci`), so neither `summary.json` nor `manifest.json` is written. | `controlled.py:112-152`; crash at `audit.py:110-111` | `test_qa_config.py::test_top_level_runner_fields_validated[*]` (3 cases) |
| QA-4 | Low | NaN or inf in `data.forget_class_weights` passes `DataConfig.validate()` (`v < 0` and `sum(w) <= 0` are False for NaN; inf has a positive sum). It fails later in `make_splits` (`Probabilities contain NaN`), inside every replicate. | `config.py:66-71` | `test_qa_data_splits.py::test_non_finite_weights_rejected_by_validate[nan/inf]` |
| QA-5 | Low | A weight vector longer than the label set (12 weights for 10 digits) is accepted silently. A typo or off-by-one goes unnoticed. | `data.py:137` (`len(w) <= y.max()` checks short vectors only) | `test_qa_data_splits.py::test_too_long_weight_vector_rejected` |
| QA-8 | Low | `summarize()` with zero OK replicates omits `protocol`, `alpha` and `family_validation`. `report.py` then says "report requires … m3 protocol" instead of "no replicate succeeded". | `controlled.py:440-447`; `report.py:157-158` | `test_qa_runner.py::test_all_failed_summary_keeps_protocol` |
| QA-6 | Low | The exact tail p-value can underflow to exactly 0.0 when the observed configuration has probability below about 1e-308 (for example 600 vs 600, all F flagged). This breaks the (0, 1] contract; it is unreachable at protocol sizes (n_F about 108) and does not change any verdict. | `audit_family.py:102-103` | `test_qa_audit_family.py::test_exact_tail_pvalue_never_zero` |
| QA-7 | Low | `audit_family.audit(n_perm=0)` returns p = 1 and `NO_EVIDENCE_OF_DIFFERENCE` silently. The runner prevents this (n_permutations ≥ 99), but the public function does not. | `audit_family.py:176-200` | `test_qa_audit_family.py::test_audit_rejects_zero_permutations` |
| QA-10 | Low | `joblib` (`checkpoint.py:17`) and `threadpoolctl` (`controlled.py:589,648`, `runlog.py:48`) are imported directly but not declared in `pyproject.toml`; they arrive only through scikit-learn. `--workers` and `--single-thread` depend on threadpoolctl. | `pyproject.toml` | `test_qa_static.py::test_direct_imports_declared_in_pyproject` |

### Suggested fixes

- **QA-9**:
  - Change `configs/controlled/digits_mlp.yaml` to a non-reserved base seed (for example 4000). It has never been run, so no stored result's hash is affected; update the pin in `test_qa_config.py` and log the change in DECISION_LOG.
  - Optionally, `run_controlled` could refuse base_seed ∈ {0, 1, 2} unless the config lives under `configs/m3/confirmatory/` *and* an explicit `--confirmatory` flag is given.
- **QA-2**:
  - In `ControlledConfig.validate`, require `function in {"neggrad_plus", "gradient_ascent", "scrub"}`, or a `METHODS` registry exported by `gradient_unlearning`.
  - Check params with `inspect.signature(fn).bind(None, None, None, None, None, 0, **params)` and reject keys starting with `_`. This needs a lazy import of `gradient_unlearning` inside validate.
- **QA-1**: `if not isinstance(self.audit.stratify_by_class, bool) or not isinstance(self.audit.reference_calibrated_family, bool): raise ValueError(...)`.
- **QA-3**: require `_is_int(self.bootstrap_samples) and self.bootstrap_samples >= 1` (a sensible floor is 100) and `isinstance(self.save_checkpoints, bool)`. Separately, make `run_controlled` write `manifest.json` before `summarize()`, or in a `finally`, so a summary crash cannot lose provenance.
- **QA-4**: add `math.isfinite(v)` to the per-weight check in `config.py:68`.
- **QA-5**: in `data.py:137`, also reject `len(w) > int(y.max()) + 1`, or require `len(w) == len(np.unique(y))`.
- **QA-8**: in the zero-replicate branch of `summarize`, also return `"protocol": cfg.audit.protocol, "alpha": cfg.audit.alpha, "family_validation": None`. In `build_report`, check `n_replicates_ok == 0` first and raise a clear message.
- **QA-6**:
  - Compute the convolution in log space, or floor the result with `max(p, np.nextafter(0, 1))`.
  - Simplest and verdict-preserving: `p = max(p, pmf[x])` where `pmf[x]` itself is computed with `hypergeom.logpmf`.
  - Any change needs a DECISION_LOG entry, because the module is frozen.
- **QA-7**: in `audit()`, `if not isinstance(n_perm, int) or n_perm < 1: raise ValueError`. This is input validation only; the statistics are unchanged.
- **QA-10**: add `"joblib>=1.3"` and `"threadpoolctl>=3.1"` to `[project].dependencies`. Optionally, add `matplotlib` to the `test` extra so `test_report_builds` and the figure branch of `test_report_on_run_with_failures` are not skipped in a minimal install.

## Remarks (no test failure)

- **R-1, serial bit-identity:** without `--single-thread`, one value (`finetune_k1.retain_log_loss`) differed by 1 ulp from the single-thread run, while checkpoints and verdicts were identical. The difference comes from BLAS summation order in `predict_proba`. This is documented behaviour; **use `--single-thread` or `--workers N` for the confirmatory run**, as the manifest's `execution.blas_threads_limited_to_1` records. `test_unlimited_serial_matches_within_rounding` guards the tolerance.
- **R-2, full data access:** unlearning methods receive the full `X`, `y` arrays and are restricted only by the indices passed. The poisoned-row test shows the three shipped methods read only retain/forget rows. A future method could read other rows, so keep the poisoned-row test for every new method.
- **R-3, cleanup on exceptions:** `run_controlled` does not restore the `threadpool_limits` or shut down the process pool if an exception escapes the result loop (for example `BrokenProcessPool`). Using `with` blocks would be cleaner. Replicate-level exceptions are caught, so this matters only for crashes outside a replicate.
- **R-4, strata present on one side only:** a class present only in F (or only in E) carries no information under the stratified test. The test is still valid, but its power drops. Expected; no action.
- **R-5, key ties in `stratified_permutations`:** keys are `u + stratum_index`. Exact float ties across strata can occur only with probability around 2⁻¹⁰⁶ per pair for 10 strata, so this is negligible. A `np.lexsort((u, s))` would remove even that.
- **R-6, Python version:** `requires-python >=3.10`, but the QA static tests use `tomllib` (3.11+) and skip on 3.10. The source itself has no 3.11-only syntax that I found.

## Runtime-assert inventory

The AST scan of `src/unlearnbench/*.py` found **zero** `assert` statements and no `__debug__` use. All methodology and security guards are explicit exceptions: `LeakageError`, `ChecksumError`, `Splits.validate` → `ValueError`, the gradient-method index checks, and `DivergenceError`. `test_qa_static.py::test_no_runtime_asserts_in_src` keeps it that way.
