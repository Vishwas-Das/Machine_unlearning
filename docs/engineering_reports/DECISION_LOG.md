# Decision log

Each entry gives the date, the decision, the reason and the evidence behind it. Entries are never edited after the fact; a change of mind gets a new entry.

## D1 — 2026-11-03 — Seed registry (binding)

| base_seed | Use | Status |
|---|---|---|
| 0 | **Confirmatory** milestone-3 run | RESERVED: not used by anyone until the protocol is frozen |
| 1000 | Milestone-2 pilot (`runs/pilot_a`, `runs/pilot_b` = reproducibility rerun) | used, exploratory |
| 2000 | Methodology review validation (150 replicates) | used, exploratory |
| 3000–3999 | Milestone-3 exploratory development (statistics, unlearning sweeps, exploratory experiments) | open |

**Reason:** exploratory and confirmatory evidence must come from independent randomisations. The dataset itself, digits, is shared by every run, so the confirmatory results remain conditional on it.

## D2 — 2026-11-03 — Version control

- The project had no git repository, so I initialised one.
- Baseline commit `b7eb058` on `main`; development happens on `dev/m3`.
- `core.autocrlf=false`, so agent worktrees don't rewrite text files.
- Run outputs stay gitignored (except `runs/example_*`). They are preserved on disk and their SHA-256 hashes are in `docs/engineering_reports/baseline_inventory_2026-11-03.json`.

## D3 — 2026-11-03 — No PyTorch migration

- **Decision:** gradient-based unlearning is implemented as an isolated NumPy forward/backward module for the existing one-hidden-layer scikit-learn MLP.
- **Reason:** the directive asks to preserve the workbench and isolate any migration. For a 64-unit MLP, exact gradients are a few dozen lines and can be checked by finite differences. A PyTorch dependency is about 200 MB and would split the model code into two frameworks.
- **Revisit if:** larger models or architectures become necessary.

## D4 — 2026-11-03 — QA fixes from the methodology review

1. Leakage guards changed from `assert` to an explicit `LeakageError`.
2. `summarize` handles zero successful replicates.
3. `membership_auc` uses mid-ranks, so memory is no longer n_m × n_n. Results are identical; the existing sklearn-equality test passes.
4. The `audit.py` docstring no longer claims exact exchangeability.
5. The summary validation block now reports the reference models' attack TPR on the forget set, which is the correct null check, and dependence notes.

None of these changes the reported statistics.

## D5 — 2026-11-03 — Agent organisation

- **Background agents with disjoint write scopes:** Research Scientist (`docs/literature_review`, `docs/novelty_analysis`), Statistical Scientist (`docs/methodology/statistics`, `docs/statistical_validation/m3_simulations`), ML Engineering Scientist (isolated git worktree; new files only).
- **Orchestrator:** integration, QA fixes, experiments.
- **QA and the adversarial reviewer:** start after integration (Stage 8), so they review integrated code rather than moving targets.

## D6 — 2026-11-03 — Config-driven unlearning methods; pilot regression check

- **New config field:** `unlearning.methods` in the controlled config, a list of `{name, function, params}`. The function is resolved in `unlearnbench.gradient_unlearning` and called with retain and forget indices only.
- **Hashes:** the field is omitted from the config hash when empty, so the milestone-2 config hashes are unchanged (`c2bd8670…`, `1a33c505…`).
- **New seed:** a per-replicate `unlearn` seed was appended. Seed derivation is prefix-stable, so existing seeds are unchanged.
- **Regression:** I reran the pilot config (`runs/pilot_regression_m3`) and compared it with `runs/pilot_a`. All 40 result rows are identical except `mia_auc` for original and unchanged_control, which differs by 1 ulp: 0.5411008230452675 vs …674. That comes from the rank-based AUC (decision D4) and is a floating-point difference, not a statistical one.

## D7 — 2026-11-04 — Statistical protocol choices (pre-freeze)

1. **Primary confirmatory family = the Statistical Scientist's draft, unchanged.**
   - Class-stratified permutation tests, T1 (rank sum), T2 (capped mean, cap at the 0.95 audit_cal quantile) and T3 (high-tail count above the 0.90 quantile; exact).
   - Two one-sided families, under- and over-forgetting, each at α = 0.025, with Holm within each.
   - The selection criteria were hashed before evaluation (`logs/00_prespec_hash.log`).
2. **Permutation min-P stays a diagnostic.** It was proposed post hoc after seeing power numbers, and the approved strategy names Holm. It is reported in every run but does not decide anything.
3. **Secondary reference-calibrated family (`audit.reference_calibrated_family`) added after exploratory E1** (see `docs/experiments/M3_EXPLORATORY_RESULTS.md` §4).
   - It is a separate threat model (the auditor has an independent retrain, `reference_b`).
   - It has a separate validity criterion and is never combined with the primary verdict.
   - The primary family is unaffected (tested).
4. **Gradient ascent shows that a NONE verdict can hide global degradation.**
   - Verdicts are always reported alongside the utility metrics. A NONE verdict with a large utility drop is not a pass.
   - The over-forgetting direction tests only *forget-specific* abnormality.
5. **Replicates:** R = 300 per confirmatory experiment, following the Statistical Scientist's precision analysis (TEST_VALIDITY_REPORT §7). Exploratory runs confirmed a cost of about 9 s per replicate on one core.

## D8 — 2026-11-04 — Seed registry extension

- **Reserved for confirmatory runs:** base seeds **1** and **2**, in addition to 0 (D1). Nobody may use them before the protocol is frozen.
- **Stage 8 reviewers:** the adversarial reviewer uses 3500–3599 and QA uses 3600–3699.

## D9 — 2026-11-04 — Stage 8 corrections (adversarial review + QA), before freeze

Sources: `docs/engineering_reports/ADVERSARIAL_REVIEW_M3.md` (findings F1–F12) and `docs/engineering_reports/QA_REPORT.md` (bugs QA-1 to QA-10).

| Finding | Action |
|---|---|
| F1/F2/F5: SCRUB and gradient-ascent collapses were invisible, and NONE verdicts appeared on broken models | **Pre-specified utility gate** (amendment A3). A derived model is `FAILED_UTILITY` if its divergence guard tripped, or its test or retain accuracy is > 2 pp below the replicate's original; this overrides the verdict. Divergence and gate rates are aggregated in the summary and the report. An **extreme-forget-loss flag** (diagnostic) is added. The exploratory write-up gets an erratum. |
| F3: noise-level hyperparameter admissibility; `neggrad_plus_e5` post hoc | Hyperparameters are not re-tuned (that would be another forking path). The confirmatory configs keep the pre-registered defaults. `neggrad_plus_e5` stays as a **post-hoc** condition, labelled so. SCRUB's failure of its own admissibility bar is reported. SCRUB and GA stay in c2/c3; their expected collapse there is now an explicit, reported FAILED_UTILITY outcome, not a hidden one. |
| F4: no confirmatory hypotheses or multiplicity plan | The frozen protocol lists five confirmatory claims (CH1–CH5) with Bonferroni-adjusted one-sided 99% Clopper–Pearson bounds. Method comparisons are **secondary**: paired McNemar tests and paired t-intervals, Holm across methods, labelled secondary. |
| F6: min-P anti-conservative | Fixed in the reference implementation and the package (vectors ranked among all B+1). Simulation: P(p ≤ 0.05) is 0.002, 0.044 and 0.042 at B = 19, 39 and 99 (≤ α). It remains a diagnostic only. |
| F7: RC family not in any protocol document | Written into the frozen protocol (amendment A1). The "sharper" claim is withdrawn: power is mixed across conditions. |
| F8: misleading trade-off figure | Medians with IQR from per-replicate rows; gate failures appear in the labels. |
| F9: identical models could get different verdicts | One permutation stream per replicate, shared by all conditions (`[split_seed, 7]`; RC `[split_seed, 13]`). |
| F10–F12 | The protocol states the seed construction exactly; the validity criterion is described as "not shown to exceed 0.10"; the project name "Verifiable…" is clarified as "statistical audit evidence, not proof". |
| QA-1 to QA-8, QA-10 | Fixed (validation, exact-tail floor, n_perm check, all-failed summary, dependencies declared). The xfail markers were removed, and the tests now pass. |
| QA-9 | `configs/controlled/digits_mlp.yaml` (M2 full design, **never run**) moved from base_seed 0 to **4000**. New hash `37b27081…`, re-pinned in QA tests. |
| Guard | `run_controlled` refuses base seeds 0–2 unless `--confirmatory` is given, and then requires `docs/methodology/statistics/PROTOCOL_FREEZE.json` whose protocol SHA-256 and config SHA-256 values match. |

The exploratory runs were re-executed with the corrected code into `runs/m3_exploratory_v2/` (same exploratory seeds), to check the fixes; the original exploratory runs are kept.

## D10 — 2026-11-04 — Protocol freeze (Stage 9), before any confirmatory run

- **Record:** `docs/methodology/statistics/PROTOCOL_FREEZE.json`, created at commit `90a679e`; the code, configs and methodology docs were clean at that point.
- **Hashes recorded:** all SHA-256, with CRLF normalised to LF:
  - `STATISTICAL_PROTOCOL.md` (`352bf92f…`);
  - `REFERENCE_IMPLEMENTATION.py`;
  - `confirmatory_analysis.py` (`c678cc5d…`);
  - `UNLEARNING_METHODS.md`;
  - the package code hash (`ed71f144…`);
  - the four confirmatory config hashes: c1_main `6d2456c2…`, c2_forget20 `128a1674…`, c3_weighted_strat `b121f823…`, c3_weighted_unstrat `cf004aa5…`.
- **Runner enforcement:** the runner refuses base seeds 0, 1 and 2 unless `--confirmatory` is passed and both the protocol hash and the config hash match this record.
- **After the freeze:** none of the listed files may change. Any change to the hypotheses, tests, family, α, gate, claims or analysis script needs a new protocol version and new reserved seeds. Changes made anyway are reported as deviations.
- **Order of work:** confirmatory runs and analysis only, in this order: c1_main, c2_forget20, c3_weighted_strat, c3_weighted_unstrat. Then `python -m unlearnbench.confirmatory_analysis --runs-root runs/m3_confirmatory`.
- **Reporting:** every run is reported, whatever its outcome. A failed or aborted run is rerun only with the same config and seeds, and the abort is recorded.
- **Exploratory evidence:** no exploratory result was looked at after the v2 rerun to choose any primary test. The primary family is the one pre-specified in Part I of the protocol, unchanged since the draft.

## D11 — 2026-11-04 — Demonstration seed range

- **Seeds:** base seeds 5000–5099 are reserved for demonstrations (`configs/demo/`). Demo output is never evidence, and it is never pooled with exploratory or confirmatory runs.
- **Demo config:** `configs/demo/demo_small.yaml`, base seed 5000. It has the confirmatory model, methods and audit protocol, but R = 3 and B = 999.

## D12 — 2026-11-23 — c1_main interruption, interim inspection, and M3 closure plan

Recorded **before** any rerun.

- **Interruption.** The first confirmatory run, `runs/m3_confirmatory/c1_main/` (started 2026-11-04 07:32 local), stopped after replicate **89/300**.
  - The last log line is `replicate 89/300 ok`. No error was logged, and `manifest.json` / `summary.json` were never written, so the run did not finish normally.
  - 95 replicate directories (`r000`–`r094`) exist because parallel workers had already started later replicates.
  - Cause not determined. It is consistent with the process being terminated (Modern Standby or end of the session).
  - The interruption was not recorded at the time. This entry corrects that.
- **Preserved, unchanged:** `results.jsonl` (1068 rows, 89 replicates × 12 conditions, all `status: ok`; SHA-256 `57a48d235bf049f61ad364c004c93f9e90ef258d0650c064e8d744d736091110`) and `c1_main.log` (`5a04477f770159010cb92b99bf676bea74ab642caedd496a7a993ce8c2e05b98`). Its `config.yaml` is identical to the frozen c1 config. The interrupted run is never analysed and never pooled with the rerun.
- **Interim inspection (deviation, disclosed).** On 2026-11-23, during an architecture assessment, Claude tabulated verdict counts, RC verdicts and mean utility per condition from the 89 interim replicates.
  - *Correction added after the analysis (see D13):* the inspection also covered the outcome after the utility gate (FAILED_UTILITY counts), the **mean forget loss** and the **mean member AUC** per condition. The sentence above, written before the rerun, understated the scope.
  - Those numbers are **descriptive only**. They are not confirmatory evidence.
  - Nothing was changed because of them: protocol, analysis script, code, configs, seeds, R, B, α, gate and claims are all as frozen in D10.
- **Rerun.** Same four frozen configs, same reserved base seeds (c1: 0, c2: 1, c3_strat and c3_unstrat: 2), R = 300, `--confirmatory`, `--workers 6` (BLAS limited to one thread).
  - Order: c1_main, c2_forget20, c3_weighted_strat, c3_weighted_unstrat.
  - Output: a fresh runs root, `runs/m3_confirmatory_rerun/<experiment>/`. The analysis script reads `<root>/c1_main`, and the interrupted directory must not be overwritten or appended to. **This changes only the path in D10, not the analysis.**
  - Analysis, after all four finish: `python -m unlearnbench.confirmatory_analysis --runs-root runs/m3_confirmatory_rerun --out docs/experiments/M3_CONFIRMATORY_RESULTS.json`.
- **Reproducibility check (pre-specified).** After the c1 rerun finishes and before c2 starts, the rerun rows for replicates 0–88 are compared with the interrupted rows, ignoring only the timing fields `info_fit_seconds`, `info_fit_cpu_seconds` and `info_runtime_seconds`. Any other difference stops the closure, and it is reported rather than worked around.
- **Source hash.** Before and after every run, the package hash (`runlog.code_sha256()`) is compared with the full frozen value `ed71f14484286ebfec151f8a6723211326f053466b2b52d7c08a9f17740df823`. Every manifest's `code_sha256` is checked against it too. A mismatch stops the closure.
- **Demo-config bookkeeping.** `configs/demo/demo_small.yaml` was the only unpinned config, so `test_every_config_file_is_pinned` failed. It is now pinned in a separate `DEMO_HASHES` block in `tests/test_qa_config.py` (hash `4018300019c6d25017c8b58d9980e8b9fb68884fb403af213c5d559a25931cfb`, seed range 5000–5099 asserted). Nothing under `src/` and no confirmatory config was changed.

## D13 — 2026-11-23 — M3 confirmatory study completed: results, deviations, integrity checks, provenance

Recorded after the analysis. Nothing frozen in D10 was changed: protocol, analysis script, code, configs, seeds, R, B, α, gate and claims.

### Execution

- The D12 rerun plan was carried out with `docs/statistical_validation/m3_confirmatory/m3_close.py`. Its log is in the same folder.
- All four experiments ran on 2026-11-23, 02:53–04:09 IST, on one machine: Windows 11, Python 3.12.10, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, 12 cores. Each used 6 workers with BLAS limited to 1 thread.
- Each runner exited 0, with 300/300 `ok` replicates and 3,600 rows. There were no interruptions.
- The package hash was checked before and after every run and after the analysis. It equalled the frozen `code_sha256` each time.
- The pre-specified c1 reproducibility check passed: all 1,068 interrupted rows (replicates 0–88) were identical to the rerun, timing fields excluded.
  - That result is **consistent with deterministic execution on this machine and environment**.
  - No claim is made about reproducibility on other machines, BLAS builds or package versions.
- Tests: 399 passed, 1 skipped (`no collision any more`), 0 failed, both before the runs and after the analysis.

### Confirmatory claims

One-sided Clopper–Pearson, α = 0.01 each (Bonferroni over 5). Output: `docs/experiments/M3_CONFIRMATORY_RESULTS.{json,md}`.

| Claim | k / n | Rate | Wilson 95% | CP99 bound | Criterion | Met |
|---|---|---|---|---|---|---|
| CH1: c1 primary false-verdict rate on reference_a | 9/300 | 0.030 | 0.016–0.056 | upper 0.062 | < 0.10 | yes |
| CH2: c1 primary detects the original | 162/300 | 0.540 | 0.483–0.596 | lower 0.471 | > 0.05 | yes |
| CH3: c2 primary detects the original | 223/300 | 0.743 | 0.691–0.789 | lower 0.680 | > 0.05 | yes |
| CH4: c3 stratified primary false-verdict rate under class-mix shift | 5/300 | 0.017 | 0.007–0.038 | upper 0.043 | < 0.10 | yes |
| CH5: c1 RC false-verdict rate on reference_a | 9/300 | 0.030 | 0.016–0.056 | upper 0.062 | < 0.10 | yes |

**How to read these.**
- The criteria are weak by design.
  - Validity means only that the false-verdict rate is "not shown to exceed 0.10".
  - Detection means only that power is "shown to exceed 0.05".
- On the never-unlearned original model, the primary family returned NO_EVIDENCE_OF_DIFFERENCE in 138/300 replicates at n_F = 108 and in 77/300 at n_F = 215.
- So a NONE verdict on an unlearned model is weak evidence, and never evidence of forgetting.

### Secondary findings (descriptive, never confirmatory)

- **S1: every unlearning condition is flagged for residual membership less often than the original.**
  - Holm-adjusted exact McNemar p ≤ 8.4e-6 in every experiment.
  - This drop cannot separate removal of influence from masking of the tail statistic or reduced test power. It is not evidence of successful unlearning.
  - Fine-tuning and NegGrad+ stay within 0.7 pp of the original's test accuracy, and the stratified primary family still flags them in 5–67% of replicates, depending on the condition and experiment.
- **S3: utility-gate failures (FAILED_UTILITY).**
  - Gradient ascent: 300/300 in every experiment.
  - SCRUB: 72/300 (c1); 300/300 in c2, all diverged; 225/300 in c3 (40 diverged).
  - NegGrad+ e5: 13/300 in c3; NegGrad+: 2/300 in c3.
  - SCRUB and gradient ascent at the frozen settings mostly destroy utility rather than unlearn.
- **S4: the RC family detected the original in 0.79 of replicates, the primary family in 0.54** (115 vs 40 discordant replicates; exact McNemar p = 1.3e-9). RC needs an independent retrained reference, a stronger auditor threat model. This is a secondary result only.
- **S5: stratification is necessary under class-mix shift.**
  - Unstratified false-verdict rate on reference_a: 0.297, versus 0.017 stratified (exact McNemar p = 2.5e-23).
  - All 89 unstratified false verdicts were in the over-forgetting direction.
- **Not covered:** within-class covariate shift was not part of the confirmatory design and remains uncontrolled (LIMITATIONS §2).

### Deviations

All procedural; full account in LIMITATIONS §7.2.

1. The first c1 run was interrupted at replicate 89/300 on 2026-11-04 and not recorded until D12.
2. Interim inspection of those 89 replicates before the rerun. The scope is corrected in D12: verdicts, RC verdicts, gated outcomes, mean utility, mean forget loss and mean member AUC.
   - Those replicates are identical to rerun replicates 0–88, so part of the c1 confirmatory data was seen before the analysis ran.
3. Output path `runs/m3_confirmatory_rerun/` instead of D10's `runs/m3_confirmatory/`.
4. **The prescribed analysis command crashed after writing both output files.** The Windows cp1252 console could not print "α".
   - The identical command was re-executed with only `PYTHONIOENCODING=utf-8` set, and exited 0.
   - Both outputs were byte-identical across the two executions.
5. The runs used commit `7c1bddc` plus uncommitted files outside `src/`. The manifests record the commit but not the uncommitted state.
6. The runner does not enforce `code_sha256`. It was verified externally by the driver and against every manifest.

### Post-analysis integrity checks

These are verification only, not exploratory analyses. Nothing was re-tested or re-tuned.

- **Raw-result recount:** CH1–CH5 k/n recounted directly from each `results.jsonl`, and the CP99 bounds recomputed with the frozen `cp_one_sided`. All matched the JSON exactly.
- **CH1/CH5 overlap:** both are 9/300 on c1 reference_a, but only 1 replicate is flagged by both families. Their verdict mixes differ: primary 7 under / 2 over; RC 3 under / 6 over. The equal counts are a coincidence, not a copy.
- **Report consistency:** the Markdown re-rendered from the JSON with the frozen `to_markdown` has identical values. It differs only in ordering, because the JSON is written with sorted keys.
- **Manifest verification (all four experiments):**
  - 300 replicate entries, all `ok`;
  - seeds equal `replicate_seeds(base_seed, 300)`;
  - row-level seeds and split hashes agree with the manifest;
  - config hash and `code_sha256` equal the freeze record, and the embedded freeze record is identical to `PROTOCOL_FREEZE.json`;
  - no split seeds are shared between experiments, except c3_strat and c3_unstrat, which share all 300 as their pairing requires.

### Provenance (SHA-256, full)

Run outputs are gitignored (D2) and preserved on disk.

Frozen hashes, unchanged from `PROTOCOL_FREEZE.json`:

| File | SHA-256 |
|---|---|
| `STATISTICAL_PROTOCOL.md` | `352bf92ffe159a5ee913fb821785af6a0274bdd63c4278179b64e7eb54f819a8` |
| `REFERENCE_IMPLEMENTATION.py` | `70b3435b06abcf843ed4a1567e3732cc4d4d8c476a7574fabc97213d406a86e5` |
| `confirmatory_analysis.py` | `c678cc5d391f87df797f1705f87efe22e128144104f4a1539ecb750993518f6b` |
| `UNLEARNING_METHODS.md` | `e68850544161fb13a7d333a82b2ae1c7beae332d97f5363ca09107be30d3485a` |
| package code | `ed71f14484286ebfec151f8a6723211326f053466b2b52d7c08a9f17740df823` |
| config c1_main | `6d2456c2942d5853d8387713a05c9d5936233c9ca2cc54da71d43d72c8e2a65c` |
| config c2_forget20 | `128a1674be924137859c163047943bcb08af792a16d1afda1eedfea103af38f7` |
| config c3_weighted_strat | `b121f823c705e2212efe29dcdf24ffec1fe61426f5a5722a5bc75ab4c68b85eb` |
| config c3_weighted_unstrat | `cf004aa5b8297e1dd9e1177ed95984fb612596889de9c594d49cf6cff3ffe211` |

Rerun outputs (`runs/m3_confirmatory_rerun/`):

| File | SHA-256 |
|---|---|
| `c1_main/results.jsonl` | `89ad4e848260d4a6488a21ee17e226ba262014389c7f4994f9cb70052fd1ee73` |
| `c1_main/manifest.json` | `b2de6aa9d5fc831b9301bb127e2c3004cff77e7ac7ca2909961c6fe7246e30b8` |
| `c1_main/summary.json` | `3599dd92ecac5399f753806991085bda81c1906a4e36b8f6ce332ca579ce9e73` |
| `c1_main.log` | `5469082de4ccc9d6a6b729ff3cb12ea73f88fc27195a886eff410d04b67a8485` |
| `c2_forget20/results.jsonl` | `de3fae96169461cff6f8cfc94337b653aaf2c88bd4efda1438ca096ec7817e56` |
| `c2_forget20/manifest.json` | `7c4b3b8acce23a4658b2604273fdf4a39d877b191108405a23f15725421196b9` |
| `c2_forget20/summary.json` | `9b8c803b923eab2802b4952688594ad15a755a328e7017d5caf65612f018c3d5` |
| `c2_forget20.log` | `f21b67766fa1b8220f9e0bc60dbdc55fda8453554bdc8957b6dbb05c065389bd` |
| `c3_weighted_strat/results.jsonl` | `89964429c94a20632edda2db0109ea3e5bc8432c0f58f4553e8e77b2ebb5fe3e` |
| `c3_weighted_strat/manifest.json` | `fd7e01dd82800b7cac570cd6b274f63b9c2bc14917d35efd839bbbc68df9f163` |
| `c3_weighted_strat/summary.json` | `8f23bc2a1524ba9d6141cff377a97c3fe34f1b2f9da2eb29e7209668d26ad570` |
| `c3_weighted_strat.log` | `ae2ea754285654720dc2b4cd4fbf8ddced6234d84b56dc3245a687239d6cb5eb` |
| `c3_weighted_unstrat/results.jsonl` | `018d9047e448392258665ce1f8aa5f6b4fb8cfb5c9e430966e002c44b441b08f` |
| `c3_weighted_unstrat/manifest.json` | `acddab7d943cf7c606ed0dc24cc09c2d5aeae9aae09f8bc8ff643a958b720765` |
| `c3_weighted_unstrat/summary.json` | `cff116553e9d8bba09a3f438a7169744f202234bc29e846591973784ca548817` |
| `c3_weighted_unstrat.log` | `609483c2535a4902614c298fac873e8bc4080adeb0516657d2463951a71565ff` |

Interrupted run (preserved, not analysed; unchanged from D12):

| File | SHA-256 |
|---|---|
| `runs/m3_confirmatory/c1_main/results.jsonl` | `57a48d235bf049f61ad364c004c93f9e90ef258d0650c064e8d744d736091110` |
| `runs/m3_confirmatory/c1_main.log` | `5a04477f770159010cb92b99bf676bea74ab642caedd496a7a993ce8c2e05b98` |

Analysis outputs and driver:

| File | SHA-256 |
|---|---|
| `docs/experiments/M3_CONFIRMATORY_RESULTS.json` | `a713d4c0e24690a287126115bec0425690bbd18c1e8aa4f66c6a7a6ac251bff6` |
| `docs/experiments/M3_CONFIRMATORY_RESULTS.md` | `be2ebe186711045f0f5b574dde44f3cd667ce599b56fd6041b8411b0b7fc9eb4` |
| `docs/statistical_validation/m3_confirmatory/m3_close.py` | `3bbcba83d534bf4c534745f464206319d5fce116789b4d7062b5eaaaf85fdcef` |
| `docs/statistical_validation/m3_confirmatory/m3_close_driver.log` | `81ac30eb96a133382fa1e787edbb7a2ad8a60d08f983d005144e4c4ddd06518f` |

The two driver files are byte-identical copies of the files actually run and written, from the session scratch directory, verified by SHA-256 and `cmp`. The log keeps its original CRLF line endings.
