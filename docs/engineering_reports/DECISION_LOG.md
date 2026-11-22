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
