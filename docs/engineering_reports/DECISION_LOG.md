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
