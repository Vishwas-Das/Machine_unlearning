# Limitations of the unlearning auditor (M3)

This document lists what the auditor can **not** establish. Each item cites the evidence it rests on. Numbers marked *exploratory* come from runs with base seeds ≥ 1000 and are not confirmatory evidence. Confirmatory results are in `docs/experiments/M3_CONFIRMATORY_RESULTS.md`.

## 1. What a verdict means and does not mean

- **NO_EVIDENCE_OF_DIFFERENCE is not a certificate of forgetting.** It means the audit did not detect a difference at its power.
  - Power on the original, never-unlearned model is only moderate: about 0.41 at n_F = 108, about 0.06 at n_F = 25, and about 0.80 at n_F = 250. Source: TEST_VALIDITY_REPORT §1.
  - A model that has forgotten nothing can therefore receive NONE.
- **There is no formal guarantee.**
  - None of the unlearning methods here (fine-tuning, NegGrad+, SCRUB, gradient ascent) comes with a certified-removal or differential-privacy bound.
  - The audit does not establish one. It is a hypothesis test for the specific statistics T1–T3, not a proof of indistinguishability from retraining.
- **RESIDUAL_MEMBERSHIP_DETECTED is evidence of a forget/non-member difference, not proof of membership.**
  - The test is exact only under within-class exchangeability of forget and audit samples (protocol §3).
  - If the non-member pool differs from the forget set within a class (§2), the verdict can be caused by that shift instead.
- **A single model's verdict is noisy.** For the same original model under different seeds, 3 of 10 replicates changed verdict (TEST_VALIDITY_REPORT §6). The statistically meaningful quantities are rates over replicates.

## 2. Distribution shift of the non-member pool

- **Class-composition shift is handled by class stratification.**
  - With a class-weighted forget set, the stratified family stays near nominal: false-verdict rate 0.03 in TEST_VALIDITY_REPORT §3, and 2/40 in exploratory E3.
  - Unstratified tests fail: 0.38 in the validity report, and 10/40 in E3.
- **Within-class (covariate) shift is not handled by any test.**
  - Adding N(0, 2) pixel noise to the non-member pool gives a false-verdict rate of **0.50** on reference models for the stratified family (TEST_VALIDITY_REPORT §3).
  - This is a limit of every two-sample membership audit: the auditor must supply non-members from the forget set's distribution.
  - The auditor cannot check that assumption from the data alone without extra assumptions.

## 3. Adversarial and degenerate unlearning

- **Outlier masking.**
  - Under-forgetting shows up as the *absence* of about nine high-loss forget samples.
  - An unlearner that deliberately pushes a few forget samples to very high loss can hide residual membership: with three such points, protocol power falls from 0.41 to 0.03 (TEST_VALIDITY_REPORT §5).
  - The extreme-forget-loss flag is a diagnostic for this pattern, not a defence.
- **Global degradation is invisible to the verdict.**
  - A model that is damaged everywhere (gradient ascent, collapsed SCRUB) has forget samples that look like its non-members. It therefore gets NONE.
  - The pre-specified utility gate (FAILED_UTILITY: divergence, or a drop of more than 2 pp in test or retain accuracy against the replicate's original) catches this. It is a threshold rule, not a statistical test.
  - The 2 pp threshold is a convention, not derived from any requirement.
- **Method hyperparameters were tuned once, at n_F ≈ 108, and then frozen.**
  - SCRUB collapses at n_F = 215: 30/30 exploratory replicates diverged.
  - It is unstable under class-weighted forgetting: 33/40 were gated.
  - The method comparisons therefore compare *these configurations*, not the methods in general.
  - `neggrad_plus_e5` was added after the sweep and is labelled post hoc.

## 4. Threat model and access

- **The primary family is black-box.** It needs only per-sample losses on the forget set and on held-out audit data.
- **The reference-calibrated (RC) secondary family needs more.** The auditor must train an independent reference model on the retain set.
  - An auditor with that much access could in principle retrain outright, which is a known conceptual limitation of reference-based audits (Thudi et al., 2022).
  - RC results are reported separately and never combined with the primary verdict.
- **The auditor is assumed to know the forget set exactly** and to hold audit data never used in training. The leakage guards in the runner enforce this for the experiments here, not for a deployed system.

## 5. Scope of the evidence

- **One small setting:**
  - one dataset: sklearn digits, 1797 8×8 images, 10 classes;
  - one model family: an MLP with 64 hidden units (sklearn);
  - fixed split sizes: test 20%, audit 180 + 180, forget a fraction of train.
- **Every rate and interval is conditional on that setting.**
  - Nothing here shows that the operating characteristics carry over to larger models, other modalities or larger forget sets.
  - Replicates resample splits and seeds within this one dataset; they are not independent datasets.
- **Within a replicate, conditions share splits and models.** For example, unchanged_control *is* the original. So per-condition rates in one replicate are dependent, and comparisons between methods use paired tests (protocol A4).
- **Monte-Carlo p-values (B = 9999)** carry a small resolution floor of 1/10000. They are not exact tail probabilities, except for T3, which is computed exactly.

## 6. Engineering limitations

- **Runtimes.**
  - Wall-clock runtimes are unreliable on this machine: it entered Modern Standby during several runs, and one exploratory run took 17,281 s of wall time.
  - From Stage 8 on, CPU time is recorded next to wall time, and runs request keep-awake.
  - Runtime comparisons between methods should use CPU time.
- **Gradient methods** use a NumPy re-implementation of backpropagation for the sklearn MLP (`mlp_numpy.py`). Its forward pass matches sklearn exactly, and its gradients are checked against finite differences and against sklearn's own backprop (`tests/test_mlp_numpy.py`). The optimiser loop (Adam, schedules, divergence guard) is the project's own, not sklearn's.
- **Checkpoints are pickle/joblib files.** Load only checkpoints you produced (see README, Security note).

## 7. Limitations specific to the confirmatory results

Results: `docs/experiments/M3_CONFIRMATORY_RESULTS.md` and `.json` (generated by the frozen `confirmatory_analysis.py`). Process record: DECISION_LOG D12 (plan, written before the rerun) and D13 (completion, full provenance hashes). Written 2026-11-23.

### 7.1 What was run

- The four frozen configs, each with R = 300 and all 300 replicates `ok`:
  - c1_main, base seed 0;
  - c2_forget20, base seed 1;
  - c3_weighted_strat and c3_weighted_unstrat, both base seed 2. They share identical splits replicate by replicate, which the paired S5 comparison requires.
- Output: `runs/m3_confirmatory_rerun/`. All four runs took place on 2026-11-23 between 02:53 and 04:09 IST, with 6 workers and BLAS limited to 1 thread.
- Provenance checks:
  - every manifest's config hash and code hash equal the freeze record;
  - every manifest embeds a copy of the freeze record identical to `PROTOCOL_FREEZE.json`;
  - the package hash `ed71f144…df823` was checked before and after every run, and again after the analysis.
- Test suite: 399 passed, 1 skipped (`no collision any more`), 0 failed, both before the runs and after the analysis.

### 7.2 Deviations from the frozen plan (all procedural; none changes a hypothesis, test, sample size, seed or analysis rule)

1. **Interrupted first c1 run.**
   - `runs/m3_confirmatory/c1_main` (2026-11-04) stopped after 89/300 replicates. No error was logged and no manifest was written. The cause is not known; it is consistent with Modern Standby or the session ending.
   - The interruption was not recorded until D12, 19 days later.
   - The partial run is preserved unchanged (hashes in D12). It is not analysed and not pooled with the rerun.
2. **Interim results were inspected.**
   - On 2026-11-23, before the rerun, the following were tabulated per condition from the 89 interim replicates, during an architecture assessment:
     - verdict counts of the primary family;
     - RC verdicts;
     - gated outcomes (FAILED_UTILITY);
     - mean utility (test accuracy);
     - mean forget loss;
     - mean member AUC.
   - D12 first listed only verdicts, RC verdicts and mean utility. It was corrected after the analysis (D13).
   - Nothing frozen was changed afterwards.
   - The interim replicates are a subset of the confirmatory replicates: same seeds, identical rows (see 7.3). So the confirmatory c1 numbers were partly seen before the analysis was run. Under the frozen design this cannot change the analysis, because R, the tests and the claims were fixed in advance and the analysis was run unchanged.
3. **Output path.** The rerun was written to `runs/m3_confirmatory_rerun/` instead of D10's `runs/m3_confirmatory/`, so the interrupted run would not be overwritten (D12).
4. **Analysis console crash.**
   - The prescribed command wrote both output files, then crashed when printing the Markdown to the Windows console: cp1252 cannot encode "α".
   - The same command was re-executed with only `PYTHONIOENCODING=utf-8` set and exited 0.
   - The JSON (`a713d4c0…`) and Markdown (`be2ebe18…`) outputs were byte-identical across the two executions.
5. **Repository state at run time.**
   - The runs used commit `7c1bddc` plus uncommitted changes outside `src/`: README, DECISION_LOG D11–D12, `configs/demo/`, `docs/demonstration/`, `docs/limitations/`, and the demo-config pin in `tests/test_qa_config.py`.
   - None of these is part of the frozen code hash or read by the runner.
6. **Code hash was checked by hand, not enforced by the runner.** The runner checks only the protocol and config hashes. The code-hash match was verified by the external driver and in every manifest.

### 7.3 Reproducibility

Pre-specified in D12: the 1,068 rows of the interrupted run (replicates 0–88, all 12 conditions) were compared with the same rows of the rerun, ignoring only timing fields. **All 1,068 rows were identical.**
- This is consistent with deterministic execution on this machine and software environment: Windows 11, Python 3.12.10, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, 6 workers, BLAS limited to 1 thread.
- The interrupted run's worker count was inferred from its replicate directories, not recorded.
- **No claim is made about reproducibility across machines, BLAS builds or package versions.**

### 7.4 What the confirmatory claims do and do not establish

- **All five claims met their pre-registered criteria** (one-sided Clopper–Pearson, α = 0.01 each, Bonferroni over 5):

  | Claim | Result | Bound |
  |---|---|---|
  | CH1 | 9/300 false verdicts | upper 0.062 |
  | CH2 | 162/300 detections | lower 0.471 |
  | CH3 | 223/300 detections | lower 0.680 |
  | CH4 | 5/300 false verdicts | upper 0.043 |
  | CH5 | 9/300 false verdicts | upper 0.062 |

- **The criteria are deliberately weak bars.**
  - Validity: the false-verdict rate is "not shown to exceed 0.10". It is not shown to be ≤ 0.05.
  - Detection: power is "shown to exceed 0.05". That is not "high power".
- **Power on the never-unlearned original model is moderate.**
  - 0.54 at n_F = 108 (Wilson 95% 0.48–0.60) and 0.74 at n_F = 215.
  - About 46% of models that have forgotten nothing receive NO_EVIDENCE_OF_DIFFERENCE at n_F = 108.
  - A NONE verdict on an unlearned model is therefore weak evidence. It is never evidence of forgetting.
- **Method results are secondary and descriptive** (S1–S3).
  - Every unlearning condition is detected less often than the original (Holm-adjusted exact McNemar p ≤ 1e-5 in every experiment).
  - A drop in detection is consistent with partial removal of influence, with masking of the tail statistic (§3), or with lower test power on a changed model. These cannot be told apart here.
  - Fine-tuning and NegGrad+ keep mean test accuracy within 0.7 pp of the original. Under the stratified primary family they are still flagged RESIDUAL_MEMBERSHIP_DETECTED in 5–67% of replicates, depending on the condition and experiment.
  - Gradient ascent failed the utility gate in 300/300 replicates of every experiment.
  - SCRUB failed it in 72/300 (c1), 300/300 (c2, all diverged) and 225/300 (c3).
  - NegGrad+ failed it in 2/300 (c3) and NegGrad+ e5 in 13/300 (c3).
  - No method-level claim was pre-registered as confirmatory.
- **Stratification is necessary** (S5).
  - Under a class-mix shift, the unstratified family gave false verdicts on reference_a in 0.297 of replicates (89/300), all in the over-forgetting direction.
  - The stratified family gave 0.017.
  - Exact McNemar p = 2.5e-23.
  - Within-class shift (§2) was not part of the confirmatory design and remains uncontrolled.
- **The RC family** (S4, secondary) detected the original more often than the primary family (0.79 vs 0.54; exact McNemar p = 1.3e-9, 115 vs 40 discordant replicates).
  - It needs an independently retrained reference model, which is a stronger auditor than the primary family assumes (§4).
  - This comparison was secondary. It motivates future work but is not a confirmatory finding.
- **Scope.** Everything in this section is conditional on one dataset (digits), one model (a 64-unit MLP) and the frozen hyperparameters (§5).

### 7.5 Post-analysis integrity checks (verification only; no new analysis)

Details and full SHA-256 values are in DECISION_LOG D13.

- **Raw-result recount.** CH1–CH5 k/n were recounted directly from the four `results.jsonl` files, and the CP99 bounds recomputed with the frozen `cp_one_sided`. All matched the analysis JSON exactly.
- **CH1/CH5 overlap.** Both claims are 9/300 on c1 reference_a, but only 1 replicate is flagged by both families, and the verdict mixes differ (primary 7 under / 2 over; RC 3 under / 6 over). The equal counts are coincidental.
- **Report consistency.** The Markdown report re-rendered from the JSON with the frozen `to_markdown` has identical values. It differs only in ordering, because the JSON is written with sorted keys.
- **Manifest verification.** For each experiment:
  - 300 `ok` replicates;
  - seeds equal to the generator's output for the reserved base seed;
  - row-level seeds and split hashes agree with the manifest;
  - config and code hashes equal the freeze record;
  - no split seeds shared across experiments, except the intended c3 strat/unstrat pairing.
- **Driver provenance.** The driver that ran the closure and its log are stored as byte-identical copies in `docs/statistical_validation/m3_confirmatory/`.
