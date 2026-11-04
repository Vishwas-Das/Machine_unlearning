# Milestone 3: exploratory results (Stage 7)

**Status: EXPLORATORY.** All runs use base seeds 3100–3400 (DECISION_LOG D1) and integrated code at commit `7d236e3` or later. Nothing here is confirmatory evidence. These runs informed one protocol amendment (§4), which is recorded as such.

Results are conditional on the digits dataset (1797 images), the 64-unit MLP and these split sizes: test 20%, audit 20% (cal 180 / eval 180), forget a fraction of train.

## 1. Runs

| Run | Config | Replicates | Wall time (6 workers) |
|---|---|---|---|
| E1 main, forget 10% (n_F = 108) | `configs/m3/exploratory/e1_main.yaml` | 40 | 92 s |
| E2 forget 5% (n_F = 54) | `e2_forget5.yaml` | 30 | 65 s |
| E2 forget 20% (n_F = 215) | `e2_forget20.yaml` | 30 | 74 s |
| E3 class-weighted forget, stratified family | `e3_weighted_strat.yaml` | 40 | 82 s |
| E3 same seeds, unstratified family | `e3_weighted_unstrat.yaml` | 40 | 80 s |

- Outputs: `runs/m3_exploratory/<run>/` (`report/report.md` and figures).
- All 180 replicates completed; none failed.

## 2. Primary family (stratified, Holm, two directions): rate of any non-NONE verdict

Each cell is k / R.

| Run | reference_a (null) | reference_b (null) | original | dup3_stress | neggrad_plus | scrub |
|---|---|---|---|---|---|---|
| E2 n_F = 54 | 1/30 | 1/30 | 4/30 | 18/30 | 1/30 | 1/30 |
| E1 n_F = 108 | 2/40 | 3/40 | 21/40 | 37/40 | 10/40 | 1/40 |
| E2 n_F = 215 | 0/30 | 0/30 | 25/30 | 30/30 | 14/30 | 0/30 |
| E3 weighted, stratified | 2/40 | 2/40 | 23/40 | 39/40 | 11/40 | 1/40 |
| E3 weighted, **unstratified** | **10/40** | **10/40** | 18/40 | 39/40 | 13/40 | 14/40 |

**Observations:**
- **Null calibration:** the reference models' false-verdict rates are consistent with the ≤ 0.05 design. With R = 30–40, though, the pre-specified validity criterion (one-sided Clopper–Pearson upper bound < 0.10) cannot be met; the confirmatory run therefore needs R ≈ 300.
- **Power rises with forget-set size:** the original model is flagged in 4/30 at n_F = 54, 21/40 at n_F = 108 and 25/30 at n_F = 215.
- **Stratification is necessary under class-mix shift (E3).** The forget set over-represents the hard classes 8 and 9 (weight 4). The unstratified family then gives false verdicts on 25% of reference models, while the stratified family gives 5%. This replicates on the integrated pipeline the Statistical Scientist's finding (TEST_VALIDITY_REPORT). The legacy one-sided MW misses the shift because it only looks at one direction.
- **The legacy MW** flags the original model in only 5/40 (E1).

## 3. Unlearning methods (E1; means with 95% t-intervals in `runs/m3_exploratory/e1_main/report/report.md`)

| Condition | Test accuracy | Forget accuracy | Forget mean loss | Primary verdict rate |
|---|---|---|---|---|
| reference_a | 0.9725 | 0.970 | 0.108 | 2/40 |
| original | 0.9744 | 1.000 | 0.015 | 21/40 |
| finetune_k20 | 0.9745 | 0.997 | 0.021 | 9/40 |
| neggrad_plus (2 epochs) | 0.9731 | 0.996 | 0.026 | 10/40 |
| neggrad_plus_e5 (5 epochs) | 0.9718 | 0.980 | 0.066 | 2/40 |
| scrub | 0.9627 | 0.975 | 0.078 | 1/40 |
| gradient_ascent (diagnostic) | **0.8815** | 0.869 | **0.446** | 0/40 |

- **Fine-tuning and NegGrad+ (2 epochs)** leave forget behaviour close to the original's.
- **NegGrad+ (5 epochs) and SCRUB** move forget loss toward the reference. SCRUB costs about 1 percentage point of test accuracy.
- **Gradient ascent destroys utility (−9 pp test accuracy), yet the audit gives no verdict.** Its forget accuracy (0.869) is about equal to its test accuracy (0.882): the damage is global, not specific to the forget set. Forget samples therefore do not stand out from non-members of the same model.
- **What follows:** the black-box audit's over-forgetting direction detects *forget-specific* abnormality only. Global degradation must be caught by the utility metrics, which are always reported next to the verdict. A NONE verdict with a large utility loss is not a pass.

## 4. Protocol amendment motivated by this stage: reference-calibrated secondary family

- **Probe:** `docs/statistical_validation/m3_exploratory/ref_calibrated_probe.py`; log `ref_calibrated_probe_e1.log`; 40 replicates; E1 checkpoints.
- **Method:** apply the same family to d_i = loss_audited(i) − loss_reference_b(i).
- **Result:** reference_a 2/40; original 31/40 (primary family: 21/40); dup3 33/40; neggrad_plus 26/40; neggrad_plus_e5 17/40; scrub 6/40; gradient_ascent 1/40.

**Rationale for adding it as a separate, secondary confirmatory family:**
- **Principle:** subtracting a reference's per-sample loss is difficulty calibration (Watson et al., ICLR 2022), which is known to make MIAs sharper.
- **Exactness:** if the audited model and the auditor's reference both depend on the data only through retain, then d is within-class exchangeable over forget ∪ audit. The permutation test is exact by the same argument as the primary family (protocol §3).
- **Threat model:** the auditor can train an independent reference on the retain set. This is stronger access than the black-box primary audit; an auditor with that access could simply retrain, which is a known conceptual limitation (Thudi et al. 2022).

**Safeguards:**
- It was added after looking at exploratory data. It is pre-registered before any confirmatory run and has its own validity criterion. It is never combined with the primary verdict, and the primary family is unchanged (a test asserts that enabling it leaves the primary p-values identical).

## 5. Not yet examined here

- **Covariate shift of the non-member pool** was examined by the Statistical Scientist (TEST_VALIDITY_REPORT): pixel noise σ = 2 gives about 0.50 false verdicts, and no test survives it. It is a documented limitation, not a confirmatory experiment.
- **Outlier masking** (sacrificed forget samples): see TEST_VALIDITY_REPORT §4.

---

## ERRATUM (2026-11-04, after the adversarial review `docs/engineering_reports/ADVERSARIAL_REVIEW_M3.md`)

The orchestrator's summary above was incomplete and in parts misleading. Corrections, recounted from `results.jsonl`:

1. **"All 180 replicates completed; none failed"** is true at the replicate level only. Within replicates, **SCRUB diverged** (its divergence guard stopped training): 0/40 in E1, 0/30 in E2-5%, **30/30 in E2-20%** (mean test accuracy **0.173**), and **9/40 in E3** (mean test accuracy 0.854).
   - Gradient ascent never tripped the guard but degraded badly at 20%: mean test accuracy **0.646**.
   - The audit verdict on these broken models was mostly NONE. So a method could "pass" the audit by destroying the model.
2. **§3 reported the method table for E1 only.** The statement "SCRUB costs about 1 pp" holds only at n_F = 108. SCRUB's hyperparameters were tuned at that forget-set size, and its number of ascent steps per max-pass grows with n_F (forget batch 8), which makes it unstable for larger forget sets.
3. **At R = 40, the selected SCRUB drops test accuracy by about 1.17 pp**, which fails the sweep's own ≤ 1 pp admissibility bar. `neggrad_plus_e5` was inadmissible in the sweep (1.11 pp) and was added as a condition after the sweep. **It is post hoc.**
4. **§4's description of the reference-calibrated family as "sharper" was selective.** It was more powerful on original and fine-tuning in E1, but less powerful on dup3_stress (33/40 vs 37/40).

Corrective actions are recorded in DECISION_LOG D9.

---

## ADDENDUM v2 (2026-11-04): rerun with the Stage 8 code

All five exploratory configs were rerun with the corrected code (utility gate, extreme-forget-loss flag, shared permutation stream F9, min-P fix F6). The seeds are unchanged and still exploratory. Output: `runs/m3_exploratory_v2/<run>/`. The v1 outputs in `runs/m3_exploratory/` are kept.

- **Runtimes:** the E1 wall time (17,281 s) is not a meaningful runtime. The machine entered Modern Standby during the run (Windows Kernel-Power events 506/507). Later runs record CPU time next to wall time and ask Windows not to idle-sleep while running; see `controlled._KeepAwake`.
- **Verdict counts** can differ by about one replicate from v1. Since F9, each replicate uses one permutation stream shared by all conditions, which changes the Monte-Carlo draws. For example, dup3_stress in E1 is now 36/40 (v1: 37/40).

### Final audit outcome, with the utility gate overriding the verdict (k / R)

| Run | Condition | FAILED_UTILITY | RESIDUAL | OVER | NONE | Diverged | Mean test accuracy |
|---|---|---|---|---|---|---|---|
| E1 (n_F = 108) | scrub | 2/40 | 1 | 0 | 37 | 0 | 0.963 |
| E1 | gradient_ascent | 40/40 | 0 | 0 | 0 | 0 | 0.882 |
| E2 5% | gradient_ascent | 15/30 | 0 | 0 | 15 | 0 | 0.950 |
| E2 20% (n_F = 215) | scrub | **30/30** | 0 | 0 | 0 | 30 | 0.173 |
| E2 20% | gradient_ascent | 30/30 | 0 | 0 | 0 | 0 | 0.646 |
| E2 20% | neggrad_plus_e5 | 1/30 | 6 | 0 | 23 | 0 | 0.968 |
| E3 weighted, stratified | scrub | **33/40** | 0 | 0 | 7 | 9 | 0.854 |
| E3 weighted, stratified | neggrad_plus_e5 | 6/40 | 4 | 0 | 30 | 0 | 0.966 |
| E3 weighted, stratified | gradient_ascent | 40/40 | 0 | 0 | 0 | 0 | 0.864 |

**Observations:**
- **The gate now catches every collapse the adversarial review identified (F1/F2):** 30/30 SCRUB divergences at 20%, and all 9 E3 divergences plus 24 more E3 SCRUB replicates whose utility dropped by more than 2 pp without tripping the divergence guard.
- **Collapsed models are no longer reported as NONE.**
- **Gradient ascent** is gated in every replicate except half of E2 5%, where the forget set is small enough that the damage stays within 2 pp.
- **Other rows** (references, original, fine-tuning, NegGrad+ 2 epochs, dup3) are within about one replicate of v1. The null rates of the stratified family are unchanged in kind: reference_a ≤ 2/40 everywhere. The unstratified family under shift (E3) still gives about 25% false verdicts on the reference models (10–11/40).
- **SCRUB's hyperparameters stay frozen** at the values tuned at n_F ≈ 108 (protocol A5). Retuning them after seeing these results would be post hoc. The confirmatory study will report SCRUB's failure at larger and class-weighted forget sets as a result.
