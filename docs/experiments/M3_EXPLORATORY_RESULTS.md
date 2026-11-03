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
