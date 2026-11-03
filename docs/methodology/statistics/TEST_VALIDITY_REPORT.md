# TEST VALIDITY REPORT: M3 statistical protocol (EXPLORATORY)

**Date:** 2026-11-03.
**Status:** all results here are **exploratory**. They support `STATISTICAL_PROTOCOL_DRAFT.md`. They are not confirmatory evidence about unlearning methods.

## Provenance and evidence status

The data come from three sources:

- **Synthetic losses.**
  - Generator: a 10-class tail/body mixture, plus a log-normal regime.
  - The generator is not fitted to digits.
  - Seeds: `SeedSequence([20261104, …])`.
- **V-REAL (base_seed 2000).**
  - 150 replicates of per-sample losses from the 2026-11-03 review.
  - **Already seen.** These losses informed the choice of shapes to cover. Numbers on them are re-analysis, not independent validation.
- **R3000 (base_seed 3000).**
  - New for M3: 100 replicates, 500 MLP fits.
  - Contents:
    - reference and original models at n_F = 250;
    - three "random-relabel" over-forgetting models at n_F = 108 (relabel100, relabel25, relabel10). They are trained on retain plus 100 %, 25 % or 10 % of forget, with random wrong labels.
  - These data were not seen before the family was fixed.

Protocol facts:

- **Pre-specification.**
  - The selection criteria and the family were written before any M3 evaluation: `SELECTION_CRITERIA_PRESPECIFIED.md`, SHA-256 `bf8f35da…95ce1bf`, logged at 2026-11-03T17:30:23Z in `logs/00_prespec_hash.log`.
  - **The family was not changed after evaluation.**
  - One post-hoc *option* is reported separately and labelled as such: the min-P calibration (§8).
- **Base seed 0 was not used.**
- **Abbreviations.**
  - "-s" = class-stratified permutation.
  - Cap95 = capped mean with cap Q_C(0.95).
  - HiTail = count above Q_C(0.90).
  - LoTail = count below Q_C(0.10).
  - FAM = proposed Holm family: stratified MW, Cap95 and HiTail, 0.025 per direction.
- **Intervals** are Wilson 95 %.
- **B.** Synthetic runs use B = 999. Real runs use B = 1999. Production uses B = 9999.

## Reproduction

All scripts are in `docs/statistical_validation/m3_simulations/scripts/`. Run them from that folder, with
`PY=V:/PROJECTS/Projects_5th_sem/AIML_PROJECT/.venv/Scripts/python`.

| Step | Command | Wall time here | Output |
|---|---|---|---|
| Reference self-check | `$PY ../../../methodology/statistics/REFERENCE_IMPLEMENTATION.py` | 5 s | `logs/01_reference_selfcheck.log` (21/21 pass) |
| Synthetic | `$PY m3_synth.py` (6 processes) | ≈100 min on a loaded laptop | `results/synth_pvalues/*.npz`, `logs/10_synth_run.log` |
| H0_logn follow-up | `$PY m3_check_logn.py` | 10 min | `logs/12_check_logn.log` |
| R3000 training | `M3_WORKERS=4 $PY m3_real_train.py` | 21 min wall (500 fits) | `results/real3000/rep*.npz`, `logs/20_real3000_train.log` |
| Real re-analysis | `M3_WORKERS=4 $PY m3_real_analyze.py` | 15 min | `results/real_pvalues.npz`, `logs/21_real_analyze.log` |
| CI coverage and replicate counts | `$PY m3_ci_and_replicates.py`; `$PY m3_cp_replicates.py` | 15 min / 1 s | `results/ci_coverage.json`, `results/replicate_count.json`, `logs/30_*.log`, `logs/31_*.log` |
| Summaries | `$PY m3_summarize.py synth`; `$PY m3_summarize.py real` | 1 min | `results/synth_rates.csv`, `results/real_rates.csv`, `logs/40_summary_*.log` |
| min-P option | `M3_WORKERS=3 $PY m3_minp_option.py` | 25 min | `logs/50_minp_option.log` |

---

## 1. Headline results

| Quantity | Value [Wilson 95 %] | Source |
|---|---|---|
| False-verdict rate, protocol, reference models, n_F = 108 | **0.020 [0.007, 0.057]** (3/150) | V-REAL |
| False-verdict rate, reference models, n_F = 250 (unseen data) | **0.020 [0.006, 0.070]** (2/100) | R3000 |
| False-verdict rate, synthetic H0, n_F = 108 (2500 trials) | **0.034 [0.027, 0.041]** (min-P option: 0.048 [0.036, 0.063]) | synthetic |
| Residual-membership detection, original models, n_F = 108 | **0.413 [0.338, 0.493]** | V-REAL |
| … n_F = 25 / 50 / 250 | 0.060 [0.032, 0.110] / 0.147 [0.099, 0.212] / **0.800 [0.711, 0.867]** | V-REAL / V-REAL / R3000 |
| Over-forgetting detection: relabel100 / relabel25 / relabel10 | **1.000 [0.963, 1]** / **0.580 [0.482, 0.672]** / **0.270 [0.193, 0.364]** | R3000 |
| Wrong-direction verdicts in all of the above | 0 of 950 model audits | V-REAL + R3000 |
| Legacy MW (α = 0.05) detection, original models, n_F = 108 | 0.087 | V-REAL |

---

## 2. Type I error (membership absent, design as is)

### 2.1 Synthetic

See §9, generated from `logs/40_summary_synth.log`.

### 2.2 Real reference models (protocol `audit()`, exact stratified tail count, B = 1999)

| Config | n | UNDER verdict | OVER verdict | Any verdict | Legacy MW < 0.05 |
|---|---|---|---|---|---|
| V-REAL ref, n_F = 108 | 150 | 0.007 [0.001, 0.037] | 0.013 [0.004, 0.047] | 0.020 [0.007, 0.057] | 0.040 |
| V-REAL ref, n_F = 50 | 150 | 0.007 [0.001, 0.037] | 0.020 [0.007, 0.057] | 0.027 [0.010, 0.067] | 0.033 |
| V-REAL ref, n_F = 25 | 150 | 0.000 [0, 0.025] | 0.027 [0.010, 0.067] | 0.027 [0.010, 0.067] | 0.053 |
| R3000 ref, n_F = 250 | 100 | 0.010 [0.002, 0.054] | 0.010 [0.002, 0.054] | 0.020 [0.006, 0.070] | 0.020 |

**Single-test rates at one-sided α = 0.05, reference models, n_F = 108 (UNDER / OVER):**
- MW-s: 0.053 / 0.053
- Cap95-s: 0.040 / 0.047
- HiTail-s: 0.013 / 0.027
- Mean-s: 0.047 / 0.033

**KS test of uniform null p-values (V-REAL ref, n_F = 108):**
- MW-s: U 0.18, O 0.19
- Cap95-s: U 0.46, O 0.47
- Mean-s: U 0.50, O 0.51
- HiTail-s: U 0.00. This is expected: the statistic is discrete, so its p-values are conservative and super-uniform rather than invalid.

The same checks on R3000 ref250:
- MW-s: 0.36 / 0.36
- Cap95-s: 0.78 / 0.78
- HiTail-s: 0.44 / 0.06

**Interpretation.**
- The family is **conservative**: per direction about 0.007–0.02 against a nominal 0.025.
- There are two reasons:
  - (i) Holm/Bonferroni over three positively correlated statistics;
  - (ii) the discreteness of the tail count.
- This is valid but costs power (§8).

---

## 3. Robustness to design and distribution shift (membership absent)

All rows use reference models, so H0 of *no membership* is true. Rates are for "any verdict", on V-REAL data.

| Shift (what differs between F and the non-member pool) | Protocol (stratified) | Same family, unstratified | Legacy MW < 0.05 | MW (unstrat.) OVER at 0.05 |
|---|---|---|---|---|
| None (n_F = 108) | 0.020 [0.007, 0.057] | 0.013 | 0.040 | 0.033 |
| **Class composition: E and C limited to the 5 hardest classes** (1, 3, 5, 8, 9 by test-split loss) | **0.027 [0.010, 0.067]** | **0.380** | **0.673** | 0.000 |
| Class composition: F = 50 drawn 4:1 towards easy classes | 0.033 [0.014, 0.076] | 0.107 | 0.140 | 0.013 |
| Class composition: F = 50 drawn 4:1 towards hard classes | 0.027 [0.010, 0.067] | 0.073 | 0.000 | **0.273** |
| Within-class covariate shift: non-member pixels + N(0, 1) | 0.093 [0.056, 0.151] | 0.080 | 0.180 | 0.000 |
| Within-class covariate shift: non-member pixels + N(0, 2) | **0.500 [0.421, 0.579]** | 0.420 | 0.720 | 0.000 |

**Conclusions:**
1. **Stratification removes class-composition confounding, as predicted by the exactness argument (protocol §3.2).**
   - The unstratified tests inflate badly: legacy MW reaches 0.67, and the unstratified family 0.38.
   - The stratified family stays at its nominal level.
   - The digits design itself (F an SRS, E stratified) is only a *mild* composition mismatch, so the two versions agree when there is no shift.
2. **No test survives a within-class shift of the non-member pool (A2).**
   - That includes the stratified family.
   - This is a limit of every two-sample audit, not something a statistic can repair.
   - Synthetic covariate and class-conditional shifts (§9) show the same pattern.

---

## 4. Power on real models (protocol `audit()`)

| Model | n_F | UNDER (residual membership) | OVER | Legacy MW | Mean(TPR − FPR), threshold attack |
|---|---|---|---|---|---|
| original (V-REAL) | 25 | 0.060 [0.032, 0.110] | 0 | 0.047 | −0.002 |
| original (V-REAL) | 50 | 0.147 [0.099, 0.212] | 0 | 0.067 | +0.003 |
| original (V-REAL) | 108 | 0.413 [0.338, 0.493] | 0 | 0.087 | +0.002 |
| original (R3000) | 250 | 0.800 [0.711, 0.867] | 0 | 0.060 | +0.001 |
| relabel10 (R3000) | 108 | 0 | 0.270 [0.193, 0.364] | 0 | −0.010 |
| relabel25 (R3000) | 108 | 0 | 0.580 [0.482, 0.672] | 0 | −0.018 |
| relabel100 (R3000) | 108 | 0 | 1.000 [0.963, 1] | 0 | −0.093 |

**Single tests at one-sided α = 0.05, without multiplicity, for comparison only** (original models, n_F = 108, V-REAL):

| Statistic | Rate |
|---|---|
| Mean-s | 0.900 |
| Cap99-s | 0.900 |
| Cap95-s | 0.747 |
| HiTail-s | 0.513 |
| Cap90-s | 0.347 |
| MW-s | 0.100 |
| Trim10 | 0.273 |
| Welch (unstrat.) | 0.927 |

On relabel25 (OVER direction):

| Statistic | Rate |
|---|---|
| MW-s | 0.730 |
| Cap95-s | 0.720 |
| HiTail-s | 0.560 |
| Mean-s | 0.410 |

**Reading these numbers:**
- **The statistic that is best depends on the shape.**
  - On original models, where the signal is the absence of a high-loss tail, the mean-type statistics win.
  - On relabel25, a mixture where a quarter of the forget set is pushed up, MW-s and Cap95-s win and the raw mean is weakest.
  - This is the pattern the pre-specification anticipated (criterion K4). It is why a family is used rather than one statistic.
- **The family costs about 0.33 in power** at n_F = 108 relative to Cap95-s alone at α = 0.05: 0.41 against 0.75. This comes from α_U = 0.025, the factor of 3 from Holm, and conservativeness. With 0.05 per direction, the family reaches 0.547.

---

## 5. Outlier robustness (real; one or three forget losses set to 27.63, or to 10⁻⁸)

| Config | Protocol UNDER | Protocol OVER | Mean-s UNDER at 0.05 | Mean-s OVER at 0.05 | Cap95-s UNDER at 0.05 | HiTail-s UNDER at 0.05 |
|---|---|---|---|---|---|---|
| original, clean | 0.413 | 0 | 0.900 | 0 | 0.747 | 0.513 |
| original, +1 high | 0.200 [0.144, 0.271] | 0 | **0.000** | 0 | 0.547 | 0.347 |
| original, +3 high | 0.033 [0.014, 0.076] | 0 | **0.000** | 0.393 | 0.160 | 0.120 |
| original, +1 low | 0.427 | 0 | 0.907 | 0 | 0.747 | 0.533 |
| original, +3 low | 0.480 | 0 | 0.913 | 0 | 0.760 | 0.540 |
| reference, +1 high | 0.007 | 0.020 [0.007, 0.057] | 0 | 0.120 | — | — |
| reference, +3 high | 0.000 | **0.067 [0.037, 0.118]** | 0 | **0.853** | — | — |

**Findings:**
- **Bounded influence works as designed.**
  - Three extreme points push the raw mean's false OVER rate to 0.85 and its power to 0.
  - The protocol's false OVER rate rises only to 0.067. Its upper bound of 0.118 is still above 0.05, so three extreme points can mildly inflate the over-forgetting verdict.
- **Robustness has a cost on these data.** On these models the membership signal is *the absence of about 9 high-loss samples*, so contamination that supplies high-loss samples removes evidence in any tail-sensitive statistic. Three injected high-loss points reduce protocol power to 0.03.
- **This is an inherent limit, not a defect of the statistic.** An adversarial unlearner that sacrifices a few samples can mask under-forgetting. This must be stated as a limitation (protocol §8).

---

## 6. Model-seed sensitivity (V-REAL reps 0–9, 5 seeds per role)

- **Reference:** 0/10 replicates changed verdict across seeds (all NONE).
- **Original:** 3/10 replicates changed verdict across seeds. 44 % of (replicate, seed) pairs gave RESIDUAL_MEMBERSHIP.
- A single model's verdict is therefore a noisy property. Experiment-level rates must average over splits and seeds.

---

## 7. Interval coverage and replicate count

### 7.1 Binomial rates (exact coverage, 95 % two-sided, `logs/30_ci_and_replicates.log`)

| n | Wilson cov. p = 0.05 | Wilson cov. p = 0.5 | Wilson min over p ∈ [.01, .99] | Wilson mean | CP cov. p = 0.05 | CP min | CP mean |
|---|---|---|---|---|---|---|---|
| 5 | 0.977 | 0.937 | 0.859 | 0.955 | 0.977 | 0.976 | 0.991 |
| 10 | 0.914 | 0.979 | 0.904 | 0.955 | 0.988 | 0.962 | 0.983 |
| 20 | 0.925 | 0.959 | 0.925 | 0.954 | 0.984 | 0.959 | 0.976 |
| 50 | 0.962 | 0.935 | 0.911 | 0.950 | 0.988 | 0.953 | 0.968 |
| 100 | 0.966 | 0.943 | 0.921 | 0.949 | 0.983 | 0.954 | 0.965 |
| 200 | 0.967 | 0.944 | 0.933 | 0.950 | 0.967 | 0.952 | 0.961 |
| 500 | 0.950 | 0.946 | 0.943 | 0.950 | 0.960 | 0.951 | 0.958 |

**Wilson vs Clopper–Pearson (CP):**
- Wilson is right **on average**, but its coverage oscillates. The minimum falls to 0.86–0.93 for n ≤ 200.
- CP **never** drops below 0.95; on average it covers 0.96–0.99.
- Recommendation:
  - Wilson for reporting rates. It is narrower: mean width at p = 0.05 and n = 200 is 0.061 against 0.065.
  - CP, one-sided, for any guarantee-type claim ("FPR ≤ 0.10").

### 7.2 Means of replicate-level quantities (Monte Carlo, 2000 simulations for n ≤ 50, 1000 above; B_boot = 1999)

| Distribution | n | Percentile | Student-t | BCa |
|---|---|---|---|---|
| normal | 5 | 0.842 | **0.951** | 0.845 |
| normal | 20 | 0.924 | 0.949 | 0.925 |
| normal | 50 | 0.929 | 0.939 | 0.929 |
| normal | 200 | 0.950 | 0.951 | 0.951 |
| beta(2, 8) | 5 | 0.826 | **0.926** | 0.828 |
| beta(2, 8) | 20 | 0.925 | 0.944 | 0.925 |
| beta(2, 8) | 200 | 0.941 | 0.945 | 0.943 |
| lognormal(σ = 1) | 5 | 0.712 | 0.819 | 0.736 |
| lognormal(σ = 1) | 20 | 0.856 | 0.866 | 0.873 |
| lognormal(σ = 1) | 50 | 0.897 | 0.900 | 0.907 |
| lognormal(σ = 1) | 200 | 0.926 | 0.927 | 0.921 |
| loss-like mixture (10 % Exp tail) | 5 | 0.384 | 0.396 | 0.392 |
| loss-like mixture (10 % Exp tail) | 20 | 0.695 | 0.698 | 0.756 |
| loss-like mixture (10 % Exp tail) | 50 | 0.841 | 0.839 | **0.888** |
| loss-like mixture (10 % Exp tail) | 200 | 0.913 | 0.907 | **0.928** |

(The intermediate n are in the log.)

**Recommendations:**
- **Student-t** for approximately symmetric or bounded quantities. Examples: paired accuracy differences and AUC, at any n.
- **BCa** for skewed quantities at n ≥ 50.
- **No method is reliable at n < 50 for heavy-tailed quantities** such as mean loss. Label those intervals approximate, or report medians with order-statistic intervals.
- **Never use the percentile bootstrap at n < 20.**

### 7.3 Replicate count

**(a) Type I validity: can the upper bound exclude 0.10?**

| R | P(Wilson two-sided UB < 0.10) at true rate 0.025 / 0.04 / 0.05 | P(CP one-sided 95 % UB < 0.10) at true rate 0.025 / 0.035 / 0.05 | Wilson UB if k = 0.05R |
|---|---|---|---|
| 50 | 0.28 / 0.13 / 0.08 | — | 0.135 |
| 100 | 0.89 / 0.63 / 0.44 | 0.89 / 0.73 / 0.44 | 0.112 |
| 150 | 0.96 / 0.75 / 0.52 | 0.99 / 0.92 / 0.66 | 0.102 |
| 200 | 0.995 / 0.89 / 0.70 | 1.00 / 0.98 / 0.80 | 0.090 |
| 250 | 0.999 / 0.96 / 0.81 | 1.00 / 0.99 / 0.88 | 0.082 |
| **300** | 1.00 / 0.98 / **0.88** | 1.00 / 1.00 / **0.95** | 0.081 |
| 400 | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.98 | 0.076 |

The second criterion is the reverse question: can an inflated rate be detected? This is P(Wilson LB > 0.05 | true rate 0.10):
- 0.55 at R = 100;
- 0.79 at R = 200;
- **0.93 at R = 300**.

**(b) Detection rates.** Wilson half-width:

| R | p = 0.5 | p = 0.8 | p = 0.9 |
|---|---|---|---|
| 100 | 0.096 | 0.078 | 0.060 |
| 200 | 0.069 | 0.055 | 0.042 |
| **300** | **0.056** | 0.045 | 0.034 |
| 400 | 0.049 | 0.039 | 0.030 |

**(c) Recommendation: R = 300 confirmatory replicates.**

Reasons:
- The protocol's actual false-verdict rate is about 0.02–0.03, the conservative case. At R = 300, the validity criterion (one-sided CP upper bound below 0.10) is met with probability ≥ 0.999.
- Even if the true rate were the full nominal 0.05, the criterion is still met with probability 0.95.
- R = 300 detects a doubled FPR (0.10) with probability 0.93.
- Detection rates near 0.5, typical at n_F = 108, are estimated to ±0.056.

CPU cost (≈2.5 s per MLP fit single-threaded, about 10 fits per replicate):
- training: 300 × 10 × 2.5 s = 7,500 s ≈ **2.1 CPU-hours**;
- audit: about 10 audited models per replicate × about 0.3 s at B = 9999 ≈ 15 min;
- total about **2.3 CPU-hours, or about 25–30 min wall with 6 processes**.

R = 200 is the minimum defensible count:
- P(validity criterion met) = 0.80 at a nominal-rate test;
- detection-rate half-width 0.069.

The current config value of 50 replicates **cannot** exclude 0.10: even k = 0.05R gives a Wilson UB of 0.135.

---

## 8. Post-hoc option: min-P family calibration (`logs/50_minp_option.log`)

The statistics, directions and α_U = α_O = 0.025 are unchanged. The only difference is that the family decision is calibrated on the joint permutation distribution (min-P) instead of by Holm.

| Config (real) | Holm UNDER | min-P UNDER | Holm OVER | min-P OVER | Holm any | min-P any |
|---|---|---|---|---|---|---|
| V-REAL ref n_F = 108 | 0.007 | 0.007 | 0.013 | 0.020 | 0.020 [0.007, 0.057] | 0.027 [0.010, 0.067] |
| V-REAL ref n_F = 25 | 0.000 | 0.007 | 0.033 | 0.040 | 0.033 | 0.047 [0.023, 0.093] |
| R3000 ref n_F = 250 | 0.010 | 0.020 | 0.000 | 0.010 | 0.010 | 0.030 [0.010, 0.085] |
| V-REAL orig n_F = 108 | 0.440 | **0.500 [0.421, 0.579]** | 0 | 0 | | |
| V-REAL orig n_F = 50 | 0.153 | 0.233 | 0 | 0 | | |
| V-REAL orig +1 high outlier | 0.207 | 0.273 | 0 | 0 | | |
| V-REAL ref +3 high outliers | 0 | 0 | 0.040 | **0.100 [0.062, 0.158]** | | |
| R3000 orig n_F = 250 | 0.770 | 0.830 | 0 | 0 | | |
| R3000 relabel25 | 0 | 0 | 0.600 | 0.680 | | |
| R3000 relabel10 | 0 | 0 | 0.260 | 0.340 | | |

Holm numbers differ slightly from §4 (0.440 against 0.413), because this run used fresh permutations (B = 1999 Monte Carlo noise on identical losses).

**Trade-off:**
- min-P gains +0.05 to +0.08 power and stays within level on clean nulls.
- It is somewhat **less** robust to injected extreme points (false OVER 0.10 against 0.04 with three outliers), because it is not diluted by a factor of 3.
- **Synthetic part** (1000 trials per row, B = 999, n_F = 108 unless stated):

| Scenario | Holm any-verdict | min-P any-verdict | Holm power (correct direction) | min-P power |
|---|---|---|---|---|
| H0 | 0.032 [0.023, 0.045] | 0.048 [0.036, 0.063] | — | — |
| H0, n_F = 25 | 0.029 [0.020, 0.041] | 0.051 [0.039, 0.066] | — | — |
| H0, log-normal regime | 0.023 [0.015, 0.034] | 0.043 [0.032, 0.057] | — | — |
| H0, F oversamples easy classes | 0.026 | 0.043 | — | — |
| U tail mass ×0.3 | — | — | 0.459 | 0.534 |
| U tail mass ×0.3, n_F = 50 | — | — | 0.224 | 0.310 |
| U body ×0.5 | — | — | 0.885 | 0.916 |
| U mixture (30 % memorised) | — | — | 0.797 | 0.839 |
| U log-normal shift −0.35 | — | — | 0.515 | 0.604 |
| O tail mass ×2.3 | — | — | 0.742 | 0.796 |
| O mixture (15 % pushed up) | — | — | 0.840 | 0.871 |
| O body ×2 | — | — | 0.904 | 0.934 |

**Findings:**
- min-P uses the full α of 0.05: its null rate is ≈ 0.043–0.051, against ≈ 0.023–0.032 for Holm.
- min-P gains 0.03–0.09 in power for every shape.
- Wrong-direction verdicts are ≤ 0.019 in every alternative scenario, for both calibrations.

---

## 9. Synthetic results (`logs/40_summary_synth.log`, `results/synth_rates.csv`)

**Setup.**
- Trials per cell:
  - H0 and H0_logn: 2500;
  - shift scenarios: 2000;
  - all other scenarios: 1000.
- B = 999.
- n_E = n_C = 180.
- Each F class mix is a simple random sample of a stratified train set, except in the imbalance scenarios.
- Rates are one-sided at α = 0.05 for single tests. FAM is the proposed family (0.025 per direction).

### 9.1 Type I error

| Scenario | n_F | MW-s U/O | Cap95-s U/O | HiTail-s U/O | Mean-s U/O | **FAM any-verdict** [Wilson] |
|---|---|---|---|---|---|---|
| H0 | 25 | .045/.049 | .051/.052 | .012/.020 | .052/.048 | **0.032** [0.026, 0.040] |
| H0 | 50 | .045/.038 | .050/.046 | .024/.028 | .048/.044 | **0.027** [0.022, 0.034] |
| H0 | 108 | .046/.049 | .048/.047 | .031/.032 | .049/.047 | **0.034** [0.027, 0.041] |
| H0 | 250 | .054/.049 | .052/.052 | .038/.032 | .051/.047 | **0.030** [0.024, 0.037] |
| H0_logn | 25 | .053/.050 | .044/.053 | .012/.027 | .044/.051 | **0.026** [0.021, 0.033] |
| H0_logn | 108 | .067*/.042 | .059/.050 | .034/.038 | .061/.047 | **0.035** [0.028, 0.043] |
| H0_logn | 250 | .051/.049 | .044/.050 | .030/.034 | .038/.050 | **0.028** [0.022, 0.035] |

\* The H0_logn n_F = 108 MW-s rate of 0.067 (2500 trials) was re-run with an independent seed in `m3_check_logn.py`. That gave 0.0488 [0.0425, 0.0559] (4000 trials). The tail-body regime re-run gave 0.0457 [0.0397, 0.0527]. The original value is a Monte Carlo fluctuation among more than 300 cells. It is reported, not removed.

**Further null checks:**
- KS tests of uniformity, synthetic H0, all n_F: p between 0.14 and 0.86 for MW-s, Cap95-s and Mean-s. HiTail-s is discrete, so its p-values are super-uniform.
- Spearman correlation of the family's p_under values under H0 (n_F = 108):
  - MW–Cap95 0.49;
  - MW–HiTail 0.48;
  - **Cap95–HiTail 0.91**.
- So Cap95 and HiTail are **largely redundant** in the tail-body regime. This partly fails the non-redundancy part of K4, and it is the main reason the Holm family is conservative. It is an argument for the min-P calibration (§8), which adapts to the correlation.

### 9.2 Design and distribution shift (H0 of no membership true)

| Scenario | n_F | Unstrat. MW U / O | Unstrat. FAM (worst direction) | **Stratified FAM U / O** |
|---|---|---|---|---|
| F oversamples easy classes | 108 | **0.370** / 0.001 | 0.148 (U) | **0.015 / 0.015** |
| F oversamples easy classes | 250 | **0.501** / 0.001 | 0.242 (U) | 0.018 / 0.015 |
| F oversamples hard classes | 108 | 0.001 / **0.365** | 0.146 (O) | **0.018 / 0.017** |
| F oversamples hard classes | 250 | 0.001 / **0.518** | 0.248 (O) | 0.017 / 0.017 |
| Covariate shift of non-members (tail ×1.4, body ×1.5), all classes | 108 | 0.837 / 0 | 0.559 (U) | **0.619** / 0.002 |
| Covariate shift of non-members | 25 | 0.428 / 0 | 0.181 (U) | **0.203** / 0.001 |
| Class-conditional shift of non-members (classes 7–9, tail ×2) | 108 | 0.133 / 0.006 | 0.101 (U) | **0.117** / 0.001 |
| Class-conditional shift of non-members | 250 | 0.166 / 0.009 | 0.152 (U) | **0.167** / 0.000 |

**Conclusions:**
- These confirm the real-data results in §3.
- **Stratification makes class-composition differences harmless.** It is exact, whatever the composition.
- **Nothing protects against within-class shifts of the non-member pool, and the inflation grows with n_F.** That is a property of A2, not of a test.

### 9.3 Power: correct direction (FAM = proposed family; single tests at α = 0.05 for comparison)

Under-forgetting alternatives (F lower):

| Alternative | n_F = 25 | n_F = 50 | n_F = 108 | n_F = 250 | Best single test at 108 | Raw mean at 108 |
|---|---|---|---|---|---|---|
| Tail mass ×0.3 | 0.082 | 0.242 | **0.485** [0.454, 0.516] | 0.694 | Cap95-s 0.747 | 0.614 |
| Tail magnitude ×0.3 (same mass) | 0.011 | 0.056 | **0.186** [0.163, 0.211] | 0.403 | Mean-s 0.679 | 0.679 |
| Body ×0.5 | 0.385 | 0.636 | **0.881** [0.859, 0.900] | 0.987 | MW-s 0.984 | 0.054 |
| Mixture: 30 % memorised (loss ×0.05) | 0.327 | 0.527 | **0.818** [0.793, 0.841] | 0.966 | LoTail 0.994 / MW-s 0.949 | 0.148 |
| Log-normal location −0.35 | 0.165 | 0.298 | **0.502** [0.471, 0.533] | 0.749 | MW-s 0.746 | 0.510 |
| Tail mass ×0.3 with 1 high outlier | 0.007 | 0.037 | **0.269** | 0.638 | Cap90-s 0.615 | **0.000** |
| Tail mass ×0.3 with 3 high outliers | 0.001 | 0.007 | **0.071** | 0.473 | Trim10 0.354 | **0.000** |

Over-forgetting alternatives (F higher):

| Alternative | n_F = 25 | n_F = 50 | n_F = 108 | n_F = 250 | Best single test at 108 | Raw mean at 108 |
|---|---|---|---|---|---|---|
| Tail mass ×2.3 | 0.249 | 0.482 | **0.740** [0.712, 0.766] | 0.890 | Cap90-s 0.899 | 0.731 |
| Tail magnitude ×3 (same mass) | 0.045 | 0.043 | **0.046** [0.035, 0.061] | 0.062 | Mean-s 0.651 | 0.651 |
| Body ×2 | 0.369 | 0.674 | **0.905** [0.885, 0.922] | 0.989 | MW-s 0.988 | 0.046 |
| Mixture: 15 % pushed to Exp(1) + 1 | 0.409 | 0.621 | **0.845** [0.821, 0.866] | 0.967 | Trim10 0.974 | 0.951 |
| Log-normal location +0.35 | 0.172 | 0.302 | **0.498** [0.467, 0.529] | 0.708 | MW-s 0.745 | 0.512 |
| Tail mass ×2.3 with 1 low outlier | 0.250 | 0.442 | 0.706 | 0.904 | — | 0.712 |
| Tail mass ×2.3 with 3 low outliers | 0.142 | 0.347 | 0.668 | 0.884 | — | 0.662 |

**Wrong-direction verdicts.** Across every alternative and every n_F, the family's wrong-direction rate was at most **0.026**: U_tailmass with 3 outliers at n_F = 25. Elsewhere it was ≤ 0.016.

### 9.4 Outliers under H0 (synthetic)

| Contamination of F | n_F | FAM UNDER | FAM OVER | Mean-s OVER at 0.05 |
|---|---|---|---|---|
| 1 high (27.63) | 25 / 108 / 250 | 0.003 / 0.009 / 0.011 | 0.039 / 0.022 / 0.024 | 0.352 / 0.140 / 0.081 |
| 3 high | 25 / 108 / 250 | 0.000 / 0.002 / 0.004 | **0.253** / 0.059 / 0.029 | 1.000 / 0.865 / 0.275 |
| 1 low (10⁻⁸) | 25 / 108 / 250 | 0.033 / 0.017 / 0.022 | 0.009 / 0.019 / 0.012 | — |
| 3 low | 25 / 108 / 250 | **0.078** / 0.023 / 0.019 | 0.002 / 0.007 / 0.011 | — |

**Reading:**
- Three extreme points out of 25 are 12 % contamination. The family *should* react to that, and it does.
- At n_F ≥ 108 the influence of three points is small.
- The raw mean flips its verdict on a single point.

### 9.5 Criterion check (pre-specified K1–K7)

| Criterion | Met? | Evidence |
|---|---|---|
| K1 exact level | **Yes** | §2, §9.1. Every null cell is within Monte Carlo error of the nominal level or below it (one fluctuation was re-run). The family is conservative (≈0.03 overall). |
| K2 calibration-only parameters | Yes | By construction: cap and τ come from audit_cal. |
| K3 bounded influence | **Mostly** | One outlier never flips the family. Three outliers at n_F = 25 raise false OVER to 0.25, and three outliers mask under-forgetting (§5, §9.3). |
| K4 shape coverage | **Partly** | Good on tail mass, body, mixtures and log-normal location. **Fails on pure tail-*magnitude* changes:** 0.05–0.19 against 0.65–0.68 for the raw mean. This conflicts directly with K3: beyond the cap, magnitude is discarded by design, and it is indistinguishable from outliers. Cap95 and HiTail are redundant (ρ = 0.91). |
| K5 direction | Yes | Wrong-direction rate ≤ 0.026. |
| K6 cost | Yes | `audit()` at B = 9999 takes about 0.13 s per model (measured). |
| K7 composition robustness | **Yes, stratified only** | §3, §9.2. |

**Decision recorded here, not taken by this role.** The criteria failures are reported, not fixed by swapping statistics. There are two options for the orchestrator, both to be decided before freezing:

- **(i)** Accept the tail-magnitude blind spot as the price of bounded influence. This is the recommended option: a magnitude-only shift above the 95th calibration percentile is exactly the pattern a single outlier produces.
- **(ii)** Add a fourth statistic such as Cap99 (SI ≈ 0.77, violating K3).

Option (ii) would *gain* about 0.5 power on tail-magnitude shapes, at the cost of more outlier sensitivity. Cap99 power with one outlier on real original models was 0.08, against 0.90 clean (V-REAL §4).
