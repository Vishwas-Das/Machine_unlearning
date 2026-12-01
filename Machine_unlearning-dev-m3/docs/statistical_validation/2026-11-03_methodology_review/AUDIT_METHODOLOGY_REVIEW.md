# Methodological review: membership-inference audit (unlearnbench, milestone 2)

Date: 2026-11-03. Status: review only. **No project file has been modified.**
All validation code and logs are in this folder (see §8).

## 0. Scope, independence and evidence status

- **What was reviewed (unchanged code, last modified 2026-10-30):**
  - `src/unlearnbench/audit.py`: loss score, threshold attack, Mann–Whitney (MW) test, Wilson and bootstrap intervals.
  - `src/unlearnbench/data.py`: split construction.
  - `src/unlearnbench/controlled.py`: how the audit is applied and summarised.
  - The exploratory mean-loss permutation test. It is not in the package; the exact code run on the pilot is in `exploratory_perm_test_as_run.py`.
- **Independence:** the lead engineer who wrote the code also carried out this review. To reduce anchoring, a separate reviewer agent was given only the code and the design, not these conclusions. Its findings agree on every major point (§7). This is still not an external review.
- **Evidence status:**
  - Everything in §4 is **exploratory**.
  - The real-model validation (V-REAL) uses `base_seed` 2000, which is disjoint from the pilot (1000) and the planned full run (0).
  - Four test statistics were compared on V-REAL. Choosing one *because* it won there is a selection step, so V-REAL numbers must not be reported as confirmatory.
  - The full run (seed 0) is still unused and can serve as the confirmatory set, provided the primary statistic is fixed beforehand.
- **Conditional scope:** all results are conditional on the digits dataset (1797 images), this MLP, these split sizes (forget 108, audit_eval 180, audit_cal 180) and this design.

## 1. Summary

| Question | Answer | Kind |
|---|---|---|
| Is the audit code correct? | Yes for the core statistics. Minor issues are listed in §6. | software |
| Does each test control its FPR when the model never saw the forget set? | Yes in this design. Measured FPR on 150 reference models: MW 0.040, mean-permutation 0.053, tail test 0.027. All are at or below 0.05 within uncertainty. | statistical (exploratory) |
| Does that hold if the non-member data is distributed differently from the forget set? | **No.** With mild pixel noise on non-members, MW's FPR rises to 0.18; with stronger noise, to 0.72. | statistical |
| Can the pre-specified MW test detect a model that *did* train on the forget set? | **Barely.** Power is 0.087 (13/150). | statistical (exploratory) |
| Can the threshold attack at FPR 0.1 identify members? | **No.** TPR ≈ FPR (0.097 vs 0.095). | statistical (exploratory) |
| Mean-loss permutation test? | Power 0.927, FPR 0.053, but **one extreme forget-sample loss drops its power to 0**. | statistical (exploratory) |
| Data leakage? | None found. Calibration and evaluation splits are used correctly. | software + design |
| Main design bias | A statistic chosen after looking at the pilot, and now after looking at V-REAL. Fix it before the full run. | methodology |

Passing pytest (127 tests) establishes software behaviour only. It does not establish that any of these tests is a valid or useful *auditing* method.

## 2. Current implementation and mathematical formulation

Notation:
- θ: the audited model.
- F: the forget set (n_F = 108). E: audit_eval (n_E = 180). C: audit_cal (n_C = 180).
- ℓ_i = −log max(p̂_θ(y_i | x_i), 10⁻¹²): per-sample cross-entropy loss (`audit.py:26-32`).
- "Member-like" means low loss.

### 2.1 Loss-threshold attack (`audit.py:48-73`)

This is the score-thresholding attack of Yeom et al. (2018), with the threshold calibrated on non-members only.

- **Threshold:** t = ℓ_(k) of C, with k = ⌊α_s(n_C + 1)⌋. Here α_s = 0.1, so k = 18. A sample is flagged as a member if ℓ < t.
- **Guarantee:** for an exchangeable, continuous non-member score, P(ℓ_new < ℓ_(k)) = k / (n_C + 1) = 0.0994. This is the standard order-statistic / split-conformal argument (Vovk, Gammerman & Shafer 2005; Angelopoulos & Bates 2021).
- **The guarantee is marginal over the calibration draw.** Conditional on one calibration set, FPR ~ Beta(k, n_C − k + 1), whose SD is 0.022. Verified in S6: simulated SD 0.0221 against a theoretical 0.0222, and P(FPR > 0.13) = 0.093.
- **Reported quantities:** TPR on F and FPR on E.

### 2.2 Mann–Whitney test (`audit.py:42-45`)

- `scipy.stats.mannwhitneyu(ℓ_F, ℓ_E, alternative="less")`.
- U = Σ_i Σ_j [1(ℓ_Fi > ℓ_Ej) + ½·1(ℓ_Fi = ℓ_Ej)]. At these sample sizes the p-value uses the normal approximation with tie and continuity corrections.
- AUC = 1 − U / (n_F n_E), as implemented in `membership_auc` (`audit.py:35-39`).
- H0 is F_F = F_E (identical distributions). The test is consistent against P(ℓ_F < ℓ_E) ≠ ½. It is not a test of medians or means (Mann & Whitney 1947; Fay & Proschan 2010).

### 2.3 Exploratory mean-loss permutation test (not in the package)

- Statistic: T = mean(ℓ_E) − mean(ℓ_F).
- B = 5000 random permutations of the pooled losses.
- p = (1 + #{T* ≥ T}) / (B + 1). This formula is valid and never zero (Phipson & Smyth 2010).
- H0: the pooled losses are exchangeable. The test is exact for that null. It is **not** a valid test of "equal means" when the variances differ (Romano 1990; Chung & Romano 2013); here that matters only for interpretation, not for FPR under H0.
- Code review found it correct: direction, p-value, RNG use, in-place shuffle on a copy. Its only weakness is that it depends on the working directory.

## 3. Assumptions behind the false-positive guarantee

**A1. Exchangeability of F and E given the audited model.** The FPR validity of all three procedures is randomisation-based (Lehmann & Romano 2005): it comes from the *random assignment* of samples to F and E, not from i.i.d. sampling of a population.

For a reference model the assignment is close to, but **not exactly**, exchangeable:
- Train and the audit pool are stratified by class (`data.py:111,123`), but F is a simple random sample of train (`data.py:133`).
- Given the reference model, retain is fixed, so F's class counts are fixed: F = train minus retain. E has a fixed, proportional class mix.
- Measured: the largest per-class proportion gap between F and E averaged 0.053 (maximum 0.113). The induced shift in the reference's mean forget loss was +0.0001 (SD 0.0117).
- Effect: negligible here, and mildly conservative in direction (the independent reviewer reached the same conclusion analytically). It would matter more on imbalanced data, or in class-dependent settings.
- **The docstring at `audit.py:9-10` ("exchangeable … by construction") overstates this.**

**A2. The non-member pool is distributed like the forget set.** This holds here by construction, because both are random draws from one dataset. A real auditor's non-member data is rarely from the same distribution, and the tests detect *any* distribution difference, not only membership (§4.4).

**A3. The model is held fixed.** Each test is conditional on one trained model. Model-seed variation is part of the experiment-level detection rate, not of the test's error rate (§4.5).

**A4. Continuous scores.** Ties make the threshold rule conservative. No zero or clipped losses appeared in the pilot, but clipped losses of 27.63 do occur for misclassified samples under reference models.

**A5. Replicates are independent given the dataset.** Seeds come from `SeedSequence.spawn`, so the replicates are independent randomisations of the same 1797 images. Wilson intervals are therefore conditional on this dataset. Within a replicate, conditions are **not** independent:
- unchanged_control is the original model;
- the fine-tuned models derive from the original;
- reference_a and reference_b share the same retain set, forget set and audit set.

**A6. What H0 means.** Not rejecting H0 means "no loss-distribution difference detected". It does not mean "forgotten". Similarity of outputs cannot certify the absence of data influence (Thudi et al. 2022), and population-level unlearning MIAs are known to overestimate privacy protection (Hayes et al. 2024).

## 4. Validation experiments (exploratory)

Two experiments were run:
- **V-SYNTH:** synthetic losses with a log-normal body near 10⁻³ and an 11% heavy tail for non-members, matching the pilot's shape. 1000–2000 trials per scenario.
- **V-REAL:** 150 independent replicates, each with its own split, a reference model (retain only, H0 true) and an original model (train including forget, H1 true), using the project's own code and the full-run config.

The tail test counts samples above τ, the 90th percentile of the model's audit_cal losses, and applies a one-sided Fisher exact test. All tests are one-sided at α = 0.05.

Brackets are Wilson 95% intervals.

### 4.1 False-positive rate under H0

| Test | V-SYNTH (n_F = 108) | V-SYNTH (n_F = 25) | V-REAL reference models (150) | KS test that p-values are uniform (V-REAL) |
|---|---|---|---|---|
| MW | 0.047 [0.039, 0.057] | 0.048 | 0.040 [0.018, 0.085] | p = 0.28 |
| Mean permutation | 0.051 [0.042, 0.062] | 0.050 | 0.053 [0.027, 0.102] | p = 0.20 |
| Mean permutation, stratified by class | — | — | 0.053 [0.027, 0.102] | p = 0.71 |
| Tail Fisher | 0.037 | 0.013 | 0.027 [0.010, 0.067] | p = 0.001 (conservative, discrete) |

- The threshold attack on reference models gives TPR on F of 0.098 (SD 0.035) and FPR on E of 0.095 (SD 0.027), against a nominal 0.0994. **The calibration is correct.**
- With 150 replicates, the false-positive rate is known only to within about ±0.035, so these results cannot distinguish 0.05 from 0.08.

### 4.2 Power

| Test | V-REAL original model | Synthetic: tail 0.02 vs 0.11 | Synthetic: body shift only (×0.5) |
|---|---|---|---|
| MW | **0.087** [0.051, 0.143] | 0.346 | 0.980 |
| Mean permutation | 0.927 [0.873, 0.959] | 0.799 | 0.053 |
| Mean permutation, stratified | 0.907 [0.849, 0.944] | — | — |
| Tail Fisher | 0.487 [0.408, 0.566] | 0.806 | 0.052 |
| Threshold attack at FPR 0.1 | TPR 0.097 ≈ FPR | — | — |

**Why:**
- For this well-generalising model, members and non-members have the **same median loss** (about 10⁻³). The membership signal is **absence of high-loss samples** among members:
  - original model: maximum forget loss 1.06, median of maxima 0.23;
  - reference model: 49 of 150 replicates contain a forget loss above 5.
- Rank and low-tail statistics are built for location or body shifts and miss this. In the synthetic body-shift scenario the pattern reverses: MW 0.98, mean test 0.05.
- **No single statistic is uniformly most powerful**; which one wins depends on where the signal lies. Choosing the statistic needs a principled, pre-registered justification.

### 4.3 Sample size (power on V-REAL original models; FPR stayed at or below about 0.067 throughout)

| \|F\| | MW | Mean permutation | Tail Fisher |
|---|---|---|---|
| 25 | 0.100 | 0.220 | 0.080 |
| 50 | 0.107 | 0.580 | 0.280 |
| 108 | 0.087 | 0.927 | 0.487 |

Small forget sets are essentially unauditable with these statistics.

### 4.4 Robustness

**One extreme forget loss** (one value set to 27.63):

| Test | Power, original model (V-REAL) | Power (V-SYNTH) | FPR, reference model (V-REAL) |
|---|---|---|---|
| Mean permutation | 0.927 → **0.000** | 0.799 → **0.000** | 0.000 |
| MW | 0.087 → 0.067 | 0.346 → 0.326 | — |
| Tail Fisher | 0.487 → 0.373 | 0.806 → 0.672 | — |

- A single high-loss forget sample masks the mean test entirely. A cap equal to the maximum calibration loss restores power without outliers (0.920) but not with one (0.067). A cap at the 99th calibration percentile gives 0.893 without and 0.293 with an outlier.
- **This is an exploitable failure mode:** an unlearning method that drives a single forget sample to very high loss would "pass" the mean test.

**Distribution shift** (non-member pool shifted; H0 of no membership is *true*):

| Shift | MW FPR | Mean permutation FPR | Tail Fisher FPR |
|---|---|---|---|
| Gaussian pixel noise σ = 1 (pixel scale 0–16) | **0.180** | 0.047 | 0.047 |
| Gaussian pixel noise σ = 2 | **0.720** | **0.233** | **0.193** |
| Non-member pool limited to the 5 hardest classes | **0.367** | 0.093 | 0.113 |

**Every test here is a two-sample distribution test. Its validity as a membership audit rests entirely on A2.**

**One-sided blind spot ("Streisand effect"):** if members have *more* high-loss samples (tail 0.25 vs 0.11), all one-sided tests reject at rates of 0.000–0.001. An over-forgetting method is indistinguishable from a perfect retrain.

### 4.5 Model-seed sensitivity (10 splits × 5 seeds)

- **Reference models:** the decision never changed across seeds; the SD of log₁₀ p was 0.04–0.08.
- **Original models:** the decision changed across seeds in 2/10 replicates for the mean test and 3/10 for the tail test (SD of log₁₀ p 0.22–0.25).
- Single-model audit verdicts near the threshold are therefore seed-dependent. Experiment-level detection rates must average over seeds *and* splits, as the design already does.

### 4.6 Interval methods

The percentile bootstrap of the mean undercovers at small n:

| Data | n = 5 | n = 50 |
|---|---|---|
| Normal | 0.834 | 0.943 |
| Log-normal | 0.707 | 0.893 |

Target coverage is 0.95. **The pilot's "95% CIs" (n = 5) reported earlier should be read as descriptive only.** Wilson intervals are appropriate for rates (Wilson 1927; Brown, Cai & DasGupta 2001).

## 5. Leakage and bias review

- **Calibration and evaluation are used correctly.**
  - The threshold comes from audit_cal only (`controlled.py:269`) and is applied to F and E.
  - MW and the permutation test use F and E only.
  - The test split is never used by the audit.
  - No model trains on test or audit data (`controlled.py:224`), and reference models never train on F (`controlled.py:226`).
- **Selection bias.**
  - The mean test was proposed after looking at the pilot. Four statistics were then compared on V-REAL.
  - Both stages reuse the same 1797 images, with fresh randomisation.
  - pilot_a and pilot_b share `base_seed` 1000. They are a reproducibility rerun, not two pilots.
  - Remedy: fix the primary statistic and its parameters in config *before* running base_seed 0, and report every other statistic as secondary.
- **Reporting bias risks in `summarize`.**
  - `validation.sample_attack_fpr_on_audit_eval` (`controlled.py:355`) reports FPR on non-members for every condition. That only confirms calibration. The relevant null check is the reference model's attack TPR on F, which is computed but not surfaced.
  - `detection_rate_on_present` (`controlled.py:354`) lists original and unchanged_control as if they were separate evidence; they are the same model.
  - reference_a and reference_b must not be pooled into 2N trials, because they share the same samples.

## 6. Software findings (correctness, not validity)

| Severity | Location | Finding |
|---|---|---|
| Medium | `controlled.py:224,226` | Leakage guards are bare `assert` statements and are skipped under `python -O`. Use an explicit `raise`. |
| Medium | `controlled.py:326-329` | `summarize` crashes if no replicate succeeds (`cond_rows[0]`, `wilson_interval(0, 0)`). |
| Low | `audit.py:3,9-10` | The docstring cites a missing `docs/METRICS.md` and overstates exchangeability. |
| Low | `audit.py:35-39` | `membership_auc` builds an n_F × n_E matrix. Fine here, but quadratic memory; a rank formula would avoid it. |
| Low | `controlled.py:317` | Percentile bootstrap used at any n, including the n = 5 pilot (§4.6). |
| Info | Exploratory script | Correct. Depends on the working directory. Not part of the package or its tests. |

No bug affecting the reported pilot numbers was found.

## 7. Agreement with the independent reviewer

The independent reviewer reached these points without seeing this report's conclusions:
- FPR control looks sound and, if anything, conservative;
- the class-composition mismatch exists but is conservative;
- power is low because the medians are equal and only the tails differ;
- the one-sided test has a blind spot;
- the validation block reports the wrong quantity;
- within-replicate conditions are dependent, and the bootstrap undercovers at n = 5;
- the selection risk;
- the permutation code is correct;
- the mean statistic is fragile to outliers;
- the bare asserts and the zero-replicate crash.

There were no disagreements. This report adds the measured magnitudes (§4) and the distribution-shift results, which the reviewer did not test.

## 8. Reproducing the validation

All scripts are in this folder and only *read* project code. From this folder:

```
V:/PROJECTS/Projects_5th_sem/AIML_PROJECT/.venv/Scripts/python val_synth.py          # ~12 min, writes nothing
V:/PROJECTS/Projects_5th_sem/AIML_PROJECT/.venv/Scripts/python val_real_train.py     # ~6.5 min (6 processes), writes real/rep*.npz
V:/PROJECTS/Projects_5th_sem/AIML_PROJECT/.venv/Scripts/python val_real_analyze.py   # ~3 min
V:/PROJECTS/Projects_5th_sem/AIML_PROJECT/.venv/Scripts/python -c "import runpy; runpy.run_path('val_real_followup.py', run_name='__main__')"
```

- Logs: `val_synth.log`, `val_real_train.log`, `val_real_analyze.log`, `val_real_followup.log`.
- Seeds: synthetic 20261103; V-REAL `base_seed` 2000; permutation RNG 7; noise RNG `[2000, r, 99]`.
- V-REAL fits ran with BLAS limited to one thread, so models may not be bit-identical to project runs.

## 9. Recommended improvements, by priority (none implemented; awaiting approval)

1. **Pre-register the primary statistic before the full run** (required).
   - Write the primary model-level test and its exact parameters into the config before running base_seed 0. Keep MW as the originally pre-specified secondary test. Report every statistic, with V-REAL labelled exploratory.
   - No candidate dominates:
     - the mean test has the highest power (0.93) but is defeated by one outlier;
     - the tail test is robust (0.37–0.49) but weaker;
     - MW is powerless here.
   - Suggested options:
     - (a) primary = capped mean test with the cap set from audit_cal, plus tail Fisher as a pre-specified robustness check; or
     - (b) both tests, with a Holm correction (Holm 1979) and a decision rule of "flag if either rejects".
2. **Add a two-sided or over-forgetting check** (§4.4), e.g. a test that forget losses are *higher* than non-member losses, reported separately.
3. **Correct what the summary reports.**
   - Surface the reference model's attack TPR on F and the full reference p-value distribution, with a uniformity check.
   - Don't count unchanged_control as independent evidence, and never pool reference_a with reference_b.
   - Use t- or BCa intervals (Efron & Tibshirani 1993) or label small-n intervals descriptive.
   - Report the attack's TPR at several false-positive rates, or a full ROC, not only FPR 0.1 (Carlini et al. 2022).
4. **State the distribution-shift limitation prominently.** The audit is valid only when the non-member pool matches the forget set's distribution. Optionally add a pre-specified shift-sensitivity condition, like §4.4, to the experiment.
5. **Make the null exact.** Either draw the forget set stratified by class, or use a class-stratified permutation or van Elteren test (van Elteren 1960). Cheap; it matters little on digits but would on imbalanced data.
6. **Software fixes** (§6): explicit `raise` instead of asserts, a robust `summarize`, a corrected docstring, a written `docs/METRICS.md`, a rank-based AUC.
7. **Research direction, later:** per-example, difficulty-calibrated attacks (Watson et al. 2022; LiRA, Carlini et al. 2022) and unlearning-specific per-sample attacks (Hayes et al. 2024). These need shadow models, and they raise the conceptual issue that an auditor able to retrain on retain could simply retrain (Thudi et al. 2022).

## 10. References

Checked online on 2026-11-03 (title, authors and venue confirmed):
- Hayes, Shumailov, Triantafillou, Khalifa, Papernot (2024). *Inexact Unlearning Needs More Careful Evaluations to Avoid a False Sense of Privacy.* arXiv:2403.01218. (Published venue not checked.)
- Thudi, Jia, Shumailov, Papernot (2022). *On the Necessity of Auditable Algorithmic Definitions for Machine Unlearning.* USENIX Security 2022, pp. 4007–4022.
- Watson, Guo, Cormode, Sablayrolles (2022). *On the Importance of Difficulty Calibration in Membership Inference Attacks.* ICLR 2022.
- Chung, Romano (2013). *Exact and asymptotically robust permutation tests.* Annals of Statistics 41(2):484–507.
- Fay, Proschan (2010). *Wilcoxon–Mann–Whitney or t-test? On assumptions for hypothesis tests and multiple interpretations of decision rules.* Statistics Surveys 4:1–39.
- Phipson, Smyth (2010). *Permutation P-values Should Never Be Zero.* Statistical Applications in Genetics and Molecular Biology 9(1), article 39.
- van Elteren (1960). *On the combination of independent two-sample tests of Wilcoxon.* Bulletin of the International Statistical Institute 37:351–361.

Standard references, not re-checked online:
- Yeom, Giacomelli, Fredrikson, Jha (2018), IEEE CSF.
- Shokri, Stronati, Song, Shmatikov (2017), IEEE S&P.
- Carlini, Chien, Nasr, Song, Terzis, Tramèr (2022), *Membership Inference Attacks From First Principles*, IEEE S&P.
- Mann, Whitney (1947), Annals of Mathematical Statistics.
- Romano (1990), JASA.
- Lehmann, Romano, *Testing Statistical Hypotheses* (3rd ed., 2005).
- Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World* (2005).
- Angelopoulos, Bates (2021), *A Gentle Introduction to Conformal Prediction*, arXiv:2107.07511.
- Wilson (1927), JASA.
- Brown, Cai, DasGupta (2001), Statistical Science.
- Efron, Tibshirani, *An Introduction to the Bootstrap* (1993).
- Holm (1979), Scandinavian Journal of Statistics.
