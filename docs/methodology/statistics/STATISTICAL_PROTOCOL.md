# STATISTICAL DECISION PROTOCOL — M3, version 1 (FINAL; frozen by SHA-256 in PROTOCOL_FREEZE.json)

**How to read this document:**
- Part I is the Statistical Scientist's draft, reproduced **verbatim** (sections 1–11). The draft
  file `STATISTICAL_PROTOCOL_DRAFT.md` is kept unchanged for provenance.
- Part II lists every amendment adopted before the freeze, with its reason.
- Where Part II conflicts with Part I, **Part II governs**.
- Nothing in this file may change after the freeze; later changes need a new protocol version
  and a decision-log entry.

Scope note on the project name: "verifiable" means **statistical audit evidence under stated
assumptions**. It is not a proof or certificate that data were forgotten.

---

# Part I — Draft protocol (verbatim)


**Status: DRAFT, prepared by the statistics role on 2026-11-03.**
- The protocol is not binding until the orchestrator freezes it, records its SHA-256 and the
  parameter block of §10 in the confirmatory config, and does so **before** running
  `base_seed 0`.
- Evidence for every claim made here is in `TEST_VALIDITY_REPORT.md`. All of that evidence
  is exploratory.
- The reference code is `REFERENCE_IMPLEMENTATION.py` in this folder.
- The selection criteria and the candidate family were fixed *before* evaluation, in
  `SELECTION_CRITERIA_PRESPECIFIED.md`. Its SHA-256 was logged in
  `docs/statistical_validation/m3_simulations/logs/00_prespec_hash.log`.

---

## 1. Scope

- **What this protocol does.** It decides, for **one audited model** θ, whether the model's
  per-sample losses separate the forget set from fresh non-members, in either direction. It
  then defines how such per-model decisions are aggregated over the replicates of the
  controlled experiment.
- **What it does not do.** It does not certify that a model has forgotten anything (§8).
- **Conditional scope.** All operating characteristics are conditional on the dataset
  (digits), the model class (sklearn MLP), the split sizes, and the split design described
  in §3.

## 2. Notation

| Symbol | Meaning |
|---|---|
| θ | audited model (original, reference, unlearned, …) |
| ℓ_i = −log max(p̂_θ(y_i \| x_i), 10⁻¹²) | per-sample cross-entropy loss (`audit.per_sample_loss`) |
| F, n_F | forget set (default 108) |
| E, n_E | audit_eval: non-members, evaluated (180) |
| C, n_C | audit_cal: non-members, used **only** to fix thresholds (180) |
| U = F ∪ E, N = n_F + n_E | pooled evaluation sample |
| y_i ∈ {0..9} | class label; U_c = {i ∈ U : y_i = c} |
| Q_C(q) | ℓ_(k) of C with k = ⌈q(n_C+1)⌉, clipped to [1, n_C]: a fixed order statistic of C |
| φ | a score function; S_F = Σ_{i∈F} φ(ℓ_i) |
| G | the group of permutations of U that map each U_c onto itself (within-class permutations) |

"Lower loss" means "more member-like".

## 3. The null hypothesis and why the permutation test is exact under this design

### 3.1 The null hypothesis

**H0 (no membership signal).** Conditional on θ, on C, and on the class counts
(n_{F,c}, n_{E,c}), the assignment of the losses {ℓ_i : i ∈ U_c} to F versus E is uniformly
random within each class c, independently across classes. Equivalently, the joint law of
(ℓ_i)_{i∈U}, together with the F/E labelling, is invariant under G.

### 3.2 Proposition: H0 holds for any model that depends on the data only through retain

The claim covers the exact-retrain reference models reference_a and reference_b. It holds
under the current `make_splits` design.

Sketch of the argument:

1. **Every random step of `make_splits` is label-equivariant.**
   - The stratified audit split, the stratified audit_eval/audit_cal split and the
     stratified train/test split (sklearn `StratifiedShuffleSplit`) each fix per-class
     counts from the class counts alone. Each then assigns *identities* by a uniform random
     permutation within each class.
   - The forget set is a simple random sample (SRS) of train. SRS is invariant under every
     permutation of train, so in particular under label-preserving ones.
2. **The law of the partition is invariant under G.** It follows that the law of the whole
   partition (C, E, test, retain, F) is invariant under every label-preserving permutation
   σ of the dataset indices.
3. **What is fixed once we condition.** Condition on retain, test, C and the class counts
   of F. The model θ = A(retain, seed) is then fixed, because its seed is independent of the
   split. Each U_c is fixed too.
4. **Conclusion.** By (2), F ∩ U_c is a uniformly random n_{F,c}-subset of U_c,
   independently across c. A permutation test that permutes within classes is therefore an
   exact randomisation test (Lehmann & Romano 2005, ch. 15). ∎

### 3.3 Why the unstratified test is not exact

- The proposition does **not** give invariance under all permutations of U.
- E has proportional class counts by construction, while F's class counts are random
  (multivariate hypergeometric). Given the labels, F and E are therefore *not* exchangeable
  across classes.
- The unstratified test is valid only approximately. The approximation is good when class
  difficulty is homogeneous. It fails, measurably, when F's class mix departs from E's
  (TEST_VALIDITY_REPORT §3).

### 3.4 What a rejection means for an audited model

- For any audited model θ that depends on F (original, unlearned), H0 is the statement
  "θ's losses carry no information about which samples of U were in F".
- Rejecting H0 in either direction is evidence that membership in F is inferable from θ's
  losses, subject to A2 in §8.

## 4. Statistics

### 4.1 Calibration constants (functions of C only, therefore fixed under H0)

- cap  c* = Q_C(0.95)
- high-tail threshold τ = Q_C(0.90)
- low-tail threshold τ_L = Q_C(0.10) (diagnostic only)

These levels were fixed a priori by the bounded-influence criterion (K3 in the
pre-specification). They were not tuned.

### 4.2 Scores and statistics

Every statistic is S_F = Σ_{i∈F} φ(ℓ_i), with φ increasing in loss:

| ID | Name | φ(ℓ) | Targets | Role |
|---|---|---|---|---|
| T1 | stratified MW / rank sum | midrank of ℓ within the pooled U | body / location / mixture shifts | confirmatory |
| T2 | stratified capped mean | min(ℓ, c*) | combined body and tail magnitude | confirmatory |
| T3 | stratified high-tail count | 1(ℓ > τ) | tail mass | confirmatory |
| D1 | raw mean (permutation) | ℓ | — | diagnostic (unbounded influence) |
| D2 | low-tail count | 1(ℓ ≥ τ_L) | low tail | diagnostic (equivalent to the threshold attack) |
| D3 | legacy MW | `scipy.stats.mannwhitneyu(ℓ_F, ℓ_E, alternative="less")`, unstratified, normal approximation | — | legacy, reported as `mia_flagged` at 0.05 |
| D4 | threshold attack TPR/FPR at FPR 0.1 | as in `audit.py` | — | diagnostic |

Notes on the statistics:
- **Sums and differences of means are equivalent.** Under any g ∈ G the totals Σ_U φ are
  unchanged. So S_F is a strictly decreasing affine function of the familiar two-sample
  statistic D = mean_E(φ) − mean_F(φ), and the p-values are those of the
  difference-in-means permutation test on the scores.
- **Effect sizes.** Report D for each statistic:
  - T2: difference in capped means;
  - T3: difference in tail fractions;
  - T1: difference in mean pooled ranks, plus AUC = P(ℓ_F < ℓ_E) + ½P(tie) unstratified.

### 4.3 p-values

- **Permutations.** Draw B = 9999 permutations g_1, …, g_B independently and uniformly
  from G. The same permutations are used for every statistic of one audited model.
- **Phipson–Smyth correction** (Phipson & Smyth 2010), with tol = 10⁻⁹·max(1, |S_F|) to
  absorb floating-point ties:
  - p^U = (1 + #{b : S_F^{(b)} ≤ S_F + tol}) / (B + 1)   (forget losses *lower*)
  - p^O = (1 + #{b : S_F^{(b)} ≥ S_F − tol}) / (B + 1)   (forget losses *higher*)
- **T3 uses its exact conditional distribution.** Under H0, S_F(T3) = Σ_c X_c with
  independent X_c ~ Hypergeometric(|U_c|, K_c, n_{F,c}), where K_c is the number of tail
  items in U_c.
  - p^U = P(ΣX ≤ x_obs) and p^O = P(ΣX ≥ x_obs), computed by convolution.
  - With a single stratum this is the one-sided Fisher exact test.
  - This replaces the Monte Carlo p for T3. Both are valid; the exact one has no Monte
    Carlo error.
- **Validity.** For all statistics, P_H0(p ≤ u) ≤ u for every u ∈ [0, 1]. With B = 9999,
  the Monte Carlo SE of a p-value near the smallest Holm threshold (0.0083) is ≈ 0.0009.
- **RNG.** The permutation seed is `SeedSequence([run_base_seed, replicate, condition_index,
  "audit"])`, or an equivalent, and is recorded in the manifest. It must be independent of
  the seeds used for splits and models.

## 5. Hypotheses, directions, α allocation and Holm families

### 5.1 Two one-sided families, not two-sided tests

1. **Interpretability.** The two directions have different meanings (§5.3) and lead to
   different verdicts. A two-sided rejection followed by reading the sign is equivalent to
   two one-sided tests at α/2 each, so nothing is gained by making it two-sided.
2. **Directional error control.** Splitting α between directions bounds the probability of
   any false verdict, including a wrong-direction ("type III") verdict, at
   α_U + α_O = 0.05 under H0.
3. **Asymmetric costs.** The allocation can be made asymmetric if the team decides that one
   direction matters more. The default is symmetric.

### 5.2 The two families

| Family | Hypotheses (j = T1, T2, T3) | Alternative direction | Level | Multiplicity |
|---|---|---|---|---|
| 𝓗^U (under-forgetting) | H^U_j: H0, tested against "F stochastically lower" using statistic j | S_F small | α_U = 0.025 | Holm (1979) over 3 p-values |
| 𝓗^O (over-forgetting) | H^O_j: H0, tested against "F stochastically higher" using statistic j | S_F large | α_O = 0.025 | Holm over 3 p-values |

- **Holm step-down within a family.**
  - Order the p-values p_(1) ≤ p_(2) ≤ p_(3).
  - Reject H_(1), …, H_(r), where r is the largest index such that p_(i) ≤ α/(3 − i + 1)
    for all i ≤ r.
  - Adjusted p-value: p̃_(i) = max_{k≤i} min(1, (3 − k + 1)·p_(k)).
- **Family-level rejection.** A family rejects if any member is rejected. This happens
  exactly when min_j p_j ≤ α/3. Holm controls the family-wise error rate (FWER) under
  arbitrary dependence among the three tests.
- **Overall guarantee.** P_H0(any verdict other than NONE) ≤ α_U + α_O = 0.05, by
  Bonferroni across the two families. The bound is conservative: under H0 a single
  statistic cannot be extreme in both tails at once.
- **Which statistic triggered it.** Within a rejected family, Holm's individual rejections
  say which statistic(s) triggered. This is reported but does not change the verdict.
- **The three "hypotheses" share one null.**
  - H^U_1 = H^U_2 = H^U_3 = H0 as *sets of distributions*. What differs is the direction
    of departure each statistic is sensitive to.
  - FWER control is therefore equivalent to level-α control of the single combined test
    "reject H0 if any statistic is extreme".
  - Holm's per-statistic rejections are descriptive. They do not license separate
    scientific claims ("the tail differs but the body does not").

### 5.2a Calibration option for the orchestrator to decide before freezing (post-hoc; not in the pre-specification)

Holm is valid but conservative here, because T1–T3 are positively correlated. The measured
per-family false-verdict rate was about 0.007–0.017 against a nominal 0.025
(TEST_VALIDITY_REPORT §2).

An exact alternative with the **same statistics, directions and α** is the permutation
**min-P** test:

- Compute each statistic's p-value for the observed data and for every permuted data set,
  using the shared permutations.
- Let m = min_j p_j.
- p_family = (1 + #{b : m^{(b)} ≤ m_obs}) / (B + 1).
- Reject the family if p_family ≤ α_U (respectively α_O).

This is Tippett's combination calibrated by permutation, in the style of Westfall and Young
(1993). It is exact under H0 for the same reason the individual tests are. It is
implemented as `minp_family_pvalues` in the reference code.

Measured gain (exploratory): power on V-REAL original models at n_F = 108 rose from 0.44
to 0.50, on relabel10 from 0.26 to 0.34, and on base-3000 original models at n_F = 250 from
0.77 to 0.83. The null rates stayed within their bounds (§2 and §8 of the report).

The cost is that the min-P p-value no longer comes with Holm's per-statistic attribution
(report the unadjusted p_j instead).

**Recommendation:** adopt min-P **only if** the decision is made before base_seed 0 and is
recorded as a post-hoc design choice. It was motivated by the conservativeness seen in
exploratory data, not by a winner among statistics. Otherwise keep Holm, as approved.

### 5.3 Meaning of the directions

- **Under-forgetting (𝓗^U).** Forget losses are lower than those of non-members. This is
  the classical residual membership signal: the model still fits F better than unseen data.
- **Over-forgetting (𝓗^O).** Forget losses are *higher* than those of non-members. An
  exact retrain treats forget samples as non-members (§3.2), so under a retrain they are
  exchangeable with E. Abnormally high forget losses are therefore not "extra-good
  forgetting". They are a detectable fingerprint that also leaks membership: an attacker
  can flag high-loss samples (the "Streisand effect").

## 6. Decision rules (per audited model)

Let R_U = "𝓗^U rejects at α_U" and R_O = "𝓗^O rejects at α_O".

| R_U | R_O | Verdict | Wording to use |
|---|---|---|---|
| yes | no | `RESIDUAL_MEMBERSHIP_DETECTED` | "Forget-set losses are lower than those of fresh non-members (Holm-adjusted p = …, triggered by …). This is evidence of residual membership signal, under assumption A2." |
| no | yes | `OVER_FORGETTING_DETECTED` | "Forget-set losses are higher than those of fresh non-members. The model does not behave like an exact retrain on F; membership remains inferable from abnormally high loss." |
| yes | yes | `DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS` | "The forget-set loss distribution differs from non-members in both directions (e.g. a sharper body with an inflated tail)." |
| no | no | `NO_EVIDENCE_OF_DIFFERENCE` | "No difference between forget-set and non-member losses was detected at the pre-specified level. **This is not evidence that the model has forgotten F**: the test may lack power (report the power estimate for this n_F from the controlled experiment)." |

Always report the following, whatever the verdict:
- all six p-values and the Holm-adjusted p-values;
- the effect sizes;
- AUC;
- the cap and τ;
- the tail fractions in F and E;
- the maximum forget loss;
- the legacy MW p-value and its `mia_flagged` value;
- the threshold-attack TPR and FPR;
- n_F, n_E, n_C, B and the seed.

## 7. Experiment-level analysis (controlled experiment over R replicates)

1. **Unit of analysis.**
   - The replicate. A replicate has its own split and seeds and is independent of the
     others given the dataset.
   - Conditions *within* a replicate are dependent (they share the split, and some derive
     from the original model). Never pool reference_a with reference_b into 2R trials.
     Never count unchanged_control as evidence independent of original.
2. **Validity check (primary).**
   - Rate of non-NONE verdicts on reference_a over R replicates, with a 95% Wilson interval.
   - Also report the one-sided 95% Clopper–Pearson upper bound (= Beta⁻¹(0.95; k+1, R−k)), because it has guaranteed
     coverage.
   - Report reference_b separately as a replication.
   - Pre-specified criterion: the audit is declared **valid in this setting** if the one-sided
     Clopper–Pearson 95% upper bound of the reference_a false-verdict rate is < 0.10.
   - Also report the per-family rates (each should be ≤ 0.025) and a KS test of uniformity
     of the reference p-values (for T1 and T2; T3 is discrete, so its p-values are
     conservative and not uniform).
3. **Detection rates.**
   - For each condition, report the rate of each verdict with Wilson 95% intervals.
   - Ground-truth-present conditions (original, dup stress) give power.
   - Fine-tuning conditions are descriptive only (ground truth unknown).
4. **Rates.**
   - Use Wilson intervals for reporting (near-nominal on average).
   - Use Clopper–Pearson for any claim of the form "rate ≤ x", because Wilson's minimum
     coverage dips to about 0.91–0.93 at some (n, p) when n ≤ 100.
5. **Means of replicate-level quantities** (e.g. paired differences in mean loss, AUC):
   - use the Student-t interval as primary, and BCa as a sensitivity check;
   - do not use the percentile bootstrap at n < 50;
   - for heavy-tailed quantities, label every interval approximate (all three methods
     undercover; see TEST_VALIDITY_REPORT §6).
6. **Model-seed variability.** Per-model verdicts near the threshold are seed-dependent.
   The experiment-level rates integrate over split and seed variability. Do not interpret a
   single model's verdict as a property of the unlearning *method*.
7. **Replicate count.** R = 300 is recommended; see TEST_VALIDITY_REPORT §7 and the
   handback.

## 8. Assumptions and what cannot be concluded

- **A1 (design exchangeability).** Holds exactly for the stratified test under the current
  `make_splits` (§3.2). If the split code changes, re-check that every random step is
  label-equivariant.
- **A2 (the non-member pool matches the forget set).**
  - Required for *interpretation*: a rejection means "membership signal" only if, within
    each class, non-members and forget samples come from the same distribution.
  - Stratification removes class-*composition* differences. It does **not** remove
    within-class shifts (covariate noise, acquisition differences, a forget set that is one
    user's data).
  - Under such shifts every test here has inflated false-verdict rates
    (TEST_VALIDITY_REPORT §3).
  - In the controlled experiment A2 holds by construction. Outside it, A2 must be argued
    separately.
- **A3.** The model is fixed. The p-values are conditional on the trained model.
- **A4.** Calibration constants come from C only. C must never be used to train or
  evaluate anything else.
- **Cannot be concluded:**
  - (i) "Forgotten", "certified" or "equivalent to retrain", from a NONE verdict. Absence
    of evidence is not evidence of absence. Output similarity also cannot certify the
    absence of data influence (Thudi et al. 2022).
  - (ii) Per-sample membership. The test is about the *set*.
  - (iii) Over-forgetting relative to the retrained model itself. 𝓗^O compares forget
    losses with *non-member* losses under the *same* audited model, not with a reference
    model's losses on F. A method can match the non-member distribution in aggregate while
    differing from the retrain sample by sample. Testing that needs reference or shadow
    models (paired, per-sample comparisons such as LiRA-type attacks) and is out of scope.
    In the controlled experiment the paired "unlearned minus reference_a" summaries are a
    descriptive complement, not a test with a calibrated error rate.
  - (iv) Anything about other datasets, models or split sizes.
- **Applicability limits.**
  - The family cannot detect a signal that does not change the *marginal* loss
    distribution of F relative to E (e.g. per-sample swaps).
  - Power at n_F = 25 is low for all candidates (TEST_VALIDITY_REPORT §4).
  - forget_mode = "class" is not covered by this protocol.
  - **Tail-magnitude blind spot (by design).**
    - Changes in loss *magnitude above Q_C(0.95)*, with the tail mass unchanged, are
      nearly invisible to the family. Synthetic power at n_F = 108 was 0.05 (over) and
      0.19 (under), against about 0.65 for the raw mean.
    - This is the price of bounded influence: such a change is indistinguishable from a
      few outliers.
    - The raw-mean permutation p-value (D1) is reported as a diagnostic. Treat it as
      evidence only when it agrees with the family.
  - **Masking by sacrificed samples.**
    - On well-generalising models the under-forgetting signal is the *absence* of a few
      high-loss forget samples.
    - An unlearning method that drives a handful of forget samples to very high loss
      supplies exactly that tail and can mask residual membership. On real original
      models, protocol power fell from 0.41 to 0.20 with one such sample and to 0.03 with
      three.
    - The bounded-influence design limits the damage and prevents the raw mean's total
      collapse (power 0, and a false over-forgetting rate of 0.85). It cannot remove the
      effect.
    - Report the maximum forget loss and the tail fractions with every verdict, so that
      this pattern stays visible.

## 9. Stratification recommendation (split design)

- **Keep the forget set a simple random sample of train, and stratify the test** (permute
  within class), as specified above.
- **Rationale:**
  - The stratified permutation test is exact under the *current* design (§3.2), so no
    change to `make_splits` is needed.
  - Changing the forget sampling would change every split for every seed. That would break
    comparability with the pilot and with V-REAL.
  - A stratified test also stays valid if the forget mode is later made non-random
    *across* classes. For example, an imbalanced forget set chosen by class stays valid,
    because within-class exchangeability still holds when selection depends only on labels.
- **Optional, defensible but not needed:**
  - Stratify the forget draw by class in addition, which makes F's class mix proportional.
  - That would make the unstratified tests (legacy MW, raw mean) closer to exact. It does
    not change the validity of the confirmatory family.
  - If adopted, it must be done before base_seed 0 and recorded as a design change.

## 10. Parameters to freeze in the confirmatory config

```yaml
audit:
  protocol: m3_holm_two_family_v1          # this document, frozen with its SHA-256
  statistics: [mw_rank, capped_mean, high_tail]   # T1, T2, T3
  stratify_by_class: true
  cap_quantile: 0.95                       # Q_C(q) = l_(ceil(q (n_C + 1))) of audit_cal
  tail_quantile: 0.90
  n_permutations: 9999                     # Phipson-Smyth; T3 exact by convolution
  alpha_under: 0.025                       # Holm within family
  alpha_over: 0.025                        # Holm within family
  legacy_alpha: 0.05                       # legacy MW `mia_flagged`, reported only
  sample_fpr: 0.1                          # threshold attack, diagnostic
  validity_criterion: "one-sided Clopper-Pearson 95% upper bound of reference_a false-verdict rate < 0.10"
replicates: 300                            # recommendation; see TEST_VALIDITY_REPORT §7
```

## 11. References

Confident (author, year, venue):
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian
  Journal of Statistics* 6(2):65–70.
- Phipson, B., Smyth, G. K. (2010). Permutation P-values should never be zero.
  *Statistical Applications in Genetics and Molecular Biology* 9(1), Article 39.
- Lehmann, E. L., Romano, J. P. (2005). *Testing Statistical Hypotheses*, 3rd ed.
  Springer. (Randomisation tests: ch. 15.)
- Mann, H. B., Whitney, D. R. (1947). *Annals of Mathematical Statistics* 18(1):50–60.
- Fay, M. P., Proschan, M. A. (2010). Wilcoxon–Mann–Whitney or t-test? *Statistics
  Surveys* 4:1–39.
- Chung, E., Romano, J. P. (2013). Exact and asymptotically robust permutation tests.
  *Annals of Statistics* 41(2):484–507.
- Wilson, E. B. (1927). *JASA* 22:209–212.
- Clopper, C. J., Pearson, E. S. (1934). *Biometrika* 26(4):404–413.
- Brown, L. D., Cai, T. T., DasGupta, A. (2001). Interval estimation for a binomial
  proportion. *Statistical Science* 16(2):101–133.
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Westfall, P. H., Young, S. S. (1993). *Resampling-Based Multiple Testing*. Wiley.
- Yeom, S., Giacomelli, I., Fredrikson, M., Jha, S. (2018). Privacy risk in machine
  learning. IEEE CSF.
- Thudi, A., Jia, H., Shumailov, I., Papernot, N. (2022). On the necessity of auditable
  algorithmic definitions for machine unlearning. USENIX Security.
- Carlini, N., et al. (2022). Membership inference attacks from first principles. IEEE S&P.

Less certain (cite with care):
- van Elteren, P. H. (1960). Bulletin of the International Statistical Institute 37:351–361
  (stratified Wilcoxon). Venue details were taken from the earlier review and not
  re-verified here.
- Hayes, J., et al. (2024). *Inexact unlearning needs more careful evaluations to avoid a
  false sense of privacy*. arXiv:2403.01218 (published venue not verified).


---

# Part II — Amendments adopted before the freeze (DECISION_LOG D7, D9)

## A1. Secondary family: reference-calibrated audit (separate threat model)

- **Statistic:** d_i = ℓ_M(i) − ℓ_R(i), where M is the audited model and R = `reference_b`, an independent retrain on retain
  held by the auditor. Apply exactly the Part I family (T1–T3, both directions,
  α_U = α_O = 0.025, Holm within each direction, class-stratified permutations, B = 9999) to d
  over F ∪ E, with Q_C computed from d on C.
- **Exactness:** under H0^RC (M and R both depend on the data only through retain), the vector
  (d_i) is within-class exchangeable over F ∪ E. The argument is Part I §3.2 applied to the pair (M, R).
- **Not audited under RC:** `reference_b` itself.
- **Reporting:** reported separately as `rc_verdict`, and **never combined** with the primary verdict.
- **Validity criterion:** the same as the primary family's (CH5).
- **Power:** exploratory power was mixed (higher than the primary family on the original and fine-tuned models,
  lower on dup3_stress). No "more powerful" claim is made.

## A2. Permutation stream

- **Seeds:** all conditions of a replicate share one permutation stream, seeded `default_rng([split_seed, 7])`;
  the RC family uses `[split_seed, 13]`.
- **Consequence:** identical models get identical p-values, which keeps paired comparisons clean.
- **Replaces** the draft's per-statistic and per-condition seed wording.

## A3. Per-model outcome: utility gate and extreme-forget-loss flag

**Utility gate:**
- It applies to derived models (unchanged_control, fine-tuning, every configured unlearning method),
  not to freshly trained ones.
- A derived model's outcome is `FAILED_UTILITY` if:
  (a) its divergence guard tripped, or
  (b) its held-out test accuracy is more than **0.02** below the same replicate's original, or
  (c) its retain accuracy is more than **0.02** below the same replicate's original.
- `FAILED_UTILITY` **overrides** the verdict in `audit_outcome`. The verdict is still recorded.

**Rationale and caveats:**
- The verdicts compare forget samples with non-members of the same model, so they cannot detect
  global degradation. In exploratory runs, gradient ascent and collapsed SCRUB received NONE verdicts.
- A NONE verdict on a broken model must never read as a pass.
- 0.02 is about 7 test samples, and about three times the observed original-vs-reference gap.

**Extreme-forget-loss flag (diagnostic, not in any Holm family):**
- k* is the smallest k with ∏_{i<k} (n_F − i)/(n_F + n_C − i) ≤ 0.01. This is the exact probability under
  exchangeability that the top-k losses of F ∪ C all come from F.
- The flag is raised if the top k* losses all come from F.
- It targets "sacrificed" forget samples that can mask the tests (TEST_VALIDITY_REPORT §4).

## A4. Confirmatory claims, multiplicity and secondary analyses

**Experiments:**
- All experiments use R = 300 and the frozen configs in `configs/m3/confirmatory/`.
- c1 is the main design (n_F ≈ 108) and c2 has n_F ≈ 215.
- c3 is the class-weighted forget set (classes 8 and 9 weighted ×4), run once stratified and once unstratified on the same seeds.

**Five confirmatory claims:** each uses a one-sided Clopper–Pearson bound at α = 0.05/5 = 0.01 (Bonferroni).

| Claim | Experiment | Quantity | Criterion |
|---|---|---|---|
| CH1 | c1 | reference_a false-verdict rate, primary family | CP99 upper < 0.10 |
| CH2 | c1 | original non-NONE verdict rate, primary family | CP99 lower > 0.05 |
| CH3 | c2 | original non-NONE verdict rate, primary family | CP99 lower > 0.05 |
| CH4 | c3 stratified | reference_a false-verdict rate, primary family | CP99 upper < 0.10 |
| CH5 | c1 | reference_a false-verdict rate, RC family | CP99 upper < 0.10 |

**Meaning of the bounds:**
- An upper bound below 0.10 means "the false-verdict rate is not shown to exceed 0.10". The design
  target is ≤ 0.05; a passing claim is consistent with it but does not prove it.
- A lower bound above 0.05 means "detects the original model more often than the null level".

**Secondary analyses** are descriptive and never support a confirmatory claim:
- **S1:** paired exact McNemar test of the under-verdict per derived condition against the original, with Holm across conditions.
- **S2:** paired utility differences (Student-t 95% CI and median).
- **S3:** outcome rates, including FAILED_UTILITY and divergence (Wilson).
- **S4:** the RC family against the primary family on the original model (McNemar).
- **S5:** unstratified against stratified false-verdict rate in c3 (McNemar).

**Implementation:** all of this is in `src/unlearnbench/confirmatory_analysis.py`, which is hashed in the freeze record.

## A5. Unlearning hyperparameters

- **Defaults:** the methods use the defaults recorded in `docs/methodology/UNLEARNING_METHODS.md`, selected by the
  ML Engineering Scientist's pre-registered sweep (base seed 3000).
- **Post-hoc condition:** `neggrad_plus_e5` (5 epochs) was inadmissible in the sweep (test drop 1.11 pp) and is a **post-hoc**
  condition.
- **Tuning scope:** SCRUB's defaults were tuned at n_F ≈ 108 only. At larger or class-weighted forget sets it is
  expected to diverge, and that is reported through A3, not hidden.
- **No re-tuning:** no hyperparameter is re-tuned after the exploratory stage.

## A6. min-P

- The permutation min-P combination stays a **diagnostic only**.
- Its implementation was corrected to rank every vector among all B+1 vectors (adversarial review F6).
- Simulated level: 0.002, 0.044 and 0.042 at B = 19, 39 and 99 (nominal 0.05).

## A7. Execution

- **Command:** confirmatory runs use `python -m unlearnbench.controlled --config <c*.yaml> --run-dir
  runs/m3_confirmatory/<name> --workers 6 --confirmatory`. BLAS is single-threaded per replicate, which makes reruns bit-reproducible.
- **Guard:** the runner refuses reserved seeds unless the freeze record matches.
- **Failures:** failed replicates are recorded and reported; they are never silently dropped.
