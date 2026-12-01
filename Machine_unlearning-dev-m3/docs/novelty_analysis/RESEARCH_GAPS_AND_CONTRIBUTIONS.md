# Research gaps and candidate contributions

Date: 2026-11-03.

**Inputs.** This analysis draws on:
- `docs/literature_review/LITERATURE_REVIEW.md`;
- `docs/novelty_analysis/PRIOR_ART_AND_PATENTS.md`;
- the project's validation results in `docs/statistical_validation/2026-11-03_methodology_review/AUDIT_METHODOLOGY_REVIEW.md` (cited as "MR §x").

Citation keys refer to `docs/literature_review/BIBLIOGRAPHY.md`.

**Ground rules.**
- I make no claim of novelty or patentability.
- "I found no prior work" means *in the searches recorded in these documents*. It does not mean "none exists".
- Combining existing tests is not, by itself, a contribution.
- A careful, pre-registered empirical study *is* a legitimate contribution, provided it is described honestly as one.

**Resources assumed.** CPU only, 16 GB RAM, sklearn digits (1,797 images), a 4,810-parameter MLP and a logistic regression. One MLP fit takes about 2–5 s; README: 10 fits in 23.9 s. A few hundred replicates per condition are therefore affordable. Anything at CIFAR or LLM scale is not.

---

## 1. What the project already knows (MR §1–§4, exploratory)

1. **FPR is controlled under exchangeability.** Under a retrained reference, MW, mean-permutation and tail tests hold their false-positive rate (FPR ≤ 0.05 within uncertainty, 150 replicates).
2. **The membership signal is in the tail.** On this well-generalising MLP the signal is the *absence of high-loss forget samples*, not a shift of the median.
   - MW power: 0.087.
   - Mean-permutation power: 0.927, which drops to 0 after a single injected outlier.
   - Tail Fisher power: 0.49.
3. **FPR breaks under distribution shift.** If the non-member pool is shifted, every test's FPR inflates; MW reaches 0.72 at σ = 2.
4. **One-sided tests miss over-forgetting.** They never reject it.
5. **Small forget sets cannot be audited.** At |F| = 25, the best power was 0.22.

All five findings have published counterparts (LITERATURE_REVIEW §9). **They are replications in a small controlled setting, not discoveries.**

---

## 2. Gaps I could identify in the literature

| ID | Gap | Evidence it is a gap (and what partially fills it) |
|---|---|---|
| G1 | Unlearning audits are usually scored by **attack strength** (AUC, accuracy, TPR at a fixed FPR). They are rarely scored as **hypothesis tests whose level is checked empirically** under the retrained null across *splits and seeds*. | [Hayes25], [Naderloui25] and [Fu26] improve attacks. [Zhang25] and [Yang26shift] address validity for general MIAs. [Sarmasarkar26] (preprint) frames audits as one-sided tests that bound ε, which is closest. I found no unlearning paper that reports p-value uniformity under retrain references, as MR §4.1 does. |
| G2 | **The audit statistic can be gamed by the unlearning method.** A method can defeat a specific statistic, e.g. by pushing one forget sample to extreme loss, which masks the mean test (MR §4.4). | [Zhang24fragile] shows that verification can be evaded at the level of the verification *strategy*. I found no characterisation of breakdown at the level of the *statistic* (robust-statistics breakdown points) for unlearning audits. |
| G3 | **There is no power or sample-size analysis** for the minimum auditable forget-set size. | No paper with a forget-size power analysis turned up in my searches. Forget-size ablations exist ([Fu26]; a self-published GitHub pre-registration seen in search). |
| G4 | **Relative (three-sample) tests have a geometric blind spot** (§3, C2), and unlearning has **no equivalence-test formulation with a principled margin**. | [Ribero26] introduces the relative test for unlearning and acknowledges its simplistic implementations. [Liu26equiv] gives kernel equivalence tests but does not address unlearning. [Yang26restore] uses a TOST-style screen for LLM facts. |
| G5 | **Over-forgetting has no formal test.** SCRUB+R's rewinding [Kurmanji23] and the ZRF "ideal value" discussion [Chundawat23] are heuristics. | MR §4.4 measured the one-sided blind spot. [Hayes25] notes that per-example stopping criteria are undefined. |
| G6 | **Audit validity under non-member shift**, specifically in unlearning audits. | [Yang26shift] (Oct 2026 preprint, general privacy auditing) and [Zhang25] (position). MR §4.4 measured the effect on digits. |

---

## 3. Candidate contributions

Each candidate covers: the limitation it addresses, the proposed mechanism, how it differs from prior art, a mathematical sketch, feasibility, experimental validation, limitations, and prior-art or patent overlap.

### C1 (rank 1). A pre-registered study of the operating characteristics of membership-based unlearning audits on a small model

**Existing limitation (G1, G2, G3, G5, G6).**
- Unlearning papers report audit outcomes without checking the audit's own error rates, robustness or power.
- Reviewers cannot tell "method X forgets" from "this statistic cannot see X".

**Proposed mechanism.** Treat each audit statistic as a *test* and measure its operating characteristics on a grid, with the protocol and the primary statistic **fixed before the confirmatory run** (MR §9, item 1).

- **Statistics** (pre-registered as primary or secondary):
  - MW;
  - a capped-mean permutation test, with the cap taken from `audit_cal`;
  - a tail Fisher/hypergeometric test;
  - *two-sided* versions of the tail test, for over-forgetting;
  - a Holm-combined decision;
  - optionally, an RMIA-style calibrated score [Zarifzadeh24] with 1–2 reference models.
- **Conditions:** retrained references (null), unchanged control, fine-tune, NegGrad+, SCRUB+R, and random-label (see UNLEARNING_METHODS_SURVEY §9).
- **Axes:**
  - forget-set size |F|;
  - non-member shift (none; pixel noise σ = 1, 2; class restriction);
  - an adversarial "gaming" axis: k forget samples pushed to the loss clip;
  - split and seed replication.
- **Measured quantities:**
  - FPR (and the p-value distribution) under the null;
  - power per condition;
  - breakdown under gaming;
  - FPR inflation under shift;
  - the minimum auditable |F| at power 0.8.

**Difference from prior art.**
- It contributes no new attack.
- Its contribution is a *measured, pre-registered characterisation of test validity and robustness* for unlearning audits, which recent work treats only partially:
  - [Hayes25] studies attack strength;
  - [Zhang25] and [Yang26shift] study the general MIA null;
  - [Sarmasarkar26] studies ε lower bounds.
- The gaming axis and the power-to-|F| analysis are the parts I found least covered.

**Mathematical sketch.**
1. *Exactness.* Fix the audited model θ. Suppose the losses of F ∪ E are exchangeable, which holds under H0 when the forget set and the non-member pool are random draws (assumption A1/A2 in MR §3). Then a permutation test using *any* statistic T has P(reject) ≤ α exactly [Lehmann & Romano; see MR §2.3].
   - So level is free.
   - **The choice of T matters only for power and robustness.**
   - This is why pre-registration matters: T is the only lever left for p-hacking.
2. *Breakdown.*
   - The mean has finite-sample breakdown point 1/n_F, so one sample can move it arbitrarily.
   - A capped mean (cap c) bounds each sample's influence at c/n_F.
   - A tail count changes by at most k when k samples move.
   - So gaming k samples can change the tail test's statistic by at most k. The mean test's statistic can be changed by an unbounded amount.
   - This is a standard robust-statistics argument applied to the audit. It predicts the MR §4.4 result and can be checked quantitatively.
3. *Power of the tail test and minimum |F|.*
   - Let τ be the (1−q) quantile of calibration losses, so P_nonmember(ℓ > τ) ≈ q.
   - Let p₁ = P_member(ℓ > τ) < q.
   - With a large non-member pool, the one-sided binomial-approximation sample size for level α and power 1−β is
     n_F ≈ [z_α √(q(1−q)) + z_β √(p₁(1−p₁))]² / (q − p₁)².
   - Example: q = 0.10, p₁ = 0.02, α = 0.05, β = 0.2 gives n_F ≈ 58. With finite E and the Fisher test's conservativeness, more are needed.
   - Plugging in the *measured* p₁ for each condition yields a predicted minimum auditable |F|, which can be compared with simulated power.
   - Simplification: this ignores calibration noise in τ (Beta-distributed, MR §2.1). A full treatment would integrate over it.
4. *Shift.*
   - Under a shifted non-member pool, the test's "FPR" is its power against the shift alternative.
   - A pre-audit classifier two-sample test (C2ST [LopezPaz17]) on *inputs* (or retrained-model features) of F vs E can be reported with it. The C2ST cannot certify exchangeability (non-rejection ≠ equality), so it is a diagnostic only.

**Feasibility.** High.
- The infrastructure exists: `audit.py`, `controlled.py`, and the validation scripts.
- New code: the NumPy gradient path for NegGrad+, SCRUB and RL; the capped/tail/two-sided statistics; a C2ST.
- Compute: 150 replicates × ~8 conditions × a few seconds is about an hour or two on a CPU.

**Experimental validation.**
- Synthetic losses with known ground truth (as in V-SYNTH).
- Real replicates on a **fresh, pre-registered base seed** (seed 0 is reserved as confirmatory in MR §0).
- Report every statistic with Wilson intervals and p-value uniformity checks.
- Compare predicted and simulated minimum |F|.

**Limitations.**
- Results are conditional on digits, this MLP and these split sizes.
- Population-level statistics remain weaker than per-example ones [Hayes25]. The study characterises *these* audits; it does not certify forgetting.
- Shift diagnostics cannot prove the null holds.

**Prior-art / patent overlap.**
- Academic: [Hayes25], [Zhang25], [Yang26shift], [Sarmasarkar26], [Sun26smi], [Zhang24fragile]. The study must cite these and position itself as a complementary, test-validity-focused replication.
- Patent: the workflow "retrain baseline + forgetting mechanism + membership-leakage score" is claimed generically in **IBM US12093793B2** (PRIOR_ART §3). This matters for commercialisation, not for running the study. That is not a legal opinion.

**Honest novelty assessment.** Low conceptual novelty; moderate empirical value. Publishable as a careful workshop or student paper only if the pre-registration, the gaming and power analyses, and the negative results are all reported in full.

---

### C2 (rank 2). Stress-testing the relative (three-sample) unlearning test in the "models-as-samples" regime, with an equivalence-test complement

**Existing limitation (G4).**
- [Ribero26] fixes a real flaw: two-sample tests reject honest retrains.
- Their relative null, H0: MMD(U, R) ≤ MMD(U, O), has a geometric blind spot that I did not see discussed (see the sketch below).
- Their finite-sample behaviour is untested in the regime where the original and the retrain are nearly indistinguishable, which is typical of random forget sets.
- Their experiment is expensive: 5,000 CIFAR-10 models per distribution.

**Proposed mechanism.**
- **Samples.** One sample = one trained model. Its feature vector is its softmax output (or per-sample loss vector) on a fixed probe set (the forget set plus fixed non-members). The split is fixed and the seeds vary.
- **This audits the algorithm's output distribution**, which matches [Thudi22]'s conclusion that unlearning is only auditable at the algorithm level.
- **Tests run:**
  1. Bounliphone's relative MMD test [Bounliphone16], as in [Ribero26];
  2. a two-sided **equivalence test**, H0: MMD(U, R) ≥ m against H1: MMD(U, R) < m [Liu26equiv];
  3. a "distance to both" diagnostic.
- **Equivalence margin m.** Pre-registered as an upper quantile of MMD(R, R′) over *retrain variants*: different batch size, epoch count and seed.
  - This puts [Ribero26]'s own observation to work: "honest retrains differ this much".
  - The margin is calibrated on retraining variability *alone*, never on unlearning outputs.

**Difference from prior art.**
- [Ribero26] uses the relative test only. [Liu26equiv] gives equivalence tests without the unlearning application.
- The combination, the retrain-variability margin and the small-scale stress test appear to be new as a *study*. The tests themselves are existing tools.
- The half-space observation below is elementary. It may already be known in the relative-testing literature, but I did not find it stated in an unlearning context.

**Mathematical sketch.** Write μ_U, μ_R, μ_O for kernel mean embeddings. Then

‖μ_U − μ_O‖² − ‖μ_U − μ_R‖² = 2⟨μ_U, μ_R − μ_O⟩ + ‖μ_O‖² − ‖μ_R‖².

- The right-hand side is **linear in μ_U**, so the population relative criterion "U is closer to R than to O" is a **half-space** in the RKHS.
- Its boundary is the perpendicular bisector of μ_R and μ_O.
- Consequences:
  - (i) Any component of μ_U orthogonal to (μ_R − μ_O) is invisible to the test. An over-forgetting method far from *both* R and O passes as long as its projection lies on R's side. This is the Streisand case from MR §4.4, transplanted to model-level tests.
  - (ii) Power is governed by the projection of μ_U − μ_R onto the R–O direction, relative to δ = ‖μ_R − μ_O‖. When δ is tiny, the relative test has little power and its asymptotic-normal threshold may be poorly calibrated. A tiny δ is plausible here: the README reports a per-sample TV distance of 0.021 between the original and the retrain on F.
- The equivalence test (2) bounds ‖μ_U − μ_R‖ in *all* directions, which closes the blind spot. The price is choosing m.
- This decomposition yields testable predictions:
  - RL / Bad-Teacher-style over-forgetting should pass (1) and fail (2);
  - fine-tuning should fail (1) if δ is detectable;
  - honest retrain variants should pass both.

**Feasibility.** Moderate to high.
- 500 models × ~6 conditions ≈ 3,000 MLP fits at 2–5 s each is 2–4 CPU hours. With the 6-process parallelism already used in the validation scripts, under an hour.
- Unlearning runs on top are cheap.
- The relative-MMD and MMD-equivalence statistics are short NumPy implementations.
- [Ribero26]'s code (`google-research/f_divergence_tests`) can serve as a cross-check.

**Experimental validation.**
- Known-truth conditions:
  - retrain variants should not be flagged;
  - the unchanged control should be flagged;
  - synthetic "orthogonal" perturbations (e.g. adding a constant to the logits of a class not in F) test the blind spot directly.
- Interpolated conditions (output mixtures between O and R) trace power as a function of distance.
- Calibration of the asymptotic threshold is checked by simulation under H0 at the boundary.

**Limitations.**
- Model-level tests need the auditor to run the training *and* unlearning algorithms many times. That is realistic for algorithm certification, not for auditing one deployed model.
- The fixed split makes conclusions conditional on the data.
- The margin m is a policy choice. The study can only report sensitivity to it.
- Kernel and bandwidth choice affect power; aggregation [Schrab23] mitigates this.

**Prior-art / patent overlap.**
- Academic: [Ribero26], [Bounliphone16], [Liu26equiv], [Yang26restore], [Thudi22].
- Patents: none found that claim relative or equivalence tests for unlearning.

**Honest novelty assessment.** A replication and stress test of a 2026 method. The half-space observation is the most original element but is mathematically elementary. Its value is empirical and conceptual clarity, not a new test.

---

### C3 (rank 3). A certified-removal positive control: checking audits against a known ε on logistic regression

**Existing limitation.**
- Empirical audits are seldom validated against a method with a *known* guarantee.
- Without one, a pipeline bug that inflates detection rates is indistinguishable from a real effect.

**Proposed mechanism.**
- Implement [Guo20] on the project's logistic-regression path:
  - training with loss perturbation bᵀw;
  - Newton-step removal;
  - the data-dependent gradient-residual bound, which gives (ε, δ).
- Then run the project's audits (C1 statistics, or the C2 model-level tests) against it, over many independent draws of b.

**Difference from prior art.**
- [Sarmasarkar26] audits algorithms with guarantees (rewind-to-delete, model clipping) on CIFAR-100 and Shakespeare.
- This would apply the same logic to Guo's Newton-step mechanism, at small scale, *as a pipeline check*. Low novelty; high internal value.

**Mathematical sketch.** If U is (ε, δ)-certified relative to A(R), then for any rejection region S:
P(θ_u ∈ S) ≤ e^ε P(A(R) ∈ S) + δ, i.e. **TPR ≤ e^ε · FPR + δ** for every audit [Kairouz15], [Dong22].

- From n_u unlearned and n_r retrained draws, compute Clopper–Pearson bounds: a lower bound TPR_lo and an upper bound FPR_hi.
- The empirical lower bound ε_LB = log((TPR_lo − δ) / FPR_hi) must not exceed the certified ε.
- If it does, the audit pipeline (or the certification code) is wrong.
- The gap between ε_LB and ε measures how tight the audit is.

**Feasibility.** High.
- The logistic regression has 650 parameters and fits in milliseconds, so thousands of draws are cheap.
- Needs a custom objective with the bᵀw term (scipy L-BFGS) and the Hessian (650 × 650).
- Pitfall: [Guo20]'s guarantees assume ‖x‖ ≤ 1 and a specific regularisation scaling. Inputs must be normalised accordingly. The erratum on the ‖w*‖ bound (arXiv v6) must be respected.

**Experimental validation.**
- Vary the noise σ, which sets ε. Check that ε_LB ≤ ε throughout.
- Check that audit power falls as ε shrinks.
- Include a deliberately "broken" variant (no noise, or a skipped Newton step) as a positive control that *should* violate the bound.

**Limitations.**
- Convex models only; the results do not transfer to the MLP.
- Empirical ε lower bounds are typically loose, and may be vacuous at feasible n.
- Class-mode forgetting on logistic regression is a very different regime from random forgetting.

**Prior-art / patent overlap.**
- Academic: [Guo20], [Sarmasarkar26], [Jagielski20], [Steinke23].
- Patents: P1 (US10225277B1) claims verifying an influence-function update by comparing the actual and predicted loss change. **Do not add that specific check** without noting the overlap. The ε-bound check above is a different mechanism.

**Honest novelty assessment.** Essentially none as research. Its value is as a *validation instrument* that makes C1 and C2 more trustworthy. Recommended as supporting infrastructure, not as a headline claim.

---

### C4 (rank 4). Shift-aware validity diagnostics for non-member pools

**Existing limitation (G6).** Audit FPR silently inflates when the non-member pool differs from the forget set (MR §4.4; [Zhang25]; [Yang26shift]).

**Proposed mechanism.**
- Before auditing, run a C2ST [LopezPaz17] or MMD test [Gretton12] of F vs E on the inputs, or on features of a *retrained* model.
- Optionally, reweight or stratify the permutation test, e.g. by class (MR §9, item 5).
- Measure how well the diagnostic's rejection predicts audit FPR inflation across controlled shifts.

**Difference from prior art.** [Yang26shift] corrects scores by representation-space transport, without formal validity. This would be a simpler, diagnostic-only study in the unlearning setting. It is incremental.

**Mathematical sketch.**
- Audit FPR under shift equals power against the shift alternative.
- If the diagnostic and the audit are both consistent tests of F ≠ E, their rejection rates should be monotonically related across shift strength.
- Non-rejection by the diagnostic never certifies exchangeability, so the diagnostic is one-directional evidence.

**Feasibility.** High. It reuses the MR §4.4 shift generators.

**Validation.** The same shift grid as MR §4.4, plus class-imbalance shifts. Report the diagnostic's power curve alongside the audit-FPR curve.

**Limitations.**
- With small n_F the diagnostic has low power, which is exactly when the audit is most fragile.
- It cannot detect shift that is invisible in the chosen feature space.

**Overlap.** [Yang26shift], [Zhang25]. No patents found.

**Honest assessment.** Best folded into C1 as one axis, not run as a separate contribution.

---

## 4. Ranking and recommendation

| Rank | Candidate | Defensibility | Novelty (honest) | Feasibility | Main risk |
|---|---|---|---|---|---|
| 1 | **C1** Operating-characteristics study (validity, power, gaming, minimum \|F\|) | High: builds directly on validated infrastructure, and results are informative whether positive or negative | Low–moderate (empirical) | High | Being read as "yet another MIA evaluation". Mitigate by foregrounding test validity, gaming and power |
| 2 | **C2** Relative-test stress test + equivalence complement | Moderate–high | Moderate (replication + the elementary half-space observation) | Moderate–high | δ(R, O) may be too small for any test to have power. That is still a reportable result |
| 3 | **C3** Certified-removal positive control | High as infrastructure | Very low | High | Loose or vacuous bounds |
| 4 | **C4** Shift diagnostics | Moderate | Low | High | Fold into C1 |

**Recommended plan.**
- Make **C1 the core contribution**, with C4 as one of its axes and C3 as a validation instrument.
- Add **C2** if time allows. It is the most interesting extension and the cheapest replication of a 2026 result that this project is uniquely able to run.
- The report should say plainly that the project measures *properties of audit procedures*. It does not verify that any method forgets.

## 5. Things that are **not** contributions (to avoid claiming)

- Adding SCRUB, NegGrad+ or RL to the benchmark: these are standard baselines.
- Combining MW, permutation and tail tests with a Holm correction: a routine multiple-testing design.
- Showing that loss-threshold MIAs are weak on well-generalising models: known since [Yeom18], [Carlini22], [Hayes25].
- Showing that FPR breaks under non-member shift: known from [Zhang25], [Yang26shift].
- "Our audit shows method X forgets": not supportable. Non-rejection is not evidence of forgetting ([Thudi22]; MR §3 A6).
- Any claim of "verification" or "certification" for the MLP methods. Only the convex [Guo20] mechanism carries a certificate, and only under its stated assumptions.
