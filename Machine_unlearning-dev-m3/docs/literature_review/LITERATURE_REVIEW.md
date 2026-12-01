# Literature review: verifying and auditing machine unlearning

Date: 2026-11-03. Scope: the methods relevant to the project's question of what statistical evidence can show that a model has, or has not, forgotten a forget set *F*.

The citation keys refer to `BIBLIOGRAPHY.md`, which records how each citation was verified. Items marked **UNVERIFIED** there are not used as evidence here.

**How to read this review.**
- Where I give numbers from a paper, they are the paper's own claims, read from its abstract or HTML text.
- I did not reproduce any of them.
- "Preprint" means there is no peer-reviewed venue that I could confirm.

---

## 1. The question, stated precisely

Let A be a (randomised) training algorithm, D the training set, F ⊂ D the forget set, and R = D \ F the retain set.

- **Original model:** θ_o ~ A(D).
- **Retrained reference:** θ_r ~ A(R).
- **Unlearned model:** an unlearning algorithm U produces θ_u ~ U(θ_o, F, R).

The literature uses at least four non-equivalent targets:

| Target | Formal statement | Who uses it |
|---|---|---|
| **Exact unlearning** | The distribution of θ_u equals the distribution of A(R) | [Cao15], [Bourtoule21] (SISA achieves it by construction) |
| **(ε, δ)-certified removal** | For every measurable set T: P(θ_u ∈ T) ≤ e^ε P(A(R) ∈ T) + δ, and symmetrically | [Guo20], [Sekhari21], [Neel21] |
| **Behavioural retrain-equivalence** | The output distributions of θ_u and θ_r on chosen inputs are "close", under some metric or test | most empirical work, e.g. [Kurmanji23], [Fan24], [Ribero26] |
| **Membership-based forgetting** | An adversary cannot tell members of F from non-members using θ_u better than using θ_r | [Chen21], [Hayes25], [Naderloui25], [Sarmasarkar26] |

Three structural results limit what any audit can show:

1. **Same model, different data.** [Thudi22] shows that the same parameters can be reached from different datasets, so the *parameters alone* cannot prove that F was not used. They conclude that unlearning is only auditable at the level of the *algorithm*, which an auditor can scrutinise. Proof-of-learning [Jia21pol] can be spoofed [Zhang22pol], and SGD can be manipulated through data ordering alone [Shumailov21]. These results reinforce the point that training-trace evidence is forgeable.
2. **The retrain target is not unique.** Retraining is itself random. [Ribero26] reports that two *retrained* models that differ only in batch size, or in the number of epochs, are rejected by standard two-sample tests. [Yu25] argues that in multi-stage training, retrain-equivalence is unattainable for "local" unlearning methods (preprint, LLM setting).
3. **"No detection" is not "forgotten".** Failing to reject a null of "no membership signal" is consistent with low test power. [Zhang25] and [Sun26smi] make this point for MIAs. The project's own validation (`AUDIT_METHODOLOGY_REVIEW.md` §4.2) found power 0.087 for the pre-specified Mann–Whitney test.

---

## 2. Membership-inference attacks (MIAs) as audit statistics

### 2.1 Population attacks

- **Shadow-model classifier [Shokri17].** Train shadow models on data from the target's distribution and learn an attack classifier on their outputs. Needs black-box query access, data from the same distribution, and k shadow trainings.
- **Loss threshold [Yeom18].** Predict "member" if ℓ(θ; x, y) < τ. Yeom et al. tie the attack's advantage to the generalisation gap, but they also note that overfitting is sufficient, *not necessary*, for vulnerability.
  - This is exactly the project's `audit.py` attack, with τ calibrated on a non-member set.
  - The project's finding fits the known weakness of population attacks on well-generalising models: members and non-members have the same median loss, TPR ≈ FPR at FPR 0.1.

### 2.2 Per-example (calibrated) attacks

- **Difficulty calibration [Watson22].** Replace ℓ(x) with ℓ(x) − E_ref[ℓ(x)], where the expectation is over reference models trained without x. This removes the "easy example" confound, and the authors report large FPR reductions.
- **LiRA [Carlini22].**
  - For each target x, train N shadow models with x ("IN") and N without ("OUT").
  - Fit Gaussians to the rescaled logit φ = log(p/(1−p)) under each.
  - Use the likelihood ratio as the score.
  - The paper argues attacks must be judged by **TPR at low FPR** (e.g. 0.1%), not by AUC or balanced accuracy. Cost: ~2N trainings, shared across targets with random half-splits.
- **Reference-model framework [Ye22]** recasts earlier attacks as hypothesis tests with reference models; implemented in the Privacy Meter tool.
- **RMIA [Zarifzadeh24]** compares the likelihood ratio Pr(x|θ)/Pr(x) with that of population samples z, which gives high power with **1–2 reference models**. This matters for a CPU-only project, because full LiRA requires many shadow models per example.
- **Who is vulnerable.**
  - [Feldman20] shows that atypical, long-tail examples are memorised.
  - [Carlini22onion] shows that removing the most vulnerable layer of examples exposes the next layer: the "privacy onion". They explicitly warn that unlearning can hurt *other* users' privacy.
  - Both results predict what the project observed: the membership signal is concentrated in a few high-loss (atypical) points.

### 2.3 Unlearning-specific MIAs (U-MIAs)

- **[Chen21]** attacks the *pair* (θ_o, θ_u): the difference between outputs before and after unlearning reveals which samples were deleted. Unlearning can therefore *increase* leakage relative to never releasing θ_u.
- **U-LiRA [Hayes25].**
  - Per example, the shadow models are trained *and then unlearned*, giving the "unlearned" distribution. These are compared with models retrained without the example.
  - A Gaussian likelihood ratio decides between them.
  - Main claims:
    - population U-MIAs substantially *overestimate* the privacy that unlearning provides;
    - methods such as SCRUB and ℓ1-sparse unlearning look good under population attacks but not under U-LiRA;
    - several methods (NegGrad+, SCRUB, sparsity) *increase* leakage for many *retained* examples.
  - Cost on CIFAR-10: 256 base models and 10,240 unlearned models.
- **RULI [Naderloui25]** is a likelihood-based, per-sample framework that measures efficacy and leakage together. It criticises evaluations that use only random forget samples and incomplete comparisons with retraining.
- **TC-UMIA [Fu26]** is a three-class attack (forgotten / retained / unseen) that uses pre- and post-unlearning outputs. It reports that retained data becomes more vulnerable.
- **[Sarmasarkar26]** (preprint) turns MIAs into **one-sided hypothesis tests that lower-bound the unlearning ε**.
  - Methods with formal guarantees, such as model clipping and rewind-to-delete, get small lower bounds.
  - Fine-tuning, gradient ascent and Hessian-based methods get large ones.
  - This is the closest published framing to "audit = test with FPR control".
- **SMI [Sun26smi]** (preprint) argues that "failed membership inference does not imply true forgetting". It estimates the non-member mixture proportion in feature space, needs no shadow models, and uses bootstrap reference ranges.

### 2.4 Validity of MIA-based audits

- **[Zhang25]**: an MIA can only support a claim if its FPR is known. That requires sampling from the null (true non-members from the same distribution), which is often impossible after the fact.
- **[Yang26shift]** (preprint, Oct 2026): non-members drawn from a shifted distribution bias audit scores. Their correction is "conservative" and they state it has no formal validity guarantee.
- This is the same failure the project measured: MW FPR rose to 0.18 under σ=1 pixel noise and to 0.72 under σ=2 (`AUDIT_METHODOLOGY_REVIEW.md` §4.4).
- **[Chen26mia]** (preprint): MIA conclusions depend strongly on the threat model and the metric (balanced accuracy vs TPR at low FPR).

---

## 3. Distribution-level (two-sample and relative) tests

### 3.1 Kernel two-sample tests

- **MMD [Gretton12]:** MMD²(P, Q) = E k(X, X') + E k(Y, Y') − 2 E k(X, Y), with permutation or asymptotic thresholds.
- **MMDAgg [Schrab23]** aggregates over bandwidths without data splitting. It stays valid with permutation and wild-bootstrap thresholds and is minimax adaptive.
- **C2ST [LopezPaz17]** uses held-out classifier accuracy as the statistic.
- **Equivalence versions [Liu26equiv]** (preprint) reverse the null to H0: d(P, Q) ≥ margin, so that *rejecting* gives evidence of similarity. This is the right logical form for "the unlearned model is close enough to retrain". It has not been applied to unlearning there.

### 3.2 Relative (three-sample) tests

- **[Bounliphone16]** tests H0: MMD(X, Y) ≤ MMD(X, Z), i.e. whether X is closer to Y than to Z. It uses the joint asymptotic normality of the two U-statistics.

### 3.3 Regularized f-Divergence Kernel Tests [Ribero26]: the item specifically asked about

**Bibliographic facts I could confirm:**
- Authors: Mónica Ribero, Antonin Schrab, Arthur Gretton.
- arXiv:2601.19755, v1 dated 27 Jan 2026, categories stat.ML and cs.LG. The arXiv page lists no venue.
- AISTATS 2026 poster, according to the Google Research blog of 10 Jun 2026 and the OpenReview / AISTATS virtual-site listings found by search. No PMLR page was found.
- Code: `google-research/f_divergence_tests`.
- The "Google Research" attribution is accurate only for the first author (see the BIBLIOGRAPHY UNVERIFIED notes).

**What it does (from the arXiv HTML and the blog):**
- It builds two-sample tests for f-divergences (χ², KL via KALE, Hockey-Stick) from a *regularized variational representation*.
  - The likelihood ratio is estimated in closed form with an ℓ2-regularized kernel estimator.
  - Bandwidth and regularisation are chosen adaptively (FUSE-style) and aggregated over divergences ("f-Agg", using MMDAgg).
  - Permutation thresholds are used, so there is no data splitting.
- Claimed theory: non-asymptotic level control and power guarantees.
- The **Hockey-Stick divergence** HS_{e^ε} is the quantity that defines (ε, δ)-DP. This links the test to DP auditing, where it reportedly detects an SVT violation with a few thousand samples, against millions for DP-Auditorium.
- **Unlearning experiment:**
  - Setting: a CIFAR-10 CNN with 10 random forget images.
  - **Each sample is a trained model.** The appendix says "5000 models from each distribution … 10 groups of 500".
  - (a) A *two-sample* test of unlearned vs retrained rejects even for retrained models with a different batch size or fewer epochs. The authors conclude that two-sample retrain-equivalence is "not practically useful".
  - (b) A *three-sample relative test* asks whether θ_u is closer to θ_r than to θ_o (H0: MMD(M_u, M_r) ≤ MMD(M_u, M), i.e. "unlearning effective").
    - Fine-tuning, pruning and SSD [Foster24] are rejected (ineffective).
    - Random-label unlearning and the retrained variants are not rejected.
  - The authors caution that their unlearning implementations were "simplistic".
- **Important detail:** the three-sample test they use is **Bounliphone's relative MMD test with an asymptotic threshold**, not their new f-divergence statistic. The paper lists extending the f-divergence tests to the three-sample setting as future work.

**What it does *not* do:**
- It gives no per-example membership audit, and no certificate.
- Its unit of evidence is a *population of independently trained models*, which is affordable only for small models.
- Its null hypothesis "closer to retrain than to original" will pass a method that does almost anything that moves the model away from θ_o, including over-forgetting. I discuss this in `RESEARCH_GAPS_AND_CONTRIBUTIONS.md`.

**Relevance to this project.** The digits MLP trains in seconds, so the "one sample = one model" regime that is very expensive for CIFAR-10 CNNs is *cheap* here. This makes [Ribero26] the most directly replicable 2026 paper for this project.

---

## 4. Certified unlearning (guarantees by construction)

- **[Guo20] Newton-step removal with loss perturbation.**
  - Removal step: w⁻ = w* + H⁻¹Δ, where Δ = λw* + ∇ℓ(w*ᵀx_n, y_n) and H is the Hessian on D′ = D \ {x_n}.
  - Certification: the training objective is perturbed by a random linear term bᵀw. A bound on the gradient residual then turns into (ε, δ)-certified removal.
  - Assumptions: strongly convex (L2-regularised), twice-differentiable losses with a γ-Lipschitz second derivative, and ‖x‖ ≤ 1.
  - The paper states that "removal from models with non-convex losses is unsupported". For deep models it certifies only a linear head on public (or DP) features.
  - It is directly implementable for the project's **logistic regression** path.
- **[Sekhari21]** separates unlearning from DP. For convex losses it gives deletion capacity O(n/d^{1/4}), against O(n/d^{1/2}) for DP learning, and it studies test-loss guarantees.
- **[Neel21] Descent-to-Delete** uses gradient-based deletion with noise for convex models. It distinguishes "perfect" unlearning of internal state from unlearning of the published output only.
- **[Ginart19]** gives deletion-efficient k-means, and introduced the formal framing of data deletion.
- **[Izzo21] PRU** gives approximate deletion for linear and logistic models in time linear in d. It also proposes the *feature injection test*: plant a signal in the deleted points and measure how much of it remains. This is an early example of auditing with planted signals.
- **[Bourtoule21] SISA** achieves exact unlearning by sharding, at a training-time cost.
- **Verification by certificate.** If U is (ε, δ)-certified, *every* test (including every MIA) that tries to tell θ_u from A(R) satisfies TPR ≤ e^ε·FPR + δ. This is the hypothesis-testing view of DP [Kairouz15], [Dong22].
  - The bound gives a *falsifiable* prediction for empirical audits.
  - DP auditing [Jagielski20], [Steinke23] and [Sarmasarkar26] all exploit it to obtain empirical lower bounds on ε.

---

## 5. Verification by planted signals (backdoors, watermarks, canaries)

- **Athena [Sommer22].**
  - Each user plants a user-specific backdoor trigger→label in part of their data.
  - After deletion, the user queries triggered inputs. If the backdoor still fires, the data was not removed.
  - The check is framed as a hypothesis test with bounded Type I/II errors.
  - It requires users to poison their own data *before training*.
- **[Izzo21]** feature injection and **[Zhang25]** canaries are the same idea.
- **Weaknesses.**
  - The method needs pre-training cooperation.
  - It verifies removal of the *backdoor*, which is easier to suppress than general memorisation.
  - **[Zhang24fragile] (ICML 2024)** shows that a dishonest provider can evade backdoor- and MIA-based verification while still retaining information.
- **Patents follow the same pattern.** IBM's "data mark classification" patent (US12626156B2; see `PRIOR_ART_AND_PATENTS.md`) claims a related watermark-class scheme.

---

## 6. Parametric verification

- **Distance in parameter space.** [Thudi22unroll] defines "verification error" as ‖θ_u − θ_r‖₂ and gives a cheap proxy. This requires θ_r, and parameter distance is not invariant to network symmetries (for example, permutations of hidden units).
- **Training traces and proofs.**
  - Proof-of-learning [Jia21pol] is spoofable [Zhang22pol].
  - SNARK-based verifiable unlearning [Eisenhofer25] proves that a committed unlearning *algorithm* was executed. This matches [Thudi22]'s conclusion that only algorithmic claims are auditable. The costs are cryptographic, and practical only for small models.
- The [Xue26survey] taxonomy (ACM CSUR 2026) splits verification into **behavioural** (outputs) and **parametric** (internal state) approaches. I use the same split in the table below.

---

## 7. Recent unlearning-evaluation work (2025–2026), verified

| Work | Main point | Status |
|---|---|---|
| [Hayes25] | Population U-MIAs overstate privacy; per-example U-LiRA needed; unlearning can expose retained points | SaTML 2025 |
| [Naderloui25] RULI | Per-sample likelihood framework measuring efficacy and leakage together | USENIX Sec 2025 |
| [Zhang25] | MIAs cannot prove training-set membership without sampling from the null | SaTML 2025 |
| [Kim26] | Logit-level metrics give false security; representations often unchanged | EAAI 2026 |
| [Ribero26] | Two-sample retrain tests reject honest retrains; relative three-sample test proposed | AISTATS 2026 |
| [Fu26] TC-UMIA | Retained data more exposed after unlearning | EuroS&P 2026 |
| [Xue26survey] | Survey and taxonomy of verification methods | ACM CSUR 2026 (accepted) |
| [Yu25] | Retrain-equivalence ill-posed under multi-stage training | preprint |
| [Sun26smi] | Mixture-proportion estimation instead of MIA; no shadow models | preprint |
| [Lin26] | Game-theoretic model of audit frequency | preprint |
| [Mazhar26] | Causal "fuzzing" for residual pathways | preprint (position) |
| [Ye26] | "Proof-of-ignorance"-style audit without retrain baseline; reports Fisher/Hessian methods fail | preprint |
| [Sarmasarkar26] | MIA-based ε lower bounds as one-sided tests | preprint |
| [Yang26restore] | Matching a retrained oracle on probes can reward retention; TOST-style equivalence screen; forward-only certification unsound | preprint |
| [Kalani26], [Shen26] | BatchNorm statistics alone can flip published verdicts. Not applicable to this BN-free MLP, but a warning about hidden state | preprints |
| [Yang26shift] | Non-member distribution shift biases audits | preprint |
| [Chen26mia] | MIA conclusions depend on threat model and metric | preprint |

**Overall pattern across these works:**
- Evaluations are moving from population averages to per-example, calibrated tests.
- Methods are increasingly judged relative to *both* the retrained and the original model.
- The validity of the null (the non-member distribution) is increasingly questioned.
- Each recent work is also a reminder that "passes the audit" ≠ "forgot".

---

## 8. Comparative table

| Method family | What it verifies | Key assumptions | Access needed | Cost | Main weaknesses |
|---|---|---|---|---|---|
| **Population loss/confidence MIA** [Yeom18], [Shokri17] (current project audit) | Whether F's score distribution differs from a non-member pool's | Non-member pool exchangeable with F (A2 in the project review); fixed model | Black-box scores on F and non-members | Very low (one model) | Low power on well-generalising models; FPR breaks under distribution shift; one-sided tests miss over-forgetting; "no rejection" ≠ forgotten |
| **Per-example calibrated MIA** (LiRA, RMIA, Watson) [Carlini22], [Zarifzadeh24], [Watson22] | Membership of each individual x | Shadow/reference models trained like the target; same data distribution | Black-box + ability to train reference models | High (LiRA: many models); low–moderate (RMIA: 1–2) | Gaussian score assumption (LiRA); the auditor needs training-data access, which [Thudi22] notes could just be used to retrain |
| **Unlearning-specific MIA** (U-LiRA, RULI, TC-UMIA, Chen21) [Hayes25], [Naderloui25], [Fu26], [Chen21] | Distinguish "unlearned" from "never trained on" per example; leakage via before/after pairs | Auditor can run U itself on shadow models | Algorithm U, training pipeline, often θ_o and θ_u | Very high (Hayes: 10⁴ unlearned models) | Expensive; hyperparameters of U must match; per-example stopping is undefined |
| **MIA-based ε lower bounds** [Sarmasarkar26], DP auditing [Jagielski20], [Steinke23] | Falsify a claimed (ε, δ) guarantee | Clear guarantee to falsify; canaries or many trials | Algorithm + training control (canaries) | Moderate–high (Steinke: one run) | Lower bounds only; a weak attack gives a vacuous bound |
| **Two-sample distribution tests** (MMD, MMDAgg, C2ST, f-div.) [Gretton12], [Schrab23], [LopezPaz17], [Ribero26] | Whether outputs (or models) of U ≡ those of retrain | Many i.i.d. samples, e.g. models over seeds | Ability to retrain many times | High at scale; low for tiny models | Rejects honest retrains (non-unique target); non-rejection ≠ equivalence |
| **Relative / three-sample tests** [Bounliphone16], [Ribero26] | Whether U is closer to retrain than to the original | Same as above; asymptotic normality (Bounliphone) | θ_o, retrain and U samples | As above | Passes any method that moves away from θ_o, including over-forgetting; power depends on the θ_o–θ_r gap, which is tiny for random forget sets |
| **Equivalence tests** (TOST, kernel equivalence) [Liu26equiv], [Yang26restore] | Positive evidence that d(U, retrain) < margin | A pre-registered, meaningful margin | As above | As above | The margin is arbitrary; power analysis needed; not yet standard in unlearning |
| **Certified removal** [Guo20], [Sekhari21], [Neel21] | A guarantee by construction (no empirical test needed) | Convexity, regularisation, noise | White-box (the guarantee is about the algorithm) | Low for linear models | Not for deep non-convex nets (except linear heads); guarantees are only as good as the implementation |
| **Planted-signal verification** (backdoor / watermark / canary) [Sommer22], [Izzo21], [Zhang25] | Removal of a *planted* signal | Users or the auditor can modify data before training | Pre-training data modification + black-box queries | Low | Needs pre-training cooperation; evadable [Zhang24fragile]; verifies the canary, not general information |
| **Parametric distance** [Thudi22unroll] | Closeness of θ_u to θ_r | A retrained θ_r with matched randomness | White-box | Retrain cost | Not identifiable [Thudi22]; symmetry-sensitive; seed-dependent |
| **Proofs of learning / SNARKs** [Jia21pol], [Eisenhofer25] | Correct execution of a committed algorithm | Cryptographic assumptions; the honest algorithm is defined | Prover cooperation | Very high | PoL spoofable [Zhang22pol]; SNARKs expensive; prove execution, not forgetting |
| **Feature-space / representation audits** [Sun26smi], [Kim26] | Residual information in representations | Feature extractor meaningful; mixture model | White-box features | Low–moderate | New, preprints; guarantees not independently checked |

---

## 9. What this means for the project

1. **The current audit is a population loss-threshold MIA plus two-sample rank and mean tests.** These are the weakest family in the table. That is acceptable for a methodological study, as long as conclusions are stated as properties of *these tests*, not as verification of forgetting.
2. **The project's empirical findings agree with the literature.** Its four main findings all have published counterparts:
   - the tail-concentrated signal matches [Feldman20] and [Carlini22onion];
   - FPR under distribution shift matches [Zhang25] and [Yang26shift];
   - "no rejection ≠ forgotten" matches [Hayes25] and [Sun26smi];
   - over-forgetting being detectable matches [Kurmanji23] (SCRUB+R rewinding exists for this reason) and [Hayes25].
   These are therefore **replications in a new, small setting, not discoveries.**
3. **The project's advantage is cheap retraining.** Model-level tests that need hundreds of models are expensive for CIFAR-10 but trivial here, and so are exact Hessians. The 64-64-10 MLP has 64·64 + 64 + 64·10 + 10 = 4,810 parameters, so its Hessian is a 4,810 × 4,810 matrix. This favours:
   - relative or equivalence tests on populations of models ([Ribero26]-style);
   - RMIA or LiRA with honest shadow models;
   - an exact Newton-step method as a principled unlearning condition.
4. **The logistic-regression path admits certified removal [Guo20].** It can serve as a *positive control with a known ε*. Any valid audit must satisfy TPR ≤ e^ε·FPR + δ against it.
