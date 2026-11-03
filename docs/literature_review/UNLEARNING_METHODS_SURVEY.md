# Unlearning methods for a one-hidden-layer MLP: survey and recommendation

Date: 2026-11-03. Citation keys refer to `BIBLIOGRAPHY.md`.

**Target setting.** These are facts about the current project code (`configs/controlled/digits_mlp.yaml`, `src/unlearnbench/models.py`, `unlearning.py`):

| Item | Value |
|---|---|
| Model | sklearn `MLPClassifier`, 64 → 64 (ReLU) → 10 (softmax) |
| Training | Adam, L2 `alpha = 1e-4`, `max_iter = 300` |
| Preprocessing | constant scaling (÷16) |
| Parameters | 64·64 + 64 + 64·10 + 10 = **4,810** |
| Original model fit | essentially interpolates: train log-loss ≈ 0.005 |
| Forget set | ≈ 108–135 samples |

The project already has `unchanged_control` and `finetune`. A gradient-ascent condition (NegGrad / NegGrad+) is planned.

**Implementation note for all methods below.** sklearn's `MLPClassifier` cannot do gradient ascent, KL objectives, masked updates or Hessians. Every method except plain fine-tuning therefore needs a small NumPy forward/backward pass on `clf.coefs_` and `clf.intercepts_`. Roughly:
- forward: h = relu(xW₁ + b₁), z = hW₂ + b₂, p = softmax(z);
- gradients: ∂CE/∂z = p − onehot(y), and ∂KL(p_t‖p_s)/∂z_s = p_s − p_t;
- L2 term: to match sklearn's objective, add sklearn's penalty α·‖W‖²/(2·n_batch).

This is about 60 lines of code. It should be unit-tested against finite differences and against sklearn's own `_backprop` loss on a frozen model.

**What the "Typical hyperparameters" rows contain.** These are the values the *papers* report for their own (much larger) settings, and I mark them as such. Starting grids for digits are my suggestions. They must be fixed on a validation criterion *before* any audit is run, otherwise the audit result is used for selection (see `AUDIT_METHODOLOGY_REVIEW.md` §5).

---

## 1. NegGrad and NegGrad+ (gradient ascent with retain repair)

- **Mechanism.**
  - NegGrad: start from θ_o and take gradient *ascent* steps on the forget-set cross-entropy.
  - NegGrad+ [Kurmanji23, Eq. 4] adds retain-set descent: L(w) = β·mean_R ℓ − (1−β)·mean_F ℓ, with β ∈ [0, 1].
- **Computations.** Ordinary per-batch gradients on F and R, at the cost of a few epochs of fine-tuning.
- **Typical hyperparameters [Kurmanji23].**
  - Small scale: β = 0.95, 10 epochs, SGD, lr 0.01, weight decay 0.1.
  - Large scale: β = 0.9999, 5 epochs.
  - [Fan24] needed a learning-rate search over [1e-6, 1e-4] for plain gradient ascent.
- **Known failure modes.**
  - Unbounded objective: the forget loss can be driven to infinity, so the model over-forgets. Forget loss ends far *above* non-member loss, and a two-sided audit flags it (the project's "Streisand" blind spot, `AUDIT_METHODOLOGY_REVIEW.md` §4.4).
  - Utility collapse, and strong sensitivity to learning rate and step count [Fan24].
  - [Hayes25] found that NegGrad+ *increases* membership leakage for nearly 70% of *retained* examples (CIFAR-10).
  - In their LLM experiments, NegGrad failed to unlearn under U-LiRA.

## 2. SCRUB [Kurmanji23]

- **Mechanism.** A teacher–student method in which the frozen original θ_o is the teacher and the student starts at θ_o. The objective (paper Eq. 3) is:

  min_w  (α/N_r) Σ_R KL(p_o(x) ‖ p_w(x)) + (γ/N_r) Σ_R CE(p_w(x), y) − (1/N_f) Σ_F KL(p_o(x) ‖ p_w(x))

  - Optimisation alternates **max-steps** (an epoch on F, increasing the forget KL) and **min-steps** (an epoch on R).
  - A few extra min-steps at the end restore retain accuracy.
  - **SCRUB+R (rewinding):**
    - checkpoint every epoch;
    - measure the error on a held-out set drawn from the *same distribution as F*;
    - rewind to the checkpoint whose forget error is closest to that reference.
    - This guards against over-forgetting, which itself makes F detectable to MIAs.
- **Computations.** Forward passes of teacher and student, and gradients of KL and CE. No second-order terms. The cost is a few epochs.
- **Typical hyperparameters [Kurmanji23].**
  - lr 5e-4, decayed by 0.1; the authors call the decay "crucial".
  - Adam works better at small scale.
  - Weight decay 0.1 at small scale.
  - α and γ swept over {0.1, 0.5, 1, 2, 3}; reported "not very sensitive".
  - Max/min step counts roughly 2–10 each (their Table 3).
  - Separate forget and retain batch sizes.
- **Known failure modes.**
  - Min-max oscillation; the authors say there is "room for improvement".
  - GAN-like tuning sensitivity.
  - No theoretical guarantee.
  - Rewinding fails if the final forget error is too low.
  - [Hayes25]: SCRUB looks strong under population MIAs but much weaker under U-LiRA, and it increases leakage for more than half of the retained points.
- **Digits-specific pitfall (my analysis, not stated in the paper).**
  - At initialisation the student equals the teacher, so the forget-set KL and its gradient are *exactly zero*: ∂KL/∂z_s = p_s − p_t = 0.
  - With a deterministic MLP (no dropout, no augmentation), a first max-step does nothing.
  - Either start with a min-step, or note that the first max-epoch is a no-op.
- **Second pitfall: rewinding must not use the audit data.** Rewinding needs a held-out set from the forget set's distribution. Using `audit_cal` or `audit_eval` for it would leak audit data into the unlearning method. A separate split has to be carved out of the non-member pool.

## 3. Random relabelling and Amnesiac unlearning [Graves21]

- **Mechanism (two methods in the paper).**
  - (a) **"Unlearning" / random-label (RL).** Relabel forget examples with random *incorrect* labels and train for a few iterations.
    - For selected examples (rather than a whole class), the paper removes them and inserts a small number of relabelled copies.
    - Later work, e.g. [Fan24], uses RL with retain data as a standard baseline.
  - (b) **"Amnesiac" unlearning.** During training, store the parameter update of every batch that contained sensitive data. To unlearn, subtract these updates: θ′ = θ − Σ Δθ_b.
- **Computations.**
  - RL: ordinary fine-tuning.
  - Amnesiac: storage of one update per affected batch, plus a subtraction.
  - With the default batch size 200 and a 10% random forget set, essentially *every* batch contains a forget sample. So Amnesiac would subtract almost all of training. **It is unsuitable for random forget sets.**
- **Typical hyperparameters.**
  - [Graves21] gives no optimiser or learning-rate details. CIFAR-100 target accuracy was near zero after 2–5 epochs.
  - [Fan24] runs the RL baseline for 10 epochs at lr 0.1 (ResNet-18).
- **Known failure modes.**
  - RL drives forget-set accuracy to ~0, *below* what a retrained model achieves (≈ 0.99 on digits; README). That is over-forgetting, and it is detectable.
  - Amnesiac: subtracting updates ignores later updates that depended on them. Accuracy drops when many batches are removed, and inversions still hinted at the removed class until further training [Graves21].
- **Evidence from [Ribero26].** RL was the *only* approximate method that the three-sample relative test accepted. Their implementations were "simplistic", and a relative test cannot detect over-forgetting (see `RESEARCH_GAPS_AND_CONTRIBUTIONS.md`).

## 4. Fisher forgetting [Golatkar20]

- **Mechanism.** Add noise to the weights, shaped by the Fisher information of the *retain* loss:
  S(w) = w + (λσ_h²)^{1/4} F^{−1/4} n, with n ~ N(0, I).
  - Directions that matter for retain data get little noise; other directions, which may encode F, get more.
  - The method is derived from a "Forgetting Lagrangian" under local-quadratic and gradient-flow assumptions.
- **Computations.** The Fisher matrix on R.
  - Diagonal Fisher: one pass of per-sample gradients, 4,810 values.
  - Full Fisher: 4,810² ≈ 23 M entries, about 185 MB in float64. Its inverse fourth root by eigendecomposition is feasible on a CPU in tens of seconds.
- **Typical hyperparameters.** The appendix reports λ = 5·10⁻⁷. The paper uses a diagonal or K-FAC approximation. Its appendix reportedly found F^{−1/2} better than F^{−1/4} (UNVERIFIED detail).
- **Known failure modes.**
  - Near-zero Fisher entries produce huge noise, which destroys accuracy unless clipped.
  - Heavy λ tuning.
  - Slower than retraining at scale [Kurmanji23].
  - The quadratic-loss assumptions are violated by deep nets.
  - [Ye26] (preprint) reports that Fisher/Hessian-based methods failed to unlearn.
  - For this MLP the method is *cheap* but unlikely to be strong.

## 5. Influence / Newton-step removal [Guo20], [Koh17]

- **Mechanism.** One Newton step that "undoes" the removed points' gradient contribution:
  w⁻ = w* + H_{D′}⁻¹ Δ, where Δ is the gradient of the removed points' loss (plus a regularisation term in [Guo20]'s formulation).
  - With loss perturbation and convex losses, this gives (ε, δ)-certified removal [Guo20].
- **Computations.**
  - Exact Hessian of the retain loss: 4,810 × 4,810. Computable here by finite differences of the backprop gradient, or by Hessian-vector products.
  - A damped solve (H + μI)⁻¹Δ, because H is indefinite for a non-convex MLP.
  - For logistic regression (65 × 10 = 650 parameters), all of this is trivial.
- **Typical hyperparameters.** Damping μ, and the noise scale σ for certification. [Guo20] certifies only convex models, or linear heads on public or DP features.
- **Known failure modes.**
  - Non-convexity: "removal from models with non-convex losses is unsupported" [Guo20].
  - The linear approximation degrades as |F| grows (here, 10% of training data).
  - **Interpolation (my analysis).** The original MLP has train loss ≈ 0.005. The forget-set gradients are therefore tiny, and the Newton step is nearly zero. On this MLP the method would probably behave almost like `unchanged_control`.
  - That makes it an informative "plausible but ineffective" condition, not a strong one.
- **Most valuable use.** The **certified logistic-regression version** is a positive control with a known ε.

## 6. Bad Teacher [Chundawat23]

- **Mechanism.** The student starts at θ_o.
  - On retain samples, it minimises KL(T_competent ‖ S), where the competent teacher is θ_o.
  - On forget samples, it minimises KL(T_incompetent ‖ S), where the incompetent teacher is a *randomly initialised* network.
  - The paper also proposes the ZRF metric: one minus the mean Jensen–Shannon divergence to the random teacher.
- **Computations.** Forward passes of two teachers and KL gradients. Very cheap.
- **Typical hyperparameters.**
  - One epoch, lr 1e-4 to 1e-3, 30% of the retain data.
  - Temperature reported as 1 in the paper; [Kurmanji23] ran it at temperature 4.
- **Known failure modes.**
  - Forget-set outputs are pulled toward an *arbitrary random network*, not toward what a retrained model would output. On digits the retrained model is ≈ 99% accurate on F, so this is gross over-forgetting.
  - [Kurmanji23] found that Bad-T "forgets poorly in all applications and damages utility".
  - The ZRF target value is ambiguous, as the paper itself notes.

## 7. SalUn [Fan24]

- **Mechanism.**
  - Compute a weight-saliency mask m = 1(|∇_θ ℓ_f(θ_o; F)| ≥ γ). γ is typically the median, giving 50% sparsity.
  - Then run random-label unlearning (plus a retain term), updating only the salient weights.
- **Computations.** One extra gradient over F, then RL fine-tuning with a masked update. Trivial here.
- **Typical hyperparameters.** About 10 epochs, 50% saliency sparsity. The paper's baselines use lr 0.1 for RL/FT. I did not see the SalUn-specific learning rate or α in the part of the paper I read.
- **Known failure modes.**
  - It inherits RL's over-forgetting tendency.
  - Results at 10% forgetting did not always hold at 50% [Fan24].
  - With only 4,810 weights and interpolated forget points, the forget-loss gradients are tiny and noisy. The median-threshold mask may be close to arbitrary.
  - On this model, SalUn is unlikely to differ meaningfully from RL. That is an empirical question.

---

## 8. Summary table

| Method | Family | Extra computation vs fine-tune | Hyperparameters to fix | Main expected behaviour on digits MLP | Main risk |
|---|---|---|---|---|---|
| NegGrad+ | Gradient ascent + repair | Gradients on F | β, lr, epochs | Strong forgetting, likely over-forgetting | Unbounded ascent; retain leakage [Hayes25] |
| **SCRUB(+R)** | Distillation min-max | Teacher forward, KL gradients | α, γ, lr, max/min steps, rewinding split | Can be tuned toward retrain-like forget loss | Oscillation; tuning; zero initial forget gradient |
| Random-label (RL) | Relabel + fine-tune | None | lr, epochs, retain mix | Forget accuracy → ~0 (over-forget) | Over-forgetting is detectable |
| Amnesiac | Update subtraction | Store per-batch updates | None | Unsuitable: almost every batch contains F | Model destruction |
| Fisher | Noise injection | Fisher on R | λ, clipping | Noise trades accuracy for little forgetting | Tuning; accuracy collapse |
| Newton / influence | Second order | Hessian 4,810² | Damping, (σ) | Near no-op (interpolation) | Non-convex; tiny gradients |
| Bad Teacher | Distillation to random | Random teacher | lr, epochs, retain fraction, T | Over-forget toward random outputs | Utility damage |
| SalUn | Masked RL | One saliency gradient | Sparsity, lr, α | ≈ RL | Mask unstable at this scale |

---

## 9. Recommendation: the third method

**Recommended: SCRUB with rewinding (SCRUB+R) [Kurmanji23].** Rewinding must use a dedicated held-out split, not the audit splits. Rationale:

1. **It fills the gap left by the other two methods.**
   - Fine-tuning typically *under*-forgets: forget loss stays near the original's.
   - Gradient ascent typically *over*-forgets: forget loss is pushed far above the non-member level.
   - SCRUB+R is the one widely used method that explicitly *aims at the retrained model's forget-set behaviour*, by rewinding to a forget error that matches held-out data.
   - This is the hardest case for an audit, so it is the one that can tell good audits from bad ones.
   - With only FT and GA, any two-sided test would look powerful simply because both methods are easy to detect.
2. **It has published audit results to compare against.** [Hayes25] reports that SCRUB looks good under population MIAs and worse under per-example U-LiRA. A small-scale replication of that gap is a concrete, falsifiable target for this project.
3. **It is feasible and cheap.** It needs only first-order gradients, which the GA implementation needs anyway, plus a teacher forward pass. On 1.2k retain samples a run takes seconds on a CPU.
4. **Its failure modes are documented and can be stated before the run:** oscillation, retain-set leakage, and failure when rewinding stops too early. This lets the project write falsifiable hypotheses before running.
5. **It is mechanistically distinct** from FT (retain descent only) and from GA (forget ascent). It is a distillation-based method.

**Costs and caveats.**
- SCRUB has 5–7 hyperparameters, which creates a selection-bias risk. Pre-register a small grid. Choose the configuration by a criterion *not computed on audit data*, e.g. retain accuracy ≥ original − 1% and forget error on the rewinding split. Report every configuration tried.
- Implement the zero-gradient start correctly (§2).
- Carve the rewinding split out of the non-member pool. This reduces audit sample sizes slightly; for example, take it from the test split, which the audit never uses.

**Runner-up: random-label (RL) unlearning.**
- It is the simplest method to implement.
- It is the only approximate method that [Ribero26]'s relative test accepted, which makes it the natural test case for a replication of that test.
- Its expected over-forgetting makes it a good *positive control for two-sided tests*.
- If time allows, add it as a fourth condition. SalUn adds little over RL at this scale.

**Not recommended as the third method.**
- Newton/influence: on the interpolating MLP it is likely a near no-op. Use it instead in its certified form on the logistic-regression path, as a *positive control with known ε*.
- Fisher: heavy tuning for little expected effect.
- Bad Teacher: dominated by SCRUB in [Kurmanji23].
- Amnesiac: unsuitable for random forget sets with batch size 200.
