# Gradient-based unlearning methods (milestone 3)

Code: `src/unlearnbench/mlp_numpy.py` (exact forward/backward pass), `src/unlearnbench/gradient_unlearning.py`
(methods), `experiments/m3_unlearning_sweep.py` (exploratory sweep). Tests: `tests/test_mlp_numpy.py`,
`tests/test_gradient_unlearning.py`.

All methods share the interface of `unlearning.finetune`:

```python
new_pipeline, info = method(original_pipeline, X, y, retain_idx, forget_idx, seed, **hyperparams)
```

Common properties (all enforced by tests):

- The original pipeline is never modified. Parameters are copied out, updated in NumPy, and written into
  a deep copy (`mlp_numpy.with_params`).
- Only `X[retain_idx]` and `X[forget_idx]` are read. Test and audit indices are never passed in.
  A test fills every other row with NaN and an unknown label and checks the result is bit-identical.
- Forget samples enter only the forget term, and retain samples only the retain term. This is
  checked with a batch hook and per-term sample counters (`samples_seen_retain`, `samples_seen_forget`).
- The method is deterministic given `seed`. Retain and forget minibatch orders come from
  `numpy.random.default_rng([seed, 0])` and `default_rng([seed, 1])`.
- `info` records every hyperparameter, the derived defaults (`l2_alpha`, `max_forget_loss`), the
  optimizer step count, the sample counts, the SHA-256 of the retain and forget indices, a per-epoch
  trajectory of the full-set retain and forget cross-entropy, the divergence outcome and the runtime.
- Preprocessing must be the data-independent `ConstantScaler`. As with `finetune`, a fitted
  `StandardScaler` would keep forget-set statistics outside the weights.

## Notation

The network is f_θ, a ReLU MLP (sklearn `coefs_`/`intercepts_`) with softmax output p_θ(·|x).
D_r and D_f are the retain and forget sets, and B_r and B_f are minibatches drawn from them.
CE(B) = (1/|B|) Σ_{i∈B} −log p_θ(y_i|x_i). The L2 term follows sklearn's convention,
R(θ; n) = α/(2n) Σ_k ‖W_k‖², which covers weight matrices only and is normalised by the size
of the minibatch it is attached to. By default α is the original model's `alpha` (1e-4).
KL_T(B) = T²/|B| Σ_i KL(softmax(z_i^teacher/T) ‖ softmax(z_i^θ/T)).

The forward and backward passes reproduce sklearn exactly. Probabilities equal `predict_proba` to within 1e-13.
The loss and gradients equal sklearn's `_backprop`, including the L2 term, to 1e-10. Gradients for
mean CE, signed per-sample weights, and the tempered KL pass central finite-difference checks on a
two-hidden-layer model.

Optimizers are implemented in NumPy:
- Adam, in sklearn's form with bias correction (β₁=0.9, β₂=0.999, ε=1e-8).
- SGD with momentum.

Optional global-norm gradient clipping is on by default (`clip_norm=5.0`). The number of clipped steps is recorded.

## Divergence guard (all methods)

Before every update, the guard computes the mean CE of the current forget minibatch under the
current parameters. It trips in two cases:
- that CE exceeds `max_forget_loss` (default 10·ln K ≈ 23.0 for K=10 classes, i.e. a true-class
  probability of about 1e-10);
- any loss, gradient or updated parameter is non-finite.

What happens next depends on `on_divergence`:
- `"stop"` (default): training stops. The method returns the last parameters that passed the
  guard and sets `info["diverged"]=True`, together with `stop_reason` and `stopped_at_step`.
- `"raise"`: a `DivergenceError` is raised.

Non-finite parameters are never written into a model. The guard is evaluated on minibatches, so
the full forget-set loss of the returned model can be somewhat above the cap. Any downstream analysis
must treat a `diverged=True` run as a failed unlearning attempt, not as a successful strong forgetting.

## (B1) NegGrad+ (`neggrad_plus`)

Algorithm. Starting from θ₀ = θ_original, for t = 1..S:

    L_t(θ) = β · CE(B_r^t) − (1 − β) · CE(B_f^t) + R(θ; |B_r^t|)
    θ ← Opt(θ, clip(∇L_t(θ)))

One epoch is ceil(|D_r| / batch_size) steps, so each epoch is exactly one pass over the retain set. At
each step the forget stream supplies the next batch of `forget_batch_size` samples. The forget set is
cycled and reshuffled after every pass, so it is seen about |D_r|/|D_f| ≈ 9 times as often per sample
as a retain sample. This follows the NegGrad+ baseline of Kurmanji et al. (2023). That paper names a
gradient-ascent term on the forget set combined with a descent term on the retain set, weighted by β.

Hyperparameters and defaults: `beta=0.9`, `epochs=5`, `lr=1e-3` (Adam; the original model's
learning rate), `batch_size=64`, `forget_batch_size=batch_size`, `clip_norm=5.0`, `l2_alpha=None`
(the original's α). The defaults before the sweep were set from the original's training
hyperparameters and one smoke run on exploratory seed 3001. The recommended setting below comes from
the sweep.

Cost: S forward/backward passes on |B_r| + |B_f| samples. For digits (|D_r|≈970) with 5 epochs and
batch 64, that is 80 steps and about 0.2–0.3 s on this CPU.

Known failure modes:
- β controls a very sharp trade-off. On exploratory seed 3001, β=0.5 destroyed the model (test
  accuracy 0.50) while β=0.8–0.95 kept test accuracy at about 0.96. The ascent term is unbounded,
  so once forget CE grows its gradient can dominate.
- Over-forgetting. The method can push forget accuracy and loss *past* the retrained reference.
  For a random forget set, the reference still classifies about 96–99% of the forget samples
  correctly, because they look like any other digit. Very high forget loss is itself a signal that
  differs from the reference (a "Streisand effect" for membership audits).
- The objective is applied to random forget samples, which are drawn from the same distribution
  as the retain samples. Ascent on them also damages generalisation (test CE rises together with
  forget CE).
- Ordering sensitivity: results depend on the minibatch order (seed). The sweep quantifies this.

What it does NOT guarantee: no bound on the distance to a retrained model, in parameters or in
outputs, and no certified or differential-privacy-style guarantee. A reduced membership-attack
signal is not evidence that the forget set's influence has been removed. Any match to the
reference is empirical, and only for the metrics measured.

## (B2) Gradient ascent (`gradient_ascent`), diagnostic only

    L_t(θ) = − CE(B_f^t) + R(θ; |B_f^t|)

One epoch is one pass over the forget set. No retain sample is read; `retain_idx` is only checked
for disjointness. Defaults: `epochs=5`, `lr=1e-3`, `batch_size=32`, `clip_norm=5.0`.

The point of this variant is to show what the retain term in NegGrad+ contributes. Without repair,
utility collapses quickly. On seed 3001, 5 epochs dropped test accuracy from 0.956 to 0.847, and
20 epochs tripped the divergence guard with test accuracy ≈ 0.10. **Not recommended as an unlearning
method.** It carries the same lack of guarantees as NegGrad+.

## (C) SCRUB (`scrub`)

Kurmanji, Triantafillou, Hayes and Triantafillou, "Towards Unbounded Machine Unlearning",
NeurIPS 2023. The teacher is the original model, frozen; its tempered probabilities on D_r and D_f
are computed once. The student starts at the teacher. For epoch e = 1..E:

    if e ≤ M (max-pass): for each forget batch B_f (one pass over D_f, reshuffled)
        θ ← Opt(θ, clip(∇[ −w_f · KL_T(B_f) ]))
    min-pass: for each retain batch B_r (one pass over D_r, reshuffled)
        θ ← Opt(θ, clip(∇[ w_kl · KL_T(B_r) + w_ce · CE(B_r) + R(θ; |B_r|) ]))

The max and min passes share a single optimizer state, as in the reference implementation.
Hyperparameters and defaults:
- `epochs` E = 5, `max_epochs` M = 2;
- `lr=1e-3` (Adam); `temperature` T = 4, with the T² scaling of Hinton et al.;
- `kl_weight=1.0`, `ce_weight=1.0`, `forget_weight=1.0`;
- `batch_size=64`, `forget_batch_size=32`, `clip_norm=5.0`.

The structure (alternating passes, M < E, temperature-scaled KL) follows the paper. The paper's
reference code uses SGD and other weightings for CIFAR-scale networks. Those values were not
re-verified here, and they do not transfer to this MLP. Every value used is recorded in `info`.

Cost: M·|D_f| + E·|D_r| sample-gradients, plus one teacher forward pass over D_r ∪ D_f. That is
about 0.3–0.7 s on digits.

Why SCRUB as the third method:

| Candidate | Feasibility here | Cost | Expected strength / issues |
|---|---|---|---|
| SCRUB | Needs only CE + KL gradients (implemented) | Cheap | Established and widely used as a baseline. It has an explicit utility-preservation term and a teacher anchor, and it differs in kind from NegGrad+ (distillation, not label loss) |
| Random-relabel fine-tuning (Graves et al. 2021) | Trivial | Cheap | Pushes forget samples toward *wrong* labels. For random, in-distribution forget sets this over-forgets relative to a reference that still classifies them correctly |
| Fisher forgetting (Golatkar et al. 2020) | Diagonal Fisher is cheap | Cheap | Adds Fisher-scaled noise. Known to cost a lot of accuracy, and its guarantee depends on a quadratic approximation |
| Newton / influence removal | Full Hessian is 4810² ≈ 23M entries (185 MB): feasible | Moderate | The model is non-convex and not at an exact optimum (Adam, finite iterations), so the Hessian is indefinite and needs damping. With 108 samples removed, a single Newton step is outside the approximation's validity, so the result is unreliable |

Known failure modes:
- **The first max-pass does nothing.** The student starts *at* the teacher, where
  KL(teacher‖student) has an exact zero gradient. The first max-pass therefore makes zero updates
  (Adam with zero gradient gives a zero step). Forgetting only starts after the first min-pass has
  moved the student. With few max epochs, SCRUB is therefore much weaker than NegGrad+ on this problem.
- **All-or-nothing behaviour in lr.** With Adam the update is nearly invariant to the scale of
  `forget_weight` within a max-pass, so `lr` is the effective knob. On seed 3001, lr=3e-3 barely
  moved the forget loss (0.018→0.038), while lr=1e-2 at T=4 diverged (guard tripped, test
  accuracy ≈ 0.27). The max-step KL is unbounded, and the paper's own remedy is to stop max-steps
  early, which is what M does.
- Order and schedule sensitivity: M, E and the forget/retain batch sizes jointly decide the ratio
  of max-steps to min-steps.
- The paper's "rewinding" variant (choosing a checkpoint whose forget error matches a validation
  error), meant for the membership-privacy setting, is NOT implemented.

What it does NOT guarantee: the same as NegGrad+. SCRUB has no formal guarantee. "Staying close to
the teacher on retain" and "moving away on forget" do not imply being close to a retrained model.

## Hyperparameter selection protocol (fixed BEFORE running the sweep)

Seed registry: `base_seed` 0 is reserved for the confirmatory run and is never used here. 1000 and
2000 are already used elsewhere. The sweep uses `base_seed=3000` only, with replicate seeds derived
by the same `controlled.replicate_seeds` procedure as the confirmatory experiment.

Data and model: `configs/controlled/digits_mlp.yaml` (digits, 64-unit MLP, random 10% forget,
audit pool held out). For each exploratory replicate, an original model (train) and reference_a
(retain only) are trained exactly as in the controlled experiment. **The audit_cal and audit_eval
splits are never read by the sweep.** Retain and forget metrics, and test metrics of the
*exploratory* replicates, are used. Those test splits are disjoint from the training data of their
own replicate. They are not the confirmatory replicate's test split, but the same dataset is
re-split, so exploratory test rows can be confirmatory training rows. That is acceptable for
choosing hyperparameters but must be stated.

Each configuration runs on R=3 replicates × 3 shuffle seeds (the unlearning `seed`, which
controls minibatch order). Metrics are paired per replicate against that replicate's original and
reference.

**Selection criterion.** Among the configurations of a method:

1. Admissibility:
   - no run diverged (`diverged=False` in all 9 runs);
   - mean paired drop in retain accuracy (original − unlearned) ≤ 1.0 percentage point;
   - mean paired drop in test accuracy ≤ 1.0 percentage point.
2. Among admissible configurations, choose the one minimising the forget-loss gap
   G = mean over runs of |CE_forget(unlearned) − CE_forget(reference_a)|.
   Forget CE, not forget accuracy, is the target because forget accuracy differs between original
   (≈1.00) and reference (≈0.96–0.99) by only a few of the ≈108 samples.
3. Tie-break: if two configurations' G differ by < 0.005, take the one with fewer optimizer steps.
4. If no configuration is admissible, no setting is recommended for that method.

Gradient ascent is swept and scored by the same rule for transparency, but it is a diagnostic and
is never recommended.

Ordering sensitivity is reported as the within-replicate standard deviation over shuffle seeds,
pooled over replicates, of forget CE and test accuracy.

## Sweep results

(Filled in after the sweep; see below.)
