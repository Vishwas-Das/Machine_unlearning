# Engineering report: milestone 1

Date: 2026-10-30. Scope: the reproducible workbench only. This milestone contains no research
contribution and makes no claim of novelty.

## Environment

- Windows 11 Home (build 26300), Python 3.12.10, 16 GB RAM, CPU only.
- Isolated venv in `.venv`. Exact package versions are in `requirements-lock.txt`: numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, PyYAML 6.0.3, pytest 9.2.0.
- The project directory is not a git repository. A SHA-256 of the package source is stored in each manifest instead.

## What was built

| Area | Status |
|---|---|
| Deterministic stratified train/test split, random or whole-class forget set, retain = train minus forget | implemented, tested |
| Original model (train) and reference model (retain only), scaler fitted inside each model's pipeline | implemented, tested (including a leakage test on the scaler statistics) |
| Checkpoints (joblib) with SHA-256 sidecar and manifest cross-check | implemented, tested (round trip, tampering, wrong hash) |
| Separate evaluation process: accuracy, macro-F1, log-loss, confusion matrix on retain/forget/test; class-mode split of test | implemented, tested |
| Original-vs-reference prediction agreement and mean total-variation distance, paired by seed | implemented, tested |
| Run logging: config + hash, seeds, split indices + hash, dataset hash, code hash, environment, convergence info, timings | implemented |
| Unlearning methods, auditing/MIA, statistical tests, PyTorch backend | **not implemented** |

## Test results

`python -m pytest`: **62 passed** (last run 22.7 s).

Coverage by file:

- `test_data.py`: split determinism, set relations, stratification, class mode, validation failures, I/O.
- `test_models_checkpoint.py`: training reproducibility, seed effect, leakage guard, checkpoint integrity.
- `test_metrics.py`: hand-computed metrics, missing-class alignment, macro-F1 label set.
- `test_config.py`: rejection of invalid configs.
- `test_end_to_end.py`:
  - train and evaluate on iris; bit-identical metrics on a rerun;
  - seeds actually used, and comparisons paired by seed;
  - class mode;
  - evaluation refuses tampered splits, configs, sidecars, swapped checkpoints and missing checkpoints.

One run of the identical suite took 21 minutes, against about 23 s before and after. While it ran, the
training process was mostly waiting rather than using CPU. I could not identify the cause, and it did
not recur.

## Experiments run

Both runs are stored in `runs/example_*` and the full tables are in the README.

1. **digits, MLP (64 hidden units), random 10% forget, 5 seeds.**
   - Test accuracy: original 0.9769 ± 0.0043, reference 0.9782 ± 0.0043.
   - Forget-set accuracy: original 1.0000, reference 0.9896 ± 0.0066.
   - Training took 23.9 s in total and evaluation 0.7 s.
   - The numbers were identical across three separate runs on this machine.
2. **digits, logistic regression, forget class 3, 3 seeds (identical models).**
   - The reference model scores 0 on the forgotten class by construction.
   - On the other classes it scores 0.9728, against 0.9653 for the original.

## Independent review

A separate reviewer agent read the integrated code and ran the tests. An earlier review attempt
stalled during mutation testing and produced no findings. Findings and actions:

| Finding | Action |
|---|---|
| Class mode: pooled test accuracy dominated by the forgotten class | Fixed: `test_forgotten_class` / `test_other_classes` reported separately |
| Evaluation trusted the role and seed in the sidecar and never checked what each model was trained on | Fixed: role and seed taken from the manifest; training-index hash and scaler count verified; one model per role per seed required |
| No code version recorded | Fixed: `code_sha256` in the manifest and in `metrics.json` |
| Macro-F1 label set depended on each model's predictions | Fixed: averaged over the labels present in y_true |
| Missing class-mode end-to-end test; vacuous assertions; no seed-usage or pairing test; weak split-validation tests | Fixed: 20 tests added |
| Floats and bools accepted as seeds; `forget_class` silently ignored in random mode | Fixed: rejected |
| Load-time dtype coercion hid the dtype check | Fixed |
| Evaluation environment not logged | Fixed |
| Determinism shown on one machine only; BLAS threads logged but not pinned | Open (see limitations) |

## Assumptions

- Small bundled sklearn datasets and shallow models are an adequate test bed for building the
  infrastructure. They are not representative of the models where unlearning matters in practice.
- An exact retrain on the retain set is the reference model. This is the usual reference in the
  unlearning literature, but this report cites no specific source.
- A single `split_seed` per run is enough for milestone 1.

## Limitations

- **Seed variance only.** The reported std reflects model-seed variation for one fixed split. It does
  not include split variation, and the forget set is only about 135 samples. With logistic
  regression the std is 0, because lbfgs ignores the seed.
- **Comparison metrics are descriptive.** Agreement or small distributional distance to a reference
  model does not show that the forget data's influence has been removed. Different training data
  can produce similar outputs, and similar outputs can hide differences in internal parameters.
- **Log loss for an unseen class** is fixed by the clipping constant (−log 1e-12 ≈ 27.63). It is not a
  meaningful magnitude.
- **Determinism** is shown on one machine and one set of library versions. Bit-for-bit equality across
  BLAS builds, thread counts or operating systems is not guaranteed.
- **Integrity checks** detect accidents, not adversaries. Checkpoints are pickles, and the manifest is
  unsigned.
- The `n_iter_`-based convergence flag and the convergence-warning capture are logged, but no
  experiment treats them as acceptance criteria.

## Unresolved issues

- The research question and the unlearning/verification method under study are not yet defined, so
  no auditing component exists.
- There is no hyperparameter selection protocol yet. If one is added, it must use a validation split
  carved from the training data, never the test split.

## Proposed next steps

1. Finalise the research specification: the threat model, what "verified unlearning" is supposed to
   mean, and what evidence would count.
2. Add multiple `split_seed`s per experiment, so that uncertainty includes forget-set sampling.
3. Add one or two baseline approximate unlearning methods behind a common interface. Their outputs
   would become a third model role, alongside original and reference.
4. Add a baseline membership-inference style evaluation (e.g. loss-threshold) as a *measurement*,
   with explicit statistical tests and confidence intervals.
5. If gradient-based methods are needed, add a small PyTorch backend behind `models.build_model`.
   Keep the scikit-learn path as a fast test oracle.
6. Initialise a git repository, so that runs record a commit as well as the code hash.
