# unlearnbench — machine-unlearning research workbench (milestone 1)

A small, deterministic Python workbench for experiments that compare an
**original** model (trained on the full training split) with a **reference**
model (retrained from scratch on the training split minus a designated
**forget set**). It is groundwork for research on verifying machine unlearning.
The research question has not been finalised, and **no unlearning or auditing
method is implemented yet** (see [What is and is not implemented](#what-is-and-is-not-implemented)).

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Status and limitations: [docs/ENGINEERING_REPORT.md](docs/ENGINEERING_REPORT.md)

## Setup

Tested on Windows 11, Python 3.12.10, CPU only. No GPU and no downloads beyond
pip packages: all datasets ship inside scikit-learn.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Windows (Git Bash):    source .venv/Scripts/activate
# Linux/macOS:           source .venv/bin/activate
python -m pip install -r requirements-lock.txt   # exact versions used for the recorded results
python -m pip install -e ".[test]"               # installs the unlearnbench package
```

`pyproject.toml` lists minimum version ranges. `requirements-lock.txt` pins the
exact versions used to produce the results below.

### Dependencies

| Package | Why |
|---|---|
| numpy | arrays, index sets, RNG |
| scikit-learn | bundled datasets, models (LogisticRegression, MLPClassifier), StandardScaler, metrics |
| PyYAML | experiment configs (`yaml.safe_load` only) |
| joblib (via scikit-learn) | model checkpoint serialisation |
| pytest | test suite |

## Run

```bash
python -m pytest                                    # test suite

# Experiment 1: random 10% of the training split is forgotten; MLP; 5 model seeds
python -m unlearnbench.train    --config configs/digits_mlp_random.yaml
python -m unlearnbench.evaluate --run-dir runs/<run directory printed by train>

# Experiment 2: all training samples of digit 3 are forgotten; logistic regression
python -m unlearnbench.train    --config configs/digits_logreg_class.yaml
python -m unlearnbench.evaluate --run-dir runs/<run directory printed by train>
```

Without `--run-dir`, training creates `runs/<name>_<UTC timestamp>_<config hash>/`.
Pass `--run-dir PATH` for a fixed path. The path must not already exist, so
runs are never overwritten.

### Run directory contents

| File | Content |
|---|---|
| `config.yaml` | resolved config (all defaults filled in) |
| `splits.npz` | index arrays `train`, `test`, `forget`, `retain` into the full dataset |
| `checkpoints/{original,reference}_seed{N}.joblib` | fitted sklearn Pipelines |
| `checkpoints/*.json` | per-checkpoint metadata: SHA-256, training split, n_train, hash of the training indices, fit time, iterations/convergence |
| `manifest.json` | config + hash, dataset hash, split hash/sizes/class counts, checkpoint list, environment (Python, OS, package versions, BLAS threads, git commit), total runtime |
| `metrics.json` | per-seed and aggregated (mean, sample std) metrics, original-vs-reference comparisons, eval environment, eval code hash, eval runtime |

Evaluation runs in a separate process. Before computing any metric it checks:

- The dataset and the split file match the hashes in the manifest, and the splits satisfy the required set relations.
- Each checkpoint matches its manifest SHA-256.
- Each checkpoint's role and seed (taken from the manifest) agree with its sidecar.
- Each model was trained on the right split, checked against the hash of its training indices and its scaler's sample count.
- There is exactly one original and one reference model per configured seed.

These checks catch accidental corruption and mix-ups. They do not protect against
deliberate tampering, because the manifest itself is not signed.
`manifest.json` and `metrics.json` both record a SHA-256 of the package source
(`code_sha256`), because the project is not a git repository.

## Config reference

```yaml
name: digits_mlp_random        # filesystem-safe run name
split_seed: 0                  # train/test split + forget-set selection
model_seeds: [0, 1, 2, 3, 4]   # one original + one reference model per seed
output_dir: runs
data:
  name: digits                 # digits | iris | wine | breast_cancer (bundled with sklearn)
  test_size: 0.25              # stratified
  forget_mode: random          # random | class
  forget_fraction: 0.1         # random mode: fraction of the training split
  forget_class: null           # class mode: label whose training samples are all forgotten
model:
  kind: mlp                    # logreg | mlp
  params: {hidden_layer_sizes: [64], max_iter: 300}   # passed to the sklearn estimator
```

Unknown keys are rejected. Seeds go in `model_seeds`, not `params.random_state`.

## Example results (actual output, `runs/example_*`)

Produced by the two configs above with `--run-dir runs/example_<config name>`.
Values are mean ± sample std over model seeds. The split is fixed (`split_seed: 0`),
so the std reflects **model-seed variation only, not split variation**.

**digits, MLP, random 10% forget** (train 1347 / retain 1212 / forget 135 / test 450; 5 seeds)

| model | split | accuracy | macro-F1 | log-loss |
|---|---|---|---|---|
| original | retain | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0065 ± 0.0002 |
| original | forget | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0051 ± 0.0005 |
| original | test | 0.9769 ± 0.0043 | 0.9769 ± 0.0044 | 0.0914 ± 0.0175 |
| reference | retain | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0071 ± 0.0004 |
| reference | forget | 0.9896 ± 0.0066 | 0.9901 ± 0.0064 | 0.0378 ± 0.0118 |
| reference | test | 0.9782 ± 0.0043 | 0.9783 ± 0.0043 | 0.0900 ± 0.0150 |

On the forget set, the original and reference models agree on
0.9896 ± 0.0066 of predictions. The mean total-variation distance between
their predictive distributions is 0.0210 ± 0.0045.

**digits, logistic regression, forget class 3** (forget = 137 training samples; test = 450, of which 46 are class 3; 3 seeds)

In class mode, the test split is also reported as two parts: `test_forgotten_class` and
`test_other_classes`. A pooled test number mixes "cannot predict the removed
class" with performance on the remaining classes.

| model | split | accuracy | macro-F1 | log-loss |
|---|---|---|---|---|
| original | forget | 1.0000 | 1.0000 | 0.0346 |
| original | test (pooled) | 0.9689 | 0.9691 | 0.1140 |
| original | test_forgotten_class | 1.0000 | 1.0000 | 0.0378 |
| original | test_other_classes | 0.9653 | 0.9680 | 0.1227 |
| reference | forget | 0.0000 | 0.0000 | 27.6310* |
| reference | test (pooled) | 0.8733 | 0.8311 | 2.9101 |
| reference | test_forgotten_class | 0.0000 | 0.0000 | 27.6310* |
| reference | test_other_classes | 0.9728 | 0.9731 | 0.0954 |

On `test_other_classes`, the two models agree on 0.9876 of predictions. The
pooled-test accuracy gap of 0.0956 is entirely due to the forgotten class. On
the other classes, the reference model is 0.0074 more accurate. This is one split
and one deterministic model, so no conclusion should be drawn from that difference.

Std is 0 because lbfgs logistic regression is deterministic and does not depend on the seed.
\*The reference model never saw class 3, so it assigns that class probability 0. The log-loss
value is −log(1e-12), i.e. the clipping constant, and is not a meaningful magnitude.

**Interpretation limits.** These numbers only describe the outputs of two
models trained on different data. Agreement between a model and a retrained
reference does **not** show that information about the forget set has been
removed. These two runs use one dataset, one split and small models, so they
support no general conclusion.

Macro-F1 is averaged over the labels present in the evaluated subset's true
labels, so both models are always averaged over the same label set.

## What is and is not implemented

Implemented:
- Deterministic stratified train/test split.
- Random-subset and whole-class forget sets.
- Original and reference model training with per-model preprocessing.
- Checkpoints with SHA-256 integrity checks.
- Separate evaluation process computing accuracy, macro-F1, log-loss and confusion matrix on retain, forget and test.
- Original-vs-reference prediction agreement and total-variation distance.
- Mean/std across seeds.
- Run logging and tests.

Not implemented (planned, pending the research specification):
- Unlearning algorithms.
- Membership-inference or other auditing methods.
- Statistical hypothesis tests.
- Multiple split seeds per run.
- A PyTorch backend.
- Larger datasets.

## Security note

Checkpoints are joblib/pickle files, and loading one can execute code. Only load
checkpoints you produced yourself. The SHA-256 check detects corruption or
accidental edits, not a deliberately crafted file.

## Layout

```
configs/            example experiment configs
src/unlearnbench/   config, data, models, checkpoint, metrics, runlog, train (CLI), evaluate (CLI)
tests/              pytest suite
runs/               experiment outputs
docs/               architecture and engineering report
```
