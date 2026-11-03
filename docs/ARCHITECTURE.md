# Architecture — milestone 1

Scope: a small, deterministic workbench for training an **original** model on a
full training set and a **reference** model (retrained from scratch) on the same
training set minus a designated **forget set**, then evaluating both with
separate scripts. No unlearning or auditing algorithm is implemented yet.

## Directory layout

```
AIML_PROJECT/
├── pyproject.toml            # package metadata + dependency ranges
├── requirements-lock.txt     # exact versions used for the recorded results
├── configs/                  # experiment configs (YAML)
├── src/unlearnbench/
│   ├── config.py             # typed config dataclasses, YAML loading, validation, hashing
│   ├── data.py               # dataset loading, deterministic splits, split I/O
│   ├── models.py             # model factory (sklearn Pipeline: scaler + classifier)
│   ├── checkpoint.py         # save/load with SHA-256 integrity check + metadata
│   ├── metrics.py            # classification metrics, model-comparison metrics
│   ├── runlog.py             # run directories, environment capture, JSON I/O
│   ├── train.py              # CLI: build splits, train original + reference models
│   └── evaluate.py           # CLI: load artifacts, compute and write metrics
├── tests/                    # pytest suite
├── runs/                     # experiment outputs (one directory per run)
└── docs/                     # architecture + engineering report
```

## Data flow

```
             config.yaml
                 │
                 ▼
   ┌───────────────────────────┐
   │ train.py                  │
   │  load_dataset()           │
   │  make_splits(split_seed)  │──► splits.npz  (train/test/forget/retain indices)
   │                           │
   │  for seed in model_seeds: │
   │    original  ← fit(train) │──► checkpoints/original_seed{s}.joblib + .json
   │    reference ← fit(retain)│──► checkpoints/reference_seed{s}.joblib + .json
   │                           │──► manifest.json (config, hashes, env, timings)
   └───────────────────────────┘
                 │  (run directory on disk is the only interface)
                 ▼
   ┌───────────────────────────┐
   │ evaluate.py               │
   │  verify dataset/split/ckpt│
   │   hashes + each model's   │
   │   training-index hash     │
   │  per model × {retain,     │
   │    forget, test} metrics  │──► metrics.json
   │   (class mode: test also  │
   │    split by forgotten     │
   │    class / other classes) │
   │  original vs reference    │
   │    comparison per split   │
   │  mean/std over seeds      │
   └───────────────────────────┘

 Index sets (disjoint by construction, checked at runtime and in tests):
   dataset = train ∪ test          train = retain ∪ forget
   original model sees: train      reference model sees: retain only
   test is never used for training or model selection
```

## Key design decisions

| Decision | Reason |
|---|---|
| scikit-learn only (no PyTorch yet) | Bundled datasets need no download; fast on a laptop CPU; deterministic. A torch backend can be added behind `models.build_model` later. |
| Scaler lives *inside* the model Pipeline | Each model fits preprocessing on its own training indices only, so the reference model's scaler never sees forget-set statistics. |
| Splits stored as index arrays + SHA-256 | Exact split is reproducible, auditable and checked before evaluation. |
| Training and evaluation are separate processes | Evaluation can only use what is on disk; it cannot silently reuse in-memory state from training. |
| Checkpoints via joblib + SHA-256 sidecar | Standard for sklearn. Pickle-based, so only load checkpoints you created. |
| Multiple model seeds per run | Gives a mean/std across seeds instead of a single number. |
| Probability columns aligned to the full label set | A reference model trained without a forgotten class has fewer `classes_`; alignment keeps metrics comparable. |

## Planned (not implemented)

- Unlearning methods (e.g. fine-tuning on retain, gradient ascent on forget).
- Auditing / verification methods (e.g. membership-inference style tests, statistical tests comparing unlearned vs reference models).
- PyTorch model backend for gradient-based methods.
- Larger datasets.
