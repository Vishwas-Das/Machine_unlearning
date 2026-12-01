"""Validation experiment V-REAL (exploratory; review only; NOT the project's 50-replicate run).

Re-uses the project's split/model code read-only. For each replicate (base_seed 2000,
disjoint from pilot=1000 and full=0):
  - make_splits with the controlled config's data settings
  - train reference (retain only) and original (full train) MLPs with the controlled config
  - save per-sample losses for all 1797 samples (clean inputs, and inputs with additive
    Gaussian pixel noise sigma in {1, 2} on a 0..16 scale, used for distribution-shift checks)
For replicates < N_SEED_REPS, also train extra model seeds for seed-sensitivity analysis.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(r"V:\PROJECTS\Projects_5th_sem\AIML_PROJECT")
OUT = Path(__file__).parent / "real"
N_REPS = 150
N_SEED_REPS = 10
EXTRA_SEEDS = 4
BASE_SEED = 2000


def work(r):
    import warnings
    import numpy as np
    from unlearnbench.audit import per_sample_loss
    from unlearnbench.controlled import load_controlled_config
    from unlearnbench.data import load_dataset, make_splits
    from unlearnbench.metrics import aligned_proba
    from unlearnbench.models import train_model

    warnings.simplefilter("ignore")
    cfg = load_controlled_config(ROOT / "configs" / "controlled" / "digits_mlp.yaml")
    X, y = load_dataset("digits")
    labels = np.unique(y)
    ss = np.random.SeedSequence(BASE_SEED).spawn(N_REPS)[r]
    # 1 split seed + 2 model seeds (ref, orig) for each of 1 + EXTRA_SEEDS seed slots.
    split_seed, *model_seeds = (int(v) for v in ss.generate_state(1 + 2 * (1 + EXTRA_SEEDS)))
    s = make_splits(y, cfg.data, split_seed)
    noise_rng = np.random.default_rng([BASE_SEED, r, 99])
    X1 = np.clip(X + noise_rng.normal(0, 1.0, X.shape), 0, 16)
    X2 = np.clip(X + noise_rng.normal(0, 2.0, X.shape), 0, 16)

    out = {"y": y, "split_seed": split_seed}
    for name in ("train", "test", "forget", "retain", "audit_cal", "audit_eval"):
        out[name] = getattr(s, name)
    n_seeds = 1 + (EXTRA_SEEDS if r < N_SEED_REPS else 0)
    t0 = time.perf_counter()
    for role, idx in (("ref", s.retain), ("orig", s.train)):
        for j in range(n_seeds):
            seed = model_seeds[(0 if role == "ref" else 1) + 2 * j]
            m, _ = train_model(cfg.model, X, y, idx, seed)
            out[f"{role}_s{j}_loss"] = per_sample_loss(aligned_proba(m, X, labels), y, labels)
            if j == 0:
                out[f"{role}_s0_loss_noise1"] = per_sample_loss(aligned_proba(m, X1, labels), y, labels)
                out[f"{role}_s0_loss_noise2"] = per_sample_loss(aligned_proba(m, X2, labels), y, labels)
                out[f"{role}_s0_n_iter"] = m.named_steps["clf"].n_iter_
    np.savez(OUT / f"rep{r:03d}.npz", **out)
    return r, time.perf_counter() - t0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    OUT.mkdir(exist_ok=True)
    todo = [r for r in range(N_REPS) if not (OUT / f"rep{r:03d}.npz").exists()]
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r, sec in ex.map(work, todo):
            print(f"rep {r} done {sec:.1f}s (elapsed {time.perf_counter() - t:.0f}s)", flush=True)
    print("ALL DONE", flush=True)
