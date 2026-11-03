"""M3 real-model exploratory run (base_seed 3000; within the 3000-3999 exploratory range).

Per replicate r (100 replicates), using the project's make_splits and train_model read-only
with the controlled digits_mlp config:
  split A (config as is, n_F = 108):
    relabel100: trained on retain + ALL forget samples with a random WRONG label
    relabel25:  trained on retain + a random 25% of forget with wrong labels (others unused)
    relabel10:  as relabel25 with 10%
    These are real "over-forgetting" models: forget-set true-label losses are pushed above
    those of non-members, as random-label unlearning methods do.
  split B (forget_fraction = 250/1077 -> n_F = 250):
    ref250 (retain only; H0 true) and orig250 (retain + forget; membership present)
Outputs ../results/real3000/rep*.npz with the per-sample losses for all 1797 samples.
BLAS is limited to one thread; 6 processes.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(r"V:\PROJECTS\Projects_5th_sem\AIML_PROJECT")
OUT = Path(__file__).resolve().parent.parent / "results" / "real3000"
BASE_SEED = 3000
N_REPS = 100


def work(r):
    import warnings
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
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
    st = [int(v) for v in ss.generate_state(10)]
    sA, sB = st[0], st[1]
    out = {"y": y}
    t0 = time.perf_counter()

    def loss_of(model):
        return per_sample_loss(aligned_proba(model, X, labels), y, labels)

    # split A: over-forgetting proxies
    a = make_splits(y, cfg.data, sA)
    for k in ("forget", "retain", "audit_cal", "audit_eval"):
        out[f"A_{k}"] = getattr(a, k)
    rng = np.random.default_rng([BASE_SEED, r, 7])
    for j, (name, frac) in enumerate((("relabel100", 1.0), ("relabel25", 0.25), ("relabel10", 0.10))):
        n_sel = int(round(frac * len(a.forget)))
        sel = np.sort(rng.choice(a.forget, n_sel, replace=False))
        wrong = (y[sel] + rng.integers(1, len(labels), n_sel)) % len(labels)
        Xa = np.concatenate([X[a.retain], X[sel]])
        ya = np.concatenate([y[a.retain], wrong])
        m, _ = train_model(cfg.model, Xa, ya, np.arange(len(ya)), st[2 + j])
        out[f"{name}_loss"] = loss_of(m)
        out[f"{name}_relabelled"] = sel
    # split B: n_F = 250
    dB = replace(cfg.data, forget_fraction=250 / 1077)
    b = make_splits(y, dB, sB)
    for k in ("forget", "retain", "audit_cal", "audit_eval"):
        out[f"B_{k}"] = getattr(b, k)
    m, _ = train_model(cfg.model, X, y, b.retain, st[5]); out["ref250_loss"] = loss_of(m)
    m, _ = train_model(cfg.model, X, y, b.train, st[6]); out["orig250_loss"] = loss_of(m)
    np.savez(OUT / f"rep{r:03d}.npz", **out)
    return r, time.perf_counter() - t0, len(a.forget), len(b.forget)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [r for r in range(N_REPS) if not (OUT / f"rep{r:03d}.npz").exists()]
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("M3_WORKERS", "6"))) as ex:
        for r, sec, nfa, nfb in ex.map(work, todo):
            print(f"rep {r} done {sec:.1f}s nF_A={nfa} nF_B={nfb} (elapsed {time.perf_counter() - t:.0f}s)", flush=True)
    print("ALL DONE", flush=True)
