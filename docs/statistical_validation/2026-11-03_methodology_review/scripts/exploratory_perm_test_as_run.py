# EXACT exploratory code that was run once on pilot checkpoints (runs/pilot_a) after the
# pilot. It is NOT part of the project package. Reproduced verbatim for review.
import json, numpy as np
from unlearnbench.checkpoint import load_checkpoint
from unlearnbench.data import load_dataset, load_splits
from unlearnbench.metrics import aligned_proba
from unlearnbench.audit import per_sample_loss
X, y = load_dataset("digits"); labels = np.unique(y)
rng = np.random.default_rng(0)
def perm_p(m, n, B=5000):
    obs = n.mean() - m.mean(); pool = np.r_[m, n]; k = len(m); cnt = 0
    for _ in range(B):
        rng.shuffle(pool); cnt += (pool[k:].mean() - pool[:k].mean()) >= obs
    return (cnt + 1) / (B + 1)
for c in ["original", "reference_a", "reference_b", "dup3_stress", "finetune_k20"]:
    out = []
    for r in range(5):
        d = f"runs/pilot_a/replicates/r{r:03d}"; s = load_splits(d + "/splits.npz")
        m, _ = load_checkpoint(f"{d}/{c}.joblib")
        L = per_sample_loss(aligned_proba(m, X, labels), y, labels)
        fm, ev = L[s.forget], L[s.audit_eval]
        q = np.quantile(ev, [0.5, 0.9])
        out.append(f"perm_p={perm_p(fm, ev):.3f} mean {fm.mean():.3f}/{ev.mean():.3f} med {np.median(fm):.1e}/{q[0]:.1e} >0.1: {np.mean(fm>0.1):.2f}/{np.mean(ev>0.1):.2f}")
    print(c); [print("   ", o) for o in out]
