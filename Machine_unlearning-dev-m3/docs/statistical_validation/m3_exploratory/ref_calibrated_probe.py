"""EXPLORATORY probe (E1 checkpoints, base_seed 3100): reference-calibrated audit.

d_i = loss_audited(i) - loss_auditor_reference(i), auditor reference = reference_b (an
independent retrain on retain). Same confirmatory family (stratified, Holm, two directions)
applied to d instead of raw loss. For reference_a the null (no forget influence) is true.
"""
import sys
from pathlib import Path

import numpy as np

from unlearnbench import audit_family as af
from unlearnbench.audit import per_sample_loss
from unlearnbench.checkpoint import load_checkpoint
from unlearnbench.data import load_dataset, load_splits
from unlearnbench.metrics import aligned_proba

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/m3_exploratory/e1_main")
X, y = load_dataset("digits")
labels = np.unique(y)
conds = ["reference_a", "original", "dup3_stress", "finetune_k1", "finetune_k5", "finetune_k20",
         "neggrad_plus", "neggrad_plus_e5", "scrub", "gradient_ascent"]
counts = {c: {} for c in conds}
reps = sorted((run / "replicates").iterdir())
for rd in reps:
    s = load_splits(rd / "splits.npz")
    ref_b, _ = load_checkpoint(rd / "reference_b.joblib")
    lb = per_sample_loss(aligned_proba(ref_b, X, labels), y, labels)
    for c in conds:
        m, _ = load_checkpoint(rd / f"{c}.joblib")
        d = per_sample_loss(aligned_proba(m, X, labels), y, labels) - lb
        res = af.audit(d[s.forget], d[s.audit_eval], d[s.audit_cal], y[s.forget], y[s.audit_eval],
                       seed=[int(rd.name[1:]), 11], n_perm=2999)
        counts[c][res.verdict] = counts[c].get(res.verdict, 0) + 1
n = len(reps)
print(f"reference-calibrated family, {n} replicates (EXPLORATORY)")
for c in conds:
    k = n - counts[c].get(af.VERDICT_NONE, 0)
    lo, hi = af.wilson_interval(k, n)
    print(f"  {c:16s} any={k:2d}/{n} [{lo:.3f},{hi:.3f}]  " +
          ", ".join(f"{v.split('_')[0]}={counts[c].get(v, 0)}" for v in
                    (af.VERDICT_UNDER, af.VERDICT_OVER, af.VERDICT_BOTH)))
