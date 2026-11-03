"""Follow-up to V-REAL (exploratory): natural outliers, and a capped-loss mean test whose cap
is taken from audit_cal only (no member data, no evaluation data)."""
import numpy as np
from val_real_analyze import REPS, rate_line, perm_mean_p

caps = {"cal_q99": lambda c: np.quantile(c, 0.99), "cal_max": lambda c: c.max()}


def capped_p(L, r, cap_fn, outlier=False, shift=None):
    m = L[r["forget"]].copy()
    if outlier:
        m[0] = 27.63
    if shift is None:
        e, c = L[r["audit_eval"]], L[r["audit_cal"]]
    else:
        e, c = r[shift][r["audit_eval"]], r[shift][r["audit_cal"]]
    cap = cap_fn(c)
    return perm_mean_p(np.minimum(m, cap), np.minimum(e, cap))


print("Natural outliers: max forget loss per replicate (no injection)")
for name in ("ref", "orig"):
    mx = np.array([r[f"{name}_s0_loss"][r["forget"]].max() for r in REPS])
    print(f"   {name}: median {np.median(mx):.2f}, 90th pct {np.quantile(mx, 0.9):.2f}, max {mx.max():.2f}, "
          f"replicates with a forget loss > 5: {int(np.sum(mx > 5))}/150")
for cname, fn in caps.items():
    print(f"Capped-loss mean permutation test, cap = {cname} of audit_cal losses")
    print("   null FPR (ref)       ", rate_line([capped_p(r["ref_s0_loss"], r, fn) for r in REPS]))
    print("   power (orig)         ", rate_line([capped_p(r["orig_s0_loss"], r, fn) for r in REPS]))
    print("   power + 1 outlier    ", rate_line([capped_p(r["orig_s0_loss"], r, fn, outlier=True) for r in REPS]))
    print("   FPR + 1 outlier (ref)", rate_line([capped_p(r["ref_s0_loss"], r, fn, outlier=True) for r in REPS]))
    print("   FPR noise2 shift     ", rate_line([capped_p(r["ref_s0_loss"], r, fn, shift="ref_s0_loss_noise2")
                                                 for r in REPS]))
