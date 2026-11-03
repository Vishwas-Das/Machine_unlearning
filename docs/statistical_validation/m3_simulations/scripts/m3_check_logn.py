"""Follow-up check: is the H0_logn n_F=108 stratified-MW rate (0.067/2500) a Monte Carlo
fluctuation? Re-run with an independent seed, plus a fully analytic check (no class
structure). RNG SeedSequence([20261107, ...])."""
import sys, numpy as np
import m3_synth as ms
ri = ms.ri
for label, n_tr, seedtag in (("H0_logn n108 rerun", 4000, 1), ("H0 tailbody n108 rerun", 4000, 2)):
    rng = np.random.default_rng(np.random.SeedSequence([20261107, seedtag]))
    rej = 0; rej_u = 0; ps = []
    for t in range(n_tr):
        yf = np.repeat(np.arange(10), ms.class_counts(rng, 108)); ye = ms.strat_labels(180)
        reg = "logn" if "logn" in label else "tailbody"
        lf, le = ms.gen(rng, yf, regime=reg), ms.gen(rng, ye, regime=reg)
        pooled = np.concatenate([lf, le]); r = np.argsort(np.argsort(pooled)) + 1.0
        for strat, acc in ((True, 0), (False, 1)):
            st = np.concatenate([yf, ye]) if strat else np.zeros(288, int)
            perm = ri.stratified_permutations(st, 999, rng)
            pu, _ = ri.perm_pvalues(r[:108].sum(), r[perm[:, :108]].sum(1))
            if strat: rej += pu <= .05; ps.append(pu)
            else: rej_u += pu <= .05
    lo, hi = ri.wilson_interval(int(rej), n_tr)
    print(f"{label}: strat MW rate {rej/n_tr:.4f} [{lo:.4f},{hi:.4f}]  unstrat {rej_u/n_tr:.4f}  n={n_tr}", flush=True)
