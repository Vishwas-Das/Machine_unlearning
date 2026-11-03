"""M3 synthetic simulations (exploratory). Type I error, power, outlier robustness and
distribution shift for every candidate statistic, unstratified and class-stratified, in
both directions, at n_F in {25, 50, 108, 250}, with n_E = n_C = 180.

Usage (from this folder):
    python m3_synth.py            # full run, 6 processes, writes ../results/synth_pvalues/*.npz
    python m3_synth.py --quick    # smoke test

The losses are synthetic and the generator is NOT fitted to the digits data. Shapes:
  "tailbody": a 10-class mixture of a log-normal body near 1e-3 and an exponential tail;
              class difficulty varies (tail mass 0.033..0.187, mean 0.11)
  "logn":     log-normal losses (a poorly generalising model, no separate tail)
RNG: SeedSequence([20261104, scenario_index, size_index, chunk]).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REF = HERE.parents[2] / "methodology" / "statistics" / "REFERENCE_IMPLEMENTATION.py"
_spec = importlib.util.spec_from_file_location("refimpl", REF)
ri = importlib.util.module_from_spec(_spec)
sys.modules["refimpl"] = ri
_spec.loader.exec_module(ri)

OUT = HERE.parent / "results" / "synth_pvalues"
N_E = N_C = 180
SIZES = (25, 50, 108, 250)
B = 999
K = 10
W = np.linspace(0.3, 1.7, K)                 # class difficulty multiplier
TAIL0 = 0.11 * W                             # class tail mass
MU0 = -3.0 + np.linspace(-0.3, 0.3, K)       # class body log10 location
LN_MU = -1.0 + np.linspace(-0.5, 0.5, K)     # log-normal regime, natural-log location
CLIP = -np.log(1e-12)                        # 27.63, the project's clipped loss

# Linear-score candidates (all go through the S_F = sum phi machinery)
LINEAR = ("mw_rank", "capped_mean", "capped_q90", "capped_q99", "high_tail", "low_tail", "raw_mean")
OTHER = ("welch_t", "trimmed10")
CANDS = [f"{c}|{s}" for s in ("unstrat", "strat") for c in LINEAR + OTHER]


def gen(rng, labels, regime="tailbody", tail_mult=1.0, tail_scale=1.0, body_mult=1.0,
        mix_down=0.0, mix_up=0.0, ln_shift=0.0, class_tail_mult=None):
    n = len(labels)
    if regime == "logn":
        out = np.exp(rng.normal(LN_MU[labels] + ln_shift, 1.2, n))
    else:
        tm = TAIL0[labels] * tail_mult
        if class_tail_mult is not None:
            tm = tm * class_tail_mult[labels]
        is_tail = rng.random(n) < np.clip(tm, 0, 1)
        body = 10 ** rng.normal(MU0[labels], 0.5, n) * body_mult
        tail = (rng.exponential(1.0, n) + 0.1) * tail_scale
        out = np.where(is_tail, tail, body)
    if mix_down > 0:                           # a fraction memorised: loss x 0.05
        sel = rng.random(n) < mix_down
        out = np.where(sel, out * 0.05, out)
    if mix_up > 0:                             # a fraction pushed to misclassification
        sel = rng.random(n) < mix_up
        out = np.where(sel, rng.exponential(1.0, n) + 1.0, out)
    return np.minimum(out, CLIP)


CCS = np.ones(K)
CCS[7:] = 2.0
SCEN = {
    # ---- null (membership absent) ------------------------------------------------
    "H0":            dict(kind="null"),
    "H0_logn":       dict(kind="null", regime="logn"),
    # ---- null + design / distribution shift (membership absent, A2 or composition varied)
    "shift_imb_hard": dict(kind="null", f_weights=W),          # F oversamples hard classes
    "shift_imb_easy": dict(kind="null", f_weights=2.0 - W),    # F oversamples easy classes
    "shift_cov":     dict(kind="null", nonmem=dict(tail_mult=1.4, body_mult=1.5)),
    "shift_ccs":     dict(kind="null", nonmem=dict(class_tail_mult=CCS)),
    # ---- null + contamination of F
    "H0_out1_hi":    dict(kind="null", outliers=(1, CLIP)),
    "H0_out3_hi":    dict(kind="null", outliers=(3, CLIP)),
    "H0_out1_lo":    dict(kind="null", outliers=(1, 1e-8)),
    "H0_out3_lo":    dict(kind="null", outliers=(3, 1e-8)),
    # ---- under-forgetting alternatives (F lower)
    "U_tailmass":    dict(kind="U", mem=dict(tail_mult=0.3)),
    "U_tailmag":     dict(kind="U", mem=dict(tail_scale=0.3)),
    "U_body":        dict(kind="U", mem=dict(body_mult=0.5)),
    "U_mix":         dict(kind="U", mem=dict(mix_down=0.3)),
    "U_logn":        dict(kind="U", regime="logn", mem=dict(ln_shift=-0.35)),
    "U_tailmass_out1": dict(kind="U", mem=dict(tail_mult=0.3), outliers=(1, CLIP)),
    "U_tailmass_out3": dict(kind="U", mem=dict(tail_mult=0.3), outliers=(3, CLIP)),
    # ---- over-forgetting alternatives (F higher)
    "O_tailmass":    dict(kind="O", mem=dict(tail_mult=2.3)),
    "O_tailmag":     dict(kind="O", mem=dict(tail_scale=3.0)),
    "O_body":        dict(kind="O", mem=dict(body_mult=2.0)),
    "O_mix":         dict(kind="O", mem=dict(mix_up=0.15)),
    "O_logn":        dict(kind="O", regime="logn", mem=dict(ln_shift=0.35)),
    "O_tailmass_out1": dict(kind="O", mem=dict(tail_mult=2.3), outliers=(1, 1e-8)),
    "O_tailmass_out3": dict(kind="O", mem=dict(tail_mult=2.3), outliers=(3, 1e-8)),
}
N_TRIALS = {s: (2500 if s in ("H0", "H0_logn") else 2000 if s.startswith("shift") else
                1000) for s in SCEN}


def class_counts(rng, n, weights=None):
    if weights is None:                        # SRS of a stratified train set (~108 per class)
        return rng.multivariate_hypergeometric(np.full(K, 108), n)
    return rng.multinomial(n, weights / weights.sum())


def strat_labels(n):
    base = np.repeat(np.arange(K), n // K)
    return np.concatenate([base, np.arange(n - len(base))])


def candidate_pvalues(lf, le, lc, yf, ye, rng):
    """(p_under, p_over) arrays over CANDS, with shared permutations within each strat mode."""
    nf = len(lf)
    pooled = np.concatenate([lf, le])
    sc = ri.score_table(pooled, lc)
    sc["capped_q90"] = np.minimum(pooled, ri.calibration_quantile(lc, 0.90))
    sc["capped_q99"] = np.minimum(pooled, ri.calibration_quantile(lc, 0.99))
    pu, po = [], []
    for mode in ("unstrat", "strat"):
        strata = np.concatenate([yf, ye]) if mode == "strat" else np.zeros(len(pooled), int)
        perm = ri.stratified_permutations(strata, B, rng)
        fpos, epos = perm[:, :nf], perm[:, nf:]
        for c in LINEAR:
            phi = sc[c]
            a, b = ri.perm_pvalues(phi[:nf].sum(), phi[fpos].sum(axis=1))
            pu.append(a); po.append(b)
        # Welch t of F - E (under = small)
        def welch(xf, xe):
            mf, me = xf.mean(-1), xe.mean(-1)
            vf, ve = xf.var(-1, ddof=1), xe.var(-1, ddof=1)
            return (mf - me) / np.sqrt(vf / xf.shape[-1] + ve / xe.shape[-1] + 1e-300)
        obs = float(welch(lf, le)); nul = welch(pooled[fpos], pooled[epos])
        a, b = ri.perm_pvalues(obs, nul); pu.append(a); po.append(b)
        # 10% trimmed mean of F - E
        obs = stats.trim_mean(lf, 0.1) - stats.trim_mean(le, 0.1)
        nul = stats.trim_mean(pooled[fpos], 0.1, axis=1) - stats.trim_mean(pooled[epos], 0.1, axis=1)
        a, b = ri.perm_pvalues(float(obs), nul); pu.append(a); po.append(b)
    return np.array(pu), np.array(po)


def run_task(args):
    scen, si, n_f, chunk, n_trials, out = args
    cfg = SCEN[scen]
    rng = np.random.default_rng(np.random.SeedSequence([20261104, list(SCEN).index(scen), si, chunk]))
    regime = cfg.get("regime", "tailbody")
    PU = np.empty((n_trials, len(CANDS))); PO = np.empty_like(PU); LEG = np.empty(n_trials)
    for t in range(n_trials):
        yf = np.repeat(np.arange(K), class_counts(rng, n_f, cfg.get("f_weights")))
        ye, yc = strat_labels(N_E), strat_labels(N_C)
        nonmem = dict(regime=regime, **cfg.get("nonmem", {}))
        mem = dict(regime=regime, **cfg.get("mem", {}))
        lf = gen(rng, yf, **mem)
        le, lc = gen(rng, ye, **nonmem), gen(rng, yc, **nonmem)
        if "outliers" in cfg:
            k, v = cfg["outliers"]
            lf[rng.choice(n_f, k, replace=False)] = v
        PU[t], PO[t] = candidate_pvalues(lf, le, lc, yf, ye, rng)
        LEG[t] = stats.mannwhitneyu(lf, le, alternative="less").pvalue
    np.savez(Path(out) / f"{scen}__n{n_f}__c{chunk}.npz", pu=PU, po=PO, legacy_mw=LEG)
    return scen, n_f, chunk, n_trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = OUT.parent / "synth_quick" if a.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.txt").write_text("\n".join(CANDS))
    tasks = []
    for scen in SCEN:
        for si, n_f in enumerate(SIZES):
            total = 20 if a.quick else N_TRIALS[scen]
            per = 250
            for chunk in range((total + per - 1) // per):
                n = min(per, total - chunk * per)
                if not (out / f"{scen}__n{n_f}__c{chunk}.npz").exists() or a.quick:
                    tasks.append((scen, si, n_f, chunk, n, str(out)))
    t0 = time.perf_counter()
    print(f"{len(tasks)} tasks", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (scen, n_f, chunk, n) in enumerate(ex.map(run_task, tasks)):
            if i % 20 == 0 or i == len(tasks) - 1:
                print(f"[{time.perf_counter() - t0:7.0f}s] {i + 1}/{len(tasks)} {scen} n={n_f} c{chunk}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
