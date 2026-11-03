"""M3 re-analysis of real per-sample losses (exploratory; ALREADY-SEEN data for base 2000).

Inputs:
  runs/review_validation_2026-11-03/real/rep*.npz   (V-REAL, base_seed 2000, 150 replicates)
  ../results/real3000/rep*.npz                      (M3, base_seed 3000, 100 replicates)
For every configuration, computes all candidate p-values (m3_synth.candidate_pvalues, B=1999)
and the protocol family exactly as specified (REFERENCE_IMPLEMENTATION.audit, B=1999,
exact stratified tail count).
Writes ../results/real_pvalues.npz. RNG: SeedSequence([20261106, source, r, config_index]).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3_synth as ms  # noqa: E402  (also loads REFERENCE_IMPLEMENTATION as ms.ri)

ri = ms.ri
ms.B = 1999
ROOT = HERE.parents[3]
VREAL = ROOT / "runs" / "review_validation_2026-11-03" / "real"
R3000 = HERE.parent / "results" / "real3000"
CLIP = ms.CLIP
B_AUDIT = 1999


def hard_classes():
    """5 classes with the highest mean reference loss on the TEST split, pooled over all
    V-REAL replicates (test split never enters any audit statistic)."""
    tot = np.zeros(10); cnt = np.zeros(10)
    for f in sorted(VREAL.glob("rep*.npz")):
        d = np.load(f)
        t = d["test"]
        np.add.at(tot, d["y"][t], d["ref_s0_loss"][t]); np.add.at(cnt, d["y"][t], 1)
    return np.argsort(tot / cnt)[-5:]


def configs_vreal(d, r, hard):
    y = d["y"]
    F, E, C = d["forget"], d["audit_eval"], d["audit_cal"]
    rng = np.random.default_rng([20261106, 0, r, 999])
    cfgs = {}
    for model in ("ref", "orig"):
        L = d[f"{model}_s0_loss"]
        for nf in (25, 50, 108):
            Fs = np.sort(rng.choice(F, nf, replace=False)) if nf < len(F) else F
            cfgs[f"{model}_n{nf}"] = (L[Fs], L[E], L[C], y[Fs], y[E])
        for k, v, tag in ((1, CLIP, "hi1"), (3, CLIP, "hi3"), (1, 1e-8, "lo1"), (3, 1e-8, "lo3")):
            lf = L[F].copy(); lf[rng.choice(len(F), k, replace=False)] = v
            cfgs[f"{model}_n108_{tag}"] = (lf, L[E], L[C], y[F], y[E])
        for nz in (1, 2):
            Ln = d[f"{model}_s0_loss_noise{nz}"]
            cfgs[f"{model}_noise{nz}"] = (L[F], Ln[E], Ln[C], y[F], y[E])
        Eh, Ch = E[np.isin(y[E], hard)], C[np.isin(y[C], hard)]
        cfgs[f"{model}_hardpool"] = (L[F], L[Eh], L[Ch], y[F], y[Eh])
        # class-imbalanced forget subsample (label-based, loss-blind): 50 of 108
        for tag, cls in (("imbhard", hard), ("imbeasy", np.setdiff1d(np.arange(10), hard))):
            w = np.where(np.isin(y[F], cls), 4.0, 1.0)
            Fs = np.sort(rng.choice(F, 50, replace=False, p=w / w.sum()))
            cfgs[f"{model}_{tag}50"] = (L[Fs], L[E], L[C], y[Fs], y[E])
    if "ref_s1_loss" in d.files:                       # model-seed sensitivity (reps 0..9)
        for model in ("ref", "orig"):
            for s in range(5):
                L = d[f"{model}_s{s}_loss"]
                cfgs[f"seed_{model}_s{s}"] = (L[F], L[E], L[C], y[F], y[E])
    return cfgs


def configs_3000(d):
    y = d["y"]
    cfgs = {}
    F, E, C = d["A_forget"], d["A_audit_eval"], d["A_audit_cal"]
    for m in ("relabel100", "relabel25", "relabel10"):
        L = d[f"{m}_loss"]
        cfgs[m] = (L[F], L[E], L[C], y[F], y[E])
    F, E, C = d["B_forget"], d["B_audit_eval"], d["B_audit_cal"]
    for m in ("ref250", "orig250"):
        L = d[f"{m}_loss"]
        cfgs[m] = (L[F], L[E], L[C], y[F], y[E])
    return cfgs


def work(args):
    src, path, hard = args
    d = np.load(path)
    r = int(Path(path).stem[3:])
    cfgs = configs_vreal(d, r, hard) if src == 0 else configs_3000(d)
    out = {}
    for ci, (name, (lf, le, lc, yf, ye)) in enumerate(sorted(cfgs.items())):
        rng = np.random.default_rng(np.random.SeedSequence([20261106, src, r, ci]))
        pu, po = ms.candidate_pvalues(lf, le, lc, yf, ye, rng)
        res = ri.audit(lf, le, lc, yf, ye, seed=[20261106, src, r, ci, 1], n_perm=B_AUDIT)
        resu = ri.audit(lf, le, lc, yf, ye, seed=[20261106, src, r, ci, 2], n_perm=B_AUDIT, stratify=False)
        out[name] = dict(pu=pu, po=po, verdict=res.verdict, verdict_unstrat=resu.verdict,
                         fam_pu=[res.p_under[k] for k in ri.CONFIRMATORY],
                         fam_po=[res.p_over[k] for k in ri.CONFIRMATORY],
                         legacy=res.diagnostics["legacy_mw_scipy_p_less"],
                         tpr=res.diagnostics["attack_tpr_forget"], fpr=res.diagnostics["attack_fpr_eval"])
    return src, r, out


def main():
    hard = hard_classes()
    print("hard classes (highest mean reference test loss):", sorted(hard.tolist()), flush=True)
    tasks = [(0, str(p), hard) for p in sorted(VREAL.glob("rep*.npz"))]
    tasks += [(1, str(p), hard) for p in sorted(R3000.glob("rep*.npz"))]
    print(f"{len(tasks)} replicate files", flush=True)
    t0 = time.perf_counter()
    store = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("M3_WORKERS", "6"))) as ex:
        for i, (src, r, out) in enumerate(ex.map(work, tasks)):
            for name, v in out.items():
                key = f"{'v2000' if src == 0 else 'r3000'}__{name}"
                store.setdefault(key, []).append((r, v))
            if i % 25 == 0:
                print(f"[{time.perf_counter() - t0:5.0f}s] {i + 1}/{len(tasks)}", flush=True)
    arrays = {}
    for key, lst in store.items():
        lst.sort(key=lambda t: t[0])
        arrays[f"{key}__rep"] = np.array([r for r, _ in lst])
        for fld in ("pu", "po", "fam_pu", "fam_po", "legacy", "tpr", "fpr"):
            arrays[f"{key}__{fld}"] = np.array([v[fld] for _, v in lst])
        arrays[f"{key}__verdict"] = np.array([v["verdict"] for _, v in lst])
        arrays[f"{key}__verdict_unstrat"] = np.array([v["verdict_unstrat"] for _, v in lst])
    np.savez(HERE.parent / "results" / "real_pvalues.npz", hard=hard, **arrays)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
