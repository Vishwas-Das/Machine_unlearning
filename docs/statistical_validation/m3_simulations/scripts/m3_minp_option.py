"""POST-HOC option analysis (exploratory): Holm family vs permutation min-P family.
The statistics, directions and alpha (0.025 per direction) are unchanged. Only the
calibration of the family-level decision differs.
Real: V-REAL (base 2000) and base-3000 configs. Synthetic: selected scenarios.
RNG: SeedSequence([20261108, ...]). B = 1999.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3_real_analyze as mr  # noqa: E402
import m3_synth as ms  # noqa: E402

ri = ms.ri
REAL_KEYS = ("ref_n108", "orig_n108", "orig_n50", "orig_n25", "ref_n25", "orig_n108_hi1", "ref_n108_hi3",
             "ref_hardpool", "ref_imbhard50", "ref_noise1")
R3_KEYS = ("ref250", "orig250", "relabel25", "relabel10")
SYN = [("H0", 108), ("H0", 25), ("H0_logn", 108), ("shift_imb_easy", 108), ("U_tailmass", 108), ("U_body", 108),
       ("U_mix", 108), ("U_logn", 108), ("U_tailmass", 50), ("O_tailmass", 108), ("O_mix", 108), ("O_body", 108)]


def real_task(args):
    src, path, hard = args
    d = np.load(path)
    r = int(Path(path).stem[3:])
    cfgs = mr.configs_vreal(d, r, hard) if src == 0 else mr.configs_3000(d)
    keys = REAL_KEYS if src == 0 else R3_KEYS
    out = {}
    for ci, k in enumerate(keys):
        lf, le, lc, yf, ye = cfgs[k]
        res = ri.audit(lf, le, lc, yf, ye, seed=[20261108, src, r, ci], n_perm=1999)
        out[k] = (res.verdict, res.diagnostics["option_minP_verdict"])
    return src, out


def syn_task(args):
    scen, n_f, chunk, n_tr = args
    cfg = ms.SCEN[scen]
    rng = np.random.default_rng(np.random.SeedSequence([20261108, 9, list(ms.SCEN).index(scen), n_f, chunk]))
    reg = cfg.get("regime", "tailbody")
    res = []
    for _ in range(n_tr):
        yf = np.repeat(np.arange(10), ms.class_counts(rng, n_f, cfg.get("f_weights")))
        ye = yc = ms.strat_labels(180)
        lf = ms.gen(rng, yf, **dict(regime=reg, **cfg.get("mem", {})))
        le = ms.gen(rng, ye, **dict(regime=reg, **cfg.get("nonmem", {})))
        lc = ms.gen(rng, yc, **dict(regime=reg, **cfg.get("nonmem", {})))
        a = ri.audit(lf, le, lc, yf, ye, seed=rng.integers(2**63), n_perm=999)
        res.append((a.verdict, a.diagnostics["option_minP_verdict"]))
    return scen, n_f, res


def rate(vs, which):
    if which == "U":
        return np.isin(vs, [ri.VERDICT_UNDER, ri.VERDICT_BOTH])
    if which == "O":
        return np.isin(vs, [ri.VERDICT_OVER, ri.VERDICT_BOTH])
    return np.asarray(vs) != ri.VERDICT_NONE


def line(name, holm, minp):
    n = len(holm)
    cells = []
    for w in ("U", "O", "any"):
        for lab, v in (("Holm", holm), ("minP", minp)):
            k = int(rate(v, w).sum())
            lo, hi = ri.wilson_interval(k, n)
            cells.append(f"{lab} {w} {k / n:.3f} [{lo:.3f},{hi:.3f}]")
    print(f"| {name} | {n} | " + " | ".join(cells) + " |", flush=True)


def main():
    hard = mr.hard_classes()
    tasks = [(0, str(p), hard) for p in sorted(mr.VREAL.glob("rep*.npz"))]
    tasks += [(1, str(p), hard) for p in sorted(mr.R3000.glob("rep*.npz"))]
    store = {}
    nw = int(os.environ.get("M3_WORKERS", "3"))
    with ProcessPoolExecutor(max_workers=nw) as ex:
        for src, out in ex.map(real_task, tasks):
            for k, v in out.items():
                store.setdefault(("v2000" if src == 0 else "r3000") + "__" + k, []).append(v)
    print("| config | n | " + " | ".join(f"{l} {w}" for w in ("U", "O", "any") for l in ("Holm", "minP")) + " |")
    print("|---|---|" + "---|" * 6)
    for k, v in store.items():
        line(k, [a for a, _ in v], [b for _, b in v])
    stasks = [(s, n, c, 250) for s, n in SYN for c in range(4)]
    agg = {}
    with ProcessPoolExecutor(max_workers=nw) as ex:
        for scen, n_f, res in ex.map(syn_task, stasks):
            agg.setdefault(f"synth {scen} n{n_f}", []).extend(res)
    for k, v in agg.items():
        line(k, [a for a, _ in v], [b for _, b in v])


if __name__ == "__main__":
    main()
