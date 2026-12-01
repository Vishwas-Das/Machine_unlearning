"""Reference implementation of the DRAFT M3 statistical decision protocol.

Read docs/methodology/statistics/STATISTICAL_PROTOCOL_DRAFT.md for the definitions; the
section numbers below refer to that file. The file is standalone and depends only on numpy
and scipy. The M3 simulations import this file, so the code that was validated is the code
that gets ported.

Conventions
-----------
- loss: per-sample cross-entropy; lower means more member-like.
- F: forget set, E: audit_eval (non-members, evaluated), C: audit_cal (non-members, used
  only to fix thresholds).
- Every confirmatory statistic has the form S_F = sum_{i in F} phi(l_i) for a score phi.
  phi is larger for higher loss, so:
    under-forgetting (F lower than non-members)  <=> S_F small  -> p_under
    over-forgetting  (F higher than non-members) <=> S_F large  -> p_over
  Under a (within-stratum) permutation of the pooled F u E sample, the totals are fixed,
  so S_F is a monotone function of every two-sample difference statistic
  (mean_E(phi) - mean_F(phi)). The p-values are therefore those of the usual
  difference-in-means test on the scores.
- Permutation p-values use the Phipson & Smyth (2010) correction:
  p = (1 + #{b : S*_b at least as extreme as S_obs}) / (B + 1).

Run `python REFERENCE_IMPLEMENTATION.py` for the self-checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

# ---------------------------------------------------------------- pre-specified constants
CAP_QUANTILE = 0.95     # cap for the capped mean (T2), from audit_cal only
TAIL_QUANTILE = 0.90    # high-tail threshold (T3), from audit_cal only
LOW_QUANTILE = 0.10     # low-tail threshold (diagnostic only)
N_PERM = 9999           # permutations per audited model (confirmatory)
ALPHA_UNDER = 0.025     # Holm family H^U
ALPHA_OVER = 0.025      # Holm family H^O
CONFIRMATORY = ("mw_rank", "capped_mean", "high_tail")
DIAGNOSTIC_SCORES = ("raw_mean", "low_tail")

VERDICT_UNDER = "RESIDUAL_MEMBERSHIP_DETECTED"
VERDICT_OVER = "OVER_FORGETTING_DETECTED"
VERDICT_BOTH = "DISTRIBUTIONAL_ANOMALY_BOTH_DIRECTIONS"
VERDICT_NONE = "NO_EVIDENCE_OF_DIFFERENCE"  # not proof of forgetting


# ---------------------------------------------------------------- calibration
def calibration_quantile(cal_loss, q: float) -> float:
    """Q_C(q) = l_(k) with k = ceil(q (n_C + 1)), clipped to [1, n_C] (§4.1).

    This is a fixed order statistic of audit_cal. It depends on C only, never on F or E.
    """
    s = np.sort(np.asarray(cal_loss, dtype=np.float64))
    n = len(s)
    if n == 0 or not 0.0 < q < 1.0:
        raise ValueError("need non-empty calibration losses and 0 < q < 1")
    k = min(max(math.ceil(q * (n + 1) - 1e-9), 1), n)
    return float(s[k - 1])


def score_table(pooled_loss, cal_loss) -> dict[str, np.ndarray]:
    """phi for every statistic; higher phi = higher loss = less member-like (§4.2)."""
    l = np.asarray(pooled_loss, dtype=np.float64)
    cap = calibration_quantile(cal_loss, CAP_QUANTILE)
    tau = calibration_quantile(cal_loss, TAIL_QUANTILE)
    tau_low = calibration_quantile(cal_loss, LOW_QUANTILE)
    return {
        "mw_rank": stats.rankdata(l),                    # midranks in pooled F u E
        "capped_mean": np.minimum(l, cap),
        "high_tail": (l > tau).astype(np.float64),
        "raw_mean": l,                                   # diagnostic: unbounded influence
        "low_tail": (l >= tau_low).astype(np.float64),   # diagnostic: 1 - 1(l < tau_low)
    }


# ---------------------------------------------------------------- permutations
def stratified_permutations(strata, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """(n_perm, N) array; row b is a uniformly random permutation of 0..N-1 that maps every
    index to an index in the same stratum. Pass constant strata for an unstratified test."""
    _, s = np.unique(np.asarray(strata), return_inverse=True)
    n = len(s)
    base = np.argsort(s, kind="stable")
    keys = rng.random((n_perm, n)) + s[None, :]
    ps = np.argsort(keys, axis=1)       # each row: indices ordered by (stratum, random key)
    perm = np.empty_like(ps)
    perm[:, base] = ps                  # base[j] and ps[b, j] lie in the same stratum
    return perm


def perm_pvalues(obs: float, null: np.ndarray) -> tuple[float, float]:
    """(p_under, p_over) for S_F; 'under' = S_F small. Phipson-Smyth corrected."""
    null = np.asarray(null, dtype=np.float64)
    tol = 1e-9 * max(1.0, abs(obs))
    b = len(null)
    p_under = (1 + int(np.sum(null <= obs + tol))) / (b + 1)
    p_over = (1 + int(np.sum(null >= obs - tol))) / (b + 1)
    return p_under, p_over


def stratified_tail_count_exact(f_flags, e_flags, f_strata, e_strata) -> tuple[float, float]:
    """Exact (p_under, p_over) for the count of flagged items in F under within-stratum
    exchangeability: the count is a sum of independent hypergeometrics (convolution).
    A single stratum gives the one-sided Fisher exact test."""
    f_flags, e_flags = np.asarray(f_flags, bool), np.asarray(e_flags, bool)
    f_strata, e_strata = np.asarray(f_strata), np.asarray(e_strata)
    pmf = np.array([1.0])
    for c in np.union1d(f_strata, e_strata):
        nf = int(np.sum(f_strata == c))
        ne = int(np.sum(e_strata == c))
        k = int(np.sum(f_flags[f_strata == c]) + np.sum(e_flags[e_strata == c]))
        if nf == 0:
            continue
        support = np.arange(0, nf + 1)
        pc = stats.hypergeom.pmf(support, nf + ne, k, nf)
        pmf = np.convolve(pmf, pc)
    x = int(np.sum(f_flags))
    # Floor at the smallest positive float: the exact p-value is > 0 but can underflow for
    # very large samples (QA-6). Unreachable at protocol sizes; never changes a verdict.
    tiny = np.finfo(np.float64).tiny
    p_under = float(min(1.0, max(tiny, pmf[: x + 1].sum())))
    p_over = float(min(1.0, max(tiny, pmf[x:].sum())))
    return p_under, p_over


# ---------------------------------------------------------------- multiplicity
def minp_family_pvalues(obs: np.ndarray, null: np.ndarray) -> tuple[float, float]:
    """OPTION (post-hoc, not in the frozen family unless adopted): permutation min-P
    (Tippett combination calibrated on the same permutations; Westfall & Young 1993 style).

    obs: (m,) observed S_F for m statistics; null: (B, m) the same statistics under the
    SAME B permutations. All m statistics test the SAME null (within-class
    exchangeability), so the family-level test "reject if any statistic is extreme" can be
    calibrated exactly on the joint permutation distribution, without a Bonferroni/Holm
    loss. Returns (p_under, p_over) for the family.
    """
    null = np.asarray(null, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    b = null.shape[0]
    out = []
    for sign in (1.0, -1.0):                          # under: small S; over: large S
        # All B+1 vectors (observed first) are exchangeable under H0. Each vector's
        # marginal p-value is its rank among ALL B+1 values of that statistic (itself
        # included), and the family p-value is the rank of the observed min-p among all
        # B+1 min-p's. (Fix of an anti-conservative version that excluded the observed
        # vector from the reference set; adversarial review F6.)
        z = sign * np.vstack([obs[None, :], null])    # (B+1, m)
        srt = np.sort(z, axis=0)
        p_all = np.empty_like(z)
        for j in range(z.shape[1]):
            tol = 1e-9 * np.maximum(1.0, np.abs(z[:, j]))
            p_all[:, j] = np.searchsorted(srt[:, j], z[:, j] + tol, side="right") / (b + 1)
        m_all = p_all.min(axis=1)
        out.append(int(np.sum(m_all <= m_all[0] + 1e-12)) / (b + 1))
    return out[0], out[1]


def holm(pvalues, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Holm (1979) step-down. Returns (reject flags, Holm-adjusted p-values)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for j, i in enumerate(order):
        running = max(running, min(1.0, (m - j) * p[i]))
        adj[i] = running
    reject = adj <= alpha
    return reject, adj


def verdict(reject_under: bool, reject_over: bool) -> str:
    if reject_under and reject_over:
        return VERDICT_BOTH
    if reject_under:
        return VERDICT_UNDER
    if reject_over:
        return VERDICT_OVER
    return VERDICT_NONE


# ---------------------------------------------------------------- main entry point
@dataclass(frozen=True)
class AuditResult:
    verdict: str
    p_under: dict
    p_over: dict
    holm_under: dict
    holm_over: dict
    effects: dict
    diagnostics: dict
    n: dict


def audit(forget_loss, eval_loss, cal_loss, forget_labels, eval_labels, *, seed,
          n_perm: int = N_PERM, alpha_under: float = ALPHA_UNDER,
          alpha_over: float = ALPHA_OVER, stratify: bool = True,
          exact_tail: bool = True) -> AuditResult:
    """Run the confirmatory family (§5) on one audited model.

    forget_loss, eval_loss, cal_loss: per-sample losses of the audited model.
    forget_labels, eval_labels: class labels, used for within-class permutation.
    seed: anything accepted by np.random.default_rng (record it in the run manifest).
    """
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or n_perm < 1:
        raise ValueError("n_perm must be a positive integer")  # QA-7
    lf = np.asarray(forget_loss, dtype=np.float64)
    le = np.asarray(eval_loss, dtype=np.float64)
    lc = np.asarray(cal_loss, dtype=np.float64)
    yf, ye = np.asarray(forget_labels), np.asarray(eval_labels)
    for name, a in (("forget", lf), ("eval", le), ("cal", lc)):
        if a.ndim != 1 or len(a) == 0 or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} losses must be a non-empty finite 1-D array")
    if len(yf) != len(lf) or len(ye) != len(le):
        raise ValueError("labels must align with losses")
    nf, ne = len(lf), len(le)
    pooled = np.concatenate([lf, le])
    strata = np.concatenate([yf, ye]) if stratify else np.zeros(nf + ne, dtype=np.int64)
    scores = score_table(pooled, lc)
    rng = np.random.default_rng(seed)
    perm = stratified_permutations(strata, n_perm, rng)
    fpos = perm[:, :nf]                 # pooled positions that land in F under each permutation

    p_under, p_over, effects, nulls, obss = {}, {}, {}, {}, {}
    for name, phi in scores.items():
        obs = float(phi[:nf].sum())
        null = phi[fpos].sum(axis=1)
        nulls[name], obss[name] = null, obs
        p_under[name], p_over[name] = perm_pvalues(obs, null)
        effects[name] = float(phi[nf:].mean() - phi[:nf].mean())  # mean_E - mean_F (> 0: F lower)
    if exact_tail:
        tau = calibration_quantile(lc, TAIL_QUANTILE)
        s_f = yf if stratify else np.zeros(nf, dtype=np.int64)
        s_e = ye if stratify else np.zeros(ne, dtype=np.int64)
        p_under["high_tail"], p_over["high_tail"] = stratified_tail_count_exact(
            lf > tau, le > tau, s_f, s_e)

    pu = [p_under[k] for k in CONFIRMATORY]
    po = [p_over[k] for k in CONFIRMATORY]
    ru, au = holm(pu, alpha_under)
    ro, ao = holm(po, alpha_over)

    # Legacy and diagnostic outputs (not part of the decision)
    tau_attack = _legacy_attack_threshold(lc, 0.1)
    diag = {
        "legacy_mw_scipy_p_less": float(stats.mannwhitneyu(lf, le, alternative="less").pvalue),
        "auc_member_lower": float(_auc_lower(lf, le)),
        "attack_tpr_forget": float(np.mean(lf < tau_attack)),
        "attack_fpr_eval": float(np.mean(le < tau_attack)),
        "cap": calibration_quantile(lc, CAP_QUANTILE),
        "tau_high": calibration_quantile(lc, TAIL_QUANTILE),
        "tail_frac_forget": float(np.mean(lf > calibration_quantile(lc, TAIL_QUANTILE))),
        "tail_frac_eval": float(np.mean(le > calibration_quantile(lc, TAIL_QUANTILE))),
        "max_forget_loss": float(lf.max()),
    }
    mp_u, mp_o = minp_family_pvalues(np.array([obss[k] for k in CONFIRMATORY]),
                                     np.stack([nulls[k] for k in CONFIRMATORY], axis=1))
    diag["option_minP_family_p_under"] = mp_u
    diag["option_minP_family_p_over"] = mp_o
    diag["option_minP_verdict"] = verdict(mp_u <= alpha_under, mp_o <= alpha_over)
    return AuditResult(
        verdict=verdict(bool(ru.any()), bool(ro.any())),
        p_under=p_under, p_over=p_over,
        holm_under={k: {"adj_p": float(a), "reject": bool(r)} for k, a, r in zip(CONFIRMATORY, au, ru)},
        holm_over={k: {"adj_p": float(a), "reject": bool(r)} for k, a, r in zip(CONFIRMATORY, ao, ro)},
        effects=effects, diagnostics=diag,
        n={"forget": nf, "eval": ne, "cal": len(lc), "n_perm": n_perm, "stratified": stratify},
    )


def _legacy_attack_threshold(cal, fpr):
    s = np.sort(cal)
    k = math.floor(fpr * (len(s) + 1))
    return -math.inf if k == 0 else float(s[k - 1])


def _auc_lower(member, nonmember):
    """P(member < nonmember) + 0.5 P(tie), by ranks (O(N log N))."""
    r = stats.rankdata(np.concatenate([member, nonmember]))
    nm, nn = len(member), len(nonmember)
    u_member_greater = r[:nm].sum() - nm * (nm + 1) / 2
    return 1.0 - u_member_greater / (nm * nn)


# ---------------------------------------------------------------- reporting intervals
def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else max(0.0, c - h), 1.0 if k == n else min(1.0, c + h))


def clopper_pearson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def t_interval(x, level: float = 0.95) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * s / math.sqrt(n)
    return float(m - h), float(m + h)


def bca_interval(x, n_boot: int = 9999, level: float = 0.95, seed=0) -> tuple[float, float]:
    """BCa bootstrap CI for the mean (Efron & Tibshirani 1993, ch. 14)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    bm = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    theta = x.mean()
    prop = (np.sum(bm < theta) + 0.5 * np.sum(bm == theta)) / n_boot
    z0 = stats.norm.ppf(np.clip(prop, 1e-10, 1 - 1e-10))
    jack = (x.sum() - x) / (n - 1)
    d = jack.mean() - jack
    den = 6.0 * (np.sum(d ** 2)) ** 1.5
    acc = np.sum(d ** 3) / den if den > 0 else 0.0
    out = []
    for q in ((1 - level) / 2, (1 + level) / 2):
        zq = stats.norm.ppf(q)
        adj = stats.norm.cdf(z0 + (z0 + zq) / (1 - acc * (z0 + zq)))
        out.append(float(np.quantile(bm, adj)))
    return out[0], out[1]


# ---------------------------------------------------------------- self-checks
def _self_check() -> None:
    rng = np.random.default_rng(12345)
    ok = []

    def check(name, cond):
        ok.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    # 1. calibration quantile: order statistic definition
    c = np.arange(1, 181, dtype=float)
    check("Q_C(0.95) of 1..180 is the 172nd value", calibration_quantile(c, 0.95) == 172.0)
    check("Q_C(0.90) of 1..179 is the 162nd value (no float off-by-one)",
          calibration_quantile(np.arange(1, 180, dtype=float), 0.90) == 162.0)

    # 2. stratified permutations stay within strata and are permutations
    strata = rng.integers(0, 5, 60)
    P = stratified_permutations(strata, 200, rng)
    check("permutation rows are bijections", all(np.array_equal(np.sort(r), np.arange(60)) for r in P))
    check("permutations preserve strata", np.all(strata[P] == strata[None, :]))
    # uniformity within a stratum: each index of stratum 0 visits each slot ~equally
    idx0 = np.flatnonzero(strata == 0)
    P2 = stratified_permutations(strata, 20000, rng)
    freq = np.mean(P2[:, idx0[0]][:, None] == idx0[None, :], axis=0)
    check("within-stratum permutation is uniform (max dev < 0.02)",
          np.max(np.abs(freq - 1 / len(idx0))) < 0.02)

    # 3. unstratified permutation MW agrees with scipy exact MW
    f, e = rng.normal(0, 1, 15), rng.normal(0.5, 1, 20)
    pooled = np.concatenate([f, e])
    r = stats.rankdata(pooled)
    perm = stratified_permutations(np.zeros(35), 49999, np.random.default_rng(1))
    pu, _ = perm_pvalues(r[:15].sum(), r[perm[:, :15]].sum(axis=1))
    pe = stats.mannwhitneyu(f, e, alternative="less", method="exact").pvalue
    check(f"perm MW p {pu:.4f} ~ scipy exact {pe:.4f}", abs(pu - pe) < 0.006)

    # 4. exact stratified tail p equals Fisher for one stratum; matches permutation for many
    ff = rng.random(30) < 0.1
    ef = rng.random(50) < 0.2
    pu_ex, po_ex = stratified_tail_count_exact(ff, ef, np.zeros(30), np.zeros(50))
    tab = [[ff.sum(), 30 - ff.sum()], [ef.sum(), 50 - ef.sum()]]
    check("single-stratum exact = Fisher (less)",
          abs(pu_ex - stats.fisher_exact(tab, alternative="less").pvalue) < 1e-10)
    check("single-stratum exact = Fisher (greater)",
          abs(po_ex - stats.fisher_exact(tab, alternative="greater").pvalue) < 1e-10)
    sf, se = rng.integers(0, 4, 30), rng.integers(0, 4, 50)
    ex = stratified_tail_count_exact(ff, ef, sf, se)
    flags = np.concatenate([ff, ef]).astype(float)
    perm = stratified_permutations(np.concatenate([sf, se]), 49999, np.random.default_rng(2))
    mc = perm_pvalues(flags[:30].sum(), flags[perm[:, :30]].sum(axis=1))
    check(f"stratified exact {ex[0]:.4f}/{ex[1]:.4f} ~ permutation {mc[0]:.4f}/{mc[1]:.4f}",
          abs(ex[0] - mc[0]) < 0.01 and abs(ex[1] - mc[1]) < 0.01)

    # 5. Holm against a hand-computed example
    rej, adj = holm([0.01, 0.04, 0.03], 0.05)
    check("Holm adjusted p = [0.03, 0.06, 0.06]", np.allclose(adj, [0.03, 0.06, 0.06]))
    check("Holm rejects only the first", rej.tolist() == [True, False, False])

    # 6. size under exchangeability (small Monte Carlo), both directions, all statistics
    n_rep, B = 300, 199
    rej_u = {k: 0 for k in CONFIRMATORY}
    rej_o = {k: 0 for k in CONFIRMATORY}
    fam_any = 0
    fam_minp = 0
    for t in range(n_rep):
        lab = rng.integers(0, 10, 108 + 180 + 180)
        tail = rng.random(len(lab)) < (0.03 + 0.02 * lab)
        loss = np.where(tail, rng.exponential(1, len(lab)) + 0.1, 10 ** rng.normal(-3, 0.5, len(lab)))
        res = audit(loss[:108], loss[108:288], loss[288:], lab[:108], lab[108:288],
                    seed=t, n_perm=B)
        for k in CONFIRMATORY:
            rej_u[k] += res.p_under[k] <= 0.05
            rej_o[k] += res.p_over[k] <= 0.05
        fam_any += res.verdict != VERDICT_NONE
        fam_minp += res.diagnostics["option_minP_verdict"] != VERDICT_NONE
    se = math.sqrt(0.05 * 0.95 / n_rep)
    check(f"per-test size <= 0.05 + 3SE (under {rej_u}, over {rej_o}; n={n_rep})",
          all(v / n_rep <= 0.05 + 3 * se for v in list(rej_u.values()) + list(rej_o.values())))
    check(f"family-wise false-verdict rate {fam_any / n_rep:.3f} <= 0.05 + 3SE",
          fam_any / n_rep <= 0.05 + 3 * se)
    check(f"min-P option false-verdict rate {fam_minp / n_rep:.3f} <= 0.05 + 3SE",
          fam_minp / n_rep <= 0.05 + 3 * se)
    # min-P with one statistic reduces to that statistic's own permutation p-value
    nul = rng.normal(size=(999, 1)); ob = np.array([-1.5])
    check("min-P with m=1 equals the single-statistic p",
          abs(minp_family_pvalues(ob, nul)[0] - perm_pvalues(ob[0], nul[:, 0])[0]) < 2e-3)

    # 7. direction: members with fewer high-loss samples -> under-forgetting verdict
    lab = rng.integers(0, 10, 468)
    loss = np.where(rng.random(468) < 0.11, rng.exponential(1, 468) + 0.1, 10 ** rng.normal(-3, .5, 468))
    loss[:108] = np.where(rng.random(108) < 0.0, 1.0, 10 ** rng.normal(-3, .5, 108))
    res = audit(loss[:108], loss[108:288], loss[288:], lab[:108], lab[108:288], seed=0, n_perm=999)
    check(f"clear under-forgetting -> {res.verdict}", res.verdict == VERDICT_UNDER)
    loss[:108] = np.where(rng.random(108) < 0.4, rng.exponential(1, 108) + 0.1, 10 ** rng.normal(-3, .5, 108))
    res = audit(loss[:108], loss[108:288], loss[288:], lab[:108], lab[108:288], seed=0, n_perm=999)
    check(f"clear over-forgetting -> {res.verdict}", res.verdict == VERDICT_OVER)

    # 8. determinism
    a = audit(loss[:108], loss[108:288], loss[288:], lab[:108], lab[108:288], seed=7, n_perm=999)
    b = audit(loss[:108], loss[108:288], loss[288:], lab[:108], lab[108:288], seed=7, n_perm=999)
    check("same seed -> identical p-values", a.p_under == b.p_under and a.p_over == b.p_over)

    # 9. interval helpers
    check("Clopper-Pearson(0,10) upper = 1 - 0.025^(1/10)",
          abs(clopper_pearson_interval(0, 10)[1] - (1 - 0.025 ** 0.1)) < 1e-9)
    lo, hi = wilson_interval(5, 100)
    check(f"Wilson(5,100) = ({lo:.4f}, {hi:.4f}) ~ (0.0215, 0.1118)",
          abs(lo - 0.0215) < 1e-3 and abs(hi - 0.1118) < 1e-3)
    lo, hi = bca_interval(np.arange(20.0), seed=0)
    check(f"BCa CI for mean of 0..19 brackets 9.5 ({lo:.2f}, {hi:.2f})", lo < 9.5 < hi)

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    if not all(ok):
        raise SystemExit(1)


if __name__ == "__main__":
    _self_check()
