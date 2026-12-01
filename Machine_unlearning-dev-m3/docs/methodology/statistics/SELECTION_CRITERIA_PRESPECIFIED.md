# Selection criteria for the confirmatory test family (written BEFORE any M3 evaluation)

Status: pre-specification record. Written 2026-11-03 before any M3 simulation or
re-analysis was run. Its SHA-256 is printed at the top of
`docs/statistical_validation/m3_simulations/logs/00_prespec_hash.log`, which was produced
before the first simulation log. The M3 results are used only to *check* that the
pre-specified family meets these criteria. They are not used to choose among candidates. If
a criterion fails, the failure is reported; the family is not silently swapped.

Prior knowledge, declared: the 2026-11-03 review (pilot plus V-REAL, base seeds 1000 and
2000) showed that on digits the membership signal sits in the high-loss tail and that the
raw mean test breaks on a single outlier. That knowledge shaped which *shapes* of
alternative are listed below. It is the reason the criteria require coverage of shapes
beyond the one seen.

## Criteria (each candidate statistic is judged against all of them)

- **K1. Exact level under the design's null.**
  - The p-value must be valid in finite samples (P(p <= u) <= u) under the randomisation
    that actually generated the data: within-class exchangeability of forget (F) and
    audit_eval (E) given the audited model and audit_cal (C). See protocol §3 for why this
    holds exactly.
  - Asymptotic or approximate validity is accepted only for reported diagnostics.
  - Monte Carlo permutation p-values with the Phipson–Smyth correction count as exact.
- **K2. Parameters fixed without the evaluated samples.**
  - Any threshold or cap is a function of audit_cal only, or is a fixed constant.
  - Quantile levels are fixed here, from the reasoning in K3. They are not tuned on data.
- **K3. Bounded standardised influence.**
  - Definition: SI = sup over one forget observation of |change in statistic| / (null SD of
    the statistic).
  - Required: SI <= 0.5 at the design size (n_F = 108, n_E = 180), so that one sample
    cannot move the standardised statistic by more than half a unit in either direction.
  - This excludes the raw mean (SI unbounded).
  - For a cap at calibration quantile q (body ≈ 0 approximation):
    SI ≈ 1 / (sqrt(q(1−q)) · sqrt(n_F·N/n_E)).
    This gives q = 0.95 → 0.35, q = 0.975 → 0.49 and q = 0.99 → 0.77.
  - **Pre-specified: cap = calibration 0.95 quantile; high-tail threshold = calibration
    0.90 quantile** (the same level as the existing threshold attack's FPR 0.1, giving an
    expected tail count of about 11 per 108 non-members).
- **K4. Shape coverage.**
  - Across the whole family (not per test), there must be non-trivial power against each
    of the following plausible alternative shapes, in each direction:
    - (a) tail-mass change;
    - (b) tail-magnitude change;
    - (c) body/location shift;
    - (d) mixture (a fraction of forget samples affected);
    - (e) a non-heavy-tailed (poorly generalising) location shift.
  - Each family member should be the natural target of at least one shape, and no member
    should be redundant with another.
- **K5. Direction-interpretable.**
  - One-sided statistics with a stated meaning: "forget losses lower" (under-forgetting)
    or "forget losses higher" (over-forgetting).
- **K6. Cost.**
  - Less than 1 s per audited model at B = 9999 with shared permutations, and pure numpy.
- **K7. Robust to design-induced composition differences.**
  - The test must stay exact when the class mix of F differs from that of E, which happens
    under the current design. This favours within-class (stratified) permutation.
  - It is acknowledged that **no** two-sample test is robust to a non-member pool that is
    distributed differently *within* class (assumption A2). That is an assumption, not a
    criterion that any candidate can meet.

## Candidate statistics to be studied

All candidates are studied in both directions, unstratified and class-stratified:

- MW rank sum;
- raw mean difference;
- Welch-t studentised mean (permutation);
- 10 % symmetric trimmed mean;
- capped mean (cap from C at 0.95; sensitivity check at 0.90 and 0.99 only);
- high-tail count (τ = C 0.90 quantile);
- low-tail count (τ_low = C 0.10 quantile).

## Family proposed from the criteria alone (before evaluation)

| Role | Statistic (class-stratified permutation, shared permutations) | Shape it targets (K4) | SI at the design size (K3) |
|---|---|---|---|
| T1 | Rank sum of F in pooled F∪E (stratified MW) | body/location (c, e), mixtures (d) | ≈ 0.26 |
| T2 | Capped-mean difference, cap = Q_C(0.95) | combined body and tail magnitude (b, d) | ≈ 0.35 |
| T3 | High-tail count #{ℓ > Q_C(0.90)} in F | tail mass (a) | ≈ 0.41 |

- **Directions and α.**
  - Under-forgetting family H^U = {T1, T2, T3, "F lower"} at α_U = 0.025.
  - Over-forgetting family H^O = {T1, T2, T3, "F higher"} at α_O = 0.025.
  - Holm within each family.
  - This bounds P(any false directional verdict) at 0.05.
- **Excluded from the confirmatory family, and why** (all of these are reported as
  diagnostics or legacy outputs):
  - raw mean: violates K3;
  - Welch-t: K3 is not met (the outlier enters both numerator and denominator), and under an
    exchangeability null the studentisation adds no validity;
  - trimmed mean: symmetric trimming discards the tail, where shape (a) lives, which fails
    K4 non-redundancy with T1;
  - low-tail count: redundant with T1 for body shifts; it is the existing threshold attack,
    kept as a diagnostic;
  - unstratified versions: fail K7 in theory;
  - scipy MW (legacy, normal approximation, unstratified, α = 0.05): kept as the
    legacy-reported `mia_flagged`.
