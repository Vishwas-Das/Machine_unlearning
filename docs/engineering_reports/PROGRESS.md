# Milestone 3 progress report (living document)

Last updated: 2026-11-04.

| Stage | Status | Agents | Notes |
|---|---|---|---|
| 1. Preservation and inventory | **done** | orchestrator | Baseline: 127 tests pass (4 m 38 s on a slow machine state). Git baseline `b7eb058`. 395 files hashed. Review artifacts moved into `docs/statistical_validation/2026-11-03_methodology_review/`; 150-replicate losses in `runs/review_validation_2026-11-03/`. |
| 2. Parallel research, statistics, feasibility | **done** | Research Scientist, Statistical Scientist, ML Engineering Scientist | All three delivered; see Stage 2 log. |
| 3. Freeze hypotheses and decision protocol | **decided, freeze pending Stage 8** | orchestrator | Decision D7. |
| 4. Implement statistical improvements | **done** | orchestrator | `audit_family.py` (verbatim port, equality-tested); runner integration; parallel workers. |
| 5. Unlearning methods | **done** | ML Engineering Scientist + orchestrator | NegGrad+, gradient ascent (diagnostic), SCRUB; merged `c981bdf`; config-driven registry. |
| 6. Controlled experiments | **done** | orchestrator | `configs/m3/exploratory/*.yaml`; `report.py`. |
| 7. Exploratory validation | **done** | orchestrator | `docs/experiments/M3_EXPLORATORY_RESULTS.md`; amendment D7.3. |
| 8. Adversarial review and corrections | **done** | Adversarial Reviewer, QA Engineer + orchestrator | `ADVERSARIAL_REVIEW_M3.md`, `QA_REPORT.md`; corrections D9; erratum and v2 addendum in `M3_EXPLORATORY_RESULTS.md`. |
| 9. Freeze and confirmatory run | pending | orchestrator | base_seed 0; replicate count from power analysis. |
| 10. Research contribution assessment | pending | Research Scientist + orchestrator | — |
| 11. Docs, demo, final report | pending | orchestrator | — |

## Stage log

### Stage 1 — 2026-11-03

- **Files added:**
  - `docs/engineering_reports/baseline_inventory_2026-11-03.json`
  - `docs/statistical_validation/2026-11-03_methodology_review/**`
  - `docs/engineering_reports/{PROGRESS,DECISION_LOG}.md`
- **Tests:** 127 passed (baseline).
- **Risks:** the machine shows highly variable speed (the same suite took 25 s on one run and 4.6 min on another), so CPU-time estimates carry wide margins.

### Stage 2 (orchestrator part) — 2026-11-03

- **QA fixes (decision D4)** in `src/unlearnbench/controlled.py` and `src/unlearnbench/audit.py`, plus three tests in `tests/test_controlled.py`.
- **Tests:** the controlled and audit suites pass (37).

### Stages 2–7 — 2026-11-04

- **Agents and deliverables:**
  - Research Scientist: `docs/literature_review/*`, `docs/novelty_analysis/*`. The "Regularized f-Divergence Kernel Tests" paper exists (arXiv:2601.19755); four related patents were found (preliminary search).
  - Statistical Scientist: `docs/methodology/statistics/*` (draft protocol, validity report, reference implementation) and `docs/statistical_validation/m3_simulations/*`.
  - ML Engineering Scientist: `mlp_numpy.py`, `gradient_unlearning.py`, tests, `docs/methodology/UNLEARNING_METHODS.md`, and an exploratory sweep (base 3000).
- **Orchestrator:**
  - QA fixes (D4); the method registry (D6); the `audit_family` port; runner integration (protocol, reference-calibrated family, Wilson/CP rates, t-intervals, workers); weighted forget mode; `report.py`.
  - Exploratory runs E1–E3 (180 replicates, 0 failures).
- **Tests:** 195 passed.
- **Decisions:** D6, D7, D8.
- **Risks:**
  - Black-box audit power is moderate at n_F = 108 (about 0.5 on the original model).
  - Gradient-ascent-style global degradation is invisible to the verdicts and is caught only by utility metrics.
  - Shift of the non-member pool within a class is not controlled by any test.

### Stage 8 — 2026-11-04

- **Reviews:**
  - Adversarial review: 9 findings, F1–F9. F1/F2 (SCRUB and gradient-ascent collapses that the verdict could not see) were a reporting error by the orchestrator. They are corrected by an erratum, a utility gate (FAILED_UTILITY) and divergence aggregation.
  - QA report: 9 findings, all fixed or documented.
- **Code:**
  - utility gate and extreme-forget-loss flag;
  - one shared permutation stream per replicate (F9) and the min-P fix (F6);
  - reserved-seed and freeze guard (`--confirmatory`);
  - `confirmatory_analysis.py` (pre-registered claims CH1–CH5, secondary S1–S5);
  - CPU time recorded next to wall time, and a keep-awake request during runs.
- **Protocol:** `STATISTICAL_PROTOCOL.md` is final: draft verbatim plus amendments A1–A7.
- **Exploratory v2 rerun:** `runs/m3_exploratory_v2`. The gate flags 30/30 SCRUB collapses at n_F = 215, 33/40 SCRUB replicates in E3, and all gradient-ascent replicates except half of E2 5%.
- **Risk found:** the machine enters Modern Standby during long runs. One E1 run took 17,281 s of wall time, so wall-clock runtimes from that period are invalid. Mitigated by recording CPU time and requesting keep-awake.
