# Milestone 3 progress report (living document)

Last updated: 2026-11-03.

| Stage | Status | Agents | Notes |
|---|---|---|---|
| 1. Preservation and inventory | **done** | orchestrator | Baseline: 127 tests pass (4 m 38 s on a slow machine state). Git baseline `b7eb058`. 395 files hashed. Review artifacts moved into `docs/statistical_validation/2026-11-03_methodology_review/`; 150-replicate losses in `runs/review_validation_2026-11-03/`. |
| 2. Parallel research, statistics, feasibility | in progress | Research Scientist, Statistical Scientist, ML Engineering Scientist | Disjoint write scopes (decision D5). |
| 3. Freeze hypotheses and decision protocol | pending | orchestrator + Statistical Scientist | Waits on the statistical draft. |
| 4. Implement statistical improvements | pending | orchestrator | — |
| 5. Unlearning methods | in progress (worktree) | ML Engineering Scientist | NumPy gradients; gradient ascent with retain repair; one more method. |
| 6. Controlled experiments | pending | orchestrator | — |
| 7. Exploratory validation | pending | orchestrator | Seeds 3000–3999 only (decision D1). |
| 8. Adversarial review and corrections | pending | QA Engineer, Adversarial Reviewer | — |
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
