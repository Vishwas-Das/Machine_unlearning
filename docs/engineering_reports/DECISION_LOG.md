# Decision log

Each entry gives the date, the decision, the reason and the evidence behind it. Entries are never edited after the fact; a change of mind gets a new entry.

## D1 — 2026-11-03 — Seed registry (binding)

| base_seed | Use | Status |
|---|---|---|
| 0 | **Confirmatory** milestone-3 run | RESERVED: not used by anyone until the protocol is frozen |
| 1000 | Milestone-2 pilot (`runs/pilot_a`, `runs/pilot_b` = reproducibility rerun) | used, exploratory |
| 2000 | Methodology review validation (150 replicates) | used, exploratory |
| 3000–3999 | Milestone-3 exploratory development (statistics, unlearning sweeps, exploratory experiments) | open |

**Reason:** exploratory and confirmatory evidence must come from independent randomisations. The dataset itself, digits, is shared by every run, so the confirmatory results remain conditional on it.

## D2 — 2026-11-03 — Version control

- The project had no git repository, so I initialised one.
- Baseline commit `b7eb058` on `main`; development happens on `dev/m3`.
- `core.autocrlf=false`, so agent worktrees don't rewrite text files.
- Run outputs stay gitignored (except `runs/example_*`). They are preserved on disk and their SHA-256 hashes are in `docs/engineering_reports/baseline_inventory_2026-11-03.json`.

## D3 — 2026-11-03 — No PyTorch migration

- **Decision:** gradient-based unlearning is implemented as an isolated NumPy forward/backward module for the existing one-hidden-layer scikit-learn MLP.
- **Reason:** the directive asks to preserve the workbench and isolate any migration. For a 64-unit MLP, exact gradients are a few dozen lines and can be checked by finite differences. A PyTorch dependency is about 200 MB and would split the model code into two frameworks.
- **Revisit if:** larger models or architectures become necessary.

## D4 — 2026-11-03 — QA fixes from the methodology review

1. Leakage guards changed from `assert` to an explicit `LeakageError`.
2. `summarize` handles zero successful replicates.
3. `membership_auc` uses mid-ranks, so memory is no longer n_m × n_n. Results are identical; the existing sklearn-equality test passes.
4. The `audit.py` docstring no longer claims exact exchangeability.
5. The summary validation block now reports the reference models' attack TPR on the forget set, which is the correct null check, and dependence notes.

None of these changes the reported statistics.

## D5 — 2026-11-03 — Agent organisation

- **Background agents with disjoint write scopes:** Research Scientist (`docs/literature_review`, `docs/novelty_analysis`), Statistical Scientist (`docs/methodology/statistics`, `docs/statistical_validation/m3_simulations`), ML Engineering Scientist (isolated git worktree; new files only).
- **Orchestrator:** integration, QA fixes, experiments.
- **QA and the adversarial reviewer:** start after integration (Stage 8), so they review integrated code rather than moving targets.
