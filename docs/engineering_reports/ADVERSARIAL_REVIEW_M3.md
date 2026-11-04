# Adversarial review: milestone 3 (Stage 8)

- **Date:** 2026-11-04. **Branch:** `dev/m3` at `d5e610c`. **Reviewer role:** independent adversarial reviewer.
- **Scope:** `audit_family.py`, `controlled.py`, `data.py`, `gradient_unlearning.py`, `mlp_numpy.py`, `unlearning.py` and `report.py`; the draft protocol, the selection criteria, the validity report, the exploratory results, the decision log, `UNLEARNING_METHODS.md` and the novelty analysis.
- **Rules followed:** I wrote only this file and modified nothing else. I used only base seeds 3500–3502, plus split-only seeds from 10,000,000 upward that train no model. Seeds 0, 1 and 2 were not touched. Total compute was about 6 minutes of wall time.
- **Scratch scripts and runs** are in `C:\Users\Vish\AppData\Local\Temp\claude\v--PROJECTS-Projects-5th-sem-AIML-PROJECT\f2d2489f-391d-44b2-8c27-902f5ed7bbd3\scratchpad\adv_review\`:
  - `recount.py` and `recount2.py`: recount verdicts from `results.jsonl`;
  - `admiss.py`: paired utility drops and divergence counts;
  - `scrub.py`: trajectories;
  - `discord.py`: verdicts of identical models;
  - `exch_check.py`: split exchangeability;
  - `minp_size.py`: min-P size;
  - `run_e1rc/` (E1 design, RC on, base_seed 3500, R = 36) and `run_f20rc/` (forget 20 %, RC on, base_seed 3501, R = 18).

Severity scale: **blocker** means the confirmatory run should not start until it is resolved; then high, medium and low.

---

## Findings

### F1 (BLOCKER; methodology and software): SCRUB collapses at the frozen defaults outside n_F ≈ 108, and the audit returns NONE on the destroyed models

- **Location:**
  - `configs/m3/confirmatory/c2_forget20.yaml` and `c3_*.yaml` (SCRUB `params: {}`);
  - `gradient_unlearning.py:426-438` (the max-pass length scales with |D_f|);
  - `UNLEARNING_METHODS.md`: the sweep covered n_F = 108 only.
- **Evidence:** I recounted from the raw `results.jsonl` files.

  | Run | SCRUB `info_diverged` | mean test accuracy | mean forget loss | primary verdict NONE |
  |---|---|---|---|---|
  | E2 forget 20 % (seeds 3300) | **30/30** | **0.173** | 16.7 | 30/30 |
  | my rerun, forget 20 % (seeds 3501) | **18/18** | **0.153** | 17.3 | 16/18 |
  | E3 weighted (seeds 3400) | 9/40 (32/40 had a trajectory forget CE > 5) | 0.854 (−12 pp paired) | 3.1 | 39/40 |
  | E1 (seeds 3100) | 0/40, but 24/40 had a transient forget CE > 1 | 0.963 | 0.078 | 39/40 |

  The trajectories show why: forget CE goes 0.022 → 13.8 → 18.6 across epochs. Each max-pass makes ⌈n_F/8⌉ ascent steps, so at n_F = 215 the steps double and the run diverges.
- **Failure scenario:** confirmatory c2 and c3 will report "SCRUB: NO_EVIDENCE_OF_DIFFERENCE in about 100 % of replicates". Anyone reading the verdict table will see SCRUB as the best "forgetter". In fact it is a broken model at chance accuracy.
- **Fix, before freezing:**
  - (a) Pre-specify that `diverged=True` (and/or a paired test-accuracy drop above a fixed bar) is the outcome "FAILED". Report it in its own column and exclude it from verdict rates. `UNLEARNING_METHODS.md:64` already requires this, but no code does it.
  - (b) Either re-tune SCRUB per n_F with a pre-stated rule (e.g. a fixed number of max-steps rather than passes), or drop SCRUB from c2 and c3 and say so.
  - (c) Gradient ascent at forget 20 % loses 32 pp of test accuracy and gets 27/30 NONE, so the same handling applies.

### F2 (HIGH; reporting): divergence and utility collapse are invisible in the summary, the report and the results document

- **Location:**
  - `controlled.py:434-534`: `summarize` never aggregates `info_diverged`;
  - `report.py:198-236`: no divergence column, and the verdict figure has no utility;
  - `M3_EXPLORATORY_RESULTS.md:18` ("All 180 replicates completed; none failed") and `:51` ("SCRUB costs about 1 percentage point").
- **Evidence:**
  - The SCRUB row in `runs/m3_exploratory/e2_forget20/report/report.md` shows "0/30" verdicts and no divergence flag.
  - The results document reports the method table for E1 only. It never mentions the E2/E3 SCRUB collapse, or gradient ascent at 20 % (test accuracy 0.646).
- **Fix:**
  - Add `diverged` rates (k/R) and paired utility drops to `summary.json`, `report.md` and the verdict figure.
  - Correct §1 and §3 of the results document.

### F3 (HIGH; methodology): the selected SCRUB setting fails its own admissibility rule at a usable R, and the method selection is noise-level

- **Location:** `UNLEARNING_METHODS.md`, the selection protocol and the SCRUB sweep table.
- **Evidence:**
  - At R = 40 (E1) the chosen SCRUB has a paired test drop of **1.17 pp, 95 % t-CI [0.88, 1.45]**, and a retain drop of 0.77 pp. The admissibility bar is ≤ 1.0 pp.
  - The sweep's admissibility decisions rested on 3 replicates, where one test sample is 0.28 pp.
  - `neggrad_plus_e5` was **inadmissible** in the sweep (1.11 pp), yet it was added as a confirmatory condition. At R = 40 it measures 0.26 pp.
- **Failure scenario:** the conditions "selected by a pre-specified rule" were in practice chosen by noise plus post-hoc additions. Claims such as "tuned SCRUB evades the audit" become forking-path results.
- **Fix:**
  - Label `neggrad_plus_e5` as a post-hoc condition in the protocol.
  - Re-state the SCRUB choice as "sweep-selected, admissibility not confirmed".
  - Optionally re-run the selection on more replicates (exploratory seeds) before freezing.

### F4 (HIGH; methodology): the confirmatory design has no pre-specified confirmatory hypotheses about methods, and no multiplicity plan across conditions and experiments

- **Location:** `STATISTICAL_PROTOCOL_DRAFT.md` §7; `DECISION_LOG.md` D7.
- **What is pre-specified:** the per-model test and one validity criterion.
- **What is not:**
  - which method comparisons are confirmatory;
  - how they are tested (verdict rates are paired within a replicate, so McNemar or a paired difference is needed, not overlapping Wilson intervals);
  - how roughly 12 conditions × 4 experiments × 2 families are corrected.
- **Failure scenario:** after the run, any of about 90 rate contrasts can be singled out as "confirmed".
- **Fix:** before freezing, either:
  - list a small set of primary contrasts (e.g. original vs reference_a; each method vs unchanged_control, by paired McNemar with Holm across them), or
  - declare all method-level results descriptive.

### F5 (HIGH; methodology): the primary auditor is cheaply evadable, and NONE carries little evidential weight at this n_F

- **Location:** protocol §8 ("masking"); `TEST_VALIDITY_REPORT` §5.
- **Evidence:**
  - Power on the unmodified original model is 21/40 (E1) and 21/36 (my rerun). A do-nothing `unchanged_control` therefore receives NONE about 45 % of the time.
  - The validity report shows that 3 sacrificed forget samples cut power from 0.41 to 0.03, with no over-direction verdict (0.04).
  - Global degradation (gradient ascent, collapsed SCRUB) also gives NONE.
- **Assessment:** this is documented as a limitation, not a bug. But any wording of the form "auditor" or "verifiable" must state that a NONE verdict is consistent with doing nothing, sabotaging the forget set, or destroying the model.
- **Fix:**
  - Make the utility gate (F1a) part of the decision output.
  - Pre-specify an extreme-forget-loss diagnostic rule, e.g. a count of forget losses above max(C), as a flag that is reported alongside the verdict.

### F6 (MEDIUM; statistical validity, software): the min-P implementation is anti-conservative (off-by-one in the null p-values)

- **Location:** `audit_family.py:130-135`, `minp_family_pvalues`.
- **The bug:** each permuted vector's per-statistic p is `(1 + #{null ≤ null_b})/(B+1)`. That count already includes `null_b` itself, and the observed vector is excluded from the reference set. Null p-values are therefore shifted up by 1/(B+1) relative to the observed one.
- **Evidence:** `minp_size.py` simulates B+1 exactly exchangeable vectors with m = 3.

  | Setting | P(p ≤ 0.05) | Notes |
  |---|---|---|
  | B = 19, ρ = 0.5 | **0.120** | |
  | B = 19, ρ = 0 | 0.143 | |
  | B = 39 | 0.068 | |
  | B = 99 | 0.056 | SE 0.002 |
  | corrected rank-among-(B+1) version, B = 19 | 0.004 | |

  The self-check misses this because it tests only m = 1, where the shift cancels.
- **Impact:** negligible at B = 9999, but the "exact" claim (protocol §5.2a) is false as implemented. The synthetic power gains reported for min-P (computed with B = 999) are slightly inflated.
- **Fix:** compute the per-statistic p-values over all B+1 vectors, the observed one included, and add an m = 3, small-B size test.

### F7 (MEDIUM; methodology): the reference-calibrated (RC) family is not in any protocol document, and its claimed benefit is selective

- **Location:** `controlled.py:383-399`; `M3_EXPLORATORY_RESULTS.md:55-67`; `DECISION_LOG` D7.3.
- **No specification:** `STATISTICAL_PROTOCOL_DRAFT.md` does not define the RC family (statistics, α, validity criterion). "Pre-registered" currently means "present in code and configs".
- **Exactness holds:** see "What held up" below. My reruns gave reference_a RC 0/36 and 0/18.
- **Benefit is selective:** the results text says RC makes the audit "sharper". It is less powerful on the strongest signal: dup3 RC 33/40 vs primary 37/40 in the probe, and 33/36 vs 35/36 in my rerun.
- **Threat model:** it needs an oracle retrain. The document admits this, but every method is then trivially "not equal to retrain" at large power. RC verdicts on methods therefore measure distance from a retrain, not membership leakage.
- **Fix:**
  - Add an RC section to the protocol before the freeze (definition, α split, validity criterion).
  - Report dup3 alongside original when claiming improved power.

### F8 (MEDIUM; reporting and statistics): intervals and figures

- **Location:** `report.py:89-121` and `:226-236`; `controlled.py:449-458`.
- **Tradeoff figure:** it plots means of heavy-tailed forget losses with t-intervals on a log axis. Lower bounds can approach or cross 0, for example E3 SCRUB at 3.12 [1.32, 4.92]. Collapsed and healthy replicates are averaged into one point, so a 9/40 collapse looks like a moderate shift.
- **Per-condition Wilson intervals invite unpaired comparisons** of dependent conditions.
- **Fix:**
  - Plot per-replicate points or medians with quantile bands.
  - Separate diverged runs.
  - Add paired contrasts.

### F9 (LOW; statistical validity): verdicts are Monte Carlo randomised; identical models disagree

- **Evidence:** `original` and `unchanged_control` produce bit-identical losses but get different permutation seeds (`controlled.py:370`). Their verdicts disagree in **2/180** replicates (E2 forget20 r18; E3 r15). The Holm-adjusted p-values were 0.0231 vs 0.0288.
- **Fix:** document that the verdict is a randomised test, or seed the permutations from a hash of the loss vector. Optionally escalate B when p falls within 3 MC SE of a threshold, with that rule pre-specified.

### F10 (LOW; methodology): the validity criterion is a weak non-inferiority bound, and the permutation seed differs from the protocol text

- **Weak criterion:** a CP upper bound below 0.10 at R = 300 is met with high probability even when the true rate is somewhat above 0.05. Call it "false-verdict rate not shown to exceed 0.10", not "valid".
- **Seed construction:** the code uses `[split_seed, 7, crc32(name)]` (and 13 for RC), whereas protocol §4.3 specifies `SeedSequence([base, replicate, condition_index, "audit"])`. Both are independent streams; the protocol text should match the code.

### F11 (LOW; reproducibility and provenance)

- **Pre-registration evidence is self-attested.** The pre-specification hash matches (`bf8f35da…`). But `SELECTION_CRITERIA_PRESPECIFIED.md` and its hash log were first committed together, in `661665b`, after the simulations had run. The timing therefore rests on a log timestamp written by the same agent. Recommendation: a signed tag or an external timestamp for the frozen protocol.
- **Failed replicates are dropped whole.** Any exception, e.g. from `with_params` on non-finite parameters, removes all conditions of that replicate, including the reference rows used by the validity check. Conditioning on method success is a small selection effect; recording per-condition failure would avoid it.

### F12 (LOW; novelty and reporting)

- The novelty analysis itself is appropriately modest: "no claim of novelty", C1 is rated "low conceptual novelty".
- The project title "Verifiable Machine Unlearning Auditor" contradicts that document's own §5 ("any claim of verification … not supportable"). Rename it, or qualify it in every deliverable.
- The RC family is reference-model difficulty calibration (Watson et al. 2022; LiRA/RMIA-style). It must not be presented as a contribution.

---

## Claims I re-checked against raw outputs (held up)

- **Exploratory verdict counts:** every count in `M3_EXPLORATORY_RESULTS.md` §2, every E1 number in §3, and the RC probe numbers in §4 match my recount of `results.jsonl` and `ref_calibrated_probe_e1.log`. Examples: E1 original 21/40; unstratified reference 10/40; legacy MW 5/40; gradient ascent test accuracy 0.8815.
- **Within-class exchangeability under `make_splits`:**
  - I checked every randomisation step. The stratified audit split, the eval/cal split and the train/test split (StratifiedShuffleSplit: counts depend on class counts only, identities come from a uniform within-class permutation) are all label-equivariant. So is the forget draw: SRS, and the weighted `Generator.choice` with class-constant weights.
  - Swapping a forget index with a same-class audit_eval index leaves every class count unchanged, so the joint law is invariant. Preprocessing is `ConstantScaler`, so it is data-independent, and the model seeds are independent of the split.
  - Monte Carlo over 4,000 splits per mode (random and weighted) gives per-index F/E membership consistent with within-class uniformity (all per-class χ² p ≥ 0.11).
- **RC exactness, including audited = reference_a:** d = ℓ_A − ℓ_B is a function of two retain-only models with independent seeds, so it is within-class exchangeable.
  - Cap and τ come from d on audit_cal. That set is disjoint from F ∪ E and invariant under the swaps, so conditioning on it preserves exactness.
  - Empirical results: 0/36 and 0/18 in my reruns; 2/40 in the probe.
- **Primary-family null rates on fresh seeds:**
  - reference_a 2/36 and 1/18; reference_b 2/36 and 1/18.
  - Unstratified inflation under class-weighted forget sets is real, and stratification removes it.
- **Leakage:**
  - Methods receive only the retain and forget indices. The NaN-poisoning test covers all other rows.
  - The leakage guards cover reference training.
  - audit_cal is used only for cap, τ and the attack threshold.
  - The parallel path reloads the dataset in each worker and has an equality test against single-thread serial runs.
- **Holm, Phipson–Smyth, the exact stratified hypergeometric tail test and stratified permutation construction** are correct. The tolerance on ties is conservative in both directions.
- **NegGrad+ objective** matches its documented form, β·CE_r − (1−β)·CE_f + L2.
- **SCRUB:** the max and min steps match the documented SCRUB structure. The zero gradient on the first max-pass is correctly explained.
- **Divergence guard:** it returns the last parameters that passed the guard and never returns NaNs. That is "correct" behaviour, but it is the root of F1/F2: it returns a broken model labelled as a result.
