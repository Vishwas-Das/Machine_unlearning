# Prior art and patents: preliminary search

Date: 2026-11-03.

> **This is a preliminary search by a non-lawyer. It is not a freedom-to-operate opinion, not a patentability opinion and not legal advice.**
> - Google Patents legal-status fields are themselves marked by Google as "an assumption, not a legal conclusion".
> - Where the patent page's claims section did not load, I paraphrase the summary instead and say so.
> - Independent claims were read for US10225277B1, US12093793B2 and US12670435B2 only.
> - Anyone acting on this needs a professional search. That search should cover CN, EP, JP and KR filings, which my English-language searches largely missed.

## 1. How the search was done

- **Sources.** Web searches restricted to `patents.google.com`, plus open web searches for patent families. Each relevant hit was then checked by fetching its Google Patents page.
- **Queries.** Combinations of: machine unlearning; verify / verification; data removal / deletion; membership inference / leakage; backdoor / watermark / trigger; certified removal; audit; hypothesis test / two-sample test; retrained model comparison.
- **Chinese-language query.** One query in Chinese (机器遗忘 验证) returned no relevant CN patent. This does **not** mean none exist.
- **Not done:**
  - CPC-code browsing (e.g. G06N 20/00 together with G06F 21/62);
  - citation-graph expansion beyond the "cited by" lists on the pages fetched;
  - non-English full-text search;
  - EPO/WIPO databases directly.

## 2. Patents found that are directly relevant

| # | Number | Title | Assignee | Priority / grant | Status (Google's assumption) | One-line summary of claims |
|---|---|---|---|---|---|---|
| P1 | **US10225277B1** (continuation US10397266B1) | Verifying that the influence of a user data point has been removed from a machine learning classifier | Symantec → NortonLifeLock → Gen Digital | Priority 2018-05-24; granted 2019-03-05 | Active; anticipated expiry 2038-06-08 | Indep. claims 1/8/15: (1) after an influence-function parameter update that removes a data point without retraining, (2) compare the *actual* change in loss (before vs after) with the change an influence function *predicts*, and (3) "verify" removal if they agree within a threshold; the claims also recite thwarting model-inversion queries. |
| P2 | **US12093793B2** (pub. US20220284341A1) | Membership leakage quantification to verify data removal | IBM (inventors A. Goldsteen, R. Shmelkin) | Priority 2021-03-03; granted 2024-09-17 | Active; est. expiry 2043-07-20 | Claim 1: (1) train a new model on the dataset minus the removal data; (2) apply a forgetting mechanism to the trained model to obtain a revised model; (3) run a membership-leakage measurement on the revised model *using the new (retrained) model as the baseline*; (4) compute a leakage score. |
| P3 | **US12626156B2** (pub. US20220300837A1) | Data mark classification to verify data removal | IBM (R. Shmelkin, A. Goldsteen, G. Ezov, A. Farkash) | Priority 2021-03-22; granted 2026-05-12 | Active; adj. expiry 2045-03-13 | *Claims section did not load; paraphrase of the summary:* mark each entity's data, train a model with a main task plus a secondary "mark" classification task, apply a forgetting mechanism, then query with a marked test input. Removal counts as verified if the input falls in a general class rather than the mark's class. A watermark/backdoor-style verifier. |
| P4 | **US12670435B2** (pub. US20240070525A1) | Unlearning of recommendation models | Lemon Inc. | Priority 2022-08-29; granted 2026-06-30 | Active; adj. expiry 2045-02-11 | Claim 1: unlearning for a matrix-factorisation recommender (zero the deleted user's preference and confidence entries, then refit with a few iterations). **Dependent claim 6**: determine, using a membership inference attack, that the unlearned model has approximately the same privacy as a retrained model. |

**Adjacent, not about verification:**

| # | Number | Title | Assignee | Note |
|---|---|---|---|---|
| A1 | WO2022058084A1 | Removing undesirable inferences from a machine learning model | ABB Schweiz AG | Selects training samples whose explanations match a user-rejected explanation and sends them to an unlearning unit. Status: ceased. An unlearning *trigger*, not verification. |
| A2 | US11163860B2 | Protecting deep learning models using watermarking | (not checked) | Model-ownership watermarking. Seen in search results only; the page was not opened. |
| A3 | US20260181633A1 | Verification procedure for machine learning | Nokia Technologies Oy | Checked and **irrelevant**: it verifies and labels radio measurements for training, with no data removal. Listed so nobody re-checks it. |

## 3. What the patents cover, relative to this project

The current audit has five parts:
- a loss-threshold attack calibrated on non-members;
- a Mann–Whitney test of forget vs non-member losses;
- an exploratory mean-loss permutation test;
- comparisons with retrained reference models and an unchanged control;
- (planned) relative or equivalence tests.

| Project element | Closest patent | Overlap assessment (non-legal, preliminary) |
|---|---|---|
| Measuring membership leakage of an unlearned model *against a retrained baseline* | **P2 (IBM US12093793B2)**, and P4 dependent claim 6 | **Conceptually close.** P2's claim 1 recites the generic workflow "retrain without the data; apply a forgetting mechanism; measure membership leakage using the retrained model as baseline; output a score". The project's experimental design follows the same workflow. The academic literature had the same workflow independently ([Chen21] 2020 preprint; [Sommer22] preprint 2020; [Kurmanji23]; [Hayes25]). Anyone building a *product or service* around "verify removal by comparing MIA leakage with a retrained model" should get professional advice on P2. Academic research use is a separate legal question that I cannot assess. |
| Loss-based consistency check after an influence-function update | **P1 (US10225277B1)** | Only partial. P1 compares the *observed* loss change with the influence-function *prediction* for a single point. The project's audit uses no influence prediction. A Newton/influence unlearning condition plus a check that "the loss changed as predicted" would come close to P1's claims. |
| Planted marks / backdoors to verify removal | **P3 (IBM US12626156B2)** | The project does not use planted signals. If a canary or backdoor verifier were added ([Sommer22]-style), P3 would be the relevant patent. |
| Rank tests, permutation tests, tail tests, two-sided tests, relative/equivalence kernel tests | None found | I found no patent claiming specific *statistical tests* for unlearning audits. The relevant prior art is academic: [Ribero26], [Bounliphone16], [Liu26equiv], [Sarmasarkar26], [Yang26restore]. Not finding a patent does not mean none exists. |

## 4. Academic prior art most likely to overlap with candidate contributions

The [Thudi22] row marks the boundary of what any of these contributions can claim.

| Candidate idea (see `RESEARCH_GAPS_AND_CONTRIBUTIONS.md`) | Closest academic prior art |
|---|---|
| Relative (three-sample) test: unlearned vs retrain vs original | [Ribero26] (applied to unlearning, CIFAR-10, models as samples); [Bounliphone16] (the test itself) |
| Equivalence (TOST / kernel) test for retrain-equivalence | [Liu26equiv] (kernel equivalence tests, no unlearning); [Yang26restore] (TOST-style screen, LLM unlearning) |
| MIA as a one-sided test with FPR control and ε lower bounds | [Sarmasarkar26]; DP auditing [Jagielski20], [Steinke23]; hypothesis-testing view of DP [Kairouz15], [Dong22] |
| Validity of audits under non-member distribution shift | [Zhang25]; [Yang26shift]; the project's own review §4.4 |
| Per-example vs population audits; retained-set leakage | [Hayes25]; [Fu26]; [Carlini22onion] |
| "Failed MIA ≠ forgotten"; alternatives to MIA | [Sun26smi]; [Kim26]; [Zhang24fragile] |
| Over-forgetting detectable / two-sided checks | [Kurmanji23] (SCRUB+R rewinding is motivated by it); [Chundawat23] (ZRF target ambiguity) |
| Certified removal as an audit positive control | [Guo20]; [Sarmasarkar26] (audits methods with guarantees) |
| Algorithm-level, not model-level, auditing | [Thudi22]; [Eisenhofer25] |

## 5. Bottom line

- **Patents.** At least four granted US patents (P1–P4) claim workflows for verifying, or evaluating, data removal.
  - The closest to this project's design is IBM's **US12093793B2**: membership leakage of a forgetting-mechanism model, measured against a retrained baseline.
  - None of the patents I read claims the specific statistical machinery the project studies (permutation/rank/tail tests, relative or equivalence kernel tests, FPR validity under shift).
  - This statement covers only the claims I read and the searches I ran.
- **Academic prior art is dense.** Almost every audit idea the project might pursue has a 2022–2026 precedent (§4). Novelty, if any, will come from *careful empirical characterisation in a controlled small-model setting*, not from new test concepts. That analysis is in `RESEARCH_GAPS_AND_CONTRIBUTIONS.md`.
- **Not done:** no novelty or patentability claim is made, and no freedom-to-operate conclusion is drawn.
