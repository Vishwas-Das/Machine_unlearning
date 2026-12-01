# Bibliography: verification and auditing of machine unlearning

Compiled 2026-11-03 by the project's research-scientist role.

**How entries were verified.** Each entry under "Verified" was checked online on 2026-11-03 against at least one primary record: the arXiv abstract page, the publisher or proceedings page (PMLR, NeurIPS, AAAI OJS, USENIX, PoPETs, JMLR), OpenReview, DBLP or MLAnthology. The checks covered title, authors, year, venue and identifier. The *Notes* column says what was confirmed and flags any discrepancies.

**Verification is limited to metadata.** Verifying an entry means its metadata is correct. It does not mean I read the whole paper. Summaries in the other documents come from abstracts, the paper's HTML text where I fetched it, or the official blog post. Where a summary depends on a part I did not read, the text says so.

Citation keys (e.g. `[Carlini22]`) are used throughout `docs/literature_review/` and `docs/novelty_analysis/`.

---

## Verified

### Membership inference (MIA) foundations

| Key | Reference | Venue / ID | URL | Notes |
|---|---|---|---|---|
| Shokri17 | R. Shokri, M. Stronati, C. Song, V. Shmatikov. *Membership Inference Attacks against Machine Learning Models.* | IEEE S&P 2017; arXiv:1610.05820 | https://arxiv.org/abs/1610.05820 | Venue from the arXiv comments field. |
| Yeom18 | S. Yeom, I. Giacomelli, M. Fredrikson, S. Jha. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.* | IEEE CSF 2018; arXiv:1709.01604 | https://arxiv.org/abs/1709.01604 | Author order differs between arXiv versions (v3 lists Fredrikson second). |
| Carlini22 | N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis, F. Tramèr. *Membership Inference Attacks From First Principles* (LiRA). | IEEE S&P 2022, pp. 1897–1914; arXiv:2112.03570 | https://arxiv.org/abs/2112.03570 | |
| Watson22 | L. Watson, C. Guo, G. Cormode, A. Sablayrolles. *On the Importance of Difficulty Calibration in Membership Inference Attacks.* | ICLR 2022; arXiv:2111.08440 | https://arxiv.org/abs/2111.08440 | |
| Ye22 | J. Ye, A. Maddi, S. K. Murakonda, V. Bindschaedler, R. Shokri. *Enhanced Membership Inference Attacks against Machine Learning Models.* | ACM CCS 2022 (per arXiv comment "to appear"); arXiv:2111.09679 | https://arxiv.org/abs/2111.09679 | I did not open the ACM DL page. |
| Zarifzadeh24 | S. Zarifzadeh, P. Liu, R. Shokri. *Low-Cost High-Power Membership Inference Attacks* (RMIA). | ICML 2024, PMLR 235:58244–58282; arXiv:2312.03262 | https://proceedings.mlr.press/v235/zarifzadeh24a.html | |
| Carlini22onion | N. Carlini, M. Jagielski, C. Zhang, N. Papernot, A. Terzis, F. Tramèr. *The Privacy Onion Effect: Memorization is Relative.* | NeurIPS 2022; arXiv:2206.10469 | https://proceedings.neurips.cc/paper_files/paper/2022/hash/564b5f8289ba846ebc498417e834c253-Abstract.html | Author order differs between the arXiv and NeurIPS versions. |
| Feldman20 | V. Feldman, C. Zhang. *What Neural Networks Memorize and Why: Discovering the Long Tail via Influence Estimation.* | NeurIPS 2020 | https://papers.neurips.cc/paper_files/paper/2020/file/1e14bfe2714193e7af5abc64ecbd6b46-Paper.pdf | |
| Zhang25 | J. Zhang, D. Das, G. Kamath, F. Tramèr. *Membership Inference Attacks Cannot Prove that a Model Was Trained On Your Data.* | IEEE SaTML 2025 (position paper); arXiv:2409.19798 | https://arxiv.org/abs/2409.19798 | |
| Chen26mia | D. Chen, X. Cheng, X. Zhong, X. Chen, X. Huang, C. Liu. *A Full-Pipeline Framework for Evaluating Membership Inference Attacks in Machine Learning.* | arXiv:2605.29454 (May 2026), no venue listed | https://arxiv.org/abs/2605.29454 | Preprint. |
| Yang26shift | Y. Yang, G. Pradhan, Q. Chen, S. Kaski, A. Honkela. *Shift-aware score transport for privacy auditing without retraining.* | arXiv:2610.31549 (22 Oct 2026), no venue listed | https://arxiv.org/abs/2610.31549 | Preprint. Very recent. |

### Differential-privacy auditing and the hypothesis-testing view

| Key | Reference | Venue / ID | URL | Notes |
|---|---|---|---|---|
| Kairouz15 | P. Kairouz, S. Oh, P. Viswanath. *The Composition Theorem for Differential Privacy.* | ICML 2015, PMLR 37:1376–1385; arXiv:1311.0776 | https://proceedings.mlr.press/v37/kairouz15.html | Treats DP as constraints on the two error types of a binary hypothesis test. |
| Dong22 | J. Dong, A. Roth, W. J. Su. *Gaussian Differential Privacy.* | J. R. Stat. Soc. B 84(1), 2022; DOI 10.1111/rssb.12454 | https://academic.oup.com/jrsssb/article/84/1/37/7056074 | Introduces f-DP (trade-off functions). Sources give pages as 3–36 or 3–37. |
| Jagielski20 | M. Jagielski, J. Ullman, A. Oprea. *Auditing Differentially Private Machine Learning: How Private is Private SGD?* | NeurIPS 2020; arXiv:2006.07709 | https://papers.nips.cc/paper/2020/hash/fc4ddc15f9f4b4b06ef7844d6bb53abf-Abstract.html | |
| Steinke23 | T. Steinke, M. Nasr, M. Jagielski. *Privacy Auditing with One (1) Training Run.* | NeurIPS 2023 (Outstanding Paper); arXiv:2305.08846 | https://arxiv.org/abs/2305.08846 | |

### Kernel and relative two-sample tests

| Key | Reference | Venue / ID | URL | Notes |
|---|---|---|---|---|
| Gretton12 | A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, A. Smola. *A Kernel Two-Sample Test.* | JMLR 13(25):723–773, 2012 | https://www.jmlr.org/papers/v13/gretton12a.html | |
| Bounliphone16 | W. Bounliphone, E. Belilovsky, M. B. Blaschko, I. Antonoglou, A. Gretton. *A Test of Relative Similarity For Model Selection in Generative Models.* | ICLR 2016; arXiv:1511.04581 | https://arxiv.org/abs/1511.04581 | The relative-MMD (three-sample) test. |
| Schrab23 | A. Schrab, I. Kim, M. Albert, B. Laurent, B. Guedj, A. Gretton. *MMD Aggregated Two-Sample Test.* | JMLR 24(194):1–81, 2023; arXiv:2110.15073 | https://jmlr.org/papers/v24/21-1289.html | MMDAgg. |
| LopezPaz17 | D. Lopez-Paz, M. Oquab. *Revisiting Classifier Two-Sample Tests.* | ICLR 2017; arXiv:1610.06545 | https://arxiv.org/abs/1610.06545 | C2ST. |
| Ribero26 | M. Ribero, A. Schrab, A. Gretton. *Regularized f-Divergence Kernel Tests.* | AISTATS 2026 (poster); arXiv:2601.19755 (v1, 27 Jan 2026) | https://arxiv.org/abs/2601.19755 | Venue: the arXiv page lists none. AISTATS 2026 comes from the Google Research blog (10 Jun 2026) and from the OpenReview / AISTATS 2026 virtual-site listings found by search (poster session 3, 4 May 2026). I did not find a PMLR proceedings page or page numbers. One aggregator summary also mentioned ICLR 2026 and TMLR; I could not confirm either, and both look like mis-attributions. Code: https://github.com/google-research/google-research/tree/master/f_divergence_tests |
| RiberoBlog26 | M. Ribero (Google Research). *New framework for auditing machine unlearning.* Google Research blog, 10 June 2026. | Blog post | https://research.google/blog/new-framework-for-auditing-machine-unlearning/ | Not peer reviewed. |
| Liu26equiv | X. Liu, A. Gandy. *Kernel Tests of Equivalence.* | arXiv:2603.10886 (Mar 2026), no venue listed | https://arxiv.org/abs/2603.10886 | MMD/KSD equivalence tests. Does not mention unlearning. |

### Unlearning: definitions, certified and exact methods

| Key | Reference | Venue / ID | URL | Notes |
|---|---|---|---|---|
| Cao15 | Y. Cao, J. Yang. *Towards Making Systems Forget with Machine Unlearning.* | IEEE S&P 2015, pp. 463–480; DOI 10.1109/SP.2015.35 | https://www.ieee-security.org/TC/SP2015/papers-archived/6949a463.pdf | Coined "machine unlearning". |
| Ginart19 | A. Ginart, M. Guan, G. Valiant, J. Zou. *Making AI Forget You: Data Deletion in Machine Learning.* | NeurIPS 2019; arXiv:1907.05012 | https://papers.nips.cc/paper/2019/hash/cb79f8fa58b91d3af6c9c991f63962d3-Abstract.html | |
| Guo20 | C. Guo, T. Goldstein, A. Hannun, L. van der Maaten. *Certified Data Removal from Machine Learning Models.* | ICML 2020 (PMLR 119); arXiv:1911.03030 | https://proceedings.mlr.press/v119/guo20c.html | The arXiv v6 (Nov 2023) contains an erratum to the ‖w*‖ bound. |
| Sekhari21 | A. Sekhari, J. Acharya, G. Kamath, A. T. Suresh. *Remember What You Want to Forget: Algorithms for Machine Unlearning.* | NeurIPS 2021 | https://proceedings.neurips.cc/paper/2021/hash/9627c45df543c816a3ddf2d8ea686a99-Abstract.html | |
| Neel21 | S. Neel, A. Roth, S. Sharifi-Malvajerdi. *Descent-to-Delete: Gradient-Based Methods for Machine Unlearning.* | ALT 2021, PMLR 132:931–962; arXiv:2007.02923 | https://proceedings.mlr.press/v132/neel21a.html | |
| Izzo21 | Z. Izzo, M. A. Smart, K. Chaudhuri, J. Zou. *Approximate Data Deletion from Machine Learning Models.* | AISTATS 2021, PMLR 130:2008–2016; arXiv:2002.10077 | https://arxiv.org/abs/2002.10077 | Projective residual update (PRU) and the feature-injection test. |
| Bourtoule21 | L. Bourtoule et al. (8 authors). *Machine Unlearning* (SISA). | IEEE S&P 2021; arXiv:1912.03817 | https://arxiv.org/abs/1912.03817 | Reported speed-ups differ between arXiv versions. |
| Koh17 | P. W. Koh, P. Liang. *Understanding Black-box Predictions via Influence Functions.* | ICML 2017, PMLR 70; arXiv:1703.04730 | https://arxiv.org/abs/1703.04730 | Venue confirmed via the ICML virtual site and MLAnthology. Page numbers (1885–1894) come from a BibTeX record only. |

### Approximate unlearning methods

| Key | Reference | Venue / ID | URL | Notes |
|---|---|---|---|---|
| Golatkar20 | A. Golatkar, A. Achille, S. Soatto. *Eternal Sunshine of the Spotless Net: Selective Forgetting in Deep Networks.* | CVPR 2020, pp. 9301–9309; arXiv:1911.04933 | https://arxiv.org/abs/1911.04933 | Fisher forgetting. |
| Graves21 | L. Graves, V. Nagisetty, V. Ganesh. *Amnesiac Machine Learning.* | AAAI 2021, pp. 11516–11524; arXiv:2010.10981 | https://arxiv.org/abs/2010.10981 | Venue per DBLP. |
| Chundawat23 | V. S. Chundawat, A. K. Tarun, M. Mandal, M. Kankanhalli. *Can Bad Teaching Induce Forgetting? Unlearning in Deep Networks Using an Incompetent Teacher.* | AAAI 2023, 37(6):7210–7217; arXiv:2205.08096 | https://ojs.aaai.org/index.php/AAAI/article/view/25879 | |
| Kurmanji23 | M. Kurmanji, P. Triantafillou, J. Hayes, E. Triantafillou. *Towards Unbounded Machine Unlearning* (SCRUB; defines NegGrad+). | NeurIPS 2023; arXiv:2302.09880 | https://proceedings.neurips.cc/paper_files/paper/2023/hash/062d711fb777322e2152435459e6e9d9-Abstract.html | The author list differs in arXiv v1 (three authors). |
| Jia23 | J. Jia, J. Liu, P. Ram, Y. Yao, G. Liu, Y. Liu, P. Sharma, S. Liu. *Model Sparsity Can Simplify Machine Unlearning.* | NeurIPS 2023 (spotlight); arXiv:2304.04934 | https://arxiv.org/abs/2304.04934 | ℓ1-sparse unlearning. |
| Fan24 | C. Fan, J. Liu, Y. Zhang, E. Wong, D. Wei, S. Liu. *SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency in Both Image Classification and Generation.* | ICLR 2024 (spotlight); arXiv:2310.12508 | https://proceedings.iclr.cc/paper_files/paper/2024/hash/ec4d2e436794d1bf55ca83f5ebb31887-Abstract-Conference.html | |
| Foster24 | J. Foster, S. Schoepf, A. Brintrup. *Fast Machine Unlearning without Retraining through Selective Synaptic Dampening* (SSD). | AAAI 2024, 38(11):12043–12051; arXiv:2308.07707 | https://ojs.aaai.org/index.php/AAAI/article/view/29092 | |

### Verification, auditing and evaluation of unlearning

| Key | Reference | Venue / ID | URL | Notes |
|---|---|---|---|---|
| Sommer22 | D. M. Sommer, L. Song, S. Wagh, P. Mittal. *Athena: Probabilistic Verification of Machine Unlearning.* | PoPETs 2022(3):268–290; DOI 10.56553/popets-2022-0072 | https://petsymposium.org/popets/2022/popets-2022-0072.php | Preprint titled *Towards Probabilistic Verification of Machine Unlearning*, arXiv:2003.04247. |
| Chen21 | M. Chen, Z. Zhang, T. Wang, M. Backes, M. Humbert, Y. Zhang. *When Machine Unlearning Jeopardizes Privacy.* | ACM CCS 2021, pp. 896–911; arXiv:2005.02205 | https://arxiv.org/abs/2005.02205 | |
| Thudi22 | A. Thudi, H. Jia, I. Shumailov, N. Papernot. *On the Necessity of Auditable Algorithmic Definitions for Machine Unlearning.* | USENIX Security 2022, pp. 4007–4022; arXiv:2110.11891 | https://www.usenix.org/conference/usenixsecurity22/presentation/thudi | |
| Thudi22unroll | A. Thudi, G. Deza, V. Chandrasekaran, N. Papernot. *Unrolling SGD: Understanding Factors Influencing Machine Unlearning.* | arXiv:2109.13398 (v2, Mar 2022) | https://arxiv.org/abs/2109.13398 | Metadata verified. The venue is **not** verified (see the Unverified section). |
| Jia21pol | H. Jia, M. Yaghini, C. A. Choquette-Choo, N. Dullerud, A. Thudi, V. Chandrasekaran, N. Papernot. *Proof-of-Learning: Definitions and Practice.* | IEEE S&P 2021; arXiv:2103.05633 | https://arxiv.org/abs/2103.05633 | |
| Zhang22pol | R. Zhang, J. Liu, Y. Ding, Z. Wang, Q. Wu, K. Ren. *"Adversarial Examples" for Proof-of-Learning.* | IEEE S&P 2022; arXiv:2108.09454 | https://arxiv.org/abs/2108.09454 | |
| Shumailov21 | I. Shumailov, Z. Shumaylov, D. Kazhdan, Y. Zhao, N. Papernot, M. A. Erdogdu, R. Anderson. *Manipulating SGD with Data Ordering Attacks.* | NeurIPS 2021 | https://proceedings.nips.cc/paper_files/paper/2021/file/959ab9a0695c467e7caf75431a872e5c-Paper.pdf | |
| Eisenhofer25 | T. Eisenhofer, D. Riepel, V. Chandrasekaran, E. Ghosh, O. Ohrimenko, N. Papernot. *Verifiable and Provably Secure Machine Unlearning.* | IEEE SaTML 2025; arXiv:2210.09126 | https://arxiv.org/abs/2210.09126 | SNARK-based. |
| Zhang24fragile | B. Zhang, Z. Chen, C. Shen, J. Li. *Verification of Machine Unlearning is Fragile.* | ICML 2024; arXiv:2408.00929 | https://arxiv.org/abs/2408.00929 | |
| Hayes25 | J. Hayes, I. Shumailov, E. Triantafillou, A. Khalifa, N. Papernot. *Inexact Unlearning Needs More Careful Evaluations to Avoid a False Sense of Privacy* (U-LiRA). | IEEE SaTML 2025, pp. 497–519 (per DBLP); arXiv:2403.01218 | https://arxiv.org/abs/2403.01218 | The project's methodology review cites this as "Hayes et al. 2024" (arXiv year). The published venue is SaTML 2025. |
| Triantafillou24 | E. Triantafillou et al. (15 authors). *Are we making progress in unlearning? Findings from the first NeurIPS unlearning competition.* | arXiv:2406.09073 (Jun 2024) | https://arxiv.org/abs/2406.09073 | No peer-reviewed venue checked. |
| Zhou24truvrf | C. Zhou, A. Fu, Z. Dai. *TruVRF: Towards Triple-Granularity Verification on Machine Unlearning.* | arXiv:2408.06063 (Aug 2024), no venue listed | https://arxiv.org/abs/2408.06063 | Preprint. |
| Naderloui25 | N. Naderloui, S. Yan, B. Wang, J. Fu, W. H. Wang, W. Liu, Y. Hong. *Rectifying Privacy and Efficacy Measurements in Machine Unlearning: A New Inference Attack Perspective* (RULI). | USENIX Security 2025 (per arXiv comment); arXiv:2506.13009 | https://arxiv.org/abs/2506.13009 | |
| Xue26survey | L. Xue, S. Hu, W. Lu, Y. Shen, D. Li, P. Guo, Z. Zhou, M. Li, Y. Zhang, L. Y. Zhang. *Towards Reliable Forgetting: A Survey on Machine Unlearning Verification.* | ACM Computing Surveys 2026 (accepted, per arXiv v3); arXiv:2506.15115 | https://arxiv.org/abs/2506.15115 | Source of the behavioural vs parametric verification taxonomy. |
| Kim26 | Y. Kim, S. Cha, D. Kim. *Are We Truly Forgetting? A Critical Re-examination of Machine Unlearning Evaluation Protocols.* | Eng. Appl. of AI 167 (2026), art. 113785; arXiv:2503.06991 | https://arxiv.org/abs/2503.06991 | |
| Yu25 | J. Yu, Y. He, A. Goyal, S. Arora. *On the Impossibility of Retrain Equivalence in Machine Unlearning.* | arXiv:2510.16629 (Oct 2025), no venue listed | https://arxiv.org/abs/2510.16629 | Preprint. |
| Sun26smi | J. Sun, Z. Wei, J. Zou, J. Gong, J. Fu, C. Dong, H. Xu, J. Li, B. Liu. *SMI: Statistical Membership Inference for Reliable Unlearned Model Auditing.* | arXiv:2602.01150 (v2, May 2026), no venue listed | https://arxiv.org/abs/2602.01150 | Preprint. A ResearchGate copy uses the title "Statistical MIA: Rethinking Membership Inference Attack for Reliable Unlearning Auditing" (seen in search results only). |
| Lin26 | Q. Lin, N. Ding, L. Duan, J. Huang. *Governing AI Forgetting: Auditing for Machine Unlearning Compliance.* | arXiv:2602.14553 (Feb 2026); under review at IEEE TMC | https://arxiv.org/abs/2602.14553 | Preprint. |
| Mazhar26 | A. Mazhar, S. Galhotra. *Towards Reliable Testing of Machine Unlearning.* | arXiv:2604.16536 (Apr 2026); related DOI 10.1145/3803437.3805557 (venue not identified) | https://arxiv.org/abs/2604.16536 | Preprint / position. |
| Fu26 | J. Fu, N. Naderloui, D. Zhong, Y. Hong, W. H. Wang. *Revisiting Privacy Leakage in Machine Unlearning: Membership Inference Beyond the Forgotten Set* (TC-UMIA). | IEEE EuroS&P 2026 (per arXiv journal-ref); arXiv:2605.01129 | https://arxiv.org/abs/2605.01129 | |
| Ye26 | D. Ye, T. Zhu, R. Huang, X. Fu, J. Li, B. Liu, H. Huo, W. Zhou. *Auditing Machine Unlearning: A Systematic Research on Whether Models Truly Forget.* | arXiv:2606.16110 (Jun 2026), no venue listed | https://arxiv.org/abs/2606.16110 | Preprint. |
| Sarmasarkar26 | S. Sarmasarkar, A. Koloskova, S. Koyejo. *Auditing of Unlearning Algorithms.* | arXiv:2607.05898 (Jul 2026), no venue listed | https://arxiv.org/abs/2607.05898 | Preprint. MIA-based lower bounds on the unlearning ε. |
| Yang26restore | S. Yang, Y.-H. Yeung. *Unlearning as Distribution Restoration: A Controlled Counterfactual Study, a Validated Selective Screen, and the Limits of Oracle-Free Certification.* | arXiv:2607.19442 (Jul 2026), no venue listed | https://arxiv.org/abs/2607.19442 | Preprint (LLM setting). |
| Kalani26 | A. Kalani, M. Mandal, D. Kumar, M. Kankanhalli, Y. Sinha. *The BatchNorm Illusion: Diagnosing Normalization Artifacts in Machine Unlearning Evaluation.* | arXiv:2609.08901 (Sep 2026), no venue listed | https://arxiv.org/abs/2609.08901 | Preprint. |
| Shen26 | J. Shen, X. Li. *Published Unlearning Numbers Move Per Checkpoint, and Not Because the Removed Data Survives: An Audit of 263 Released Batch-Normalized Checkpoints.* | arXiv:2609.11490 (Sep 2026), no venue listed | https://arxiv.org/abs/2609.11490 | Preprint, pre-registered. The title says 263 checkpoints; the abstract analyses 221. |

### Patents (details in `docs/novelty_analysis/PRIOR_ART_AND_PATENTS.md`)

| Number | Title | Assignee | URL |
|---|---|---|---|
| US10225277B1 | Verifying that the influence of a user data point has been removed from a machine learning classifier | Symantec → NortonLifeLock → Gen Digital | https://patents.google.com/patent/US10225277B1/en |
| US12093793B2 (pub. US20220284341A1) | Membership leakage quantification to verify data removal | IBM | https://patents.google.com/patent/US12093793B2/en |
| US12626156B2 (pub. US20220300837A1) | Data mark classification to verify data removal | IBM | https://patents.google.com/patent/US12626156B2/en |
| US12670435B2 (pub. US20240070525A1) | Unlearning of recommendation models | Lemon Inc. | https://patents.google.com/patent/US12670435B2/en |
| WO2022058084A1 | Removing undesirable inferences from a machine learning model | ABB Schweiz AG | https://patents.google.com/patent/WO2022058084A1/en |

---

## UNVERIFIED (do not cite without checking)

| Item | What is unverified |
|---|---|
| Thudi22unroll venue | Search snippets suggested IEEE EuroS&P 2022. The arXiv page lists no venue, and I found no proceedings page. |
| Ribero26 venue variants | "ICLR 2026" and "TMLR 2025" appeared in one aggregator summary only. AISTATS 2026 is supported by the Google blog plus the OpenReview and virtual-site listings. No PMLR page or page numbers were found. |
| Ribero26 affiliations | The blog identifies M. Ribero as a Research Scientist at Google Research. I did not verify the affiliations of A. Schrab and A. Gretton, so "Google Research's paper" should be read as "a paper whose first author is at Google Research". |
| U-LiRA numbers | Figures quoted from [Hayes25], such as "baseline < 55%" and "advantage 2–3× larger", come from the HTML of arXiv v3, read in part. Check the SaTML version before quoting them. |
| Shokri17 headline numbers | Secondary summaries mention "94% precision on Google's API". I did not check this against the paper. |
| Sommer22 numbers | "FPR/FNR < 10⁻⁵ with 30% poison and 20 queries" comes from the preprint abstract. The PoPETs numbers may differ. |
| Golatkar20 noise exponent | The main text gives F^(−1/4). The appendix reportedly says F^(−1/2) worked better. I relied on a summary of the ar5iv text, not the CVPR PDF. |
| Chundawat23 temperature | One source says temperature 1 for all experiments. [Kurmanji23] reports running Bad-T with temperature 4. Both may be true for different set-ups. |
| Seen in searches, metadata not opened | arXiv:2602.02819 (*Causal Evaluation of Membership Inference Attacks*); arXiv:2605.02206 (*Validity-Gated Evaluation of Multimodal Machine Unlearning*); arXiv:2512.06993 (*Toward Reliable Machine Unlearning: Theory, Algorithms, and Evaluation*); arXiv:2508.16150; arXiv:2508.18671 (*Auditing Approximate Machine Unlearning for Differentially Private Models*); Hoang et al., *Learn to Unlearn*, WACV 2024 (uses the term "Streisand effect"); zkUnlearner arXiv:2509.07290; ZK-APEX arXiv:2512.09953 (MLSys 2026 oral per the virtual site). Not cited as evidence anywhere in these documents. |
| Statistics references in the methodology review | Mann–Whitney 1947, Romano 1990, Chung & Romano 2013, Phipson & Smyth 2010, Hemerik & Goeman, etc. are cited by `AUDIT_METHODOLOGY_REVIEW.md`. I did not re-verify them here. |
