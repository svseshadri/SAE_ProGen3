# Prospective Confirmation & Preregistration Framework — Incremental Mechanistic Interpretability of Learned Sparse Autoencoders in ProGen-3

**Version:** 1.0 (December 22, 2026)  
**Anchor Reference Model:** Frozen Trial 140 SAE (`ProGen-3 112M`, layer tuple index `6`, `d_in=384`, `d_sae=32,768`, `TopK=32`, seed `42`, `268,435,456` benign tokens; SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`).  
**Status:** Prospective protocol drafted *prior* to constructing any independent biological confirmation cohort; **zero** reserved confirmation data were opened or used in formulating this protocol.

---

## 1. Architectural Separation: Behavioral Qualification vs. Biological Interpretability Confirmation

A central methodological conclusion of the December 2026 investigation is that **independent behavioral-fidelity confirmation** and **independent biological interpretability confirmation** are distinct scientific gates that **cannot** share the same reserved dataset:

| Property | Existing 368-Protein Reserved Split (`final_cohort.csv`) | Dedicated Biological Interpretability Confirmation Cohort (Proposed) |
|---|---|---|
| **Primary Scientific Gate** | Independent behavioral-fidelity qualification (`<5%` relative NLL degradation, KL, Top-1 agreement) | Independent confirmatory test of incremental SAE interpretability over equalized baselines |
| **Class Composition** | Benign non-S1A sequences (`0` S1A proteases; 1 sequence per homology cluster) | Multi-family curation-balanced protein cohort (S1A + convergent hard negatives + taxonomically stratified TrEMBL/Swiss-Prot background + non-protease benchmark families) |
| **Annotation Requirements** | None beyond benign protein validity and cluster deduplication | Authoritative per-residue active-site / catalytic coordinates (`UniProtKB ft_act_site`, `PROSITE`, `PDB/M-CSA`) and explicit negative contracts |
| **Current Protection Status** | **COMPLETELY UNTOUCHED** (`726` sequences / `368` clusters excluded from all discovery and Stages 1–3) | Not yet constructed; to be frozen with cryptographic SHA-256 manifest *before* any model evaluation |

**Rule:** The 368-protein reserved cohort must remain exclusively reserved for behavioral-fidelity qualification (Gate W). It must never be repurposed or opened for biological feature selection, threshold tuning, or interpretability confirmation.

---

## 2. Prespecified Hypotheses

Informed strictly by the exploratory Stage 1–3 evidence (which demonstrated `NO ADVANTAGE DEMONSTRATED` for Trial 140 on single-direction family AUROC, multi-residue motif spans, 1-AA catalytic localization vs untrained Random 32K, and within-S1A discrimination, alongside `PARTIALLY SUPPORTED` evidence on threshold-free natural zero-threshold specificity), any prospective confirmatory study must lock the following hypotheses before touching confirmation data:

### Primary Confirmatory Hypotheses (Family 1 — Multiple-Testing Controlled)
1. **H1 (Threshold-Free Natural Sparse Specificity):** Under strict `<1%` background firing-rate ceilings using natural zero-threshold firing (`z > 0`, no post-hoc threshold parameter `τ`), the learned SAE dictionary achieves higher cluster-weighted F1 than width-matched untrained Random Top-K projections (`n >= 5` seeds) on both (a) a taxonomically stratified curation-matched background and (b) convergent-triad hard negatives (`S8 subtilisins`, `IPR000209`).
2. **H2 (Equalized Calibrated Specificity at `<1%` FPR):** Under equalized 1-parameter out-of-fold threshold calibration (`score > τ_fold` calibrated strictly on training-fold negatives), test whether the learned SAE exceeds Native ProGen-3 (`384`), Corpus-Matched PCA (`384`), and 5-seed Random Top-K on cluster-weighted F1 across both curation-matched and hard-negative cohorts (explicitly open to null/negative confirmation, given Stage 2's finding that Native ProGen-3 `max` beat Trial 140 on `hard_negative_s8`).
3. **H3 (Single-Residue Active-Site Localization vs Untrained Overcomplete Geometry):** Evaluate token-level cluster-weighted AUPRC on authoritative 1-AA catalytic residues (`UniProtKB ft_act_site` / `M-CSA`) comparing a learned SAE against width-matched untrained Random Top-K (`n >= 5` seeds). Specifically test the **Training-Exposure Mechanism Sub-Hypothesis (H3b)** in a *separate* prospective model comparison (never modifying frozen Trial 140): whether training an SAE on a general multi-family corpus *including* the target fold recovers or exceeds isotropic Random Top-K 1-AA localization, versus benign-only Trial 140 specializing capacity away from out-of-distribution S1A cones.

### Secondary / Exploratory Hypotheses (Family 2 — Segregated from Primary Gate)
- **S1 (Compositional / Multi-Feature Sparsity):** Compare `k`-sparse linear probes (`k ∈ {1, 2, 4, 8, 16}`) across SAE latents vs Native/PCA/Random to test whether learned SAEs yield superior performance-per-active-feature beyond single-direction tests.
- **S2 (Cross-Family Generalization Beyond S1A):** Evaluate H1–H3 on at least three independent enzyme families with authoritative active-site coordinates (e.g., P-loop NTPases `IPR027417` Walker-A motif, TIM-barrel enzymes `IPR013785`, SAM-dependent methyltransferases `IPR029063`, and S8 subtilisins `IPR000209`), testing whether findings generalize beyond S1A serine proteases.
- **S3 (Functional Redundancy & Cross-Seed Feature Reproducibility):** Quantify cluster-averaged activation Participation Ratio (`PR`), Shannon `eRank`, and 3-seed cross-initialization activation reproducibility on the confirmation cohort (explicitly reporting the unassessable latent fraction alongside assessable `r`).

---

## 3. Independent Statistical Units & Estimators

- **Independent Statistical Unit:** `70%`-sequence-identity homology clusters (`MMseqs2 --min-seq-id 0.70 -c 0.80`). Individual residues and homologous sequences within a cluster are **never** treated as independent biological replicates.
- **Primary Estimator:** **Cluster-weighted** (`w_i = 1 / n_c` for sequence-level metrics; `w_{i,t} = 1 / (n_c * L_i)` for token-level metrics) so every independent cluster receives equal weight `1.0`. Sequence-weighted metrics must be reported alongside cluster-weighted metrics, together with nominal sequence count `N`, independent cluster count `G`, and **Kish effective cluster count** $G_{\text{eff}} = (\sum_g m_g)^2 / \sum_g m_g^2$.
- **Uncertainty Quantification:**
  - **Sampling uncertainty:** Paired cluster-level bootstrap (`B >= 2,000` replicates resampling whole homology clusters). Whenever computationally feasible, use **nested** cluster bootstrap or nested cross-validation / frozen-direction out-of-sample evaluation so confidence intervals are not conditional on post-selection directions; whenever conditional OOF CIs are reported, label `ci_scope` explicitly.
  - **Initialization uncertainty:** Report `mean ± SD` and `min–max` across at least `n = 5` independent random-projection seeds and `n >= 3` independent SAE training seeds (`42, 43, 44`), never conflating initialization variance with cluster-sampling variance.
- **No-Skill Reference Levels:** Every AUPRC and binary F1 metric must report its exact weighting-matched no-skill baseline (positive prevalence for AUPRC; `2 * prev * alpha / (prev + alpha)` for firing-ceiling F1).

---

## 4. Cohort Provenance, Taxonomic Stratification, and Anti-Leakage Rules

1. **Authoritative Sources Only:** Sequences and annotations must be fetched exclusively from vetted authoritative databases (`UniProtKB Swiss-Prot/TrEMBL`, `InterPro/Pfam`, `Expasy PROSITE`, `MEROPS`, `RCSB PDB`, `M-CSA`). Every fetch must write a JSON provenance manifest containing database release, exact query/URL, UTC timestamp, sequence count, and raw-file SHA-256.
2. **Fixing Stage 1's Residual Taxonomic & Length Skew:** Because default UniProtKB REST TrEMBL pagination returned dense taxonomic blocks (`86` background taxa vs `773` S1A taxa, `SMD_length = +0.435` in Stage 1 `curation_matched`), the prospective confirmation cohort must enforce:
   - **Taxonomic stratification** across major superkingdom/phylum buckets (at most `K` sequences per taxon ID) targeting `>= 500` distinct background taxa and `|SMD_length| < 0.10`.
   - **Reviewed-status balance** matching positive and negative Swiss-Prot proportions (`|SMD_reviewed| < 0.05`) *or* evaluating fully reviewed multi-family cohorts with `G_eff >= 100` positive clusters.
3. **Mandatory Anti-Contamination Screening:** Unannotated TrEMBL entries are **never** assumed to be verified negatives. Every background candidate must pass both (a) authoritative xref exclusion (`InterPro`/`Pfam`/`PROSITE`) and (b) remote-homology sequence screening (`MMseqs2 --min-seq-id 0.30 -c 0.50 -e 1e-3` and/or profile HMMER against target Pfam HMMs) to verify zero unannotated target homologs.
4. **Mandatory Zero-Overlap Anti-Leakage Verification:** Every confirmation sequence must achieve **strictly `0` hits** at `>= 70%` identity / `>= 80%` coverage (and sensitivity check at `>= 40%` identity) against:
   - The SAE training corpus (`train_cohort.csv` / `train_index.csv`),
   - The Optuna screening development set (`development_cohort.csv`),
   - The Stage 1–3 discovery & curation-matched cohorts (`s1a70_val` eligible + Stage 1 TrEMBL/S8), and
   - The 368-protein reserved behavioral-fidelity cohort (screened via the full `s1a70_{train,val,test}` superset without opening reserved outcome files).
5. **Freeze Before Evaluation:** Lock the confirmation cohort CSV, residue coordinate masks, feature selection indices, and thresholds (learned strictly on discovery/training data) with SHA-256 checksums *before* running a single forward pass on the confirmation cohort.

---

## 5. Baseline Parity Requirements

Every confirmatory evaluation must enforce full parity across all compared representations:
- **Training-distribution parity:** All learned unsupervised baselines (`PCA`, `SAE`) must be fit on the exact same training corpus and standardized with the exact same frozen normalization statistics; any non-equivalent training-corpus model must be segregated and excluded from primary claims.
- **Pooling parity:** Evaluate both `max` and `mean` residue pooling for every representation unless a test is strictly token-level.
- **Direction-sign parity:** Explicitly document signed (`±1`, continuous dense representations) vs non-negative (`+1`, sparse ReLU/Top-K representations) direction search and candidate dictionary width (`384` vs `32,768`).
- **Threshold parity:** Always report both **natural zero-threshold (`z > 0`)** performance (documenting dense infeasibility transparently) and **equalized 1-parameter threshold-calibrated (`score > τ`)** performance (thresholds frozen strictly on discovery/training negatives).

---

## 6. Multiple-Testing Policy

- **Primary Confirmatory Family (H1–H3):** Prespecify the exact number of primary pairwise comparisons ($M_{\text{primary}}$, e.g., `Trial 140` vs `{Random 32K, Native 384, Corpus-Matched PCA-384}` across prespecified primary endpoints) and apply **Holm-Bonferroni** (strict FWER $\alpha = 0.05$) for confirmatory claims.
- **Secondary / Exploratory Families (S1–S3, multi-family screens, dictionary-wide scans):** Apply **Benjamini-Hochberg FDR** (`q < 0.01`) strictly within explicitly documented hypothesis families, accompanied by cluster-robust inference (Liang-Zeger CR1 sandwich `t`-test and/or cluster-block permutations). Never pool exploratory tests into the primary confirmatory family retroactively.

---

## 7. Prespecified Decision Criteria (Including Negative & Inconclusive Outcomes)

For every primary claim, assign one of four prespecified verdicts strictly from frozen confirmation outcomes (never upgraded retroactively using exploratory metrics):

- **`SUPPORTED`:** Learned SAE beats **every** equalized baseline (Native ProGen-3, Corpus-Matched PCA-384, and 5-seed Random Top-K mean) by at least the prespecified **minimum practical effect-size margin** ($\Delta_{\min} = +0.020$ cluster-weighted F1 or $+0.030$ cluster-weighted token AUPRC) with Holm-corrected `p < 0.05` and 95% paired cluster-bootstrap CI strictly above `0` (and above `>= 4/5` individual Random Top-K seeds).
- **`PARTIALLY SUPPORTED`:** Learned SAE meets `SUPPORTED` criteria under a strictly prespecified regime (e.g., threshold-free natural `z > 0` sparsity) or subset of cohorts, **but** fails to beat at least one equalized baseline under calibrated-threshold or hard-negative parity. Both the supported regime and the failure regime must be reported prominently together.
- **`NO ADVANTAGE DEMONSTRATED`:** At least one equalized baseline matches (within $\pm \Delta_{\min}$) or significantly outperforms the learned SAE on the primary endpoint. This is a **publishable negative finding** that must be preserved verbatim and must not trigger post-hoc metric switching or hyperparameter tuning against confirmation outcomes.
- **`INCONCLUSIVE`:** Effective cluster sample size falls below prespecified power floor ($G_{\text{eff}} < 30$ positive clusters), annotation-negative contracts remain unverified (`> 20%` `UNKNOWN` ambiguity affecting class balance), or paired 95% cluster-bootstrap CIs span both $-\Delta_{\min}$ and $+\Delta_{\min}$.

---

## 8. Gate to Downstream Causal Interventions

Downstream causal ablations, inference-time protein steering, and generative design remain **explicitly gated** and **out of scope** until:
1. Behavioral-fidelity qualification (`<5%` relative NLL degradation across `>= 3` seeds on held-out confirmation) is resolved or explicitly renegotiated under an approved scientific decision, **and**
2. Prospective interpretability confirmation establishes a clear, non-redundant mechanistic advantage (`SUPPORTED` or explicitly justified `PARTIALLY SUPPORTED` natural-sparsity/localization regime) on an independent biological confirmation cohort without touching reserved behavioral data.
