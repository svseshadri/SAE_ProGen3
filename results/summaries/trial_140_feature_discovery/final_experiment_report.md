# Final Experiment Report — Dictionary-Wide Observational Biological Feature Discovery on Frozen Trial 140 SAE

**Status:** COMPLETE (Observational Discovery; Independent Confirmation & Causal Validation Remain `NOT RUN` / `BLOCKED`)  
**Date:** December 22, 2026  
**Originating Checkpoint:** `results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt`  
**Checkpoint SHA-256:** `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`  
**Architecture:** ProGen-3 112M Layer 6 (tuple index 6, `d_in=384`) → `ScreeningSAE` TopK (`d_sae=32,768`, `k=32`, seed `42`, `268,435,456` benign training tokens; **0 S1A training proteins**).

---

## 1. Executive Scientific Answers

1. **Does Trial 140 contain reproducible candidate S1A-associated features?**  
   **Yes, observationally on non-reserved `s1a70_val` (`N=7,628` sequences, `3,432` clusters), despite zero S1A training exposure.** Out of `32,768` latents (`30,319` active, `2,449` dead/constant), `488` meet provisional high-priority broad S1A criteria (`AUROC >= 0.85`, cluster-robust CR1 `q < 0.01`, `p_perm < 0.05`, `>=20` activating S1A clusters), and full-cohort vs Swiss-Prot reviewed-only AUROCs correlate at **Pearson `r = 0.9405`**. However, single-direction baseline comparison shows Trial 140 (`5-fold CV AUROC = 0.9890 [0.9833, 0.9933]`) does **not** beat width-matched untrained Random TopK-32 (`0.9915`), Native ProGen-3 (`0.9947`), or train-only PCA (`0.9971`) on coarse S1A family classification, because ProGen-3 layer 6 already linearly separates S1A from background.

2. **Which features appear broadly family-associated?**  
   - **High-specificity broad S1A candidates (low background firing):** `L31106` (`AUROC 0.9882`, `AUPRC 0.9867`, `pos=97.9%` / `neg=7.8%`, reviewed `0.9914`, `663` S1A clusters; peaks on `WVLTA[A/R]HC` His-site), `L29877` (`AUROC 0.9881`, `AUPRC 0.9872`, `pos=97.9%` / `neg=11.4%`, reviewed `0.9960`, `664` S1A clusters; `PS00134 vs BG AUROC = 0.9998`), `L20623` (`0.9873`, reviewed `0.9960`), `L15855` (`0.9829`, `pos=97.7%` / `neg=3.6%`), `L1809` (`0.9810`, `pos=97.2%` / `neg=3.1%`), `L16688` (`0.9797`, reviewed `0.9968`).
   - **Critical AUROC-confounder caution (`L25203`):** Although `L25203` has the single highest raw S1A AUROC (`0.9894`), it fires on **`92.4%`** of background proteins (`2,542/2,746` BG clusters) and its top peaks are conserved cysteines (`C`) in background proteins (`D5WYQ5`, `Q28250`, `P87176`). It illustrates why AUROC alone cannot identify family-specific features.

3. **Which features appear biologically specialized?**  
   - **Localized S1A motif-associated candidates (exploratory within-S1A):**
     - `PS00134` (His active site, within-S1A): `L10625` (`within-S1A AUROC 0.9264`, `AUPRC 0.9818`, `q = 5.5e-67`, `488` pos clusters), `L2971` (`0.9116`), `L18158` (`0.8913`), `L23387` (`0.8897`).
     - `PS00135` (Ser active site, within-S1A): `L417` (`within-S1A AUROC 0.9025`, `AUPRC 0.9600`, `q = 5.6e-31`, `438` pos clusters; single-residue peak on `GDSGGP` at `mean_rel_pos = 0.766`), `L11518` (`0.9004`), `L25191` (`0.9001`), `L8685` (`0.8957`), `L2723` (`0.8942`); plus high-specificity `L892` (`GDSGGP`, `within-S1A PS00135 AUROC 0.844`). Notably, `59%` (`77/130`) of latents with within-S1A `PS00135 AUROC >= 0.70, q < 0.01` do NOT have S1A family `AUROC >= 0.85`.
     - S1A subfamilies (exploratory): `L5437` (`within-S1A IPR050127 AUROC 0.9104`, `q = 1.1e-20`, yet `s1a_reviewed_only AUROC = 0.5083` — subfamily-specific!) and `L1015` (`within-S1A IPR050430 AUROC 0.7921`, `distributed_domain_or_family_activity`).
   - **Non-S1A reviewed background functional domains (exploratory):** `L5480` (`IPR027417` P-loop NTPase, `AUROC 0.9734`, `AUPRC 0.9127`, `152` clusters; razor-sharp peak on canonical Walker-A `GSGKST`), `L13693` (`IPR036291` NAD(P)-binding, `AUROC 0.9738`, `88` clusters), `L18364` / `L11846` (`IPR029063` SAM methyltransferase, `AUROC 0.9889 / 0.9866`), `L28986` (`IPR013785` TIM barrel, `AUROC 0.9765`).
   - **Negative S1A associations (`5,292` latents):** Led by `L10636` (`S1A AUROC 0.1274`, `q = 7.5e-123`, `reviewed AUROC 0.1227`; fires on ABC-transporter `LSGG` motifs in background ATPases).

4. **Which findings survive cluster-aware statistical analysis?**  
   Using Liang-Zeger CR1 cluster-robust sandwich `t`-tests (`3,432` clusters) confirmed by `B=1,000` cluster-block permutations and BH-FDR: `23,855` latents pass `q < 0.01 & p_perm < 0.05` on `s1a_class_label` (`488` with `AUROC >= 0.85`), `3,648` on `s1a_reviewed_only` (`580` with `AUROC >= 0.85`), `1,466` on exploratory `within_s1a_ps00134` (`6` with `AUROC >= 0.85`), `447` on `within_s1a_ps00135` (`15` with `AUROC >= 0.85`), and `3,175–8,790` across the four reviewed background InterPro domains.

5. **Which findings require additional annotation evidence?**  
   - **PF00089:** Unavailable (`0` independently annotated positives in `s1a70_val`).
   - **Within-S1A PROSITE & InterPro subfamilies (`PS00134`, `PS00135`, `both`, `IPR050127`, `IPR050430`, `IPR051487`):** Unannotated S1A proteins (`95.4%` TrEMBL) represent annotation absence, NOT verified biological absence; require ScanProsite/InterProScan coordinate-level verification and explicit negative contracts before formal localization claims.
   - **Exact catalytic residue localization:** Sequence-level cross-references cannot prove catalytic-triad residue alignment; 0-based hidden-state positions (`clm_residue_mask [2, L+2)`, no automatic `+1` shift) are reported strictly as exploratory sequence-window observations.

6. **Strongest candidates for subsequent independent confirmation (on untouched `s1a70_test` or new externally scanned cohorts — never touching Gate W reserved 368):**
   - **Broad S1A family (low BG false firing + reviewed-robust):** `L31106`, `L29877`, `L20623`, `L15855`, `L1809`, `L16688`, `L10675`.
   - **Within-S1A motif-associated (pending ScanProsite coordinate verification):** `L417`, `L11518`, `L25191`, `L892` (`PS00135` / `GDSGGP`-like) and `L10625`, `L2971`, `L18158`, `L29877`, `L31106` (`PS00134` / `WVLTAxHC`-like).
   - **Non-S1A reviewed domain controls:** `L5480` (`IPR027417` P-loop), `L13693` (`IPR036291` NAD(P)), `L11846` (`IPR029063` SAM-MT).

---

## 2. Preflight, Separation, and Integrity Summary

- **Historical 4K SAE separation:** Legacy 4,096-D candidate IDs (`1, 727, 1644, 2942, 3228, 3256`) were completely excluded from candidate logic; all outputs embed Trial 140 checkpoint path + SHA-256.
- **Reserved Gate W confirmation protection:** `726` rows across all `368` reserved clusters (`results/20261210/sprint4/data/final_cohort.csv`) were strictly excluded before extraction (`0` accession, sequence, or cluster overlap). `s1a70_test` was never touched.
- **Alignment & streaming verification:** `8,354/8,354` sequences matched forward-CLM `AA + 4` layout (`0` boundary errors); `s1a70_val_acts.f16.bin` verified byte-identical to `s1a70_val_layer6_raw.pt`; streaming sparse aggregation matched an independent dense forward pass on `8` sequences to `atol <= 1e-5` (exact argmax and global counts).
- **Cached-vs-live provenance limitation:** `s1a70_val_layer6_raw.pt` belongs to the same cached ProGen-3 layer-6 extraction family used without re-extraction to train Trial 140 (`BG all-token mean cosine = 0.9961`, `max_std = 524.40 vs 525.74`), but live GPU re-extraction verification against ProGen-3 112M remains `PARTIAL` pending explicit GPU authorization.

---

## 3. Computational Resources & Artifacts

- **Compute:** CPU-only (`coltrane.egr.duke.edu`, AMD EPYC 7573X, 32 PyTorch threads, zero GPU usage).
- **Extraction:** `2,010,985` residue tokens across `7,628` sequences (`3,432` clusters) and `32,768` latents in `137.1s` (`14,665 tokens/s`, peak RSS `10.0 GB`, `24,575,298` sequence-latent nonzeros).
- **Total end-to-end runtime (Phases 1–7 including 16 concepts × 1,000 permutations + 10 baselines × 1,000 cluster bootstraps + profiles):** `948.3s` (`15.8 min`).
- **Local full outputs (Git-ignored):** `results/20261222/trial_140_feature_discovery/`
- **Compact canonical summaries (tracked):** `results/summaries/trial_140_feature_discovery/`
- **Publication figures (300-DPI PNG tracked; PDF/SVG exported alongside and git-ignored):** `figures/biological_feature_discovery/` (`dictionary_biological_association_landscape`, `biological_feature_atlas`, `representative_latent_activation_profiles`, `representation_baseline_comparison`) + captions in `figures/biological_feature_discovery/README.md`.

---

## 4. Recommended Next Experiment

**Coordinate-Level Motif Localization & Cross-Seed Replication Audit (CPU-only, zero causal claims yet):**
1. Run deterministic ScanProsite / PROSITE pattern scanning (`PS00134` / `PS00135` / Walker-A `PS00017`) on the eligible `s1a70_val` sequences to create an explicit coordinate-level positive and verified-negative motif contract (resolving the `UNKNOWN` annotation-absence bottleneck within S1A).
2. Measure residue-level activation precision/recall at 0-based hidden-state positions vs verified motif coordinates (explicitly comparing position `i` vs `i-1` autoregressive context semantics without assuming an automatic `+1` shift).
3. Test whether the top Trial 140 candidates (`L31106`, `L29877`, `L417`, `L15855`, `L5480`, `L13693`) have geometrically and functionally corresponding latents across independent Trial 140 seeds `43` and `44` AND replicate out-of-sample on `s1a70_test` before considering any causal intervention.
