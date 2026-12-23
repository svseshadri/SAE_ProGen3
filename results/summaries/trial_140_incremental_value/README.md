# Trial 140 Incremental Interpretability — Stage 1 Summaries

Canonical compact numerical outputs for **Stage 1: Resolve Common-Support Confounding & Equalize Baseline Fairness** on the frozen Trial 140 SAE (`32,768` latents, `TopK=32`, seed `42`, `268,435,456` benign tokens; SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`).

## Files

- [`population_composition.csv`](population_composition.csv) — Sequence counts, 70%-ID cluster counts, review-status proportions & SMDs, length statistics, taxonomic counts, InterPro completeness, and exact no-skill AUPRC reference levels across all four cohorts (`original_eligible`, `reviewed_only_original`, `curation_matched`, `hard_negative_s8`).
- [`effective_sample_size.csv`](effective_sample_size.csv) — Cluster-size distributions, Kish effective cluster counts ($G_{\mathrm{eff}}$), Kish design effects, and top-10 / top-1% cluster concentration shares per cohort and class.
- [`curation_matched_baselines.csv`](curation_matched_baselines.csv) — Equalized 5-fold cluster-aware CV OOF AUROC & AUPRC (both sequence-weighted and cluster-weighted) across `original_eligible`, `reviewed_only_original`, and `curation_matched`, evaluating both `max` and `mean` pooling for Trial 140, 5-seed Random 32K TopK-32, Native ProGen-3 (384), Corpus-Matched benign-only PCA (`384`/`32`), and segregated non-equivalent `s1a70_train` PCA (`384`).
- [`hard_negative_baselines.csv`](hard_negative_baselines.csv) — Same equalized 5-fold cluster-aware CV baseline suite on the convergent-triad hard-negative cohort (S1A chymotrypsin fold vs S8 subtilisins `IPR000209`).
- [`multi_seed_random_variance.csv`](multi_seed_random_variance.csv) — Per-seed (`1001–1005`) 5-fold cluster-CV metrics and paired deltas vs Trial 140 for the width-matched untrained Random 32K TopK-32 baseline across all cohorts and pooling modes.
- [`external_data_provenance.json`](external_data_provenance.json) — Authoritative UniProtKB REST API provenance (`release 2026_04`, exact queries, URLs, UTC timestamps, raw TSV SHA-256 checksums), MMseqs2 anti-contamination & 70%-identity anti-leakage screening counts (`0` post-filter hits vs `s1a70_{train,val,test}`), GPU verification, and 8-sequence live-vs-cached ProGen-3 112M layer-6 equivalence checks (`max_rel_l2 = 0.002253`, `min_cosine = 0.999855`).
- [`experiment_manifest.json`](experiment_manifest.json) — Full Stage 1 reproducibility manifest (Git HEAD, dirty/clean state, checkpoint/normalization checksums, corpus-matched PCA fit metadata with `0` S1A sequences, seeds, software versions, hardware metadata, wall time, peak RSS, and `reserved_368_confirmation_untouched: true`).

## Stage 2 Files (Sparse Specificity, Residue Localization, Pooling Test, Within-Family S1A)

- [`sparse_specificity.csv`](sparse_specificity.csv) & [`sparse_specificity_random_seeds.csv`](sparse_specificity_random_seeds.csv) — 5-fold cluster-CV binary Precision, Recall, and F1 under `<5%` and `<1%` background firing ceilings on both `curation_matched` and `hard_negative_s8` under both `natural_zero_threshold` (`z > 0`) and `oof_calibrated_threshold` regimes.
- [`residue_localization.csv`](residue_localization.csv) & [`residue_localization_random_seeds.csv`](residue_localization_random_seeds.csv) — Exact two-pass GPU 5-fold cluster-CV token-level AUPRC, Precision, Recall, and F1 (token-weighted & cluster-weighted, no-skill baselines, 95% cluster-bootstrap CIs) on `PS00134` (6-AA), `PS00135` (12-AA), and UniProtKB `ACT_SITE` catalytic His (1-AA) & Ser (1-AA).
- [`pooling_mechanism_test.csv`](pooling_mechanism_test.csv) — Empirical comparison of top-50 `max`-pooled vs top-50 `mean`-pooled Trial 140 S1A latents on active-token fraction, normalized positional entropy, PROSITE motif token AUPRC, and background firing rates.
- [`within_family_baselines.csv`](within_family_baselines.csv) & [`within_family_random_seeds.csv`](within_family_random_seeds.csv) — Equalized 5-fold cluster-CV within-S1A discrimination (`PS00134`, `PS00135`, UniProt EC `3.4.21.4` vs `3.4.21.1`, and EC `3.4.21.4/35` vs `3.4.21.1/36`).
- [`stage2_external_provenance.json`](stage2_external_provenance.json) & [`experiment_manifest_stage2.json`](experiment_manifest_stage2.json) — Authoritative UniProtKB `release 2026_04` `ft_act_site`/EC/MEROPS fetch provenance, EBI InterPro coordinate cross-check, and full Stage 2 execution manifest.

## Stage 3 Files (Data-Driven Redundancy, Comparative Matrix, & Preregistration Framework)

- [`redundancy_structure.csv`](redundancy_structure.csv) — Pairwise decoder cosine geometry, S1A cluster-averaged & sequence-level activation correlations, Participation Ratio (`PR`), Shannon `eRank`, cumulative variance PC counts, and geometry-vs-activation decoupling across Trial 140 candidate pools and matched Random 32K controls.
- [`redundancy_threshold_sweep.csv`](redundancy_threshold_sweep.csv) — Full data-driven UPGMA hierarchical clustering and connected-component sweeps across similarity thresholds `τ ∈ [0.10, 0.95]` with no predetermined cluster count.
- [`comparative_evidence_matrix.csv`](comparative_evidence_matrix.csv) — Cross-stage comparative synthesis matrix sourced strictly from committed canonical Stage 1–3 and historical replication/diversity summaries.
- [`preregistration_framework.md`](preregistration_framework.md) — Prospective confirmation & preregistration protocol decoupling behavioral-fidelity confirmation (368-protein reserved split) from independent biological interpretability confirmation.
- [`experiment_manifest_stage3.json`](experiment_manifest_stage3.json) — Full Stage 3 reproducibility manifest (`no_predetermined_cluster_count: true`, `reserved_368_confirmation_untouched: true`).

## Reproducing Stage 1–3 Figures

```bash
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.incremental_value_stage1_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.incremental_value_stage2_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.incremental_value_stage3_figures
```
