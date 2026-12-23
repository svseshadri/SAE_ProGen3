# Trial 140 Incremental Interpretability — Stage 1 Summaries

Canonical compact numerical outputs for **Stage 1: Resolve Common-Support Confounding & Equalize Baseline Fairness** on the frozen Trial 140 SAE (`32,768` latents, `TopK=32`, seed `42`, `268,435,456` benign tokens; SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`).

## Files

- [`population_composition.csv`](population_composition.csv) — Sequence counts, 70%-ID cluster counts, review-status proportions & SMDs, length statistics, taxonomic counts, InterPro completeness, and exact no-skill AUPRC reference levels across all four cohorts (`original_eligible`, `reviewed_only_original`, `curation_matched`, `hard_negative_s8`).
- [`effective_sample_size.csv`](effective_sample_size.csv) — Cluster-size distributions, Kish effective cluster counts ($G_{\mathrm{eff}}$), Kish design effects, and top-10 / top-1% cluster concentration shares per cohort and class.
- [`curation_matched_baselines.csv`](curation_matched_baselines.csv) — Equalized 5-fold cluster-aware CV OOF AUROC & AUPRC (both sequence-weighted and cluster-weighted) across `original_eligible`, `reviewed_only_original`, and `curation_matched`, evaluating both `max` and `mean` pooling for Trial 140, 5-seed Random 32K TopK-32, Native ProGen-3 (384), Corpus-Matched benign-only PCA (`384`/`32`), and segregated non-equivalent `s1a70_train` PCA (`384`).
- [`hard_negative_baselines.csv`](hard_negative_baselines.csv) — Same equalized 5-fold cluster-aware CV baseline suite on the convergent-triad hard-negative cohort (S1A chymotrypsin fold vs S8 subtilisins `IPR000209`).
- [`multi_seed_random_variance.csv`](multi_seed_random_variance.csv) — Per-seed (`1001–1005`) 5-fold cluster-CV metrics and paired deltas vs Trial 140 for the width-matched untrained Random 32K TopK-32 baseline across all cohorts and pooling modes.
- [`external_data_provenance.json`](external_data_provenance.json) — Authoritative UniProtKB REST API provenance (`release 2026_04`, exact queries, URLs, UTC timestamps, raw TSV SHA-256 checksums), MMseqs2 anti-contamination & 70%-identity anti-leakage screening counts (`0` post-filter hits vs `s1a70_{train,val,test}`), GPU verification, and 8-sequence live-vs-cached ProGen-3 112M layer-6 equivalence checks (`max_rel_l2 = 0.002253`, `min_cosine = 0.999855`).
- [`experiment_manifest.json`](experiment_manifest.json) — Full reproducibility manifest (Git HEAD, dirty/clean state, checkpoint/normalization checksums, corpus-matched PCA fit metadata with `0` S1A sequences, seeds, software versions, hardware metadata, wall time, peak RSS, and `reserved_368_confirmation_untouched: true`).

## Reproducing Stage 1 Figures

```bash
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.incremental_value_stage1_figures
```
