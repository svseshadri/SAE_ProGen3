# Trial 140 Observational Biological Feature Discovery — Canonical Summary

Compact canonical outputs from the dictionary-wide observational biological feature discovery experiment on the frozen Trial 140 SAE (`results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt`, SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`, 32,768 latents, TopK=32, 268.4M benign training tokens).

## Files

- `experiment_manifest.json` — seeds, software versions, checkpoint checksum, runtime & memory stats.
- `preflight_report.json` — checkpoint/normalization verification, `s1a70_val` boundary check, 368-cluster reserved Gate W exclusion proof, streaming-vs-dense reference equivalence, and cached-vs-live caveat.
- `annotation_support.csv` — sequence and 70%-identity cluster counts per concept, data role, and `VERIFIED_POSITIVE` / `VERIFIED_NEGATIVE` / `UNANNOTATED_COMPARATOR` / `UNKNOWN` state.
- `latent_activation_overview.json` — active (`30,319`) vs dead/constant (`2,449`) counts and firing-frequency quantiles across all `32,768` latents.
- `candidate_category_counts.csv` — latent category counts per biological concept.
- `concept_top20_candidates.csv` — top-20 ranked Trial 140 latents for every tested concept with cluster-robust CR1 `p`/`q`, cluster-block permutation `p`, AUROC, AUPRC, prevalence, and activating cluster counts.
- `multi_summary_sensitivity.csv` — sensitivity of S1A rankings across `max_act`, `top3_mean_act`, `mean_act_incl_zeros`, and `binary_firing`.
- `preliminary_baseline_comparison.csv` — 5-fold cluster-CV OOF AUROC/AUPRC with paired cluster-bootstrap 95% CIs across Trial 140, width-matched random TopK-32, Historical 4K SAE, native ProGen-3 (384), train-only PCA, and random projections.
- `candidate_profiles_overview.csv` — exploratory profiles (0-based hidden-state argmax, ±10 AA windows, positional summaries) for 15 diverse priority latents.
- `statistical_analysis_report.md` & `final_experiment_report.md` — full statistical and scientific summaries.

## Reproducibility

```bash
CUDA_VISIBLE_DEVICES="" python -m experiments.biological_feature_discovery.run_trial_140_feature_discovery --n-perm 1000 --n-boot 1000 --seed 42
CUDA_VISIBLE_DEVICES="" python -m analysis.visualization.trial_140_feature_discovery_figures
```

Figures are indexed in `figures/figure_manifest.csv` under `figures/biological_feature_discovery/`.
