# Behavioral Error Distribution, Reproducibility, and Dictionary Diversity Summary

Canonical CPU-only quantitative tables (generated December 22, 2026), computed strictly from locked replication and convergence artifacts (256 internal validation proteins / 256 clusters / 67,783 residue targets; 5,136 training-corpus proteins / 1,361,206 residues across 7 milestones; 32-protein development / 32-protein disjoint internal assessment correspondence panels) plus an isolated synthetic non-biological standalone benchmark.

## Analyses & Canonical Tables

- **Behavioral Error Distribution & Concentration (`python -m analysis.fidelity.behavioral_error_distribution`):**
  - `exp1_behavioral_error_distribution.csv`: full-cohort means, medians, SDs, IQRs, quantiles (`q05`–`q99`, min/max), improvement/exceedance fractions, and 2,000-draw whole-cluster bootstrap 95% CIs.
  - `exp1_tail_contribution.csv` & `exp1_cumulative_positive_contribution.csv`: share of total positive degradation contributed by top-1%/5%/10%/20% high-error proteins.
  - `exp1_mean_sensitivity.csv`: strictly descriptive trimming/winsorization sensitivity (never redefines production qualification).
  - `exp1_relative_vs_absolute_sensitivity.csv`: relative vs absolute `delta_nll` and native `base_nll` denominator analysis.
  - `exp1_matched_per_protein_observations.csv`: aligned 256-protein × 7-run table.
- **Error Reproducibility & Exploratory Variance Decomposition (`python -m analysis.fidelity.behavioral_error_reproducibility`):**
  - `exp2_error_reproducibility_pairwise.csv`: within-config seed pairs and cross-config comparisons with paired whole-cluster bootstrap 95% CIs.
  - `exp2_configuration_preference_consistency.csv`: per-protein consistency across matched seeds, strict all-9 cross-seed pairs, and 3-seed means.
  - `exp2_upper_tail_membership_consistency.csv`: 3-seed top-5%/10%/20% tail overlap.
  - `exp2_variance_decomposition_exploratory.csv` & `exp2_within_config_variance_summary.csv`: exploratory balanced nested ANOVA variance shares and single-seed ICC.
- **Dictionary Utilization vs Effective Diversity (`python -m analysis.dictionary.effective_dictionary_diversity`):**
  - `exp3_dictionary_diversity_trajectories.csv`, `exp3_dictionary_diversity_seed_summary.csv`, `exp3_utilization_vs_diversity_deltas.csv`: raw/supported utilization, activation-mass and firing-frequency inverse-Simpson effective size, Shannon entropy/perplexity, top-1%/5%/10% shares, and all-slot/active-slot Gini across 7 milestones.
- **Cross-Seed Correspondence & Assessment Coverage (`python -m analysis.dictionary.cross_seed_correspondence_coverage`):**
  - `exp4_coverage_adjusted_correspondence.csv`, `exp4_correspondence_by_configuration.csv`, `exp4_cosine_bin_coverage_and_correspondence.csv`, `exp4_support_threshold_sensitivity.csv`: dictionary-wide coverage bounds, cosine-stratified coverage vs conditional activation Pearson `r`, and support-threshold sensitivity (`min_support` 1–100).
- **Standalone Non-Biological CPU Benchmark (`python -m experiments.standalone_benchmarks.synthetic_behavior_benchmark`):**
  - `exp5_standalone_dev_lambda_grid.csv`, `exp5_standalone_assessment_seeds.csv`, `exp5_standalone_assessment_summary.csv`: isolated 64-D synthetic sparse-factor MLP task (zero protein data or ProGen-3 code; tests algorithmic mechanics only).

## Figures

Reproduce all five 300-DPI PNG figures under `figures/{behavioral_fidelity,dictionary_quality,feature_reproducibility,standalone_benchmarks}/`:

```bash
CUDA_VISIBLE_DEVICES="" python -m analysis.visualization.behavioral_fidelity_figures
```

Figure index: `figures/figure_manifest.csv`. All historical checkpoints, production qualification targets, and reserved 368-protein confirmation outcomes remain unchanged.
