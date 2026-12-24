# Scientific Results and Figure Index

All research figures are exported as **300-DPI PNG only** and indexed in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv) (105 research PNGs total). Canonical numerical tables live under [`results/summaries/`](../results/summaries/).

## 1. Behavioral Fidelity & Qualification

- [`01_reproducible_behavioral_convergence.png`](../figures/behavioral_fidelity/01_reproducible_behavioral_convergence.png) — Validation NLL and KL convergence across three initialization seeds (`33M–268M` tokens).
- [`02_sequence_behavioral_reproducibility.png`](../figures/behavioral_fidelity/02_sequence_behavioral_reproducibility.png) — Per-protein seed variability and paired Trial 140 vs Trial 40 shifts across all 256 validation proteins.
- [`03_remaining_scientific_qualification_gaps.png`](../figures/behavioral_fidelity/03_remaining_scientific_qualification_gaps.png) — Per-seed production target gaps (NLL, KL, Top-1, L0, utilization, EV) separating 3-seed sparse references from single-seed Dense 150, plus Gate V–F readiness.
- [`04_behavioral_error_distribution_and_concentration.png`](../figures/behavioral_fidelity/04_behavioral_error_distribution_and_concentration.png) — Full-cohort right skew, top-k% positive degradation concentration, relative-vs-absolute NLL sensitivity, and descriptive tail trimming.
- [`05_behavioral_error_reproducibility.png`](../figures/behavioral_fidelity/05_behavioral_error_reproducibility.png) — Pairwise seed correlations, paired 140-vs-40 observations, preference consistency, and exploratory nested ANOVA variance decomposition.
- Historical diagnostics: [`figures/behavioral_fidelity/historical_baselines/`](../figures/behavioral_fidelity/historical_baselines/) (7 PNGs) and [`figures/behavioral_fidelity/corrected_benchmark/`](../figures/behavioral_fidelity/corrected_benchmark/) (8 PNGs).

## 2. Dictionary Quality & Effective Diversity

- [`01_reproducible_dictionary_formation.png`](../figures/dictionary_quality/01_reproducible_dictionary_formation.png) — Nonmonotonic utilization decline and recovery, gross reactivations, and activation-mass concentration across 7 milestones.
- [`02_fidelity_dictionary_tradeoff.png`](../figures/dictionary_quality/02_fidelity_dictionary_tradeoff.png) — All six primary sparse seeds plus Dense 150 diagnostic across fidelity, utilization, NMSE, EV, and L0.
- [`03_dictionary_utilization_vs_effective_diversity.png`](../figures/dictionary_quality/03_dictionary_utilization_vs_effective_diversity.png) — Divergence between rising raw/supported utilization and declining inverse-Simpson effective dictionary size (`67M → 268M`).

## 3. Feature Reproducibility & Cross-Seed Correspondence

- [`01_cross_seed_geometric_correspondence.png`](../figures/feature_reproducibility/01_cross_seed_geometric_correspondence.png) — Exact signed blockwise decoder matching vs isotropic, Gram-rotated, and exploratory moment-matched nulls.
- [`02_heldout_activation_correspondence.png`](../figures/feature_reproducibility/02_heldout_activation_correspondence.png) — Bounded 32-protein cached activation correspondence vs development-prevalence controls.
- [`03_cross_seed_correspondence_and_coverage.png`](../figures/feature_reproducibility/03_cross_seed_correspondence_and_coverage.png) — Dictionary-wide coverage breakdown (70.8–87.2% unassessable), cosine-bin coverage vs conditional `r`, and minimum-support sensitivity.

## 4. Standalone Non-Biological Benchmarks & Reliability

- [`01_standalone_nonbio_behavior_benchmark.png`](../figures/standalone_benchmarks/01_standalone_nonbio_behavior_benchmark.png) — Synthetic 64-D MLP `λ`-sweep and 5-seed held-out divergence between numerical EV and predictive KL.
- [`02_independent_replication_behavioral_fidelity.png`](../figures/standalone_benchmarks/02_independent_replication_behavioral_fidelity.png) — Independent replication across 8 newly generated synthetic datasets (`72` new SAEs; `8/8` improved KL, `-28.8%`).
- [`03_reconstruction_vs_predictive_fidelity_across_tasks.png`](../figures/standalone_benchmarks/03_reconstruction_vs_predictive_fidelity_across_tasks.png) — Cross-task comparison contrasting synthetic replication (`8/8`) with negative generalization on `sklearn load_digits` (`2/5`, `8.1×` gradient imbalance).
- [`04_operational_reliability_and_repeatability.png`](../figures/standalone_benchmarks/04_operational_reliability_and_repeatability.png) — Exact-zero checkpoint/subprocess recovery, layout/precision inference deviations (including bf16 Top-K amplification), CPU throughput, and failure-handling audit.

## 5. Trial 140 Observational Feature Discovery & Incremental Interpretability

- [`dictionary_biological_association_landscape.png`](../figures/biological_feature_discovery/dictionary_biological_association_landscape.png) — Dictionary-wide (`32,768` latents) S1A association landscape, activity spectrum, and full-vs-reviewed consistency.
- [`biological_feature_atlas.png`](../figures/biological_feature_discovery/biological_feature_atlas.png) — Multi-concept observational feature atlas across S1A family, within-S1A motifs, and reviewed background domains.
- [`representative_latent_activation_profiles.png`](../figures/biological_feature_discovery/representative_latent_activation_profiles.png) — Residue-level positional activation profiles and motif windows for representative Trial 140 latents.
- [`representation_baseline_comparison.png`](../figures/biological_feature_discovery/representation_baseline_comparison.png) — Exploratory preliminary 5-fold cluster-CV representation baselines on `s1a70_val`.
- [`01_cohort_ascertainment_and_effective_sample_size.png`](../figures/trial_140_incremental_value/01_cohort_ascertainment_and_effective_sample_size.png) — Review-status ascertainment imbalance, nominal vs Kish effective cluster sample sizes ($G_{\mathrm{eff}}$), and exact sequence-/cluster-weighted no-skill AUPRC references across all four Stage 1 cohorts.
- [`02_equalized_baselines_original_vs_curation_matched.png`](../figures/trial_140_incremental_value/02_equalized_baselines_original_vs_curation_matched.png) — Equalized `max` and `mean` pooling single-direction baselines (Trial 140, 5-seed Random 32K TopK-32, Native ProGen-3, corpus-matched benign-only PCA, and segregated non-equivalent `s1a70_train` PCA) on Original Eligible vs Curation-Matched cohorts.
- [`03_hard_negative_s8_subtilisin_comparison.png`](../figures/trial_140_incremental_value/03_hard_negative_s8_subtilisin_comparison.png) — Convergent-triad hard-negative comparison separating S1A chymotrypsin-fold serine proteases from S8 subtilisins (`IPR000209`) under equalized `max` and `mean` pooling.
- [`04_sparse_specificity_curation_and_hard_negatives.png`](../figures/trial_140_incremental_value/04_sparse_specificity_curation_and_hard_negatives.png) — Stage 2 sparse specificity under `<5%` and `<1%` background firing ceilings on both `curation_matched` and `hard_negative_s8`, separating natural zero-threshold (`z > 0`) firing from 1-parameter OOF threshold calibration.
- [`05_residue_level_motif_localization_and_pooling.png`](../figures/trial_140_incremental_value/05_residue_level_motif_localization_and_pooling.png) — Stage 2 token-level localization (`PS00134` 6-AA, `PS00135` 12-AA, and UniProt `ACT_SITE` 1-AA catalytic His/Ser) across representations plus neutral `max`-vs-`mean` Trial 140 pooling mechanism test.
- [`06_within_family_s1a_discrimination.png`](../figures/trial_140_incremental_value/06_within_family_s1a_discrimination.png) — Stage 2 head-to-head within-S1A discrimination for `PS00134`, `PS00135`, and authoritative UniProt EC S1-pocket specificity (`3.4.21.4` vs `3.4.21.1` and `3.4.21.4/35` vs `3.4.21.1/36`).
- [`07_redundancy_and_effective_dimensionality.png`](../figures/trial_140_incremental_value/07_redundancy_and_effective_dimensionality.png) — Stage 3 data-driven UPGMA cluster sweep across similarity thresholds `[0.10–0.95]`, spectral effective dimensionality (PR & Shannon eRank), and decoder-geometry vs S1A-activation correlation decoupling.
- [`08_comparative_evidence_synthesis_matrix.png`](../figures/trial_140_incremental_value/08_comparative_evidence_synthesis_matrix.png) — Stage 3 synthesis matrix comparing Trial 140 SAE, 5-seed Random 32K TopK-32, Native ProGen-3 (384), and Corpus-Matched PCA (`384`/`32`) across all Stage 1–3 empirical benchmarks.

## 6. Path B: Multi-Layer ProGen-3 Probing & In-Distribution Protease SAE

- [`01_multilayer_s1_pocket_and_fold_emergence.png`](../figures/path_b_id_protease_sae/01_multilayer_s1_pocket_and_fold_emergence.png) — Layer-by-layer (`L0–L10`) emergence of within-S1A S1-pocket specificity (`EC 3.4.21.4` vs `3.4.21.1` and Basic vs Hydrophobic S1), convergent-triad S1A vs S8 fold separation, and S1A vs curation-matched background detection comparing L2 multi-feature linear probes against best single native neurons.
- [`02_catalytic_localization_and_superposition_gap.png`](../figures/path_b_id_protease_sae/02_catalytic_localization_and_superposition_gap.png) — Exact 1-AA UniProtKB `ACT_SITE` catalytic His/Ser token-level localization across all 11 ProGen-3 112M layers and paired distributed representation gap (Linear Probe − Best Single Neuron with 95% cluster-bootstrap CIs).
- [`03_stage2_id_sae_training_convergence.png`](../figures/path_b_id_protease_sae/03_stage2_id_sae_training_convergence.png) — Path B Stage 2 in-distribution (`s1a70_train`, Layer 6, `32K`, `TopK=32`, residue-only `[2:-2]`) SAE convergence trajectory (`33.6M–268.4M` tokens) and full `s1a70_test` (`2.10M` residues) dictionary utilization vs effective diversity comparison against frozen OOD Trial 140.
- [`04_stage2_behavioral_fidelity_id_vs_ood.png`](../figures/path_b_id_protease_sae/04_stage2_behavioral_fidelity_id_vs_ood.png) — Path B Stage 2 paired behavioral fidelity (`benign_val_256` and `s1a_val_256` from `s1a70_test`) contrasting residue-only `[2:-2]` vs full-sequence `[0..L+3]` patching policies for the ID Mixed-Corpus SAE and frozen OOD Trial 140.

## 7. Architecture Screening & Training Convergence Archives

- Architecture screening: [`figures/architecture_screening/pilot/`](../figures/architecture_screening/pilot/) (10 PNGs) and [`figures/architecture_screening/finalist_selection/`](../figures/architecture_screening/finalist_selection/) (8 PNGs).
- Training convergence stages: [`figures/training_convergence/stage_67m/`](../figures/training_convergence/stage_67m/) (11 PNGs), [`stage_134m/`](../figures/training_convergence/stage_134m/) (15 PNGs), and [`stage_268m/`](../figures/training_convergence/stage_268m/) (15 PNGs).

## Canonical Numerical Summaries

- [`results/summaries/path_b_id_protease_sae/`](../results/summaries/path_b_id_protease_sae/) — Path B Stage 1 mixed memmap preflight & anti-leakage audit and 11-layer (`L0–L10`) ProGen-3 112M probe scan, plus Stage 2 in-distribution Layer 6 SAE training trajectory, normalization/dictionary comparison, paired behavioral fidelity tables, and provenance manifests.
- [`results/summaries/trial_140_incremental_value/`](../results/summaries/trial_140_incremental_value/) — Stage 1–3 cohort composition, Kish effective sample sizes, curation-matched & S8 hard-negative equalized baselines, sparse specificity, token-level localization, within-S1A EC benchmarks, UPGMA/spectral redundancy structure, and prospective confirmation protocol.
- [`results/summaries/trial_140_feature_discovery/`](../results/summaries/trial_140_feature_discovery/) — Dictionary-wide Trial 140 observational feature discovery summaries, annotation support, ranked candidates, and preflight report.
- [`results/summaries/independent_replication/`](../results/summaries/independent_replication/) — 6-seed replication metrics, geometry, activation correspondence, qualification & gate tables, and frozen reference manifest.
- [`results/summaries/behavioral_error_and_diversity/`](../results/summaries/behavioral_error_and_diversity/) — Error distribution, tail concentration, variance decomposition, multi-metric dictionary diversity, and coverage sensitivity tables.
- [`results/summaries/standalone_benchmarks/`](../results/summaries/standalone_benchmarks/) — Independent synthetic replication, public `sklearn load_digits`, and production software reliability tables.
- [`results/summaries/reproducibility_audits/`](../results/summaries/reproducibility_audits/) — Checkpoint SHA-256 integrity, dataset/cache audit, and standalone experimental manifests.
- [`results/summaries/architecture_screening/`](../results/summaries/architecture_screening/), [`training_convergence_67m/`](../results/summaries/training_convergence_67m/), [`training_convergence_134m/`](../results/summaries/training_convergence_134m/), [`training_convergence_268m/`](../results/summaries/training_convergence_268m/), [`behavior_aware_methodology/`](../results/summaries/behavior_aware_methodology/), [`historical_baselines/`](../results/summaries/historical_baselines/), and [`corrected_fidelity_benchmark/`](../results/summaries/corrected_fidelity_benchmark/).
