# Pre-Milestone 4 Protease Feature Atlas (Stage 1: 32K Statistical Atlas & Control Benchmark)

Canonical Stage 1 statistical characterization of all `32,768` latents in our lead replicated full-sequence checkpoint **`m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK=32`, full `[0..L+3]`)**, benchmarked against matched controls **`Random 32K TopK-32` (`10%` norm, `seed 1001`)** and **`Frozen OOD Trial 140` (`seed 42`, benign norm)** over `8,022` non-reserved discovery sequences (`4,619` 70%-ID clusters: `3,059` S1A, `1,938` S8 subtilisin, `3,025` BG) strictly disjoint (`0%` 70%-ID MMseqs2 overlap) from the Milestone 3B prospective held-out split (`660` sequences) and the untouched 368-protein reserved confirmation cohort.

> **Stage Gate Status:** All automated Stage 1 Exit Gate criteria **PASSED** (`all_automated_stage1_gates_passed = true`). **Stage 2 (Contrastive LLM Auto-Interpretation & Held-Out Verification) has NOT been executed** (`stage2_executed = false`) and remains strictly gated on explicit user review.

## Files

- `seed137_32k_statistical_atlas.csv` — Complete `32,768`-row statistical atlas for `m2a_s1a10_seed137`: S1A/S8/BG sequence & token firing rates, enrichment odds ratios, spatial scope (`local_1aa`, `local_motif`, `domain_span`, `global_sequence`), anti-triviality diagnostics (`is_trivial_aa_or_pos`), Ser195/His57 peak-offset anchoring (median + IQR), dominant peak AA, cross-seed decoder universality (`max_cos_s42`, `max_cos_s256`, `min_cross_seed_cos`), best residue & overall biological concepts (`top_residue_concept`, `top_concept`, cluster-weighted F1, BH `q`-value), clade confounder flags, bounded Stage 2 candidate tier (`361` latents; `0` trivial), and provisional Milestone 4 steering tier (`18` Tier-1, `885` Tier-2).
- `stage1_learned_vs_random_concept_count.csv` — Identical `36`-concept (`25` residue/UniProt `ft_*`/S1A/S8 landmarks + `5` global protein + `6` clade confounders) benchmark across `m2a_s1a10_seed137`, `random_32k_s1a10_norm_seed1001`, and `trial_140_ood_benign` (best non-trivial latent, CW-F1, CW-AUPRC, BH `q`-value, and recovery status at `CW-F1 >= 0.30, q < 0.01`).
- `protease_highlight_candidates.csv` — Bounded Stage 2 shortlist of **`361`** non-trivial S1A/S8 candidates (`146` statistically verified biochemical landmarks + `215` unexplained cross-seed-universal local protease latents; `0` trivial latents).
- `stage1_gate_audit.json` — Complete Stage 1 Exit Gate scorecard, UniProtKB `Release 2026_04` `ft_*` provenance (`7,692/8,022` records), MMseqs2 70%-ID disjointness audit (`0` hits vs Milestone 3B; `reserved_files_opened = false`), cluster-level shuffled-label null FDR calibration (`0 / 1,179,648 = 0.000000`), and pre/post SHA-256 verification of all `9` protected artifacts.

## Associated Figures (300-DPI PNG Only)

- [`figures/protease_feature_atlas/01_seed137_32k_atlas_and_control_discovery.png`](../../../figures/protease_feature_atlas/01_seed137_32k_atlas_and_control_discovery.png)
- [`figures/protease_feature_atlas/02_s1a_and_s8_biochemical_landmark_map.png`](../../../figures/protease_feature_atlas/02_s1a_and_s8_biochemical_landmark_map.png)
