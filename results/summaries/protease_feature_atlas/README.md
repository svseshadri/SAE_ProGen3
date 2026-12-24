# Pre-Milestone 4 Protease & Background Feature Atlas (Stages 1, 1B & 2)

Complete InterPLM-style statistical + contrastive LLM **Feature Atlas** for our lead replicated full-sequence checkpoint **`m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK=32`, full `[0..L+3]`)** spanning both **Protease (S1A/S8)** and **Background (BG)** activations across residue, motif, and domain scales, benchmarked against `seeds 42 & 256`, **`Random 32K TopK-32` (`10%` norm)**, and **`Frozen OOD Trial 140`**.

> **Status:** Stages 1, 1B, and 2 are **COMPLETE**. `9,175 / 32,768` (`28.0%`) of dictionary latents are statistically verified (`8,924`), blinded held-out LLM verified (`239`), or both (`12`), yielding **`447` ranked Milestone 4 Tier-1 steering candidates** (`milestone4_tier1_steering_menu.csv`). **Milestone 4 (`Gate F` localized additive causal steering) has NOT been run** and awaits user review.

## Canonical Files

- **Stage 1 (32K Protease Statistical Atlas):**
  - `seed137_32k_statistical_atlas.csv` — Complete `32,768`-row Stage 1 profile (firing rates, spatial scope, anti-triviality, `Ser195`/`His57` offsets, cross-seed cosine universality, Stage 1 landmark associations).
  - `stage1_learned_vs_random_concept_count.csv` — `36`-concept Stage 1 learned vs control discovery comparison.
  - `protease_highlight_candidates.csv` — Bounded `361`-latent Stage 1 protease shortlist (`0` trivial).
  - `stage1_gate_audit.json` — Stage 1 Exit Gate scorecard (`all_automated_stage1_gates_passed = true`).
- **Lean Stage 1B (Multi-Scale Ontology + 4-Quantile Calibration + 3-Seed + M3B Held-Out Validation):**
  - `stage1b_multiscale_concept_discovery.csv` — `178`-concept (`172` non-clade: named `Domain [FT]`, `InterPro`, `PROSITE`, ligand-typed binding, secondary structure, PTMs, S1A/S8 landmarks) discovery + zero-overlap Milestone 3B held-out confirmation across `seeds 42/137/256`, `Random 32K`, and `Trial 140`.
  - `stage1b_3seed_functional_reproducibility.csv` — Concept-level 3-seed recovery (`119/126` in `3/3` seeds) and exact 3-seed geometric partner functional matching (`75` concepts).
  - `stage1b_gate_audit.json` — Stage 1B pre-flight audit (`0.000000` shuffled-null FDR, `29.75%` BG-dominant specific coverage, live `gemini-4-neon` model resolution, and 5-latent blinded dry-run audit).
- **Stage 2 (Contrastive Gemini Neon Auto-Interpretation & Blinded M3B Simulation Verification):**
  - `seed137_protease_and_bg_atlas_annotated.csv` — Unified annotated atlas (`9,353` verified or Stage-2-annotated latents merging Stage 1B stats, 4-quantile thresholds, concept entropy, 3-seed reproducibility, Gemini Neon labels/mechanisms, blinded M3B simulation scores, verification status, and final `milestone4_steering_tier`).
  - `milestone4_tier1_steering_menu.csv` — Ranked `447`-latent Tier-1 Prime Causal Steering Menu (`local_1aa`/`local_motif`, non-trivial, non-clade, `tok_fire_rate_bg < 0.001`, `min_cross_seed_cos ≥ 0.50`, statistically or held-out LLM verified).
  - `stage2_api_spend_manifest.json` — Complete Stage 2 audit (`gemini-4-neon`, `942` API calls, conservative estimated spend `\$25.51 <= \$50.00`, zero key material, matched `r = 0.4955` vs shuffled null `r = -0.0033`, `MWU p = 1.54e-18`).

## Associated Figures (300-DPI PNG Only)

- [`01_seed137_32k_atlas_and_control_discovery.png`](../../../figures/protease_feature_atlas/01_seed137_32k_atlas_and_control_discovery.png)
- [`02_s1a_and_s8_biochemical_landmark_map.png`](../../../figures/protease_feature_atlas/02_s1a_and_s8_biochemical_landmark_map.png)
- [`03_stage1b_multiscale_bg_and_s1a_ontology.png`](../../../figures/protease_feature_atlas/03_stage1b_multiscale_bg_and_s1a_ontology.png)
- [`04_stage2_llm_heldout_verification_and_steering_menu.png`](../../../figures/protease_feature_atlas/04_stage2_llm_heldout_verification_and_steering_menu.png)
