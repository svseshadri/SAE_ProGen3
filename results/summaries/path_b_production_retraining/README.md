# Path B Milestones 2A & 2B: Layer 6 Production Retraining & 3-Seed Replication

Canonical compact numerical summaries for **Milestone 2A** (controlled 2-way Layer 6 `hidden_index = 6`, `32K`, `TopK = 32` full-sequence `[0..L+3]` AuxK retraining screen at `seed = 42` comparing `5%` vs `10%` S1A mixed with Trial 140's exact benign CLM pool) and **Milestone 2B** (3-seed replication of the frontier winner `m2a_s1a10_fullseq_auxk` across independent initialization and data-order seeds `42, 137, 256` plus cross-seed geometric, functional, and exact residue-localization correspondence).

## Milestone 2A Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `screen_fidelity_comparison.csv` | Paired behavioral fidelity (`16` rows) across `benign_val_256` and `s1a_val_256` (`s1a70_test`) under both `full_sequence_patch [0..L+3]` and `residue_only_patch [2:-2]` for `m2a_s1a05_fullseq_auxk`, `m2a_s1a10_fullseq_auxk`, frozen OOD `trial_140_ood_benign`, and Stage 2 `id_mixed_s1a70_l6_32k_k32`, with `B=1,000` paired cluster-bootstrap 95% CIs and `s1a70_test` held-out utilization. |
| `screen_training_trajectory.csv` | Convergence trajectories (`33.6M–268.4M` tokens) recording normalized MSE, AuxK dead-latent count & loss, training utilization, and held-out `s1a70_test` subset EV/utilization. |
| `screen_dictionary_audit.csv` | Full held-out `s1a70_test` (`2,102,676` residues) reconstruction fidelity, utilization (`100.0%`, `0.0%` dead), Shannon/inv-Simpson effective dictionary size, and S1A vs BG slot sharing. |
| `screen_interpretability_comparison.csv` | Equalized 5-fold cluster-stratified CV interpretability retention (`44` rows): exact 1-AA catalytic His/Ser localization (with dual-norm 5-seed Random 32K), within-S1A `k ∈ {1,2,4,8}` Trypsin vs Chymotrypsin and `k=8` Basic vs Hydrophobic S1 circuits, and `<1%` BG natural `z > 0` sparse specificity on `curation_matched` and `hard_negative_s8`. |
| `screen_s1_pocket_biochemical_inspection.csv` | Top-5 S1-pocket latents per EC task for both candidates (`20` rows), profiling peak-activating residue offsets relative to catalytic `Ser195` (`Asp189/Ser189` at `-6`, `Lys188` at `-7`, `Ser190` at `-5`, `Val213` at `+14`, `PGVY` wall at `+31`). |
| `experiment_manifest_m2a.json` | Complete provenance manifest recording AuxK config, pool sizes, SHA-256 hashes of new checkpoints & normalizations, pre/post SHA-256 verification of all 5 protected files (`ScreeningSAE`, Trial 140, benign norm, Stage 2 ID SAE & norm), exact `0.0` identity & additive zero-delta invariants, `0` split overlap, untouched 368-protein reserved cohort, `536M` extension gate decision, exit-gate scorecard, GPU info, and wall time (`7,467.38s`). |

## Milestone 2B Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `m2b_3seed_fidelity_summary.csv` | 3-seed (`42, 137, 256`) paired behavioral fidelity + `3seed_mean` / `3seed_sd` rows (`24` data rows) on `benign_val_256` and `s1a_val_256` under both `full_sequence_patch [0..L+3]` and `residue_only_patch [2:-2]` alongside frozen Trial 140 (`B=1,000` paired cluster-bootstrap 95% CIs) and full `s1a70_test` utilization (`100.00% ± 0.00%`, `0.00%` dead). |
| `m2b_3seed_interpretability_summary.csv` | 3-seed + `3seed_mean` / `3seed_sd` 5-fold cluster-stratified CV interpretability stability (`83` data rows) covering exact 1-AA catalytic His/Ser (`0.9723±0.0037` / `0.9715±0.0073` vs 5-seed Random 32K), within-S1A Trypsin vs Chymotrypsin `k ∈ {1,2,4,8}` (`max_k8 = 0.8006±0.0059`, `mean_k8 = 0.7707±0.0317`) and Basic vs Hydrophobic `k=8`, plus `<1%` BG natural `z > 0` sparse specificity (`curation_matched = 0.9028±0.0661`; `hard_negative_s8 = 0.9595±0.0085`). |
| `m2b_3seed_biochemical_inspection.csv` | Top-5 S1-pocket latents per EC task across all 3 seeds (`30` data rows), profiling `Ser195`-relative peak offsets (`Val213 +14`, `PGVY +30/+31`, `Lys188 -7`, `Ser189 -6/-8`, `SWG +12`, and chymotrypsin N-terminal `-168/-170`). |
| `m2b_cross_seed_correspondence.csv` | Pairwise (`42-137`, `42-256`, `137-256`) geometric decoder cosine, random-pair 99th-percentile null (`0.142–0.146`), cluster-averaged S1A Pearson `r` / Spearman `ρ`, co-firing Jaccard, and exact/`±1AA`/`±3AA` residue peak-position agreement across 7 target biological concepts (`21` rows). |
| `experiment_manifest_m2b.json` | Complete Milestone 2B provenance manifest recording checkpoint & bit-identical normalization SHA-256 hashes across all 3 seeds, pre/post SHA-256 verification of all 7 protected artifacts (`ScreeningSAE`, Trial 140, benign norm, Stage 2 ID SAE & norm, M2A `seed 42` ckpt & norm), dictionary-wide 512-latent geometric baseline, exact `0.0` identity/zero-delta invariants, `0` train/val/test overlap, untouched 368-protein reserved cohort, GPU verification, and combined wall time (`7,552.81s`). |

## Producing Code & Figures

- AuxK mixture training library: [`topk_sae/models/production_mix_training.py`](../../../topk_sae/models/production_mix_training.py)
- Cross-seed mechanistic correspondence library: [`analysis/dictionary/cross_seed_mechanistic_correspondence.py`](../../../analysis/dictionary/cross_seed_mechanistic_correspondence.py)
- Experiment runners:
  - [`experiments/path_b_id_protease_sae/run_milestone2a_production_screen.py`](../../../experiments/path_b_id_protease_sae/run_milestone2a_production_screen.py)
  - [`experiments/path_b_id_protease_sae/run_milestone2b_replication.py`](../../../experiments/path_b_id_protease_sae/run_milestone2b_replication.py)
- Figure generators:
  - [`analysis/visualization/path_b_milestone2a_figures.py`](../../../analysis/visualization/path_b_milestone2a_figures.py)
  - [`analysis/visualization/path_b_milestone2b_figures.py`](../../../analysis/visualization/path_b_milestone2b_figures.py)
- Regression & invariant tests:
  - [`tests/test_milestone2a_production_retraining.py`](../../../tests/test_milestone2a_production_retraining.py)
  - [`tests/test_path_b_m2b_replication.py`](../../../tests/test_path_b_m2b_replication.py)
- Figures (`300-DPI PNG only`):
  - [`figures/path_b_production_retraining/01_m2a_fidelity_and_special_token_safety.png`](../../../figures/path_b_production_retraining/01_m2a_fidelity_and_special_token_safety.png)
  - [`figures/path_b_production_retraining/02_m2a_interpretability_and_utilization_tradeoff.png`](../../../figures/path_b_production_retraining/02_m2a_interpretability_and_utilization_tradeoff.png)
  - [`figures/path_b_production_retraining/03_m2b_3seed_stability_fidelity_and_interpretability.png`](../../../figures/path_b_production_retraining/03_m2b_3seed_stability_fidelity_and_interpretability.png)
  - [`figures/path_b_production_retraining/04_m2b_cross_seed_mechanistic_correspondence.png`](../../../figures/path_b_production_retraining/04_m2b_cross_seed_mechanistic_correspondence.png)
