# Path B Milestone 2A: Controlled Layer 6 Production Retraining Screen

Canonical compact numerical summaries for **Milestone 2A** — controlled 2-way Layer 6 (`hidden_index = 6`), `32K`, `TopK = 32` full-sequence `[0..L+3]` AuxK retraining screen (`seed = 42`) comparing `5%` vs `10%` S1A mixed with Trial 140's exact benign CLM pool (`train_index.csv`, `1,381,750` full CLM tokens).

## Milestone 2A Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `screen_fidelity_comparison.csv` | Paired behavioral fidelity (`16` rows) across `benign_val_256` and `s1a_val_256` (`s1a70_test`) under both `full_sequence_patch [0..L+3]` and `residue_only_patch [2:-2]` for `m2a_s1a05_fullseq_auxk`, `m2a_s1a10_fullseq_auxk`, frozen OOD `trial_140_ood_benign`, and Stage 2 `id_mixed_s1a70_l6_32k_k32`, with `B=1,000` paired cluster-bootstrap 95% CIs and `s1a70_test` held-out utilization. |
| `screen_training_trajectory.csv` | Convergence trajectories (`33.6M–268.4M` tokens) recording normalized MSE, AuxK dead-latent count & loss, training utilization, and held-out `s1a70_test` subset EV/utilization. |
| `screen_dictionary_audit.csv` | Full held-out `s1a70_test` (`2,102,676` residues) reconstruction fidelity, utilization (`100.0%`, `0.0%` dead), Shannon/inv-Simpson effective dictionary size, and S1A vs BG slot sharing. |
| `screen_interpretability_comparison.csv` | Equalized 5-fold cluster-stratified CV interpretability retention (`44` rows): exact 1-AA catalytic His/Ser localization (with dual-norm 5-seed Random 32K), within-S1A `k ∈ {1,2,4,8}` Trypsin vs Chymotrypsin and `k=8` Basic vs Hydrophobic S1 circuits, and `<1%` BG natural `z > 0` sparse specificity on `curation_matched` and `hard_negative_s8`. |
| `screen_s1_pocket_biochemical_inspection.csv` | Top-5 S1-pocket latents per EC task for both candidates (`20` rows), profiling peak-activating residue offsets relative to catalytic `Ser195` (`Asp189/Ser189` at `-6`, `Lys188` at `-7`, `Ser190` at `-5`, `Val213` at `+14`, `PGVY` wall at `+31`). |
| `experiment_manifest_m2a.json` | Complete provenance manifest recording AuxK config, pool sizes, SHA-256 hashes of new checkpoints & normalizations, pre/post SHA-256 verification of all 5 protected files (`ScreeningSAE`, Trial 140, benign norm, Stage 2 ID SAE & norm), exact `0.0` identity & additive zero-delta invariants, `0` split overlap, untouched 368-protein reserved cohort, `536M` extension gate decision, exit-gate scorecard, GPU info, and wall time (`7,467.38s`). |

## Producing Code & Figures

- AuxK mixture training library: [`topk_sae/models/production_mix_training.py`](../../../topk_sae/models/production_mix_training.py)
- Experiment runner: [`experiments/path_b_id_protease_sae/run_milestone2a_production_screen.py`](../../../experiments/path_b_id_protease_sae/run_milestone2a_production_screen.py)
- Figure generator: [`analysis/visualization/path_b_milestone2a_figures.py`](../../../analysis/visualization/path_b_milestone2a_figures.py)
- Regression & invariant tests: [`tests/test_milestone2a_production_retraining.py`](../../../tests/test_milestone2a_production_retraining.py)
- Figures (`300-DPI PNG only`):
  - [`figures/path_b_production_retraining/01_m2a_fidelity_and_special_token_safety.png`](../../../figures/path_b_production_retraining/01_m2a_fidelity_and_special_token_safety.png)
  - [`figures/path_b_production_retraining/02_m2a_interpretability_and_utilization_tradeoff.png`](../../../figures/path_b_production_retraining/02_m2a_interpretability_and_utilization_tradeoff.png)
