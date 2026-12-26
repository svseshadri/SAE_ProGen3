# Phase 2A — ProGen-3 Layer 4 TopKSAE (`seed 137`, `32K-D`, `TopK=32`, `AuxK`)

## Summary

Matched Layer 4 TopKSAE (`l4_s1a10_fullseq_auxk_seed137`, `hidden_index = 4`, `model.model.layers[3]` output) trained identically to the canonical Layer 6 reference (`m2a_s1a10_fullseq_auxk`, `seed 137`):
- **Training pools:** Exact `90%` benign CLM (`5,136` seqs, `1,381,750` full `[0..L+3]` tokens) + `10%` S1A (`13,586` seqs, `3,598,224` full `[0..L+3]` tokens), extracted strictly at `B = 1` on GPU 5 (`NVIDIA L40S`) to guarantee zero cross-sequence padding drift.
- **Optimization:** `268,435,456` tokens (`65,536` steps, `batch_size = 4,096`), `lr = 6.4284e-4`, `weight_decay = 1.0791e-5`, `TopK = 32`, `AuxK (k_aux = 512, alpha_aux = 1/32, dead_token_threshold = 4,194,304)`, `seed = data_seed = 137`.
- **Anti-leakage & protected assets:** `reserved_cohort_opened = false` (`final_cohort.csv` untouched); zero accession/sequence/cluster overlap across `train`/`val`/`test`; all protected Layer 6 checkpoints and normalization tensors verified SHA-256 unchanged pre- and post-run.

## Canonical Files

| File | Description |
|---|---|
| `l4_sae_training_metrics.csv` | `129`-row training & validation trajectory (`0..268.4M` tokens: normalized MSE, AuxK loss, dead-latent fraction, L0, validation FVU/R², utilization). |
| `l4_sae_fidelity_scorecard.json` | Downstream fidelity scorecard (`benign_val_256` & `s1a_val_256`, full-sequence & residue-only patching), zero-ablation CE loss recovered, exact `0.0` identity/zero-delta invariants, side-by-side Layer 6 `seed 137` reference, and M3B screen summary. |
| `l4_m3b_s1a_top_candidates.csv` | Top `50` Layer 4 M3B candidates (`25` top S1A-selective + `25` top `D189` vs. `S/G/M/A189` Cutpoint 2 `pos 184–195` active-site latents) with AUROC, point-biserial `r`, BH-FDR `q`, modal peak position, and calibrated `val512_sigma_active`. |

## Key Quantitative Results

- **Dictionary health:** `100.00%` cumulative training utilization (`0` dead latents); `99.957%` (`32,754 / 32,768`, `0.043%` dead `< 1%` target) on combined `val_512`; `97.73%` utilization on `s1a_val_256` (vs. Layer 6's `84.86%`).
- **`s1a_val_256` (full-seq patch):** `R² = 0.9681` (L6: `0.9543`), cosine `0.9470` (L6: `0.9793`), `ΔCE = -0.0065` (`-0.263%` rel. ΔNLL), **CE loss recovered = `100.26%`** (vs. zero-ablation `4.8978`), `KL = 0.0277` (L6: `0.0287`), `Top-1 = 77.63%` (L6: `77.43%`).
- **`benign_val_256` (full-seq patch):** `R² = 0.9882` (L6: `0.9577`), cosine `0.9583` (L6: `0.9748`), `ΔCE = +0.0946` (`+7.06%` rel. ΔNLL vs. L6 `+5.44%`), **CE loss recovered = `97.10%`**, `KL = 0.1320` (L6: `0.1325`), `Top-1 = 77.55%` (L6: `77.23%`).
- **M3B Screen (`159` S1A, `183` S8, `318` BG; `117` aligned `105` `D189` vs. `12` `S/G/M/A189`):** `3,300` S1A-enriched latents (`q < 0.01`, `25` with `AUROC >= 0.90`; lead `z[24770]` `AUROC = 0.9859`, `z[19003]` `AUROC = 0.9797` + `r_d189 = -0.4469`); `412` Tryp-vs-Chym active-site latents (`q < 0.05`, `358` at `q < 0.01`; lead `z[20308]` `r = -0.6625`, `q = 1.35e-11`, peak `190`).

## Local Git-Ignored Artifacts

- Checkpoint: `results/20261226/phase2a_l4_sae/l4_s1a10_fullseq_auxk_seed137/milestone_268435456.pt` (SHA-256 `45c3ae8fc5784381d314c8e7d36ce6ba4175e0bcc672c7336105d75bf1e99a4e`)
- Normalization tensor: `results/20261226/phase2a_l4_sae/l4_s1a10_fullseq_auxk_seed137/l4_norm_stats.pt`
- Per-latent `σ_active` calibration: `results/20261226/phase2a_l4_sae/l4_s1a10_fullseq_auxk_seed137/l4_latent_sigma_active.pt`
- Producing script: [`experiments/phase2a_l4_sae/run_phase2a_l4_sae.py`](../../../experiments/phase2a_l4_sae/run_phase2a_l4_sae.py)
- Publication figure: [`figures/phase2a_l4_sae/01_l4_sae_training_and_m3b_screen.png`](../../../figures/phase2a_l4_sae/01_l4_sae_training_and_m3b_screen.png)
