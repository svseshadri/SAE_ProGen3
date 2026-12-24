# Path B: Multi-Layer S1-Pocket Probing & In-Distribution Protease SAE Summaries

Canonical compact numerical summaries for **Path B** (Multi-Layer ProGen-3 112M S1-pocket probing and in-distribution mixed S1A/background SAE discovery).

## Stage 1 Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `mixed_memmap_audit.json` | Preflight audit of `data/embeddings_memmap/layer6/s1a70_{train,val,test}_acts.f16.bin`, source `.pt` boundary alignment, class & review-status balance, normalization inventory, and programmatic zero-overlap anti-leakage verification against the untouched 368-protein reserved confirmation cohort. |
| `multilayer_probe_scan.csv` | Complete 11-layer (`L0–L10`, `220` rows) 5-fold cluster-stratified CV scan of frozen ProGen-3 112M comparing L2-regularized multi-feature linear probes (mean/max/token) against best single native neurons across S1-pocket specificity (`within_s1a_ec_trypsin_vs_chymotrypsin`, `within_s1a_ec_basic_vs_hydrophobic_s1`), exact 1-AA catalytic active-site localization (`act_site_his_exact`, `act_site_ser_exact`), and fold/family separation (`hard_negative_s8`, `curation_matched`), with sequence/token-weighted and cluster-weighted metrics, Kish $G_{\mathrm{eff}}$, no-skill AUPRC baselines, and `B=1,000` cluster-bootstrap 95% CIs. |
| `experiment_manifest_stage1.json` | Provenance manifest recording Git HEAD, backbone revision/fingerprint, GPU verification (`NVIDIA L40S`, `CUDA_VISIBLE_DEVICES=5`), live-vs-cached Layer 6 equivalence check (`max_rel_l2 = 0.001935`, `min_cosine = 0.999871`), peak-layer summary, software versions, CLI invocation, runtime (`3004.47s`), and peak RSS (`8971.38 MiB`). |

## Stage 2 Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `stage2_training_trajectory.csv` | Training & held-out `s1a70_test` (`16,384`-residue subset) convergence trajectory across `33.6M, 67.1M, 134.2M, 201.3M, 268.4M` residue tokens (`65,536` steps, `26.53` epochs, seed `42`). |
| `stage2_dictionary_and_normalization_comparison.csv` | Normalization shift diagnostics (`s1a70_train` residue-only vs frozen benign CLM) and full `s1a70_test` (`2,102,676` residues; overall, S1A-only, BG-only) reconstruction fidelity, dictionary utilization, dead/rare fractions, Shannon entropy, inverse-Simpson $D_{\mathrm{eff}}$, and decoder nearest-neighbor cosine comparing the ID Mixed-Corpus SAE against frozen OOD Trial 140. |
| `stage2_behavioral_fidelity_comparison.csv` | `2 × 2 × 2` paired behavioral fidelity comparison (`{ID Mixed-Corpus SAE, Frozen OOD Trial 140} × {benign_val_256, s1a_val_256 from s1a70_test} × {residue_only_patch [2:-2], full_sequence_patch [0..L+3]}`) with `B=2,000` cluster-bootstrap 95% CIs and paired `ID − OOD` deltas. |
| `experiment_manifest_stage2.json` | Full Stage 2 provenance manifest including explicit 4-factor comparison matrix, anti-leakage checks (`0` overlap across all splits, reserved 368 untouched), pre/post SHA-256 verification of frozen Trial 140 and benign normalization, new checkpoint/normalization SHA-256 hashes, exact identity (`0.0`) & additive zero-delta (`0.0`) invariants, GPU verification, and runtime (`2,515.65s`). |

## Stage 3 Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `id_vs_ood_localization.csv` | Equalized 5-fold cluster-CV token-level localization (`24` rows) across `act_site_his_exact` (1-AA), `act_site_ser_exact` (1-AA), `ps00134_span` (6-AA), and `ps00135_span` (12-AA) comparing `id_mixed_s1a70_l6_32k_k32`, frozen OOD Trial 140, dual-normalization 5-seed Random 32K TopK-32 (`s1a70_train` residue norm and benign norm), corpus-matched `s1a70_train` PCA-384, and Native ProGen-3 (384), with `B=1,000` cluster-bootstrap 95% CIs, natural `z > 0` F1, and fraction of Stage 1's Layer 6 linear-probe ceiling. |
| `id_vs_ood_s1_pocket.csv` | Equalized within-S1A discrimination (`128` rows) covering single-direction (`k=1`) and compositional `k`-sparse circuits (`k ∈ {1, 2, 4, 8}`, nested cluster-CV) on `within_s1a_ec_trypsin_vs_chymotrypsin`, `within_s1a_ec_basic_vs_hydrophobic_s1`, `within_s1a_ps00134`, and `within_s1a_ps00135` under `max` and `mean` pooling. |
| `id_sae_s1_pocket_biochemical_inspection.csv` | Top-5 ID SAE S1-pocket latents per EC task (`10` rows) profiling peak-activating residue offsets relative to catalytic `Ser195`, S1-bottom (`Asp189/Ser189`, `-8..-4`) vs S1-wall (`+16..+34`, `SWG216`/`PGVY228`) vs catalytic motif fractions, amino-acid composition, and top-3 sequence windows. |
| `id_vs_ood_specificity.csv` | Equalized `<5%` and `<1%` background-firing sparse specificity (`72` rows) on both `curation_matched` (`6,170` seqs / `3,003` clu) and `hard_negative_s8` (`5,021` seqs / `2,357` clu), separating threshold-free natural `z > 0` firing from 1-parameter OOF-calibrated thresholds across all competitors including dual-norm 5-seed Random 32K. |
| `id_vs_ood_redundancy.csv` | Functional redundancy and effective dimensionality (`9` rows) across `Top-66 S1A`, `High-Spec (<1% BG, ≥15% S1A)`, and `Top-50 S1-Pocket` pools for `id_mixed_s1a70_l6_32k_k32`, frozen OOD Trial 140, and Random 32K (ID norm), reporting Participation Ratio (PR), Roy-Vetterli Shannon eRank, UPGMA cluster counts (`r ≥ 0.30/0.50/0.70`), and decoder-vs-activation Spearman $\rho$. |
| `experiment_manifest_stage3.json` | Complete Stage 3 provenance manifest including SHA-256 verification of frozen Trial 140 & benign normalization (pre/post untouched), zero train/val/test overlap, untouched 368-protein reserved cohort, canonical Trial 140 reconciliation (`|Δ| ≤ 0.0014`), corpus-matched `s1a70_train` PCA metadata, GPU verification, and combined wall time (`7,406.49s`). |

## Producing Code & Figures

- Stage 1 analysis & runner: [`analysis/interpretability/path_b_multilayer_probing.py`](../../../analysis/interpretability/path_b_multilayer_probing.py), [`experiments/path_b_id_protease_sae/run_stage1_multilayer_scan.py`](../../../experiments/path_b_id_protease_sae/run_stage1_multilayer_scan.py)
- Stage 2 training/fidelity library & runner: [`topk_sae/models/in_distribution_training.py`](../../../topk_sae/models/in_distribution_training.py), [`experiments/path_b_id_protease_sae/run_stage2_train_and_verify.py`](../../../experiments/path_b_id_protease_sae/run_stage2_train_and_verify.py)
- Stage 3 interpretability library & runner: [`analysis/interpretability/path_b_stage3_benchmark.py`](../../../analysis/interpretability/path_b_stage3_benchmark.py), [`experiments/path_b_id_protease_sae/run_stage3_h2_benchmark.py`](../../../experiments/path_b_id_protease_sae/run_stage3_h2_benchmark.py)
- Figure generators: [`analysis/visualization/path_b_stage1_figures.py`](../../../analysis/visualization/path_b_stage1_figures.py), [`analysis/visualization/path_b_stage2_figures.py`](../../../analysis/visualization/path_b_stage2_figures.py), [`analysis/visualization/path_b_stage3_figures.py`](../../../analysis/visualization/path_b_stage3_figures.py)
- Regression tests: [`tests/test_path_b_stage1_multilayer_probing.py`](../../../tests/test_path_b_stage1_multilayer_probing.py), [`tests/test_path_b_stage2_id_sae.py`](../../../tests/test_path_b_stage2_id_sae.py), [`tests/test_path_b_stage3_benchmark.py`](../../../tests/test_path_b_stage3_benchmark.py)
- Figures (`300-DPI PNG only`):
  - [`figures/path_b_id_protease_sae/01_multilayer_s1_pocket_and_fold_emergence.png`](../../../figures/path_b_id_protease_sae/01_multilayer_s1_pocket_and_fold_emergence.png)
  - [`figures/path_b_id_protease_sae/02_catalytic_localization_and_superposition_gap.png`](../../../figures/path_b_id_protease_sae/02_catalytic_localization_and_superposition_gap.png)
  - [`figures/path_b_id_protease_sae/03_stage2_id_sae_training_convergence.png`](../../../figures/path_b_id_protease_sae/03_stage2_id_sae_training_convergence.png)
  - [`figures/path_b_id_protease_sae/04_stage2_behavioral_fidelity_id_vs_ood.png`](../../../figures/path_b_id_protease_sae/04_stage2_behavioral_fidelity_id_vs_ood.png)
  - [`figures/path_b_id_protease_sae/05_stage3_catalytic_localization_id_vs_ood.png`](../../../figures/path_b_id_protease_sae/05_stage3_catalytic_localization_id_vs_ood.png)
  - [`figures/path_b_id_protease_sae/06_stage3_s1_pocket_circuits_and_sparse_specificity.png`](../../../figures/path_b_id_protease_sae/06_stage3_s1_pocket_circuits_and_sparse_specificity.png)
  - [`figures/path_b_id_protease_sae/07_stage3_redundancy_and_pocket_localization.png`](../../../figures/path_b_id_protease_sae/07_stage3_redundancy_and_pocket_localization.png)
