# Path B: Multi-Layer S1-Pocket Probing & In-Distribution Protease SAE Summaries

Canonical compact numerical summaries for **Path B** (Multi-Layer ProGen-3 112M S1-pocket probing and in-distribution mixed S1A/background SAE discovery).

## Stage 1 Artifacts (`COMPLETE`)

| File | Description |
|---|---|
| `mixed_memmap_audit.json` | Preflight audit of `data/embeddings_memmap/layer6/s1a70_{train,val,test}_acts.f16.bin`, source `.pt` boundary alignment, class & review-status balance, normalization inventory, and programmatic zero-overlap anti-leakage verification against the untouched 368-protein reserved confirmation cohort. |
| `multilayer_probe_scan.csv` | Complete 11-layer (`L0–L10`, `220` rows) 5-fold cluster-stratified CV scan of frozen ProGen-3 112M comparing L2-regularized multi-feature linear probes (mean/max/token) against best single native neurons across S1-pocket specificity (`within_s1a_ec_trypsin_vs_chymotrypsin`, `within_s1a_ec_basic_vs_hydrophobic_s1`), exact 1-AA catalytic active-site localization (`act_site_his_exact`, `act_site_ser_exact`), and fold/family separation (`hard_negative_s8`, `curation_matched`), with sequence/token-weighted and cluster-weighted metrics, Kish $G_{\mathrm{eff}}$, no-skill AUPRC baselines, and `B=1,000` cluster-bootstrap 95% CIs. |
| `experiment_manifest_stage1.json` | Provenance manifest recording Git HEAD, backbone revision/fingerprint, GPU verification (`NVIDIA L40S`, `CUDA_VISIBLE_DEVICES=5`), live-vs-cached Layer 6 equivalence check (`max_rel_l2 = 0.001935`, `min_cosine = 0.999871`), peak-layer summary, software versions, CLI invocation, runtime (`3004.47s`), and peak RSS (`8971.38 MiB`). |

## Producing Code & Figures

- Analysis library: [`analysis/interpretability/path_b_multilayer_probing.py`](../../../analysis/interpretability/path_b_multilayer_probing.py)
- Stage 1 runner: [`experiments/path_b_id_protease_sae/run_stage1_multilayer_scan.py`](../../../experiments/path_b_id_protease_sae/run_stage1_multilayer_scan.py)
- Figure generator: [`analysis/visualization/path_b_stage1_figures.py`](../../../analysis/visualization/path_b_stage1_figures.py)
- Regression tests: [`tests/test_path_b_stage1_multilayer_probing.py`](../../../tests/test_path_b_stage1_multilayer_probing.py)
- Figures (`300-DPI PNG only`):
  - [`figures/path_b_id_protease_sae/01_multilayer_s1_pocket_and_fold_emergence.png`](../../../figures/path_b_id_protease_sae/01_multilayer_s1_pocket_and_fold_emergence.png)
  - [`figures/path_b_id_protease_sae/02_catalytic_localization_and_superposition_gap.png`](../../../figures/path_b_id_protease_sae/02_catalytic_localization_and_superposition_gap.png)
