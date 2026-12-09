# ProGen-3 Sparse Autoencoder — Model, Findings, and Feature Atlas

This repository contains the analyses, model outputs, and a presentation dashboard for a sparse autoencoder trained on protein sequences (ProGen-3). This README focuses on the model, experimental workflows, key findings, and the artifact outputs you can inspect to reproduce or evaluate results.

Current scientific state: [December 9 audit](project_reports/PROJECT_UPDATE_120926.md). Historical reports are immutable; subsequent work is recorded in daily `PROJECT_UPDATE_MMDDYY.md` files.

## Model summary

- Architecture: ProGen-3 sparse autoencoder variant with a Top‑K sparsity mechanism.
- Target representation: layer-6 dictionary (run-specific naming indicates dictionary size and Top‑K, e.g. `d4096_k32`).
- Training objective: learn a sparse dictionary so that individual latent dimensions encode compact biological features (motifs, enzymatic signatures) rather than broadly distributed signals.

## Datasets & preprocessing

- Positive and background FASTA sources, clusters, and rep sequences are stored under `data/fasta` and `data/mmseqs`.
- Preprocessed CSV splits, memmap embeddings, and QC outputs are under `data/processed`, `data/embeddings_memmap`, and `data/plots/qc_plots`.
- Scripts used for preprocessing are in `data/utils` (notable: `convert_pt_to_memmap.py`, `build_s1a_dataset.py`, `prepare_fastas.py`).

## Core analyses

1. Feature discovery & ranking

   - Latent dimensions were scored using reconstruction impact, sparsity measures, and biological enrichment signals. Per-run summaries appear under `results/*/analysis/latent_summary.json`.

2. Biological enrichment

   - Global enrichment tables and per-feature summaries are under `results/global_feature_enrichment.csv` and in per-run analysis folders.
   - Computed metrics include AUROC, point-biserial correlations, Fisher odds ratios, and q-values for multiple-testing control.

3. Causal dose-response interventions

   - Historical teacher-forced experiments set absolute latent activation targets and measured downstream perturbations. These were not autoregressive generation experiments; zero target is an ablation for active latents.
   - Results are available in `results/causal_feature_dose_response.csv` and summarized visually in the `dashboard/` app.

4. Reconstruction and ablation studies

   - Ablations measure how removing or zeroing specific latents affects reconstruction error and downstream metrics. See `results/reconstruction_evaluation.summary.json`.

## Key findings (high level)

- Multiple layer-6 latents consistently enrich for proteolytic/enzymatic motifs (examples: trypsin/chymotrypsin-like patterns) across independent metrics.
- Historical dose-response results establish model sensitivity to decoder directions under the recorded implementation. Their unsigned, same-position top-k perturbation metric does not establish biological localization, directional control, or generative function. The December 9 audit also identified a training/intervention layer mismatch: training uses hidden tuple index 6, while legacy interventions use zero-based block 6 (tuple index 7).

## Primary artifacts and where to find them

- `results/global_feature_enrichment.csv` — aggregated enrichment for candidate latents.
- `results/causal_feature_dose_response.csv` — per-feature dose-response measurement table.
- `results/reconstruction_evaluation.summary.json` — reconstruction and ablation metrics.
- `results/topk_sae_layer6_d4096_k32_run1/` — per-run artifacts, checkpoints, history (`history.json`), and analysis outputs.

## Interpretation guidance & caveats

- Enrichment is correlational; causal claims require careful controls. Our dose-response tests extend claims toward causality but do not fully rule out confounds.
- Validate top candidates by inspecting representative sequences, sequence logos, and by testing on held-out or orthogonal datasets.
- Review q-values, sample sizes, and effect sizes in per-feature outputs before making strong biological assertions.

## Dashboard (presentation layer)

The `dashboard/` folder contains a Next.js app used to present and explore results. It is a visualization and communication tool — the raw CSV/JSON artifacts in `results/` are the authoritative data sources for analysis and publication.

Notable implementation details:

- The dashboard uses a client-only `3dmol` viewer for the protein hero; the viewer is dynamically imported and configured with a transparent WebGL canvas (`backgroundAlpha: 0`) so the page background shows through.
- Main charts are inline SVGs tuned for editorial spacing; the explained-variance chart uses padded plotting margins and axis labels to avoid overlap between data and labels.

## Quick developer note (optional)

If you want to run the dashboard locally for inspection:

```bash
cd dashboard
npm install
npm run dev
```

This note is intentionally minimal — the README prioritizes the model, analyses, and artifacts.

## Suggested next steps for research

- Add per-feature sequence logos and motif alignments for human verification.
- Extend causal baselines (random-latent, counterfactuals) and include negative controls.
- Validate candidates on independent datasets or through orthogonal experimental assays where possible.

## Authors & contact

Sri Seshadri / Romero Lab

## Reproduce the December 9 audit

Use the existing CUDA-enabled `sae` environment (Python 3.10, PyTorch 2.5.1+cu124); do not substitute the broken default Python runtime. From the repository root:

```bash
python -m analysis.sprint_audit
python -m analysis.feature_atlas --output results/20261209/atlas_smoke --n-sequences 4 --features 1 727 1644 2942 3256 3228 --device cuda
python -m analysis.feature_atlas --output results/20261209/atlas --n-sequences 128 --device cuda
python -m analysis.native_cohort_validation --device cuda
python -m analysis.layer_alignment_audit --device cuda
python -m analysis.atlas_diagnostics
python -m analysis.sprint_audit
python -m analysis.sprint_figures
python -m pytest tests -q
```

The atlas reuses mapped activation caches; it runs only the SAE. The layer audit loads the locally cached backbone for a single background-sequence identity check. These commands write only the new date-specific outputs. Use new output directories on future research days. `get_hidden_state_by_index` and `forward_with_replaced_hidden_index` use the cache/checkpoint hidden tuple convention; legacy layer APIs retain their zero-based block convention. New output scoring uses `analysis.autoregressive_metrics.next_token_signed_deltas` and an explicit residue target mask.

## Sprint 2: corrected reconstruction benchmark

The trained-index benchmark on 39 housekeeping references from 39 test homology
clusters fails the original <5% behavioral target: mean sequence relative NLL
change is 38.91% (95% cluster/sequence bootstrap CI 26.05–53.68%). Raw NMSE is
0.0542 and raw explained variance is 0.9148. Identity is exact. These new data
remain separate from the historical 7,963-sequence off-layer benchmark; cohort
and target-mask differences prevent a paired historical/corrected comparison.

Sprint 2 results and execution logs are under `results/20261209/sprint2/`, and
its eight figure sets/manifests are under `figures/20261209/sprint2/`.
The cumulative daily report contains the complete gate decisions and limitations.
The atlas was reproduced on its original sample and expanded to 640 additional
cluster-disjoint sequences. This is internal observational validation, not new
independent biological confirmation. Causal promotion remains blocked.

Executed entry points (use new output paths when rerunning completed benchmarks):

```bash
python -m scripts.corrected_fidelity_benchmark --n-sequences 39
python -m analysis.reconstruction_residuals
python -m analysis.scoring_validation
python -m analysis.atlas_stability
python -m analysis.dictionary_structure
python -m analysis.representation_baselines
python -m analysis.architecture_decision
python -m analysis.sprint2_figures
python -m pytest tests -q
```

The initial PCA reconstruction pilot fitted residue-only training states;
its all-CLM reconstruction scope therefore differs from its fit distribution.
A supplementary matched-token-scope run stopped at a strict cross-process
baseline-repeatability check (NLL difference 0.00032115 versus tolerance 1e-6).
Its failure is preserved; do not treat that supplementary comparison as completed.
All paired conditions in the primary benchmark use their own same-run baseline,
and its identity tests passed exactly.
