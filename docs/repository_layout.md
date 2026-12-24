# Repository Layout

This repository is organized by scientific function and experiment purpose rather than chronological sprint numbers. Chronological history is preserved in [`project_reports/`](../project_reports/).

## Top-Level Structure

```text
.
├── .github/workflows/         # Automated CPU tests, PNG-only figure, and link-integrity CI
├── analysis/                  # Reusable scientific analysis & visualization modules
│   ├── fidelity/              # Behavioral metrics, error distribution, reproducibility, alignment
│   ├── dictionary/            # Cross-seed geometry/activation, effective diversity, Pareto
│   ├── interpretability/      # Feature atlas, enrichment, OOD/ID benchmarks, multi-layer probing
│   ├── statistics/            # Cluster bootstrap, convergence stats, causal/directionality stats
│   └── visualization/         # Active 300-DPI PNG-only figure generators
├── experiments/               # Experiment-specific orchestration & standalone benchmarks
│   ├── architecture_screening/
│   ├── training_convergence/
│   ├── behavioral_fidelity/
│   ├── independent_replication/
│   ├── biological_feature_discovery/
│   ├── incremental_interpretability/
│   ├── path_b_id_protease_sae/
│   ├── standalone_benchmarks/ # Isolated non-biological benchmarks & reliability harness
│   └── exploratory_notebooks/
├── topk_sae/                  # SAE model architectures, ID training utils, indexed cache, frozen sweeps
├── scripts/                   # Standalone evaluation, reconstruction, and launch scripts
├── tests/                     # CPU regression and scientific-invariant tests (217 tests)
├── figures/                   # 118 300-DPI PNG-only figures organized by topic + figure_manifest.csv
├── results/summaries/         # Compact canonical CSV/JSON summaries (raw runtime artifacts ignored)
├── docs/                      # Active scientific navigation and methodology docs
├── project_reports/           # Immutable chronological research log (untouched)
├── dashboard/                 # Interactive inspection UI
├── data/                      # Source datasets (large embedding caches ignored)
└── progen3/                   # Upstream ProGen-3 Git submodule (pinned, untouched)
```

## Frozen Source-Fingerprint Compatibility

Twenty-two files under `topk_sae/` and `scripts/launch_independent_replication.sh` are SHA-256-fingerprinted in [`replicated_reference_manifest.json`](../results/summaries/independent_replication/replicated_reference_manifest.json) and therefore remain untouched at their original paths. Two of those frozen files (`topk_sae/sweeps/evaluation.py` and `topk_sae/sweeps/methodology.py`) import five legacy `analysis.*` module paths. Rather than keeping empty wrapper files, [`analysis/__init__.py`](../analysis/__init__.py) registers five targeted `sys.modules` aliases pointing directly to their canonical modules under `analysis/fidelity/`:

- `analysis.autoregressive_metrics` → `analysis.fidelity.autoregressive_metrics`
- `analysis.fidelity_metrics` → `analysis.fidelity.fidelity_metrics`
- `analysis.numerical_reproducibility` → `analysis.fidelity.numerical_reproducibility`
- `analysis.representation_validation` → `analysis.fidelity.representation_validation`
- `analysis.sprint5_behavior_aware` → `analysis.fidelity.behavior_aware_objective`

No other compatibility wrappers are retained.
