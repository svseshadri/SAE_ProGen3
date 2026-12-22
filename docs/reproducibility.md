# Reproducibility

## Python Environment

Verified research environment on `coltrane.egr.duke.edu`:

- Interpreter: `/home/svs25/.conda/envs/sae/bin/python` (Python 3.10.20, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, scikit-learn `1.7.2`, pytest `9.1.1`).
- Task-local Optuna runtime dependency directory (local/ignored): `results/20261210/sprint4/runtime_packages`.

Do not replace package versions casually when reproducing experiments.

## Verified CPU Commands

All regression tests and primary 300-DPI PNG figure scripts run strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) from the repository root using only compact tracked summaries—no model checkpoints, activation memmaps, or SQLite sweep studies are required:

```bash
# Full CPU regression suite (174 tests)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" \
    /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q

# Primary 300-DPI PNG figures (PNG-only policy)
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.replication_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.qualification_gaps_figure
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.behavioral_fidelity_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.standalone_benchmark_figures

# Standalone non-biological CPU benchmarks (isolated from ProGen-3)
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m experiments.standalone_benchmarks.synthetic_replication
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m experiments.standalone_benchmarks.digits_benchmark
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m experiments.standalone_benchmarks.checkpoint_reliability
```

## Tracked vs Ignored Artifacts

- **Tracked in Git:** Source code (`analysis/`, `experiments/`, `topk_sae/`, `scripts/`, `tests/`), 300-DPI PNG figures (`figures/`), compact canonical summary CSVs/JSONs (`results/summaries/`), documentation (`docs/`, `README.md`), and immutable chronological logs (`project_reports/`).
- **Ignored by Git:** Model checkpoints, activation memmaps (`data/embeddings/`, `data/embeddings_memmap/`), raw runtime outputs (`results/2026*/`), SQLite sweep databases, and redundant vector figure exports (`figures/**/*.pdf`, `figures/**/*.svg`).
- **Frozen source fingerprints:** All 22 source files recorded in `original_frozen_source_sha256` inside [`replicated_reference_manifest.json`](../results/summaries/independent_replication/replicated_reference_manifest.json) (`topk_sae/` and `scripts/launch_independent_replication.sh`) remain in their original paths and byte-for-byte untouched. Five minimal import aliases in [`analysis/__init__.py`](../analysis/__init__.py) preserve compatibility for frozen `topk_sae/sweeps/evaluation.py` and `topk_sae/sweeps/methodology.py`.

## GPU Workloads

GPU-dependent verification and training scripts (e.g., live ProGen-3 backbone fingerprint and cached-vs-live activation equivalence, or cross-seed GPU geometry/activation runs) require explicit physical GPU UUID authorization, occupancy checks (`nvidia-smi`), and bounded preflight checks. They are not required to run CPU tests or regenerate figures.
