# Sparse Autoencoders for Mechanistic Interpretability of ProGen-3

## Overview

We investigate sparse autoencoder (SAE) representations of frozen autoregressive protein-language-model activations (ProGen-3 112M, hidden tuple index 6), focusing on predictive behavioral fidelity, dictionary formation, cross-seed representation stability, and general-purpose behavior-preservation methodology. Successful biological causal control, feature steering, or functional protein generation has **not** been established.

## Main Scientific Findings

### 1. Reproducible behavioral fidelity — and tail concentration

Across three tested initialization seeds (`42`, `43`, `44`) trained through `268,435,456` activation tokens at fixed data-order seed `42` on the internal 256-protein validation cohort, Trial 140 reaches **5.618% mean relative NLL degradation** (sample SD `0.055 pp`) versus **6.612%** (SD `0.037 pp`) for Trial 40. Degradation is strongly right-skewed: Trial 140's mean is more than `2.2×` its median (`2.37–2.57%`), **`18.8–19.1%`** of proteins improve, and the **top 10% of proteins (`26/256`) account for `51.6–53.2%`** of all positive degradation (driven by ~`10×` larger absolute `delta_nll` on lower-native-NLL proteins). Per-protein error profiles are highly reproducible across seeds (`r = 0.974–0.987`, `ICC = 0.978–0.985`), yet all sparse models remain outside production behavioral targets (`<5%` NLL, `<=0.05` KL, `>=85%` Top-1).

![Reproducible behavioral convergence](figures/behavioral_fidelity/01_reproducible_behavioral_convergence.png)

### 2. Nonmonotonic dictionary recovery diverges from effective diversity

All six sparse trajectories show an early decline in measured dictionary utilization through `67M` tokens followed by strong recovery through `268M` tokens (`+17.5–19.5 pp` in Trial 140; `+5.1–6.4 pp` in Trial 40). Despite rising raw slot utilization, **inverse-Simpson effective dictionary size declines `-12.9% to -18.2%`** across all six trajectories (settling near `~1,238` effective mass features in 32K Trial 140 and `~1,190` in 16K Trial 40) while top-1% activation-mass concentration rises to `35.5–36.0%` and `30.3–30.7%`.

![Dictionary utilization vs effective diversity](figures/dictionary_quality/03_dictionary_utilization_vs_effective_diversity.png)

### 3. Fidelity–dictionary trade-off and cross-seed coverage limits

Trial 140 consistently preserves predictions better (`5.618%` vs `6.612%` NLL degradation; KL `0.1335` vs `0.1405`), whereas Trial 40 achieves higher final training-corpus utilization (`99.13%` vs `91.44%`). Cross-seed geometric alignment strongly predicts held-out activation correlation among assessable features (`r ≈ 0.91` for `cos >= 0.9` vs `~0.002` prevalence controls), **but `70.8–87.2%` of dictionary slots are unassessable** (`<10` firings) on the bounded 32-protein internal assessment panel.

![Fidelity and dictionary-quality trade-off](figures/dictionary_quality/02_fidelity_dictionary_tradeoff.png)

### 4. Standalone non-biological behavior-preservation evidence

In isolated synthetic non-biological benchmarks (zero ProGen-3 or protein data), high Euclidean explained variance (`~95.8%`) coexists with severe predictive KL loss (`0.719` nats), and gradient-balanced `MSE + 0.05·KL` reproduces a **`28.8%` mean KL reduction across `8/8` independent datasets** (`24/24` seeds, `p = 0.00027`). However, on an independent public benchmark (`sklearn load_digits`), unconstrained dev fallback selected an imbalanced `λ = 1.0` (`8.1×` KL-to-MSE gradient ratio) and **failed to generalize** (`2/5` splits, `p = 0.994`), demonstrating that explicit gradient-ratio bounds are required before evaluating behavior-aware objectives on ProGen-3.

## Current Reference Models

Original seed `42` checkpoint identities remain the locked representatives; the lowest-NLL seed is never substituted.

| Reference Role | Trial | Width | Realized L0 | Rel. NLL Degradation | KL (nats/res) | Explained Variance | Final Utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sparse fidelity reference | 140 | 32,768 | 31.93 | 5.629% | 0.13350 | 95.68% | 91.50% |
| Sparse balanced reference | 40 | 16,384 | 31.94 | 6.612% | 0.14047 | 95.59% | 99.11% |
| Dense diagnostic (non-sparse) | 150 | 32,768 | 63.83 | 4.527% | 0.10578 | 96.61% | 95.06% |

All values use 256 internal validation proteins (256 homology clusters, 67,783 valid residue targets) at `268,435,456` tokens. Exact paths, SHA-256 hashes, and all six replicated sparse models are recorded in [`replicated_reference_manifest.json`](results/summaries/independent_replication/replicated_reference_manifest.json) and [`final_seed_metrics.csv`](results/summaries/independent_replication/final_seed_metrics.csv).

## Repository Navigation

- [`analysis/`](analysis/): Reusable analytical library organized by function (`fidelity/`, `dictionary/`, `interpretability/`, `statistics/`, `visualization/`).
- [`experiments/`](experiments/): Experiment orchestration pipelines organized by scientific purpose (`architecture_screening/`, `training_convergence/`, `behavioral_fidelity/`, `independent_replication/`, `standalone_benchmarks/`, `exploratory_notebooks/`).
- [`topk_sae/`](topk_sae/): Top-K, BatchTopK, and JumpReLU SAE models, indexed activation cache, and frozen sweep runners.
- [`scripts/`](scripts/): Standalone evaluation, reconstruction, and launcher scripts.
- [`figures/`](figures/): 300-DPI PNG research figures organized by topic (`behavioral_fidelity/`, `dictionary_quality/`, `feature_reproducibility/`, `architecture_screening/`, `training_convergence/`, `standalone_benchmarks/`), indexed in [`figures/figure_manifest.csv`](figures/figure_manifest.csv).
- [`results/summaries/`](results/summaries/): Compact canonical CSV/JSON summaries organized by scientific topic.
- [`tests/`](tests/): CPU regression and scientific-invariant test suite.
- [`project_reports/`](project_reports/): Immutable chronological research log.

## Reproducibility

From the repository root using the verified Python environment:

```bash
# Run full CPU regression suite (174 tests)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" \
    /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q

# Regenerate primary 300-DPI PNG figures from canonical summaries (CPU-only, no checkpoints required)
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.replication_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.qualification_gaps_figure
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.behavioral_fidelity_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.standalone_benchmark_figures
```

Model checkpoints, activation memmaps, raw per-feature arrays, and SQLite sweep databases remain local and Git-ignored. See [`docs/reproducibility.md`](docs/reproducibility.md).

## Current Limitations

- **Production qualification (`Gate Q`) is BLOCKED:** `0/6` sparse references meet behavioral targets (`<5%` NLL, `<=0.05` KL, `>=85%` Top-1); Trial 140 also misses `>=95%` utilization.
- **Independent confirmation (`Gate W`) is NOT RUN:** The reserved 368-protein cohort remains untouched.
- **Observational biological interpretation (`Gate AA`) is PARTIAL:** Zero InterPro families reach `>=10` clusters in both selection and internal evaluation; explicit-negative and residue-coordinate contracts are not yet established.
- **Causal promotion (`Gate F`) is BLOCKED:** No causal control or functional protein steering claims are supported.

## Detailed Documentation

- [`docs/research_status.md`](docs/research_status.md) — Scientific gate statuses and chronological report index
- [`docs/methodology.md`](docs/methodology.md) — Backbone, intervention, metric, and statistical definitions
- [`docs/results_index.md`](docs/results_index.md) — Topic-organized figure and canonical summary index
- [`docs/reproducibility.md`](docs/reproducibility.md) — Environment, reproduction commands, and provenance limits
- [`docs/repository_layout.md`](docs/repository_layout.md) — Module map, file taxonomy, and compatibility exceptions

Sri Seshadri / Romero Lab
