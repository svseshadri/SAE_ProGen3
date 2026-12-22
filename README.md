# Sparse Autoencoders for Mechanistic Interpretability of ProGen-3

## Overview

We investigate sparse representations of autoregressive protein-language-model activations, predictive fidelity and observational interpretability using a frozen ProGen-3 112M backbone. Successful biological causal control or functional steering has not been established.

## Key findings

### Finding 1 — Reproducible sparse behavioral fidelity

Trial 140 reaches **5.618% mean relative NLL degradation**, with **0.055 percentage-point sample SD** across initialization seeds42/43/44. Each was trained through 268,435,456 activation tokens with fixed data-order seed 42 and evaluated on the same256-protein internal validation cohort. Aggregate performance is reproducible across these three tested initializations; this is not independent final confirmation or a population-level robustness guarantee. All sparse models still miss the strict below-5% target.

![Reproducible behavioral convergence](figures/20261213/sprint6b/01_reproducible_behavioral_convergence.png)

### Finding 2 — Reproducible nonmonotonic dictionary formation

All six trajectories show a decline in measured utilization followed by recovery. Trial 140 has6,593–7,088 features inactive at 67M and active at 268M; more than 97% of those recoveries have at least ten observed firings. Activity recovery is not semantic recovery: recovered directions drift, and activation mass becomes more concentrated even while utilization rises.

![Reproducible dictionary formation](figures/20261213/sprint6b/02_reproducible_dictionary_formation.png)

### Finding 3 — Reproducible fidelity–dictionary-quality trade-off

Trial 140 consistently preserves predictions better; trial 40 consistently uses more dictionary slots. Across the three seeds, their mean NLL degradation is **5.618% versus 6.612%**, while final utilization is **91.44% versus 99.13%**. Numerical reconstruction remains strong despite behavioral gaps. Configurations differ beyond width, so this is not an isolated causal width effect. No model meets all production requirements.

![Fidelity and dictionary-quality trade-off](figures/20261213/sprint6b/03_fidelity_dictionary_tradeoff.png)

## Current reference models

The original seed 42 checkpoint identities remain the representatives; the best-performing new seed is not substituted.

| Reference | Width | Measured L0 | NLL degradation | KL | Explained variance | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| Fidelity reference, trial 140 |32768|31.93|5.629%|.13350|95.68%|91.50%|
| Balanced reference, trial 40 |16384|31.94|6.612%|.14047|95.59%|99.11%|
| Dense diagnostic, trial 150 |32768|63.83|4.527%|.10578|96.61%|95.06%|

All values use256 proteins, 256 recorded clusters and 67,783 residue targets. NLL is the sequence mean of relative changes; KL is native‖reconstruction in nats/residue. [All six models and exact identities](results/summaries/sprint6b_independent_replication/replicated_reference_manifest.json) and [individual-seed statistics](results/summaries/sprint6b_independent_replication/final_seed_metrics.csv) remain explicit.300 architecture-screening trials and the five-finalist conventional campaign are complete.

## Methods

Tuple index 6 is verified as block 5 output/block 6 input, with 384 hidden dimensions. Screening included TopK, BatchTopK and JumpReLU. Training-only normalization, a frozen backbone, aligned next-residue targets and matched native/identity controls preserve metric meaning. Full reconstruction is a diagnostic distinct from additive latent displacement. See [methodology](docs/methodology.md).

## Reproducibility

Verified commands, from the repository root in a compatible research environment:

```bash
python -m analysis.sprint6b_figures
python -m pytest tests -q
```

Sprint 6B: **161 tests passed, 23 unsuppressed warnings**. Figure inputs live in one [canonical summary](results/summaries/sprint6b_independent_replication/README.md); no copied plot-data directory is needed. Weights, caches, raw matching arrays and SQLite studies are mostly local/ignored. A fresh clone is not a self-contained training environment. See [reproducibility and limits](docs/reproducibility.md).

## Current research status

Conventional screening, planned268M training, reference lock and the four-run independent replication audit are complete. Cross-seed geometry and a bounded internal activation pilot show partial correspondence, not universal semantic features. Behavior-aware methodology and the observational benchmark remain PARTIAL; independent final confirmation is NOT RUN; production qualification and causal promotion remain BLOCKED. No automatic 536M continuation or substantial new training was launched.

## Documentation

- [Current status and historical reports](docs/research_status.md)
- [Results and supplementary figures](docs/results_index.md)
- [Detailed methodology](docs/methodology.md)
- [Reproducibility](docs/reproducibility.md)
- [Unmerged consolidation-worktree handoff](docs/consolidation_handoff.md)

Sri Seshadri / Romero Lab
