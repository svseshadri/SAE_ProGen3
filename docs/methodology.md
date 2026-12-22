# Methodology

## Backbone, Hidden-State Interface, and Normalization

- **Frozen backbone:** ProGen-3 112M (`Profluent-Bio/progen3-112m`, revision `006a4f9bde532c0813d7b7d52838b24f9f3adfb1`, `bfloat16`, frozen parameter fingerprint `88fa87ffbca6a5da6975f0dc424da661d4251733339f6b247711617437a02162`).
- **Intervention layer:** Hidden tuple index `6` (verified as transformer block 5 output / block 6 input, `d_in = 384`).
- **SAE training & normalization:** Float32 SAE parameters across TopK, BatchTopK, and JumpReLU screening architectures; per-dimension train-only streaming float64 moments stored as float32 (`variance floor = 1e-6`) over all non-padding CLM tokens (`<bos>`, `1`, residues, `2`, `<eos>`).

## Reconstruction vs Causal Intervention Semantics

- **Full-state reconstruction** (`h_reconstructed = SAE(h)`) is a diagnostic evaluation distinct from **additive causal steering** (`h_steered = h + W_dec @ (z_steered - z)`). Decoder bias and normalization mean are never reinserted into latent displacements.
- **Identity invariant:** Exact zero-displacement / identity patching must reproduce untouched backbone logits (`max_abs_logit_diff == 0.0`).

## Behavioral & Dictionary Metrics

- **Next-residue alignment:** Scoring and realized `L0` evaluate valid amino-acid residue targets only (`clm_residue_mask`), excluding padding and all four special tokens.
- **Primary behavioral estimands:**
  - Relative NLL degradation (%): sequence mean of `100 × (patched_nll − native_nll) / native_nll`.
  - Predictive KL divergence: `KL(native || reconstructed)` in nats per valid residue.
  - Top-1 agreement, NMSE, and explained variance retain their canonical definitions in [`analysis/fidelity/fidelity_metrics.py`](../analysis/fidelity/fidelity_metrics.py).
- **Initialization & uncertainty estimation:** Independent initialization seeds `42/43/44` share data-order seed `42`, training corpus, and `268,435,456`-token budget. Full validation uses 256 proteins (256 recorded clusters, 67,783 valid residue targets). Whole-cluster bootstrap uses 2,000 draws (seed `42`) retaining all compared outcomes per resampled protein.
- **Dictionary utilization & effective diversity:** Measured on all 5,136 training proteins (`1,361,206` residues): `inactive = 0`, `rare = 1–9`, `supported >= 10` firings. Cumulative optimizer-history inactivity is tracked separately from fixed-parameter snapshot inactivity. Effective diversity uses the inverse-Simpson index (`1 / sum(p²)`), Shannon entropy/perplexity, top-1%/5% shares, and exact Gini coefficients (both frequency-weighted and activation-mass-weighted).

## Cross-Seed Correspondence & Standalone Benchmarks

- **Geometry & activation correspondence:** Exact blockwise signed decoder cosine (`FP32`, TF32 off, deterministic lowest-index tie breaking) against width-matched isotropic, Gram-preserving rotated, and exploratory coordinate-moment nulls. Bounded internal activation correspondence uses 32 correspondence-development and 32 disjoint assessment proteins (`8,502 / 8,471` residues) with `>= 10` assessment firings and nonzero variance required for eligibility; unassessable matches are counted explicitly and never extrapolated.
- **Standalone non-biological benchmarks:** Isolated synthetic sparse-factor MLP and `sklearn load_digits` benchmarks under [`experiments/standalone_benchmarks/`](../experiments/standalone_benchmarks/) use post-step unit-norm + tangent-space decoder gradient projection and strict train/dev/assess separation. Standalone non-biological findings test general ML optimization and software reliability only and do **not** establish ProGen-3 qualification.

Canonical summaries live under [`results/summaries/independent_replication/`](../results/summaries/independent_replication/), [`results/summaries/behavioral_error_and_diversity/`](../results/summaries/behavioral_error_and_diversity/), and [`results/summaries/standalone_benchmarks/`](../results/summaries/standalone_benchmarks/).
