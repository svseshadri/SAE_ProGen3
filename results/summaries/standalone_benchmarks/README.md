# Standalone Experimental SAE Benchmarks & Production Reliability Summary

Canonical CPU-only experimental tables (generated December 22, 2026). All experiments are strictly isolated non-biological standalone benchmarks (zero ProGen-3 code, protein activations, or biological datasets).

## Experiments & Tables

- **Independent Synthetic Dataset Replication (`python -m experiments.standalone_benchmarks.synthetic_replication`):**
  - 8 newly generated synthetic datasets (`dataset_seeds` 3001–3008) × 3 initialization seeds (101–103) × 3 conditions (`MSE_only_k8`, locked `MSE_plus_KL_k8_lam0.05`, `Dense_MSE_only_k16`) = **72 new SAEs + 8 new frozen heads**.
  - Tables: `exp1_synthetic_dataset_metadata.csv`, `exp1_synthetic_replication_runs.csv`, `exp1_synthetic_dataset_paired_summary.csv`, `exp1_synthetic_aggregate_summary.csv`.
  - Outcome: **REPRODUCED** across 8/8 datasets (24/24 seeds): mean paired KL change `-0.1976 ± 0.0829` nats (`-28.83%`, 95% t-CI `[-0.2669, -0.1283]`, `p = 2.66e-4`).
- **Public Non-Biological Benchmark (`python -m experiments.standalone_benchmarks.digits_benchmark`):**
  - `sklearn.datasets.load_digits` (1,797 images, 64-D, 10 classes), 5 independent stratified 60/20/20 splits (501–505) × 3 init seeds (201–203) × 3 conditions + 7 dev-grid runs = **52 new SAEs + 5 new classifiers**.
  - Tables: `exp2_digits_dev_lambda_grid.csv`, `exp2_digits_classifiers.csv`, `exp2_digits_assessment_runs.csv`, `exp2_digits_split_paired_summary.csv`, `exp2_digits_aggregate_summary.csv`.
  - Outcome: **DID NOT GENERALIZE** under prespecified dev fallback (`λ = 1.0`, `8.1×` KL/MSE gradient ratio): 2/5 splits improved KL (`+0.00057` nats, 95% t-CI `[-0.196, +0.197]`, `p = 0.994`), accuracy `-0.17 pp`, EV `-2.76 pp`.
- **Production Software Reliability (`python -m experiments.standalone_benchmarks.checkpoint_reliability`):**
  - Exact `0.0` checkpoint recovery across in-process restore, **fresh Python subprocess restore**, and serialization round-trip (`3/3 PASS`); inference consistency across repeats, batch sizes, FP64, and BF16; CPU throughput/memory/I-O profiling; and prototype-vs-hardened failure audit (`3/4` prototype defects identified; `12/12` hardened fail-closed checks PASS).
  - Tables: `exp3_checkpoint_recovery.csv`, `exp3_inference_consistency.csv`, `exp3_operational_performance.csv`, `exp3_failure_handling_audit.csv`, `exp3_reliability_matrix.csv`.

## Figures

Reproduce the three 300-DPI PNG standalone benchmark figures in `figures/standalone_benchmarks/`:

```bash
CUDA_VISIBLE_DEVICES="" python -m analysis.visualization.standalone_benchmark_figures
```

Figure index: `figures/figure_manifest.csv`. Standalone results do NOT establish ProGen-3 production qualification.
