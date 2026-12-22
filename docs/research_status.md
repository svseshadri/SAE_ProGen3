# Current Research Status

## Scientific Validation Gate Summary

| Area / Gate | Status | Scope & Key Evidence |
|---|---|---|
| Architecture screening & 268.4M convergence | **COMPLETE** | 300 screening trials; 5 extended conventional finalists through 268.4M tokens |
| Independent initialization replication (`Gate V`) | **PASS** (completion/integrity) | 6 primary sparse runs (Trials 140 & 40, seeds 42/43/44), 28 milestones audited; descriptive spread over 3 seeds at fixed data order |
| Reference checkpoint lock (`Gate Y`) | **PASS** | 14 locked checkpoints (Trials 140/40/150) verified 14/14 SHA-256 match; original seed 42 representatives preserved |
| Behavioral error & diversity characterization | **COMPLETE** | Top-10% proteins drive 51.6–53.2% of positive degradation (~10× absolute `delta_nll`); ~98% exploratory variance is protein-level; inverse-Simpson effective size declines `-13% to -18%` during recovery |
| Cross-seed correspondence (`Gate AB`) | **PARTIAL** | Exact signed geometry validated; bounded internal activation correspondence `r ≈ 0.52–0.54` (up to `0.91` at `cos >= 0.9`) vs `~0.002` controls; 70.8–87.2% unassessable on 32 proteins; no semantic validation |
| Behavior-aware methodology (`Gate Z`) | **PARTIAL** | Special-token MSE asymmetry, post-step/tangent projection, bf16 layout drift, and gradient-ratio bounds identified; standalone synthetic benchmark reproduces `-28.8%` KL (`8/8` datasets), while public `load_digits` fails under imbalanced `8.1×` fallback (`2/5` splits); no ProGen-3 training authorized |
| Observational interpretability (`Gate AA`) | **PARTIAL** | 0 InterPro families reach `>=10` clusters in both selection and internal eval; explicit-negative and residue-coordinate contracts missing; matched native/PCA/random baselines not run |
| Independent confirmation (`Gate W`) | **NOT RUN** | Reserved 368-protein confirmation cohort remains untouched |
| Production qualification (`Gate Q`) | **BLOCKED** | `0/6` sparse models pass NLL `<5%`, KL `<=0.05`, Top-1 `>=85%`; Trial 140 also fails utilization `>=95%`; Dense 150 fails L0 `<=32`, KL, Top-1, and NLL upper CI |
| Causal promotion (`Gate F`) | **BLOCKED** | No causal protein-intervention or functional-generation claims established |

## Source-of-Truth Authority Order

1. Canonical generated numerical artifacts in [`results/summaries/`](../results/summaries/).
2. Producing code in [`analysis/`](../analysis/), [`experiments/`](../experiments/), [`topk_sae/`](../topk_sae/), and [`scripts/`](../scripts/).
3. Immutable daily reports in [`project_reports/`](../project_reports/) (most recent first, then historical [`PROJECT_STATUS.md`](../project_reports/PROJECT_STATUS.md)).

## Chronological Research Reports (Immutable Archive)

- [`PROJECT_STATUS.md`](../project_reports/PROJECT_STATUS.md) — Initial project baseline
- [`PROJECT_UPDATE_120926.md`](../project_reports/PROJECT_UPDATE_120926.md) — Layer-index/scoring corrections, baseline fidelity, and feature atlas
- [`PROJECT_UPDATE_121016.md`](../project_reports/PROJECT_UPDATE_121016.md) — Benign corpus preparation and architecture-screening preflight (filename preserved verbatim)
- [`PROJECT_UPDATE_121126.md`](../project_reports/PROJECT_UPDATE_121126.md) — Finalist convergence trajectories (`67M` / `134M`) and stopping criteria
- [`PROJECT_UPDATE_121326.md`](../project_reports/PROJECT_UPDATE_121326.md) — `268M` conventional finalists, independent initialization replication, and cross-seed geometry/activation pilot
- [`PROJECT_UPDATE_122226.md`](../project_reports/PROJECT_UPDATE_122226.md) — Reproducibility audit, behavioral error concentration, effective diversity, correspondence coverage, standalone non-biological replication/digits benchmarks, and checkpoint reliability

Historical `repo_layout.txt` is retained byte-for-byte for provenance. See [`docs/consolidation_handoff.md`](consolidation_handoff.md) for the separate unmerged December 13 documentation worktree.
