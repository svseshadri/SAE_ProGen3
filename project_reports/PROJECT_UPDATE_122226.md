# Project Update — December 22, 2026
## Sprint 7: Behavior-Aware Training and Biological Interpretability

### Retrospective evidence review — PARTIAL

Host timestamp 2026-12-22T14:00:27.710630-05:00. At entry, main and local origin/main both pointed to 43297025e47a08d485726a553783a7168391c9b5. Git status was clean. The documentation worktree remains separate. Git diff --check passed.

### Executive summary

The internal validation results show a reproducible trade-off across the three tested initializations. Trial 140 reduced mean relative NLL degradation by 0.994 percentage points compared with trial 40. Its final training-corpus utilization was 7.69 percentage points lower. Neither sparse configuration met the strict below-5% target in any run.

### Evidence and limitations

Recomputed with Python csv and statistics.mean and statistics.stdev from [per-seed results](../results/summaries/sprint6b_independent_replication/final_seed_metrics.csv), grouping relative_delta_nll_pct and final_training_corpus_dictionary_utilization by trial. Each row represents 268,435,456 activation exposures and 256 validation proteins. Seeds 42, 43 and 44 share data order and validation data. SD measures initialization variability only.

| Trial | Mean relative NLL increase | Sample SD (percentage points) | Mean utilization | Production qualified |
|---|---:|---:|---:|---:|
| 140 | 5.618% | 0.055 | 91.44% | 0/3 |
| 40 | 6.612% | 0.037 | 99.13% | 0/3 |

### [Inherited validation gates](../results/summaries/sprint6b_independent_replication/scientific_validation_gates.csv)

| Gates | Status | Scope |
|---|---|---|
| V, Y | PASS | Historical replication audit and reference lock |
| Z, AA | PARTIAL | Execution differences and incomplete annotation evidence |
| W | NOT RUN | Independent confirmation |
| Q, F | BLOCKED | Production qualification and causal promotion |

### Execution record

Milestone 1 PARTIAL. Repository and aggregate checks only. Checkpoint hashes, resources and dataset fingerprints were not reverified. Milestones 2–4 and cross-seed biological assessment NOT RUN. No new training, tests, figures or experimental measurements. Reserved outcomes were untouched. This review supplies no new evidence on objective efficacy or biological interpretation. For lab presentation retain the internal-validation designation and report the three-seed spread alongside the means.

### Historical reference integrity follow-up

Recorded 2026-12-22T14:04:31.396570-05:00. The resubmitted brief matched the previous text after normalizing line endings. Local main and origin/main both resolved to `43297025e47a08d485726a553783a7168391c9b5`. The only visible change at entry was this report.

Streamed SHA-256 over the available historical reference files. 14 matched, 0 were missing and 0 differed across 14 expected files. This covers latest and evaluation checkpoints for trials 140 and 40 at seeds 42, 43 and 44, and both files for the dense trial 150 diagnostic. [Reference integrity audit](../results/20261222/sprint7a/manifests/reference_integrity.json)

The saved dense diagnostic measured 4.527% sequence-weighted NLL degradation with an exploratory bootstrap interval of 3.590–5.546% and mean L0 of 63.83. Production qualification remains blocked.

The existing environment reported Python 3.10.20, PyTorch 2.5.1+cu124, NumPy 2.2.6 and pytest 9.1.1. The workspace filesystem reported 2.0 TiB available. The hardware query enumerated eight L40S GPUs. This review used no GPU allocation.

Milestone 1 remains PARTIAL. The stored checkpoint identities were checked at the file level. Live activation equivalence and dataset fingerprints were outside this review. The methodology pilot, efficacy comparison, annotation benchmark and feature atlas were not run. Scientific gates retain their inherited status. The reserved confirmation data remained untouched.

### Dataset manifest and normalization integrity

Both local files, `data_manifest.json` and `normalization.pt`, match the SHA-256 values recorded for all six locked sparse references. This check covers the manifest and normalization file bytes. It did not rehash every underlying cache payload, load the model, or access the reserved confirmation cohort. The prior checkpoint audit and scientific gate statuses remain in effect.
