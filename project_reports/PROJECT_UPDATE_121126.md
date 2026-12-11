

<!-- Optuna completion progen3_112m_layer6_benign_expanded_tpe_200 e8cc70481b38bd47f0ef2c56c4f2a092f9a77c9ce99c5c1f25801d3fa3a108e2 -->
## Optuna screening completion — 2026-12-11

Study `progen3_112m_layer6_benign_expanded_tpe_200` completed its terminal-attempt budget. Screening results require independent confirmation. Causal promotion remains BLOCKED.

```json
{
  "study_name": "progen3_112m_layer6_benign_expanded_tpe_200",
  "process_id": 3759808,
  "hostname": "coltrane.egr.duke.edu",
  "last_heartbeat": "2026-12-11T09:01:12.308955+00:00",
  "process_status": "COMPLETE",
  "completed_trials": 200,
  "failed_trials": 0,
  "pruned_trials": 0,
  "waiting_trials": 0,
  "running_trials": 0,
  "terminal_attempts": 200,
  "total_terminal_budget": 200,
  "remaining_trials": 0,
  "pareto_front_size": 1,
  "lowest_relative_nll_degradation": 5.6120225535796635,
  "study_directory": "/home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus",
  "lowest_kl_divergence": 0.1210957948342184,
  "technically_qualified_candidates": 195,
  "candidates_below_5pct_point_estimate": 0,
  "lowest_mean_l0": 5.342150686750365,
  "qualified_trials_below_5pct": 0,
  "current_training_progress": {},
  "current_trial_number": null,
  "physical_gpu_index": 7,
  "gpu_uuid": "GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c",
  "logical_cuda_device": "cuda:0",
  "launch_timestamp": "2026-12-10T16:43:14.088244+00:00",
  "gpu": {
    "host": "coltrane.egr.duke.edu",
    "physical_index": 7,
    "uuid": "GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c",
    "model": "NVIDIA L40S",
    "free_gib": 44.9853515625,
    "total_mib": 46068.0,
    "used_mib": 3.0,
    "utilization_pct": 0.0,
    "foreign_compute_processes": [],
    "logical_device": "cuda:0",
    "authorization": "explicit user-approved UUID; direct Coltrane execution; checked scheduler environment"
  },
  "confirmation": "NOT RUN; seed replication and independent final evaluation required",
  "qualified_pareto": {
    "pareto_trial_numbers": [
      140
    ],
    "qualified_pareto_configurations": [
      {
        "trial_number": 140,
        "state": "COMPLETE",
        "relative_delta_nll_pct": 7.9625924906431464,
        "mean_l0": 32.0,
        "kl_base_to_patched": 0.1585804124133574,
        "started": "2026-12-10 22:42:42.379927",
        "completed": "2026-12-10 22:49:30.957349",
        "qualified": true,
        "below_original_5pct_target": false,
        "failure_reason": "",
        "architecture": "topk",
        "d_in": 384,
        "d_sae": 32768,
        "k": 32,
        "lr": 0.0006428410581165242,
        "batch_size": 4096,
        "training_objective": "reconstruction",
        "seed": 42,
        "data_seed": 42,
        "learning_rate_schedule": "constant",
        "weight_decay": 1.0790824772585708e-05,
        "expansion_ratio": 85.33333333333333,
        "weight_decay_enabled": true,
        "qualification_failures": "[]",
        "base_nll": 1.639741376740858,
        "patched_nll": 1.7488332411739975,
        "delta_nll": 0.10909185717650871,
        "mse": 0.806469751521945,
        "nmse": 0.031880458220257424,
        "explained_variance": 0.9508349047973752,
        "reconstruction_cosine": 0.9712496954016387,
        "top1_agreement": 0.7455983894178644,
        "topk_set_overlap": 0.8219120176509023,
        "entropy_difference": 0.09833721595146017,
        "absolute_delta_nll": 0.11449214850040335,
        "relative_delta_nll_ci_low": 6.569290287188778,
        "relative_delta_nll_ci_high": 9.39293005616746,
        "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
        "baseline_forward_seconds": 9.898249262943864,
        "reconstruction_forward_seconds": 10.215544892475009,
        "reconstruction_inference_overhead_seconds": 0.3172956295311451,
        "activation_density": 0.0009765625,
        "validation_dictionary_utilization": 0.59027099609375,
        "validation_unobserved_feature_fraction": 0.40972900390625,
        "n_sequences": 256,
        "n_clusters": 256,
        "n_valid_residue_tokens": 67783,
        "identity_max_abs_logit_difference": 0.0,
        "hook_equivalence_pass": true,
        "validation_wall_seconds": 31.097063401713967,
        "backbone_preserved": true,
        "token_weighted_base_nll": 1.6390250903644903,
        "token_weighted_patched_nll": 1.7451083199507214,
        "token_weighted_kl": 0.15613642463675537,
        "relative_of_sequence_aggregate_nll_pct": 6.65299211086385,
        "mean_l1_activation": 43.17475237499631,
        "conditional_nonzero_activation_magnitude": 1.3492110117186347,
        "high_frequency_validation_latent_fraction": 0.0001220703125,
        "reconstruction_bias_l2": 0.2908478585246801,
        "relative_error_l2": 0.17671587486984208,
        "reconstruction_norm_ratio": 0.9759305852930993,
        "l0_min": 32.0,
        "l0_p05": 32.0,
        "l0_median": 32.0,
        "l0_p95": 32.0,
        "l0_max": 32.0,
        "relative_error_p05": 0.14867976605892183,
        "relative_error_median": 0.22298559546470642,
        "relative_error_p95": 0.3423027843236923,
        "kl_ci_low": 0.1439492708031594,
        "kl_ci_high": 0.1741649728491211,
        "worst_sequence_relative_nll_pct": 87.62285614013672,
        "worst_sequence_kl": 0.8769171237945557,
        "sampled_decoder_nearest_cosine_median": 0.22939082980155945,
        "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
        "final_training_corpus_dictionary_utilization": 0.802337646484375,
        "final_training_corpus_dead_feature_fraction": 0.197662353515625,
        "final_training_corpus_rare_feature_fraction_lt10": 0.230316162109375,
        "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0001220703125,
        "final_training_corpus_residue_tokens": 1361206,
        "final_training_corpus_sequences": 5136,
        "final_dictionary_evaluation_seconds": 10.892133982852101,
        "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
        "tokens_processed": 33554432,
        "effective_batch_size": 4096,
        "optimizer_steps": 8192,
        "unique_activation_tokens": 1381750,
        "unique_tokens_encountered": 1381750,
        "gradient_clipping_fraction": 0.0,
        "sampling_strategy": "shuffle without replacement before repeat",
        "development_numerical_token_count": 4096,
        "epoch_equivalents": 24.284010855798805,
        "training_wall_seconds": 362.9980001412332,
        "training_tokens_per_second": 92436.96104922019,
        "training_dictionary_utilization": 1.0,
        "training_dead_feature_fraction": 0.0,
        "training_calibration_tokens": 0,
        "peak_gpu_memory_bytes": 5981842432,
        "total_trial_wall_seconds": 405.8281169626862,
        "sparsity_feasible": true,
        "behavioral_point_target_met": false,
        "promising_screening": false,
        "production_qualified": false,
        "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
        "production_metric_targets_met": false,
        "checkpoint_path": "/home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus/checkpoints/trial_0140.pt",
        "checkpoint_bytes": 315107610,
        "checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
        "jump_bandwidth_fraction": null,
        "jump_penalty": null
      }
    ],
    "objective_names": [
      "relative_delta_nll_pct",
      "kl_base_to_patched"
    ],
    "confirmation": "screening only; no independent final evaluation or seed replication",
    "sampler_resume": "sampler pickle persisted after terminal callbacks; abrupt death can lose uncommitted suggestion RNG progress; SQLite trial records remain authoritative"
  },
  "causal_promotion": "BLOCKED"
}
```

Full numerical, sparsity, runtime, checkpoint and architecture tables: `/home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus/trials.csv`; figures: `/home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus/figure_manifest.csv`. Replicate qualified Pareto finalists across seeds before reserved-data evaluation.


## Sprint 5 — Controlled Finalist Development and Production SAE Validation

### Starting Repository State

Inspected commit `b2b753863749f4dffcc77921d217da20bf7db505`; initial Git status clean. Read the December11 automatic completion record and retained Sprint1–4 reports/state. Historical fingerprints recorded before append: 3931 paths, original report byte length/hash retained. No broad sweep authorized.

### Prespecified Initial Priorities

P0:read-only reconciliation of all200 completed trial records/checkpoints, identify distinct objective minima, independently recompute eligibility-filtered frontiers, prepare normally Git-trackable compact summaries, freeze3–5 distinct finalists before new outcomes. P0 continuation:inspect actual state,validate restored versus uninterrupted training before any nominal extension. P1:freeze staged budgets/step controls,run only short authorized methodological smokes and prepare a verified unattended campaign rather than launch substantial unapproved GPU work. Reserved368 final outcomes remain untouched. All historical5%/KL/sparsity/dictionary/confirmation criteria remain fixed; causal promotion BLOCKED.

### Experiment Acceptance Before Results

Pareto audit:strict dominance with ties/duplicates retained; exclude nonfinite values and filter populations before dominance. Compare allfronts to oldexports without rewriting history. Continuation:exact sample indices/counters/sampler/RNG/controller restoration; prespecified parameter/optimizer maxabs≤1e-6 (CPU synthetic aim exact, same-process CUDA tolerance documented separately); no claim of cross-process backbone bitwise equality. If saved source state cannot support exact restoration,markPARTIAL/BLOCKED and use a documented fresh or warm-start alternative. No extended campaign until restore tests pass.

### Read-Only Audit and Finalist Design — Before New Training

All200 authoritative records reconcile; all200 selected checkpoint SHA256 values verified. Database hash unchanged. Global minimum NLL/KL is source150 (TopK32768/k64,L064):5.612023% andKL.121096. It is technically qualified but violates upper L032; source140 remains best feasible/qualified constrained reference. Independent frontiers:A/C={150},B/D={140},E25,F26,G5. Export filtering-after-frontier is generally invalid but does not change this study's final qualified constrained set. Six configurations lie within0.1 of an excluded L0 boundary; original constraints remain unchanged.

Selection frozen in `results/20261211/sprint5/finalist_selection/selection.json` before new training: A140,B150(dense diagnostic),C40(utilization/fidelity tradeoff),D38(lower width),E118(BatchTopK quality reference). Equal-token and equal-update three-condition short control design frozen separately. Continuation validation must pass before nominal extension. Long trajectory stages33.55M→50.33/67.11/100.66/134.22/201.33/268.44M are planned, not executed; default next stage67.11M. Frozen32 development cohort supplies frequent checkpoints; full256 validation only at specified67.11/134.22/268.44M milestones. Reserved final outcomes remain NOT RUN.


<!-- Sprint5 measured completion and user-launch handoff v1 -->
### Sprint 5 Executive Summary

Completed read-only200-trial audit, independent frontiers, frozen five-finalist design, CPU and actual-source GPU continuation validation, actual unattended stop/resume, three short fresh batch/update controls, all200 fixed-snapshot dictionary reconciliation and selected-reference heterogeneity. Eight figure sets generated. Long convergence, expanded finalist seeds and reserved confirmation are NOT RUN. No production-qualified SAE and no causal promotion.

### Completed 200-Trial Study Audit

200 COMPLETE;0 FAIL/PRUNED/RUNNING/WAITING;195 technically qualified;0 below5%. All200 checkpoint SHA256 values, canonical metrics/configuration/objectives/constraints and exported rows reconcile;0 discrepancies. Status/summary/finalization counts separately agree. Study source DB SHA256 `3a84144714907f562f7d1bb94123b9e00aefa7a938c96a33868565594df3e891` unchanged. Audit wall time64.46s. MinNLL/minKL/maxEV/maxTop1 are150; lowestL0 is125 (5.34215); highest utilization source5 (1.0, not necessarily unique; L08.07468,NLL42.64%); best feasible NLL/KL and qualified feasible NLL are140. Complete source configurations and metrics are retained in audit/global_best_candidates.csv and compact best_configurations.json. Study duration remains approximately16h18m; no rerun.

### Pareto-Front Recalculation

| frontier | population_n | front_n | trial_numbers |
|---|---|---|---|
| A | 200 | 1 | 150 |
| B | 102 | 1 | 140 |
| C | 195 | 1 | 150 |
| D | 101 | 1 | 140 |
| E | 200 | 25 | 0,9,10,12,13,17,36,44,64,67,78,90,93,115,125,128,138,140,150,154,172,182,187,194,195 |
| F | 200 | 26 | 9,10,12,13,17,26,36,44,64,67,75,78,90,93,115,125,128,139,140,150,154,172,182,187,194,195 |
| G | 200 | 5 | 81,96,137,150,181 |

A/C NLL–KL unrestricted/technical; B/D feasible/technical+feasible; E L0–NLL; F L0–KL; G exploratory NLL–KL–final inactive. Populations filtered BEFORE dominance. Historical exports.py filters study.best_trials after dominance; this is generally invalid (regression counterexample added) but corrected D={140} agrees here. Old exports unchanged. Six just-below16 configurations lie within0.1 of boundary; none hasNLL<10%. Frozen16–32 constraint unchanged.

### Global Best Candidate Investigation

Trial150 is technically qualified TopK32768/k64, measuredL064; upper sparsity constraint violation+32 explains exclusion. Full source hyperparameters:

```json
{
  "architecture": "topk",
  "d_in": 384,
  "d_sae": 32768,
  "k": 64,
  "lr": 0.0004216645712115962,
  "batch_size": 4096,
  "training_objective": "reconstruction",
  "seed": 42,
  "data_seed": 42,
  "learning_rate_schedule": "constant",
  "weight_decay": 0.0,
  "expansion_ratio": 85.33333333333333
}
```

| metric | value |
|---|---|
| trial_number | 150 |
| relative_delta_nll_pct | 5.612022553579664 |
| relative_delta_nll_ci_low | 4.592080286401005 |
| relative_delta_nll_ci_high | 6.671513129341791 |
| kl_base_to_patched | 0.1210957948342184 |
| nmse | 0.0250364940329745 |
| explained_variance | 0.9613091784995048 |
| reconstruction_cosine | 0.9775575480889528 |
| mean_l0 | 64.0 |
| top1_agreement | 0.777553571970202 |
| topk_set_overlap | 0.8431728652212769 |
| final_training_corpus_dictionary_utilization | 0.861724853515625 |
| final_training_corpus_dead_feature_fraction | 0.138275146484375 |
| validation_dictionary_utilization | 0.7542724609375 |
| training_dictionary_utilization | 1.0 |
| worst_sequence_relative_nll_pct | 63.413124084472656 |
| tokens_processed | 33554432 |
| optimizer_steps | 8192 |
| training_wall_seconds | 361.2450710739941 |
| checkpoint_sha256 | 89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 |

Native meanNLL1.6397414 versus reconstructed1.7160068. Primary mean of sequence relative ratios5.612023% differs from ratio of sequence aggregate NLL4.651061%; the latter does NOT meet/replace the frozen primary target. CI[4.59208,6.67151] crosses5 but pointtargetFAIL and robustupperCI criterionFAIL. KL.12110 remains above.05; top1.77755 below.85. Cumulative trainingutil1.0 does not establish finalutil.861725.

### Complete Hyperparameter Analysis

| architecture | n | technically_qualified | sparsity_feasible | best_nll | best_kl | median_l0 | median_final_utilization | median_runtime_seconds | n_nll_lt10 |
|---|---|---|---|---|---|---|---|---|---|
| batchtopk | 46 | 46 | 17 | 7.432448651155937 | 0.1340838629448626 | 30.09624832185061 | 0.9462890625 | 205.6378247588873 | 2.0 |
| jumprelu | 49 | 44 | 12 | 9.079419047224292 | 0.1406888130477455 | 32.738149683548976 | 0.25634765625 | 230.1037426833064 | 1.0 |
| topk | 105 | 105 | 73 | 5.612022553579664 | 0.1210957948342184 | 31.9998967292684 | 0.86480712890625 | 238.2150058820844 | 42.0 |

Exploratory all-trial NLL fANOVA importance:

| parameter | importance |
|---|---|
| k | 0.5895239501649371 |
| architecture | 0.2864729601360344 |
| d_sae | 0.0734978445349943 |
| batch_size | 0.0264484308872408 |
| lr | 0.0197075399316687 |
| weight_decay_enabled | 0.0043492743451244 |

Importance also computed for KL,L0,finalutil within all and architecture strata. Conditional/intersection parameter space, adaptive TPE, constraints, widths/k/batch interactions and unequal105/46/49 sampling prevent causal importance or architecture-superiority conclusions. Full trial-level data support independent conditional analyses; no new hyperparameter optimization performed.

### Finalist Selection Protocol

Frozen before new training/control outcomes; reserved outcomes unused.

| candidate | trial | rationale |
|---|---|---|
| A | 140 | Reported qualified constrained Pareto reference; strongest feasible fidelity, low final dictionary use. |
| B | 150 | Global best NLL/KL diagnostic; denser than production L0 constraint, cannot qualify while L0>32. |
| C | 40 | Feasible NLL<10/KL<.2 region with highest final training utilization; test fidelity versus dictionary quality. |
| D | 38 | Best feasible lower-width<=8192 reference; test useful lower-cost capacity tradeoff. |
| E | 118 | Feasible BatchTopK alternative with>=95% final training utilization; explicit architecture/quality question, not controlled superiority. |

| trial_number | architecture | d_sae | k | batch_size | lr | weight_decay | mean_l0 | relative_delta_nll_pct | kl_base_to_patched | final_training_corpus_dictionary_utilization |
|---|---|---|---|---|---|---|---|---|---|---|
| 140 | topk | 32768 | 32 | 4096 | 0.0006428410581165 | 1.0790824772585708e-05 | 32.0 | 7.962592490643146 | 0.1585804124133574 | 0.802337646484375 |
| 150 | topk | 32768 | 64 | 4096 | 0.0004216645712115 | 0.0 | 64.0 | 5.612022553579664 | 0.1210957948342184 | 0.861724853515625 |
| 40 | topk | 16384 | 32 | 8192 | 0.0008272446989099 | 0.0003464929857299 | 32.0 | 9.84894633302929 | 0.1759094460157939 | 0.985107421875 |
| 38 | topk | 8192 | 32 | 4096 | 0.0010791567785581 | 0.0007484328251895 | 31.97648377911866 | 10.95313578605419 | 0.1888632228656206 | 0.9705810546875 |
| 118 | batchtopk | 4096 | 32 | 1024 | 0.0002926580678991 | 0.0 | 31.89180177920717 | 14.568071847315878 | 0.2242875104402628 | 0.99951171875 |

### Checkpoint Continuation Audit

Historical selected payloads contain weights,optimizer,architecture/controller buffers,coverage permutation/cursor/epochs,NumPy Generator/Python/TorchCPU/CUDA RNG,normalization,cumulative firing,counters,protocol andbackbone fingerprints. Original payload lacks explicit mode/seenbitmap/clipped count; explicittrainmode applies,exactcoverage derives unique exposure,clipping count recovers from saved fraction. Constant schedule verified; no missing scheduler is inferred as an active schedule. Continue actual saved snapshot; do not claim restoration of a hypothetical pre-evaluation historical state. Existing forward projects decoder parameters, so new evaluations use clones and preserved RNG. New recovery payloads include explicitmode,counter/provenance/schema.

### Continuation Validation

CPU synthetic allTopK/BatchTopK/JumpReLU crosses two coverage epochs and exactly matches params,optimizer,controller,samples,RNG/counters. Actual140 GPU16steps versus8+save/destroy/reload+8:all state maxdifferences0,lossdifference0,samplesexact,paired same-process NLLdifference0 andidentity0. Final33,619,968tokens/8208updates;10.010s,peak3.505GiB. Separate-process actualnohup closedstdin smoke:SIGTERM STOPPED,then2updates resumed; total5additionalupdates; parameters/optimizer/sampler/firing/allRNG maxdifference0 against uninterrupted separate process. PID/status/lock/evaluation verified. Strict cross-process backbone bitwise reproducibility remains unresolved and was not claimed. Initial resume attempt correctly rejected transient16%GPU utilization after process exit; passed unchanged guard after idle. Failed log preserved.

### Extended-Training Experimental Design

Hypothesis:extra training may improve fidelity; no predicted favorable outcome. Exact original per-finalist architecture/lr/batch/wd/normalization/dataset/seeds and reconstruction objective fixed. Tokenmilestones50,331,648/67,108,864/100,663,296/134,217,728/201,326,592/268,435,456; source33,554,432. Default allfive stage67,108,864,each additional33,554,432. Frozen32development evaluated at every milestone; full256 sweepvalidation at67,108,864/134,217,728/268,435,456; full1,361,206-residue dictionary each milestone. Cloned evaluation does not mutate trainingstate. No arbitrary favorable-result stopping/checkpoint selection. Immutable source checkpoints never overwritten.

### Convergence Results

NOT RUN. Short restore/smoke training validates infrastructure and cannot establish a convergence trajectory or plateau. Figure5 deliberately not generated. Launcher ready following actualsmokes,fulltests andsource/designhashchecks; no productioncampaign started.

### Optimization-Step and Batch-Size Controls

Fresh seed42/data42 using source140 settings except explicitbatch contrast; fixed8development references. Noaccumulation or microbatch substitution. Initialization/combined sample stream equal for equal-token pair (hashidentical).

| condition | batch_size | optimizer_updates | processed_tokens | relative_delta_nll_pct | kl_base_to_patched | nmse | final_training_corpus_dictionary_utilization | training_wall_seconds |
|---|---|---|---|---|---|---|---|---|
| b1024_u256 | 1024 | 256 | 262144 | 84.49678492546082 | 1.0847308710217476 | 0.3006903789937496 | 0.3040771484375 | 4.687179062515497 |
| b4096_u64 | 4096 | 64 | 262144 | 101.64560174942017 | 1.3802053928375244 | 0.7854068651795387 | 0.44317626953125 | 3.012839321047068 |
| b4096_u256 | 4096 | 256 | 1048576 | 59.70364925265312 | 0.7038721414282918 | 0.2021215381100773 | 0.425933837890625 | 12.116266779601574 |

Equal262,144tokens:1024×256 yields84.50% versus4096×64 yields101.65%. Equal256updates:4096batch yields59.70% but4×token exposure. Both contrasts are short undertrained local evidence, not converged architecture/batch superiority. Baselines and masks paired identically. Sequence CIs in artifacts are extremely wide (n8); no downstream qualification inferred.

### Dictionary Utilization Diagnostics

Recomputed all200 final-snapshot count metrics from canonical NPZ;allreconcile. Inactive=count0;rare=1–9; supported≥10;categories disjoint/exhaustive. Final counts use fixed parameters,full1,361,206 training residues/5136proteins,whole-protein CLM inferencepooling,exclude four specials. Validation-unobserved is not global death; cumulative optimizer firing is historical exposure only. Selected prevalence and conditional magnitudes exported; a separate descriptive negligibleconditionalmagnitude≤1e-6 count never changes qualification. Trial140 cumulativeutil1.0 versus finalutil.802338,inactive.197662,rare.230316,validationutil.590271. Snapshot metrics show lost final support despite cumulative exposure, not proven mechanism/semantic absorption. No measured extended-budget dynamics. Future isolated tied-initialization/AuxK or resampling experiments may test persistent inactivity; none included in frozen continuation. Gao etal. [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) motivates tied initialization/AuxK but does not establish transfer to this protein SAE.

### Seed Replication

NOT RUN for expanded-corpus finalists. Conditional seeds42/43/44,dataorder42 protocol frozen; lock budget/candidates after convergence,report allseedmean/SD/range separately from sequencebootstrapCI. Prior pilot replication is historical evidence only, not evidence for these dictionaries. No matched feature-ID interpretation across seeds.

### Behavior-Aware Training Investigation

PARTIAL feasibility; productiondisabled. Installed MemoryOptimizedGroupedGLU.backward requires input/expert-weight grad flags and rejects frozen expertweights. Installed ordinary GroupedGLU uses grouped_gemm.ops.GroupedGemm, whose backward computes only requested gradients. Supported moe_memory_optimized=False branch tested isolated,without editing upstream/sourcepackages or unfreezing backbone. Nativebackendmaxlogitdifference0;identity0;2benignreferences/366residuetargets;finite nonzeroSAEgrads(max.2234086);jointversus residue-weighted accumulationgraddifference0;oneAdamWstep/save/reloadstate difference0;backbonehashpreserved;2.222s,peak0.873GiB. Initialpreflightmissinggpuargumentfailed beforemodel load;failurepreserved andcorrected. Crucially,Sprint4fixture KLused same-inputmask; new fixture useslogits[:-1]/mask[1:] aligned targets with analyticalgradientregression. Historicalfailedfixtureunchanged. No claims of long-run stability,precision equivalence,budgetequivalence,seedrobustness or recoveryvalidatedbehavior-awaretraining. Frozen MSEcontinuation backend/objective unchanged.

### Sequence-Level Behavioral Heterogeneity

Same256proteins/256clusters,67,783 targets perselectedscreening candidate; no outcomes rerun, no difficultproteins excluded. Relativeandabsolute NLL,KL,baselineNLL,length,benignfamily support exported;familygroups n≥5 descriptive only. Sequence- rather than token-independent uncertainty already in canonical artifacts. Selected tails:

| trial_number | n_sequences | relative_nll_degradation_pct_q0.5 | relative_nll_degradation_pct_q0.95 | relative_nll_degradation_pct_q1 | fraction_relative_nll_ge10 | fraction_relative_nll_ge50 |
|---|---|---|---|---|---|---|
| 38.0 | 256.0 | 6.37446665763855 | 38.8615427017212 | 92.59765625 | 0.32421875 | 0.02734375 |
| 40.0 | 256.0 | 6.132068872451782 | 32.550339698791504 | 87.65548706054688 | 0.3046875 | 0.01953125 |
| 118.0 | 256.0 | 9.5167818069458 | 46.7987585067749 | 92.97604370117188 | 0.47265625 | 0.046875 |
| 140.0 | 256.0 | 4.535109758377075 | 30.03768253326416 | 87.62285614013672 | 0.203125 | 0.01953125 |
| 150.0 | 256.0 | 2.8750723600387573 | 23.26358699798584 | 63.413124084472656 | 0.13671875 | 0.00390625 |

Trial14095thpercentile30.04%,maximum87.62%,20.31%ofsequences≥10%degradation. Trial15095th23.26%,maximum63.41%. BaselineNLL denominator can amplify relative ratios; absolute changes shown alongside. Spearman correlations with baselineNLL,length,NMSE,cosine/error are descriptive, not mechanism proofs; see sequence_associations.csv. No retrospective sequence/family filtering.

### Independent Confirmation

NOT RUN. Reserved368 internal benign proteins remain unaccessed for outcomes. Architecture/hyperparameters/budget/checkpoint selection/normalization/metrics/thresholds and>=3seeds must lock first. This reserved partition is internal, not genuinely external confirmation.

### Production Qualification

No candidate qualifies. Original strictmean<5% unchanged; upperCI<5,KL≤.05,top1≥.85,L016–32,EV≥.95,finalutil≥.95/inactive≤.05,exactidentity,verifiedhook,frozenbackbone,>=3seeds andindependentconfirmation evaluated separately. Full table:`figures/20261211/sprint5/plot_data/production_requirements.csv`; geometric/observational feature interpretation andcausalcontrol are not inferred from fidelity. CurrentqualitygateQBLOCKED.

### Scientific Validation Gates

| gate | status | evidence |
|---|---|---|
| A | PASS | Retained verified tuple6=block5out/block6in and live/cache equivalence |
| B | PASS | Exact identity in new paired validation and isolated backend fixture |
| C | FAIL | All200 screening candidates fail strict5% point target; longer budgets NOT RUN |
| D | PASS | Signed next-token scoring retained; new analytical differentiable KL alignment test passes |
| E | PARTIAL | Cluster-disjoint internal data; no untouched external confirmation |
| F | BLOCKED | No protease steering/generation/causal promotion |
| G | PASS | Paired same-process protocol retained; strict cross-process backbone equality unresolved |
| H | PASS | Prior matched conventional controls retained within old training-domain scope; new-domain baselines NOT RUN |
| I | PASS | Completed equal-token bounded screening reconciles; not convergence |
| J | PARTIAL | Measured L0 and final activity audited; no candidate meets combined quality |
| K | NOT RUN | Finalist replication/locked confirmation not completed |
| L | PASS | Frozen study read-only; all records/checkpoint hashes reconcile |
| M | PASS | New nohup/closedstdin/PID/SIGTERM/reload/evaluation smoke passes |
| N | PASS | Frozen conservative benign corpus and boundaries retained; preferred scale not met |
| O | PASS | Prior cache provenance/integrity retained; no new extraction or payload changes |
| P | PARTIAL | Screening budget evidence retained; adequacy/convergence unestablished |
| Q | BLOCKED | Combined production targets unmet; seeds and independent confirmation absent |
| R | PASS | 200 source records/objectives/constraints/checkpoints reconcile;0 discrepancies |
| S | PASS | Five contrasting finalists frozen before new training outcomes |
| T | PASS | CPU3architecture exact; actual140 GPU and separate-process stop/resume state exact |
| U | NOT RUN | Long behavioral convergence campaign prepared but not launched |
| V | NOT RUN | Expanded-corpus finalist independent seeds conditional on locked budget |
| W | NOT RUN | Reserved368 final outcomes remain untouched |

### Figures Generated

| figure_number | title | status | output_paths |
|---|---|---|---|
| 1 | complete_sweep | COMPLETE | figures/20261211/sprint5/01_complete_sweep.pdf;figures/20261211/sprint5/01_complete_sweep.svg;figures/20261211/sprint5/01_complete_sweep.png |
| 2 | hyperparameter_associations | COMPLETE | figures/20261211/sprint5/02_hyperparameter_associations.pdf;figures/20261211/sprint5/02_hyperparameter_associations.svg;figures/20261211/sprint5/02_hyperparameter_associations.png |
| 3 | finalist_selection | COMPLETE | figures/20261211/sprint5/03_finalist_selection.pdf;figures/20261211/sprint5/03_finalist_selection.svg;figures/20261211/sprint5/03_finalist_selection.png |
| 4 | continuation_validation | COMPLETE | figures/20261211/sprint5/04_continuation_validation.pdf;figures/20261211/sprint5/04_continuation_validation.svg;figures/20261211/sprint5/04_continuation_validation.png |
| 5 | behavioral_convergence | NOT RUN | nan |
| 6 | dictionary_snapshot_diagnostics | COMPLETE | figures/20261211/sprint5/06_dictionary_snapshot_diagnostics.pdf;figures/20261211/sprint5/06_dictionary_snapshot_diagnostics.svg;figures/20261211/sprint5/06_dictionary_snapshot_diagnostics.png |
| 7 | optimizer_step_controls | COMPLETE | figures/20261211/sprint5/07_optimizer_step_controls.pdf;figures/20261211/sprint5/07_optimizer_step_controls.svg;figures/20261211/sprint5/07_optimizer_step_controls.png |
| 8 | expanded_seed_replication | NOT RUN | nan |
| 9 | sequence_heterogeneity | COMPLETE | figures/20261211/sprint5/09_sequence_heterogeneity.pdf;figures/20261211/sprint5/09_sequence_heterogeneity.svg;figures/20261211/sprint5/09_sequence_heterogeneity.png |
| 10 | production_qualification | COMPLETE | figures/20261211/sprint5/10_production_qualification.pdf;figures/20261211/sprint5/10_production_qualification.svg;figures/20261211/sprint5/10_production_qualification.png |

Eight setsPDF/SVG/300dpiPNG;plotdata+reproduciblescript inmanifest. Figure5convergence and8expandedseedsNOTRUN,notfabricated. Figure6is screeningfinal-snapshotcomparison,not extendedtrainingdynamics. Whitebackground,consistentcolorblindpalette,panellabels. QualificationtablePNG visuallyinspected.

### Code and Infrastructure Changes

Added:`analysis/pareto.py`, `analysis/sprint5_audit.py`, `analysis/sprint5_behavior_aware.py`, `analysis/sprint5_continuation_validation.py`, `analysis/sprint5_diagnostics.py`, `analysis/sprint5_figures.py`, `analysis/sprint5_finalize.py`, `analysis/sprint5_launcher_smoke.py`, `analysis/sprint5_selection.py`, `analysis/sprint5_step_controls.py`, `analysis/sprint5_summary.py`, `scripts/launch_sprint5_convergence.sh`, `tests/test_sprint5.py`, `topk_sae/sweeps/continuation.py`, `topk_sae/sweeps/finalist_campaign.py`. Modifiedonlyroot.gitignorefor narrowcompactsummaryexceptions andappendtodayreport. Historicalscreening,ProGen3submodule,dependencies,caches andstudies unchanged. Sharedmath/metrics/checkpoint/sampler/evaluationhelpers reused. Full diff/source hashes recorded inmanifests.

### Tests and Reproducibility

Baseline99passed/23warnings;focusednew11passed/2warnings;finalfull110passed/23warnings. Commands use `/home/svs25/.conda/envs/sae/bin/python` with`PYTHONPATH=$PWD/results/20261210/sprint4/runtime_packages`;pytestbaseline/afterlogs preserved. Lastfullcommand:`python -m pytest -q`;bash-nlauncherPASS;CSV-only`python -m analysis.sprint5_summary --verify-only`PASS200rows/A–G. No warning suppression. TwoFlashAttention deprecatedAMPdecorators andOptunaexperimental APIs/metricnames plus ask/tell-heartbeat warning are dependency/API notices,not failed assertions. Explicit process/lock/status checks remain necessary because ask/tell heartbeat is not Study.optimize-managed. Old threewarningtypes were not silently removed. BaseOptunametadata/importdiscrepancy avoided bytask-localcoherent4.5.0;nocorepackageupdates. Deterministicseed42,constantlr,TF32off,CUDAworkspace:4096:8 recorded;float32SAE/bf16backbone,tuplesix,train-onlynormalization/frozenmasks unchanged.

Reproductionsequence: `python -m analysis.sprint5_audit` (immutableDB/checkpointaudit), `python -m analysis.sprint5_summary`, `python -m analysis.sprint5_diagnostics`, `python -m analysis.sprint5_figures`. Frozen selection script refusesoverwrite. Completed GPUfixtures are not needed to regenerate measured tables andfigures;theircommandsare documented in experimentmanifest andlogs. Do notrerunfixtureintoexistingpath orlaunchlongtrainingjusttoconfirmoutputs.

### Computational Resources

Coltrane,GPU7UUID`GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c`;CUDAenabledTorch2.5.1+cu124 verified. Otherusers'GPUjobs untouched;no concurrentlargeGPUjobs. MeasuredGPUrestore10.01s/3.505GiB;shortcontroltrainingtotal19.816s(max3.505GiB),eachfulltrainingdictionarysnapshotabout11s;backendfixture2.22s/.873GiB. Currentdisk~898GiBfree(initialsourcevolumecapacity14TiB). Next67.11Mstageestimated24.5minplusI/O/loading/contention;estimateNOTactualconvergenceruntime.20GiBfree-spaceguard;sourceSHAandprotocolhashchecked. FullresourceJSONrecordsincludingfrozeninputfingerprints.

### Launch and Resume Commands

NOT EXECUTED longstage. Exactuserlaunch:

```bash
cd /home/svs25/SAE
RUN_DIR="$PWD/results/20261211/sprint5/convergence"
nohup bash "$PWD/scripts/launch_sprint5_convergence.sh" \
  --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c \
  --through-tokens 67108864 >> "$RUN_DIR/campaign.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/campaign.pid"
```

Monitor`tail -f "$RUN_DIR/campaign.log"`, `cat "$RUN_DIR/status.json"`, `ps -p "$(cat "$RUN_DIR/campaign.pid")" -o pid,etime,args`, `nvidia-smi -i 7`. VerifyPIDcommand/statusbefore`kill -TERM "$(cat "$RUN_DIR/campaign.pid")"`;waitSTOPPEDandrepeatidenticallaunchtoresume. NewlauncherchecksactualidleGPU7,exclusivewriterlock,environment/source/protocolhashes;writesatomicstatusandperiodiccheckpoint. Seeconvergence/README.mdforfullcommands/latertargets. Completionappendsactualresearchdate,neverrewritesearlierreport.

### Blockers and Limitations

No convergence evidence,expandedseedrobustness,externalconfirmationorproductionqualification. Screeningvalidationusedadaptivelyforsuggesting/selectingtrials;itsCIisnotconfirmatory. Longtrainingcannotbeassumedtoimprove5%/dictionarytargets. Lower-ratio-of-aggregateNLLcannotreplaceprimarymeansequence-ratioestimand. Oldcrossprocessbackbone1e-6reproducibilityunresolved;exactSAEcheckpointrestorationdoesnotresolveit. Behaviorbackendfixtureonlypartial. Originalcacheslackexactextractioncommitmetadata,retainpreviousnumericalcompatibilityverification. No new feature atlas/crossseedsemanticcorrespondence untilfidelityprerequisites.

### Research Conclusions and Immediate Next Steps

RetainfrozenTopK/BatchTopKfinalistsforcontrolledstage67.11M. Compareallfiveequal-budgetdevelopmentandprescribed256validationoutcomes,includingtailsandfinaldictionarysupport,beforefurtherbudgetdecisions. Source150densebenchmarkcannotqualifyatL064. Ifimprovementcontinues,executeprespecified134.22M/268.44Mstagesratherthannewbroadsearch. Lockprotocolthenreplicateallpromisingcandidatesseeds42/43/44;onlythenreservedinternalconfirmation. InvestigateAuxK/dictionarysupportorbehavior-awareobjectiveinseparatelyfrozencontrolledexperimentsifneeded,notashiddenchangestocontinuation. No favorableoutcomeorarchitecture replacementclaimed.

### Git-Trackable Scientific Summaries

`results/summaries/optuna_20261210_large_corpus/trials_summary.csv`, `results/summaries/optuna_20261210_large_corpus/architecture_summary.csv`, `results/summaries/optuna_20261210_large_corpus/training_curve_summary.csv`, `results/summaries/optuna_20261210_large_corpus/dictionary_quality_summary.csv`, `results/summaries/optuna_20261210_large_corpus/README.md`, `results/summaries/optuna_20261210_large_corpus/pareto_fronts.csv`, `results/summaries/optuna_20261210_large_corpus/constraint_summary.csv`, `results/summaries/optuna_20261210_large_corpus/hyperparameter_importance.csv`, `results/summaries/optuna_20261210_large_corpus/best_configurations.json`. All9compactfilesnormalgitcheck-ignoreverificationPASS;noDB/checkpoint/tensorpayloadforceadded;sourceDBandruntimeoutputsremainignored. CSV-onlyfrontiersreproduciblewithoutbackbone/checkpoints/Optunastorage. Scientificcode/reports/compactsummarypreparedforreview,nocommit/push.

### Historical Artifact Integrity

PASS:3931historicalpathscheckedafterimplementation;allunchangedexceptallowedappendtotodayreport,whoseoriginal8421-byteprefixSHA256`f29565589e13fe6dbca5c17d54c86d1c1f811ac2e32ff5e1ca4316332f67475b`matches. DBhashunchanged;all200selectedcheckpointSHAverifiedduringaudit. Largeactivationpayloadexistingintegritymetadata+size/mtimeusedtoavoidredundantmassivehash. OriginalDec9/10reportsandstatuspreserved. Noreset/discard/commit/push/forceadd.

### Artifact Manifest

`results/20261211/sprint5/manifests/experiment_manifest.csv` listsexplicitexperimentstatesincludingfailedattempts;`artifact_manifest.csv`listsnewoutputsandpurposes;`historical_before.json`/`historical_after.json`preserveintegrityevidence;`scientific_gates.csv`recordsA–W;`source_fingerprints.json`andconvergence/readiness.jsonrecordsourcehashes;figures/20261211/sprint5/figure_manifest.csvrecordsscientificpurpose,realinput,script,output,interpretationandlimitationsforeachfigure. Runtimepayloadsignoredandnotcommitted.


### Closing Validation and Handoff

The final complete suite passed **110 tests with 23 warnings**. Baseline was 99 tests with the same 23 warnings. No warnings were suppressed. The warnings concern upstream deprecated AMP decorators, Optuna experimental APIs, and heartbeat use with ask/tell. The launchers use explicit process and lock checks; the heartbeat warning must not be interpreted as proof of automatic dead-writer recovery.

All five selected dictionaries now have per-feature count, prevalence, conditional magnitude, encoder norm, and decoder norm tables in `results/20261211/sprint5/dictionary_diagnostics/trial_NNNN_feature_diagnostics.csv`. No encoder or decoder directions have zero norm. Decoder norms range approximately 0.99999986–1.00000013. Encoder median norms are 0.46228 (140), 0.49639 (150), 0.62901 (40), 1.05269 (38), and 1.08226 (118). Sampled decoder nearest-direction cosine medians range 0.20207–0.23440. These geometric summaries do not establish semantic redundancy, feature absorption, splitting, or polysemanticity. The new norm analysis reads existing checkpoints; it performs no extraction or training.

The scientific result remains negative against the original criterion: no screened candidate has less than 5% mean sequence relative NLL degradation. Trial 150 achieves 5.6120% but is too dense (L0 = 64). Trial 140 achieves 7.9626% at L0 = 32 and has only 80.23% final training dictionary utilization. The selected alternatives test utilization and width trade-offs rather than rescue either conclusion.

The long campaign is **READY, NOT LAUNCHED**. Expanded finalist seed replication and reserved final confirmation are **NOT RUN**. Causal promotion remains **BLOCKED**. The verified command, stop/resume instructions, source and design hash checks, and resource estimate are in `results/20261211/sprint5/convergence/README.md`. GPU 7 was idle at the closing check. All historical files are unchanged; the original 8,421 bytes of today's report remain an exact prefix. No commit, push, reset, discard, or force-add was performed.
