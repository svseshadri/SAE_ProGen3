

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


<!-- Sprint5 milestone trial140 tokens50331648 source47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial140; total tokens50331648; exact source checkpointSHA47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0140/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9583229832351208,
    "delta_nll": 0.13906323119590525,
    "mse": 0.9316552402451634,
    "nmse": 0.03694562561577186,
    "explained_variance": 0.9440622124820948,
    "reconstruction_cosine": 0.9652361311018467,
    "kl_base_to_patched": 0.16747063997900113,
    "top1_agreement": 0.716947216540575,
    "topk_set_overlap": 0.8082304317504168,
    "entropy_difference": 0.1410160932719009,
    "absolute_delta_nll": 0.14087404978636187,
    "relative_delta_nll_ci_low": 5.435990206507268,
    "relative_delta_nll_ci_high": 18.807227652223073,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2466137371957302,
    "reconstruction_forward_seconds": 1.2835930064320564,
    "reconstruction_inference_overhead_seconds": 0.03697926923632622,
    "relative_delta_nll_pct": 11.273573448648676,
    "mean_l0": 32.0,
    "activation_density": 0.0009765625,
    "validation_dictionary_utilization": 0.55657958984375,
    "validation_unobserved_feature_fraction": 0.44342041015625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.92046369984746,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9658884425250267,
    "token_weighted_kl": 0.16492992902489695,
    "relative_of_sequence_aggregate_nll_pct": 7.643947247550426,
    "mean_l1_activation": 40.52083434338929,
    "conditional_nonzero_activation_magnitude": 1.2662760732309153,
    "high_frequency_validation_latent_fraction": 0.000152587890625,
    "reconstruction_bias_l2": 0.7109232474824994,
    "relative_error_l2": 0.18931875191628933,
    "reconstruction_norm_ratio": 0.9692291505634785,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15622146129608155,
    "relative_error_median": 0.24609878659248352,
    "relative_error_p95": 0.3764447748661041,
    "kl_ci_low": 0.12149723018956138,
    "kl_ci_high": 0.21836177444056373,
    "worst_sequence_relative_nll_pct": 98.53361511230469,
    "worst_sequence_kl": 0.6073015332221985,
    "sampled_decoder_nearest_cosine_median": 0.2330995798110962,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.743988037109375,
    "final_training_corpus_dead_feature_fraction": 0.256011962890625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.145538330078125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0001220703125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 11.048616809770465,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 12288,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "4b365a29b8be297de4d0617ce89bd12ce94c02f02577ac45550e44727df4918e",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.0,
      0.0
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial140 tokens67108864 source47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial140; total tokens67108864; exact source checkpointSHA47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0140/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9546221755445004,
    "delta_nll": 0.1353624469593342,
    "mse": 0.9175091544166207,
    "nmse": 0.03641259827418253,
    "explained_variance": 0.9449928961694241,
    "reconstruction_cosine": 0.9654228072613478,
    "kl_base_to_patched": 0.16191451859776862,
    "top1_agreement": 0.7205055160447955,
    "topk_set_overlap": 0.8133261390030384,
    "entropy_difference": 0.12368261053052265,
    "absolute_delta_nll": 0.14013838676692103,
    "relative_delta_nll_ci_low": 5.420250799891074,
    "relative_delta_nll_ci_high": 18.50186570538789,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2635743226855993,
    "reconstruction_forward_seconds": 1.2920455504208803,
    "reconstruction_inference_overhead_seconds": 0.02847122773528099,
    "relative_delta_nll_pct": 11.077214555582032,
    "mean_l0": 31.986347275660915,
    "activation_density": 0.0009761458519183629,
    "validation_dictionary_utilization": 0.576263427734375,
    "validation_unobserved_feature_fraction": 0.423736572265625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.964483579620719,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9626559036399762,
    "token_weighted_kl": 0.15888758854004473,
    "relative_of_sequence_aggregate_nll_pct": 7.440523424599437,
    "mean_l1_activation": 40.347230511414764,
    "conditional_nonzero_activation_magnitude": 1.2613891221682514,
    "high_frequency_validation_latent_fraction": 0.00018310546875,
    "reconstruction_bias_l2": 0.796284149446206,
    "relative_error_l2": 0.18787062214687467,
    "reconstruction_norm_ratio": 0.9700800962746143,
    "l0_min": 25.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15548019409179686,
    "relative_error_median": 0.24490568041801453,
    "relative_error_p95": 0.3767871379852295,
    "kl_ci_low": 0.1180405277875252,
    "kl_ci_high": 0.2095059396342549,
    "worst_sequence_relative_nll_pct": 97.63665771484375,
    "worst_sequence_kl": 0.536743700504303,
    "sampled_decoder_nearest_cosine_median": 0.2359791100025177,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.739898681640625,
    "final_training_corpus_dead_feature_fraction": 0.260101318359375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.1063232421875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00018310546875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 12.351676663383842,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "32682754f38d6648e4b520e16bbda55ca509984b6972c2e88fc0118fb33b47ca",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.986347275660915,
      -0.013652724339085154
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7320184037089348,
    "delta_nll": 0.0923244835969399,
    "mse": 0.7557755298912525,
    "nmse": 0.029918575131887337,
    "explained_variance": 0.9539061242248863,
    "reconstruction_cosine": 0.972435382893309,
    "kl_base_to_patched": 0.14661536683161103,
    "top1_agreement": 0.761327768675983,
    "topk_set_overlap": 0.8297795976977795,
    "entropy_difference": 0.08173238379009717,
    "absolute_delta_nll": 0.09901565311588456,
    "relative_delta_nll_ci_low": 5.540658328520658,
    "relative_delta_nll_ci_high": 8.17850495726161,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.919663829728961,
    "reconstruction_forward_seconds": 10.219345873221755,
    "reconstruction_inference_overhead_seconds": 0.29968204349279404,
    "relative_delta_nll_pct": 6.8043081554205855,
    "mean_l0": 31.985291297227917,
    "activation_density": 0.0009761136260140356,
    "validation_dictionary_utilization": 0.643310546875,
    "validation_unobserved_feature_fraction": 0.356689453125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 31.102541087195277,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7289982614686328,
    "token_weighted_kl": 0.1448186517307853,
    "relative_of_sequence_aggregate_nll_pct": 5.630592428160649,
    "mean_l1_activation": 42.531860281327454,
    "conditional_nonzero_activation_magnitude": 1.3297318409919743,
    "high_frequency_validation_latent_fraction": 0.00018310546875,
    "reconstruction_bias_l2": 0.3934452082965318,
    "relative_error_l2": 0.17095543755567633,
    "reconstruction_norm_ratio": 0.9777694302611053,
    "l0_min": 25.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14119235873222352,
    "relative_error_median": 0.2174256592988968,
    "relative_error_p95": 0.3397481262683868,
    "kl_ci_low": 0.13227175119686763,
    "kl_ci_high": 0.16175231304137014,
    "worst_sequence_relative_nll_pct": 83.10701751708984,
    "worst_sequence_kl": 0.838074266910553,
    "sampled_decoder_nearest_cosine_median": 0.2359791100025177,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.739898681640625,
    "final_training_corpus_dead_feature_fraction": 0.260101318359375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.1063232421875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00018310546875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 12.351676663383842,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "32682754f38d6648e4b520e16bbda55ca509984b6972c2e88fc0118fb33b47ca",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.985291297227917,
      -0.014708702772082916
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial150 tokens50331648 source89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial150; total tokens50331648; exact source checkpointSHA89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0150/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.918333761394024,
    "delta_nll": 0.09907403714896645,
    "mse": 0.7157383570447564,
    "nmse": 0.028393951040925458,
    "explained_variance": 0.956918241456151,
    "reconstruction_cosine": 0.9731944277882576,
    "kl_base_to_patched": 0.12337480299174786,
    "top1_agreement": 0.7558526396751404,
    "topk_set_overlap": 0.8349975645542145,
    "entropy_difference": 0.10408381135493983,
    "absolute_delta_nll": 0.10277853017032612,
    "relative_delta_nll_ci_low": 3.9553629022906533,
    "relative_delta_nll_ci_high": 12.879360883636394,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.248059619218111,
    "reconstruction_forward_seconds": 1.2856677863746881,
    "reconstruction_inference_overhead_seconds": 0.03760816715657711,
    "relative_delta_nll_pct": 7.960143968928605,
    "mean_l0": 64.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.7391357421875,
    "validation_unobserved_feature_fraction": 0.2608642578125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.911800965666771,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9281567575855498,
    "token_weighted_kl": 0.12207495013178615,
    "relative_of_sequence_aggregate_nll_pct": 5.445843194651812,
    "mean_l1_activation": 52.08131528193651,
    "conditional_nonzero_activation_magnitude": 0.813770551280258,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.5758413582700133,
    "relative_error_l2": 0.16602849285118282,
    "reconstruction_norm_ratio": 0.974670834839344,
    "l0_min": 64.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.1384458750486374,
    "relative_error_median": 0.21686328947544098,
    "relative_error_p95": 0.3306605577468872,
    "kl_ci_low": 0.09374712007120252,
    "kl_ci_high": 0.15657232479425143,
    "worst_sequence_relative_nll_pct": 64.02195739746094,
    "worst_sequence_kl": 0.3436167538166046,
    "sampled_decoder_nearest_cosine_median": 0.23013561964035034,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.844757080078125,
    "final_training_corpus_dead_feature_fraction": 0.155242919921875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.07904052734375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00048828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.513600004836917,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 12288,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "45b430da8b0a237e5371c5376b34282230259adaef5ce1f0d955fe697e33abc7",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -48.0,
      32.0
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial150 tokens67108864 source89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial150; total tokens67108864; exact source checkpointSHA89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0150/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9139924850314856,
    "delta_nll": 0.09473275056797092,
    "mse": 0.7187918433919549,
    "nmse": 0.028514512727269903,
    "explained_variance": 0.9568061996251345,
    "reconstruction_cosine": 0.9732321333140135,
    "kl_base_to_patched": 0.12013928673695773,
    "top1_agreement": 0.7533559873700142,
    "topk_set_overlap": 0.8330432958900928,
    "entropy_difference": 0.09694157932244707,
    "absolute_delta_nll": 0.09798553471347304,
    "relative_delta_nll_ci_low": 3.944167180850036,
    "relative_delta_nll_ci_high": 12.1966843992348,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.244147976860404,
    "reconstruction_forward_seconds": 1.2826303020119667,
    "reconstruction_inference_overhead_seconds": 0.03848232515156269,
    "relative_delta_nll_pct": 7.6385896501942625,
    "mean_l0": 64.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.76141357421875,
    "validation_unobserved_feature_fraction": 0.23858642578125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.900621199980378,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9238229582752708,
    "token_weighted_kl": 0.11920041063923213,
    "relative_of_sequence_aggregate_nll_pct": 5.207214466011697,
    "mean_l1_activation": 52.00839356499007,
    "conditional_nonzero_activation_magnitude": 0.8126311494529699,
    "high_frequency_validation_latent_fraction": 0.000579833984375,
    "reconstruction_bias_l2": 0.5426804682745513,
    "relative_error_l2": 0.16635270603001118,
    "reconstruction_norm_ratio": 0.9754720013588667,
    "l0_min": 64.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.1382843554019928,
    "relative_error_median": 0.21700209379196167,
    "relative_error_p95": 0.3306256115436554,
    "kl_ci_low": 0.09173828315688297,
    "kl_ci_high": 0.15141245062695816,
    "worst_sequence_relative_nll_pct": 57.72908020019531,
    "worst_sequence_kl": 0.3369620144367218,
    "sampled_decoder_nearest_cosine_median": 0.23063120245933533,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.85845947265625,
    "final_training_corpus_dead_feature_fraction": 0.14154052734375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.06292724609375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00067138671875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.306449687108397,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "be0f39f79e0d2306bfaa7328c3b1f90e97b85c4ad036c09068097d75561b4d28",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -48.0,
      32.0
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.710112341446802,
    "delta_nll": 0.07041841974218599,
    "mse": 0.5935431759571657,
    "nmse": 0.0234936270135222,
    "explained_variance": 0.963727023685351,
    "reconstruction_cosine": 0.9786281427368522,
    "kl_base_to_patched": 0.11568587476267567,
    "top1_agreement": 0.7859562720404938,
    "topk_set_overlap": 0.8481247206218541,
    "entropy_difference": 0.055100275562892875,
    "absolute_delta_nll": 0.07625691786857303,
    "relative_delta_nll_ci_low": 4.1989802232097535,
    "relative_delta_nll_ci_high": 6.265282341936835,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.973256362602115,
    "reconstruction_forward_seconds": 10.277059813961387,
    "reconstruction_inference_overhead_seconds": 0.303803451359272,
    "relative_delta_nll_pct": 5.211304302595863,
    "mean_l0": 63.99991148223006,
    "activation_density": 0.0019531222986520404,
    "validation_dictionary_utilization": 0.80548095703125,
    "validation_unobserved_feature_fraction": 0.19451904296875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 31.268657540902495,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7075704733955697,
    "token_weighted_kl": 0.11439492844438175,
    "relative_of_sequence_aggregate_nll_pct": 4.2946075855272365,
    "mean_l1_activation": 54.33894400663238,
    "conditional_nonzero_activation_magnitude": 0.8490471744124193,
    "high_frequency_validation_latent_fraction": 0.000579833984375,
    "reconstruction_bias_l2": 0.22439984057725176,
    "relative_error_l2": 0.15154059915221296,
    "reconstruction_norm_ratio": 0.9821106516756117,
    "l0_min": 61.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.12559699267148972,
    "relative_error_median": 0.19237589836120605,
    "relative_error_p95": 0.2989523500204085,
    "kl_ci_low": 0.10470687443887527,
    "kl_ci_high": 0.12724081091935205,
    "worst_sequence_relative_nll_pct": 67.29175567626953,
    "worst_sequence_kl": 0.677838146686554,
    "sampled_decoder_nearest_cosine_median": 0.23063120245933533,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.85845947265625,
    "final_training_corpus_dead_feature_fraction": 0.14154052734375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.06292724609375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00067138671875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.306449687108397,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "be0f39f79e0d2306bfaa7328c3b1f90e97b85c4ad036c09068097d75561b4d28",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -47.99991148223006,
      31.99991148223006
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial40 tokens50331648 source04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial40; total tokens50331648; exact source checkpointSHA04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0040/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9625259339809418,
    "delta_nll": 0.1432661939652462,
    "mse": 0.9728378765285015,
    "nmse": 0.03854905959451571,
    "explained_variance": 0.9416474997997284,
    "reconstruction_cosine": 0.9632006194442511,
    "kl_base_to_patched": 0.17822061452898197,
    "top1_agreement": 0.7110944157466292,
    "topk_set_overlap": 0.802784526720643,
    "entropy_difference": 0.1787214473588392,
    "absolute_delta_nll": 0.14399497291378793,
    "relative_delta_nll_ci_low": 6.080721379854367,
    "relative_delta_nll_ci_high": 18.66821655671519,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2382852025330067,
    "reconstruction_forward_seconds": 1.2635695859789848,
    "reconstruction_inference_overhead_seconds": 0.025284383445978165,
    "relative_delta_nll_pct": 11.568330115056597,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.8218994140625,
    "validation_unobserved_feature_fraction": 0.1781005859375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8610091730952263,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9708602857364825,
    "token_weighted_kl": 0.1760231576442896,
    "relative_of_sequence_aggregate_nll_pct": 7.874972574955722,
    "mean_l1_activation": 41.470631249418204,
    "conditional_nonzero_activation_magnitude": 1.2959572265443189,
    "high_frequency_validation_latent_fraction": 0.000244140625,
    "reconstruction_bias_l2": 0.6809178638940231,
    "relative_error_l2": 0.19362159678712487,
    "reconstruction_norm_ratio": 0.9661409724503756,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16507997810840608,
    "relative_error_median": 0.253858745098114,
    "relative_error_p95": 0.38256369829177855,
    "kl_ci_low": 0.13375915413635084,
    "kl_ci_high": 0.22660183289772248,
    "worst_sequence_relative_nll_pct": 92.4272232055664,
    "worst_sequence_kl": 0.5519310235977173,
    "sampled_decoder_nearest_cosine_median": 0.23056820034980774,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.924072265625,
    "final_training_corpus_dead_feature_fraction": 0.075927734375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0677490234375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 8.271162305027246,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 6144,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "7239c1678c66fcfbbd111cbf69cd7949196dae0aabdb692704891e7b3a5c8daa",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.0,
      0.0
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial40 tokens67108864 source04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial40; total tokens67108864; exact source checkpointSHA04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0040/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9549372531473637,
    "delta_nll": 0.13567753229290247,
    "mse": 0.9391272533684969,
    "nmse": 0.03723660483956337,
    "explained_variance": 0.9436762314289808,
    "reconstruction_cosine": 0.9644307903945446,
    "kl_base_to_patched": 0.17085070250323042,
    "top1_agreement": 0.7202955242246389,
    "topk_set_overlap": 0.807474048808217,
    "entropy_difference": 0.16204492431279505,
    "absolute_delta_nll": 0.1381360448722262,
    "relative_delta_nll_ci_low": 5.445398914138787,
    "relative_delta_nll_ci_high": 17.46810079188144,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2436472829431295,
    "reconstruction_forward_seconds": 1.2671749647706747,
    "reconstruction_inference_overhead_seconds": 0.023527681827545166,
    "relative_delta_nll_pct": 10.884069497114979,
    "mean_l0": 31.972942782673453,
    "activation_density": 0.001951473558512784,
    "validation_dictionary_utilization": 0.85467529296875,
    "validation_unobserved_feature_fraction": 0.14532470703125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.870677722617984,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9629878540762278,
    "token_weighted_kl": 0.16846929094456511,
    "relative_of_sequence_aggregate_nll_pct": 7.457842425168727,
    "mean_l1_activation": 41.228450173374085,
    "conditional_nonzero_activation_magnitude": 1.2894793717804516,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.6573457385537598,
    "relative_error_l2": 0.19010573206469417,
    "reconstruction_norm_ratio": 0.967538770288229,
    "l0_min": 21.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15876226127147675,
    "relative_error_median": 0.24867025017738342,
    "relative_error_p95": 0.3791122496128082,
    "kl_ci_low": 0.12564017703552963,
    "kl_ci_high": 0.21897819010773673,
    "worst_sequence_relative_nll_pct": 84.12364196777344,
    "worst_sequence_kl": 0.6127645373344421,
    "sampled_decoder_nearest_cosine_median": 0.2404208481311798,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9398193359375,
    "final_training_corpus_dead_feature_fraction": 0.0601806640625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.060546875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.613395927473903,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 8192,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "aefdb1cb9eebecbbfd9e3f7d1f19d07ee5e12c0807c5751d051aad68f0f6100f",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.972942782673453,
      -0.02705721732654709
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.74619871401228,
    "delta_nll": 0.10650479734846385,
    "mse": 0.7741180841112509,
    "nmse": 0.03063136196578853,
    "explained_variance": 0.9527910980395973,
    "reconstruction_cosine": 0.971683771116659,
    "kl_base_to_patched": 0.15268198654484877,
    "top1_agreement": 0.7521360538667068,
    "topk_set_overlap": 0.8272703951224685,
    "entropy_difference": 0.09946738804160304,
    "absolute_delta_nll": 0.1103733832479179,
    "relative_delta_nll_ci_low": 6.40055060355221,
    "relative_delta_nll_ci_high": 9.145901565989014,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.93128932826221,
    "reconstruction_forward_seconds": 10.148879710584879,
    "reconstruction_inference_overhead_seconds": 0.21759038232266903,
    "relative_delta_nll_pct": 7.7460508861968265,
    "mean_l0": 31.968694215363733,
    "activation_density": 0.0019512142465431966,
    "validation_dictionary_utilization": 0.88824462890625,
    "validation_unobserved_feature_fraction": 0.11175537109375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.965644732117653,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7431408674144355,
    "token_weighted_kl": 0.1508641675324273,
    "relative_of_sequence_aggregate_nll_pct": 6.495406898347557,
    "mean_l1_activation": 43.55589511059189,
    "conditional_nonzero_activation_magnitude": 1.3624546194213807,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.2946998467001902,
    "relative_error_l2": 0.17298744089202955,
    "reconstruction_norm_ratio": 0.9758675170596689,
    "l0_min": 21.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14634105563163757,
    "relative_error_median": 0.22129420936107635,
    "relative_error_p95": 0.3412367939949035,
    "kl_ci_low": 0.13785208669196436,
    "kl_ci_high": 0.1683735634158893,
    "worst_sequence_relative_nll_pct": 85.45124053955078,
    "worst_sequence_kl": 0.8413519263267517,
    "sampled_decoder_nearest_cosine_median": 0.2404208481311798,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9398193359375,
    "final_training_corpus_dead_feature_fraction": 0.0601806640625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.060546875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.613395927473903,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 8192,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "aefdb1cb9eebecbbfd9e3f7d1f19d07ee5e12c0807c5751d051aad68f0f6100f",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.968694215363733,
      -0.031305784636266765
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial38 tokens50331648 source55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial38; total tokens50331648; exact source checkpointSHA55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0038/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9975801892578602,
    "delta_nll": 0.17832046800140233,
    "mse": 1.0717379674315453,
    "nmse": 0.04229234263766557,
    "explained_variance": 0.9360061530023813,
    "reconstruction_cosine": 0.9604249466210604,
    "kl_base_to_patched": 0.20271613509976305,
    "top1_agreement": 0.7015786850824952,
    "topk_set_overlap": 0.7949692476540804,
    "entropy_difference": 0.21518712415127084,
    "absolute_delta_nll": 0.1783359317068971,
    "relative_delta_nll_ci_low": 7.7589048828042,
    "relative_delta_nll_ci_high": 22.04768938548659,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.25192248262465,
    "reconstruction_forward_seconds": 1.273520566523075,
    "reconstruction_inference_overhead_seconds": 0.021598083898425102,
    "relative_delta_nll_pct": 13.957877984328661,
    "mean_l0": 31.94725083778081,
    "activation_density": 0.0038998108932837903,
    "validation_dictionary_utilization": 0.9486083984375,
    "validation_unobserved_feature_fraction": 0.0513916015625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8992386236786842,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 2.0052201179737814,
    "token_weighted_kl": 0.20020894491202382,
    "relative_of_sequence_aggregate_nll_pct": 9.801814284997446,
    "mean_l1_activation": 42.242469123801506,
    "conditional_nonzero_activation_magnitude": 1.322256783167257,
    "high_frequency_validation_latent_fraction": 0.0028076171875,
    "reconstruction_bias_l2": 0.7236899002709541,
    "relative_error_l2": 0.2028672439046204,
    "reconstruction_norm_ratio": 0.9650948345661163,
    "l0_min": 17.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1733522742986679,
    "relative_error_median": 0.2613486051559448,
    "relative_error_p95": 0.3967274069786072,
    "kl_ci_low": 0.15365324657032034,
    "kl_ci_high": 0.2573523442893928,
    "worst_sequence_relative_nll_pct": 110.90391540527344,
    "worst_sequence_kl": 0.600419282913208,
    "sampled_decoder_nearest_cosine_median": 0.22826148569583893,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9761962890625,
    "final_training_corpus_dead_feature_fraction": 0.0238037109375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0098876953125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0028076171875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.976204559206963,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 12288,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "d3dd8c8eb00c5e44efd99289c4f4a2df53f89b017fab4888c23c7d4d628df43a",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.94725083778081,
      -0.05274916221918957
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial38 tokens67108864 source55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial38; total tokens67108864; exact source checkpointSHA55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0038/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9954380802810192,
    "delta_nll": 0.17617839184822515,
    "mse": 1.032793052494526,
    "nmse": 0.04084350244374946,
    "explained_variance": 0.9383567795157433,
    "reconstruction_cosine": 0.9611599333584309,
    "kl_base_to_patched": 0.1976845634635538,
    "top1_agreement": 0.699324069544673,
    "topk_set_overlap": 0.7979050204157829,
    "entropy_difference": 0.20861960446927696,
    "absolute_delta_nll": 0.17641494172858074,
    "relative_delta_nll_ci_low": 7.4857394971535545,
    "relative_delta_nll_ci_high": 22.746043826022646,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2471260875463486,
    "reconstruction_forward_seconds": 1.268609918653965,
    "reconstruction_inference_overhead_seconds": 0.021483831107616425,
    "relative_delta_nll_pct": 14.153679323848337,
    "mean_l0": 31.936825121012784,
    "activation_density": 0.003898538222779881,
    "validation_dictionary_utilization": 0.9742431640625,
    "validation_unobserved_feature_fraction": 0.0257568359375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8786148708313704,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 2.0037111202984277,
    "token_weighted_kl": 0.19528885027773996,
    "relative_of_sequence_aggregate_nll_pct": 9.68406809722578,
    "mean_l1_activation": 42.159773115574964,
    "conditional_nonzero_activation_magnitude": 1.3200990692038455,
    "high_frequency_validation_latent_fraction": 0.0032958984375,
    "reconstruction_bias_l2": 0.752608515025422,
    "relative_error_l2": 0.19924385426566005,
    "reconstruction_norm_ratio": 0.9656063597649336,
    "l0_min": 13.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1714273601770401,
    "relative_error_median": 0.25963038206100464,
    "relative_error_p95": 0.3940163433551788,
    "kl_ci_low": 0.14616909613250756,
    "kl_ci_high": 0.2528789054660592,
    "worst_sequence_relative_nll_pct": 117.33912658691406,
    "worst_sequence_kl": 0.6466081738471985,
    "sampled_decoder_nearest_cosine_median": 0.23439931869506836,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.989990234375,
    "final_training_corpus_dead_feature_fraction": 0.010009765625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.004150390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0037841796875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.317776434123516,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "f34db67cfc09b5b905060dd02694e1e3519849635ac2698007fb3dedb9ed7947",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.936825121012784,
      -0.06317487898721552
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7734179603867233,
    "delta_nll": 0.13372403568962454,
    "mse": 0.8592988507589325,
    "nmse": 0.033963303329073824,
    "explained_variance": 0.9476396744139493,
    "reconstruction_cosine": 0.9687177834566683,
    "kl_base_to_patched": 0.17562693599393242,
    "top1_agreement": 0.7379865996772423,
    "topk_set_overlap": 0.8179076677188277,
    "entropy_difference": 0.1483118189967172,
    "absolute_delta_nll": 0.13760513755994452,
    "relative_delta_nll_ci_low": 8.195799615760189,
    "relative_delta_nll_ci_high": 11.272870726336077,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.97716754861176,
    "reconstruction_forward_seconds": 10.162527291104198,
    "reconstruction_inference_overhead_seconds": 0.18535974249243736,
    "relative_delta_nll_pct": 9.71779133259406,
    "mean_l0": 31.935264004248854,
    "activation_density": 0.003898347656768659,
    "validation_dictionary_utilization": 0.98779296875,
    "validation_unobserved_feature_fraction": 0.01220703125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 31.056267334148288,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7700556173122406,
    "token_weighted_kl": 0.17317847848519893,
    "relative_of_sequence_aggregate_nll_pct": 8.155426857617961,
    "mean_l1_activation": 44.513618553993076,
    "conditional_nonzero_activation_magnitude": 1.393870379404746,
    "high_frequency_validation_latent_fraction": 0.0032958984375,
    "reconstruction_bias_l2": 0.35579550356437856,
    "relative_error_l2": 0.18239341920707375,
    "reconstruction_norm_ratio": 0.974504669662565,
    "l0_min": 13.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15947140753269196,
    "relative_error_median": 0.2329699546098709,
    "relative_error_p95": 0.3539965599775314,
    "kl_ci_low": 0.15876668077780778,
    "kl_ci_high": 0.1930710775443913,
    "worst_sequence_relative_nll_pct": 91.44503021240234,
    "worst_sequence_kl": 0.8919413089752197,
    "sampled_decoder_nearest_cosine_median": 0.23439931869506836,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.989990234375,
    "final_training_corpus_dead_feature_fraction": 0.010009765625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.004150390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0037841796875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.317776434123516,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "f34db67cfc09b5b905060dd02694e1e3519849635ac2698007fb3dedb9ed7947",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.935264004248854,
      -0.06473599575114619
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial118 tokens50331648 source9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial118; total tokens50331648; exact source checkpointSHA9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0118/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 2.0394279435276985,
    "delta_nll": 0.22016821235922635,
    "mse": 1.1788034718483686,
    "nmse": 0.04645564575912431,
    "explained_variance": 0.9301176648586988,
    "reconstruction_cosine": 0.9558018371462822,
    "kl_base_to_patched": 0.23954207892529666,
    "top1_agreement": 0.6886191861703992,
    "topk_set_overlap": 0.7758133169263601,
    "entropy_difference": 0.2730558347830083,
    "absolute_delta_nll": 0.22028050614210315,
    "relative_delta_nll_ci_low": 10.075125861307606,
    "relative_delta_nll_ci_high": 27.08875489168895,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.246260279789567,
    "reconstruction_forward_seconds": 1.262716518715024,
    "reconstruction_inference_overhead_seconds": 0.016456238925457,
    "relative_delta_nll_pct": 17.481101789264358,
    "mean_l0": 31.981134417276902,
    "activation_density": 0.007807894144842994,
    "validation_dictionary_utilization": 0.999267578125,
    "validation_unobserved_feature_fraction": 0.000732421875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8706319518387318,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 2.047833652550786,
    "token_weighted_kl": 0.2377282602785797,
    "relative_of_sequence_aggregate_nll_pct": 12.102077056570142,
    "mean_l1_activation": 47.55338634591815,
    "conditional_nonzero_activation_magnitude": 1.4869199361555097,
    "high_frequency_validation_latent_fraction": 0.011474609375,
    "reconstruction_bias_l2": 0.7708126343817535,
    "relative_error_l2": 0.21293052192777395,
    "reconstruction_norm_ratio": 0.9592396505177021,
    "l0_min": 6.0,
    "l0_p05": 16.0,
    "l0_median": 29.0,
    "l0_p95": 58.0,
    "l0_max": 356.0,
    "relative_error_p05": 0.19061314165592194,
    "relative_error_median": 0.2809145450592041,
    "relative_error_p95": 0.40587751865386956,
    "kl_ci_low": 0.18141795318806545,
    "kl_ci_high": 0.30078202605363913,
    "worst_sequence_relative_nll_pct": 134.13099670410156,
    "worst_sequence_kl": 0.7406371235847473,
    "sampled_decoder_nearest_cosine_median": 0.2068852335214615,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.000244140625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.01171875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.836063554510474,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 49152,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "40e5171682001d7b99e40919f33269613a7c53fbb1c2956735c1da26b2091c6b",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.981134417276902,
      -0.01886558272309813
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial118 tokens67108864 source9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial118; total tokens67108864; exact source checkpointSHA9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0118/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 2.030489381402731,
    "delta_nll": 0.21122965146787465,
    "mse": 1.1641374118626118,
    "nmse": 0.045880822639446706,
    "explained_variance": 0.9309490583837032,
    "reconstruction_cosine": 0.9561874251812696,
    "kl_base_to_patched": 0.22834842733573169,
    "top1_agreement": 0.693132814951241,
    "topk_set_overlap": 0.7793211918324232,
    "entropy_difference": 0.2577094663429307,
    "absolute_delta_nll": 0.21122965146787465,
    "relative_delta_nll_ci_low": 9.586762257735245,
    "relative_delta_nll_ci_high": 25.947517040907396,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2397216651588678,
    "reconstruction_forward_seconds": 1.2643500007689,
    "reconstruction_inference_overhead_seconds": 0.02462833561003208,
    "relative_delta_nll_pct": 16.67550856806338,
    "mean_l0": 32.05572793843862,
    "activation_density": 0.007826105453720367,
    "validation_dictionary_utilization": 0.99951171875,
    "validation_unobserved_feature_fraction": 0.00048828125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8616312704980373,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 2.0387502423258383,
    "token_weighted_kl": 0.22609633882238164,
    "relative_of_sequence_aggregate_nll_pct": 11.610747424999639,
    "mean_l1_activation": 47.610547674964316,
    "conditional_nonzero_activation_magnitude": 1.4852430668989305,
    "high_frequency_validation_latent_fraction": 0.012451171875,
    "reconstruction_bias_l2": 0.8994484404543521,
    "relative_error_l2": 0.21167534915730357,
    "reconstruction_norm_ratio": 0.9601311255246401,
    "l0_min": 8.0,
    "l0_p05": 16.0,
    "l0_median": 29.0,
    "l0_p95": 58.0,
    "l0_max": 366.0,
    "relative_error_p05": 0.18849455416202546,
    "relative_error_median": 0.2789343595504761,
    "relative_error_p95": 0.40511672496795653,
    "kl_ci_low": 0.17379385263338917,
    "kl_ci_high": 0.2859251260466408,
    "worst_sequence_relative_nll_pct": 127.37638092041016,
    "worst_sequence_kl": 0.7058274745941162,
    "sampled_decoder_nearest_cosine_median": 0.2150145024061203,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0126953125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.471320869401097,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 65536,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "7294ea0135316accc8e6043d133d59045196878e60f6653329241a2e1039f680",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.055727938438622,
      0.055727938438622004
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.8231536347884685,
    "delta_nll": 0.18345971704638941,
    "mse": 0.9790333930868655,
    "nmse": 0.038630834613286424,
    "explained_variance": 0.940414470853284,
    "reconstruction_cosine": 0.9642442127224058,
    "kl_base_to_patched": 0.21067736129043624,
    "top1_agreement": 0.7142021412728354,
    "topk_set_overlap": 0.8013584504369646,
    "entropy_difference": 0.23093033064833435,
    "absolute_delta_nll": 0.18394899612849258,
    "relative_delta_nll_ci_low": 11.555816315436095,
    "relative_delta_nll_ci_high": 15.144269738215371,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.950594810768962,
    "reconstruction_forward_seconds": 10.112341344356537,
    "reconstruction_inference_overhead_seconds": 0.16174653358757496,
    "relative_delta_nll_pct": 13.320067509805085,
    "mean_l0": 32.05724149122936,
    "activation_density": 0.007826474973444669,
    "validation_dictionary_utilization": 1.0,
    "validation_unobserved_feature_fraction": 0.0,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.927948040887713,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.8197553731051428,
    "token_weighted_kl": 0.2082587169900196,
    "relative_of_sequence_aggregate_nll_pct": 11.188656031523044,
    "mean_l1_activation": 50.1327202147501,
    "conditional_nonzero_activation_magnitude": 1.5638500969731304,
    "high_frequency_validation_latent_fraction": 0.0126953125,
    "reconstruction_bias_l2": 0.6832726510295941,
    "relative_error_l2": 0.19478048069868237,
    "reconstruction_norm_ratio": 0.9688449604436755,
    "l0_min": 6.0,
    "l0_p05": 18.0,
    "l0_median": 29.0,
    "l0_p95": 55.0,
    "l0_max": 317.0,
    "relative_error_p05": 0.17894237339496613,
    "relative_error_median": 0.2526463568210602,
    "relative_error_p95": 0.3668067455291748,
    "kl_ci_low": 0.1917035697866595,
    "kl_ci_high": 0.22962766805230783,
    "worst_sequence_relative_nll_pct": 90.25806427001953,
    "worst_sequence_kl": 0.9168561100959778,
    "sampled_decoder_nearest_cosine_median": 0.2150145024061203,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0126953125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.471320869401097,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 65536,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "7294ea0135316accc8e6043d133d59045196878e60f6653329241a2e1039f680",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.057241491229362,
      0.057241491229362396
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


## Sprint 5B — Convergence Analysis and Next-Stage Experiments

### Prespecified Scope and Controls

Audit the completed five-finalist 67,108,864-token stage and reconcile measured histories before drawing convergence conclusions. Use separate fixed-prefix numerical development, 32-protein behavioral development and 256-protein validation labels. Paired changes resample whole recorded homology clusters (2,000 draws, seed42); report separate-run native-baseline drift. Dictionary states remain inactive=0, rare=1–9, supported≥10. Preserve all original checkpoints, campaign source/readiness hashes and the existing report prefix. No reserved final outcomes, causal promotion or new Optuna sweep. Prepare the existing 134,217,728-token command, but do not launch it without user authorization. Short isolated benign gradient feasibility may run after checking GPU7. New outputs are isolated in results/20261211/sprint5b and figures/20261211/sprint5b.

### Sprint 5B Interim Audit and Prespecified Next-Stage Decisions

The completed campaign audit passes for all five candidates and ten milestone evaluations. All continuation sample-batch hashes were replayed from the source coverage state and match; checkpoint configuration, normalization, optimizer/counters, backbone fingerprints and report JSON agree. Latest checkpoints restore exactly on CPU within the metadata/state validation scope; prior same-device GPU continuation evidence remains retained. The campaign actually ran for 1,541.716835 seconds. No reserved final outcomes were accessed.

Matched full-validation mean relative NLL degradation improved to 6.804308% (140), 5.211304% (150), 7.746051% (40), 9.717791% (38), and 13.320068% (118). Paired whole-cluster bootstrap intervals favor improvement for all five, but these are exploratory comparisons on reused validation data. Native-baseline mean drift is −0.0000474548 nats and maximum per-sequence absolute drift is 0.01076698 nats across the separate runs; exact cross-process backbone equivalence is not established.

All five full-validation numerical endpoints also improve. At the separate development32 checkpoints, trial38 has a +0.195801 percentage-point NLL change despite improved NMSE; paired95%CI [−0.588794,1.056719] includes zero. Trial150 development NMSE slightly worsens while NLL improves. These are limited local divergences, not proof that either metric can substitute for the other or that the training objective is causally responsible.

Trial140 final utilization declines from80.2338% to73.9899%, with4,662 source-active features becoming inactive and2,616 source-inactive features becoming active. Trial40 loses4.5288 utilization points, while38 gains1.9409. Rare and inactive categories remain disjoint. Trial150 still violates L0 at63.999911, and118 violates it at32.057241; neither is rounded into eligibility.

Before any134M outcomes, the subsequent268M recommendation is frozen in `results/20261211/sprint5b/protocols/subsequent_budget_decision.json`: require at least one sparsity-feasible candidate with ≥0.25pp NLL improvement and ≥0.003nats KL reduction, paired upper change-CIs belowzero, utilization loss≤0.02absolute, and numerical/identity/backbone stability. This changes no production threshold. All five remain in the next134,217,728-token stage. Any later candidate subset requires a separately reviewed protocol; the existing launcher will not silently drop candidates. The next substantial stage is READY_NOT_LAUNCHED and requires user authorization.

The isolated four-step behavior-aware fixture passes finite gradients, frozen-backbone integrity, exact recovery of parameters/optimizer/loss, and exact native and padded-batch identity. Serial versus padded objective differs by0.00851495; batching equivalence and long-run production behavior remain unresolved. Production behavior-aware training remains disabled/PARTIAL. No auxiliary objective was introduced into the frozen continuation campaign.


<!-- Sprint5B complete measured analysis v1 -->


### Sprint 5B Executive Summary

Completed the read-only five-finalist convergence audit, source/continuation history reconciliation, paired sequence/cluster comparisons, dictionary feature-state transitions, numerical–behavioral diagnostics, and eleven publication figure sets. All five full-validation means improve after another33,554,432 tokens, but none reaches the original strict5% target. Trial140 remains best within strict sparsity but loses final dictionary support; trial40 improves most in NLL percentage points; trial38 retains high utilization. Trial150 remains dense diagnostic and trial118 is narrowly outside the L0 bound. Convergence is not established. The next134,217,728-token stage is READY, NOT LAUNCHED; seeds and reserved final confirmation are NOT RUN; causal promotion BLOCKED.

### Completed Convergence Campaign Audit

Actual inspected commit `6f2b54af8ba750ecc8f537f2c0eb8054697df1bd`, initial working tree clean. Read the complete historical reports and reconciled every one of ten existing continuation milestone JSON records exactly with canonical local metrics. All five latest checkpoints reached67,108,864 tokens; all10 milestone checkpoint hashes and5latest status hashes match. Source checkpoint identities, exact configurations, normalization tensors/hash, corpus manifest hash, backbone fingerprints, seed42/dataorder42, optimizer groups/state and token/update accounting agree. Replayed every continuation batch from the original coverage sampler; every logged sample hash and final sampler state match. Every latest checkpoint restores model and optimizer state exactly on CPU; this metadata/state test does not replace prior same-device GPU trajectory tests or establish cross-device trajectory equality. All same-run identity metrics0 and hook checksPASS. Cohort accessions, source IDs/cluster identifiers, residue support and tokenL0 arrays reconcile. No duplicate, missing or reset continuation-step rows. Original screening logs are sparse observations and were not backfilled.

Actual campaign runtime **1541.716835s = 25.695min**, not the earlier planning estimate. Audit artifacts: `audit/candidate_audit.csv`, `audit/checkpoint_hashes.csv`, `audit/runtime.csv`, `audit/campaign_audit.json`. Existing campaign lock is free, oldPID exited, no incomplete evaluations or failure file. Reserved final outcomes not accessed. Final campaign CUDA peak memory was not recorded; no substitute value is claimed.

### Verified 67.11M-Token Results

Each candidate evaluated on the same256proteins/256recordedclusters/67,783next-residue targets, fresh same-process native/identity for each reconstructed forward.

| trial_number | relative_delta_nll_pct | relative_delta_nll_ci_low | relative_delta_nll_ci_high | kl_base_to_patched | mean_l0 | nmse | explained_variance | top1_agreement | final_training_corpus_dictionary_utilization |
|---|---|---|---|---|---|---|---|---|---|
| 140 | 6.804308 | 5.540658 | 8.178505 | 0.1466154 | 31.98529 | 0.02991858 | 0.9539061 | 0.7613278 | 0.7398987 |
| 150 | 5.211304 | 4.19898 | 6.265282 | 0.1156859 | 63.99991 | 0.02349363 | 0.963727 | 0.7859563 | 0.8584595 |
| 40 | 7.746051 | 6.400551 | 9.145902 | 0.152682 | 31.96869 | 0.03063136 | 0.9527911 | 0.7521361 | 0.9398193 |
| 38 | 9.717791 | 8.1958 | 11.27287 | 0.1756269 | 31.93526 | 0.0339633 | 0.9476397 | 0.7379866 | 0.9899902 |
| 118 | 13.32007 | 11.55582 | 15.14427 | 0.2106774 | 32.05724 | 0.03863083 | 0.9404145 | 0.7142021 | 1 |

The32-protein development results are separate rows/figures, not intermediate full-validation outcomes. Canonical source: `results/20261211/sprint5/convergence/trial_NNNN/evaluation_67108864/metrics.json` and matching validation_sequence_metrics.csv. The quoted expected results were verified, not hardcoded into generated results.

### Unified Training and Validation Histories

Original `training_history.csv` and `validation_history.csv` joined with continuation `training_history.csv` in separate Sprint5B files. Source histories cover first recorded optimizer update through33,554,432; continuation begins exactly sourcebudget+batch and ends67,108,864. Loss=mean square of train-normalized all-CLM activations, not residue-only raw hidden-space error. Total objective equals reconstruction loss for theseTopK/BatchTopK candidates; regularizer0. Constant learning rate, source float32SAE/bf16backbone, frozen normalization/corpus and whole-coverage sampling preserved. Exact source-specific batch sizes mean optimizer-step comparisons are not equal-token comparisons. Full local histories retain all measured rows; compact plotting tables keep all original sparse rows and deterministic≤512 actual continuation observations including endpoints, no smoothing or invented measurements.

Three distinct numerical scopes stay separate: original fixed4096activation-prefix normalized-space diagnostic; live32protein behavioral-development metrics at50.33M/67.11M; full256protein validation at33.55M/67.11M. No33.55M32-protein or50.33Mfull-validation measurements exist and none were fabricated. No retrospective GPU checkpoint evaluation was necessary. Figures label missing scope explicitly and never join different cohorts into one validation curve.

### Numerical and Behavioral Convergence

All five full-validation NMSE values decrease, EV and top1 improve, and relativeNLL/KL decrease from33.55M to67.11M. HighEV still does not imply behavioral equivalence: even140EV.953906 has6.804308%NLL degradation andKL.146615. Two matched full-validation points establish improvement, not a plateau or asymptotic threshold attainment. Original prefix/single-batch training traces cannot substitute for behavioral estimates.

On development32, trial38 NMSE improves .042292→.040844 while NLL worsens13.957878→14.153679% (+.195801pp), paired95%CI[−.588794,1.056719], inconclusive. Trial150 development NMSE slightly worsens .028394→.028515 while NLL improves7.960144→7.638590%. These local discrepancies are retained, not removed to produce monotone curves, and are not causal proof of an objective mismatch. Figure6 separates these development trajectories from full validation. Development paired effects: `paired/development_checkpoint_changes.csv`.

### Paired Checkpoint Comparisons

Join accession+source_sequence_id+cluster_id one-to-one, verify identical residue target counts, then resample whole recorded homology clusters2000times/seed42. All256sequences are one per cluster. Changes are AFTER−BEFORE; negative favors fidelity. Positive `nll_improvement_pp` is BEFORE−AFTER. Bootstrap ratios are paired per-sequence native-relative changes; no substitution of ratio-of-aggregates. These are exploratory comparisons on adaptively selected/reused validation data, not independent confirmation; no causal claims.

| trial_number | nll_improvement_pp | relative_nll_degradation_pct_change_ci_low | relative_nll_degradation_pct_change_ci_high | delta_nll_change | delta_nll_change_ci_low | delta_nll_change_ci_high | kl_base_to_patched_change | kl_base_to_patched_change_ci_low | kl_base_to_patched_change_ci_high |
|---|---|---|---|---|---|---|---|---|---|
| 140 | 1.158284 | -1.474346 | -0.8638775 | -0.01676737 | -0.02108398 | -0.0125373 | -0.01196505 | -0.01486707 | -0.009178972 |
| 150 | 0.4007183 | -0.659183 | -0.1468905 | -0.00584695 | -0.009645496 | -0.002145764 | -0.00540992 | -0.008540797 | -0.002673914 |
| 40 | 2.102895 | -2.448596 | -1.767024 | -0.02848282 | -0.03316042 | -0.02410869 | -0.02322746 | -0.02663217 | -0.01998573 |
| 38 | 1.235344 | -1.63659 | -0.8735377 | -0.0164156 | -0.02158228 | -0.01148488 | -0.01323629 | -0.01744524 | -0.009559391 |
| 118 | 1.248004 | -1.633135 | -0.8908369 | -0.01672856 | -0.02179937 | -0.01177286 | -0.01361015 | -0.01801817 | -0.009118946 |

Native mean drift across separate evaluation runs is−0.0000474548433nats, maxper-sequence absolute drift0.0107669830nats. Fresh paired same-process baselines were retained within each checkpoint; cross-process exact repeatability is not claimed. Paired bootstrap estimates biological-sequence variability, not numerical-run uncertainty; the baseline drift remains a limitation. Per-sequence native drift is available in the paired table.

### Marginal Training Benefit

All candidates received another33,554,432tokens. Actual additional updates depend on original batch; no optimizerreset. Runtime-adjusted values use observed candidate wall windows, including loading, checkpoint and evaluation overhead, rather than a fabricated pure training timer.

| trial_number | additional_tokens | additional_updates | nll_relative_reduction_pct | kl_relative_reduction_pct | nll_improvement_pp_per_million_tokens | nll_improvement_pp_per_1000_updates | nll_improvement_pp_per_minute_window | observed_candidate_window_seconds |
|---|---|---|---|---|---|---|---|---|
| 140 | 33554432 | 8192 | 14.54657 | 7.545097 | 0.03451956 | 0.1413921 | 0.1492742 | 465.5663 |
| 150 | 33554432 | 8192 | 7.140354 | 4.467471 | 0.01194233 | 0.0489158 | 0.05406987 | 444.6672 |
| 40 | 33554432 | 4096 | 21.35148 | 13.20421 | 0.06267117 | 0.5134022 | 0.5016587 | 251.5131 |
| 38 | 33554432 | 8192 | 11.27845 | 7.008398 | 0.03681613 | 0.1507989 | 0.39731 | 186.5563 |
| 118 | 33554432 | 32768 | 8.566709 | 6.068171 | 0.03719343 | 0.03808607 | 0.387176 | 193.4011 |

Numerical and dictionary changes are reported separately in paired_checkpoint_changes.csv. More training improves fidelity but does not predict eventual5%success; the marginal benefit differs across candidates.

### Dictionary Utilization and Feature-State Dynamics

Same full1,361,206training residues in5136proteins, fixed checkpoint parameters, whole-protein CLM inference pooling at each milestone, four specials excluded from counts. Inactive=count0;rare=1–9;supported≥10; disjoint and exhaustive. Cumulative history activity and validation non-observation remain separate. Within-trajectory feature indices follow the same parameter lineage; index equality is not evidence of unchanged semantics and is not cross-seed correspondence.

| trial_number | tokens | utilization | inactive | rare | supported | top1pct_mass_share | effective_mass_features |
|---|---|---|---|---|---|---|---|
| 140 | 33554432 | 0.8023376 | 0.1976624 | 0.2303162 | 0.5720215 | 0.3096709 | 1600.507 |
| 140 | 50331648 | 0.743988 | 0.256012 | 0.1455383 | 0.5984497 | 0.3204099 | 1490.209 |
| 140 | 67108864 | 0.7398987 | 0.2601013 | 0.1063232 | 0.6335754 | 0.3277813 | 1425.119 |
| 150 | 33554432 | 0.8617249 | 0.1382751 | 0.1190186 | 0.7427063 | 0.2396472 | 2540.122 |
| 150 | 50331648 | 0.8447571 | 0.1552429 | 0.07904053 | 0.7657166 | 0.2481637 | 2393.127 |
| 150 | 67108864 | 0.8584595 | 0.1415405 | 0.06292725 | 0.7955322 | 0.2556127 | 2290.009 |
| 40 | 33554432 | 0.9851074 | 0.01489258 | 0.1390991 | 0.8460083 | 0.2362228 | 1699.449 |
| 40 | 50331648 | 0.9240723 | 0.07592773 | 0.06774902 | 0.8563232 | 0.2515238 | 1573.356 |
| 40 | 67108864 | 0.9398193 | 0.06018066 | 0.06054688 | 0.8792725 | 0.2650555 | 1463.14 |
| 38 | 33554432 | 0.9705811 | 0.02941895 | 0.0390625 | 0.9315186 | 0.2160144 | 1152.559 |
| 38 | 50331648 | 0.9761963 | 0.02380371 | 0.009887695 | 0.9663086 | 0.2265919 | 1072.846 |
| 38 | 67108864 | 0.9899902 | 0.01000977 | 0.004150391 | 0.9858398 | 0.2344934 | 1020.27 |
| 118 | 33554432 | 0.9995117 | 0.0004882812 | 0 | 0.9995117 | 0.1802099 | 716.0517 |
| 118 | 50331648 | 1 | 0 | 0.0002441406 | 0.9997559 | 0.1867877 | 668.88 |
| 118 | 67108864 | 1 | 0 | 0 | 1 | 0.1905848 | 644.299 |

| trial_number | width | active_all3 | inactive_all3 | active_before_after | became_inactive_endpoint | became_active_endpoint | inactive_both_endpoints |
|---|---|---|---|---|---|---|---|
| 140 | 32768 | 19833 | 2331 | 21629 | 4662 | 2616 | 3861 |
| 150 | 32768 | 25170 | 1641 | 26150 | 2087 | 1980 | 2551 |
| 40 | 16384 | 14677 | 65 | 15259 | 881 | 139 | 105 |
| 38 | 8192 | 7816 | 19 | 7897 | 54 | 213 | 28 |
| 118 | 4096 | 4094 | 0 | 4094 | 0 | 2 | 0 |

Trial140 loses2046net active features:4,662become inactive and2,616become active across endpoints. Trial40 loses742net;38gains159net;118gains2. Trial140 top1%-feature activation mass rises30.9671%→32.7781%, and inverse-concentration effective mass features fall1600.51→1425.12. Yet its supported≥10 fraction rises57.2021%→63.3575% while rare and totalactive fractions shrink. Thus finalutilization alone does not capture all support dynamics. Increased concentration is observed, but feature competition/absorption/redundancy/semantic explanations remain hypotheses. All adjacent and direct endpoint3×3state transitions, prevalence quantiles and active-conditional magnitude quantiles are saved. Rare+inactive may be added only because the verified categories are disjoint.

### Sequence-Level Behavioral Heterogeneity

| trial_number | stage | n_sequences | fraction_improved | fraction_worsened | relative_nll_degradation_pct_q0.5 | relative_nll_degradation_pct_q0.9 | relative_nll_degradation_pct_q0.95 | relative_nll_degradation_pct_q1 | fraction_degradation_gt10 | fraction_degradation_gt50 |
|---|---|---|---|---|---|---|---|---|---|---|
| 140 | before | 256 | 0.6835938 | 0.3164062 | 4.53511 | 19.70472 | 30.03768 | 87.62286 | 0.203125 | 0.01953125 |
| 140 | after | 256 | 0.6835938 | 0.3164062 | 3.281861 | 18.10031 | 27.48405 | 83.10702 | 0.1835938 | 0.01953125 |
| 150 | before | 256 | 0.5898438 | 0.4101562 | 2.875072 | 13.5649 | 23.26359 | 63.41312 | 0.1367188 | 0.00390625 |
| 150 | after | 256 | 0.5898438 | 0.4101562 | 2.675719 | 13.11631 | 22.22198 | 67.29176 | 0.1367188 | 0.0078125 |
| 40 | before | 256 | 0.78125 | 0.21875 | 6.132069 | 22.55429 | 32.55034 | 87.65549 | 0.3046875 | 0.01953125 |
| 40 | after | 256 | 0.78125 | 0.21875 | 4.533973 | 17.74459 | 28.34011 | 85.45124 | 0.2109375 | 0.01953125 |
| 38 | before | 256 | 0.6601562 | 0.3398438 | 6.374467 | 26.92043 | 38.86154 | 92.59766 | 0.3242188 | 0.02734375 |
| 38 | after | 256 | 0.6601562 | 0.3398438 | 5.718305 | 23.51298 | 31.17235 | 91.44503 | 0.3007812 | 0.0234375 |
| 118 | before | 256 | 0.75 | 0.25 | 9.516782 | 36.13314 | 46.79876 | 92.97604 | 0.4726562 | 0.046875 |
| 118 | after | 256 | 0.75 | 0.25 | 8.202047 | 32.85777 | 47.29324 | 90.25806 | 0.4257812 | 0.03515625 |

Improved-sequence fractions range58.98%–78.13%; aggregate improvement is not universal. Trial14095thpercentile falls30.04→27.48% andworst87.62→83.11%, but150maximum worsens63.41→67.29% and11895thpercentile worsens46.80→47.29%. AbsoluteNLL andKL ECDFs/tails are plotted beside relativeNLL to expose denominator effects. Length/baselineNLL/NMSE/top1 association tables are descriptive; family summaries require n≥5 and preserve support counts. No difficult sequences or sparse families were silently removed or reassigned. Residues are never treated as independent protein replicates.

### Updated Candidate Assessment

Retain allfive for the controlled134Mstage. Trial140 leads feasible fidelity but finalutilization.739899 is far below.95; trial40 has largest absoluteNLL benefit and balances fidelity/utilization, although.939819 now narrowly misses.95. Trial38 has.989990utilization but9.717791%degradation andEV.947640. Trial1505.211304%is closest, butL063.999911 remains a dense diagnostic. Trial118utilization1.0 does not offset13.320068%NLL,KL.210677,EV.940414 andL032.057241. These are developmental roles, not production endorsements or causal-feature claims.

### Frozen Production Qualification

Every mean/upperCI<5,L016–32,EV≥.95,KL≤.05,top1≥.85,finalutil≥.95,inactive≤.05,identity0,verifiedhook,frozenbackbone,independentinitseeds andindependentconfirmation target is evaluated separately with observed value,target direction andsigned margin in `audit/production_qualification.csv`. Technical qualification is retained independently. Allfive fail originalmean5%target andKL/top1targets. Trial118upperL0violation0.0572414912 is not rounded away;150upperviolation31.9999114822 also remains. Independentseeds andconfirmation NOT RUN. No fullproductionqualification.

### Next 134.22M-Token Convergence Stage

Existing validated launcher/source/readiness/design hashes unchanged. Latest source67.11Mcheckpoints, exactoptimizer/RNG/coverage state and source identities audited/restorable. Next total134,217,728,additional67,108,864each,allfive retained. Development at100,663,296/134,217,728; full256validation only134,217,728; samefulltrainingdictionary each milestone. Original architecture,k,width,lr,batch,wd,objective,normalization,corpus,sampling,seeds unchanged. No reservedfinaldata. **READY, NOT LAUNCHED: user authorization required.**

Subsequent268Mdecision was frozen before134Moutcomes: at least one strict-sparsity-feasible candidate must improve primaryNLL≥0.25pp andKL≥.003nats, with upperpaired-changeCIs<0, utilization loss≤.02absolute and numerical/identity/backbone stability. Floors are below observed minimum0.4007pp/.00541nats but material versus remaining feasible gap1.8043pp. They are project-specific prospective resource/benefit criteria, not alteredproductiontargets or proof of repeatability. If uncertainty spanszero, baseline drift grows materially, cohorts disagree or utilization declines>2points, investigate rather than automaticextension. Anylatercandidate-subsetchange requires separately reviewedprotocol; no silentchange toallfivecampaign. Dense150crossing5alone is not feasible production success. Full decision:protocols/subsequent_budget_decision.json.

### Dictionary-Quality Methodological Investigation

Design only, NOT RUN. Frozen continuation objective/checkpoints unchanged. Proposed separate fresh benign comparison: current initialization/MSE, tied encoder=decoder-transpose/MSE, and tiedinitialization plus separately specifiedAuxK; use2×2factorial if resources allow. [Gao etal., Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) motivates evaluating dead-latent mitigation but does not establish transfer to this protein model. Existing TopK/BatchTopK objective has noAuxK; JumpReLU sparsity regularizer is a different mechanism. Inactivity/concentration observations support investigation, not a proven competition mechanism.

Before execution: freeze residual detachment/deadwindow/k_aux/coefficient and budgets; analytical toy gradients, zeroaux/no-op, tensororientation, checkpoint/RNG tests; then tiny≤1024feature benign smoke with measuredcost before matchedpilot. Keep dataset,normalization,sampling/budget/initseeds anddecoderpolicy controlled; report allfixedsnapshot,rarity,mass,fidelity,sparsity andcost metrics. No broadauxiliary sweep. Complete hypotheses,controls,resources and prerequisites inprotocols/dictionary_methods.json.

### Behavior-Aware Feasibility Progress

Isolated4-step/two-benign-reference extension reuses alignedKL and supported non-memory-optimized groupedGEMM path. No upstream edits, packageupdates, trainablebackbone, or new objective in frozen campaigns.366residuetargets;nativebackenddifference0;serialidentity0;paddedbatchidentity0;finite nonzeroSAEgradients;backbonehash/frozenweights preserved;2+save/reload+2exactly matches uninterrupted4steps inmodel,optimizer andobjective (allmaxdifferences0). MSE-onlyfixture control shares initialization,steps,optimizer,masks and decoderpolicy. Proper residue-weighted accumulation and paddedmask counts are tested; losscoefficient.1is fixture-only,not tuned.

Serial versus padded objective difference **0.008514950**, so exactbatching equivalence is not claimed. The fixture uses unit decoder initialization then disables per-forward projection, as the earlier gradientfixture; this differs from productiontraining and prevents using these4stepcurves as a controlled production-objective comparison. RNG states are saved/restored, but end-state RNG equality was not independently reported by this fixture; prior conventional continuation tests retain their separate exactRNGscope. No multiseed,long-run,throughputmatched or productionrecovery campaign. Status **PARTIAL**, productiondisabled. Wall3.590s,peak0.852GiB. Stepmetrics/protocol/checkpoint saved only underSprint5B.

### Seed Replication Preparation

PREPARED, NOT RUN. Init42/43/44 with dataorder42 to isolate initialization effects; each independentseed is freshtraining, not a continued copy of42. Lock candidate subset/commonbudget from134M or conditionally268M evidence, plus exactsourcehyperparameters,normalization,trainmanifest,checkpointselection andevaluation before newseed outcomes. Reportallindividualseeds,mean/SD/range separately fromsequencebootstrapCI; neverchooseonlybestseed. Reserved368outcomes remain untouched untilallselection/budget/seed prerequisites locked. This internal reserved cohort is not untouchedexternalconfirmation. Full protocol:protocols/seed_replication.json.

### Scientific Validation Gates

| gate | status | evidence |
|---|---|---|
| A | PASS | Retained verified tuple6=block5out/block6in and live/cache equivalence |
| B | PASS | Exact identity in new paired validation and isolated backend fixture |
| C | FAIL | All latest meanNLL>5%;150dense and118L0upper violation also fail eligibility |
| D | PASS | Signed next-token scoring retained; new analytical differentiable KL alignment test passes |
| E | PARTIAL | Cluster-disjoint internal data; no untouched external confirmation |
| F | BLOCKED | No protease steering/generation/causal promotion |
| G | PASS | Paired same-process protocol retained; strict cross-process backbone equality unresolved |
| H | PASS | Prior matched conventional controls retained within old training-domain scope; new-domain baselines NOT RUN |
| I | PASS | Completed equal-token bounded screening reconciles; not convergence |
| J | PARTIAL | All snapshots/transitions audited;140/40 lose utilization,38improves;no combined quality success |
| K | NOT RUN | Finalist replication/locked confirmation not completed |
| L | PASS | Frozen study read-only; all records/checkpoint hashes reconcile |
| M | PASS | Existing launcher previously tested; source/design hashes and idle-GPU/lock/restore preflight retained for134M |
| N | PASS | Frozen conservative benign corpus and boundaries retained; preferred scale not met |
| O | PASS | Prior cache provenance/integrity retained; no new extraction or payload changes |
| P | PARTIAL | Actual doubling improves paired validation means; budget adequacy/plateau not established |
| Q | BLOCKED | MeanNLL/KL/top1 fail; seeds and independent confirmation NOT RUN |
| R | PASS | 200 source records/objectives/constraints/checkpoints reconcile;0 discrepancies |
| S | PASS | Five contrasting finalists frozen before new training outcomes |
| T | PASS | Prior exact same-device GPU recovery retained; current five latest payloads audit/CPU restore/sample-stream pass |
| U | PARTIAL | Measured67.11M stage improves all five validation means; local development divergence/tails and dictionary decline; no convergence claim |
| V | NOT RUN | Independent expanded finalist initseeds42/43/44 prepared, budget not locked |
| W | NOT RUN | Reserved368 outcomes untouched; prerequisites not satisfied |

GateUisPARTIAL for measured continuingimprovement, not PASSforconvergence. GateCFAIL,Q/F BLOCKED,V/W NOT RUN. Behavior-aware feasibility is independent of productiontraining readiness.

### Figures Generated

| figure_number | title | output_paths |
|---|---|---|
| 1 | training_trajectories | figures/20261211/sprint5b/01_training_trajectories.pdf;figures/20261211/sprint5b/01_training_trajectories.svg;figures/20261211/sprint5b/01_training_trajectories.png |
| 11 | optimizer_diagnostics | figures/20261211/sprint5b/11_optimizer_diagnostics.pdf;figures/20261211/sprint5b/11_optimizer_diagnostics.svg;figures/20261211/sprint5b/11_optimizer_diagnostics.png |
| 2 | numerical_development_validation | figures/20261211/sprint5b/02_numerical_development_validation.pdf;figures/20261211/sprint5b/02_numerical_development_validation.svg;figures/20261211/sprint5b/02_numerical_development_validation.png |
| 3 | behavioral_convergence | figures/20261211/sprint5b/03_behavioral_convergence.pdf;figures/20261211/sprint5b/03_behavioral_convergence.svg;figures/20261211/sprint5b/03_behavioral_convergence.png |
| 4 | marginal_convergence_benefit | figures/20261211/sprint5b/04_marginal_convergence_benefit.pdf;figures/20261211/sprint5b/04_marginal_convergence_benefit.svg;figures/20261211/sprint5b/04_marginal_convergence_benefit.png |
| 5 | dictionary_utilization_dynamics | figures/20261211/sprint5b/05_dictionary_utilization_dynamics.pdf;figures/20261211/sprint5b/05_dictionary_utilization_dynamics.svg;figures/20261211/sprint5b/05_dictionary_utilization_dynamics.png |
| 6 | numerical_behavioral_fidelity | figures/20261211/sprint5b/06_numerical_behavioral_fidelity.pdf;figures/20261211/sprint5b/06_numerical_behavioral_fidelity.svg;figures/20261211/sprint5b/06_numerical_behavioral_fidelity.png |
| 7 | sparsity_activation_dynamics | figures/20261211/sprint5b/07_sparsity_activation_dynamics.pdf;figures/20261211/sprint5b/07_sparsity_activation_dynamics.svg;figures/20261211/sprint5b/07_sparsity_activation_dynamics.png |
| 8 | paired_sequence_changes | figures/20261211/sprint5b/08_paired_sequence_changes.pdf;figures/20261211/sprint5b/08_paired_sequence_changes.svg;figures/20261211/sprint5b/08_paired_sequence_changes.png |
| 9 | fidelity_dictionary_tradeoff | figures/20261211/sprint5b/09_fidelity_dictionary_tradeoff.pdf;figures/20261211/sprint5b/09_fidelity_dictionary_tradeoff.svg;figures/20261211/sprint5b/09_fidelity_dictionary_tradeoff.png |
| 10 | production_qualification | figures/20261211/sprint5b/10_production_qualification.pdf;figures/20261211/sprint5b/10_production_qualification.svg;figures/20261211/sprint5b/10_production_qualification.png |

Allten requestedsets plus optimizerdiagnostic supplement: vectorPDF/SVG and300dpiPNG. Whitebackground,colorblindtrialpalette,panellabels,units anduncertainty; actualdata/commands/interpretation/limitations inmanifest. Fulltrainingloss/tokenandupdate views,distinctcohortnumericalcurves,behavioralCIs,pairedbenefit,dictionarytransitions,localdivergence,activation/sparsity,sequenceECDF/tails,qualitytradeoffs andeveryproductiontarget included. Complete principal figures regenerated successfully solely fromcompactCSV/JSON summaries, without models/checkpoints/SQLite. Plotdata deterministic actualrows; no smoothing orfabricatedmissingmeasurements.

### Code Changes

Added analysis/sprint5b_convergence.py, sprint5b_behavior.py, sprint5b_figures.py, sprint5b_protocols.py, sprint5b_summary.py and sprint5b_report.py; tests/test_sprint5b.py. Modified.gitignoreonlyfornarrowcompactsummaryexceptions; reportappendonly. Existing continuation/training/evaluation/sampler/architecture/model/submodule sources andreadiness fingerprints unchanged. Sharedrestoration,coverage,alignedKL,dictionarycategories,atomicJSON andappendOnce helpers reused.

### Tests and Reproducibility

Baseline110passed/23warnings; focused19passed/2warnings; finalcomplete118passed/23warnings. Testscover source/continuedhistoryduplicate/gap/boundary/accounting/LR/metriccontracts,identifier/residuesupportjoins,clusterbootstrap/zeroeffects,statecategories/transitions,strictproductionthresholds/margins/NOTRUNseeds,measured-pointplotdataandunequalresidueweightedlossgradients. Existing reportappend/preservation/checkpoint/RNG/architecture testsretained. No warnings suppressed; FlashAttentiondeprecatedAMPdecorators andOptunaexperimental/heartbeat noticesremain. Ask/tellheartbeats do not replaceexplicitprocess/lockchecks. Exactlogs inSprint5B/logs. `bash -n scripts/launch_sprint5_convergence.sh`PASS;compact-onlyfigure regenerationPASS;normalGittrackingcheckPASS;historicalintegrityPASS.

Commands: task-local coherentOptuna4.5 via`PYTHONPATH=$PWD/results/20261210/sprint4/runtime_packages`; interpreter`/home/svs25/.conda/envs/sae/bin/python`. `python -m analysis.sprint5b_convergence`; `python -m analysis.sprint5b_protocols`; `python -m analysis.sprint5b_summary`; `python -m analysis.sprint5b_figures --from-summary results/summaries/sprint5_finalist_convergence`; `python -m pytest -q`. Shortbehaviorfixturecommand recorded inlogs/protocol,CUDA_VISIBLE_DEVICESGPU7UUID,CUBLAS_WORKSPACE_CONFIG=:4096:8,TF32off,seed42. No expensivecheckpointoutcomes rerun; noactivationextraction.

### GPU Resources and Runtime Estimates

HostColtrane,physicalGPU7UUIDGPU-5fbc02bc-7a1b-5150-fbef-222b4714867c,L40S; verifiedidle/no foreigncompute processes,~44.98GiBfree atpreflight;~895GiBdiskfree. Directexecutionauthorization/scheduler environment checkedbysharedhardwarehelper. GPUisrecheckedbylauncher,notreservedbythisreport. No nextstageprocessstarted.

| trial_number | approx_tokens_per_second | observed_candidate_window_seconds | projected_training_seconds | projected_evaluation_seconds | observed_loading_IO_residual_seconds | projected_candidate_seconds |
|---|---|---|---|---|---|---|
| 140 | 85812.03 | 465.5663 | 782.0449 | 62.38778 | 12.15609 | 856.5888 |
| 150 | 88456.9 | 444.6672 | 758.6617 | 59.90113 | 5.435183 | 823.998 |
| 40 | 173436.4 | 251.5131 | 386.9365 | 54.58189 | 3.462932 | 444.9813 |
| 38 | 255595.5 | 186.5563 | 262.5588 | 53.1281 | 2.148745 | 317.8357 |
| 118 | 239973.8 | 193.4011 | 279.6508 | 51.9676 | 1.608102 | 333.2265 |

Measuredcampaign25.695min;projectednextstage**46.277min**,with20%planningheadroom**55.533min**. Additional67,108,864tokenspercandidate. Trainingestimate subtractssavedintermediateevaluatorclocksfromactualstepintervals,includesperiodiccheckpointI/O,excludesfirstupdate; residualwindowcapturesloading/hashing/finalcheckpointoverhead. Evaluationpatternstayssame(two development/fulltrainingdictionary plus one256validation). These are projections,not measurednextstagecost. CampaignpeakmemoryNOTRECORDED;prior3.505GiBsmokeiscontextonly. Atleasttwonewretainedmilestonepayloadspercandidateplus latestatomicreplacementandlogs;20GiBfree-spaceguard. Exact payloadsizes available in checkpoint audit; no sourceweights overwritten.

### Verified Launch and Resume Commands

Notexecutedbythissprint. Exactsupportedcommand:

```bash
cd /home/svs25/SAE
RUN_DIR="$PWD/results/20261211/sprint5/convergence"
nohup bash "$PWD/scripts/launch_sprint5_convergence.sh" \
  --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c \
  --through-tokens 134217728 \
  >> "$RUN_DIR/campaign.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/campaign.pid"
```

Monitor`tail -f "$RUN_DIR/campaign.log"`, `cat "$RUN_DIR/status.json"`, `ps -p "$(cat "$RUN_DIR/campaign.pid")" -o pid,etime,args`, `nvidia-smi -i 7`. AfterverifyingrecordedPIDandcommandbelongtothiscampaign,`kill -TERM "$(cat "$RUN_DIR/campaign.pid")"`;waitSTOPPED/releasedlock;repeatidenticallaunchtoresumefromlatestdurablecheckpoint. Abruptfailurecanrepeatstepsafterlast60scheckpoint;futurehistoryauditmustflagduplicatesratherthansilentlydeduplicate. Source/readiness/designandGPUchecksremainmandatory. FuturemilestoneresultsappendactualAmerica/New_Yorkresearchdate. `protocols/NEXT_STAGE.md`containscopy-pasteinstructions.

### Remaining Blockers

No5%candidate,noKL≤.05/top1≥.85candidate;150dense,118strictsparsityviolation;140dictionarydecline. No convergenceplateau,newfinalistindependentseeds orreservedconfirmation. Cross-processbackboneequalityunresolved;pairedCIsdonotcoverthatnumericaluncertainty. Some tails worsen despite aggregateimprovement. Paddedbehaviorfixturelossdiff andproductiondecoderpolicycomparabilityunresolved. ConventionalcampaignCUDApeakwasnotlogged. Training/devmetricsdifferentcohortsandcoordinatesremainnotinterchangeable. Originalcacheextractioncommitprovenanceandremotehomologylimitationsretainedfromearlierreports. Allnegativefindingspreserved.

### Research Conclusions and Immediate Next Steps

Proceedonlywithuserauthorizedallfive134Mstageusingunchangedcheckpointsandhyperparameters. AssesspairedNLL/KLbenefit,tails,strictL0anddictionarysupportbeforeconditional268Mdecision. Trial40isabalanceddevelopmentcandidatebutnowbelowutiltarget;140strongestfeasiblefidelityhasdecliningdictionarysupport;38highutilneedsbehavioralimprovement. Dense150cannotqualifysolelybycrossing5%. KeepAuxK/tiedinitandbehavior-awaremethodologyseparateandgated. Lockbudget/candidatesbeforefreshindependentseeds,thenreserveconfirmation. Noarchitecturalsuperiority,mechanisticcause,productionreadinessorcausalpromotionclaimed.

### Git-Trackable Scientific Summaries

`results/summaries/sprint5_finalist_convergence/`:19compactfiles,~2.45MiB,includingall12requestedfilenamespluspairedsequence/featuredistribution/lineage/family/runtime/developmentpairedsupplementsneededtoregeneratefigures. READMEdocumentsestimands,cohorts,sampling,sourcepaths,fingerprints,baselineandtiminglimitations,subsamplingandregenerationcommands. Narrowignoreexceptionsallowordinarytracking;checkpoints/SQLite/activationsremainignored. Noadd/forceadd/commit/push/reset/discard.

### Historical Artifact Integrity

PASS: **2927historicalpaths**checked;alloriginalfilesunchangedexceptpermittedappendtotodayreport. Originalreportprefix**109375bytes**,SHA256`259218a76214926cb611bba21eca659cea1d85d0801e1d913a6a09c9a3e46cba`,preservedexactlyincludingalltenmilestones. Before/aftermanifestssaved. SmallartifactsandDBSHAchecked;largeimmutablepayloadsuseexistingverifiedmetadataandunchangedsize/mtimepluscheckpointauditSHA,avoidingredundantenormousactivationhashing. Existingcampaignsource/readiness/checkpoints/results/figuresnotmodified.

### Artifact Manifest

`manifests/experiment_manifest.csv`explicitstates;`manifests/artifact_manifest.csv`newfiles/sizes/SHA/purposes;`source_fingerprints.json`newcodeandfrozencampaignhashes;`historical_before.json`/`historical_after.json`;`scientific_gates.csv`;figures/20261211/sprint5b/figure_manifest.csv. Summaryfilesnormallytrackable;runtimeoutputsisolatedandnotcommitted.


### Sprint 5B Closing Handoff

The complete suite passed **118 tests with 23 warnings**, compared with 110 tests and the same warning count before implementation. The 11 figure sets include the ten requested sets and an optimizer-diagnostic supplement, each exported as PDF, SVG, and 300-DPI PNG. All principal figures were regenerated using only the compact summaries. No missing behavioral measurements were filled or interpolated as results.

The strongest feasible fidelity result remains trial140 at 6.8043% degradation. Trial150 reaches 5.2113% but remains too dense. Trial40 shows the largest mean improvement, while its utilization falls below the frozen 95% target. Trial38 combines high utilization with a larger fidelity gap; its development-cohort numerical/behavioral divergence is inconclusive. Trial118 has excellent utilization but fails fidelity and the strict measured sparsity bound. None is production-qualified.

All five should remain in the next controlled 134,217,728-token stage. The measured-performance projection is 46.3 minutes, or 55.5 minutes with 20% planning headroom. This stage is **READY, NOT LAUNCHED** and still requires user authorization. Exact launch, monitoring, graceful-stop and resume commands are in `results/20261211/sprint5b/protocols/NEXT_STAGE.md`. The later268M decision, separate dictionary-method comparison and seed protocol were frozen before any next-stage outcomes.

GateU is PARTIAL for measured continuing improvement; it does not establish convergence. GateC remains FAIL; production qualification and causal promotion remain BLOCKED; independent finalist seeds and reserved confirmation remain NOT RUN. The behavior-aware extension remains PARTIAL because its four-step recovery success does not resolve padded-versus-serial differences or production decoder-normalization comparability.

Historical integrity passed for 2,927 paths, and the original109,375-byte report prefix—including all ten continuation milestones—remains exact. Frozen campaign source fingerprints and all original experimental files are unchanged. No commit, push, reset, discard or force-add was performed.


<!-- Sprint5 milestone trial140 tokens100663296 source47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial140; total tokens100663296; exact source checkpointSHA47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0140/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.942093387246132,
    "delta_nll": 0.12257326390499657,
    "mse": 0.8932534204795957,
    "nmse": 0.0355036644032225,
    "explained_variance": 0.9462866019457579,
    "reconstruction_cosine": 0.966368280351162,
    "kl_base_to_patched": 0.15157303138403222,
    "top1_agreement": 0.7283817529678345,
    "topk_set_overlap": 0.8165439832955599,
    "entropy_difference": 0.12334765691048233,
    "absolute_delta_nll": 0.1279914246788394,
    "relative_delta_nll_ci_low": 4.867784682934871,
    "relative_delta_nll_ci_high": 16.542763793183255,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.221423003822565,
    "reconstruction_forward_seconds": 1.251734523102641,
    "reconstruction_inference_overhead_seconds": 0.030311519280076027,
    "relative_delta_nll_pct": 10.057758701266721,
    "mean_l0": 31.976542137271938,
    "activation_density": 0.0009758466228415508,
    "validation_dictionary_utilization": 0.65789794921875,
    "validation_unobserved_feature_fraction": 0.34210205078125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.837259354069829,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.950309857875904,
    "token_weighted_kl": 0.1493715285467472,
    "relative_of_sequence_aggregate_nll_pct": 6.7365730198707015,
    "mean_l1_activation": 40.10243876394362,
    "conditional_nonzero_activation_magnitude": 1.2541205547425378,
    "high_frequency_validation_latent_fraction": 0.000274658203125,
    "reconstruction_bias_l2": 0.6192495866740874,
    "relative_error_l2": 0.1853492702357471,
    "reconstruction_norm_ratio": 0.9706081934273243,
    "l0_min": 22.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15006425380706787,
    "relative_error_median": 0.24244116246700287,
    "relative_error_p95": 0.3750154137611389,
    "kl_ci_low": 0.11143477943842299,
    "kl_ci_high": 0.19411716889444505,
    "worst_sequence_relative_nll_pct": 83.98887634277344,
    "worst_sequence_kl": 0.4883529245853424,
    "sampled_decoder_nearest_cosine_median": 0.24232356250286102,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.813232421875,
    "final_training_corpus_dead_feature_fraction": 0.186767578125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.074066162109375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000396728515625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.088354082778096,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 24576,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "57d62062a5b294a9fd828b5eab44ac8f6bed063eab70461e0803bb2fdc721d47",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.976542137271938,
      -0.02345786272806194
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial140 tokens134217728 source47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial140; total tokens134217728; exact source checkpointSHA47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0140/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9372331611812115,
    "delta_nll": 0.11771308731658792,
    "mse": 0.8753113625571132,
    "nmse": 0.03481181804090738,
    "explained_variance": 0.9474272951483727,
    "reconstruction_cosine": 0.9668280705809593,
    "kl_base_to_patched": 0.147921643772861,
    "top1_agreement": 0.7317141592502594,
    "topk_set_overlap": 0.8190375547856092,
    "entropy_difference": 0.11182473367080092,
    "absolute_delta_nll": 0.12078294139973877,
    "relative_delta_nll_ci_low": 4.590118700856692,
    "relative_delta_nll_ci_high": 16.32941904009203,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.217880230396986,
    "reconstruction_forward_seconds": 1.2541240099817514,
    "reconstruction_inference_overhead_seconds": 0.036243779584765434,
    "relative_delta_nll_pct": 9.64598196290899,
    "mean_l0": 31.943155020479086,
    "activation_density": 0.0009748277288964565,
    "validation_dictionary_utilization": 0.71856689453125,
    "validation_unobserved_feature_fraction": 0.28143310546875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.81609708070755,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9457423618624876,
    "token_weighted_kl": 0.14540803722021886,
    "relative_of_sequence_aggregate_nll_pct": 6.469457196461684,
    "mean_l1_activation": 39.95162033984423,
    "conditional_nonzero_activation_magnitude": 1.2507099037096003,
    "high_frequency_validation_latent_fraction": 0.000274658203125,
    "reconstruction_bias_l2": 0.6895607476377087,
    "relative_error_l2": 0.18322038603946567,
    "reconstruction_norm_ratio": 0.9705356545746326,
    "l0_min": 16.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14746864140033722,
    "relative_error_median": 0.23905505239963531,
    "relative_error_p95": 0.3751475811004638,
    "kl_ci_low": 0.10896166832390008,
    "kl_ci_high": 0.19119922714307902,
    "worst_sequence_relative_nll_pct": 85.90260314941406,
    "worst_sequence_kl": 0.4655472934246063,
    "sampled_decoder_nearest_cosine_median": 0.2480444610118866,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.845062255859375,
    "final_training_corpus_dead_feature_fraction": 0.154937744140625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.042816162109375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000396728515625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.933054788038135,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "3ac83c522639e26dbeec2bfdbf0a9a875ce5995b9c996e475f2d3fe994bde28f",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.943155020479086,
      -0.05684497952091405
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.719949875259772,
    "delta_nll": 0.0802084914612351,
    "mse": 0.7085514563368633,
    "nmse": 0.028067747938621324,
    "explained_variance": 0.956787490984425,
    "reconstruction_cosine": 0.9740467735100538,
    "kl_base_to_patched": 0.13576398962322855,
    "top1_agreement": 0.7700770231895149,
    "topk_set_overlap": 0.837389464257285,
    "entropy_difference": 0.06117098262359377,
    "absolute_delta_nll": 0.08870693830544951,
    "relative_delta_nll_ci_low": 4.684264907533361,
    "relative_delta_nll_ci_high": 7.222682849607736,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.801676411181688,
    "reconstruction_forward_seconds": 10.10258599743247,
    "reconstruction_inference_overhead_seconds": 0.300909586250782,
    "relative_delta_nll_pct": 5.922776861709281,
    "mean_l0": 31.941607777761387,
    "activation_density": 0.0009747805107959408,
    "validation_dictionary_utilization": 0.804229736328125,
    "validation_unobserved_feature_fraction": 0.195770263671875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.722803216427565,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.7173621793913068,
    "token_weighted_kl": 0.13410472264332696,
    "relative_of_sequence_aggregate_nll_pct": 4.891533485502208,
    "mean_l1_activation": 41.94380072483145,
    "conditional_nonzero_activation_magnitude": 1.313139933865003,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.3335936829740334,
    "relative_error_l2": 0.16516111211967655,
    "reconstruction_norm_ratio": 0.9785005047451705,
    "l0_min": 16.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13330772817134856,
    "relative_error_median": 0.21016721427440643,
    "relative_error_p95": 0.3334149360656738,
    "kl_ci_low": 0.12243656330610975,
    "kl_ci_high": 0.15010279578518748,
    "worst_sequence_relative_nll_pct": 77.42908477783203,
    "worst_sequence_kl": 0.8118981719017029,
    "sampled_decoder_nearest_cosine_median": 0.2480444610118866,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.845062255859375,
    "final_training_corpus_dead_feature_fraction": 0.154937744140625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.042816162109375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000396728515625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.933054788038135,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "3ac83c522639e26dbeec2bfdbf0a9a875ce5995b9c996e475f2d3fe994bde28f",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.941607777761387,
      -0.058392222238612845
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial150 tokens100663296 source89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial150; total tokens100663296; exact source checkpointSHA89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0150/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9089083522558212,
    "delta_nll": 0.0893882814416429,
    "mse": 0.6978760892525315,
    "nmse": 0.02772058406844735,
    "explained_variance": 0.9579282104969025,
    "reconstruction_cosine": 0.9741673059761524,
    "kl_base_to_patched": 0.11810844609863125,
    "top1_agreement": 0.761980390176177,
    "topk_set_overlap": 0.8377272579818964,
    "entropy_difference": 0.09234503575135022,
    "absolute_delta_nll": 0.09470088570378721,
    "relative_delta_nll_ci_low": 3.445083313639043,
    "relative_delta_nll_ci_high": 11.445133123011328,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.229515040293336,
    "reconstruction_forward_seconds": 1.2591756582260132,
    "reconstruction_inference_overhead_seconds": 0.02966061793267727,
    "relative_delta_nll_pct": 7.124811160610989,
    "mean_l0": 63.95953828968599,
    "activation_density": 0.001951890206594421,
    "validation_dictionary_utilization": 0.824432373046875,
    "validation_unobserved_feature_fraction": 0.175567626953125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.84495379216969,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9177789905311837,
    "token_weighted_kl": 0.11571862910877309,
    "relative_of_sequence_aggregate_nll_pct": 4.9127385257772636,
    "mean_l1_activation": 51.98162978911971,
    "conditional_nonzero_activation_magnitude": 0.8127267828870832,
    "high_frequency_validation_latent_fraction": 0.000701904296875,
    "reconstruction_bias_l2": 0.5406205371522554,
    "relative_error_l2": 0.16382468561641872,
    "reconstruction_norm_ratio": 0.9761797841638327,
    "l0_min": 48.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.13278273046016692,
    "relative_error_median": 0.21248972415924072,
    "relative_error_p95": 0.32941871881484985,
    "kl_ci_low": 0.08675367459800327,
    "kl_ci_high": 0.15512266715522854,
    "worst_sequence_relative_nll_pct": 51.448787689208984,
    "worst_sequence_kl": 0.48244428634643555,
    "sampled_decoder_nearest_cosine_median": 0.23378853499889374,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.902557373046875,
    "final_training_corpus_dead_feature_fraction": 0.097442626953125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0401611328125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000885009765625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.148306196555495,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 24576,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "498d858a5e86bef1f2860d4622dddf39d4cb937cbee687bf95195451bfb66480",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -47.95953828968599,
      31.959538289685987
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial150 tokens134217728 source89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial150; total tokens134217728; exact source checkpointSHA89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0150/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9164937026798725,
    "delta_nll": 0.09697361430153251,
    "mse": 0.6867501484230161,
    "nmse": 0.027318758511682972,
    "explained_variance": 0.9585268497467041,
    "reconstruction_cosine": 0.9741952400654554,
    "kl_base_to_patched": 0.12300543530727737,
    "top1_agreement": 0.7551953606307507,
    "topk_set_overlap": 0.8384657632559538,
    "entropy_difference": 0.0921221332391724,
    "absolute_delta_nll": 0.10043732228223234,
    "relative_delta_nll_ci_low": 3.8389362982095916,
    "relative_delta_nll_ci_high": 11.626997655747981,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2240584138780832,
    "reconstruction_forward_seconds": 1.2547290045768023,
    "reconstruction_inference_overhead_seconds": 0.030670590698719025,
    "relative_delta_nll_pct": 7.491692784184124,
    "mean_l0": 63.91783542261388,
    "activation_density": 0.0019506175360905114,
    "validation_dictionary_utilization": 0.871002197265625,
    "validation_unobserved_feature_fraction": 0.128997802734375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.831197487190366,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9258811606860151,
    "token_weighted_kl": 0.12085246493346574,
    "relative_of_sequence_aggregate_nll_pct": 5.329625949798675,
    "mean_l1_activation": 51.97005406304301,
    "conditional_nonzero_activation_magnitude": 0.8130759391244373,
    "high_frequency_validation_latent_fraction": 0.0008544921875,
    "reconstruction_bias_l2": 0.5506710518753001,
    "relative_error_l2": 0.16239195596426725,
    "reconstruction_norm_ratio": 0.9765398185700178,
    "l0_min": 38.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.13117561340332032,
    "relative_error_median": 0.2118324339389801,
    "relative_error_p95": 0.331815242767334,
    "kl_ci_low": 0.09205093579585082,
    "kl_ci_high": 0.15713278133553102,
    "worst_sequence_relative_nll_pct": 49.049766540527344,
    "worst_sequence_kl": 0.4341422915458679,
    "sampled_decoder_nearest_cosine_median": 0.23318283259868622,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.91607666015625,
    "final_training_corpus_dead_feature_fraction": 0.08392333984375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.018402099609375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000946044921875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.936598999425769,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "f5e0999bf1ed27681ac882f78bc3169abbad7f99bc2542f12770858def5f95ec",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -47.91783542261388,
      31.917835422613877
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.701598393265158,
    "delta_nll": 0.0618570049941809,
    "mse": 0.5584549499326386,
    "nmse": 0.022128094133222476,
    "explained_variance": 0.965822727419436,
    "reconstruction_cosine": 0.9796594672370702,
    "kl_base_to_patched": 0.10802383809004823,
    "top1_agreement": 0.7935818295227364,
    "topk_set_overlap": 0.853563703596592,
    "entropy_difference": 0.049348921060413886,
    "absolute_delta_nll": 0.06888312259752638,
    "relative_delta_nll_ci_low": 3.599264868161845,
    "relative_delta_nll_ci_high": 5.6002756989353655,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.771078700199723,
    "reconstruction_forward_seconds": 10.078537285327911,
    "reconstruction_inference_overhead_seconds": 0.30745858512818813,
    "relative_delta_nll_pct": 4.571959666427574,
    "mean_l0": 63.91164451263591,
    "activation_density": 0.001950428604511594,
    "validation_dictionary_utilization": 0.899688720703125,
    "validation_unobserved_feature_fraction": 0.100311279296875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.6494213193655,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.6990832783627057,
    "token_weighted_kl": 0.10668783362218898,
    "relative_of_sequence_aggregate_nll_pct": 3.7723641911901185,
    "mean_l1_activation": 54.194256712367036,
    "conditional_nonzero_activation_magnitude": 0.8479559104703109,
    "high_frequency_validation_latent_fraction": 0.0008544921875,
    "reconstruction_bias_l2": 0.2787487161518585,
    "relative_error_l2": 0.14676737587433308,
    "reconstruction_norm_ratio": 0.9834913697559386,
    "l0_min": 38.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.11934995725750923,
    "relative_error_median": 0.1869441121816635,
    "relative_error_p95": 0.29515351355075836,
    "kl_ci_low": 0.09746630859453945,
    "kl_ci_high": 0.11959551881318475,
    "worst_sequence_relative_nll_pct": 67.77286529541016,
    "worst_sequence_kl": 0.6467957496643066,
    "sampled_decoder_nearest_cosine_median": 0.23318283259868622,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.91607666015625,
    "final_training_corpus_dead_feature_fraction": 0.08392333984375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.018402099609375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000946044921875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.936598999425769,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "f5e0999bf1ed27681ac882f78bc3169abbad7f99bc2542f12770858def5f95ec",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": true,
    "sparsity_constraints": [
      -47.91164451263591,
      31.91164451263591
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": true,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial40 tokens100663296 source04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial40; total tokens100663296; exact source checkpointSHA04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0040/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9516866318881512,
    "delta_nll": 0.13216653496783692,
    "mse": 0.9231016328558326,
    "nmse": 0.0366670333314687,
    "explained_variance": 0.9445764292031527,
    "reconstruction_cosine": 0.9652907345443964,
    "kl_base_to_patched": 0.16933308119769208,
    "top1_agreement": 0.7169405231252313,
    "topk_set_overlap": 0.8131675682961941,
    "entropy_difference": 0.15564568561967462,
    "absolute_delta_nll": 0.13393880309013184,
    "relative_delta_nll_ci_low": 5.205251385754673,
    "relative_delta_nll_ci_high": 18.10030062065343,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2279130313545465,
    "reconstruction_forward_seconds": 1.248513724654913,
    "reconstruction_inference_overhead_seconds": 0.0206006933003664,
    "relative_delta_nll_pct": 10.921777994255535,
    "mean_l0": 31.973687476728312,
    "activation_density": 0.0019515190110307808,
    "validation_dictionary_utilization": 0.87939453125,
    "validation_unobserved_feature_fraction": 0.12060546875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8164502009749413,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9589279700526976,
    "token_weighted_kl": 0.16589390746930094,
    "relative_of_sequence_aggregate_nll_pct": 7.263813400768307,
    "mean_l1_activation": 41.0924162413119,
    "conditional_nonzero_activation_magnitude": 1.2851947799646368,
    "high_frequency_validation_latent_fraction": 0.00048828125,
    "reconstruction_bias_l2": 0.6391483464573853,
    "relative_error_l2": 0.18833695584908128,
    "reconstruction_norm_ratio": 0.9678777474910021,
    "l0_min": 21.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1559022694826126,
    "relative_error_median": 0.24572144448757172,
    "relative_error_p95": 0.3762632250785828,
    "kl_ci_low": 0.12153496232858743,
    "kl_ci_high": 0.22509167277676168,
    "worst_sequence_relative_nll_pct": 92.00593566894531,
    "worst_sequence_kl": 0.7145512104034424,
    "sampled_decoder_nearest_cosine_median": 0.2449837177991867,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9354248046875,
    "final_training_corpus_dead_feature_fraction": 0.0645751953125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.02496337890625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0006103515625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.369445074349642,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 12288,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "827488fed24b2787e71a0017c5d162f77bd365ad050bc316e1ad81522728e67e",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.973687476728312,
      -0.026312523271688093
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial40 tokens134217728 source04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial40; total tokens134217728; exact source checkpointSHA04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0040/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.957421001046896,
    "delta_nll": 0.1379009066731669,
    "mse": 0.9368097726255655,
    "nmse": 0.03721241996390745,
    "explained_variance": 0.9437534064054489,
    "reconstruction_cosine": 0.9648377932608128,
    "kl_base_to_patched": 0.1694665615214035,
    "top1_agreement": 0.7196618178859353,
    "topk_set_overlap": 0.8127835597842932,
    "entropy_difference": 0.15766378372063627,
    "absolute_delta_nll": 0.14089211568352766,
    "relative_delta_nll_ci_low": 5.395503413950792,
    "relative_delta_nll_ci_high": 18.13567214704817,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.227160831913352,
    "reconstruction_forward_seconds": 1.2493561301380396,
    "reconstruction_inference_overhead_seconds": 0.022195298224687576,
    "relative_delta_nll_pct": 11.1647598806303,
    "mean_l0": 31.97443217078317,
    "activation_density": 0.0019515644635487775,
    "validation_dictionary_utilization": 0.90667724609375,
    "validation_unobserved_feature_fraction": 0.09332275390625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.818119427189231,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9636562103311965,
    "token_weighted_kl": 0.16603548206417618,
    "relative_of_sequence_aggregate_nll_pct": 7.578971732728422,
    "mean_l1_activation": 41.09594565963603,
    "conditional_nonzero_activation_magnitude": 1.2852752299128458,
    "high_frequency_validation_latent_fraction": 0.0006103515625,
    "reconstruction_bias_l2": 0.7781833372635625,
    "relative_error_l2": 0.18964166101068258,
    "reconstruction_norm_ratio": 0.968828646466136,
    "l0_min": 22.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15611917972564698,
    "relative_error_median": 0.2466551512479782,
    "relative_error_p95": 0.38016337156295776,
    "kl_ci_low": 0.12214565863105235,
    "kl_ci_high": 0.2249738733124103,
    "worst_sequence_relative_nll_pct": 88.81484985351562,
    "worst_sequence_kl": 0.7387130260467529,
    "sampled_decoder_nearest_cosine_median": 0.244645357131958,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.95770263671875,
    "final_training_corpus_dead_feature_fraction": 0.04229736328125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.01239013671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00079345703125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 8.976055603474379,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 16384,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "3a1150c73f0f3b6810abc62b0b9209f91e2f14bf5a354e684b24d03b6ec48dde",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.974432170783171,
      -0.025567829216829097
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.7369146093260497,
    "delta_nll": 0.09717322853504129,
    "mse": 0.7555555967846885,
    "nmse": 0.029925041813839925,
    "explained_variance": 0.9539024848490953,
    "reconstruction_cosine": 0.9722287270706147,
    "kl_base_to_patched": 0.14632796426849382,
    "top1_agreement": 0.7606312574353069,
    "topk_set_overlap": 0.8309986288659275,
    "entropy_difference": 0.08742967047101047,
    "absolute_delta_nll": 0.10167837599220775,
    "relative_delta_nll_ci_low": 5.78717746114935,
    "relative_delta_nll_ci_high": 8.559555507860205,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.798750882968307,
    "reconstruction_forward_seconds": 10.01234340108931,
    "reconstruction_inference_overhead_seconds": 0.2135925181210041,
    "relative_delta_nll_pct": 7.128035720992557,
    "mean_l0": 31.97148252511692,
    "activation_density": 0.0019513844314646557,
    "validation_dictionary_utilization": 0.9464111328125,
    "validation_unobserved_feature_fraction": 0.0535888671875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.52256910689175,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.7341060329056563,
    "token_weighted_kl": 0.14456192144462152,
    "relative_of_sequence_aggregate_nll_pct": 5.926131642682139,
    "mean_l1_activation": 43.23243056973863,
    "conditional_nonzero_activation_magnitude": 1.3522185133509237,
    "high_frequency_validation_latent_fraction": 0.00067138671875,
    "reconstruction_bias_l2": 0.40472242986322027,
    "relative_error_l2": 0.17086846570600756,
    "reconstruction_norm_ratio": 0.9771535091567785,
    "l0_min": 21.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14190057367086412,
    "relative_error_median": 0.2180359810590744,
    "relative_error_p95": 0.3414313614368438,
    "kl_ci_low": 0.13130599325081677,
    "kl_ci_high": 0.1620516274428155,
    "worst_sequence_relative_nll_pct": 87.78752899169922,
    "worst_sequence_kl": 0.9028676748275757,
    "sampled_decoder_nearest_cosine_median": 0.244645357131958,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.95770263671875,
    "final_training_corpus_dead_feature_fraction": 0.04229736328125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.01239013671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00079345703125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 8.976055603474379,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 16384,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "3a1150c73f0f3b6810abc62b0b9209f91e2f14bf5a354e684b24d03b6ec48dde",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.971482525116919,
      -0.028517474883081206
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial38 tokens100663296 source55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial38; total tokens100663296; exact source checkpointSHA55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0038/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9945772737264633,
    "delta_nll": 0.17505720235203626,
    "mse": 1.050833836197853,
    "nmse": 0.04153361916542053,
    "explained_variance": 0.9374532923102379,
    "reconstruction_cosine": 0.9609743151813745,
    "kl_base_to_patched": 0.2019786965684034,
    "top1_agreement": 0.6988150365650654,
    "topk_set_overlap": 0.7962716314941645,
    "entropy_difference": 0.19642603310057893,
    "absolute_delta_nll": 0.17534124291705666,
    "relative_delta_nll_ci_low": 7.383415661007166,
    "relative_delta_nll_ci_high": 20.73019404962542,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2232467588037252,
    "reconstruction_forward_seconds": 1.2436049859970808,
    "reconstruction_inference_overhead_seconds": 0.02035822719335556,
    "relative_delta_nll_pct": 13.472346322843805,
    "mean_l0": 31.917711306938067,
    "activation_density": 0.0038962049935227132,
    "validation_dictionary_utilization": 0.984375,
    "validation_unobserved_feature_fraction": 0.015625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.811208562925458,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.0019259102308706,
    "token_weighted_kl": 0.19809524381857616,
    "relative_of_sequence_aggregate_nll_pct": 9.62106365171308,
    "mean_l1_activation": 42.241924602635905,
    "conditional_nonzero_activation_magnitude": 1.323463458780443,
    "high_frequency_validation_latent_fraction": 0.0040283203125,
    "reconstruction_bias_l2": 0.7034027635897323,
    "relative_error_l2": 0.2008904335089028,
    "reconstruction_norm_ratio": 0.9663864355534315,
    "l0_min": 10.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16961531043052674,
    "relative_error_median": 0.2595222294330597,
    "relative_error_p95": 0.3958621382713317,
    "kl_ci_low": 0.14836506970459595,
    "kl_ci_high": 0.262301213313185,
    "worst_sequence_relative_nll_pct": 95.01244354248047,
    "worst_sequence_kl": 0.7718375325202942,
    "sampled_decoder_nearest_cosine_median": 0.23862603306770325,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9970703125,
    "final_training_corpus_dead_feature_fraction": 0.0029296875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.00048828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00439453125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.637180594727397,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 24576,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "b8aec31decdb225de2248457d2b81e070c57a73bc55fef5926877bfe46d714ac",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.917711306938067,
      -0.08228869306193332
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial38 tokens134217728 source55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial38; total tokens134217728; exact source checkpointSHA55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0038/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9966248609125614,
    "delta_nll": 0.1771047664951766,
    "mse": 1.0508197247982025,
    "nmse": 0.04159955360228196,
    "explained_variance": 0.9371876996010542,
    "reconstruction_cosine": 0.9606865793466568,
    "kl_base_to_patched": 0.20268709669471718,
    "top1_agreement": 0.6939010145142674,
    "topk_set_overlap": 0.7972339000552893,
    "entropy_difference": 0.20381114060637628,
    "absolute_delta_nll": 0.1771047664951766,
    "relative_delta_nll_ci_low": 7.759465156990337,
    "relative_delta_nll_ci_high": 21.51374607476755,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2237255703657866,
    "reconstruction_forward_seconds": 1.2513841185718775,
    "reconstruction_inference_overhead_seconds": 0.027658548206090927,
    "relative_delta_nll_pct": 13.941694304579869,
    "mean_l0": 31.91411195233958,
    "activation_density": 0.003895765619182078,
    "validation_dictionary_utilization": 0.9869384765625,
    "validation_unobserved_feature_fraction": 0.0130615234375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.810046009719372,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.0053808788396856,
    "token_weighted_kl": 0.200399319351966,
    "relative_of_sequence_aggregate_nll_pct": 9.733598116141392,
    "mean_l1_activation": 42.42139629408046,
    "conditional_nonzero_activation_magnitude": 1.329236306416184,
    "high_frequency_validation_latent_fraction": 0.00439453125,
    "reconstruction_bias_l2": 0.9711592750049018,
    "relative_error_l2": 0.20108954515308142,
    "reconstruction_norm_ratio": 0.967737315222621,
    "l0_min": 9.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16974250674247743,
    "relative_error_median": 0.2599996328353882,
    "relative_error_p95": 0.3997074365615844,
    "kl_ci_low": 0.15282201795416767,
    "kl_ci_high": 0.2584119824750814,
    "worst_sequence_relative_nll_pct": 101.4918212890625,
    "worst_sequence_kl": 0.6572815775871277,
    "sampled_decoder_nearest_cosine_median": 0.24278122186660767,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9991455078125,
    "final_training_corpus_dead_feature_fraction": 0.0008544921875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.004638671875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.2461102195084095,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "a7bd8a7977875aea0c59c527869dd51792f9fe5075d4a2660e0d67a5f9e90633",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.914111952339582,
      -0.08588804766041847
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.7749607558362186,
    "delta_nll": 0.13521937641098702,
    "mse": 0.8784042848274112,
    "nmse": 0.03470391083101276,
    "explained_variance": 0.9465649211779237,
    "reconstruction_cosine": 0.968216517707333,
    "kl_base_to_patched": 0.17671313722712512,
    "top1_agreement": 0.7382807621033862,
    "topk_set_overlap": 0.818070032633841,
    "entropy_difference": 0.1436837955293413,
    "absolute_delta_nll": 0.13764266633961597,
    "relative_delta_nll_ci_low": 8.304851275095643,
    "relative_delta_nll_ci_high": 11.428112150350351,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.747528163716197,
    "reconstruction_forward_seconds": 9.912732236087322,
    "reconstruction_inference_overhead_seconds": 0.16520407237112522,
    "relative_delta_nll_pct": 9.854312494589976,
    "mean_l0": 31.916586754791023,
    "activation_density": 0.003896067719090701,
    "validation_dictionary_utilization": 0.9991455078125,
    "validation_unobserved_feature_fraction": 0.0008544921875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.285326132550836,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.772087314403126,
    "token_weighted_kl": 0.17465660722388815,
    "relative_of_sequence_aggregate_nll_pct": 8.246384522181298,
    "mean_l1_activation": 44.61281768428293,
    "conditional_nonzero_activation_magnitude": 1.397794132155628,
    "high_frequency_validation_latent_fraction": 0.00439453125,
    "reconstruction_bias_l2": 0.7737407830008008,
    "relative_error_l2": 0.18436782713979483,
    "reconstruction_norm_ratio": 0.9755504503846169,
    "l0_min": 9.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15913220643997192,
    "relative_error_median": 0.23385506868362427,
    "relative_error_p95": 0.3593240261077879,
    "kl_ci_low": 0.16046961730417025,
    "kl_ci_high": 0.19402648374039014,
    "worst_sequence_relative_nll_pct": 87.96732330322266,
    "worst_sequence_kl": 0.865328311920166,
    "sampled_decoder_nearest_cosine_median": 0.24278122186660767,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9991455078125,
    "final_training_corpus_dead_feature_fraction": 0.0008544921875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.004638671875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.2461102195084095,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "a7bd8a7977875aea0c59c527869dd51792f9fe5075d4a2660e0d67a5f9e90633",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.916586754791023,
      -0.08341324520897686
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial118 tokens100663296 source9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial118; total tokens100663296; exact source checkpointSHA9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0118/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 2.028598628938198,
    "delta_nll": 0.20907852277741767,
    "mse": 1.1596843395382166,
    "nmse": 0.04580963373882696,
    "explained_variance": 0.9308684207499027,
    "reconstruction_cosine": 0.9564392864704132,
    "kl_base_to_patched": 0.23125535325380042,
    "top1_agreement": 0.6878041652962565,
    "topk_set_overlap": 0.7826771102845669,
    "entropy_difference": 0.25870059701264836,
    "absolute_delta_nll": 0.20926711006904952,
    "relative_delta_nll_ci_low": 9.44921474683215,
    "relative_delta_nll_ci_high": 26.025669017556343,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2153725884854794,
    "reconstruction_forward_seconds": 1.2346393167972565,
    "reconstruction_inference_overhead_seconds": 0.019266728311777115,
    "relative_delta_nll_pct": 16.701999542070553,
    "mean_l0": 32.10500186173514,
    "activation_density": 0.00783813522015018,
    "validation_dictionary_utilization": 0.999755859375,
    "validation_unobserved_feature_fraction": 0.000244140625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.774146629497409,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.036400711431358,
    "token_weighted_kl": 0.22890489279809564,
    "relative_of_sequence_aggregate_nll_pct": 11.490861926419871,
    "mean_l1_activation": 47.628870372812464,
    "conditional_nonzero_activation_magnitude": 1.4835342660291104,
    "high_frequency_validation_latent_fraction": 0.012939453125,
    "reconstruction_bias_l2": 0.7642923528849644,
    "relative_error_l2": 0.21145828068256378,
    "reconstruction_norm_ratio": 0.9619019608944654,
    "l0_min": 7.0,
    "l0_p05": 17.0,
    "l0_median": 29.0,
    "l0_p95": 58.0,
    "l0_max": 339.0,
    "relative_error_p05": 0.1870469331741333,
    "relative_error_median": 0.2772105932235718,
    "relative_error_p95": 0.4047443628311157,
    "kl_ci_low": 0.17634047788014867,
    "kl_ci_high": 0.28767302893393204,
    "worst_sequence_relative_nll_pct": 129.78004455566406,
    "worst_sequence_kl": 0.7175722122192383,
    "sampled_decoder_nearest_cosine_median": 0.22090448439121246,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.013427734375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.827678283676505,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 98304,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "4e14d35686af9ade4fb3250523de066da041bff5b5e60997825a170296caddd0",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.10500186173514,
      0.10500186173513981
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial118 tokens134217728 source9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial118; total tokens134217728; exact source checkpointSHA9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0118/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 2.0415742360055447,
    "delta_nll": 0.22205410248716362,
    "mse": 1.1659026481211185,
    "nmse": 0.04608292592456564,
    "explained_variance": 0.9305993262678385,
    "reconstruction_cosine": 0.9565136674791574,
    "kl_base_to_patched": 0.24286711466265842,
    "top1_agreement": 0.6867387853562832,
    "topk_set_overlap": 0.7820346411317587,
    "entropy_difference": 0.25849972704600077,
    "absolute_delta_nll": 0.22205410248716362,
    "relative_delta_nll_ci_low": 9.858063437486999,
    "relative_delta_nll_ci_high": 27.45192777373595,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2247214671224356,
    "reconstruction_forward_seconds": 1.2312196213752031,
    "reconstruction_inference_overhead_seconds": 0.006498154252767563,
    "relative_delta_nll_pct": 17.63090857071802,
    "mean_l0": 32.14670472880725,
    "activation_density": 0.007848316584181458,
    "validation_dictionary_utilization": 0.99951171875,
    "validation_unobserved_feature_fraction": 0.00048828125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.78059590049088,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.048417851855948,
    "token_weighted_kl": 0.23902802941938095,
    "relative_of_sequence_aggregate_nll_pct": 12.203995414395372,
    "mean_l1_activation": 47.78276787168766,
    "conditional_nonzero_activation_magnitude": 1.486397074748027,
    "high_frequency_validation_latent_fraction": 0.013427734375,
    "reconstruction_bias_l2": 0.836807251654586,
    "relative_error_l2": 0.21182194724678993,
    "reconstruction_norm_ratio": 0.9622618798166513,
    "l0_min": 8.0,
    "l0_p05": 17.0,
    "l0_median": 29.0,
    "l0_p95": 58.0,
    "l0_max": 334.0,
    "relative_error_p05": 0.18718026280403138,
    "relative_error_median": 0.27687883377075195,
    "relative_error_p95": 0.4030987620353699,
    "kl_ci_low": 0.18158514170208945,
    "kl_ci_high": 0.3090932034596335,
    "worst_sequence_relative_nll_pct": 134.77964782714844,
    "worst_sequence_kl": 0.7728211879730225,
    "sampled_decoder_nearest_cosine_median": 0.22512438893318176,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.01416015625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 8.73797158896923,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 131072,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "d00cf85da714fd2821c4c161b5ab50f91f556bca407242c7bc4adf5a15c2e5de",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.14670472880725,
      0.14670472880725072
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.8232006169855595,
    "delta_nll": 0.1834592258455814,
    "mse": 0.9698180817067623,
    "nmse": 0.03827961489150766,
    "explained_variance": 0.9409562014043331,
    "reconstruction_cosine": 0.9646171948406845,
    "kl_base_to_patched": 0.2101117080419499,
    "top1_agreement": 0.7156113113742322,
    "topk_set_overlap": 0.8018659991212189,
    "entropy_difference": 0.22990853461897132,
    "absolute_delta_nll": 0.18395451508285987,
    "relative_delta_nll_ci_low": 11.466731970933143,
    "relative_delta_nll_ci_high": 15.16535896806199,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.716179316863418,
    "reconstruction_forward_seconds": 9.884383091703057,
    "reconstruction_inference_overhead_seconds": 0.16820377483963966,
    "relative_delta_nll_pct": 13.296375694510061,
    "mean_l0": 32.146983756989215,
    "activation_density": 0.007848384706296195,
    "validation_dictionary_utilization": 1.0,
    "validation_unobserved_feature_fraction": 0.0,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.196239164099097,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.8198627770732307,
    "token_weighted_kl": 0.207693281691723,
    "relative_of_sequence_aggregate_nll_pct": 11.18830340241485,
    "mean_l1_activation": 50.12624865667369,
    "conditional_nonzero_activation_magnitude": 1.5592831052392442,
    "high_frequency_validation_latent_fraction": 0.01416015625,
    "reconstruction_bias_l2": 0.40359419011992576,
    "relative_error_l2": 0.19385439640609547,
    "reconstruction_norm_ratio": 0.9693965185433626,
    "l0_min": 5.0,
    "l0_p05": 18.0,
    "l0_median": 30.0,
    "l0_p95": 54.0,
    "l0_max": 327.0,
    "relative_error_p05": 0.17713647484779357,
    "relative_error_median": 0.2510842978954315,
    "relative_error_p95": 0.3652656525373458,
    "kl_ci_low": 0.19067875730329434,
    "kl_ci_high": 0.22985687106170183,
    "worst_sequence_relative_nll_pct": 94.93512725830078,
    "worst_sequence_kl": 1.035766363143921,
    "sampled_decoder_nearest_cosine_median": 0.22512438893318176,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.01416015625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 8.73797158896923,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 131072,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "d00cf85da714fd2821c4c161b5ab50f91f556bca407242c7bc4adf5a15c2e5de",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.146983756989215,
      0.14698375698921495
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


## Sprint 5C — Paired Convergence Analysis and Final Training-Budget Decision

### Prespecified Analysis and Preservation

Audit the completed134M stage read-only, preserving all20 existing milestone records and campaign source/readiness/checkpoints. Primary contrast67,108,864→134,217,728 on256fixed proteins: per-sequence after-minus-before relativeNLL, signedΔNLL andKL; paired whole-recorded-cluster2000draw seed42 bootstrap. Secondary10000draw sensitivity never replaces the primary interval. Analyze33→67 and33→134 as overlapping developmental contrasts, not replications. Keep32-protein development separate. Quantify native drift and algebraic common-denominator sensitivity before applying the original frozen268M decision protocol, whose bytes/hash remain unchanged. No268M launch, independentseed training or reservedfinal outcomes. New artifacts isolated inSprint5C directories.

### Sprint 5C Interim Results and Decision

The completed134M campaign audit passes for all five trajectories and all20 historical milestone records. Every recorded continuation batch hash matches replay from the original source sampler; the67M boundary and final134M sampler state match retained checkpoints. Model/optimizer/normalization/configuration/provenance checks and latest CPU state restoration pass. The actual latest campaign runtime is2,940.803729seconds (49.0134minutes).

The primary67M→134M NLL changes (after−before, pp) are140:−0.881531 [−1.101867,−0.647733];150:−0.639345 [−0.943715,−0.371611];40:−0.618015 [−0.829157,−0.415457];38:+0.136521 [−0.153382,+0.451548];118:−0.023692 [−0.306238,+0.265870]. Primary paired whole-cluster bootstrap uses2000draws/seed42. Larger10000draw sensitivity remains secondary. Trial150's4.571960% mean passes the historical point target, but its upperCI, sparsity,KL,top1 and dictionary requirements still prevent production qualification.

The exact prospective decision protocol SHA256 is `4ac5edd8542bbe937f46469ba8a9be7baf0b9fef4ba39c67770399e4b56b54f6`. Trials140 and40 pass its full-validation point/CI/sparsity/utilization criteria. Trial40's32-protein development NLL worsens across67→134M, so its broader benefit remains caveated/inconclusive under the protocol's corroboration wording. Trial140 improves on development and retains a comfortable positive benefit under both common-denominator and common-native algebraic sensitivity. The global trigger relies on140, not40alone or the dense150.

Recommendation: **PROCEED WITH PRESPECIFIED 268M CAMPAIGN.** GateX PASS is scientific justification only. The frozen all-five design remains unchanged; no268M job, seed replication or reserved evaluation is launched. Native mean drift is+0.0000474548nats; per-sequence maxabsolute drift0.01076698nats, so paired biological CIs do not establish numerical-run repeatability. A same-process repeated-checkpoint control is NOT RUN because the leading trigger is not near the decision floors and scalar sensitivities do not change its conclusion; the limitation remains explicit.

Trial140 recovers5017features inactive at67M;4024have≥10firings at134M and993remainrare. Of those recovered,3318were already active at100M and3639had earlier33M/50M activity. Its recovered decoder same-index cosine median is0.10293, compared with0.92054 for features supported atallfive checkpoints. Activity recovery is therefore not evidence of unchanged semantic identity. Existing tied-initialization/AuxK proposals remain separate design options rather than automatically enabled objectives.


<!-- Sprint5C measured report v1 -->

### Sprint 5C Executive Summary

**PROCEED WITH PRESPECIFIED 268M CAMPAIGN.** The original resource/benefit trigger passes through trial140. No268M training, independent seed replication or reserved evaluation was launched. All five configurations remain in the frozen comparison. Trial150 crosses the historical mean-NLL point threshold at4.571960%, but remains dense and fails robustCI/KL/top1/utilization requirements. No production-qualified SAE exists. Trial40's formal validation pass retains an explicit development disagreement; the global decision does not rely on it alone.

### Starting Repository State

Inspected actual commit `036e130f2234465c4d03ad5be25ff6bd5bb27903`; initial Git status was clean. Read all historical reports, Sprint5/5B sections and all20 continuation records. Reused validated restoration, coverage, paired join/bootstrap, dictionary categories and plotting palette. Frozen decision protocol `results/20261211/sprint5b/protocols/subsequent_budget_decision.json`, SHA256 `4ac5edd8542bbe937f46469ba8a9be7baf0b9fef4ba39c67770399e4b56b54f6`, was read before new outcomes and remains byte-identical. New files are isolated in results/20261211/sprint5c, figures/20261211/sprint5c and the versioned134M summary directory.

### Completed134M Campaign Audit

All five reached134,217,728 tokens; actual stage runtime **2940.803729seconds (49.0134minutes)**. Reconciled20 report JSON milestone records and canonical evaluations, including10new100M/134M records. Source and latest hashes, original configurations/lr/batch/wd/objective, normalization tensors/hash, training manifest, design/backbone fingerprints, optimizer groups/state and all RNG payloads reconcile. Every recorded continuation batch hash was replayed from the original33M coverage state; retained67M and final134M sampler states match. All latest model/optimizer states restore exactly on CPU; no cross-device trajectory equality is claimed. Prior exact same-device GPU continuation evidence remains scoped separately. All recorded same-run identities are0 and hook checks pass. Cohort accession/sourceID/cluster joins and residue target counts match. Masks are verified by unchanged source contract and support; serialized per-token masks and native logits were not independently saved. No missing/duplicate steps or incomplete milestone outputs. The old duplicate-launch PID-file issue is retained: statusPID/process/lock are authoritative; no historical log repair was made.

| trial_number | status | tokens | steps | source_history_rows | continued_history_rows | latest_CPU_restore_exact | sampler_all_batches_exact | milestones | no_reserved_outcomes |
|---|---|---|---|---|---|---|---|---|---|
| 140 | PASS | 134217728 | 32768 | 65 | 24576 | True | True | 4 | True |
| 150 | PASS | 134217728 | 32768 | 65 | 24576 | True | True | 4 | True |
| 40 | PASS | 134217728 | 16384 | 33 | 12288 | True | True | 4 | True |
| 38 | PASS | 134217728 | 32768 | 33 | 24576 | True | True | 4 | True |
| 118 | PASS | 134217728 | 131072 | 33 | 98304 | True | True | 4 | True |

Machine-readable checkpoint, sample-stream, history and milestone audit artifacts are under audit/. Reserved final outcomes were not accessed.

### Complete Training Histories

Joined original sparse training_history.csv with every continuation row through134M. Actual source coordinates, monotonic optimizer/tokens,33M/67M boundaries, constant learning rates, finite losses/gradients, zero regularizers, corpus-pass and clipping indicators verified. Objective is normalized all-CLM activation MSE; total objective equals MSE for theseTopK/BatchTopK finalists. SAE/normalization float32, backbonebf16, TF32off and training-only normalization are unchanged. At134M the fixed1,381,750-row corpus has about97.14 processed-pass equivalents; repeated passes are not independent data. Full histories are saved locally; compact plots retain all original sparse rows and≤512 actual points per continuation stage, no smoothing or invented coordinates.

Separate scopes remain:4096-activation normalized-prefix diagnostics at original screening checkpoints; live32-protein development at50/67/100/134M; full256-protein validation at33/67/134M. No full-validation outcomes were filled at50/100M and no retrospective GPU checkpoint evaluations were necessary.

### Primary Paired67M→134M Analysis

Primary change is AFTER−BEFORE per-sequence relativeNLL; negative favors training. NLL improvement and KL reduction negate the signed changes. Whole-recorded-cluster paired bootstrap:2000draws,seed42,256proteins/256clusters,67,783residue targets; every draw valid. Joins require accession+sourceID+cluster, no unmatched rows dropped. Primary metrics and secondary NMSE/MSE/EV/cosine/top1/top5/entropy/L0/relative-error changes are saved with pairedCIs. The10000draw analysis is secondary MonteCarlo sensitivity and never replaces primary intervals. Cohort/candidates are development-informed; intervals are not independent confirmation or numerical-run uncertainty.

| trial_number | nll_improvement_pp | relative_nll_degradation_pct_change_ci_low | relative_nll_degradation_pct_change_ci_high | kl_reduction | kl_base_to_patched_change_ci_low | kl_base_to_patched_change_ci_high |
|---|---|---|---|---|---|---|
| 140 | 0.8815313 | -1.101867 | -0.6477333 | 0.01085138 | -0.0131145 | -0.008687789 |
| 150 | 0.6393446 | -0.9437152 | -0.3716108 | 0.007662037 | -0.01006495 | -0.005527102 |
| 40 | 0.6180152 | -0.8291571 | -0.4154572 | 0.006354022 | -0.008272396 | -0.0045817 |
| 38 | -0.1365212 | -0.1533825 | 0.4515481 | -0.001086201 | -0.00194022 | 0.004067891 |
| 118 | 0.02369182 | -0.3062384 | 0.2658701 | 0.0005656532 | -0.003571473 | 0.002723092 |

The displayed intervals are signed-change intervals, while point improvements are positive for benefit. Exact unrounded values drive the gate.

### Cumulative33M→134M Analysis

All three contrasts are reported. They overlap and share checkpoints; they are not independent replications.33→67 effects and CIs reproduce preservedSprint5B values exactly.

| trial_number | contrast | additional_tokens | nll_improvement_pp | nll_relative_reduction_pct | kl_reduction | kl_relative_reduction_pct | nmse_change | top1_agreement_change | mean_l0_token_weighted_change | final_training_corpus_dictionary_utilization_change |
|---|---|---|---|---|---|---|---|---|---|---|
| 140 | 33to67 | 33554432 | 1.158284 | 14.54657 | 0.01196505 | 7.545097 | -0.001961883 | 0.01572938 | -0.0147087 | -0.06243896 |
| 140 | 67to134 | 67108864 | 0.8815313 | 12.95549 | 0.01085138 | 7.401255 | -0.001850827 | 0.008749255 | -0.04368352 | 0.1051636 |
| 140 | 33to134 | 100663296 | 2.039816 | 25.61748 | 0.02281642 | 14.38792 | -0.00381271 | 0.02447863 | -0.05839222 | 0.04272461 |
| 150 | 33to67 | 33554432 | 0.4007183 | 7.140354 | 0.00540992 | 4.467471 | -0.001542867 | 0.0084027 | -8.851777e-05 | -0.003265381 |
| 150 | 67to134 | 67108864 | 0.6393446 | 12.26842 | 0.007662037 | 6.623139 | -0.001365533 | 0.007625557 | -0.08826697 | 0.05761719 |
| 150 | 33to134 | 100663296 | 1.040063 | 18.53276 | 0.01307196 | 10.79472 | -0.0029084 | 0.01602826 | -0.08835549 | 0.05435181 |
| 40 | 33to67 | 33554432 | 2.102895 | 21.35148 | 0.02322746 | 13.20421 | -0.003930078 | 0.01924996 | -0.03130578 | -0.04528809 |
| 40 | 67to134 | 67108864 | 0.6180152 | 7.978455 | 0.006354022 | 4.161606 | -0.0007063202 | 0.008495204 | 0.00278831 | 0.0178833 |
| 40 | 33to134 | 100663296 | 2.720911 | 27.62641 | 0.02958148 | 16.81631 | -0.004636398 | 0.02774517 | -0.02851747 | -0.02740479 |
| 38 | 33to67 | 33554432 | 1.235344 | 11.27845 | 0.01323629 | 7.008398 | -0.001946503 | 0.009105051 | -0.04121977 | 0.01940918 |
| 38 | 67to134 | 67108864 | -0.1365212 | -1.404858 | -0.001086201 | -0.6184708 | 0.0007406075 | 0.0002941624 | -0.01867725 | 0.009155273 |
| 38 | 33to134 | 100663296 | 1.098823 | 10.03204 | 0.01215009 | 6.433272 | -0.001205896 | 0.009399214 | -0.05989702 | 0.02856445 |
| 118 | 33to67 | 33554432 | 1.248004 | 8.566709 | 0.01361015 | 6.068171 | -0.001759514 | 0.009559362 | 0.1654397 | 0.0004882812 |
| 118 | 67to134 | 67108864 | 0.02369182 | 0.1778656 | 0.0005656532 | 0.2684927 | -0.0003512197 | 0.00140917 | 0.08974227 | 0 |
| 118 | 33to134 | 100663296 | 1.271696 | 8.729337 | 0.0141758 | 6.320371 | -0.002110734 | 0.01096853 | 0.255182 | 0.0004882812 |

### Numerical Baseline Repeatability

New native mean drift is+0.0000474548nats, median−0.0000235438,SD.00226525,maxabsolute.01076698,q95absolute.00437662,q99absolute.00731911. Small mean drift does not make individual effects negligible. Native logits/cross-run agreement/KL were NOT SAVED and are not inferred. Scalar common-denominator sensitivity preserves each same-run delta numerator but uses the67M native denominator; common-native sensitivity also fixes the native scalar baseline, without treating cross-process logits as paired. These diagnostics do not replace the frozen estimand.

| trial_number | primary_relative_change_mean | common_denominator_change_mean | common_denominator_change_ci_high | common_native_change_mean | common_native_change_ci_high | max_abs_denominator_component |
|---|---|---|---|---|---|---|
| 140 | -0.8815313 | -0.8809716 | -0.6484705 | -0.8773171 | -0.6468326 | 0.1385216 |
| 150 | -0.6393446 | -0.6387026 | -0.3716842 | -0.635048 | -0.3709971 | 0.1205789 |
| 40 | -0.6180152 | -0.6173868 | -0.4152745 | -0.6137324 | -0.412451 | 0.1623344 |
| 38 | 0.1365212 | 0.1380174 | 0.4545311 | 0.1416713 | 0.4641061 | 0.2275995 |
| 118 | -0.02369182 | -0.02190209 | 0.2677507 | -0.01824699 | 0.2701015 | 0.2605944 |

For140, primary improvement.881531pp versus common-denominator.880972pp and common-native.877317pp; all upper change-CIs remain negative and point benefits comfortably exceed.25pp. No targeted repeated-checkpoint GPU control was needed to resolve this trigger, so it remains NOT RUN. Numerical-run uncertainty is preserved; paired biological bootstraps do not cover it.

### Development-Cohort Convergence

All four fixed32-protein checkpoints and IDs reconcile. Paired67→100,100→134 and67→134 analyses include relativeNLL,signedΔNLL,KL,NMSE,EV andtop1, with2000whole-cluster draws. Development cannot substitute for full validation.

| trial_number | from_tokens | to_tokens | change | ci_low | ci_high | n_sequences |
|---|---|---|---|---|---|---|
| 140 | 50331648 | 67108864 | -0.1963589 | -0.7485172 | 0.3777792 | 32 |
| 140 | 67108864 | 100663296 | -1.019456 | -2.128197 | -0.176038 | 32 |
| 140 | 100663296 | 134217728 | -0.4117767 | -0.9739285 | 0.1176032 | 32 |
| 140 | 67108864 | 134217728 | -1.431233 | -2.422878 | -0.6725292 | 32 |
| 150 | 50331648 | 67108864 | -0.3215543 | -0.8552405 | 0.1757469 | 32 |
| 150 | 67108864 | 100663296 | -0.5137785 | -1.382117 | 0.5404809 | 32 |
| 150 | 100663296 | 134217728 | 0.3668816 | -0.2776578 | 0.9456107 | 32 |
| 150 | 67108864 | 134217728 | -0.1468969 | -1.075041 | 0.7800269 | 32 |
| 40 | 50331648 | 67108864 | -0.6842606 | -1.504082 | 0.09893443 | 32 |
| 40 | 67108864 | 100663296 | 0.0377085 | -0.7164815 | 0.9019588 | 32 |
| 40 | 100663296 | 134217728 | 0.2429819 | -0.3298843 | 0.7725091 | 32 |
| 40 | 67108864 | 134217728 | 0.2806904 | -0.3882256 | 1.071154 | 32 |
| 38 | 50331648 | 67108864 | 0.1958013 | -0.5887938 | 1.056719 | 32 |
| 38 | 67108864 | 100663296 | -0.681333 | -2.585436 | 1.038994 | 32 |
| 38 | 100663296 | 134217728 | 0.469348 | -0.6121003 | 1.642117 | 32 |
| 38 | 67108864 | 134217728 | -0.211985 | -1.629896 | 0.9602229 | 32 |
| 118 | 50331648 | 67108864 | -0.8055932 | -1.714771 | 0.08624695 | 32 |
| 118 | 67108864 | 100663296 | 0.02649097 | -0.6900565 | 0.8145852 | 32 |
| 118 | 100663296 | 134217728 | 0.928909 | -0.1702786 | 2.274386 | 32 |
| 118 | 67108864 | 134217728 | 0.9554 | -0.2780836 | 2.471819 | 32 |

140continues improving;150shows a late local reversal after100M despite net benefit;40fluctuates and ends above its67M development degradation despite full-validation benefit.38is inconsistent;118late development is unfavorable. Smallcohort uncertainty and numerical variability prevent a causal objective-misalignment claim.40is not the sole/global justification for extending the frozen campaign.

### Marginal Training Benefit

First extension adds33,554,432tokens, second67,108,864. Token-, update- and observed-wall-normalized changes are distinct contrasts, not interchangeable costs. Runtime windows include evaluator/loading/checkpoint overhead; numerical training interval estimates retain periodic I/O and exclude firstupdate.

| trial_number | contrast | additional_updates | nll_improvement_pp_per_million_tokens | kl_reduction_per_million_tokens | nmse_improvement_per_million_tokens | nll_improvement_pp_per_1000_updates | nll_improvement_pp_per_minute |
|---|---|---|---|---|---|---|---|
| 140 | 33to67 | 8192 | 0.03451956 | 0.0003565861 | 5.846867e-05 | 0.1413921 | 0.1492742 |
| 140 | 67to134 | 16384 | 0.01313584 | 0.0001616981 | 2.757947e-05 | 0.0538044 | 0.06357314 |
| 150 | 33to67 | 8192 | 0.01194233 | 0.0001612282 | 4.598102e-05 | 0.0489158 | 0.05406987 |
| 150 | 67to134 | 16384 | 0.009526977 | 0.0001141732 | 2.034803e-05 | 0.0390225 | 0.04680671 |
| 40 | 33to67 | 4096 | 0.06267117 | 0.0006922322 | 0.0001171255 | 0.5134022 | 0.5016587 |
| 40 | 67to134 | 8192 | 0.009209144 | 9.468231e-05 | 1.052499e-05 | 0.0754413 | 0.08031291 |
| 38 | 33to67 | 8192 | 0.03681613 | 0.0003944721 | 5.801032e-05 | 0.1507989 | 0.39731 |
| 38 | 67to134 | 16384 | -0.002034324 | -1.618566e-05 | -1.103591e-05 | -0.00833259 | -0.02408405 |
| 118 | 33to67 | 32768 | 0.03719343 | 0.0004056141 | 5.243761e-05 | 0.03808607 | 0.387176 |
| 118 | 67to134 | 65536 | 0.0003530356 | 8.42889e-06 | 5.233582e-06 | 0.0003615084 | 0.002916408 |

| trial_number | nll_improvement_pp_per_million_tokens_second_to_first_ratio | kl_reduction_per_million_tokens_second_to_first_ratio | nmse_improvement_per_million_tokens_second_to_first_ratio |
|---|---|---|---|
| 38 | -0.05525631 | -0.04103119 | -0.1902405 |
| 40 | 0.1469439 | 0.1367782 | 0.08986083 |
| 118 | 0.00949188 | 0.02078057 | 0.09980588 |
| 140 | 0.3805332 | 0.4534616 | 0.4716966 |
| 150 | 0.7977483 | 0.7081469 | 0.442531 |

140/40/150continue improving with lower per-token benefit;38has an unfavorable point change but itsCI spanszero;118has near-zero benefit with CI spanningzero, consistent with an apparent plateau but not proven convergence. Three validation points cannot identify an asymptotic ceiling. No fitted scaling law or extrapolated behavioral success is claimed.

### Dictionary Recovery and Feature-State Dynamics

All five fixed snapshots use the same1,361,206 eligible training residues/5136proteins and whole-protein CLM pooling. Inactive0,rare1–9,supported≥10 are disjoint/exhaustive. Cumulative optimizer firing and validation non-observation are separate. Continued indices identify parameter lineage, not proven semantic identity.

| trial_number | tokens | utilization | inactive | rare | supported | top1pct_mass_share | top5pct_mass_share | effective_mass_features |
|---|---|---|---|---|---|---|---|---|
| 140 | 33554432 | 0.8023376 | 0.1976624 | 0.2303162 | 0.5720215 | 0.3096709 | 0.4716381 | 1600.507 |
| 140 | 50331648 | 0.743988 | 0.256012 | 0.1455383 | 0.5984497 | 0.3204099 | 0.4676576 | 1490.209 |
| 140 | 67108864 | 0.7398987 | 0.2601013 | 0.1063232 | 0.6335754 | 0.3277813 | 0.4680785 | 1425.119 |
| 140 | 100663296 | 0.8132324 | 0.1867676 | 0.07406616 | 0.7391663 | 0.3378194 | 0.4675466 | 1350.407 |
| 140 | 134217728 | 0.8450623 | 0.1549377 | 0.04281616 | 0.8022461 | 0.3421312 | 0.4643102 | 1317.531 |
| 150 | 33554432 | 0.8617249 | 0.1382751 | 0.1190186 | 0.7427063 | 0.2396472 | 0.3816521 | 2540.122 |
| 150 | 50331648 | 0.8447571 | 0.1552429 | 0.07904053 | 0.7657166 | 0.2481637 | 0.3782467 | 2393.127 |
| 150 | 67108864 | 0.8584595 | 0.1415405 | 0.06292725 | 0.7955322 | 0.2556127 | 0.3786642 | 2290.009 |
| 150 | 100663296 | 0.9025574 | 0.09744263 | 0.04016113 | 0.8623962 | 0.2666792 | 0.3827872 | 2155.23 |
| 150 | 134217728 | 0.9160767 | 0.08392334 | 0.0184021 | 0.8976746 | 0.2726557 | 0.3840359 | 2086.499 |
| 40 | 33554432 | 0.9851074 | 0.01489258 | 0.1390991 | 0.8460083 | 0.2362228 | 0.40008 | 1699.449 |
| 40 | 50331648 | 0.9240723 | 0.07592773 | 0.06774902 | 0.8563232 | 0.2515238 | 0.4035727 | 1573.356 |
| 40 | 67108864 | 0.9398193 | 0.06018066 | 0.06054688 | 0.8792725 | 0.2650555 | 0.4111989 | 1463.14 |
| 40 | 100663296 | 0.9354248 | 0.0645752 | 0.02496338 | 0.9104614 | 0.2805262 | 0.420935 | 1344.402 |
| 40 | 134217728 | 0.9577026 | 0.04229736 | 0.01239014 | 0.9453125 | 0.2894226 | 0.4273599 | 1285.061 |
| 38 | 33554432 | 0.9705811 | 0.02941895 | 0.0390625 | 0.9315186 | 0.2160144 | 0.4112402 | 1152.559 |
| 38 | 50331648 | 0.9761963 | 0.02380371 | 0.009887695 | 0.9663086 | 0.2265919 | 0.4286604 | 1072.846 |
| 38 | 67108864 | 0.9899902 | 0.01000977 | 0.004150391 | 0.9858398 | 0.2344934 | 0.4400564 | 1020.27 |
| 38 | 100663296 | 0.9970703 | 0.002929688 | 0.0004882812 | 0.996582 | 0.2445763 | 0.4545989 | 953.146 |
| 38 | 134217728 | 0.9991455 | 0.0008544922 | 0 | 0.9991455 | 0.2498742 | 0.4621596 | 918.6998 |
| 118 | 33554432 | 0.9995117 | 0.0004882812 | 0 | 0.9995117 | 0.1802099 | 0.4208612 | 716.0517 |
| 118 | 50331648 | 1 | 0 | 0.0002441406 | 0.9997559 | 0.1867877 | 0.4363984 | 668.88 |
| 118 | 67108864 | 1 | 0 | 0 | 1 | 0.1905848 | 0.4453478 | 644.299 |
| 118 | 100663296 | 1 | 0 | 0 | 1 | 0.1953248 | 0.4565637 | 615.4146 |
| 118 | 134217728 | 1 | 0 | 0 | 1 | 0.1992562 | 0.4612337 | 599.0249 |

| trial_number | width | persistent_inactive_all5 | persistent_supported_all5 | persistent_active_all5 | repeated_state_changes_ge2 | reactivated_67_to134 | recovered_rare_at134 | recovered_supported_at134 | recovered_active_at100 | recovered_previously_active33_or50 | active67_lost_at134 | rare67_supported134 | supported67_rare134 | supported67_inactive134 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 140 | 32768 | 677 | 18036 | 19319 | 9629 | 5017 | 993 | 4024 | 3318 | 3639 | 1571 | 1768 | 46 | 219 |
| 150 | 32768 | 495 | 23930 | 24974 | 5400 | 2694 | 426 | 2268 | 1878 | 1749 | 806 | 1196 | 21 | 96 |
| 40 | 16384 | 17 | 13424 | 14431 | 1717 | 643 | 101 | 542 | 376 | 600 | 350 | 578 | 10 | 28 |
| 38 | 8192 | 0 | 7605 | 7815 | 186 | 76 | 0 | 76 | 62 | 58 | 1 | 33 | 0 | 0 |
| 118 | 4096 | 0 | 4094 | 4094 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| trial_number | recovered_n | supported_at100_and134_n | count134_q0.05 | count134_q0.5 | count134_q0.95 | prevalence134_q0.05 | prevalence134_q0.5 | prevalence134_q0.95 | conditional_magnitude134_q0.05 | conditional_magnitude134_q0.5 | conditional_magnitude134_q0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 140 | 5017 | 2358 | 1 | 351 | 1321.4 | 7.346427e-07 | 0.0002578596 | 0.0009707568 | 0.3822136 | 0.7601516 | 1.248999 |
| 150 | 2694 | 1349 | 1 | 542.5 | 2322.45 | 7.346427e-07 | 0.0003985436 | 0.001706171 | 0.2763955 | 0.4824224 | 0.7289666 |
| 40 | 643 | 258 | 1 | 610 | 2771.3 | 7.346427e-07 | 0.000448132 | 0.002035915 | 0.4024325 | 0.7069154 | 1.046946 |
| 38 | 76 | 61 | 767.5 | 2301 | 7216.5 | 0.0005638382 | 0.001690413 | 0.005301549 | 0.7269993 | 0.9890318 | 1.44132 |
| 118 | 0 | 0 | nan | nan | nan | nan | nan | nan | nan | nan | nan |

140recovers5017features inactive67M:4024supported134M and993rare.3318were active100M,3639had33M/50M activity;1571features active67M become inactive134M. Recovery is therefore a mixture of new/recurrent support and turnover, not proof of novelty or usefulness. Saved recovered_features.csv includes allfive count coordinates, prevalence and conditional magnitude. Adjacent and33→134/67→134 transition matrices, persistent inactivity/support and repeated category switches are recorded. A≥10 count is descriptive support on the same training corpus, not held-out generalization. Activation-mass shares and effective counts are reported independently of utilization; no semantic redundancy/absorption/splitting claims.

### Feature Geometry

Prioritized140and40 without a dense feature×feature matrix. Same-index encoder/decoder cosine and norm-change distributions compare67M/134M for all, reactivated, persistently supported and persistently inactive groups. Zero-norm directions are explicitly excluded with support counts; none occurred in these groups.

| trial_number | direction | group | n_features | valid_cosines | zero_norm_excluded | cosine_median | cosine_min | norm_change_median |
|---|---|---|---|---|---|---|---|---|
| 140 | decoder | all | 32768 | 32768 | 0 | 0.8721719 | -0.1339264 | 1.431017e-08 |
| 140 | decoder | reactivated | 5017 | 5017 | 0 | 0.1029312 | -0.1061766 | 5.052519e-05 |
| 140 | decoder | persistent_supported_all5 | 18036 | 18036 | 0 | 0.920545 | 0.03430262 | -2.739859e-05 |
| 140 | decoder | persistent_inactive_all5 | 677 | 677 | 0 | 0.8181458 | 0.4181061 | 1.328498e-09 |
| 140 | encoder | all | 32768 | 32768 | 0 | 0.8205309 | 0.1034802 | 0.2341118 |
| 140 | encoder | reactivated | 5017 | 5017 | 0 | 0.4703278 | 0.1403832 | 0.3929657 |
| 140 | encoder | persistent_supported_all5 | 18036 | 18036 | 0 | 0.8798781 | 0.3119925 | 0.2327049 |
| 140 | encoder | persistent_inactive_all5 | 677 | 677 | 0 | 0.6172755 | 0.3303154 | 0.1160706 |
| 40 | decoder | all | 16384 | 16384 | 0 | 0.910471 | -0.1097424 | -2.772929e-05 |
| 40 | decoder | reactivated | 643 | 643 | 0 | 0.1235849 | -0.1097424 | 0.0001736197 |
| 40 | decoder | persistent_supported_all5 | 13424 | 13424 | 0 | 0.9198046 | 0.2127993 | -6.480477e-05 |
| 40 | decoder | persistent_inactive_all5 | 17 | 17 | 0 | 0.8601188 | 0.653313 | -3.977727e-09 |
| 40 | encoder | all | 16384 | 16384 | 0 | 0.8587889 | 0.1000516 | 0.2371416 |
| 40 | encoder | reactivated | 643 | 643 | 0 | 0.4975942 | 0.119954 | 0.3002755 |
| 40 | encoder | persistent_supported_all5 | 13424 | 13424 | 0 | 0.8708771 | 0.3484322 | 0.2346492 |
| 40 | encoder | persistent_inactive_all5 | 17 | 17 | 0 | 0.5483075 | 0.3104298 | 0.05021442 |

140reactivated decoder median cosine.10293 versus.92054 for persistent support indicates substantial direction change. It does not establish a new concept, semantic preservation, feature absorption or causal recovery. Encoder norms, prevalence and conditional magnitude are descriptive accompanying measurements.

### Sequence-Level Behavioral Heterogeneity

Exactzero paired changes define the unchanged category; it is not a statement of biological equivalence. No difficult proteins are excluded. Tail behavior, relative and signed absoluteNLL,KL,baseline denominator, length, NMSE,top1 and benign family support are retained; family means require n≥5 and remain descriptive.

| trial_number | stage | fraction_improved | fraction_worsened | fraction_unchanged_exact | median_paired_nll_improvement_pp | relative_nll_degradation_pct_q0.9 | relative_nll_degradation_pct_q0.95 | relative_nll_degradation_pct_q1 | fraction_gt10 | fraction_gt50 |
|---|---|---|---|---|---|---|---|---|---|---|
| 140 | 67M | 0.671875 | 0.328125 | 0 | 0.6254142 | 18.10031 | 27.48405 | 83.10702 | 0.1835938 | 0.01953125 |
| 140 | 134M | 0.671875 | 0.328125 | 0 | 0.6254142 | 15.65447 | 24.17919 | 77.42908 | 0.1757812 | 0.01953125 |
| 150 | 67M | 0.5703125 | 0.4296875 | 0 | 0.2509162 | 13.11631 | 22.22198 | 67.29176 | 0.1367188 | 0.0078125 |
| 150 | 134M | 0.5703125 | 0.4296875 | 0 | 0.2509162 | 10.89246 | 19.07647 | 67.77287 | 0.1132812 | 0.00390625 |
| 40 | 67M | 0.6484375 | 0.3515625 | 0 | 0.4670727 | 17.74459 | 28.34011 | 85.45124 | 0.2109375 | 0.01953125 |
| 40 | 134M | 0.6484375 | 0.3515625 | 0 | 0.4670727 | 16.88666 | 26.73082 | 87.78753 | 0.1835938 | 0.015625 |
| 38 | 67M | 0.484375 | 0.515625 | 0 | -0.05550903 | 23.51298 | 31.17235 | 91.44503 | 0.3007812 | 0.0234375 |
| 38 | 134M | 0.484375 | 0.515625 | 0 | -0.05550903 | 22.62719 | 34.96873 | 87.96732 | 0.2929688 | 0.02734375 |
| 118 | 67M | 0.5351562 | 0.4648438 | 0 | 0.09724856 | 32.85777 | 47.29324 | 90.25806 | 0.4257812 | 0.03515625 |
| 118 | 134M | 0.5351562 | 0.4648438 | 0 | 0.09724856 | 32.30187 | 45.57699 | 94.93513 | 0.40625 | 0.0390625 |

| trial_number | n_sequences | improve_both | improve_first_only | improve_second_only | worsen_both | unchanged_at_least_one | spearman_shared_checkpoint_effects | scope |
|---|---|---|---|---|---|---|---|---|
| 140 | 256 | 111 | 64 | 61 | 20 | 0 | -0.0826276 | descriptive; shared67M checkpoint induces dependence |
| 150 | 256 | 70 | 81 | 76 | 29 | 0 | -0.3662652 | descriptive; shared67M checkpoint induces dependence |
| 40 | 256 | 126 | 74 | 40 | 16 | 0 | -0.2000737 | descriptive; shared67M checkpoint induces dependence |
| 38 | 256 | 66 | 103 | 58 | 29 | 0 | -0.3595409 | descriptive; shared67M checkpoint induces dependence |
| 118 | 256 | 91 | 101 | 46 | 18 | 0 | -0.1689138 | descriptive; shared67M checkpoint induces dependence |

Cross-stage effects share67M, inducing dependence; their correlations and four improvement/worsening groups are not independent replicates or causal evidence. Some tails can worsen despite lower means; all observations remain in eligibility.

### Numerical versus Behavioral Fidelity

Within-candidate/cohort and cross-candidate/fixed-checkpoint association tables are separate, with no independent-row significance test.140/40/150improve full-validation numerical and behavioral metrics;38latestNMSE andNLL worsen;118slightNMSE improvement brings negligible behavioral benefit. Development fluctuations differ from full validation. HighEV does not imply fidelity:140EV.956787 still hasNLL5.922777%,KL.135764 andtop1.770077.150meanNLL4.571960% is meaningful diagnostic progress butKL.108024 andtop1.793582 remain far from.05/.85. These patterns motivate separately controlled objective research, not proof of a causal objective defect.

### Updated Production Qualification

| trial_number | relative_delta_nll_pct | relative_delta_nll_ci_low | relative_delta_nll_ci_high | kl_base_to_patched | mean_l0 | nmse | explained_variance | top1_agreement | final_training_corpus_dictionary_utilization |
|---|---|---|---|---|---|---|---|---|---|
| 140 | 5.922777 | 4.684265 | 7.222683 | 0.135764 | 31.94161 | 0.02806775 | 0.9567875 | 0.770077 | 0.8450623 |
| 150 | 4.57196 | 3.599265 | 5.600276 | 0.1080238 | 63.91164 | 0.02212809 | 0.9658227 | 0.7935818 | 0.9160767 |
| 40 | 7.128036 | 5.787177 | 8.559556 | 0.146328 | 31.97148 | 0.02992504 | 0.9539025 | 0.7606313 | 0.9577026 |
| 38 | 9.854312 | 8.304851 | 11.42811 | 0.1767131 | 31.91659 | 0.03470391 | 0.9465649 | 0.7382808 | 0.9991455 |
| 118 | 13.29638 | 11.46673 | 15.16536 | 0.2101117 | 32.14698 | 0.03827961 | 0.9409562 | 0.7156113 | 1 |

| trial_number | technical_qualified | sparsity_feasible | mean_NLL_point_target | upper_NLL_CI_target | all_measured_targets_met | independent_seeds | independent_confirmation | overall_production_ready |
|---|---|---|---|---|---|---|---|---|
| 140 | True | True | False | False | False | NOT RUN | NOT RUN | False |
| 150 | True | False | True | False | False | NOT RUN | NOT RUN | False |
| 40 | True | True | False | False | False | NOT RUN | NOT RUN | False |
| 38 | True | True | False | False | False | NOT RUN | NOT RUN | False |
| 118 | True | False | False | False | False | NOT RUN | NOT RUN | False |

Every frozen target, observed value and signed margin is in production_qualification.csv.150pointNLLPASS, upperCI5.600276%FAIL, L063.911645FAIL,KL/top1/utilizationFAIL.140bestfeasible stillNLLFAIL andutilization.845062<.95.40nowpassesL0/EV/utilization butfailsNLL/KL/top1.38EVandbehaviorfail.118L032.146984is truly infeasible, not rounded. Inactive and utilization are complements, not independent votes for ranking. Independentseeds and confirmationNOTRUN; overall readinessFALSE.

### Frozen268M Continuation Decision

**PROCEED WITH PRESPECIFIED 268M CAMPAIGN.** Original protocolSHA256 `4ac5edd8542bbe937f46469ba8a9be7baf0b9fef4ba39c67770399e4b56b54f6` is unchanged. Its numeric floors and strict CIs are applied before any268M results; no threshold was relaxed.

| trial_number | criterion | observed | required | direction | signed_margin | status |
|---|---|---|---|---|---|---|
| 140 | nll_improvement_pp | 0.8815312937113049 | 0.25 | lower | 0.6315313 | PASS |
| 140 | nll_change_ci_high | -0.6477332929433031 | 0 | strict_upper | 0.6477333 | PASS |
| 140 | kl_reduction | 0.010851377208382475 | 0.003 | lower | 0.007851377 | PASS |
| 140 | kl_change_ci_high | -0.008687788679344523 | 0 | strict_upper | 0.008687789 | PASS |
| 140 | utilization_change | 0.10516357421875 | -0.02 | lower | 0.1251636 | PASS |
| 140 | l0_lower | 31.941607777761387 | 16 | lower | 15.94161 | PASS |
| 140 | l0_upper | 31.941607777761387 | 32 | upper | 0.05839222 | PASS |
| 140 | identity | 0.0 | 0 | equal | -0 | PASS |
| 140 | hook | True | 1 | lower | 0 | PASS |
| 140 | backbone | True | 1 | lower | 0 | PASS |
| 140 | numerical_validity | True | 1 | lower | 0 | PASS |
| 150 | nll_improvement_pp | 0.6393446361682891 | 0.25 | lower | 0.3893446 | PASS |
| 150 | nll_change_ci_high | -0.3716108221331526 | 0 | strict_upper | 0.3716108 | PASS |
| 150 | kl_reduction | 0.007662036672627435 | 0.003 | lower | 0.004662037 | PASS |
| 150 | kl_change_ci_high | -0.005527101953475722 | 0 | strict_upper | 0.005527102 | PASS |
| 150 | utilization_change | 0.0576171875 | -0.02 | lower | 0.07761719 | PASS |
| 150 | l0_lower | 63.91164451263591 | 16 | lower | 47.91164 | PASS |
| 150 | l0_upper | 63.91164451263591 | 32 | upper | -31.91164 | FAIL |
| 150 | identity | 0.0 | 0 | equal | -0 | PASS |
| 150 | hook | True | 1 | lower | 0 | PASS |
| 150 | backbone | True | 1 | lower | 0 | PASS |
| 150 | numerical_validity | True | 1 | lower | 0 | PASS |
| 40 | nll_improvement_pp | 0.6180151652042696 | 0.25 | lower | 0.3680152 | PASS |
| 40 | nll_change_ci_high | -0.4154571600301097 | 0 | strict_upper | 0.4154572 | PASS |
| 40 | kl_reduction | 0.006354022276354952 | 0.003 | lower | 0.003354022 | PASS |
| 40 | kl_change_ci_high | -0.004581699548680259 | 0 | strict_upper | 0.0045817 | PASS |
| 40 | utilization_change | 0.01788330078125 | -0.02 | lower | 0.0378833 | PASS |
| 40 | l0_lower | 31.97148252511692 | 16 | lower | 15.97148 | PASS |
| 40 | l0_upper | 31.97148252511692 | 32 | upper | 0.02851747 | PASS |
| 40 | identity | 0.0 | 0 | equal | -0 | PASS |
| 40 | hook | True | 1 | lower | 0 | PASS |
| 40 | backbone | True | 1 | lower | 0 | PASS |
| 40 | numerical_validity | True | 1 | lower | 0 | PASS |
| 38 | nll_improvement_pp | -0.13652116199591546 | 0.25 | lower | -0.3865212 | FAIL |
| 38 | nll_change_ci_high | 0.4515481076849025 | 0 | strict_upper | -0.4515481 | FAIL |
| 38 | kl_reduction | -0.0010862012331926975 | 0.003 | lower | -0.004086201 | FAIL |
| 38 | kl_change_ci_high | 0.004067891077102106 | 0 | strict_upper | -0.004067891 | FAIL |
| 38 | utilization_change | 0.0091552734375 | -0.02 | lower | 0.02915527 | PASS |
| 38 | l0_lower | 31.916586754791023 | 16 | lower | 15.91659 | PASS |
| 38 | l0_upper | 31.916586754791023 | 32 | upper | 0.08341325 | PASS |
| 38 | identity | 0.0 | 0 | equal | -0 | PASS |
| 38 | hook | True | 1 | lower | 0 | PASS |
| 38 | backbone | True | 1 | lower | 0 | PASS |
| 38 | numerical_validity | True | 1 | lower | 0 | PASS |
| 118 | nll_improvement_pp | 0.023691815295023906 | 0.25 | lower | -0.2263082 | FAIL |
| 118 | nll_change_ci_high | 0.2658700777297778 | 0 | strict_upper | -0.2658701 | FAIL |
| 118 | kl_reduction | 0.0005656532484863456 | 0.003 | lower | -0.002434347 | FAIL |
| 118 | kl_change_ci_high | 0.0027230921752561597 | 0 | strict_upper | -0.002723092 | FAIL |
| 118 | utilization_change | 0.0 | -0.02 | lower | 0.02 | PASS |
| 118 | l0_lower | 32.146983756989215 | 16 | lower | 16.14698 | PASS |
| 118 | l0_upper | 32.146983756989215 | 32 | upper | -0.1469838 | FAIL |
| 118 | identity | 0.0 | 0 | equal | -0 | PASS |
| 118 | hook | True | 1 | lower | 0 | PASS |
| 118 | backbone | True | 1 | lower | 0 | PASS |
| 118 | numerical_validity | True | 1 | lower | 0 | PASS |

| trial_number | formal_candidate_gate | contextual_candidate_gate | development_nll_change |
|---|---|---|---|
| 140 | PASS | PASS | -1.431233 |
| 150 | FAIL | FAIL | -0.1468969 |
| 40 | PASS | INCONCLUSIVE | 0.2806904 |
| 38 | FAIL | FAIL | -0.211985 |
| 118 | FAIL | FAIL | 0.9554 |

Formal140and40pass.40has development disagreement and a contextualINCONCLUSIVE verdict;140has concordant development and scalar numerical sensitivities and satisfies the global appropriate-sparse-candidate trigger.38cannot pass through utilization alone;118cannot pass rounding;150cannot pass the sparse trigger through its densepoint result. This is resource/benefit justification, not production qualification, automatic authorization or permission to drop candidates. A140/40-only campaign might be efficient, but would be a separate explicitly approved protocol; the current default remains allfive.

### Behavior-Aware Methodological Readiness

PARTIAL, unchanged. Prior supported non-memory-optimized backend validates frozen input gradients, masks, identity, finiteSAEgradients, weighted accumulation,foursteps and model/optimizer restore. Outstanding serial/padded objective difference.00851495, disabled per-forward decoder normalization versus production policy, no long-run/throughputmatched/seed evidence remain. No new behavior-aware GPU work was needed or run inSprint5C. Proposed follow-up: analytical mask/pooling checks, repeatednative/identity comparisons acrossserial/padded execution, one canonical projection policy at optimizer boundaries, exactRNGrecovery, then bounded64–256step benign paired-objective pilot before production-scale claims. Existing3.59s/.852GiB fixture is contextual, not a resource guarantee atlargerbatch. Do not claim a new objective will outperform MSE before testing it.

### Dictionary-Quality Methodology

The unchanged objective recovered substantial support, so67M inactivity was not universally irreversible. Persistent allfive inactivity remains677features for140 and17for40, while broader recovery and direction drift are measurable. Preserve the existing current/tied-initialization/AuxK design as a separate option; do not automatically resample or enable auxiliary losses. First assess the next conventional endpoint and seed stability. Synthetic dead-window/residual-detach/zero-aux/gradient/orientation/recovery tests and a resource smoke are prerequisites to a controlled factorial pilot. Full corpus coverage does not establish semantic completeness or held-out feature usefulness.

### Independent Seed Replication Preparation

Prepared, NOT RUN. Recommend140and40 as primary configurations after the conditional268M endpoint;150may be a separately labeled dense diagnostic.38/118remain controlled references with lower production-development priority. Fresh initseeds42/43/44,dataorder42 isolate initialization effects; continued42checkpoints are not independent seeds. Lock exactconfig,normalization,corpus,budget,checkpoint-selection,metrics/cohorts andthresholds before newseed outcomes. If268M is not authorized, separately lock134M for developmental replication rather than silently mixbudgets. Existing42can count only with exact locked protocol/budget; fullseed summaries mean/SD/range differ from sequencebootstrapCIs. Linear planning: fresh268M training is roughly4× the measured latest67M-added training interval, plus newly measuredload/evaluation cost; two newseeds per140/40 require several GPUhours, not a completed experiment. Reserved368outcomes remain untouched until all selection/replication prerequisites are met.

### Scientific Validation Gates

| gate | status | evidence |
|---|---|---|
| A | PASS | Retained verified tuple6=block5out/block6in and live/cache equivalence |
| B | PASS | Exact identity in new paired validation and isolated backend fixture |
| C | PARTIAL | Dense150 pointtargetPASS4.571960%, upperCI/sparsityFAIL; every sparsity-feasible mean remains>5%; no overall sparse behaviorPASS |
| D | PASS | Signed next-token scoring retained; new analytical differentiable KL alignment test passes |
| E | PARTIAL | Cluster-disjoint internal data; no untouched external confirmation |
| F | BLOCKED | No protease steering/generation/causal promotion |
| G | PASS | Paired same-process protocol retained; strict cross-process backbone equality unresolved |
| H | PASS | Prior matched conventional controls retained within old training-domain scope; new-domain baselines NOT RUN |
| I | PASS | Completed equal-token bounded screening reconciles; not convergence |
| J | PARTIAL | 40meetsL0/EV/utilization;140utilizationrecoversbutstill<.95; support andgeometry notsemanticinterpretability |
| K | NOT RUN | Finalist replication/locked confirmation not completed |
| L | PASS | Frozen study read-only; all records/checkpoint hashes reconcile |
| M | PASS | Existing launcher previously tested; source/design hashes and idle-GPU/lock/restore preflight retained for134M |
| N | PASS | Frozen conservative benign corpus and boundaries retained; preferred scale not met |
| O | PASS | Prior cache provenance/integrity retained; no new extraction or payload changes |
| P | PARTIAL | Three matched validation checkpoints show diminishingreturns; no asymptoticconvergence claim |
| Q | BLOCKED | No candidate meets allmeasuredtargets; seeds and independentconfirmation NOTRUN |
| R | PASS | 200 source records/objectives/constraints/checkpoints reconcile;0 discrepancies |
| S | PASS | Five contrasting finalists frozen before new training outcomes |
| T | PASS | Prior exactGPUrestore scope retained; allnewlatestCPUstate/sample/provenance checks pass |
| U | PARTIAL | 140/40/150 continuingvalidationbenefit;38pointregression uncertain;118apparentplateau with CIspanningzero |
| V | NOT RUN | Fresh independent42/43/44 replication recommendations prepared; no runs |
| W | NOT RUN | Reserved368outcomes untouched; independentconfirmation prerequisites unmet |
| X | PASS | Originalfrozen268Mcriteria pass through140, with developmentcorroboration and robustalgebraicsensitivity.40formalpasscaveat retained. Noauthorization orproductionPASS implied. |

GateC recognizes dense150point success without claiming sparse behavioralPASS. GateXPASS is independent of gateQBLOCKED. GateU retains candidate-specific improvement, apparentplateau, regression and uncertainty; completion is not convergence.

### Figures Generated

| figure_number | title | output_paths |
|---|---|---|
| 1 | complete_training_trajectories | figures/20261211/sprint5c/01_complete_training_trajectories.pdf;figures/20261211/sprint5c/01_complete_training_trajectories.svg;figures/20261211/sprint5c/01_complete_training_trajectories.png |
| 2 | numerical_development_validation | figures/20261211/sprint5c/02_numerical_development_validation.pdf;figures/20261211/sprint5c/02_numerical_development_validation.svg;figures/20261211/sprint5c/02_numerical_development_validation.png |
| 3 | behavioral_convergence | figures/20261211/sprint5c/03_behavioral_convergence.pdf;figures/20261211/sprint5c/03_behavioral_convergence.svg;figures/20261211/sprint5c/03_behavioral_convergence.png |
| 4 | paired_checkpoint_benefit | figures/20261211/sprint5c/04_paired_checkpoint_benefit.pdf;figures/20261211/sprint5c/04_paired_checkpoint_benefit.svg;figures/20261211/sprint5c/04_paired_checkpoint_benefit.png |
| 5 | marginal_training_returns | figures/20261211/sprint5c/05_marginal_training_returns.pdf;figures/20261211/sprint5c/05_marginal_training_returns.svg;figures/20261211/sprint5c/05_marginal_training_returns.png |
| 6 | dictionary_recovery | figures/20261211/sprint5c/06_dictionary_recovery.pdf;figures/20261211/sprint5c/06_dictionary_recovery.svg;figures/20261211/sprint5c/06_dictionary_recovery.png |
| 7 | feature_states_concentration | figures/20261211/sprint5c/07_feature_states_concentration.pdf;figures/20261211/sprint5c/07_feature_states_concentration.svg;figures/20261211/sprint5c/07_feature_states_concentration.png |
| 8 | numerical_behavioral_fidelity | figures/20261211/sprint5c/08_numerical_behavioral_fidelity.pdf;figures/20261211/sprint5c/08_numerical_behavioral_fidelity.svg;figures/20261211/sprint5c/08_numerical_behavioral_fidelity.png |
| 9 | within_trajectory_feature_geometry | figures/20261211/sprint5c/09_within_trajectory_feature_geometry.pdf;figures/20261211/sprint5c/09_within_trajectory_feature_geometry.svg;figures/20261211/sprint5c/09_within_trajectory_feature_geometry.png |
| 10 | sequence_behavior_heterogeneity | figures/20261211/sprint5c/10_sequence_behavior_heterogeneity.pdf;figures/20261211/sprint5c/10_sequence_behavior_heterogeneity.svg;figures/20261211/sprint5c/10_sequence_behavior_heterogeneity.png |
| 11 | fidelity_dictionary_quality | figures/20261211/sprint5c/11_fidelity_dictionary_quality.pdf;figures/20261211/sprint5c/11_fidelity_dictionary_quality.svg;figures/20261211/sprint5c/11_fidelity_dictionary_quality.png |
| 12 | numerical_repeatability | figures/20261211/sprint5c/12_numerical_repeatability.pdf;figures/20261211/sprint5c/12_numerical_repeatability.svg;figures/20261211/sprint5c/12_numerical_repeatability.png |
| 13 | production_qualification | figures/20261211/sprint5c/13_production_qualification.pdf;figures/20261211/sprint5c/13_production_qualification.svg;figures/20261211/sprint5c/13_production_qualification.png |
| 14 | frozen_268m_decision | figures/20261211/sprint5c/14_frozen_268m_decision.pdf;figures/20261211/sprint5c/14_frozen_268m_decision.svg;figures/20261211/sprint5c/14_frozen_268m_decision.png |
| 15 | optimizer_computational_diagnostics | figures/20261211/sprint5c/15_optimizer_computational_diagnostics.pdf;figures/20261211/sprint5c/15_optimizer_computational_diagnostics.svg;figures/20261211/sprint5c/15_optimizer_computational_diagnostics.png |

All15requested sets exported as vectorPDF/SVG and300dpiPNG, with source tables, plotting commands, purposes, interpretations and limitations. Colors remain consistent withSprint5B. Principal figures regenerate from compact summaries without models/checkpoints/SQLite. Gate and production dashboards show actual values/margins and distinguish contextual/ineligible/NOTRUN conditions. A mixedboolean/numeric table-format error initially interrupted rendering and delayed the summarymanifest; logs were retained, formatting corrected and the fullsuite regenerated. No scientific measurements were changed to repair a figure.

### Code and Infrastructure Changes

Added `analysis/sprint5c_prepare.py`, `analysis/sprint5c_summary.py`, `analysis/sprint5c_figures.py`, `analysis/sprint5c_analysis.py`, `analysis/sprint5c_report.py`, `tests/test_sprint5c.py`. Root.gitignore adds narrowly scoped134Msummary exceptions; today'sreport is appended only. Frozen campaign/training/evaluation/model/submodule sources, source fingerprints, original protocol, checkpoints and previous summary/figure directories remain unchanged. The new analysis reuses helpers without calling the67M-specific Sprint5B main.

### Tests and Reproducibility

Baseline118passed/23warnings; focused24passed/2warnings; full134passed/23warnings. Regression cases cover inclusive floors/strictCIzero, inadequateKL orNLL benefit, excessiveutilizationloss,dense/just-above32ineligibility,missing/nonfinite metrics,improvement-vs-change signs,denominator algebra,reactivation/rarity,source sampler replay corruption/boundary state,multi-stagecoordinates/duplicates and measuredruntimeprojection. Existing pairedclusterbootstrap/provenance/identity/normalization/checkpoint/reportpreservation tests remain passing. No warnings suppressed: upstreamFlashAttentionAMPdeprecation andOptunaexperimental/heartbeat notices retain their documented meaning; locks/processchecks remain authoritative.

Commands use `/home/svs25/.conda/envs/sae/bin/python`, task-localcoherentOptuna4.5 via`PYTHONPATH=$PWD/results/20261210/sprint4/runtime_packages`. Executed: `python -m analysis.sprint5c_analysis`; `python -m analysis.sprint5c_prepare`; `python -m analysis.sprint5c_summary`; `python -m analysis.sprint5c_figures --from-summary results/summaries/sprint5_finalist_convergence_134m`; `python -m pytest -q`. Source SHA inventory and actual logs are undermanifests/logs. No new activation extraction, expensive backbone evaluation, training, package installation or upstream changes.

### Computational Resources

Actual134Mstage **2940.803729s**, not the previous46.3minute estimate. Measured-window versus inferred-training timing is explicit below. Campaign peakGPUmemory is NOT RECORDED, never substituted from an oldsmoke.

| trial_number | observed_candidate_window_seconds | training_interval_less_evaluation_seconds | development_seconds | full_validation_seconds | dictionary_seconds | loading_IO_residual_seconds | approx_tokens_per_second |
|---|---|---|---|---|---|---|---|
| 140 | 831.9847 | 761.6796 | 7.653356 | 30.7228 | 20.02141 | 11.90757 | 88106.42 |
| 150 | 819.555 | 755.8212 | 7.676151 | 30.64942 | 20.08491 | 5.323336 | 88789.34 |
| 40 | 461.7055 | 403.4101 | 7.63457 | 30.52257 | 16.3455 | 3.792682 | 166353.9 |
| 38 | 340.1118 | 285.1663 | 7.621255 | 30.28533 | 14.88329 | 2.155649 | 235332.4 |
| 118 | 487.4178 | 431.4677 | 7.554743 | 30.19624 | 16.56565 | 1.633403 | 155536.2 |

Conditional268M adds134,217,728tokens each,671,088,640aggregate. Timingmodel doubles measuredtrainingintervals from the lateststage, retains the same2development/2dictionary/1full-validation pattern and I/Oresidual. Projection **92.97minutes**, or **111.57minutes** with20%headroom, not an executed result. Additional retained checkpoints **1.737GiB**, pluslargestatomictemporary300.5MiB, logs andevaluationdata;20GiBfree-spaceguard. Filesystem/GPU contention may changecost.

| trial_number | projected_training_seconds | recorded_evaluation_seconds | loading_IO_residual_seconds | projected_candidate_seconds |
|---|---|---|---|---|
| 140 | 1523.359 | 58.39757 | 11.90757 | 1593.664 |
| 150 | 1511.642 | 58.41048 | 5.323336 | 1575.376 |
| 40 | 806.8203 | 54.50264 | 3.792682 | 865.1156 |
| 38 | 570.3326 | 52.78987 | 2.155649 | 625.2781 |
| 118 | 862.9355 | 54.31663 | 1.633403 | 918.8855 |

Engineering state:`READY_NOT_LAUNCHED`. Host/GPU7UUID,occupancy,freeVRAM,disk,CUDA-enabledTorch andpinnedOptuna were checked without a new GPUexperiment. GPUis notreserved;launcher rechecks currentavailability.

### Conditional Launch Commands

Scientific and engineering prerequisites pass; **explicit user authorization is still required**. The command was verified but NOT EXECUTED:

```bash
cd /home/svs25/SAE
RUN_DIR="$PWD/results/20261211/sprint5/convergence"
nohup bash "$PWD/scripts/launch_sprint5_convergence.sh" \
  --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c \
  --through-tokens 268435456 \
  >> "$RUN_DIR/campaign.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/campaign.pid"
```

Monitor `tail -f "$RUN_DIR/campaign.log"`, `cat "$RUN_DIR/status.json"`, `nvidia-smi -i 7`. Read the actualPID fromstatus.json and verify its exactcommand withps; the stalePIDfile from a rejected duplicate is not authoritative. Only then `kill -TERM "$ACTIVE_PID"`;waitSTOPPED/releasedlock and repeatidenticallaunchtoresumelatestdurablecheckpoint. Source/design/GPUguard and60secondrecoverypolicy remain unchanged; abruptfailuremayreplayunsavedsteps,whichfutureauditsmustflag. At201,326,592and268,435,456 retain development/fulltrainingdictionary checkpoints;fullvalidationonly268,435,456. Futurecompletion appendsactualAmerica/New_Yorkresearchdate. FullPIDverification/resumeinstructions inprotocols/CONDITIONAL_268M.md.

### Remaining Blockers

No overallproductionqualification; no strict-sparse meanNLL<5; dense150upperCI/sparsity/KL/top1/utilizationfail;40developmentdisagreement;38/118weaklatestbenefit. Numerical-run uncertainty isnot inbiologicalCIs. Native logits/repeatedsame-processcontrol unavailable/notrun. Same-index recovery doesnot establish semantics; feature support measuredontrainingcorpusnotconfirmation. Behavior-awarebatching/projection/longrun issues unresolved. Seeds/confirmationNOTRUN. ActualcampaignGPUpeaknotrecorded. Historicalcacheextractioncommit/remotehomology/data-scale limitations remain; no sourceeligibility relaxed.

### Research Conclusions

The completed134Mexperiment justifies one further **prespecified allfive** conventional-training stage through268M under the unchanged empiricalrule, driven by140's corroborated sparse benefit anddictionaryrecovery. This is not a guarantee of thresholdcrossing or eventualproductionquality. Marginalreturns diminish and38/118 offer weakproduction-developmentpromise, but removingthem would be a separate approvedexperimentaldesign. Continue targetedmethodologicalvalidation inparallel only when independently authorized;do not replace a negative outcome with a favorable objective or alter thiscampaign.

### Immediate Next Steps

1. Obtain explicit authorization before the verified268Mstage;do not launchautomatically.
2. Reassess allfive same-budget outcomes,pairedbenefits,tailbehavior,L0/dictionarysupport andcost at the last frozenstage;no indefiniteextension presumed.
3. Lock140/40 configurationandbudget for independentseeds42/43/44;optionally include150asdensediagnostic.
4. Resolvebehavior-awarepadding/projection/accounting/recovery issues before anyproduction-objective comparison.
5. Keep tiedinit/AuxK a separate gatedoption ifpersistentsupport/stability evidence warrants it;reservedfinal evaluation onlyafterlockedreplication.

### Git-Trackable Summaries

`results/summaries/sprint5_finalist_convergence_134m` contains compact numerical/configuration/decision artifacts sufficient for allprincipal figures and independent gate review. Existing67Msummary remains untouched. Includes allrequestedfilenames plus checkpoint/sample/milestone audit,geometry/recovery,drift,qualification-tier andassociation supplements. No checkpoints,SQLite,rawactivation orper-tokenpayloads. Normalgitcheck-ignore checks pass;no force-add/commit/push/reset/discard.

### Historical Artifact Integrity

PASS: **3124historicalpaths** checked. Original reportprefix **217857bytes**, SHA256`b2e579ae8c393c747812a1d3236300a82d72a41adf387ebac756bc12194f72de`, preserved exactly, includingall20milestones. Allotherhistoricalartifacts unchanged; source/milestone/latestweights explicitlyhashed duringaudit, whileenormousactivationpayloadsexistingmetadata+size/mtimeavoidredundantfullhashing. SourceprotocolSHA remains4ac5edd8542bbe937f46469ba8a9be7baf0b9fef4ba39c67770399e4b56b54f6. No canonicalresult repair or olddirectory overwrite.

### Artifact Manifest

manifests/experiment_manifest.csv recordsactualstatesincludingfailedrenderattempts;artifact_manifest.csv listsnewpaths/sizes/hashes/purposes;historical_before/after.json preservesintegrity;source_fingerprints.json recordsnewcodeandfrozenlauncherhashes;scientific_gates.csv includesA–X;figure_manifest.csv recordsall15realfigureinputs/outputs/commands/interpretation/limitations. Protocolsrecordverifiedconditionalcommand/resourcesandfollow-upreadiness;no downstreamworkisclaimedcomplete.


### Sprint 5C Closing Handoff

The final recommendation is **PROCEED WITH PRESPECIFIED 268M CAMPAIGN.** This is the original frozen empirical decision, not a forecast of production success. Trial140 supplies the corroborated sparse trigger; trial40's formal pass retains development uncertainty. All five configurations remain in the existing design. The verified command is ready but **has not been executed**; explicit user authorization is required.

The final full suite passed **134 tests with 23 existing warnings**. Fifteen figure sets were generated in PDF, SVG and 300-DPI PNG, and all principal figures regenerated using compact numerical summaries alone. The final budget dashboard and feature-geometry figure were visually inspected. Frozen campaign code and the original decision protocol remain unchanged. Failed initial formatting/manifest-generation logs were preserved, and no measurement was edited to repair a plot.

An additional scalar sensitivity check for dense trial150 gives a134M mean relative NLL of4.576256% using the67M native baseline, compared with the primary4.571960%. Its sensitivity95% upper bound remains5.636930%, so the point crossing is not a confirmed robust threshold achievement. This is algebraic analysis of saved scalar NLLs, not an actual repeated-backbone experiment or replacement estimand.

Dictionary recovery does not establish semantic stability: trial140's recovered-feature decoder directions have median same-index cosine0.10293, versus0.92054 for features supported at all five checkpoints. Some apparent inactivity is temporary; immediate automatic AuxK or resampling is therefore not justified from the67M snapshot alone. The auxiliary-method design remains available for a separate gated comparison. Behavior-aware methodology remains PARTIAL; seeds and reserved confirmation remain NOT RUN. Causal promotion and production qualification remain BLOCKED.

The measured134M campaign took49.0134minutes. The conditional268M projection is92.9720minutes, or111.5664minutes with20% planning headroom, with1.737GiB additional retained checkpoint payload plus temporary files and logs. Actual campaign GPU peak memory was not recorded. GPU7 was idle at the closing occupancy check; the launcher must verify availability again before a future run.

Historical integrity passed for3,124 paths. The original217,857-byte report prefix, including all twenty milestone records and earlier Sprint5/5B analysis, is exact. Old studies, checkpoints, results, figures and summaries were preserved. No commit, push, reset, discard or force-add was performed.


<!-- Sprint5 milestone trial140 tokens201326592 source47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial140; total tokens201326592; exact source checkpointSHA47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0140/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9359883219003677,
    "delta_nll": 0.11646825884963619,
    "mse": 0.8835444124415517,
    "nmse": 0.03520377923268825,
    "explained_variance": 0.9467163346707821,
    "reconstruction_cosine": 0.9671592991799116,
    "kl_base_to_patched": 0.15466624085092917,
    "top1_agreement": 0.7266120249405503,
    "topk_set_overlap": 0.8172180410474539,
    "entropy_difference": 0.1077143135771621,
    "absolute_delta_nll": 0.12212827442999696,
    "relative_delta_nll_ci_low": 4.617381287040189,
    "relative_delta_nll_ci_high": 15.483877662988371,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2183603346347809,
    "reconstruction_forward_seconds": 1.2526118513196707,
    "reconstruction_inference_overhead_seconds": 0.03425151668488979,
    "relative_delta_nll_pct": 9.427240322809666,
    "mean_l0": 31.95060196102768,
    "activation_density": 0.0009750549914864404,
    "validation_dictionary_utilization": 0.778778076171875,
    "validation_unobserved_feature_fraction": 0.221221923828125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.830369334667921,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9466318313161388,
    "token_weighted_kl": 0.15380396874614807,
    "relative_of_sequence_aggregate_nll_pct": 6.401041393354404,
    "mean_l1_activation": 39.69742386036599,
    "conditional_nonzero_activation_magnitude": 1.2424624709352154,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.6409364149957791,
    "relative_error_l2": 0.18399113416671753,
    "reconstruction_norm_ratio": 0.9711875319480896,
    "l0_min": 17.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14502691626548767,
    "relative_error_median": 0.23673883080482483,
    "relative_error_p95": 0.37496462464332575,
    "kl_ci_low": 0.11409944428596645,
    "kl_ci_high": 0.19729472213221008,
    "worst_sequence_relative_nll_pct": 75.63580322265625,
    "worst_sequence_kl": 0.4499240219593048,
    "sampled_decoder_nearest_cosine_median": 0.2607879936695099,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.892333984375,
    "final_training_corpus_dead_feature_fraction": 0.107666015625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.018890380859375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00048828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.545592918992043,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 49152,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "b21a37d69b34452ed9a5808d9b5a315976b9fc352a62c6cbd414110d8aa168b5",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.95060196102768,
      -0.049398038972320535
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial140 tokens268435456 source47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial140; total tokens268435456; exact source checkpointSHA47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0140/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.925252789631486,
    "delta_nll": 0.10573268691950943,
    "mse": 0.8762192046269774,
    "nmse": 0.03489464154699817,
    "explained_variance": 0.947289889678359,
    "reconstruction_cosine": 0.9669857751578093,
    "kl_base_to_patched": 0.1441414292785339,
    "top1_agreement": 0.7338352929800749,
    "topk_set_overlap": 0.8212920166552067,
    "entropy_difference": 0.11288864372181706,
    "absolute_delta_nll": 0.11249175411649048,
    "relative_delta_nll_ci_low": 4.007639602760901,
    "relative_delta_nll_ci_high": 14.595847020880319,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2301470879465342,
    "reconstruction_forward_seconds": 1.2622794564813375,
    "reconstruction_inference_overhead_seconds": 0.03213236853480339,
    "relative_delta_nll_pct": 8.65760267933365,
    "mean_l0": 31.935459848578876,
    "activation_density": 0.0009745928908868065,
    "validation_dictionary_utilization": 0.810882568359375,
    "validation_unobserved_feature_fraction": 0.189117431640625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8480494134128094,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.934618957606116,
    "token_weighted_kl": 0.14197870753441952,
    "relative_of_sequence_aggregate_nll_pct": 5.811021401808315,
    "mean_l1_activation": 39.68778186621494,
    "conditional_nonzero_activation_magnitude": 1.242749659920148,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.6267445755484901,
    "relative_error_l2": 0.18336906703189015,
    "reconstruction_norm_ratio": 0.9713730979710817,
    "l0_min": 12.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14393867552280426,
    "relative_error_median": 0.2368689626455307,
    "relative_error_p95": 0.3777553617954254,
    "kl_ci_low": 0.10622544357320293,
    "kl_ci_high": 0.18625717899849403,
    "worst_sequence_relative_nll_pct": 75.85289001464844,
    "worst_sequence_kl": 0.4901629388332367,
    "sampled_decoder_nearest_cosine_median": 0.26791757345199585,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.91497802734375,
    "final_training_corpus_dead_feature_fraction": 0.08502197265625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.006927490234375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000518798828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.376436280086637,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.935459848578876,
      -0.06454015142112368
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.7166130326222628,
    "delta_nll": 0.07687164855801143,
    "mse": 0.7078009520191699,
    "nmse": 0.02805088366585551,
    "explained_variance": 0.956791207427159,
    "reconstruction_cosine": 0.9742498111445457,
    "kl_base_to_patched": 0.1334950616110291,
    "top1_agreement": 0.7743032913422212,
    "topk_set_overlap": 0.839302921667695,
    "entropy_difference": 0.048361138383484104,
    "absolute_delta_nll": 0.08465040061688,
    "relative_delta_nll_ci_low": 4.438932637275139,
    "relative_delta_nll_ci_high": 6.864070223248563,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.805928744375706,
    "reconstruction_forward_seconds": 10.085985325276852,
    "reconstruction_inference_overhead_seconds": 0.28005658090114594,
    "relative_delta_nll_pct": 5.629018071544124,
    "mean_l0": 31.930336515055398,
    "activation_density": 0.0009744365391557433,
    "validation_dictionary_utilization": 0.908599853515625,
    "validation_unobserved_feature_fraction": 0.091400146484375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.717213306576014,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.7138551661120296,
    "token_weighted_kl": 0.13203943839312693,
    "relative_of_sequence_aggregate_nll_pct": 4.6880353799569665,
    "mean_l1_activation": 41.474040564766426,
    "conditional_nonzero_activation_magnitude": 1.2988914333931652,
    "high_frequency_validation_latent_fraction": 0.00042724609375,
    "reconstruction_bias_l2": 0.26196438487011636,
    "relative_error_l2": 0.16506874028709717,
    "reconstruction_norm_ratio": 0.9791599465534091,
    "l0_min": 11.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13030627220869065,
    "relative_error_median": 0.2079826295375824,
    "relative_error_p95": 0.33635563254356377,
    "kl_ci_low": 0.12007228981565277,
    "kl_ci_high": 0.14809547937970818,
    "worst_sequence_relative_nll_pct": 72.35784149169922,
    "worst_sequence_kl": 0.8360996246337891,
    "sampled_decoder_nearest_cosine_median": 0.26791757345199585,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.91497802734375,
    "final_training_corpus_dead_feature_fraction": 0.08502197265625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.006927490234375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000518798828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.376436280086637,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "source_trial": 140,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15",
    "source_checkpoint_sha256": "47740b6af1833564658c5b1685c10af1c35484daa2363b8b32aeb2ad5a950625",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.930336515055398,
      -0.06966348494460206
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial150 tokens201326592 source89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial150; total tokens201326592; exact source checkpointSHA89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0150/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9102639183402061,
    "delta_nll": 0.09074379212540862,
    "mse": 0.6805188776925206,
    "nmse": 0.027096449892269447,
    "explained_variance": 0.9588825553655624,
    "reconstruction_cosine": 0.9745295122265816,
    "kl_base_to_patched": 0.1150977056240663,
    "top1_agreement": 0.7606338188052177,
    "topk_set_overlap": 0.8386067505925894,
    "entropy_difference": 0.08546987766385428,
    "absolute_delta_nll": 0.09513828364868004,
    "relative_delta_nll_ci_low": 3.4989352306261936,
    "relative_delta_nll_ci_high": 11.321321797060769,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.22906812466681,
    "reconstruction_forward_seconds": 1.2594945766031742,
    "reconstruction_inference_overhead_seconds": 0.030426451936364174,
    "relative_delta_nll_pct": 7.041341831376485,
    "mean_l0": 63.86421745066402,
    "activation_density": 0.0019489812454426276,
    "validation_dictionary_utilization": 0.914398193359375,
    "validation_unobserved_feature_fraction": 0.085601806640625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8405444119125605,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9206098385864472,
    "token_weighted_kl": 0.11362677583774022,
    "relative_of_sequence_aggregate_nll_pct": 4.98723982386076,
    "mean_l1_activation": 51.916458029508505,
    "conditional_nonzero_activation_magnitude": 0.8129193482972633,
    "high_frequency_validation_latent_fraction": 0.001007080078125,
    "reconstruction_bias_l2": 0.6444874447823459,
    "relative_error_l2": 0.16176555678248405,
    "reconstruction_norm_ratio": 0.9772616866976023,
    "l0_min": 24.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.1295076996088028,
    "relative_error_median": 0.20952357351779938,
    "relative_error_p95": 0.3318200051784515,
    "kl_ci_low": 0.08763598204823211,
    "kl_ci_high": 0.14638618538738218,
    "worst_sequence_relative_nll_pct": 52.80249786376953,
    "worst_sequence_kl": 0.3756949007511139,
    "sampled_decoder_nearest_cosine_median": 0.23468604683876038,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.94091796875,
    "final_training_corpus_dead_feature_fraction": 0.05908203125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.008026123046875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.001129150390625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.970644123852253,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 49152,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "0c4a832730e35ce0c0e0e2c238e19075564c4527f873e3de79dea3752ce633f3",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -47.86421745066402,
      31.86421745066402
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial150 tokens268435456 source89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial150; total tokens268435456; exact source checkpointSHA89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0150/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9081826284527779,
    "delta_nll": 0.08866251367908262,
    "mse": 0.6874122060835361,
    "nmse": 0.027359240863006562,
    "explained_variance": 0.9584395214915276,
    "reconstruction_cosine": 0.9743116535246372,
    "kl_base_to_patched": 0.11884586841915734,
    "top1_agreement": 0.7597918715327978,
    "topk_set_overlap": 0.8400028105825186,
    "entropy_difference": 0.08586208652559435,
    "absolute_delta_nll": 0.09653056036222551,
    "relative_delta_nll_ci_low": 3.2974118516925954,
    "relative_delta_nll_ci_high": 12.053014040930424,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2335905954241753,
    "reconstruction_forward_seconds": 1.2622090056538582,
    "reconstruction_inference_overhead_seconds": 0.028618410229682922,
    "relative_delta_nll_pct": 7.153149124584161,
    "mean_l0": 63.82946506143726,
    "activation_density": 0.0019479206866893695,
    "validation_dictionary_utilization": 0.93115234375,
    "validation_unobserved_feature_fraction": 0.06884765625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8497358858585358,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.91809304565121,
    "token_weighted_kl": 0.11734423105866994,
    "relative_of_sequence_aggregate_nll_pct": 4.872853074230758,
    "mean_l1_activation": 52.13950517116327,
    "conditional_nonzero_activation_magnitude": 0.8168563706585643,
    "high_frequency_validation_latent_fraction": 0.001129150390625,
    "reconstruction_bias_l2": 0.5481730159879384,
    "relative_error_l2": 0.16234273579902947,
    "reconstruction_norm_ratio": 0.9779060110449791,
    "l0_min": 16.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.1296267181634903,
    "relative_error_median": 0.21019615232944489,
    "relative_error_p95": 0.3336570382118225,
    "kl_ci_low": 0.08992377764225239,
    "kl_ci_high": 0.14914225056927535,
    "worst_sequence_relative_nll_pct": 62.33746337890625,
    "worst_sequence_kl": 0.337314248085022,
    "sampled_decoder_nearest_cosine_median": 0.23608168959617615,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.950592041015625,
    "final_training_corpus_dead_feature_fraction": 0.049407958984375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.002960205078125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.001220703125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.97523851506412,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "d6c607abd379f7821ea6c6602f039a374c09cece1323b2bddd006dc791d55058",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -47.82946506143726,
      31.82946506143726
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.7006046129390597,
    "delta_nll": 0.0608632359666359,
    "mse": 0.5530313164927065,
    "nmse": 0.02192572082640254,
    "explained_variance": 0.9660970063414425,
    "reconstruction_cosine": 0.9798960119951516,
    "kl_base_to_patched": 0.10577546979857289,
    "top1_agreement": 0.7970290874363855,
    "topk_set_overlap": 0.8571825136896223,
    "entropy_difference": 0.043095256627566414,
    "absolute_delta_nll": 0.06749777126138667,
    "relative_delta_nll_ci_low": 3.590457065494502,
    "relative_delta_nll_ci_high": 5.546206943210177,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.804878873750567,
    "reconstruction_forward_seconds": 10.102978006005287,
    "reconstruction_inference_overhead_seconds": 0.29809913225471973,
    "relative_delta_nll_pct": 4.526717839605226,
    "mean_l0": 63.828585338506706,
    "activation_density": 0.001947893839676108,
    "validation_dictionary_utilization": 0.9486083984375,
    "validation_unobserved_feature_fraction": 0.0513916015625,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.72457865253091,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.6979334688850727,
    "token_weighted_kl": 0.10429645620651311,
    "relative_of_sequence_aggregate_nll_pct": 3.7117582724644818,
    "mean_l1_activation": 54.21555574608263,
    "conditional_nonzero_activation_magnitude": 0.8493930338351914,
    "high_frequency_validation_latent_fraction": 0.00115966796875,
    "reconstruction_bias_l2": 0.23474594686048278,
    "relative_error_l2": 0.14589328053989448,
    "reconstruction_norm_ratio": 0.9838282773271203,
    "l0_min": 15.0,
    "l0_p05": 64.0,
    "l0_median": 64.0,
    "l0_p95": 64.0,
    "l0_max": 64.0,
    "relative_error_p05": 0.1162936232984066,
    "relative_error_median": 0.18466833233833313,
    "relative_error_p95": 0.29680320620536804,
    "kl_ci_low": 0.09512390769016292,
    "kl_ci_high": 0.11709787006459464,
    "worst_sequence_relative_nll_pct": 67.1938247680664,
    "worst_sequence_kl": 0.6542574763298035,
    "sampled_decoder_nearest_cosine_median": 0.23608168959617615,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.950592041015625,
    "final_training_corpus_dead_feature_fraction": 0.049407958984375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.002960205078125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.001220703125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.97523851506412,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "source_trial": 150,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "d6c607abd379f7821ea6c6602f039a374c09cece1323b2bddd006dc791d55058",
    "source_checkpoint_sha256": "89defeebfc19e359f2af9b880c229cffe0ad346cd0dd4fc4332f96f070a28899",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": true,
    "sparsity_constraints": [
      -47.828585338506706,
      31.828585338506706
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": true,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial40 tokens201326592 source04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial40; total tokens201326592; exact source checkpointSHA04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0040/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.9416743591427803,
    "delta_nll": 0.1221542793136905,
    "mse": 0.9082498364150524,
    "nmse": 0.03609820833662525,
    "explained_variance": 0.9454255942255259,
    "reconstruction_cosine": 0.9656117297708988,
    "kl_base_to_patched": 0.15802155382698402,
    "top1_agreement": 0.7305769184604287,
    "topk_set_overlap": 0.8177770338952541,
    "entropy_difference": 0.13602612541581038,
    "absolute_delta_nll": 0.1238746070957859,
    "relative_delta_nll_ci_low": 4.850175510853296,
    "relative_delta_nll_ci_high": 16.171652509894912,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2329066954553127,
    "reconstruction_forward_seconds": 1.2587726972997189,
    "reconstruction_inference_overhead_seconds": 0.025866001844406128,
    "relative_delta_nll_pct": 9.890405116369948,
    "mean_l0": 31.949484919945387,
    "activation_density": 0.0019500418041958855,
    "validation_dictionary_utilization": 0.9482421875,
    "validation_unobserved_feature_fraction": 0.0517578125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8404425866901875,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9499951540365903,
    "token_weighted_kl": 0.1554979326732182,
    "relative_of_sequence_aggregate_nll_pct": 6.713543425081655,
    "mean_l1_activation": 40.94658614015763,
    "conditional_nonzero_activation_magnitude": 1.2816039520748435,
    "high_frequency_validation_latent_fraction": 0.00067138671875,
    "reconstruction_bias_l2": 0.6609121649639343,
    "relative_error_l2": 0.18672105390578508,
    "reconstruction_norm_ratio": 0.9692551586776972,
    "l0_min": 17.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15304107666015626,
    "relative_error_median": 0.2435387372970581,
    "relative_error_p95": 0.3803380250930786,
    "kl_ci_low": 0.11577974183601328,
    "kl_ci_high": 0.20402118245838205,
    "worst_sequence_relative_nll_pct": 80.32488250732422,
    "worst_sequence_kl": 0.5434826016426086,
    "sampled_decoder_nearest_cosine_median": 0.25477334856987,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.98333740234375,
    "final_training_corpus_dead_feature_fraction": 0.01666259765625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0018310546875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0008544921875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.807684889063239,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 24576,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "b46d0d99a4e47592d657b3fc681a0754cd733288f9d44a17e68db8158377951f",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.949484919945387,
      -0.05051508005461258
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial40 tokens268435456 source04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9 -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial40; total tokens268435456; exact source checkpointSHA04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0040/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 1.934750497341156,
    "delta_nll": 0.11523040207248414,
    "mse": 0.8977944646030664,
    "nmse": 0.035692321544047445,
    "explained_variance": 0.9460700880736113,
    "reconstruction_cosine": 0.9658784959465265,
    "kl_base_to_patched": 0.15301387500949204,
    "top1_agreement": 0.7338334852829576,
    "topk_set_overlap": 0.8201849460601807,
    "entropy_difference": 0.11835418864211533,
    "absolute_delta_nll": 0.11880521942657651,
    "relative_delta_nll_ci_low": 4.6079616826144045,
    "relative_delta_nll_ci_high": 15.022984811253256,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2231261041015387,
    "reconstruction_forward_seconds": 1.2466269880533218,
    "reconstruction_inference_overhead_seconds": 0.02350088395178318,
    "relative_delta_nll_pct": 9.259003881015815,
    "mean_l0": 31.945637333995283,
    "activation_density": 0.0019498069661862355,
    "validation_dictionary_utilization": 0.95562744140625,
    "validation_unobserved_feature_fraction": 0.04437255859375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8069754019379616,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 1.9442453995167626,
    "token_weighted_kl": 0.15140681040751974,
    "relative_of_sequence_aggregate_nll_pct": 6.333011116171164,
    "mean_l1_activation": 40.95063911088572,
    "conditional_nonzero_activation_magnitude": 1.2818851814644396,
    "high_frequency_validation_latent_fraction": 0.00067138671875,
    "reconstruction_bias_l2": 0.7353752914144749,
    "relative_error_l2": 0.18566718138754368,
    "reconstruction_norm_ratio": 0.96794000454247,
    "l0_min": 16.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1516548991203308,
    "relative_error_median": 0.24184904992580414,
    "relative_error_p95": 0.3802539348602295,
    "kl_ci_low": 0.11356803609087365,
    "kl_ci_high": 0.19520614984648993,
    "worst_sequence_relative_nll_pct": 73.9471206665039,
    "worst_sequence_kl": 0.48920586705207825,
    "sampled_decoder_nearest_cosine_median": 0.2546667456626892,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9910888671875,
    "final_training_corpus_dead_feature_fraction": 0.0089111328125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.00048828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00103759765625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.33768292888999,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 32768,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "109c1d5a413c838df2736c193aaff699151b513b1d5909b632dae51a8384a6c9",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.945637333995283,
      -0.0543626660047174
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.7302516924683005,
    "delta_nll": 0.09051031199732051,
    "mse": 0.7234305574093014,
    "nmse": 0.028670486804912798,
    "explained_variance": 0.9558555935509503,
    "reconstruction_cosine": 0.9733574341516942,
    "kl_base_to_patched": 0.14046862965915352,
    "top1_agreement": 0.7677206110674888,
    "topk_set_overlap": 0.8357440696563572,
    "entropy_difference": 0.06852064590901819,
    "absolute_delta_nll": 0.09638558337536551,
    "relative_delta_nll_ci_low": 5.326345380028033,
    "relative_delta_nll_ci_high": 7.981741761241755,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.778848929330707,
    "reconstruction_forward_seconds": 9.987526686862111,
    "reconstruction_inference_overhead_seconds": 0.2086777575314045,
    "relative_delta_nll_pct": 6.611595409394795,
    "mean_l0": 31.94354041573846,
    "activation_density": 0.001949678980452787,
    "validation_dictionary_utilization": 0.99066162109375,
    "validation_unobserved_feature_fraction": 0.00933837890625,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.44814688898623,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.7269954257112503,
    "token_weighted_kl": 0.13861122729589032,
    "relative_of_sequence_aggregate_nll_pct": 5.519792145962699,
    "mean_l1_activation": 42.91412208813419,
    "conditional_nonzero_activation_magnitude": 1.3434366237936033,
    "high_frequency_validation_latent_fraction": 0.00091552734375,
    "reconstruction_bias_l2": 0.5491335752135149,
    "relative_error_l2": 0.16703192156273872,
    "reconstruction_norm_ratio": 0.9764590559061617,
    "l0_min": 16.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13690251857042313,
    "relative_error_median": 0.2128746211528778,
    "relative_error_p95": 0.3367944926023483,
    "kl_ci_low": 0.12623747941547664,
    "kl_ci_high": 0.15577781725387468,
    "worst_sequence_relative_nll_pct": 86.39510345458984,
    "worst_sequence_kl": 0.8855398297309875,
    "sampled_decoder_nearest_cosine_median": 0.2546667456626892,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9910888671875,
    "final_training_corpus_dead_feature_fraction": 0.0089111328125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.00048828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00103759765625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.33768292888999,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 32768,
    "source_trial": 40,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "109c1d5a413c838df2736c193aaff699151b513b1d5909b632dae51a8384a6c9",
    "source_checkpoint_sha256": "04daf977f3496a21889a479fd0a2cacb22bbc866ecb316ace283f376d29319b9",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.943540415738461,
      -0.056459584261538964
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial38 tokens201326592 source55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial38; total tokens201326592; exact source checkpointSHA55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0038/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 2.029237527400255,
    "delta_nll": 0.20971744628695888,
    "mse": 1.102051729336381,
    "nmse": 0.043691300437785685,
    "explained_variance": 0.9336742125451565,
    "reconstruction_cosine": 0.9605794418603182,
    "kl_base_to_patched": 0.23662819829769433,
    "top1_agreement": 0.6822534529492259,
    "topk_set_overlap": 0.7879375498741865,
    "entropy_difference": 0.21896607834787574,
    "absolute_delta_nll": 0.20977448438861757,
    "relative_delta_nll_ci_low": 8.592137243272736,
    "relative_delta_nll_ci_high": 25.10626224695588,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2198300659656525,
    "reconstruction_forward_seconds": 1.238401424139738,
    "reconstruction_inference_overhead_seconds": 0.018571358174085617,
    "relative_delta_nll_pct": 16.158886157907546,
    "mean_l0": 31.902941541516693,
    "activation_density": 0.0038944020436421744,
    "validation_dictionary_utilization": 0.9833984375,
    "validation_unobserved_feature_fraction": 0.0166015625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.7881833259016275,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.039649586516574,
    "token_weighted_kl": 0.23616501180862204,
    "relative_of_sequence_aggregate_nll_pct": 11.525975496547588,
    "mean_l1_activation": 42.50306380272977,
    "conditional_nonzero_activation_magnitude": 1.3322615956092536,
    "high_frequency_validation_latent_fraction": 0.0047607421875,
    "reconstruction_bias_l2": 0.8265895765605242,
    "relative_error_l2": 0.20549774961546063,
    "reconstruction_norm_ratio": 0.9669434241950512,
    "l0_min": 7.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.17012657225131989,
    "relative_error_median": 0.2589509189128876,
    "relative_error_p95": 0.3986170649528503,
    "kl_ci_low": 0.163383339549182,
    "kl_ci_high": 0.31712324723484925,
    "worst_sequence_relative_nll_pct": 106.30740356445312,
    "worst_sequence_kl": 0.9590697288513184,
    "sampled_decoder_nearest_cosine_median": 0.24948060512542725,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.99951171875,
    "final_training_corpus_dead_feature_fraction": 0.00048828125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0050048828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.020618295297027,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 49152,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "d21730ea3f78f48f75783ad9b87fc639fbc2c2b72b459a02b80899e5c12a7c05",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.902941541516693,
      -0.09705845848330696
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial38 tokens268435456 source55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial38; total tokens268435456; exact source checkpointSHA55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0038/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 2.0028719790279865,
    "delta_nll": 0.18335187141383358,
    "mse": 1.0592132490128279,
    "nmse": 0.04188541846815497,
    "explained_variance": 0.9367743898183107,
    "reconstruction_cosine": 0.9608053807169199,
    "kl_base_to_patched": 0.20809927594382316,
    "top1_agreement": 0.7005243133753538,
    "topk_set_overlap": 0.7939985152333975,
    "entropy_difference": 0.20336123001470696,
    "absolute_delta_nll": 0.18335187141383358,
    "relative_delta_nll_ci_low": 7.768961723570828,
    "relative_delta_nll_ci_high": 22.89323825209576,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2195406593382359,
    "reconstruction_forward_seconds": 1.2433073781430721,
    "reconstruction_inference_overhead_seconds": 0.023766718804836273,
    "relative_delta_nll_pct": 14.42385409225244,
    "mean_l0": 31.895618716643913,
    "activation_density": 0.0038935081441215714,
    "validation_dictionary_utilization": 0.979736328125,
    "validation_unobserved_feature_fraction": 0.020263671875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.794995030388236,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.0116810687824915,
    "token_weighted_kl": 0.2065103617782878,
    "relative_of_sequence_aggregate_nll_pct": 10.076936898544817,
    "mean_l1_activation": 42.59387860032425,
    "conditional_nonzero_activation_magnitude": 1.3354147156925265,
    "high_frequency_validation_latent_fraction": 0.0050048828125,
    "reconstruction_bias_l2": 1.0053839120905337,
    "relative_error_l2": 0.20174542162567377,
    "reconstruction_norm_ratio": 0.9671341553330421,
    "l0_min": 5.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16978687942028045,
    "relative_error_median": 0.25925537943840027,
    "relative_error_p95": 0.3991441428661346,
    "kl_ci_low": 0.15351862775569317,
    "kl_ci_high": 0.2644474081229419,
    "worst_sequence_relative_nll_pct": 112.39772033691406,
    "worst_sequence_kl": 0.6071539521217346,
    "sampled_decoder_nearest_cosine_median": 0.24938686192035675,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.999755859375,
    "final_training_corpus_dead_feature_fraction": 0.000244140625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.005126953125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.34949223510921,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "a49ed749e90a13ba34bac1162aa3ed6c7fc033a2c9285082c8f295b450b847e4",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.895618716643913,
      -0.1043812833560871
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.7753583926241845,
    "delta_nll": 0.13561700833588475,
    "mse": 0.8774103745818138,
    "nmse": 0.034669475120608695,
    "explained_variance": 0.9466977855190635,
    "reconstruction_cosine": 0.9683141664136201,
    "kl_base_to_patched": 0.17581910390254052,
    "top1_agreement": 0.7399195780744776,
    "topk_set_overlap": 0.8179674369748682,
    "entropy_difference": 0.14269625289898613,
    "absolute_delta_nll": 0.13801382737847234,
    "relative_delta_nll_ci_low": 8.278978834841837,
    "relative_delta_nll_ci_high": 11.452945907473623,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.773348404094577,
    "reconstruction_forward_seconds": 9.932075755670667,
    "reconstruction_inference_overhead_seconds": 0.15872735157608986,
    "relative_delta_nll_pct": 9.861289031192428,
    "mean_l0": 31.898381600106223,
    "activation_density": 0.0038938454101692167,
    "validation_dictionary_utilization": 0.999755859375,
    "validation_unobserved_feature_fraction": 0.000244140625,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.36321861296892,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.7722654325680007,
    "token_weighted_kl": 0.173757301379914,
    "relative_of_sequence_aggregate_nll_pct": 8.270634491939104,
    "mean_l1_activation": 44.68128620814769,
    "conditional_nonzero_activation_magnitude": 1.4007383436656518,
    "high_frequency_validation_latent_fraction": 0.0050048828125,
    "reconstruction_bias_l2": 0.9599810693418738,
    "relative_error_l2": 0.18423629325116053,
    "reconstruction_norm_ratio": 0.9748886486049742,
    "l0_min": 4.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15842689871788024,
    "relative_error_median": 0.2329695075750351,
    "relative_error_p95": 0.3592606723308563,
    "kl_ci_low": 0.15915297576389092,
    "kl_ci_high": 0.1932499325423123,
    "worst_sequence_relative_nll_pct": 93.5662841796875,
    "worst_sequence_kl": 0.851939857006073,
    "sampled_decoder_nearest_cosine_median": 0.24938686192035675,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.999755859375,
    "final_training_corpus_dead_feature_fraction": 0.000244140625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.005126953125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.34949223510921,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "source_trial": 38,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "a49ed749e90a13ba34bac1162aa3ed6c7fc033a2c9285082c8f295b450b847e4",
    "source_checkpoint_sha256": "55de9668c34f0ab02e1caad614901c1d037825e0867b595b41a3c8fb79a4387f",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.898381600106223,
      -0.10161839989377697
    ],
    "sparsity_feasible": true,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial118 tokens201326592 source9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial118; total tokens201326592; exact source checkpointSHA9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0118/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 2.031549885869026,
    "delta_nll": 0.2120298142763204,
    "mse": 1.13450563326478,
    "nmse": 0.04479400650598109,
    "explained_variance": 0.9325137883424759,
    "reconstruction_cosine": 0.9572660587728024,
    "kl_base_to_patched": 0.2326301926805172,
    "top1_agreement": 0.6837663250043988,
    "topk_set_overlap": 0.7814489472657442,
    "entropy_difference": 0.25238679751055315,
    "absolute_delta_nll": 0.2120298142763204,
    "relative_delta_nll_ci_low": 9.343159811373335,
    "relative_delta_nll_ci_high": 26.68586975064827,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2284417226910591,
    "reconstruction_forward_seconds": 1.2434419766068459,
    "reconstruction_inference_overhead_seconds": 0.015000253915786743,
    "relative_delta_nll_pct": 16.856961972545832,
    "mean_l0": 32.186421745066404,
    "activation_density": 0.007858013121354103,
    "validation_dictionary_utilization": 0.999755859375,
    "validation_unobserved_feature_fraction": 0.000244140625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.809571873396635,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.038758817449373,
    "token_weighted_kl": 0.22922405143775507,
    "relative_of_sequence_aggregate_nll_pct": 11.653061670760904,
    "mean_l1_activation": 47.77662899400366,
    "conditional_nonzero_activation_magnitude": 1.484372179437031,
    "high_frequency_validation_latent_fraction": 0.01416015625,
    "reconstruction_bias_l2": 1.0347988838729003,
    "relative_error_l2": 0.20897967973724008,
    "reconstruction_norm_ratio": 0.9610266834497452,
    "l0_min": 8.0,
    "l0_p05": 17.0,
    "l0_median": 29.0,
    "l0_p95": 57.0,
    "l0_max": 339.0,
    "relative_error_p05": 0.1863502085208893,
    "relative_error_median": 0.27510005235671997,
    "relative_error_p95": 0.40171678066253663,
    "kl_ci_low": 0.17371661361758015,
    "kl_ci_high": 0.2989871896636031,
    "worst_sequence_relative_nll_pct": 131.9742889404297,
    "worst_sequence_kl": 0.7810567617416382,
    "sampled_decoder_nearest_cosine_median": 0.22591201961040497,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.015380859375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.178356554359198,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 196608,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "71e6b235483abd8f202b0131ba9de01f3c6d483d030604120834901059fcaea9",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.186421745066404,
      0.1864217450664043
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```


<!-- Sprint5 milestone trial118 tokens268435456 source9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc -->
## Sprint 5 continuation milestone — 2026-12-11

Source trial118; total tokens268435456; exact source checkpointSHA9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`/home/svs25/SAE/results/20261211/sprint5/convergence/trial_0118/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8195200879126787,
    "patched_nll": 2.0301999412477016,
    "delta_nll": 0.21067987120477483,
    "mse": 1.1423517558723688,
    "nmse": 0.04508199845440686,
    "explained_variance": 0.9321402460336685,
    "reconstruction_cosine": 0.9570972938090563,
    "kl_base_to_patched": 0.23094146986841224,
    "top1_agreement": 0.6875746017321944,
    "topk_set_overlap": 0.7815368082374334,
    "entropy_difference": 0.2446371603437001,
    "absolute_delta_nll": 0.21067987120477483,
    "relative_delta_nll_ci_low": 9.439724457927515,
    "relative_delta_nll_ci_high": 25.676601429283615,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2243591360747814,
    "reconstruction_forward_seconds": 1.2447346430271864,
    "reconstruction_inference_overhead_seconds": 0.020375506952404976,
    "relative_delta_nll_pct": 16.672011705115438,
    "mean_l0": 32.208886682387984,
    "activation_density": 0.007863497725192379,
    "validation_dictionary_utilization": 0.999267578125,
    "validation_unobserved_feature_fraction": 0.000732421875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.804698023945093,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.832442327595917,
    "token_weighted_patched_nll": 2.036645961914522,
    "token_weighted_kl": 0.22733827695931116,
    "relative_of_sequence_aggregate_nll_pct": 11.578869325741335,
    "mean_l1_activation": 47.85026231557186,
    "conditional_nonzero_activation_magnitude": 1.485622983104743,
    "high_frequency_validation_latent_fraction": 0.01416015625,
    "reconstruction_bias_l2": 0.9582770285261555,
    "relative_error_l2": 0.20972076896578074,
    "reconstruction_norm_ratio": 0.961144519969821,
    "l0_min": 8.0,
    "l0_p05": 17.0,
    "l0_median": 29.0,
    "l0_p95": 57.0,
    "l0_max": 312.0,
    "relative_error_p05": 0.18606216609477996,
    "relative_error_median": 0.27579018473625183,
    "relative_error_p95": 0.403627586364746,
    "kl_ci_low": 0.17498707467966595,
    "kl_ci_high": 0.292237877521984,
    "worst_sequence_relative_nll_pct": 122.16886138916016,
    "worst_sequence_kl": 0.7606160044670105,
    "sampled_decoder_nearest_cosine_median": 0.22813081741333008,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.015380859375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.207963429391384,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 262144,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "1bd229f6b8fa65ea9a919c3cb8d805ebd5a9ef4a4c512ebb7b3a9670bd4f3177",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.208886682387984,
      0.20888668238798402
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  },
  "validation": {
    "base_nll": 1.639741376740858,
    "patched_nll": 1.8186361980624497,
    "delta_nll": 0.17889481012912256,
    "mse": 0.9598035782109946,
    "nmse": 0.03786943122395314,
    "explained_variance": 0.9416606889571995,
    "reconstruction_cosine": 0.9648652984760702,
    "kl_base_to_patched": 0.20576954804710113,
    "top1_agreement": 0.7174896731739864,
    "topk_set_overlap": 0.8037166183348745,
    "entropy_difference": 0.22086637630070527,
    "absolute_delta_nll": 0.17948860247429366,
    "relative_delta_nll_ci_low": 11.252728523212863,
    "relative_delta_nll_ci_high": 14.77714993295085,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.774847328662872,
    "reconstruction_forward_seconds": 9.942028645426035,
    "reconstruction_inference_overhead_seconds": 0.1671813167631626,
    "relative_delta_nll_pct": 12.997433190757874,
    "mean_l0": 32.20658572208371,
    "activation_density": 0.007862935967305593,
    "validation_dictionary_utilization": 1.0,
    "validation_unobserved_feature_fraction": 0.0,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.376461420208216,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6390250903644903,
    "token_weighted_patched_nll": 1.8154830651402645,
    "token_weighted_kl": 0.20357429363300816,
    "relative_of_sequence_aggregate_nll_pct": 10.909941278493699,
    "mean_l1_activation": 50.17474461672497,
    "conditional_nonzero_activation_magnitude": 1.5579032515179245,
    "high_frequency_validation_latent_fraction": 0.014404296875,
    "reconstruction_bias_l2": 0.7888106258979621,
    "relative_error_l2": 0.19289997208397835,
    "reconstruction_norm_ratio": 0.9693742236122489,
    "l0_min": 5.0,
    "l0_p05": 19.0,
    "l0_median": 30.0,
    "l0_p95": 54.0,
    "l0_max": 306.0,
    "relative_error_p05": 0.17707462310791017,
    "relative_error_median": 0.25051984190940857,
    "relative_error_p95": 0.36428330540657033,
    "kl_ci_low": 0.18730435390707498,
    "kl_ci_high": 0.22476158274985208,
    "worst_sequence_relative_nll_pct": 93.0882797241211,
    "worst_sequence_kl": 0.8988702893257141,
    "sampled_decoder_nearest_cosine_median": 0.22813081741333008,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 1.0,
    "final_training_corpus_dead_feature_fraction": 0.0,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.015380859375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 6.207963429391384,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 262144,
    "source_trial": 118,
    "training_dictionary_utilization": 1.0,
    "training_dead_feature_fraction": 0.0,
    "gradient_clipping_fraction": 0.0,
    "checkpoint_sha256": "1bd229f6b8fa65ea9a919c3cb8d805ebd5a9ef4a4c512ebb7b3a9670bd4f3177",
    "source_checkpoint_sha256": "9153aa87db77d83b4987033b05aa8ff6434ba6ab079e7195783150a475f69abc",
    "stage": "controlled extended finalist trajectory",
    "seed": 42,
    "qualified": true,
    "qualification_failures": [],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -16.20658572208371,
      0.20658572208370884
    ],
    "sparsity_feasible": false,
    "behavioral_point_target_met": false,
    "promising_screening": false,
    "production_qualified": false,
    "production_confirmation_status": "NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required",
    "production_metric_targets_met": false
  }
}
```
