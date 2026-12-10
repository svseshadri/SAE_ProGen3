# SAE_ProGen3 Project Update — December 10, 2026

## Executive Summary

Sprint 4 started. Production optimization is NOT STARTED. This explicitly requested filename is retained verbatim despite its nonstandard year suffix. Historical reports are immutable.

## Starting Project State

Read historical status and December 9 Sprint 1–3/completion records. Completed pilot: 100 COMPLETE, eight NLL–L0 Pareto candidates, no <5% candidate. Best trial67 TopK8192/k16:17.732864% degradation; historical SAE remains FAIL. Same-process identity/hook checks pass; strict cross-process1e-6 reproducibility remains unresolved. Independent confirmation PARTIAL; causal promotion BLOCKED.

## Today's Objectives and Priorities

P0: preserve history; inventory sequence/cache resources; audit why pilot retained184 training proteins; establish positively supported benign eligibility and indexed cache reuse; verify partition/cache contracts; analyze all100 trials and replicate representative candidates.

P1: freeze production quality criteria; evaluate budget/coverage; prepare constrained NLL/KL TPE infrastructure and separately scoped behavior-aware feasibility; run tests/figures/preflights. Do not launch200-trial production sweep. Dependent stages remain BLOCKED when prerequisites fail.

## Expected Scientific Validation Gates

A/B/D/G retain validated methodological scope; C remains FAIL for historical/pilot SAEs; E PARTIAL; F BLOCKED; K NOT RUN. New I/J/L/M/N/O/P/Q require direct evidence for data, quality, storage, readiness, corpus/cache validity, budget adequacy and production qualification. No quota overrides eligibility.

## Interim Completed Work — Pilot and Corpus Audit

Read-only SQLite/config/metric/CSV/checkpoint reconciliation passed for100 trials; all100 checkpoint hashes verified and eight Pareto candidates reproduced. Historical DB hash unchanged. Replication selection was frozen before new outcomes:67,82,58,68. New init seeds43/44 for67 and43 for others; data RNG42 held fixed. Trial67 mean over42/43/44 is18.835765% (SD1.196663pp), all FAIL5%. See `results/20261210/sprint4/{pilot_analysis,replications}/`.

Original background training support:24,732 proteins /6,673,072 activation tokens. Pilot filtering:24,732→308 by narrow housekeeping whitelist→184 by one-per-cluster sampling; no independent annotation filtering caused that initial loss. New positive reviewed InterPro Family policy, functional-name catalog snapshot and exclusion rules yield5,136 training proteins /2,620 clusters /1,381,750 tokens,178 assigned families/eight functional groups/1,037 taxa. Current policy corpus falls below preferred size targets; eligibility was not relaxed. New normalization fits training only. No embeddings re-extracted; all cache sequence IDs/token positions/lengths checked, memmap boundaries plus4,096 random raw/memmap rows/split match. New partitions have no accession/exact-sequence/recorded-cluster overlap. Final368 proteins reserved; not untouched external confirmation.

## Interim Failure — Behavior-Aware Training

A separately scoped two-reference frozen-backbone backpropagation fixture failed in `megablocks.layers.glu` backward: `ValueError: Expected all MLP inputs to need grad.` This confirms the current fused backend cannot provide the tested input-only gradient path with frozen parameter gradients. No upstream modification or switch to trainable backbone was made. Behavior-aware training is BLOCKED for main optimization; long-run/accumulation/checkpoint comparisons were not completed. Preserve raw log `results/20261210/sprint4/behavior_aware.log`.

## Interim Environment Finding

Optuna imported code reports5.0.0 while distribution metadata reports4.5.0. Existing environment was not rewritten. A task-local no-dependency Optuna4.5.0 installation under `results/20261210/sprint4/runtime_packages/` gives an explicit coherent runtime for new constrained TPE tests/launchers. Core package versions unchanged. Localhost dashboard commands will use the same runtime where compatible.


<!-- Sprint4 completed preflight 2026-12-10 -->
## Executive Summary — Completed Sprint 4 Preflight

**Scoped expanded-corpus screening is prepared; production200-trial optimization is NOT STARTED (zero trial records). No production-qualified SAE exists.** Reused caches support5,136 positively annotation-screened training proteins/1,381,750 unique token rows,32-fold more rows than the pilot but below preferred5–10M scale. All100 pilot trials/checkpoints reconciled read-only; eight Pareto records reproduced. Trial67 replicated across three init seeds remains unfavorable. Measured expanded-data curves support an initial33,554,432-token screening budget, not convergence. Full256-protein evaluation of the expanded Trial67 configuration gives16.8463% degradation and fails5%. A final-snapshot pass also reveals13.2446% training-corpus inactive features despite100% cumulative optimizer-history firing. Separate behavior-aware gradient feasibility failed in MegaBlocks and is excluded.

## Starting Project State

Historical reports read, including Sprint1–3 and automatic completion. Original SAE TopK384→4096/k32, tuple6=block5out/block6in,20,000 steps×8192=163,840,000 processed tokens. Corrected39-reference diagnostic~38.91% degradation, rawNMSE~.0542/EV~.9148/cos~.9490/KL~.4734/top1~.5551. Legacy off-layer/unsigned and homology/localization limitations remain preserved; feature3256 is not a causal controller. Exact current weight/configuration fingerprints are in source artifacts.

## Completed December 9 Pilot Sweep

Authoritative SQLite opened `mode=ro&immutable=1`; no Optuna storage object connected to it.100 COMPLETE/0FAIL/0PRUNED, all technically qualified, none<5%, no backbone changes, identity0, common4,194,304 tokens.38TopK/31BatchTopK/31JumpReLU. Best source67:17.732864%, measuredL016, exploratory95%CI9.9853–27.4159, NMSE.047705/EV.925290/KL.244032/top1.642306. Old peak4.84GiB and~49min wall remain historical context. Every per-trial config/metrics/CSV/objective/checkpointconfig/token count and SHA reconciled. Old database SHA preserved.

| trial_number | architecture | d_sae | k | mean_l0 | relative_delta_nll_pct |
| --- | --- | --- | --- | --- | --- |
| 47 | jumprelu | 8192 | 8 | 2.842128 | 66.10557 |
| 23 | jumprelu | 8192 | 16 | 4.704972 | 61.43431 |
| 12 | batchtopk | 2048 | 8 | 6.197776 | 47.96709 |
| 86 | batchtopk | 8192 | 8 | 6.247056 | 43.69654 |
| 58 | batchtopk | 1024 | 8 | 7.841801 | 35.39764 |
| 82 | topk | 16384 | 8 | 8 | 27.24874 |
| 48 | topk | 1024 | 16 | 15.98877 | 23.0918 |
| 67 | topk | 8192 | 16 | 16 | 17.73286 |

## Pilot Hyperparameter Analysis

All100 trials analyzed; source67 is not the sole basis for the new space. Global exploratory fANOVA shares for NLL:lr~.6202,batch~.3196,architecture~.0350,width~.0196; conditional/intersection-space and architecture-specific analyses for NLL/L0/KL saved. These are adaptive sampled associations, not controlled causes. Step count is confounded with batch at fixed tokens. Low-lr≤1e-4 group41 trials had median116.82%/best40.16%;1e-3–3e-3 group17 trials median25.16%/best17.73%. Favorable1024-width trial48 (23.09%) and lower-lr8192/k32 trial84 (31.79%,lr1.4987e-4) motivate preserving small-width and broader-lr references rather than copying67. Saved late-quarter numerical curves often still improve; intermediate behavioral curves did not exist and were not fabricated. Audit/importance/dynamics/selection/recommendation artifacts are under `pilot_analysis/`. Pilot analysis ran against existing imported Optuna5 code; the historical records remain4.5-era, and new optimization is explicitly pinned4.5.

## Pilot Seed Replication

Source configurations67/82/58/68 were selected before new outcomes. Source67 gets new init43/44 plus original42; others new43 plus42 reference. Data RNG42, corpus/normalization/hyperparameters/budget/evaluation unchanged. Source exact hyperparameters recovered from SQLite JSON attributes, not rounded report numbers. Original67 lr=.0010041813901025356, B1024, weight_decay0. No seed optimization.

| source_trial | n_init_seeds | mean_degradation | sd_degradation | min_degradation | max_degradation | mean_kl |
| --- | --- | --- | --- | --- | --- | --- |
| 58 | 2 | 34.26077 | 1.607772 | 33.12391 | 35.39764 | 0.4412637 |
| 67 | 3 | 18.83577 | 1.196663 | 17.73286 | 20.10812 | 0.2559783 |
| 68 | 2 | 20.40098 | 0.4034824 | 20.11567 | 20.68628 | 0.2703039 |
| 82 | 2 | 25.51264 | 2.455216 | 23.77654 | 27.24874 | 0.3342364 |

All replications fail5%. Between-seed SD is not a confidence interval; other configs have only two seeds. Feature correspondence/semantic stability across dictionaries NOT RUN; identical feature IDs are not assumed equivalent. No reserved final outcomes accessed.

## Existing Dataset Inventory

| partition | sequences | s1a_sequences | background_sequences | residues | activation_tokens |
| --- | --- | --- | --- | --- | --- |
| train | 38318 | 13586 | 24732 | 10118024 | 10271296 |
| val | 8354 | 3059 | 5295 | 2205286 | 2238702 |
| test | 7963 | 2693 | 5270 | 2102676 | 2134528 |

Totals54,635 proteins=19,338 historicalS1A+35,297 background. Source raw/processed CSVs, FASTAs, original MMseqs TSVs, utilities and extraction notebook inventoried with paths/formats/sizes/support/hashes in `data/all_source_resource_inventory.csv`. Reviewed metadata is retained; background class alone is not eligibility.

## Existing Activation-Cache Inventory

Layer6 rawPT and float16 memmaps:train[10,271,296,384],val[2,238,702,384],test[2,134,528,384]. Every source sequence length equals residues+4; all sequence IDs/token-position arrays checked. All sequence-boundary raw/memmap comparisons and4,096 seeded random rows/split match exactly. Metadata includes layer6/model name but not exact original extraction commit; pinned live/model checks establish current compatibility within tolerances, not historical commit reconstruction. Large payloads were not redundantly fully hashed. File sizes/mtime/metadata and prior integrity records retained.

## Pilot Dataset Filtering Audit

| step | input_sequences | excluded_sequences | remaining_sequences | retained_residues | retained_activation_tokens |
| --- | --- | --- | --- | --- | --- |
| all source split | 38318 | 0 | 38318 | 10118024 | 10271296 |
| background class | 38318 | 13586 | 24732 | 6574144 | 6673072 |
| historical housekeeping whitelist | 24732 | 24424 | 308 | 72587 | 73819 |
| one per eligible cluster | 308 | 124 | 184 | 42722 | 43458 |

Main restriction was the entry-name whitelist:24,424 of24,732 background proteins removed before cluster sampling; one-per-cluster then removed124/308. Annotation availability/cache compatibility did not cause the initial184 restriction. The historical whitelist misses common naming variants such asTPIS. New policy does not equate removal of that restriction with eligibility of every background sequence. Development/final pilot split separately selected16+16 of41 val representatives; test had39 representatives.

## Expanded Eligible Dataset

Positive reviewed InterPro **Family** membership in explicitly listed primary-metabolism/cellular-maintenance functions, standard amino acids, recorded cluster, and annotated-function exclusions. A frozen [EBI entry.list](https://ftp.ebi.ac.uk/pub/databases/interpro/current_release/entry.list) maps historical IDs to current family names; [InterPro entry types](https://www.ebi.ac.uk/training/online/courses/interpro-functional-and-structural-analysis/what-is-an-interpro-entry/interpro-entry-types/) distinguish families from generic domains/superfamilies. Unknown IDs/no positive family evidence do not qualify. Missing motif annotation is not labeled a confirmed biological negative. This is conservative annotation-supported reference eligibility, not experimental proof of every protein function or universal biosafety certification. No new per-sequence InterProScan performed. All decisions/exclusions and approved IDs are saved.

Available eligible pools:train5,136/val1,076/test1,223 proteins (2,620/562/607 clusters;1,381,750/289,838/328,328 token rows). Selected fixed partitions:train5,136,development183,validation256,final368. Training has no duplicate accessions or exact sequences. Preferred minimum5M-token shortfall3,618,250;20,000-protein shortfall14,864. No criteria weakened to fill quotas. Independently annotated reviewed/structural supplements and joint homology screening are proposed in data_expansion_plan.json; no new sequences acquired.

## Dataset Diversity

| partition | families | functional_groups | taxa | min_length | median_length | max_length | max_family_fraction | cluster_effective_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 178 | 8 | 1037 | 180 | 264 | 320 | 0.03777259 | 972.2282 |
| development | 75 | 8 | 152 | 181 | 263 | 320 | 0.06557377 | 183 |
| validation | 79 | 8 | 206 | 182 | 265 | 320 | 0.04296875 | 256 |
| final | 94 | 8 | 274 | 181 | 267 | 320 | 0.04619565 | 368 |

Training178 assigned family IDs/eight functional groups/1,037 taxa; largest assigned family3.78%,largest recorded cluster0.74%. Family hierarchies may overlap:178 assigned IDs are not178 demonstrated independent functions. Taxon IDs do not establish phylogenetic independence. Length remains180–320 by historical source design. Structural annotations were not retained; absence of those columns is not absence of known structures. Effective cluster count~972 illustrates remaining dependence despite2,620 recorded clusters.

## Homology-Controlled Partitions

Zero accession, exact-sequence or recorded-cluster overlap across four logical partitions, preserving original train/val/test boundaries. Training retains all eligible within-cluster diversity; shuffled uniform token coverage is not equal cluster weighting. Evaluation uses one protein per cluster. Development/final use val clusters; pilot final clusters excluded, and prior39 test-validation clusters excluded from new sweep validation. Historical files/pipeline nominally use70% clustering; the full original MMseqs identity/coverage command was not recovered, so only recorded grouping and exact-sequence separation are asserted. Remote/domain homology is not ruled out. Original partitions had prior research use; final is newly reserved for new candidates, not untouched external confirmation.

## Activation-Cache Reuse and Validation

No embedding payload copies: `IndexedActivationCache` maps logical token rows to immutable existing memmap ranges; offsets/special-token information/source IDs/accessions/provenance retained.5,575 selected non-final cached sequences/1,499,236 tokens reused, plus368 reserved-final sequence metadata/98,468 cached token positions unused for training/outcome evaluation. Cache-integrity checks touched boundary/sample rows before partition freezing; do not describe all final cache bytes as never read. Zero newly extracted sequences/tokens. No missing compatible selected cache; resumable new extraction is unnecessary and NOT RUN.

Pinned backbone revision006a4f9bde532c0813d7b7d52838b24f9f3adfb1; parameter fingerprint `88fa87ffbca6a5da6975f0dc424da661d4251733339f6b247711617437a02162`; tokenizer `1a88f647c2fd70c59ddb821e5021f46c73a96c0666af330e67f816402036678f`.36 representative eligible probes have max relativeL2 0.00365039,min cosine 0.99957180; all256 new validation caches max relativeL2 0.00390920,min cosine 0.99957180. Both pass frozen relativeL2≤.01/cos≥.999; fp16 cache versus bf16 live are not bitwise equal. Identity max0 and boundary equivalence pass. Historical strict cross-process1e-6 failure remains unchanged.

Normalization: full eligible training-only per-dimension float64 streaming mean/variance, variance floor1e-6, saved float32 mean/std384. Fits exactly1,381,750 training rows (~6.30s,~219k rows/s including reads/statistics), never validation/final outcomes. All architectures use this frozen transform; SAE/normalization float32, frozen backbonebf16, TF32off, deterministic settings.

## Production SAE Quality Criteria

Four tiers are explicit:technical trial qualification; promising screening; behavioral point target; production qualification. Original mean sequence relative ΔNLL strictly<5% unchanged. Prospective project-specific production targets:upper sequence/cluster95% interval also<5%,KL≤.05 nats,EV≥.95,top1≥.85,preferred measuredL016–32,final-snapshot full-training-residue dictionary utilization≥.95/dead≤.05,exact identity/hook/backbone preservation,>=3 independent init seeds and independent benign confirmation. These additional targets are not universal SAE standards.

Cumulative optimizer-history firing, final fixed-parameter training-corpus firing, validation non-observation,rare(<10 firings) and high-prevalence(≥10% residues) features are distinct. Final snapshot uses every1,361,206 eligible training residue, whole-protein all-CLM pooling for variable-sparsity models, excludes four specials from firing counts. This prospective final-snapshot requirement prevents early random-initialization activity from falsely satisfying final dictionary quality. Training-history reference utilization100% versus final86.7554%,final dead13.2446%,rare8.1299%; validation observed79.4556%. Final snapshot check measures~7.05s; no production target passed by merely technically qualified trial. New runner saves per-feature counts/activation sums and fixed-snapshot timing separately.

## Training-Budget and Scaling Experiments

32 fixed development proteins/clusters; prespecified source67,source41(best BatchTopK),source68(best JumpReLU); new eligible training corpus/normalization, no final outcomes. Checkpoints4,194,304/8,388,608/16,777,216/33,554,432 processed tokens. Source41 target128 is a denser diagnostic reference outside the new production sparsity preference.

| case | tokens_processed | relative_delta_nll_pct | kl_base_to_patched | mean_l0 | nmse |
| --- | --- | --- | --- | --- | --- |
| best_batch | 4194304 | 17.20784 | 0.2334969 | 128.6216 | 0.05191489 |
| best_batch | 8388608 | 10.63057 | 0.1488065 | 129.0756 | 0.03044744 |
| best_batch | 16777216 | 7.806108 | 0.1074541 | 129.3707 | 0.02388565 |
| best_batch | 33554432 | 7.128142 | 0.1008701 | 129.4895 | 0.02182701 |
| best_jump | 4194304 | 25.61815 | 0.3242813 | 59.24947 | 0.05698233 |
| best_jump | 8388608 | 23.82258 | 0.317485 | 64.25183 | 0.05554184 |
| best_jump | 16777216 | 20.85012 | 0.2791499 | 65.04505 | 0.05047858 |
| best_jump | 33554432 | 19.49201 | 0.2676881 | 65.07261 | 0.04722907 |
| pilot67 | 4194304 | 29.39937 | 0.3879003 | 16 | 0.06283662 |
| pilot67 | 8388608 | 25.68929 | 0.344312 | 15.9995 | 0.05953713 |
| pilot67 | 16777216 | 23.43224 | 0.317257 | 15.97567 | 0.05814791 |
| pilot67 | 33554432 | 22.30064 | 0.3059856 | 15.96686 | 0.05704766 |

All three still improve near final budget; neither numerical nor behavioral convergence established. Freeze33,554,432 for **initial screening only**,~24.284 full-corpus passes. Sampling shuffles every unique token row without replacement before revisiting; all1,381,750 encountered in each completed full-budget case. Track processed/unique tokens,passes,optimizer steps,gradient clipping,lr,normalized MSE and actual behavioral checkpoints. Development numerical checks use a fixed4,096-token prefix and are labeled a numerical pilot, not full behavioral validation. Constant schedule; no arbitrary early stopping. Extended finalist training/budget remains future work.

Prespecified source67 configuration, final33,554,432-token checkpoint, evaluated once on all256 new sweep-validation proteins/67,783 residue targets after budget selection (not reserved final):

| base_nll | patched_nll | relative_delta_nll_pct | relative_delta_nll_ci_low | relative_delta_nll_ci_high | kl_base_to_patched | mean_l0 | nmse | explained_variance | top1_agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.639741 | 1.87227 | 16.84632 | 14.71267 | 19.06236 | 0.2701548 | 15.96611 | 0.04842008 | 0.9254166 | 0.6735966 |

This fails5%,KL/.05/top1/.85/EV/.95/final-dictionary targets and the strictL0 lower bound (15.9661<16). No rounding/post-hoc tolerance introduced. Ratio of sequence-aggregate NLLs14.1808% is separately labeled, not the primary16.8463%. Worst sequence112.52% degradation; per-family descriptive support/heterogeneity saved. Different corpora/cohorts/normalization/budgets prevent a paired improvement claim versus pilot17.73%. Residual covariance/semantic feature correspondence NOT RUN; per-token residual norm distributions and sampled decoder geometry saved without semantic redundancy claims.

## New Optuna Optimization Protocol

Separate new study `progen3_112m_layer6_benign_expanded_tpe_200`, absolute SQLite `sqlite:////home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus/study.db`.200 terminal attempts=COMPLETE+FAIL+PRUNED, not200 guaranteed successes. Pinned4.5 multivariate/group TPESampler, seed42,32 startup trials, one writer. Primary objectives both minimize:(1)mean sequence100×(patchedNLL−freshbaselineNLL)/baselineNLL;(2)sequence-weighted KL(native||reconstruction), residue-prediction positions. Full reconstruction at tuple6; no residual restoration.

Measured residue-token L0 constraints `[16−L0,L0−32]≤0`; configuredk never substituted. No hidden objective penalty. Separate constrained NLL–KL and sparsity–NLL fronts. First15 NEW startup comparisons:exact source67/59/84/29/48/58 references plus nine TopK width/k design cells (12TopK,2JumpReLU,1BatchTopK); remaining17 startup suggestions preserve broader coverage before adaptive TPE. Original objectives never imported. Queue IDs prevent duplicated references across restart. Actual eight-attempt isolated TPE test:5COMPLETE/2FAIL/1PRUNED, correct objective/constraint attrs, SIGTERM checkpoint, dead-writer recovery, duplicate rejection, exact PID,closedstdin,remaining-budget and finalization. Additional one-attempt final-path smoke verifies new fixed-dictionary pass. Production DB still0 rows; no smoke slots consumed.

SQLite is authoritative; heartbeat30s/grace120s,exclusive flock plus host/PID/start-time verification,stale RUNNING→FAIL only when old writer absent,graceful interrupted trial→PRUNED with recovery state. No within-trial resume claimed. Sampler pickled after terminal callbacks; abrupt death may alter later suggestions. Five consecutive failures persist across resumes and halt for investigation. Final checkpoint selected at full fixed budget; redundant new recovery removed only on success; failures retained. Dashboard0.20.0 localhost HTTP200 test on isolated copy passed and stopped; no W&B/authentication/upload/external runtime dependency.

## Hyperparameter Search Space

widths:
- 1024
- 4096
- 8192
- 16384
- 32768
target_sparsities:
- 8
- 16
- 24
- 32
- 48
- 64
batch_sizes:
- 1024
- 2048
- 4096
- 8192
lr_min: 0.0001
lr_max: 0.003

TopK/BatchTopK/JumpReLU retained;1024 kept as parsimonious pilot48 counterpoint;2048 removed to focus limited screening,32768 added only after measured6-case resource/gradient/reload validation. LR1e-4–3e-3 keeps pilot84, avoids narrowing solely around67; excludes very-low-lr pilot region for fixed-budget efficiency, not a causal assertion those rates can never converge. Target8/16/24/32/48/64 includes exploratory infeasible regions; measured16–32 governs constrained front. Weight decay off or log1e-6–1e-3; Jump bandwidth.05/.1/.2,initial penalty log1e-4–1e-2 unchanged given limited conditional evidence. No new LR decay/auxiliary dead-feature objective added without validation. Input384/backbone/revision/layer/normalization/masks/precision/seeds fixed. Rationale and exact source references frozen in YAML.

## Behavior-Aware Training Feasibility

Literature reviewed:[Braun et al.,2024](https://arxiv.org/abs/2405.12241) motivates KL-preserving end-to-end dictionary training; [Karvonen,2025](https://arxiv.org/abs/2503.17272) considers short KL+MSE fine-tuning and mixed interpretability outcomes. These language-model results do not establish protein-backbone improvement. Our two-benign-reference fixture attempted frozen-backbone gradient/accumulation validation and failed in MegaBlocks GLU backward:Expected all MLP inputs to need grad. Finite-gradient/accumulation/update/checkpoint tests therefore NOT COMPLETED. No upstream modification or trainable-backbone workaround introduced. BLOCKED and excluded from the main study. Preserve log/hash/failure.json; a project-specific validated input-gradient backend is future work.

## Scientific Validation Gates

| gate | status | evidence |
| --- | --- | --- |
| A | PASS | Tuple6=block5 output/block6 input; live hooks and cache equivalence retained. |
| B | PASS | Exact same-process identity on36 cache probes,256 sweep-validation references and new smoke trials. |
| C | FAIL | Historical/pilot candidates fail5%; expanded full-budget reference16.8463% [14.7127,19.0624]. No target relaxation. |
| D | PASS | Validated signed next-token scoring/masks preserved; full regressions pass. |
| E | PARTIAL | New recorded-cluster-disjoint internal partitions; no untouched external confirmation. |
| F | BLOCKED | No protease optimization, steering, generation or causal promotion. |
| G | PASS | Fresh same-process paired baseline protocol. Historical strict cross-process1e-6 failure remains unresolved. |
| H | PASS | Prior matched39-reference PCA/random/full-rank controls preserved as contextual evidence; new-domain matched linear fits NOT RUN. |
| I | PASS | Frozen bounded corpus, metrics, refined space, common33,554,432-token screening budget; no convergence claim. |
| J | PARTIAL | Frozen measured-L0 and dictionary criteria implemented. Expanded reference L0=15.9661 is outside strict16–32; final-corpus13.2446% inactive features. |
| K | NOT RUN | Pilot seed replication completed; independently confirmed production finalist selection/replication NOT RUN. |
| L | PASS | Pinned4.5 constrained TPE, SQLite, actual8-attempt failure/SIGTERM/stale-writer resume test and idempotent startup references. |
| M | PASS | Actual nohup/closed-stdin/PID/lock/finalization tests, final-dictionary full path, idle authorizedGPU7 and disk checked. |
| N | PASS | Within conservative annotation-supported cellular-maintenance scope: eligibility,178 assigned family IDs, taxonomy/support/filtering and disjoint partitions documented. Preferred scale NOT MET. |
| O | PASS | All cache IDs/positions/lengths verified; per-sequence boundary +4096 random raw/memmap rows/split match;36 probes and256 live/cache checks pass. |
| P | PARTIAL | Initial screening budget supported by measured curves/throughput/full coverage; behavioral improvement continues. Convergence and extended finalist budgets not established. |
| Q | BLOCKED | No candidate meets frozen combined production targets; final-snapshot dictionary checks,>=3 expanded-data seeds and independent confirmation required. |

## Figures Generated

Ten preparatory figure sets (PDF/SVG/300DPI PNG) and independent plot data under `figures/20261210/sprint4/`; plus artifact-driven figures in isolated smoke directories. Source67/47 and contextual historical SAE are explicitly labeled in pilot figure. Architecture colors consistent,SD versusCI distinguished,cache quantization/conditional sampling/training-domain limits explicit. Production-only frontier/quality panels not populated because production is not run.

| figure_title | scientific_purpose | limitations |
| --- | --- | --- |
| Completed pilot sweep | Full100-trial sparsity/fidelity tradeoff. | Adaptive unequal sampling, one init seed, small pilot corpus; no architecture superiority inferred. |
| Pilot hyperparameter associations | Full100-trial width, L0, lr, batch, decay and importance associations. | Conditional intersection space; adaptive sampling and batch-dependent optimizer-step count are confounded; associations are not causal effects. |
| Pilot seed replications | Behavioral, sparsity, numerical and dictionary metrics across completed init seeds. | Black bars are between-init-seed SD, not confidence intervals; Trial67 has3 seeds, others2 including historical reference; data RNG42 fixed. |
| Why the pilot corpus was small | Whitelist removed24,424/24,732 background proteins; cluster sampling removed124 more. | New policy is a separate branch, not another historical sequential filter; class0 alone is insufficient eligibility. |
| Expanded corpus coverage and limits | Training corpus expands31.8-fold in token rows while remaining below preferred size. | 178 assigned InterPro families/eight functional groups; current annotation-name catalog maps historical memberships. Recorded70% clustering does not imply remote-homology independence. |
| Expanded-data training-budget diagnostics | Prespecified numerical AND behavioral checkpoints, sparsity and dictionary support. | 32 development sequences/clusters; not sweep/final validation; configs differ in sparsity/capacity; validation inactivity is not global death; no convergence claim. |
| Cache/live activation validation | All36 representative eligible cache mappings meet fp16/bf16 tolerances; same-run identity exact. | Representative sample, not bitwise cross-process equality; historical caches do not embed exact backbone revision, so compatibility relies on metadata/mapping/live comparisons. |
| Largest-width resource smokes | Measured expanded indexed-data feasibility at width32768. | Short smokes include checkpoint/evaluation overhead; unequal token budgets not an architecture ranking; projected200-trial costs separately labeled. |
| Numerical versus behavioral fidelity | Activation reconstruction does not guarantee behavioral preservation across100 pilot trials. | Same pilot cohort, descriptive associations; best-candidate bootstrap uncertainty saved separately, no iid-token inference. |
| Final-snapshot dictionary coverage | Cumulative training activity conceals13.24% final training-corpus inactive features. | One prespecified expanded-data full-budget TopK checkpoint. Validation inactivity is not global death; final snapshot is distinct from transient optimizer history. |

## Code Changes

Shared changes:training.py adds backward-compatible seed controls/indexed coverage/checkpoint callback/coverage state; evaluation.py adds optional token-weighted/ratio/distribution/L0/bias/norm/feature diagnostics; study_state.py configurable pinned constrainedTPE; multiobjective.py supports indexed manifests,200-budget,KL objective/constraints,fixed dictionary pass,idempotent references; exports/figures correctly distinguish KL from L0; hardware accepts explicit authorized UUID; finalization honors user-requested December10 report filename. Added `dataset/indexed_cache.py`, `sweeps/{large_protocol,dictionary_quality}.py`,new launcher/YAML/README,`tests/test_sprint4.py`,and `analysis/sprint4_*.py` audit/data/replication/budget/resource/feasibility/report utilities. No upstream edit. Exact file list in code_changes.csv.

## Tests and Reproducibility

Before89 passed/10 warnings; final**99 passed/23 warnings**. Focused indexed/eligibility/TPE/legacy suites passed first. Unit tests cover offsets/boundaries/specials,positive eligibility/missing annotations,coverage/recovery,partition hashes/train-only normalization,conditional32768/k24 configs,constrained two-objective TPE,persistence,counting,stale recovery,queue idempotency,KL≠L0 exports,and final-snapshot dictionary targets. Existing identity/backbone/scoring/normalization/lock/finalization tests preserved. Actual GPU smokes add6 largest-width cases,full256 validation,seed/budget experiments,TPE8-attempt restart and final one-attempt full path. `bash -n`,compile and diff checks passed. No tests claimed for unnecessary new extraction or unsuccessful behavior-aware backprop.

Warnings retained:two upstream FlashAttention AMP deprecations; Optuna heartbeat/metric-name/multivariate/group/constraints ExperimentalWarnings; heartbeat Study.ask warnings in explicit storage fixtures. These are supported current APIs with future compatibility risk, not suppressed. Significant MegaBlocks backward failure is a real unresolved feasibility blocker. Existing environment importsOptuna5.0.0 while metadata4.5.0; task-local --no-deps4.5.0 install avoids overwriting it/core packages. New TPE/launcher tests pin that path. Python3.10.20,torch2.5.1+cu124,CUDA12.4,transformers4.48.3,FlashAttention2.7.4.post1. Preexisting NumPy metadata/import discrepancy retained. Seeds/init/data manifests/weights/source hashes/version logs/commands/payload RNG/optimizer/token state are saved. `experiment_manifest.csv` records executable modules and actual paths; GPU jobs ran serially.

## GPU and Computational Resource Estimates

GPU7 `GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c`,NVIDIA L40S,44.988GiB free,no foreign compute process; logicalcuda:0. User explicitly requested device7; no scheduler allocation detected; no scheduler binaries found. GPU4 is occupied and was not used. Launcher rechecks host/scheduler/authorization/occupancy and disk≥80GiB (currently947.6GiB).

Measured33.55M-token training cases210–241s (includes development callbacks); actual256-sequence final behavioral evaluation30.636s; final-snapshot training-corpus passes7.05–8.96s on twoTopK checkpoints. Largest-width smoke peak10.997GiB,selected checkpoint300.88MiB; max200 selected weights~58.77GiB. Warmed step intervals exclude short-smoke checkpoint pauses before extrapolation:width32768 training357–849s/candidate;200 training+evaluation+dictionary passes~22–49.4GPU-hours. Representative full-budget smaller-width measurements project~13.9–15.6GPU-hours/200. Mixed adaptive runtime unknown; add startup,plotting,writes,failures and contention. These are projections from actual indexed expanded data, never scaled from old49min. No extraction needed. Host RSS and extended final convergence costs not fully characterized.

## Production Launch Commands

Prepared for user execution ONLY, scoped initial expanded-cellular-maintenance screening. No200-trial production run launched by the agent.

```bash
cd /home/svs25/SAE
SWEEP_DIR="$PWD/topk_sae/sweeps/optuna_20261210_large_corpus"
nohup bash "$SWEEP_DIR/launch_sweep.sh" --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c --total-trials 200 >> "$SWEEP_DIR/sweep.log" 2>&1 < /dev/null &
echo $! > "$SWEEP_DIR/sweep.pid"
```

Monitor/stop:

```bash
tail -f "$SWEEP_DIR/sweep.log"
ps -p "$(cat "$SWEEP_DIR/sweep.pid")" -o pid,etime,stat,cmd
nvidia-smi
cat "$SWEEP_DIR/status.json"
kill -TERM "$(cat "$SWEEP_DIR/sweep.pid")"
```

Wait for STOPPED/process exit; identical launch block resumes remaining terminal budget, not200 more. While stopped:

```bash
PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m topk_sae.sweeps.multiobjective --study-dir "$SWEEP_DIR" --analyze-only
```

Dashboard on Coltrane (separate terminal):

```bash
PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/optuna-dashboard sqlite:////home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus/study.db --host 127.0.0.1 --port 8080
```

On laptop:`ssh -N -L 8080:127.0.0.1:8080 svs25@coltrane.egr.duke.edu`; open http://127.0.0.1:8080/. No public bind. To view old pilot, copy its DB and serve the copy; never attach a writable dashboard to frozen historical storage.

## Blockers and Limitations

Preferred5–10M tokens/20k+ proteins/500–1000dev/1000+final not supported by current positive eligibility policy; bounded dataset explicitly retained without relabeling allbackground as benign. No independent external final cohort. Activation caches lack exact original revision provenance, partly addressed by live compatibility checks. Recorded clustering does not prove remote independence. No converged training budget,production-qualified candidate,independent seed-stable feature correspondence or matched new-corpus linear baseline. Behavior-aware backward BLOCKED; no new extraction required. Strict cross-process reproducibility unresolved. Final-snapshot dictionary death13.24% is unfavorable and preserved. FullvalidationmeanL015.966 fails strict bound; noposthoc rounding. These scientific limits do not become PASS because the launcher works.

## Research Conclusions

Established:existing cache reuse is practical; whitelist caused pilot scarcity; positive family screening expands supported coverage without extraction; seed replication retains large fidelity failure; training duration affects both numerical and behavioral curves; final dictionary coverage differs materially from cumulative activity. Preliminary:lr/batch/sample associations motivate the refined search but do not prove architecture superiority. Unsupported:production readiness,semantic interpretability,causal feature control,universal convergence or external generalization. Original frozen SAE remains a contextual/observational model.

## Immediate Next Steps

User may launch the scoped200-terminal-attempt constrained study,monitor feasible NLL–KL tradeoffs plus final dictionary support,then freeze a manageable finalist set for extended training,>=3expanded-data init seeds and genuinely independent benign confirmation. Investigate sparse feature underutilization with independently validated mitigation only after observed evidence; do not add untested auxiliary losses mid-study. Pursue independently annotated broader families/lengths/taxa to address preferred-scale and external-confirmation gaps. Develop a frozen-weight input-gradient backend before behavior-aware experiments. Keep causal promotion BLOCKED.

## Historical Artifact Integrity

1438 historical paths preserved by recordedSHA/size/mtime checks; all100 pilot checkpoint SHAs reconciled. OldSQLite/configs/sampler/checkpoints/results/figures/reports/caches unchanged. Large activation payloads not redundantly fully hashed; all mappings and sampled raw/memmap/live comparisons recorded. Historical PROJECT_STATUS.md and December9 report untouched; no root status recreated. Today's explicitly named PROJECT_UPDATE_121016.md was created before implementation and cumulatively appended. No commits,pushes,resets,force-adds or discarded user changes. Scientific reporting was required and completed here.

## Artifact Manifest

`results/20261210/sprint4/`:pilot_analysis/,data/,replications/,budget_diagnostics/,behavior_aware/,architecture_resources/,tpe_integration/,full_validation_pilot67/,final_dictionary_check/,final_path_smoke/,dashboard_smoke/,runtime_packages/. Top-level experiment/artifact/input/checkpoint/figure manifests,gates,source/environment/GPU/integrity/resource records. `figures/20261210/sprint4/`:10figure sets,plot_data,figure_manifest.csv. New study directory contains zero-trialSQLite,YAML,protocol,status,launcher,README,readiness,manifests. Exact file hashes/bytes and purposes recorded in artifact_manifest.csv; runtime outputs/checkpoints/databases ignored byGit.
