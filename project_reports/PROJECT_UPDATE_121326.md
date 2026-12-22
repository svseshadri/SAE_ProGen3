
## December 13 — Completed268M Training Status and Results

Read-only status review. Actual repository commit: `7d986a96c095c2e7be627d2b693b33d769f0fae5`. Campaign status `COMPLETE_TO_REQUESTED_STAGE`; allfive reached268,435,456tokens. Recordedprocess exited;GPU7idle atcheck. Completed2026-12-11 20:46:16UTC (15:46:16Eastern), actualstage5278.601015seconds (87minutes58.6seconds). No newtraining launched.

| Trial | NLL degradation (%) | KL | L0 | Final utilization |134→268M NLL improvement pp [95% paired CI] |
|---|---:|---:|---:|---:|---|
|140|5.629018|0.133495|31.930337|0.914978|0.293759 [0.051055,0.531100]|
|150|4.526718|0.105775|63.828585|0.950592|0.045242 [-0.139801,0.219889]|
|40|6.611595|0.140469|31.943540|0.991089|0.516440 [0.307002,0.735274]|
|38|9.861289|0.175819|31.898382|0.999756|-0.006977 [-0.319820,0.334588]|
|118|12.997433|0.205770|32.206586|1.000000|0.298943 [-0.012250,0.656030]|

Results verified against canonical metrics and matching auto-appended December11 milestone records. Full validation256proteins/256recordedclusters; development32keptseparate. Paired whole-cluster bootstrap2000draws/seed42 via existing validated helper; positive improvement favors training. Exploratory reused validation, not independent confirmation or numerical-run uncertainty. No newmodel forwards, training, tests or code changes; prior helper test scope retained. Existing upstreamAMPwarnings remain visible during imports.

Trial140 remains strongest sparsity-feasible fidelity candidate butmean5.629018%,upperCI6.864070%,KL.133495,top1.774303 andutilization.914978 fail production requirements. Trial40 gains most latest-stage NLL and hasutilization.991089 butmean6.611595%stillfails. Dense150mean4.526718%passespointtarget butupperCI5.546207%,L063.828585,KL.105775 andtop1.797029 fail;utilizationnow.950592passes.38largelyplateaus;118remainsweak/infeasibleL032.206586. No production-qualified candidate.

Recommendation: freeze the completed endpoint and perform a formal268M audit/paired/tail analysis before additional compute. Prioritize140/40for budget-lock/independentseed planning; no automaticfurtherdoubling. Behavior-awaremethodologyremainsPARTIAL;reservedconfirmation andindependentfinalistseedsNOTRUN unless separatelycompleted artifacts establishotherwise. CausalpromotionBLOCKED. Historicalreports/results/checkpoints untouched; onlythisdatedreportcreated/appended.



## Sprint 6A — Final Conventional SAE Characterization and Next-Objective Readiness

### Prespecified Scope and Report Reconciliation

Actual commit7d986a96c095c2e7be627d2b693b33d769f0fae5; the December13report exists locally as an untracked file from the preceding status review. Its bytes are preserved. The authoritative30continuation milestone records remain in the December11report. No report is moved or rewritten.

Audit all five completed268M trajectories and30milestones before locking reference140/40/150. Primary134→268M paired changes use256recorded-cluster-disjoint validation proteins,2000whole-cluster draws/seed42. Preserve cohort/normalization definitions and assess native-drift algebraic sensitivities. No automatic536Mextension. Prepare fresh independentseed43/44 runs for140/40 only after checking exactseed42method compatibility, including historical numerical-prefix decoder projection. No substantial replication or behavior-aware training is launched. Bounded synthetic and benignGPU7methodological smokes are authorized after availabilitychecks. Freeze conditions before examining new outcomes. Reserved368outcomes, causal steering and functionaloptimization remain forbidden.


<!-- SPRINT6A_FINAL_EVIDENCE_20261213 -->

## Sprint6A — Final Evidence and Readiness

### Sprint6A Executive Summary

The planned conventional campaign is COMPLETE: all five candidates reached 268,435,456 tokens. No candidate is production-qualified. Trials140 and40 are locked as sparse references;150 is a dense diagnostic. Four fresh-seed replications are prepared and remain NOT RUN. Behavior-aware methodology and observational benchmark readiness remain PARTIAL. No automatic536M continuation is justified.

### Starting Repository State and Report Reconciliation

Inspected HEAD `7d986a96c095c2e7be627d2b693b33d769f0fae5`; prior implementation commit `fe0fbf937175384786567be320fc0415c710ae54`. The December13 report was initially untracked and contained a status review. Every original byte is preserved. The authoritative30 milestone records reside in the December11 report and raw campaign outputs. Earlier134M summaries describe historical state; they were not rewritten.

### Completed Conventional Campaign Audit

Five candidates;30/30 milestone records reconcile exactly; no gaps/duplicates. Six continuation checkpoints per candidate50/67/100/134/201/268M, plus original33M source. Latest checkpoints/configs/Adam/counters/sampler/RNG/provenance verified and CPU restored; frozen sample stream retained. Fullvalidation33/67/134/268M. Actual completed-stage walltime 5278.601015s =87min58.601s, from saved timestamps; not isolated optimizer time. Masks/logits were not independently saved, so mask provenance is source/support audit, not tensor remeasurement. See `conventional_audit/*.csv` and `history_integrity.json`.

### Final268M Validation Results

Evaluation uses256 proteins,256 recorded clusters and67,783 residues. The primary estimand is sequence-weighted relative NLL degradation: mean[100×(reconstructed NLL−native NLL)/native NLL], in percent. Token-weighted results are retained separately. KL direction is native||reconstructed, in nats per residue. Targets are aligned next residues. The original strict mean-NLL target is below5%. No sparse candidate meets it. Confidence intervals describe sequence/cluster uncertainty within seed42, not initialization uncertainty.

| trial_number | relative_delta_nll_pct | relative_delta_nll_ci_low | relative_delta_nll_ci_high | kl_base_to_patched | mean_l0 | nmse | explained_variance | top1_agreement | final_training_corpus_dictionary_utilization |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 5.629018 | 4.438933 | 6.86407 | 0.1334951 | 31.93034 | 0.02805088 | 0.9567912 | 0.7743033 | 0.914978 |
| 150 | 4.526718 | 3.590457 | 5.546207 | 0.1057755 | 63.82859 | 0.02192572 | 0.966097 | 0.7970291 | 0.950592 |
| 40 | 6.611595 | 5.326345 | 7.981742 | 0.1404686 | 31.94354 | 0.02867049 | 0.9558556 | 0.7677206 | 0.9910889 |
| 38 | 9.861289 | 8.278979 | 11.45295 | 0.1758191 | 31.89838 | 0.03466948 | 0.9466978 | 0.7399196 | 0.9997559 |
| 118 | 12.99743 | 11.25273 | 14.77715 | 0.2057695 | 32.20659 | 0.03786943 | 0.9416607 | 0.7174897 | 1 |


### Complete Training and Validation Histories

All original screening rows and all three continuation stages are retained in the full per-candidate histories. Plot summaries select measured rows deterministically; there is no smoothing or fabricated interpolation. The original4096-activation normalized prefix,32-protein development cohort, and256-protein validation cohort remain distinct. Full validation was measured at33/67/134/268M, not at50/100/201M. Explained variance does not establish behavioral equivalence.

### Final Paired134M→268M Analysis

The table reports after-minus-before changes; negative values indicate benefit. The primary paired bootstrap resamples whole recorded clusters, using2000 draws and seed42. A10,000-draw sensitivity analysis is retained. Every comparison uses the same256 sequences. Relative degradation and absolute ΔNLL weight proteins differently; trial140’s absolute ΔNLL interval crosses zero even though its relative-NLL interval favors benefit. Do not treat these as interchangeable significance claims.

| trial_number | relative_nll_degradation_pct_change | relative_nll_degradation_pct_change_ci_low | relative_nll_degradation_pct_change_ci_high | kl_base_to_patched_change | kl_base_to_patched_change_ci_low | kl_base_to_patched_change_ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| 140 | -0.2937588 | -0.5310995 | -0.0510554 | -0.002268928 | -0.004243345 | -0.0003367806 |
| 150 | -0.04524183 | -0.2198888 | 0.1398011 | -0.002248368 | -0.003965829 | -0.0004894939 |
| 40 | -0.5164403 | -0.7352744 | -0.3070017 | -0.005859335 | -0.007686802 | -0.004027645 |
| 38 | 0.006976537 | -0.3345881 | 0.3198197 | -0.0008940333 | -0.00429926 | 0.002354806 |
| 118 | -0.2989425 | -0.6560296 | 0.01225007 | -0.00434216 | -0.008974921 | -0.0005453466 |

Trial140 absoluteΔNLLchange CI crosses zero despite relativeNLLbenefit CI excludingzero; report both, not a uniform significance claim.

### Cumulative33M→268M Analysis

Secondary cumulative changes are reported below. The67→268M contrast is also included. These contrasts share checkpoints and proteins; they are not independent replications.

| trial_number | contrast | relative_nll_degradation_pct_change | relative_nll_degradation_pct_change_ci_low | relative_nll_degradation_pct_change_ci_high | kl_base_to_patched_change | kl_base_to_patched_change_ci_low | kl_base_to_patched_change_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 33to268 | -2.333574 | -2.776108 | -1.904446 | -0.02508535 | -0.0291924 | -0.0212656 |
| 140 | 67to268 | -1.17529 | -1.47997 | -0.8597432 | -0.01312031 | -0.01578474 | -0.01038209 |
| 150 | 33to268 | -1.085305 | -1.3587 | -0.8238347 | -0.01532033 | -0.01835165 | -0.0125131 |
| 150 | 67to268 | -0.6845865 | -0.9546132 | -0.4345594 | -0.009910405 | -0.01205562 | -0.007814582 |
| 40 | 33to268 | -3.237351 | -3.665781 | -2.821674 | -0.03544082 | -0.03963499 | -0.03143886 |
| 40 | 67to268 | -1.134455 | -1.391851 | -0.8945899 | -0.01221336 | -0.01449881 | -0.01000577 |
| 38 | 33to268 | -1.091847 | -1.529605 | -0.6917612 | -0.01304412 | -0.01763271 | -0.008786994 |
| 38 | 67to268 | 0.1434977 | -0.1381147 | 0.4258749 | 0.0001921679 | -0.003015965 | 0.003296975 |
| 118 | 33to268 | -1.570639 | -2.011518 | -1.150364 | -0.01851796 | -0.02323978 | -0.01383846 |
| 118 | 67to268 | -0.3226343 | -0.6568587 | 0.01455646 | -0.004907813 | -0.008736428 | -0.0009942604 |


### Numerical Repeatability

Saved native sequence NLLs are exactly equal between134M and268M for all candidates. Native logits, KL drift and agreement drift were not saved, so scalar equality cannot establish their equality. Common-denominator and common-native algebraic sensitivities preserve the140/40 relative-NLL benefit. The10,000-draw sensitivity also retains their signs. Same-layout fixture identity and repeatability are separate from unresolved cross-layout and historical cross-process numerical differences.

### Marginal Training Benefit and Diminishing Returns

Measured improvement per token, optimizer update and wall minute is retained. Leading candidates show diminishing returns. This is descriptive evidence over finite budgets, not a fitted scaling law or proof of mathematical convergence.

| trial_number | contrast | nll_improvement_pp | nll_improvement_pp_per_million_tokens | kl_reduction_per_million_tokens | nll_improvement_pp_per_minute |
| --- | --- | --- | --- | --- | --- |
| 140 | 33to67 | 1.158284 | 0.03451956 | 0.0003565861 | 0.1492742 |
| 140 | 67to134 | 0.8815313 | 0.01313584 | 0.0001616981 | 0.06357314 |
| 140 | 134to268 | 0.2937588 | 0.002188674 | 1.690483e-05 | 0.01080138 |
| 150 | 33to67 | 0.4007183 | 0.01194233 | 0.0001612282 | 0.05406987 |
| 150 | 67to134 | 0.6393446 | 0.009526977 | 0.0001141732 | 0.04680671 |
| 150 | 134to268 | 0.04524183 | 0.0003370779 | 1.675165e-05 | 0.001703495 |
| 40 | 33to67 | 2.102895 | 0.06267117 | 0.0006922322 | 0.5016587 |
| 40 | 67to134 | 0.6180152 | 0.009209144 | 9.468231e-05 | 0.08031291 |
| 40 | 134to268 | 0.5164403 | 0.00384778 | 4.365544e-05 | 0.03652347 |
| 38 | 33to67 | 1.235344 | 0.03681613 | 0.0003944721 | 0.39731 |
| 38 | 67to134 | -0.1365212 | -0.002034324 | -1.618566e-05 | -0.02408405 |
| 38 | 134to268 | -0.006976537 | -5.197925e-05 | 6.661067e-06 | -0.0006861529 |
| 118 | 33to67 | 1.248004 | 0.03719343 | 0.0004056141 | 0.387176 |
| 118 | 67to134 | 0.02369182 | 0.0003530356 | 8.42889e-06 | 0.002916408 |
| 118 | 134to268 | 0.2989425 | 0.002227295 | 3.235161e-05 | 0.03015234 |


### Final Dictionary Recovery and Feature-Lineage Analysis

Seven snapshots use the same complete training-residue corpus:33/50/67/100/134/201/268M. Inactive means zero observed firings, rare means1–9, and supported means at least10. These are support categories, not semantic claims. Trial140 has6593 features inactive at67M and active at268M:6445 supported and148 rare. Of those,3946 are supported at134/201/268M;398 reactivated at134M but are inactive again at268M. Only124 are first observed active at the final snapshot. Adjacent and endpoint transitions, concentration and quantiles are retained.

| trial_number | width | persistent_inactive_all7 | persistent_supported_all7 | persistent_active_all7 | repeated_state_changes_ge2 | reactivated_67_to268 | recovered_rare_final | recovered_supported_final | recovered_active201 | supported134_201_268_after_inactive67 | reactivated134_lost268 | previously_active33_or50 | newly_observed_active_final | rare67_supported_final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 32768 | 245 | 18036 | 19305 | 10902 | 6593 | 148 | 6445 | 5826 | 3946 | 398 | 4782 | 124 | 2680 |
| 150 | 32768 | 222 | 23928 | 24966 | 5966 | 3498 | 60 | 3438 | 3165 | 2235 | 177 | 2265 | 81 | 1606 |
| 40 | 16384 | 0 | 13424 | 14428 | 1973 | 907 | 6 | 901 | 851 | 540 | 16 | 843 | 4 | 928 |
| 38 | 8192 | 0 | 7605 | 7815 | 188 | 80 | 0 | 80 | 79 | 76 | 0 | 61 | 0 | 34 |
| 118 | 4096 | 0 | 4094 | 4094 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


### Within-Trajectory Feature Geometry

Decoder and encoder directions are compared by the same feature index at67→134,134→268 and67→268M. The reactivated group is defined by inactivity at67M and activity at268M. Counts and zero-norm exclusions are explicit. Direction cosine and norm changes describe geometry; they do not establish semantic stability, feature absorption, splitting or causality.

| trial_number | direction | group | n_features | cosine_median | norm_change_median |
| --- | --- | --- | --- | --- | --- |
| 140 | decoder | reactivated | 2858 | 0.06723903 | 6.228554e-05 |
| 140 | decoder | persistent_supported_all7 | 18036 | 0.9328448 | -1.342705e-05 |
| 140 | encoder | reactivated | 2858 | 0.4444242 | 0.5981796 |
| 140 | encoder | persistent_supported_all7 | 18036 | 0.8707215 | 0.2791333 |
| 40 | decoder | reactivated | 574 | 0.05802988 | 0.0001434994 |
| 40 | decoder | persistent_supported_all7 | 13424 | 0.944465 | -4.30744e-05 |
| 40 | encoder | reactivated | 574 | 0.3560702 | 0.6690553 |
| 40 | encoder | persistent_supported_all7 | 13424 | 0.8761781 | 0.2344579 |


### Sequence-Level Behavioral Heterogeneity

All256 proteins are retained. Median,95th percentile, maximum, and fractions above10% and50% degradation are reported. Only55/256 trial140 proteins,63/256 trial40 proteins, and29/256 trial150 proteins improve at all three increments. The table’s improvement fractions describe the primary134→268M change. Longitudinal pattern counts and descriptive correlations are retained; shared endpoints make increments dependent.

| trial_number | fraction_improved | fraction_worsened | relative_nll_degradation_pct_q0.5 | relative_nll_degradation_pct_q0.95 | relative_nll_degradation_pct_q1 | fraction_gt10 | fraction_gt50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 0.5664062 | 0.4335938 | 2.570281 | 22.1678 | 72.35784 | 0.1796875 | 0.01953125 |
| 150 | 0.53125 | 0.46875 | 2.094384 | 19.22319 | 67.19382 | 0.1289062 | 0.00390625 |
| 40 | 0.6015625 | 0.3984375 | 3.315511 | 25.89311 | 86.3951 | 0.1757812 | 0.01953125 |
| 38 | 0.4882812 | 0.5117188 | 6.109196 | 35.35515 | 93.56628 | 0.28125 | 0.02734375 |
| 118 | 0.53125 | 0.46875 | 7.711061 | 43.05047 | 93.08828 | 0.421875 | 0.03515625 |


### Final Conventional Production Qualification

BLOCKED. The frozen criteria and signed margins remain in the production-qualification CSV. Trial150 has mean NLL degradation4.5267%, but its upper confidence limit is5.5462% and L0≈63.83 exceeds sparse eligibility. Every candidate’s KL exceeds.05. Trial40’s utilization≈.9911 does not repair its behavioral failure. Independent initialization robustness and final confirmation remain NOT RUN.

### Conventional Reference Checkpoint Lock

The lock JSON records exact configurations, latest and milestone SHA256 values, normalization and data manifests, backbone revision and precision, evaluation cohorts, and the verified tuple6=block5-output/block6-input mapping. Checkpoints are referenced by path and hash, never copied.

| trial | role | latest_checkpoint_SHA256 | path |
| --- | --- | --- | --- |
| 140 | PrimaryA: strongest sparsity-feasible fidelity | dccebe59ce33e9a768f9ac002e563f652942667955f1e852ef6895dbfb4bb702 | results/20261211/sprint5/convergence/trial_0140/latest.pt |
| 40 | PrimaryB: balanced fidelity/dictionaryquality | f9e99915e6106531a0c7877ae7adb1260b23438eda2243cce1c466026b56ae88 | results/20261211/sprint5/convergence/trial_0040/latest.pt |
| 150 | DiagnosticC: dense below5%pointestimate | 45e18882e1225fa8a5a58f906e7c8d5a65edf174007275453d4f6c87164e7cc6 | results/20261211/sprint5/convergence/trial_0150/latest.pt |


### Decision Against Automatic536M Continuation

Close the planned268M conventional campaign. Trials140/40 still show measurable relative-NLL improvements, but diminishing returns, sequence heterogeneity, unmet fidelity criteria and untested initialization robustness favor replication and methodology next. This does not prove convergence. Historical GateX applies to268M and provides no authorization or prespecified rule for536M.

### Independent Replication Experimental Design

Freeze trials140/40 and fresh initialization seeds43/44, each at268,435,456 tokens, with data-order seed42. Existing seed42 is eligible as a historical protocol-compatible replicate after configuration/provenance audit and exact synthetic training parity, including the original numerical-prefix forwards. Four additional runs total1,073,741,824 tokens. Retain seven snapshots; full validation occurs at33/67/134/268M. Report every seed and the across-seed mean/SD/range; distinguish seed variability from sequence confidence intervals. Do not select a best seed. Reserved368 outcomes remain untouched.

### Replication Infrastructure and Resource Requirements

Ready isolatedlauncher, exclusive lock, atomiccheckpoint/status, fail-closed source/manifest fingerprints, UUID/foreignprocess/diskchecks, SIGTERM/recovery, evaluation provenance. Actual boundedclosedstdin/nohup test:6steps, stopafter2 thenresume4; model/Adam/sampler/firing/Python/NumPy/TorchCPU/CUDARNG allmaxdiff0 vsuninterrupted. PeakallocatedGPU 3.5049GiB; fullcampaignpeak unknown. Config32768widthtested. ShortCPU parity also exactlymatches historicaltrain_candidate includingprefixprojection. Full4runNOTLAUNCHED.

| trial_number | seed | tokens | estimated_training_seconds | estimated_evaluation_seconds | estimated_loading_checkpoint_seconds | total_estimated_seconds | planning_seconds20pct | peak_memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 43 | 268435456 | 3120.193 | 219.1312 | 37.11341 | 3376.438 | 4051.726 | NOT RECORDED for fullreplication; smoke recordedseparately |
| 140 | 44 | 268435456 | 3120.193 | 219.1312 | 37.11341 | 3376.438 | 4051.726 | NOT RECORDED for fullreplication; smoke recordedseparately |
| 40 | 43 | 268435456 | 1583.426 | 197.7436 | 10.33042 | 1791.5 | 2149.8 | NOT RECORDED for fullreplication; smoke recordedseparately |
| 40 | 44 | 268435456 | 1583.426 | 197.7436 | 10.33042 | 1791.5 | 2149.8 | NOT RECORDED for fullreplication; smoke recordedseparately |


### Behavior-Aware Methodological Status

PARTIAL. The isolated fixture uses two development references,366 residue targets,8 optimizer steps and2928 residue exposures, with a fresh TopK384/1024/k16 SAE. MSE and MSE+.1 aligned KL validate bounded methodology, not production efficacy. The coefficient was retained from the previous fixture, not selected from outcomes. A future matched-comparison protocol is prepared but NOT RUN. [End-to-end SAE training](https://arxiv.org/abs/2405.12241) motivates testing behavior-aware objectives in other models; it does not establish success for ProGen3.

### Numerical Batching Investigation

The initial repeated-layout loop reprojected decoder weights between repetitions. Its3.05e−5/6.10e−5 changes therefore confound projection with repeatability; those artifacts are preserved. The follow-up projects once, freezes weights and verifies hashes. Serial, padded and equal-length duplicate layouts each repeat exactly, with zero identity difference. Padded native hidden-state relative L2 differences are.00917/.01389, with native KL(serial||padded)≈.000640/.000536. The equal-length duplicate control still differs: relative L2≈.00928 and KL≈.000301. Padding alone cannot explain the discrepancy. An untrained TopK SAE amplifies it; this is not production-performance or biological evidence. Canonical serial evaluation matches the conventional pathway. No tolerance was relaxed.

### Decoder-Normalization Compatibility

Conventional replication preserves historical detached column normalization on every SAE forward. The behavior fixture instead projects once before all microbatches in an optimizer step, temporarily disabling internal projection; both objectives share that policy. A single forward matches conventional outputs and gradients exactly in the CPU test. Accumulated microbatch behavior is an explicit methodological factor. No tangent-gradient projection or historical trainer change was introduced. No steering was executed.

### Methodological Correctness and Recovery Validation

Aligned differentiable KL, target masks, residue-weighted serial accumulation, frozen-backbone behavior and restoration were checked. Eight uninterrupted steps versus4+restore+4 produce exact equality of model, optimizer, full end-RNG state, data order and loss. SAE gradients are finite and nonzero; backbone gradients are absent and its hash is unchanged. Original versus non-memory-optimized backend differences are zero on the fixture. Runtime is5.739 seconds with.855 GiB peak allocation; the fixed-weight follow-up takes3.717 seconds. These bounded results do not establish production readiness.

### Observational Interpretability Benchmark Design

Prepared roles are methodology development32, feature/concept selection151, and internal observational evaluation256. Accessions and recorded clusters are disjoint across roles. These historical partitions influenced SAE selection, so the evaluation is not independent confirmation. Positive UniProt/InterPro provenance is recorded. Missing cross-references or assignment to another family do not prove a negative. Unknown labels remain missing; conflicting labels are rejected and BH adjustment preserves missing hypotheses. Association is blocked until a vetted explicit-negative contract exists. Localization requires independent residue annotations. Native dimensions and training-only PCA/random baselines are planned under matched conditions. Cross-seed matching is conditional on completed replicas and must assess geometry, activity, null matches and held-out stability separately. External acquisition is a plan only; no new atlas extraction or reserved368 evaluation occurred. [InterPLM](https://www.nature.com/articles/s41592-025-02836-7) motivates observational protein-SAE benchmarks, without establishing interpretability here.

### Scientific Validation Gates

| gate | status | evidence |
| --- | --- | --- |
| A | PASS | Inherited scoped evidence: Retained verified tuple6=block5out/block6in and live/cache equivalence |
| B | PASS | Inherited scoped evidence: Exact identity in new paired validation and isolated backend fixture |
| C | PARTIAL | 140/40/38/118 meanNLL>5%; dense150 mean4.5267% pointPASS, upperCI>5%; no sparse behavioralPASS. |
| D | PASS | Inherited scoped evidence: Signed next-token scoring retained; new analytical differentiable KL alignment test passes |
| E | PARTIAL | Inherited scoped evidence: Cluster-disjoint internal data; no untouched external confirmation |
| F | BLOCKED | Inherited scoped evidence: No protease steering/generation/causal promotion |
| G | PASS | Inherited scoped evidence: Paired same-process protocol retained; strict cross-process backbone equality unresolved |
| H | PASS | Inherited scoped evidence: Prior matched conventional controls retained within old training-domain scope; new-domain baselines NOT RUN |
| I | PASS | Inherited scoped evidence: Completed equal-token bounded screening reconciles; not convergence |
| J | PARTIAL | 40highutilization.9911 withL0≈32 but failsbehavior;140utilization.9150<.95. Activity isnotinterpretability. |
| K | NOT RUN | Inherited scoped evidence: Finalist replication/locked confirmation not completed |
| L | PASS | Inherited scoped evidence: Frozen study read-only; all records/checkpoint hashes reconcile |
| M | PASS | Historical scopedlauncher evidence retained; newisolatedfreshlauncher closedstdin/SIGTERM/resume validated. |
| N | PASS | Inherited scoped evidence: Frozen conservative benign corpus and boundaries retained; preferred scale not met |
| O | PASS | Inherited scoped evidence: Prior cache provenance/integrity retained; no new extraction or payload changes |
| P | PARTIAL | Observed diminishing returns through268M; no mathematicalconvergence claim. |
| Q | BLOCKED | Every candidate fails at least one frozen production criterion; independentseeds/confirmation NOTRUN. |
| R | PASS | Inherited scoped evidence: 200 source records/objectives/constraints/checkpoints reconcile;0 discrepancies |
| S | PASS | Inherited scoped evidence: Five contrasting finalists frozen before new training outcomes |
| T | PASS | All5final state/sample-stream audits; fresh6stepGPU stop/resume exactmodel/Adam/sampler/RNG; separateCPU historicalprefixparity. |
| U | PARTIAL | Planned268M endpoint COMPLETE;140/40primaryNLLbenefitCIpositive, otherNLLintervals span0; no asymptoticconvergence. |
| V | NOT RUN | Independent43/44for140/40prepared, notlaunched. Historical42protocolcompatible; freshsmoke isnotreplicate. |
| W | NOT RUN | Reserved368outcomes untouched; no independentfinalconfirmation. |
| X | PASS | Historical268Mdecision preserved and stagecompleted. Doesnotauthorize536M. |
| Y | PASS | References140/40/150 fullSHA/config/data/norm/backbone/evaluation provenance audited andlocked. |
| Z | PARTIAL | Bounded scoring/masks/gradient/frozenbackbone/recovery pass; batchlayout differences persist withoutpadding; newonce-step projection factor and productionlongrun unresolved. |
| AA | PARTIAL | Roles/provenance/missinglabel/BHhelpers prepared; explicitnegative andlocalizationcontracts missing; reusedinternalvalidation isnotindependentconfirmation. |


### Figures Generated

Fifteen conventional figure sets are exported as PDF, SVG and300-DPI PNG under `figures/20261213/sprint6a/`. The figure manifest records titles, purposes, input artifacts, commands, interpretations and limitations. Reproduce from compact inputs with `python -m analysis.sprint6a_figures --from-summary results/summaries/sprint6a_conventional_final`. Lines join actual measured points. Resource projections and research decisions are identified as such.

### Code and Infrastructure Changes

New isolatedmodules reuse testedcontinuation/evaluation/statistics/dictionaryhelpers. No oldtrainermath or upstreamchanges. Files:

- `analysis/sprint6a_figures.py`
- `analysis/sprint6a_replication_prepare.py`
- `analysis/sprint6a_batching.py`
- `analysis/sprint6a_methodology.py`
- `analysis/sprint6a_launcher_smoke.py`
- `analysis/sprint6a_conventional.py`
- `analysis/sprint6a_finalize.py`
- `analysis/sprint6a_benchmark.py`
- `topk_sae/sweeps/replication.py`
- `topk_sae/sweeps/independent_replication.py`
- `topk_sae/sweeps/methodology.py`
- `scripts/launch_independent_replication.sh`
- `tests/test_sprint6a.py`
- `.gitignore`

### Tests and Reproducibility

Before134passed/23warnings; focused9passed/2warnings; after143passed/23warnings. Actualcommands: `PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest -q` and `-m pytest tests/test_sprint6a.py -q`. Logs under `logs/`.23warnings comprise upstreamFlashAttentionAMPdeprecations,OptunaexperimentalAPI flags/metricnames andheartbeatmanualask/tellwarning; unsuppressed, no observed correctnessfailure, heartbeat alone not reliedon (exclusivePID/stalechecks retained). No packages upgraded. CPUrunbefore/after, GPUfixtures onlyGPU7UUID/L40S, bf16backbone/float32SAE,TF32off,seeds42(data)/43(replicafixture), frozenmodelrevision/normalization. Initialaudit failedcohortassumption thenJSONnonfinite serialization; both logsretained, assumptionsfixedtoactualfrozenprotocol andnonapplicableJSONfieldsnull, allsuccessfulauditoutputsverified. No experimentreruntoimproveresults. Code guardmovedbeforemkdirafterlaunchersmoke; focusedtestsverifyrejectedlimits write nothing.

### GPU Resources and Runtime Projections

AuthorizedGPU7UUID `GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c`, ColtraneL40S. BeforeeachGPUfixture verifiedidleness/no foreignprocesses andCUDAenvironment; no concurrentlargejobs. Fourfreshrunsestimated 2.8711h,20%headroom 3.4453h. Estimateusesmeasured134Mtrainingthroughput scaledtofullfresh268M, scheduledvalidation/dictionary andI/Ocost; notjust134Mcontinuationcost. FullreplicapeakNOTRECORDED; actualsmoke3.505GiB. Keep7milestones+latestperrun; about7.14GiB forfourcheckpointsets, plusCSV/diagnostics/headroom, check20GiBminimum. Nohistoricalweightsduplicated.

### Conditional Future Launch Commands

Preparedandvalidated command for a future explicitlyauthorized four-run campaign; NOTEXECUTED:

```bash
nohup bash scripts/launch_independent_replication.sh --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c --experiment-dir results/20261213/independent_replications > results/20261213/sprint6a/logs/independent_replication.log 2>&1 < /dev/null &
```

CaptureactualPID,monitorstatus.json/campaignlog. Samecommand resumesatomiclateststates. Recheckidleallocationatlaunch; leaveoriginalsources/manifest/readinesshashesunchanged. Fourfullrunsstill require userauthorization.

### Remaining Blockers

Independent seeds and reserved final confirmation remain NOT RUN. Sparse behavioral targets are unmet. Batch-layout numerics and the production decoder-policy choice remain unresolved. Annotation negatives and independent localization contracts are missing. Saved scalar NLL cannot recover missing logits or per-token masks. Full-replica memory and runtimes are estimates. No536M, substantial behavior-aware training, large atlas extraction, causal promotion or functional optimization was launched.

### Research Conclusions

Retain the locked140/40/150 references. Conventional training shows diminishing returns and heterogeneous sequence effects without production fidelity. Establish initialization robustness before architecture or objective claims. The behavior fixture validates bounded engineering, not superiority. Benchmark preparation does not itself validate interpretability.

### Prioritized Immediate Next Steps

1. After explicit authorization, execute the four prepared268M replicas and report all seeds.
2. Qualify canonical serial behavior training and the decoder-policy factor before proposing a bounded matched-objective experiment.
3. Establish explicit-negative and independent localization contracts, then evaluate matched observational baselines.
4. Use reserved confirmation only after selection/robustness prerequisites. Causal promotion remains BLOCKED.

### Git-Trackable Scientific Summaries

`results/summaries/sprint6a_conventional_final/` contains compact principal plotting inputs, configurations, reference hashes, decisions, projections and figure manifest. `results/summaries/sprint6a_methodological_validation/` contains bounded test results and protocols, without weights. Narrow ignore exceptions permit only CSV/JSON/README files. No force-add, commit, push or reset occurred. Historical67M/134M summaries are preserved.

### Historical Artifact Integrity

The original historical inventory is checked against `manifests/historical_before.json`; the final verification is in `historical_after.json` and `historical_integrity.csv`. Selected checkpoint/data/source SHA256 values were independently audited. Large inventory payloads are checked by size/mtime unless a full hash was recorded; this is not a claim that every large cache was rehashed. Today’s original report prefix is hash-verified, and all earlier reports and canonical outputs remain unchanged.

### Artifact Manifest

`manifests/experiment_manifest.json` records actual completion states, commands, environment and failures. `artifact_manifest.csv` lists generated artifacts, sizes, hashes and purposes. The separate figure manifest covers15 figure triplets. Checkpoints remain ignored. Inventory files are excluded from recursive self-hashing.

### Sprint6A final verification and geometry-definition clarification

The geometry table above uses a **contrast-specific** reactivated group, as implemented in `geometry_for_candidate`: inactive at `from_tokens`, active at `to_tokens`. Its134→268M rows therefore contain2858 trial140 features and574 trial40 features. The preceding prose describing that table as using the67M→268M group was incorrect. The separate seven-snapshot lineage table correctly reports6593 trial140 features inactive at67M and active at268M. No generated numerical data changed. For134→268M, median decoder cosine is.06724 for reactivated trial140 features versus.93284 for its persistently supported group; trial40 values are.05803 versus.94446. These are geometric observations, not semantic correspondence claims.

All15 figure sets were reproduced successfully **from the compact summary directory**, without loading checkpoints or activation caches. Axis labels now state units explicitly. A visual inspection of the behavioral-convergence figure confirmed the cohort separation, measured points and uncertainty display. The final numerical test results remain143 passed with23 unsuppressed warnings; focused tests9 passed with2 warnings. Compilation, launcher shell syntax and `git diff --check` passed. No further GPU training was launched.

The actual launcher smoke stopped after2 optimizer steps and resumed4, for6 total; its state comparison was exact across model, optimizer, coverage sampler, firing counters and Python/NumPy/Torch CPU/CUDA RNG. Peak allocated GPU memory was3.5049 GiB. Retaining seven milestone checkpoints plus latest for each of the four proposed replicas requires approximately7.14 GiB at current payload sizes, before additional diagnostics and disk headroom. The launcher requires at least20 GiB free. Full-run peak GPU memory remains unmeasured.

Scientific reporting was required and completed by append-only additions to this December13 report. Historical reports, canonical artifacts and previous summaries remain preserved. Independent full-seed runs, reserved confirmation,536M continuation, substantial behavior-aware training and causal promotion remain unexecuted.


<!-- independentreplication trial0140_seed43 tokens33554432 -->
## Independent conventional replication milestone

trial0140_seed43, 33554432tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_33554432`.

```json
{
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7578526467550546,
    "delta_nll": 0.11815872612896783,
    "mse": 0.8325916214380413,
    "nmse": 0.03289270844106795,
    "explained_variance": 0.9492807558272034,
    "reconstruction_cosine": 0.9699720072094351,
    "kl_base_to_patched": 0.1653582735125383,
    "top1_agreement": 0.7424425686476752,
    "topk_set_overlap": 0.8179813220631331,
    "entropy_difference": 0.11275243908767152,
    "absolute_delta_nll": 0.12132595289222081,
    "relative_delta_nll_ci_low": 7.313643094968302,
    "relative_delta_nll_ci_high": 10.269698475253971,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.776557512581348,
    "reconstruction_forward_seconds": 10.062768587842584,
    "reconstruction_inference_overhead_seconds": 0.28621107526123524,
    "relative_delta_nll_pct": 8.76287556160969,
    "mean_l0": 32.0,
    "activation_density": 0.0009765625,
    "validation_dictionary_utilization": 0.60430908203125,
    "validation_unobserved_feature_fraction": 0.39569091796875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.64429978840053,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.755200148991769,
    "token_weighted_kl": 0.1637754637569922,
    "relative_of_sequence_aggregate_nll_pct": 7.206145200608738,
    "mean_l1_activation": 43.2393069338113,
    "conditional_nonzero_activation_magnitude": 1.351228341681603,
    "high_frequency_validation_latent_fraction": 0.0001220703125,
    "reconstruction_bias_l2": 0.5384507860865319,
    "relative_error_l2": 0.17961251235101372,
    "reconstruction_norm_ratio": 0.9769728786777705,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1512701541185379,
    "relative_error_median": 0.2267371416091919,
    "relative_error_p95": 0.35052233040332786,
    "kl_ci_low": 0.15072468439911973,
    "kl_ci_high": 0.18098353869536368,
    "worst_sequence_relative_nll_pct": 84.70561981201172,
    "worst_sequence_kl": 0.8402964472770691,
    "sampled_decoder_nearest_cosine_median": 0.2288004606962204,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.815399169921875,
    "final_training_corpus_dead_feature_fraction": 0.184600830078125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.2283935546875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0001220703125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.22913844883442,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 33554432,
    "optimizer_steps": 8192,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "fff33208351f35fdc51ad68bab00884944e0c38b2a1ebfa31e10ada3909a8d08",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0140_seed43 tokens50331648 -->
## Independent conventional replication milestone

trial0140_seed43, 50331648tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9518692940473557,
    "delta_nll": 0.13260956255794554,
    "mse": 0.9343731449916959,
    "nmse": 0.037066616758238524,
    "explained_variance": 0.9440614357590675,
    "reconstruction_cosine": 0.9652599580585957,
    "kl_base_to_patched": 0.1669387104047928,
    "top1_agreement": 0.7201606957241893,
    "topk_set_overlap": 0.8096502162516117,
    "entropy_difference": 0.12720801364048384,
    "absolute_delta_nll": 0.13555339064373584,
    "relative_delta_nll_ci_low": 5.314135566273035,
    "relative_delta_nll_ci_high": 17.290117758839912,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2241563349962234,
    "reconstruction_forward_seconds": 1.2541777770966291,
    "reconstruction_inference_overhead_seconds": 0.030021442100405693,
    "relative_delta_nll_pct": 10.633672856798512,
    "mean_l0": 32.0,
    "activation_density": 0.0009765625,
    "validation_dictionary_utilization": 0.5682373046875,
    "validation_unobserved_feature_fraction": 0.4317626953125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8231368735432625,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9602082140380312,
    "token_weighted_kl": 0.1641826374948476,
    "relative_of_sequence_aggregate_nll_pct": 7.2892046517543845,
    "mean_l1_activation": 40.65538622034799,
    "conditional_nonzero_activation_magnitude": 1.2704808193858748,
    "high_frequency_validation_latent_fraction": 0.00018310546875,
    "reconstruction_bias_l2": 0.8279189175450292,
    "relative_error_l2": 0.1896990123204887,
    "reconstruction_norm_ratio": 0.9679816290736198,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15638693869113923,
    "relative_error_median": 0.2460409700870514,
    "relative_error_p95": 0.37738597989082334,
    "kl_ci_low": 0.12459788427877357,
    "kl_ci_high": 0.21236372344137627,
    "worst_sequence_relative_nll_pct": 86.52326202392578,
    "worst_sequence_kl": 0.558569610118866,
    "sampled_decoder_nearest_cosine_median": 0.23790360987186432,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.805389404296875,
    "final_training_corpus_dead_feature_fraction": 0.194610595703125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.189483642578125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000152587890625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.212905626744032,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 12288,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "2ca25add1f40b3780f15c8a01a46635984be73a2e5cf06b306c75132092366bc",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0140_seed43 tokens67108864 -->
## Independent conventional replication milestone

trial0140_seed43, 67108864tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.948931835591793,
    "delta_nll": 0.12967211481009144,
    "mse": 0.9096807269379497,
    "nmse": 0.03607182716950774,
    "explained_variance": 0.9455079957842827,
    "reconstruction_cosine": 0.9658580906689167,
    "kl_base_to_patched": 0.15880358839058317,
    "top1_agreement": 0.7269721385091543,
    "topk_set_overlap": 0.8142901491373777,
    "entropy_difference": 0.12982020774143166,
    "absolute_delta_nll": 0.13403507367911516,
    "relative_delta_nll_ci_low": 5.112933639332186,
    "relative_delta_nll_ci_high": 16.772340779149086,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2213740516453981,
    "reconstruction_forward_seconds": 1.2521102353930473,
    "reconstruction_inference_overhead_seconds": 0.030736183747649193,
    "relative_delta_nll_pct": 10.317002865136601,
    "mean_l0": 32.0,
    "activation_density": 0.0009765625,
    "validation_dictionary_utilization": 0.589202880859375,
    "validation_unobserved_feature_fraction": 0.410797119140625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8165372014045715,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9579373548976893,
    "token_weighted_kl": 0.15672609831759143,
    "relative_of_sequence_aggregate_nll_pct": 7.12774016109611,
    "mean_l1_activation": 40.45015779902182,
    "conditional_nonzero_activation_magnitude": 1.2640674312194318,
    "high_frequency_validation_latent_fraction": 0.00018310546875,
    "reconstruction_bias_l2": 0.657077062010894,
    "relative_error_l2": 0.18673633271828294,
    "reconstruction_norm_ratio": 0.9683143477886915,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1535937875509262,
    "relative_error_median": 0.2428816854953766,
    "relative_error_p95": 0.3768568396568298,
    "kl_ci_low": 0.11819680311455158,
    "kl_ci_high": 0.20293151086807484,
    "worst_sequence_relative_nll_pct": 82.98100280761719,
    "worst_sequence_kl": 0.46250230073928833,
    "sampled_decoder_nearest_cosine_median": 0.238119974732399,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.7158203125,
    "final_training_corpus_dead_feature_fraction": 0.2841796875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0816650390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.26295811124146,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "9fdfbb4ba6b0b10bb6d2979034570f6c4d208ec47db324a2d6e0ec246dc34529",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7335033672861755,
    "delta_nll": 0.0938094444682065,
    "mse": 0.7415301980217919,
    "nmse": 0.02936243242220371,
    "explained_variance": 0.9547701848205179,
    "reconstruction_cosine": 0.9730187766253948,
    "kl_base_to_patched": 0.14573516224845662,
    "top1_agreement": 0.7585251927375793,
    "topk_set_overlap": 0.8304650257341564,
    "entropy_difference": 0.07710964557963962,
    "absolute_delta_nll": 0.09871084020414855,
    "relative_delta_nll_ci_low": 5.567703887254902,
    "relative_delta_nll_ci_high": 8.235345726259219,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.75271075963974,
    "reconstruction_forward_seconds": 10.053614255040884,
    "reconstruction_inference_overhead_seconds": 0.300903495401144,
    "relative_delta_nll_pct": 6.886645530561509,
    "mean_l0": 31.999970494076685,
    "activation_density": 0.0009765615995506801,
    "validation_dictionary_utilization": 0.6412353515625,
    "validation_unobserved_feature_fraction": 0.3587646484375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.571131519973278,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7305396751560584,
    "token_weighted_kl": 0.14411088693646823,
    "relative_of_sequence_aggregate_nll_pct": 5.721155889878078,
    "mean_l1_activation": 42.66288464025364,
    "conditional_nonzero_activation_magnitude": 1.3332163743135543,
    "high_frequency_validation_latent_fraction": 0.000213623046875,
    "reconstruction_bias_l2": 0.3236310437453425,
    "relative_error_l2": 0.16924561240011826,
    "reconstruction_norm_ratio": 0.9773149185348302,
    "l0_min": 30.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13971504867076875,
    "relative_error_median": 0.21513868868350983,
    "relative_error_p95": 0.3364926755428314,
    "kl_ci_low": 0.13148922332379698,
    "kl_ci_high": 0.16054926730098484,
    "worst_sequence_relative_nll_pct": 83.71652221679688,
    "worst_sequence_kl": 0.8141029477119446,
    "sampled_decoder_nearest_cosine_median": 0.238119974732399,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.7158203125,
    "final_training_corpus_dead_feature_fraction": 0.2841796875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0816650390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.26295811124146,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "9fdfbb4ba6b0b10bb6d2979034570f6c4d208ec47db324a2d6e0ec246dc34529",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.999970494076685,
      -2.9505923315298332e-05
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


<!-- independentreplication trial0140_seed43 tokens100663296 -->
## Independent conventional replication milestone

trial0140_seed43, 100663296tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.941923938691616,
    "delta_nll": 0.12266418763465481,
    "mse": 0.8976265555247664,
    "nmse": 0.035648870340082794,
    "explained_variance": 0.9461322128772736,
    "reconstruction_cosine": 0.9661688469350338,
    "kl_base_to_patched": 0.15197380658355542,
    "top1_agreement": 0.7344062328338623,
    "topk_set_overlap": 0.8173469062894583,
    "entropy_difference": 0.12500695184553479,
    "absolute_delta_nll": 0.13019803851784673,
    "relative_delta_nll_ci_low": 4.567678492207778,
    "relative_delta_nll_ci_high": 17.057445967476813,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.225347951054573,
    "reconstruction_forward_seconds": 1.2565180100500584,
    "reconstruction_inference_overhead_seconds": 0.031170058995485306,
    "relative_delta_nll_pct": 9.998546277289279,
    "mean_l0": 31.98200322700757,
    "activation_density": 0.0009760132820742056,
    "validation_dictionary_utilization": 0.651611328125,
    "validation_unobserved_feature_fraction": 0.348388671875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.83124141395092,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9504155410317048,
    "token_weighted_kl": 0.14977426844939962,
    "relative_of_sequence_aggregate_nll_pct": 6.74253420135563,
    "mean_l1_activation": 40.22033798977209,
    "conditional_nonzero_activation_magnitude": 1.2575928313273248,
    "high_frequency_validation_latent_fraction": 0.000213623046875,
    "reconstruction_bias_l2": 0.7166423040850751,
    "relative_error_l2": 0.1857327213510871,
    "reconstruction_norm_ratio": 0.9692348428070545,
    "l0_min": 23.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15077816545963288,
    "relative_error_median": 0.24182042479515076,
    "relative_error_p95": 0.37875500321388245,
    "kl_ci_low": 0.11291404129151487,
    "kl_ci_high": 0.19372980899570388,
    "worst_sequence_relative_nll_pct": 91.47457885742188,
    "worst_sequence_kl": 0.44428834319114685,
    "sampled_decoder_nearest_cosine_median": 0.2498168647289276,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.8216552734375,
    "final_training_corpus_dead_feature_fraction": 0.1783447265625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0894775390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00030517578125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.188115956261754,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 24576,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "3ec63b017ceba7d9a5334e1fe67c6fe473170cf1e16bf54639d879d73f9536e1",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.98200322700757,
      -0.0179967729924293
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


<!-- independentreplication trial0140_seed43 tokens134217728 -->
## Independent conventional replication milestone

trial0140_seed43, 134217728tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9433954786509275,
    "delta_nll": 0.12413575709069846,
    "mse": 0.8783705113455653,
    "nmse": 0.03496925067156553,
    "explained_variance": 0.9472245555371046,
    "reconstruction_cosine": 0.966773746535182,
    "kl_base_to_patched": 0.15672295354306698,
    "top1_agreement": 0.7278042351827025,
    "topk_set_overlap": 0.8165932167321444,
    "entropy_difference": 0.11850558331570937,
    "absolute_delta_nll": 0.1303059810816194,
    "relative_delta_nll_ci_low": 4.5040623034583405,
    "relative_delta_nll_ci_high": 16.300015458298724,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2199811544269323,
    "reconstruction_forward_seconds": 1.2530715893954039,
    "reconstruction_inference_overhead_seconds": 0.03309043496847153,
    "relative_delta_nll_pct": 9.814991929684766,
    "mean_l0": 31.942658557775847,
    "activation_density": 0.0009748125780571242,
    "validation_dictionary_utilization": 0.711029052734375,
    "validation_unobserved_feature_fraction": 0.288970947265625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8184045534580946,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9514952351544799,
    "token_weighted_kl": 0.15448455078754122,
    "relative_of_sequence_aggregate_nll_pct": 6.823420945324242,
    "mean_l1_activation": 40.06902164848889,
    "conditional_nonzero_activation_magnitude": 1.2544047195074448,
    "high_frequency_validation_latent_fraction": 0.000244140625,
    "reconstruction_bias_l2": 0.6317315850754023,
    "relative_error_l2": 0.18365231482312083,
    "reconstruction_norm_ratio": 0.9693251512944698,
    "l0_min": 13.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1475893259048462,
    "relative_error_median": 0.23930025100708008,
    "relative_error_p95": 0.3770887732505798,
    "kl_ci_low": 0.1123676864488516,
    "kl_ci_high": 0.21127595271245805,
    "worst_sequence_relative_nll_pct": 79.60652923583984,
    "worst_sequence_kl": 0.7121827006340027,
    "sampled_decoder_nearest_cosine_median": 0.2589438557624817,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.835693359375,
    "final_training_corpus_dead_feature_fraction": 0.164306640625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.041473388671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000335693359375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.879972442984581,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "8ecac9fa5c7a5c7841f8d2466b4e048e5c9f2ceb0e5d7273f34e8af9c780d1c6",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.942658557775847,
      -0.05734144222415338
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
    "patched_nll": 1.7209694385528564,
    "delta_nll": 0.08127551844791014,
    "mse": 0.7132645178353414,
    "nmse": 0.02826274573089904,
    "explained_variance": 0.9564564505126327,
    "reconstruction_cosine": 0.9739297775086015,
    "kl_base_to_patched": 0.13694196250435198,
    "top1_agreement": 0.7683660311158746,
    "topk_set_overlap": 0.8357157821301371,
    "entropy_difference": 0.06082322901920634,
    "absolute_delta_nll": 0.08878873531011777,
    "relative_delta_nll_ci_low": 4.767962683109727,
    "relative_delta_nll_ci_high": 7.251523458530934,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.771163241937757,
    "reconstruction_forward_seconds": 10.081048579886556,
    "reconstruction_inference_overhead_seconds": 0.30988533794879913,
    "relative_delta_nll_pct": 5.970082581465249,
    "mean_l0": 31.940368528982194,
    "activation_density": 0.0009747426919245054,
    "validation_dictionary_utilization": 0.797332763671875,
    "validation_unobserved_feature_fraction": 0.202667236328125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.639082428067923,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7182376888344804,
    "token_weighted_kl": 0.13541113535525962,
    "relative_of_sequence_aggregate_nll_pct": 4.956749279233699,
    "mean_l1_activation": 42.11439950000138,
    "conditional_nonzero_activation_magnitude": 1.318532047048469,
    "high_frequency_validation_latent_fraction": 0.000274658203125,
    "reconstruction_bias_l2": 0.26837336704922365,
    "relative_error_l2": 0.16583682922646403,
    "reconstruction_norm_ratio": 0.978396738646552,
    "l0_min": 13.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1342886656522751,
    "relative_error_median": 0.21026089787483215,
    "relative_error_p95": 0.33513818681240076,
    "kl_ci_low": 0.12338629648088499,
    "kl_ci_high": 0.15168817386365843,
    "worst_sequence_relative_nll_pct": 79.76207733154297,
    "worst_sequence_kl": 0.8633392453193665,
    "sampled_decoder_nearest_cosine_median": 0.2589438557624817,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.835693359375,
    "final_training_corpus_dead_feature_fraction": 0.164306640625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.041473388671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000335693359375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.879972442984581,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "8ecac9fa5c7a5c7841f8d2466b4e048e5c9f2ceb0e5d7273f34e8af9c780d1c6",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.940368528982194,
      -0.05963147101780564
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


<!-- independentreplication trial0140_seed43 tokens201326592 -->
## Independent conventional replication milestone

trial0140_seed43, 201326592tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9434263743460178,
    "delta_nll": 0.12416664779448183,
    "mse": 0.8827731274068356,
    "nmse": 0.035136906371917576,
    "explained_variance": 0.9469880554825068,
    "reconstruction_cosine": 0.9668964743614197,
    "kl_base_to_patched": 0.15584640912129544,
    "top1_agreement": 0.7332049980759621,
    "topk_set_overlap": 0.8168002497404814,
    "entropy_difference": 0.11613365913035523,
    "absolute_delta_nll": 0.1276081207979587,
    "relative_delta_nll_ci_low": 4.863031108520227,
    "relative_delta_nll_ci_high": 16.68304236643016,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2198860216885805,
    "reconstruction_forward_seconds": 1.2550427708774805,
    "reconstruction_inference_overhead_seconds": 0.035156749188899994,
    "relative_delta_nll_pct": 10.093542785616592,
    "mean_l0": 31.945637333995283,
    "activation_density": 0.0009749034830931178,
    "validation_dictionary_utilization": 0.775177001953125,
    "validation_unobserved_feature_fraction": 0.224822998046875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.819997627288103,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9524010848330255,
    "token_weighted_kl": 0.15451939826105537,
    "relative_of_sequence_aggregate_nll_pct": 6.825119201741058,
    "mean_l1_activation": 39.81011368220181,
    "conditional_nonzero_activation_magnitude": 1.2461831099496476,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.6847725437942903,
    "relative_error_l2": 0.18407931830734015,
    "reconstruction_norm_ratio": 0.9707223773002625,
    "l0_min": 14.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1448852837085724,
    "relative_error_median": 0.23701326549053192,
    "relative_error_p95": 0.377903538942337,
    "kl_ci_low": 0.1146601408625429,
    "kl_ci_high": 0.19977652761008347,
    "worst_sequence_relative_nll_pct": 84.87822723388672,
    "worst_sequence_kl": 0.4663863480091095,
    "sampled_decoder_nearest_cosine_median": 0.2671305239200592,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.887939453125,
    "final_training_corpus_dead_feature_fraction": 0.112060546875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.01983642578125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0003662109375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.878296533599496,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 49152,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "85ddadcb6f8164409105892972bee7a32badc0aa129e1d29209bec9ed3663605",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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
  }
}
```


<!-- independentreplication trial0140_seed43 tokens268435456 -->
## Independent conventional replication milestone

trial0140_seed43, 268435456tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed43/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9392400830984116,
    "delta_nll": 0.1199803524868912,
    "mse": 0.8833887660875916,
    "nmse": 0.03515008365502581,
    "explained_variance": 0.9469344485551119,
    "reconstruction_cosine": 0.966786440461874,
    "kl_base_to_patched": 0.1517058821336832,
    "top1_agreement": 0.734502530656755,
    "topk_set_overlap": 0.8192783277481794,
    "entropy_difference": 0.11156089403812075,
    "absolute_delta_nll": 0.12765495374333113,
    "relative_delta_nll_ci_low": 4.585286306962371,
    "relative_delta_nll_ci_high": 15.467536353500323,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2157431151717901,
    "reconstruction_forward_seconds": 1.2516882624477148,
    "reconstruction_inference_overhead_seconds": 0.03594514727592468,
    "relative_delta_nll_pct": 9.51983324252069,
    "mean_l0": 31.95817301725208,
    "activation_density": 0.0009752860417862573,
    "validation_dictionary_utilization": 0.80841064453125,
    "validation_unobserved_feature_fraction": 0.19158935546875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8077313862740993,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9485603308609614,
    "token_weighted_kl": 0.15064027393808935,
    "relative_of_sequence_aggregate_nll_pct": 6.595009603846343,
    "mean_l1_activation": 39.79021196387846,
    "conditional_nonzero_activation_magnitude": 1.2450715484392174,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.6434637120307771,
    "relative_error_l2": 0.18392839701846242,
    "reconstruction_norm_ratio": 0.9706420954316854,
    "l0_min": 19.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.145979043841362,
    "relative_error_median": 0.23748067021369934,
    "relative_error_p95": 0.38115336894989005,
    "kl_ci_low": 0.11287953492064844,
    "kl_ci_high": 0.19281570100138196,
    "worst_sequence_relative_nll_pct": 76.15150451660156,
    "worst_sequence_kl": 0.4348827302455902,
    "sampled_decoder_nearest_cosine_median": 0.27689889073371887,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9111328125,
    "final_training_corpus_dead_feature_fraction": 0.0888671875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.007843017578125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00042724609375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.839122112840414,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "7f43a18790e3bca89b56eb4a943f3e082724c10c34fc4bff00c0e5e38b742e13",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.95817301725208,
      -0.04182698274792074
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
    "patched_nll": 1.7165942541323602,
    "delta_nll": 0.07690033810308705,
    "mse": 0.7090898338938132,
    "nmse": 0.028090342166251503,
    "explained_variance": 0.9567531128413975,
    "reconstruction_cosine": 0.9741710759699345,
    "kl_base_to_patched": 0.13302630324506026,
    "top1_agreement": 0.7722514655906707,
    "topk_set_overlap": 0.8389426246285439,
    "entropy_difference": 0.05408448335356297,
    "absolute_delta_nll": 0.08393185654836088,
    "relative_delta_nll_ci_low": 4.476962564441419,
    "relative_delta_nll_ci_high": 6.966840622137533,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.74782988242805,
    "reconstruction_forward_seconds": 10.044903727248311,
    "reconstruction_inference_overhead_seconds": 0.297073844820261,
    "relative_delta_nll_pct": 5.667227161611663,
    "mean_l0": 31.954944455099362,
    "activation_density": 0.0009751875138885303,
    "validation_dictionary_utilization": 0.904144287109375,
    "validation_unobserved_feature_fraction": 0.095855712890625,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.541807163506746,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7134211510716624,
    "token_weighted_kl": 0.1312547956277581,
    "relative_of_sequence_aggregate_nll_pct": 4.689919942241769,
    "mean_l1_activation": 41.66097251811387,
    "conditional_nonzero_activation_magnitude": 1.30374104003381,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.2611341727858122,
    "relative_error_l2": 0.16511905699735507,
    "reconstruction_norm_ratio": 0.9794643756467849,
    "l0_min": 18.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13031331151723863,
    "relative_error_median": 0.2077563852071762,
    "relative_error_p95": 0.33766446411609646,
    "kl_ci_low": 0.11970381208784601,
    "kl_ci_high": 0.1477351267569702,
    "worst_sequence_relative_nll_pct": 73.01911926269531,
    "worst_sequence_kl": 0.9400284886360168,
    "sampled_decoder_nearest_cosine_median": 0.27689889073371887,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9111328125,
    "final_training_corpus_dead_feature_fraction": 0.0888671875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.007843017578125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00042724609375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.839122112840414,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "7f43a18790e3bca89b56eb4a943f3e082724c10c34fc4bff00c0e5e38b742e13",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.954944455099362,
      -0.04505554490063801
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


<!-- independentreplication trial0140_seed44 tokens33554432 -->
## Independent conventional replication milestone

trial0140_seed44, 33554432tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_33554432`.

```json
{
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7536538306158036,
    "delta_nll": 0.11395991761742152,
    "mse": 0.8147835076088086,
    "nmse": 0.032198088003497105,
    "explained_variance": 0.9503837716765702,
    "reconstruction_cosine": 0.9707816659938544,
    "kl_base_to_patched": 0.1619172414411878,
    "top1_agreement": 0.7440387479728088,
    "topk_set_overlap": 0.8205921037588269,
    "entropy_difference": 0.10512874059794797,
    "absolute_delta_nll": 0.11779928715782262,
    "relative_delta_nll_ci_low": 6.9427161184277795,
    "relative_delta_nll_ci_high": 9.670642849593786,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.777989404276013,
    "reconstruction_forward_seconds": 10.084268275648355,
    "reconstruction_inference_overhead_seconds": 0.3062788713723421,
    "relative_delta_nll_pct": 8.324097078409977,
    "mean_l0": 32.0,
    "activation_density": 0.0009765625,
    "validation_dictionary_utilization": 0.6181640625,
    "validation_unobserved_feature_fraction": 0.3818359375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.654502173885703,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7503174770533148,
    "token_weighted_kl": 0.15974995021832394,
    "relative_of_sequence_aggregate_nll_pct": 6.950072034563709,
    "mean_l1_activation": 43.38564746743514,
    "conditional_nonzero_activation_magnitude": 1.3558014833573482,
    "high_frequency_validation_latent_fraction": 0.00018310546875,
    "reconstruction_bias_l2": 0.46236476623038636,
    "relative_error_l2": 0.17769672762369737,
    "reconstruction_norm_ratio": 0.9762675433885306,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1491941347718239,
    "relative_error_median": 0.22405987977981567,
    "relative_error_p95": 0.34518230259418486,
    "kl_ci_low": 0.14745792392159274,
    "kl_ci_high": 0.17740231230827702,
    "worst_sequence_relative_nll_pct": 76.45928192138672,
    "worst_sequence_kl": 0.8153935670852661,
    "sampled_decoder_nearest_cosine_median": 0.235712468624115,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.872528076171875,
    "final_training_corpus_dead_feature_fraction": 0.127471923828125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.26611328125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00018310546875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.895517818629742,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 33554432,
    "optimizer_steps": 8192,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "4712ee5d833e70194909aea9c4a37ae676728ef3b0ca74547e9c9b90eec8086b",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0140_seed44 tokens50331648 -->
## Independent conventional replication milestone

trial0140_seed44, 50331648tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9452084563672543,
    "delta_nll": 0.125948725908529,
    "mse": 0.9195635719224811,
    "nmse": 0.03644435160094872,
    "explained_variance": 0.9449702650308609,
    "reconstruction_cosine": 0.9654730893671513,
    "kl_base_to_patched": 0.16319903990370221,
    "top1_agreement": 0.72452496830374,
    "topk_set_overlap": 0.8119065873324871,
    "entropy_difference": 0.13428943293911288,
    "absolute_delta_nll": 0.1286404854763532,
    "relative_delta_nll_ci_low": 4.912195292662363,
    "relative_delta_nll_ci_high": 17.68254435805138,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2200454138219357,
    "reconstruction_forward_seconds": 1.2586610428988934,
    "reconstruction_inference_overhead_seconds": 0.0386156290769577,
    "relative_delta_nll_pct": 10.41162992361933,
    "mean_l0": 32.0,
    "activation_density": 0.0009765625,
    "validation_dictionary_utilization": 0.5694580078125,
    "validation_unobserved_feature_fraction": 0.4305419921875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8254495970904827,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9527384451546206,
    "token_weighted_kl": 0.1605054275756333,
    "relative_of_sequence_aggregate_nll_pct": 6.923075639329244,
    "mean_l1_activation": 40.63238118590589,
    "conditional_nonzero_activation_magnitude": 1.2697619120595591,
    "high_frequency_validation_latent_fraction": 0.00018310546875,
    "reconstruction_bias_l2": 0.6667621802915085,
    "relative_error_l2": 0.18794734543189406,
    "reconstruction_norm_ratio": 0.9688414167612791,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15583784282207488,
    "relative_error_median": 0.2451068013906479,
    "relative_error_p95": 0.37592675685882565,
    "kl_ci_low": 0.1226439284531807,
    "kl_ci_high": 0.20658743659660103,
    "worst_sequence_relative_nll_pct": 95.51890563964844,
    "worst_sequence_kl": 0.4919992983341217,
    "sampled_decoder_nearest_cosine_median": 0.23703168332576752,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.729888916015625,
    "final_training_corpus_dead_feature_fraction": 0.270111083984375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.124359130859375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00018310546875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.911917520686984,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 12288,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "a66f5a8a25fded96c8b04a8cca49e37e460a72b9a0b9046dcbe8ee4a3e41d192",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0140_seed44 tokens67108864 -->
## Independent conventional replication milestone

trial0140_seed44, 67108864tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9477982632815838,
    "delta_nll": 0.12853855781941093,
    "mse": 0.904720894061029,
    "nmse": 0.035917872679419816,
    "explained_variance": 0.9458135403692722,
    "reconstruction_cosine": 0.9658319000154734,
    "kl_base_to_patched": 0.15726335151703097,
    "top1_agreement": 0.7270518289878964,
    "topk_set_overlap": 0.8135788645595312,
    "entropy_difference": 0.1294332902180031,
    "absolute_delta_nll": 0.12883683092877618,
    "relative_delta_nll_ci_low": 5.289654439856531,
    "relative_delta_nll_ci_high": 17.07045132969506,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.223419975489378,
    "reconstruction_forward_seconds": 1.2616734467446804,
    "reconstruction_inference_overhead_seconds": 0.03825347125530243,
    "relative_delta_nll_pct": 10.335663781268522,
    "mean_l0": 31.99987588432419,
    "activation_density": 0.0009765587122901669,
    "validation_dictionary_utilization": 0.586822509765625,
    "validation_unobserved_feature_fraction": 0.413177490234375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8360773008316755,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9563508452619884,
    "token_weighted_kl": 0.15519397128389567,
    "relative_of_sequence_aggregate_nll_pct": 7.065430624310777,
    "mean_l1_activation": 40.44967969913584,
    "conditional_nonzero_activation_magnitude": 1.2640573933897965,
    "high_frequency_validation_latent_fraction": 0.000244140625,
    "reconstruction_bias_l2": 0.8064835096914551,
    "relative_error_l2": 0.1865397528745234,
    "reconstruction_norm_ratio": 0.9702647235244513,
    "l0_min": 31.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15445023775100708,
    "relative_error_median": 0.24403126537799835,
    "relative_error_p95": 0.3748041033744812,
    "kl_ci_low": 0.1173786084909807,
    "kl_ci_high": 0.20053184217322265,
    "worst_sequence_relative_nll_pct": 86.77127075195312,
    "worst_sequence_kl": 0.4473530650138855,
    "sampled_decoder_nearest_cosine_median": 0.24291519820690155,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.729583740234375,
    "final_training_corpus_dead_feature_fraction": 0.270416259765625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.09112548828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000213623046875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.90847671404481,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "1ad3daeef0abdac3091de49a5c724fc227e578d88ea51705867a58152f6fad5b",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.99987588432419,
      -0.00012411567580983274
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
    "patched_nll": 1.7282613036222756,
    "delta_nll": 0.08856738481699722,
    "mse": 0.7414141219342127,
    "nmse": 0.029344950318773044,
    "explained_variance": 0.9548390975687653,
    "reconstruction_cosine": 0.9730025844182819,
    "kl_base_to_patched": 0.142124707079347,
    "top1_agreement": 0.7601190832210705,
    "topk_set_overlap": 0.8312815153039992,
    "entropy_difference": 0.0727222411621824,
    "absolute_delta_nll": 0.09497056466079812,
    "relative_delta_nll_ci_low": 5.259561398328879,
    "relative_delta_nll_ci_high": 7.8197571852366305,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.782419929280877,
    "reconstruction_forward_seconds": 10.087126459926367,
    "reconstruction_inference_overhead_seconds": 0.3047065306454897,
    "relative_delta_nll_pct": 6.527901766774448,
    "mean_l0": 31.999911482230058,
    "activation_density": 0.0009765597986520403,
    "validation_dictionary_utilization": 0.649169921875,
    "validation_unobserved_feature_fraction": 0.350830078125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.669805146753788,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7253253907393937,
    "token_weighted_kl": 0.14027011845293533,
    "relative_of_sequence_aggregate_nll_pct": 5.401458195455119,
    "mean_l1_activation": 42.70561814246612,
    "conditional_nonzero_activation_magnitude": 1.33455425856978,
    "high_frequency_validation_latent_fraction": 0.000213623046875,
    "reconstruction_bias_l2": 0.4559419369320079,
    "relative_error_l2": 0.16922002579667605,
    "reconstruction_norm_ratio": 0.9784890511073172,
    "l0_min": 28.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14042830169200898,
    "relative_error_median": 0.2152637243270874,
    "relative_error_p95": 0.3363296508789062,
    "kl_ci_low": 0.12886512490167662,
    "kl_ci_high": 0.15632819477882548,
    "worst_sequence_relative_nll_pct": 71.7173843383789,
    "worst_sequence_kl": 0.8109844326972961,
    "sampled_decoder_nearest_cosine_median": 0.24291519820690155,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.729583740234375,
    "final_training_corpus_dead_feature_fraction": 0.270416259765625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.09112548828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000213623046875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.90847671404481,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 16384,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "1ad3daeef0abdac3091de49a5c724fc227e578d88ea51705867a58152f6fad5b",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.999911482230058,
      -8.851776994234228e-05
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


<!-- independentreplication trial0140_seed44 tokens100663296 -->
## Independent conventional replication milestone

trial0140_seed44, 100663296tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.946652639657259,
    "delta_nll": 0.12739292525930068,
    "mse": 0.9103700295090675,
    "nmse": 0.03618279879447073,
    "explained_variance": 0.9453024417161942,
    "reconstruction_cosine": 0.9660176374018192,
    "kl_base_to_patched": 0.16103260219097137,
    "top1_agreement": 0.71980613283813,
    "topk_set_overlap": 0.8131480328738689,
    "entropy_difference": 0.11136000312399119,
    "absolute_delta_nll": 0.13171093087748886,
    "relative_delta_nll_ci_low": 5.070576243129471,
    "relative_delta_nll_ci_high": 16.310970748384715,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2231720853596926,
    "reconstruction_forward_seconds": 1.2553263641893864,
    "reconstruction_inference_overhead_seconds": 0.032154278829693794,
    "relative_delta_nll_pct": 10.15058442010195,
    "mean_l0": 31.978155641057466,
    "activation_density": 0.0009758958630693807,
    "validation_dictionary_utilization": 0.667999267578125,
    "validation_unobserved_feature_fraction": 0.332000732421875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.823719145730138,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9549924554075573,
    "token_weighted_kl": 0.15811225039260485,
    "relative_of_sequence_aggregate_nll_pct": 7.002458657971168,
    "mean_l1_activation": 40.10883726641042,
    "conditional_nonzero_activation_magnitude": 1.2542573660787926,
    "high_frequency_validation_latent_fraction": 0.000274658203125,
    "reconstruction_bias_l2": 0.6222544303857035,
    "relative_error_l2": 0.1869802512228489,
    "reconstruction_norm_ratio": 0.9697572197765112,
    "l0_min": 24.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.150065678358078,
    "relative_error_median": 0.24185170233249664,
    "relative_error_p95": 0.37945549488067626,
    "kl_ci_low": 0.11861063820688286,
    "kl_ci_high": 0.20608427282859337,
    "worst_sequence_relative_nll_pct": 79.29652404785156,
    "worst_sequence_kl": 0.5384121537208557,
    "sampled_decoder_nearest_cosine_median": 0.2495288848876953,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.82464599609375,
    "final_training_corpus_dead_feature_fraction": 0.17535400390625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.07208251953125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0003662109375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.92450594715774,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 24576,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "939890bf30943ed6f9d30e033b42e9cedbbec03306c06c2d473350729850b50f",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.978155641057466,
      -0.021844358942534114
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


<!-- independentreplication trial0140_seed44 tokens134217728 -->
## Independent conventional replication milestone

trial0140_seed44, 134217728tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9353378266096115,
    "delta_nll": 0.11607812189078004,
    "mse": 0.875920464284718,
    "nmse": 0.03482370392885059,
    "explained_variance": 0.9473696760833263,
    "reconstruction_cosine": 0.9669493343681097,
    "kl_base_to_patched": 0.1544043401372619,
    "top1_agreement": 0.7333411565050483,
    "topk_set_overlap": 0.8185081202536821,
    "entropy_difference": 0.10177583344193408,
    "absolute_delta_nll": 0.12121570737264165,
    "relative_delta_nll_ci_low": 4.389896206672711,
    "relative_delta_nll_ci_high": 16.503800302685704,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2207117304205894,
    "reconstruction_forward_seconds": 1.2592248301953077,
    "reconstruction_inference_overhead_seconds": 0.038513099774718285,
    "relative_delta_nll_pct": 9.522490183755508,
    "mean_l0": 31.979520913491374,
    "activation_density": 0.0009759375278775444,
    "validation_dictionary_utilization": 0.7261962890625,
    "validation_unobserved_feature_fraction": 0.2738037109375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8279997631907463,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9439984368851837,
    "token_weighted_kl": 0.15164871666239674,
    "relative_of_sequence_aggregate_nll_pct": 6.3805126617061445,
    "mean_l1_activation": 39.962712148112665,
    "conditional_nonzero_activation_magnitude": 1.249634485026115,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.6273051074604135,
    "relative_error_l2": 0.1832603793591261,
    "reconstruction_norm_ratio": 0.9700526613742113,
    "l0_min": 23.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.146607506275177,
    "relative_error_median": 0.2387027144432068,
    "relative_error_p95": 0.3741784393787384,
    "kl_ci_low": 0.11448861101089278,
    "kl_ci_high": 0.19932659762707772,
    "worst_sequence_relative_nll_pct": 90.71637725830078,
    "worst_sequence_kl": 0.5085537433624268,
    "sampled_decoder_nearest_cosine_median": 0.2551814615726471,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.85260009765625,
    "final_training_corpus_dead_feature_fraction": 0.14739990234375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.04254150390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00042724609375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.892700266093016,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "8eb1b4cf6d768deb38f348389808d23b576d2247cf4adb1bf08696c5bce8216a",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.979520913491374,
      -0.020479086508625954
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
    "patched_nll": 1.7181512436363846,
    "delta_nll": 0.07845732053294796,
    "mse": 0.7062978897010908,
    "nmse": 0.02796417712670518,
    "explained_variance": 0.9569889588747174,
    "reconstruction_cosine": 0.9741885778494179,
    "kl_base_to_patched": 0.13326427214087744,
    "top1_agreement": 0.7695116181857884,
    "topk_set_overlap": 0.8369273291900754,
    "entropy_difference": 0.05952117743265717,
    "absolute_delta_nll": 0.08709244470003341,
    "relative_delta_nll_ci_low": 4.537738934246318,
    "relative_delta_nll_ci_high": 6.970539202134841,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.785091685131192,
    "reconstruction_forward_seconds": 10.084068240597844,
    "reconstruction_inference_overhead_seconds": 0.2989765554666519,
    "relative_delta_nll_pct": 5.738111169295735,
    "mean_l0": 31.97527403626278,
    "activation_density": 0.0009758079234699334,
    "validation_dictionary_utilization": 0.81427001953125,
    "validation_unobserved_feature_fraction": 0.18572998046875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.662482554093003,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7152446788962628,
    "token_weighted_kl": 0.1315240779985013,
    "relative_of_sequence_aggregate_nll_pct": 4.784876048575477,
    "mean_l1_activation": 42.0470190430768,
    "conditional_nonzero_activation_magnitude": 1.3149854163999275,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.27019145605663447,
    "relative_error_l2": 0.16491735118324868,
    "reconstruction_norm_ratio": 0.9785385362338275,
    "l0_min": 21.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13303857147693635,
    "relative_error_median": 0.20947511494159698,
    "relative_error_p95": 0.33344296813011165,
    "kl_ci_low": 0.11998371223598951,
    "kl_ci_high": 0.14765503917233216,
    "worst_sequence_relative_nll_pct": 78.6128158569336,
    "worst_sequence_kl": 0.8317698240280151,
    "sampled_decoder_nearest_cosine_median": 0.2551814615726471,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.85260009765625,
    "final_training_corpus_dead_feature_fraction": 0.14739990234375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.04254150390625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00042724609375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.892700266093016,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 32768,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "8eb1b4cf6d768deb38f348389808d23b576d2247cf4adb1bf08696c5bce8216a",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.975274036262778,
      -0.02472596373722169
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


<!-- independentreplication trial0140_seed44 tokens201326592 -->
## Independent conventional replication milestone

trial0140_seed44, 201326592tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9469894543290138,
    "delta_nll": 0.1277297419092065,
    "mse": 0.8944165725260973,
    "nmse": 0.03562435548519716,
    "explained_variance": 0.9460507966578007,
    "reconstruction_cosine": 0.9668390229344368,
    "kl_base_to_patched": 0.16478315796121024,
    "top1_agreement": 0.7230451805517077,
    "topk_set_overlap": 0.8132351562380791,
    "entropy_difference": 0.11195191373190028,
    "absolute_delta_nll": 0.1336656237635907,
    "relative_delta_nll_ci_low": 5.188626706288778,
    "relative_delta_nll_ci_high": 16.67097677848069,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.223544366657734,
    "reconstruction_forward_seconds": 1.260435400530696,
    "reconstruction_inference_overhead_seconds": 0.036891033872962,
    "relative_delta_nll_pct": 10.150360641768202,
    "mean_l0": 31.94625791237433,
    "activation_density": 0.0009749224216422831,
    "validation_dictionary_utilization": 0.785400390625,
    "validation_unobserved_feature_fraction": 0.214599609375,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8337137065827847,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.957300656735786,
    "token_weighted_kl": 0.16354009059481012,
    "relative_of_sequence_aggregate_nll_pct": 7.02097248897298,
    "mean_l1_activation": 39.697279987995685,
    "conditional_nonzero_activation_magnitude": 1.2426269172709272,
    "high_frequency_validation_latent_fraction": 0.000335693359375,
    "reconstruction_bias_l2": 0.7117008799517135,
    "relative_error_l2": 0.18520728358998895,
    "reconstruction_norm_ratio": 0.971464492380619,
    "l0_min": 13.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14564342498779298,
    "relative_error_median": 0.23777592182159424,
    "relative_error_p95": 0.3782091498374939,
    "kl_ci_low": 0.12486281966921524,
    "kl_ci_high": 0.2053375960451376,
    "worst_sequence_relative_nll_pct": 82.47802734375,
    "worst_sequence_kl": 0.44102635979652405,
    "sampled_decoder_nearest_cosine_median": 0.2619086503982544,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.89361572265625,
    "final_training_corpus_dead_feature_fraction": 0.10638427734375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.015960693359375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00048828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 9.921189365908504,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 49152,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "cadcf48e34e2c3baa2994fe769d5869fb193116b9dece95791f8e0cf8e7ec6fa",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.946257912374332,
      -0.05374208762566823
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


<!-- independentreplication trial0140_seed44 tokens268435456 -->
## Independent conventional replication milestone

trial0140_seed44, 268435456tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0140_seed44/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9338677693158388,
    "delta_nll": 0.11460803702539124,
    "mse": 0.8758382722735405,
    "nmse": 0.034862049331422895,
    "explained_variance": 0.9473926927894354,
    "reconstruction_cosine": 0.9669033065438271,
    "kl_base_to_patched": 0.14580695220502093,
    "top1_agreement": 0.7439462319016457,
    "topk_set_overlap": 0.8246271051466465,
    "entropy_difference": 0.09609145120884932,
    "absolute_delta_nll": 0.12014546847240126,
    "relative_delta_nll_ci_low": 4.385390584194101,
    "relative_delta_nll_ci_high": 15.136779929086321,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2249195147305727,
    "reconstruction_forward_seconds": 1.2593227624893188,
    "reconstruction_inference_overhead_seconds": 0.03440324775874615,
    "relative_delta_nll_pct": 9.120924740331247,
    "mean_l0": 31.9332257664143,
    "activation_density": 0.0009745247121098114,
    "validation_dictionary_utilization": 0.81378173828125,
    "validation_unobserved_feature_fraction": 0.18621826171875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8353609070181847,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9434302908634153,
    "token_weighted_kl": 0.14404866328969018,
    "relative_of_sequence_aggregate_nll_pct": 6.299707416025817,
    "mean_l1_activation": 39.69924511246044,
    "conditional_nonzero_activation_magnitude": 1.24319557951499,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.6614715634985872,
    "relative_error_l2": 0.18302333168685436,
    "reconstruction_norm_ratio": 0.9707558415830135,
    "l0_min": 11.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14412869215011598,
    "relative_error_median": 0.236299067735672,
    "relative_error_p95": 0.3786569237709045,
    "kl_ci_low": 0.1098217072270927,
    "kl_ci_high": 0.18484513652510942,
    "worst_sequence_relative_nll_pct": 78.05690002441406,
    "worst_sequence_kl": 0.4188050329685211,
    "sampled_decoder_nearest_cosine_median": 0.27158859372138977,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.917144775390625,
    "final_training_corpus_dead_feature_fraction": 0.082855224609375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0067138671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000518798828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.19126895442605,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "7ec45a1776e17f6094beaff71be6a16a8754880647ffba82c784a243b9311212",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.9332257664143,
      -0.06677423358570067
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
    "patched_nll": 1.7149937930516899,
    "delta_nll": 0.07529987396645765,
    "mse": 0.7051387921674177,
    "nmse": 0.027956647070823237,
    "explained_variance": 0.9570300604682416,
    "reconstruction_cosine": 0.9742576361168176,
    "kl_base_to_patched": 0.13396726627615863,
    "top1_agreement": 0.7721955990418792,
    "topk_set_overlap": 0.838550605578348,
    "entropy_difference": 0.04556156685018209,
    "absolute_delta_nll": 0.08210310863631776,
    "relative_delta_nll_ci_low": 4.360769421925579,
    "relative_delta_nll_ci_high": 6.817478333622964,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.779333557933569,
    "reconstruction_forward_seconds": 10.079906834289432,
    "reconstruction_inference_overhead_seconds": 0.3005732763558626,
    "relative_delta_nll_pct": 5.558452970424696,
    "mean_l0": 31.93122169275482,
    "activation_density": 0.00097446355263534,
    "validation_dictionary_utilization": 0.9100341796875,
    "validation_unobserved_feature_fraction": 0.0899658203125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.65391289256513,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7118842379653567,
    "token_weighted_kl": 0.1322282377093577,
    "relative_of_sequence_aggregate_nll_pct": 4.592312635213504,
    "mean_l1_activation": 41.56883326346807,
    "conditional_nonzero_activation_magnitude": 1.3018240787479805,
    "high_frequency_validation_latent_fraction": 0.00042724609375,
    "reconstruction_bias_l2": 0.29631120025669366,
    "relative_error_l2": 0.16466960348770954,
    "reconstruction_norm_ratio": 0.9789737283717841,
    "l0_min": 11.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13017084747552873,
    "relative_error_median": 0.20791000127792358,
    "relative_error_p95": 0.33641988039016724,
    "kl_ci_low": 0.12075102885710294,
    "kl_ci_high": 0.14789248596989638,
    "worst_sequence_relative_nll_pct": 70.25691223144531,
    "worst_sequence_kl": 0.8817422389984131,
    "sampled_decoder_nearest_cosine_median": 0.27158859372138977,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.917144775390625,
    "final_training_corpus_dead_feature_fraction": 0.082855224609375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0067138671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000518798828125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 10.19126895442605,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 65536,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 140,
    "checkpoint_sha256": "7ec45a1776e17f6094beaff71be6a16a8754880647ffba82c784a243b9311212",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.931221692754821,
      -0.06877830724517864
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


<!-- independentreplication trial0040_seed43 tokens33554432 -->
## Independent conventional replication milestone

trial0040_seed43, 33554432tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_33554432`.

```json
{
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7775568061042577,
    "delta_nll": 0.1378628787675733,
    "mse": 0.8885919447056949,
    "nmse": 0.03506559454399394,
    "explained_variance": 0.9458466339856386,
    "reconstruction_cosine": 0.9678432459477335,
    "kl_base_to_patched": 0.17832071698830987,
    "top1_agreement": 0.7309612077660859,
    "topk_set_overlap": 0.8122602479998022,
    "entropy_difference": 0.15415480559602202,
    "absolute_delta_nll": 0.13999915628539372,
    "relative_delta_nll_ci_low": 8.558809414670698,
    "relative_delta_nll_ci_high": 11.658150766730296,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.793372197076678,
    "reconstruction_forward_seconds": 10.010563604533672,
    "reconstruction_inference_overhead_seconds": 0.21719140745699406,
    "relative_delta_nll_pct": 10.049742336060348,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.8580322265625,
    "validation_unobserved_feature_fraction": 0.1419677734375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.51787754148245,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.774249879551622,
    "token_weighted_kl": 0.1762249477897754,
    "relative_of_sequence_aggregate_nll_pct": 8.40784260803708,
    "mean_l1_activation": 44.39538141822987,
    "conditional_nonzero_activation_magnitude": 1.3873556693196833,
    "high_frequency_validation_latent_fraction": 0.000244140625,
    "reconstruction_bias_l2": 0.2705871952016784,
    "relative_error_l2": 0.18561058363411576,
    "reconstruction_norm_ratio": 0.9725499462801963,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1596834972500801,
    "relative_error_median": 0.2354036271572113,
    "relative_error_p95": 0.35777906775474544,
    "kl_ci_low": 0.1622033749651564,
    "kl_ci_high": 0.19494131736050804,
    "worst_sequence_relative_nll_pct": 84.99688720703125,
    "worst_sequence_kl": 0.8555307984352112,
    "sampled_decoder_nearest_cosine_median": 0.23010703921318054,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.98931884765625,
    "final_training_corpus_dead_feature_fraction": 0.01068115234375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.1357421875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.840991031378508,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 33554432,
    "optimizer_steps": 4096,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "c59364e2ee9bc40ad25526689938f48799d92bf5689dd5dfbde6ab7f0ecafcec",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0040_seed43 tokens50331648 -->
## Independent conventional replication milestone

trial0040_seed43, 50331648tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9708231166005135,
    "delta_nll": 0.15156340739304142,
    "mse": 0.9655499905347824,
    "nmse": 0.03827827889472246,
    "explained_variance": 0.9420571122318506,
    "reconstruction_cosine": 0.9633426666259766,
    "kl_base_to_patched": 0.1785904536372982,
    "top1_agreement": 0.710754020139575,
    "topk_set_overlap": 0.8024559859186411,
    "entropy_difference": 0.16807979463919764,
    "absolute_delta_nll": 0.1561269072644791,
    "relative_delta_nll_ci_low": 6.122978622489609,
    "relative_delta_nll_ci_high": 19.31823710395546,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2228674869984388,
    "reconstruction_forward_seconds": 1.2487961761653423,
    "reconstruction_inference_overhead_seconds": 0.025928689166903496,
    "relative_delta_nll_pct": 12.01135956926737,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.8057861328125,
    "validation_unobserved_feature_fraction": 0.1942138671875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.810546798631549,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9787114400107289,
    "token_weighted_kl": 0.17620826330726239,
    "relative_of_sequence_aggregate_nll_pct": 8.331047234677587,
    "mean_l1_activation": 41.560728988088776,
    "conditional_nonzero_activation_magnitude": 1.2987727808777743,
    "high_frequency_validation_latent_fraction": 0.00030517578125,
    "reconstruction_bias_l2": 0.7170810808666015,
    "relative_error_l2": 0.19293335685506463,
    "reconstruction_norm_ratio": 0.9649473186582327,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16481752097606658,
    "relative_error_median": 0.25285452604293823,
    "relative_error_p95": 0.3829972088336944,
    "kl_ci_low": 0.13178409348474815,
    "kl_ci_high": 0.22878483171516564,
    "worst_sequence_relative_nll_pct": 95.17001342773438,
    "worst_sequence_kl": 0.598139762878418,
    "sampled_decoder_nearest_cosine_median": 0.23561584949493408,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.93768310546875,
    "final_training_corpus_dead_feature_fraction": 0.06231689453125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.07928466796875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000244140625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.388072052970529,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 6144,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "e986eb13624f9f0adc158194f8d94bf4ff13147a64053b9a2caa489fd6407c75",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0040_seed43 tokens67108864 -->
## Independent conventional replication milestone

trial0040_seed43, 67108864tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9645889587700367,
    "delta_nll": 0.14532923464139458,
    "mse": 0.9549979828298092,
    "nmse": 0.0378539509838447,
    "explained_variance": 0.942747974768281,
    "reconstruction_cosine": 0.9640070740133524,
    "kl_base_to_patched": 0.17424244064022787,
    "top1_agreement": 0.7173511851578951,
    "topk_set_overlap": 0.804837578907609,
    "entropy_difference": 0.1662898643130859,
    "absolute_delta_nll": 0.14622201111342292,
    "relative_delta_nll_ci_low": 5.824167008537188,
    "relative_delta_nll_ci_high": 18.946621568882254,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2216796539723873,
    "reconstruction_forward_seconds": 1.246102686971426,
    "reconstruction_inference_overhead_seconds": 0.024423032999038696,
    "relative_delta_nll_pct": 11.616574380226666,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.85174560546875,
    "validation_unobserved_feature_fraction": 0.14825439453125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8039761129766703,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.973036911967849,
    "token_weighted_kl": 0.1720803011205536,
    "relative_of_sequence_aggregate_nll_pct": 7.988371709556523,
    "mean_l1_activation": 41.37662932126179,
    "conditional_nonzero_activation_magnitude": 1.2930196662894309,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.6862536211553956,
    "relative_error_l2": 0.1918115853331983,
    "reconstruction_norm_ratio": 0.9668408315628767,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1618823826313019,
    "relative_error_median": 0.2507852017879486,
    "relative_error_p95": 0.380882328748703,
    "kl_ci_low": 0.13045948497310747,
    "kl_ci_high": 0.22192610699858048,
    "worst_sequence_relative_nll_pct": 95.03350830078125,
    "worst_sequence_kl": 0.5759729743003845,
    "sampled_decoder_nearest_cosine_median": 0.23582473397254944,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9361572265625,
    "final_training_corpus_dead_feature_fraction": 0.0638427734375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.05621337890625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00042724609375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.374193776398897,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 8192,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "dd366d28a0432be5047eb66c558d4a06285916e3cde5c2c3ee11ccab69faffa2",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7462481972761452,
    "delta_nll": 0.10655427823701302,
    "mse": 0.7851865743286908,
    "nmse": 0.031061991434398806,
    "explained_variance": 0.9521038110833615,
    "reconstruction_cosine": 0.9712594139855355,
    "kl_base_to_patched": 0.15401525552442763,
    "top1_agreement": 0.7530108750797808,
    "topk_set_overlap": 0.8252187964972109,
    "entropy_difference": 0.10508123137907432,
    "absolute_delta_nll": 0.1101492094611558,
    "relative_delta_nll_ci_low": 6.442282812566736,
    "relative_delta_nll_ci_high": 9.166104283662936,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.776547184213996,
    "reconstruction_forward_seconds": 9.981913957744837,
    "reconstruction_inference_overhead_seconds": 0.20536677353084087,
    "relative_delta_nll_pct": 7.782570053714153,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.8853759765625,
    "validation_unobserved_feature_fraction": 0.1146240234375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.450540706515312,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7437193401832423,
    "token_weighted_kl": 0.15235141362542762,
    "relative_of_sequence_aggregate_nll_pct": 6.498424733762099,
    "mean_l1_activation": 43.73913631667416,
    "conditional_nonzero_activation_magnitude": 1.3668480098960676,
    "high_frequency_validation_latent_fraction": 0.00042724609375,
    "reconstruction_bias_l2": 0.326933104938987,
    "relative_error_l2": 0.17428611364448443,
    "reconstruction_norm_ratio": 0.9752655583433807,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14784982949495315,
    "relative_error_median": 0.2229357659816742,
    "relative_error_p95": 0.34260815083980545,
    "kl_ci_low": 0.13961575816565527,
    "kl_ci_high": 0.16952211975685713,
    "worst_sequence_relative_nll_pct": 80.734375,
    "worst_sequence_kl": 0.8474134206771851,
    "sampled_decoder_nearest_cosine_median": 0.23582473397254944,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9361572265625,
    "final_training_corpus_dead_feature_fraction": 0.0638427734375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.05621337890625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00042724609375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.374193776398897,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 8192,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "dd366d28a0432be5047eb66c558d4a06285916e3cde5c2c3ee11ccab69faffa2",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0040_seed43 tokens100663296 -->
## Independent conventional replication milestone

trial0040_seed43, 100663296tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.971805151551962,
    "delta_nll": 0.15254545428979327,
    "mse": 0.9776780940592289,
    "nmse": 0.0387563401600346,
    "explained_variance": 0.9412905275821686,
    "reconstruction_cosine": 0.9634677954018116,
    "kl_base_to_patched": 0.1819770344591234,
    "top1_agreement": 0.7126223612576723,
    "topk_set_overlap": 0.8060624338686466,
    "entropy_difference": 0.15498702516924823,
    "absolute_delta_nll": 0.15297638009724324,
    "relative_delta_nll_ci_low": 6.1413612567528615,
    "relative_delta_nll_ci_high": 19.546991343435362,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.229607155546546,
    "reconstruction_forward_seconds": 1.252847595140338,
    "reconstruction_inference_overhead_seconds": 0.02324043959379196,
    "relative_delta_nll_pct": 12.163022903027013,
    "mean_l0": 31.982375574035,
    "activation_density": 0.0019520492904074097,
    "validation_dictionary_utilization": 0.8743896484375,
    "validation_unobserved_feature_fraction": 0.1256103515625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.826325034722686,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9795864247885149,
    "token_weighted_kl": 0.178280834777636,
    "relative_of_sequence_aggregate_nll_pct": 8.385027154953217,
    "mean_l1_activation": 41.16448036014879,
    "conditional_nonzero_activation_magnitude": 1.2870988981058775,
    "high_frequency_validation_latent_fraction": 0.0006103515625,
    "reconstruction_bias_l2": 0.6325221326594055,
    "relative_error_l2": 0.1939159375615418,
    "reconstruction_norm_ratio": 0.9693078156560659,
    "l0_min": 24.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16025865375995635,
    "relative_error_median": 0.25141286849975586,
    "relative_error_p95": 0.38672615289688106,
    "kl_ci_low": 0.13086472892246093,
    "kl_ci_high": 0.24092029805397025,
    "worst_sequence_relative_nll_pct": 92.0811996459961,
    "worst_sequence_kl": 0.778242290019989,
    "sampled_decoder_nearest_cosine_median": 0.2434714287519455,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.92608642578125,
    "final_training_corpus_dead_feature_fraction": 0.07391357421875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0211181640625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000732421875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.400856861844659,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 12288,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "93087b7deefbf8aeb34eda06d3a2bd28e82788e9d387ac85fba3ec2f8fe99f32",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.982375574035,
      -0.0176244259649998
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


<!-- independentreplication trial0040_seed43 tokens134217728 -->
## Independent conventional replication milestone

trial0040_seed43, 134217728tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.954638496041298,
    "delta_nll": 0.13537879060095293,
    "mse": 0.9286256423220038,
    "nmse": 0.03686320153065026,
    "explained_variance": 0.9443104434758425,
    "reconstruction_cosine": 0.9647847265005112,
    "kl_base_to_patched": 0.1640025431115646,
    "top1_agreement": 0.7222927724942565,
    "topk_set_overlap": 0.812721336260438,
    "entropy_difference": 0.14393291652959306,
    "absolute_delta_nll": 0.13782101893229992,
    "relative_delta_nll_ci_low": 5.454628713504644,
    "relative_delta_nll_ci_high": 17.614481961185806,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.223541984334588,
    "reconstruction_forward_seconds": 1.2454822640866041,
    "reconstruction_inference_overhead_seconds": 0.021940279752016068,
    "relative_delta_nll_pct": 10.862875966820866,
    "mean_l0": 31.969591659426584,
    "activation_density": 0.0019512690221817983,
    "validation_dictionary_utilization": 0.9012451171875,
    "validation_unobserved_feature_fraction": 0.0987548828125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.806688467040658,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.962658756451289,
    "token_weighted_kl": 0.1615741938936092,
    "relative_of_sequence_aggregate_nll_pct": 7.441420520079279,
    "mean_l1_activation": 41.17814169016461,
    "conditional_nonzero_activation_magnitude": 1.2880409023936588,
    "high_frequency_validation_latent_fraction": 0.0006103515625,
    "reconstruction_bias_l2": 0.6649652830307451,
    "relative_error_l2": 0.18893312104046345,
    "reconstruction_norm_ratio": 0.9683654513210058,
    "l0_min": 22.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1561231642961502,
    "relative_error_median": 0.24662628769874573,
    "relative_error_p95": 0.3826803624629974,
    "kl_ci_low": 0.12157320652258932,
    "kl_ci_high": 0.21046642113506092,
    "worst_sequence_relative_nll_pct": 88.6153564453125,
    "worst_sequence_kl": 0.5199085474014282,
    "sampled_decoder_nearest_cosine_median": 0.24975483119487762,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.95367431640625,
    "final_training_corpus_dead_feature_fraction": 0.04632568359375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0115966796875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000732421875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.3811000641435385,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 16384,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "2a1859dcf0e97248dfc72b43e7a9d42a7aafa0d73e49f448c241491240665f81",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.969591659426584,
      -0.030408340573416126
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
    "patched_nll": 1.7360587024595588,
    "delta_nll": 0.09636478631955825,
    "mse": 0.7605780981248245,
    "nmse": 0.030117264916043496,
    "explained_variance": 0.9535954324528575,
    "reconstruction_cosine": 0.9720836542546749,
    "kl_base_to_patched": 0.1460585697186616,
    "top1_agreement": 0.7602682347060181,
    "topk_set_overlap": 0.8303665076382458,
    "entropy_difference": 0.09038124045036966,
    "absolute_delta_nll": 0.10053855402622602,
    "relative_delta_nll_ci_low": 5.757155686284094,
    "relative_delta_nll_ci_high": 8.404548915160628,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.763935958966613,
    "reconstruction_forward_seconds": 9.975462837144732,
    "reconstruction_inference_overhead_seconds": 0.21152687817811966,
    "relative_delta_nll_pct": 7.042934801285412,
    "mean_l0": 31.966348494460263,
    "activation_density": 0.0019510710751013344,
    "validation_dictionary_utilization": 0.942626953125,
    "validation_unobserved_feature_fraction": 0.057373046875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.417607625946403,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7332430820959772,
    "token_weighted_kl": 0.14425990667562957,
    "relative_of_sequence_aggregate_nll_pct": 5.876998095503025,
    "mean_l1_activation": 43.303504590533855,
    "conditional_nonzero_activation_magnitude": 1.3546590908886047,
    "high_frequency_validation_latent_fraction": 0.0006103515625,
    "reconstruction_bias_l2": 0.3395921293064733,
    "relative_error_l2": 0.17146495069027878,
    "reconstruction_norm_ratio": 0.9771261597052217,
    "l0_min": 21.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14304260164499283,
    "relative_error_median": 0.21895401179790497,
    "relative_error_p95": 0.34157279431819915,
    "kl_ci_low": 0.13179336539355974,
    "kl_ci_high": 0.16151142806434107,
    "worst_sequence_relative_nll_pct": 79.18189239501953,
    "worst_sequence_kl": 0.8753683567047119,
    "sampled_decoder_nearest_cosine_median": 0.24975483119487762,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.95367431640625,
    "final_training_corpus_dead_feature_fraction": 0.04632568359375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0115966796875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000732421875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.3811000641435385,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 16384,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "2a1859dcf0e97248dfc72b43e7a9d42a7aafa0d73e49f448c241491240665f81",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.966348494460263,
      -0.03365150553973706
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


<!-- independentreplication trial0040_seed43 tokens201326592 -->
## Independent conventional replication milestone

trial0040_seed43, 201326592tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9483150877058506,
    "delta_nll": 0.129055365890963,
    "mse": 0.8999489545822144,
    "nmse": 0.03576277621323243,
    "explained_variance": 0.9459810685366392,
    "reconstruction_cosine": 0.965868603438139,
    "kl_base_to_patched": 0.16123990208143368,
    "top1_agreement": 0.7246435740962625,
    "topk_set_overlap": 0.8167794421315193,
    "entropy_difference": 0.13237058388585865,
    "absolute_delta_nll": 0.1332248954422539,
    "relative_delta_nll_ci_low": 5.195008297334425,
    "relative_delta_nll_ci_high": 17.266304628842043,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.222190272063017,
    "reconstruction_forward_seconds": 1.2464265041053295,
    "reconstruction_inference_overhead_seconds": 0.024236232042312622,
    "relative_delta_nll_pct": 10.485088415676728,
    "mean_l0": 31.955690703735883,
    "activation_density": 0.001950420575179192,
    "validation_dictionary_utilization": 0.94354248046875,
    "validation_unobserved_feature_fraction": 0.05645751953125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8068515490740538,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9569790316113351,
    "token_weighted_kl": 0.15884066918286657,
    "relative_of_sequence_aggregate_nll_pct": 7.093839125634761,
    "mean_l1_activation": 41.03107594715775,
    "conditional_nonzero_activation_magnitude": 1.2839990325216435,
    "high_frequency_validation_latent_fraction": 0.00067138671875,
    "reconstruction_bias_l2": 0.6434565895318541,
    "relative_error_l2": 0.1859388197772205,
    "reconstruction_norm_ratio": 0.9682100806385279,
    "l0_min": 17.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15184099078178406,
    "relative_error_median": 0.24273453652858734,
    "relative_error_p95": 0.37778849601745607,
    "kl_ci_low": 0.1190124965418363,
    "kl_ci_high": 0.20714500965405017,
    "worst_sequence_relative_nll_pct": 86.97562408447266,
    "worst_sequence_kl": 0.5140876770019531,
    "sampled_decoder_nearest_cosine_median": 0.25415217876434326,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.98297119140625,
    "final_training_corpus_dead_feature_fraction": 0.01702880859375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.00213623046875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0008544921875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.3710270039737225,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 24576,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "8850394b965a8ee93a55d95ca0471ee976e8e5215c325fc2e305aa4fc672beb5",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.955690703735883,
      -0.04430929626411739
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


<!-- independentreplication trial0040_seed43 tokens268435456 -->
## Independent conventional replication milestone

trial0040_seed43, 268435456tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed43/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9538014940917492,
    "delta_nll": 0.13454178554093232,
    "mse": 0.9175626495853066,
    "nmse": 0.036450931103900075,
    "explained_variance": 0.9450141899287701,
    "reconstruction_cosine": 0.9652365762740374,
    "kl_base_to_patched": 0.163191245024791,
    "top1_agreement": 0.7304339939728379,
    "topk_set_overlap": 0.814994566142559,
    "entropy_difference": 0.132544888278062,
    "absolute_delta_nll": 0.13641331936378265,
    "relative_delta_nll_ci_low": 5.396329765307018,
    "relative_delta_nll_ci_high": 17.627543728388257,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2172689381986856,
    "reconstruction_forward_seconds": 1.2410164326429367,
    "reconstruction_inference_overhead_seconds": 0.02374749444425106,
    "relative_delta_nll_pct": 10.757981595932506,
    "mean_l0": 31.9407968226387,
    "activation_density": 0.0019495115248192565,
    "validation_dictionary_utilization": 0.95404052734375,
    "validation_unobserved_feature_fraction": 0.04595947265625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.7898432444781065,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9629560532042565,
    "token_weighted_kl": 0.16136093928381676,
    "relative_of_sequence_aggregate_nll_pct": 7.395412688646653,
    "mean_l1_activation": 41.02555086027678,
    "conditional_nonzero_activation_magnitude": 1.2844247777562978,
    "high_frequency_validation_latent_fraction": 0.000732421875,
    "reconstruction_bias_l2": 0.7986865142228428,
    "relative_error_l2": 0.18763349344953895,
    "reconstruction_norm_ratio": 0.9690025579184294,
    "l0_min": 14.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.1532763808965683,
    "relative_error_median": 0.24425168335437775,
    "relative_error_p95": 0.38114829659461974,
    "kl_ci_low": 0.11980737456251518,
    "kl_ci_high": 0.20959129263719659,
    "worst_sequence_relative_nll_pct": 90.1309585571289,
    "worst_sequence_kl": 0.49107277393341064,
    "sampled_decoder_nearest_cosine_median": 0.2559703588485718,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.99188232421875,
    "final_training_corpus_dead_feature_fraction": 0.00811767578125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0006103515625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00103759765625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.385022381320596,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 32768,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "34755585d5eb21999107137f2631af3b51958ab402f4907ba2e079ff0cf4bd0c",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.9407968226387,
      -0.059203177361300874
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
    "patched_nll": 1.730690784752369,
    "delta_nll": 0.09099686141939856,
    "mse": 0.7433210364542902,
    "nmse": 0.029445835141814314,
    "explained_variance": 0.9546739282086492,
    "reconstruction_cosine": 0.9726906581781805,
    "kl_base_to_patched": 0.14101844486867776,
    "top1_agreement": 0.765127231949009,
    "topk_set_overlap": 0.8348435484804213,
    "entropy_difference": 0.07512970866048363,
    "absolute_delta_nll": 0.09531596972806256,
    "relative_delta_nll_ci_low": 5.4019278000261695,
    "relative_delta_nll_ci_high": 7.9688252257183185,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.814454708248377,
    "reconstruction_forward_seconds": 10.022064888849854,
    "reconstruction_inference_overhead_seconds": 0.20761018060147762,
    "relative_delta_nll_pct": 6.649314034744748,
    "mean_l0": 31.941430742221502,
    "activation_density": 0.0019495502162000429,
    "validation_dictionary_utilization": 0.991455078125,
    "validation_unobserved_feature_fraction": 0.008544921875,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.573606031015515,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7278262399111848,
    "token_weighted_kl": 0.13917798211484064,
    "relative_of_sequence_aggregate_nll_pct": 5.549624941556232,
    "mean_l1_activation": 43.002677475247296,
    "conditional_nonzero_activation_magnitude": 1.3462977855404763,
    "high_frequency_validation_latent_fraction": 0.0008544921875,
    "reconstruction_bias_l2": 0.5400429144736327,
    "relative_error_l2": 0.16927158529870212,
    "reconstruction_norm_ratio": 0.9773752263281494,
    "l0_min": 14.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13879486918449402,
    "relative_error_median": 0.21543587744235992,
    "relative_error_p95": 0.34144137203693387,
    "kl_ci_low": 0.12734462889693532,
    "kl_ci_high": 0.15555492171038166,
    "worst_sequence_relative_nll_pct": 77.60799407958984,
    "worst_sequence_kl": 0.8460310697555542,
    "sampled_decoder_nearest_cosine_median": 0.2559703588485718,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.99188232421875,
    "final_training_corpus_dead_feature_fraction": 0.00811767578125,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0006103515625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00103759765625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.385022381320596,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 32768,
    "seed": 43,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "34755585d5eb21999107137f2631af3b51958ab402f4907ba2e079ff0cf4bd0c",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.941430742221502,
      -0.05856925777849753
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


<!-- independentreplication trial0040_seed44 tokens33554432 -->
## Independent conventional replication milestone

trial0040_seed44, 33554432tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_33554432`.

```json
{
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7743713892996311,
    "delta_nll": 0.1346774643070603,
    "mse": 0.879228554898873,
    "nmse": 0.0347028735341155,
    "explained_variance": 0.9464412196539342,
    "reconstruction_cosine": 0.9679905262310058,
    "kl_base_to_patched": 0.17643343612144236,
    "top1_agreement": 0.7331002006540075,
    "topk_set_overlap": 0.8117732522077858,
    "entropy_difference": 0.14402283523304504,
    "absolute_delta_nll": 0.1365376068488331,
    "relative_delta_nll_ci_low": 8.368276012482966,
    "relative_delta_nll_ci_high": 11.356395585495193,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.804753439500928,
    "reconstruction_forward_seconds": 10.007181130349636,
    "reconstruction_inference_overhead_seconds": 0.20242769084870815,
    "relative_delta_nll_pct": 9.838015765839373,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.8641357421875,
    "validation_unobserved_feature_fraction": 0.1358642578125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.516965935006738,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.771098374103421,
    "token_weighted_kl": 0.17410162131589646,
    "relative_of_sequence_aggregate_nll_pct": 8.213573619045514,
    "mean_l1_activation": 44.36912790345201,
    "conditional_nonzero_activation_magnitude": 1.3865352469828753,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.30265362490230313,
    "relative_error_l2": 0.18465380958514288,
    "reconstruction_norm_ratio": 0.9728786337655038,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15967323035001754,
    "relative_error_median": 0.23524558544158936,
    "relative_error_p95": 0.35716845691204063,
    "kl_ci_low": 0.1610056896088281,
    "kl_ci_high": 0.1926645264083163,
    "worst_sequence_relative_nll_pct": 91.91158294677734,
    "worst_sequence_kl": 0.863229513168335,
    "sampled_decoder_nearest_cosine_median": 0.23412208259105682,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.99322509765625,
    "final_training_corpus_dead_feature_fraction": 0.00677490234375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.1221923828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0003662109375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.379300283268094,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 33554432,
    "optimizer_steps": 4096,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "55915184c79ee7aae8b55095977f4cd6f4f593872128ebfcebffac4a02973698",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0040_seed44 tokens50331648 -->
## Independent conventional replication milestone

trial0040_seed44, 50331648tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_50331648`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9727901443839073,
    "delta_nll": 0.1535304233111674,
    "mse": 0.9668380282819271,
    "nmse": 0.03829644725192338,
    "explained_variance": 0.9421243257820606,
    "reconstruction_cosine": 0.9634411130100489,
    "kl_base_to_patched": 0.18163004695088603,
    "top1_agreement": 0.7105020647868514,
    "topk_set_overlap": 0.8022077362984419,
    "entropy_difference": 0.17811330442782491,
    "absolute_delta_nll": 0.15553714449924883,
    "relative_delta_nll_ci_low": 6.441968238423579,
    "relative_delta_nll_ci_high": 20.4365687164478,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2182620577514172,
    "reconstruction_forward_seconds": 1.2432918027043343,
    "reconstruction_inference_overhead_seconds": 0.0250297449529171,
    "relative_delta_nll_pct": 12.579423198476434,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.8096923828125,
    "validation_unobserved_feature_fraction": 0.1903076171875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.793534643948078,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9802373297030744,
    "token_weighted_kl": 0.17941812361259163,
    "relative_of_sequence_aggregate_nll_pct": 8.43916966226628,
    "mean_l1_activation": 41.549949590127376,
    "conditional_nonzero_activation_magnitude": 1.2984359246914805,
    "high_frequency_validation_latent_fraction": 0.0003662109375,
    "reconstruction_bias_l2": 0.694734069500471,
    "relative_error_l2": 0.19294973881915212,
    "reconstruction_norm_ratio": 0.9650647062808275,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16410047709941863,
    "relative_error_median": 0.25193899869918823,
    "relative_error_p95": 0.38418125510215756,
    "kl_ci_low": 0.1335265299770981,
    "kl_ci_high": 0.23322449670522472,
    "worst_sequence_relative_nll_pct": 102.37043762207031,
    "worst_sequence_kl": 0.5220075249671936,
    "sampled_decoder_nearest_cosine_median": 0.24091419577598572,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.97076416015625,
    "final_training_corpus_dead_feature_fraction": 0.02923583984375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.1011962890625,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0003662109375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.376414116472006,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 50331648,
    "optimizer_steps": 6144,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "00241a9f3be57301c046b1266795cc9305a098d43006bec3bf18c7ed05274c0d",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0040_seed44 tokens67108864 -->
## Independent conventional replication milestone

trial0040_seed44, 67108864tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_67108864`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9684282131493092,
    "delta_nll": 0.14916847185668303,
    "mse": 0.97575375251472,
    "nmse": 0.038671355112455785,
    "explained_variance": 0.9414623901247978,
    "reconstruction_cosine": 0.9638064075261354,
    "kl_base_to_patched": 0.17821250634733588,
    "top1_agreement": 0.7134168185293674,
    "topk_set_overlap": 0.8018007203936577,
    "entropy_difference": 0.16696516223601066,
    "absolute_delta_nll": 0.15096678277041065,
    "relative_delta_nll_ci_low": 6.035772395256208,
    "relative_delta_nll_ci_high": 19.31089429632993,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2217569667845964,
    "reconstruction_forward_seconds": 1.2443790696561337,
    "reconstruction_inference_overhead_seconds": 0.02262210287153721,
    "relative_delta_nll_pct": 12.051887731533498,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.85223388671875,
    "validation_unobserved_feature_fraction": 0.14776611328125,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.802250027656555,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9758141006179968,
    "token_weighted_kl": 0.1753919259124304,
    "relative_of_sequence_aggregate_nll_pct": 8.19940558875331,
    "mean_l1_activation": 41.35817032646301,
    "conditional_nonzero_activation_magnitude": 1.292442822701969,
    "high_frequency_validation_latent_fraction": 0.00042724609375,
    "reconstruction_bias_l2": 0.6637398317434697,
    "relative_error_l2": 0.19384188298135996,
    "reconstruction_norm_ratio": 0.9671913031488657,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16102322041988373,
    "relative_error_median": 0.25078973174095154,
    "relative_error_p95": 0.3845012068748474,
    "kl_ci_low": 0.12983684460632502,
    "kl_ci_high": 0.2299210722907445,
    "worst_sequence_relative_nll_pct": 93.06806182861328,
    "worst_sequence_kl": 0.666462779045105,
    "sampled_decoder_nearest_cosine_median": 0.23981204628944397,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.92681884765625,
    "final_training_corpus_dead_feature_fraction": 0.07318115234375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0491943359375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0003662109375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.410335848107934,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 8192,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "85f5902eafa2f52e7f8f0a17914c106316c4d445e6b7383e40c5804957dd50ad",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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
  },
  "validation": {
    "base_nll": 1.6396939218975604,
    "patched_nll": 1.7484777893405408,
    "delta_nll": 0.10878386683748431,
    "mse": 0.8067786631872877,
    "nmse": 0.03189287210989278,
    "explained_variance": 0.9508076915517449,
    "reconstruction_cosine": 0.9711433954071254,
    "kl_base_to_patched": 0.15644245918520028,
    "top1_agreement": 0.7503832224756479,
    "topk_set_overlap": 0.8237392045557499,
    "entropy_difference": 0.10543355545678423,
    "absolute_delta_nll": 0.11296572856508647,
    "relative_delta_nll_ci_low": 6.595436861777808,
    "relative_delta_nll_ci_high": 9.406427260145934,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.7713228687644,
    "reconstruction_forward_seconds": 9.979348765686154,
    "reconstruction_inference_overhead_seconds": 0.20802589692175388,
    "relative_delta_nll_pct": 7.974179288821688,
    "mean_l0": 32.0,
    "activation_density": 0.001953125,
    "validation_dictionary_utilization": 0.884765625,
    "validation_unobserved_feature_fraction": 0.115234375,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.433883087709546,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7456383932098114,
    "token_weighted_kl": 0.154451775167261,
    "relative_of_sequence_aggregate_nll_pct": 6.634400847024465,
    "mean_l1_activation": 43.72454994534489,
    "conditional_nonzero_activation_magnitude": 1.3663921857920278,
    "high_frequency_validation_latent_fraction": 0.00042724609375,
    "reconstruction_bias_l2": 0.3278659385254539,
    "relative_error_l2": 0.17666871153051034,
    "reconstruction_norm_ratio": 0.9757352815940976,
    "l0_min": 32.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14820538759231566,
    "relative_error_median": 0.2235955148935318,
    "relative_error_p95": 0.3437514334917068,
    "kl_ci_low": 0.14159347750360213,
    "kl_ci_high": 0.1719822847735486,
    "worst_sequence_relative_nll_pct": 88.17447662353516,
    "worst_sequence_kl": 0.868502676486969,
    "sampled_decoder_nearest_cosine_median": 0.23981204628944397,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.92681884765625,
    "final_training_corpus_dead_feature_fraction": 0.07318115234375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0491943359375,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0003662109375,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.410335848107934,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 67108864,
    "optimizer_steps": 8192,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "85f5902eafa2f52e7f8f0a17914c106316c4d445e6b7383e40c5804957dd50ad",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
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


<!-- independentreplication trial0040_seed44 tokens100663296 -->
## Independent conventional replication milestone

trial0040_seed44, 100663296tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_100663296`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9734756499528885,
    "delta_nll": 0.1542159263190115,
    "mse": 1.0338831078261137,
    "nmse": 0.04091506218537688,
    "explained_variance": 0.9381429329514503,
    "reconstruction_cosine": 0.9615330491214991,
    "kl_base_to_patched": 0.1820214367180597,
    "top1_agreement": 0.7121621817350388,
    "topk_set_overlap": 0.8021065574139357,
    "entropy_difference": 0.16386390238403692,
    "absolute_delta_nll": 0.15468444926955272,
    "relative_delta_nll_ci_low": 6.565755860623904,
    "relative_delta_nll_ci_high": 18.88704474603291,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2205451726913452,
    "reconstruction_forward_seconds": 1.2427780143916607,
    "reconstruction_inference_overhead_seconds": 0.022232841700315475,
    "relative_delta_nll_pct": 12.177563012577593,
    "mean_l0": 31.998386496214472,
    "activation_density": 0.0019530265195443403,
    "validation_dictionary_utilization": 0.87384033203125,
    "validation_unobserved_feature_fraction": 0.12615966796875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.7946272119879723,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9806773445069739,
    "token_weighted_kl": 0.17933470281935646,
    "relative_of_sequence_aggregate_nll_pct": 8.47685012965446,
    "mean_l1_activation": 41.15668513210562,
    "conditional_nonzero_activation_magnitude": 1.2862112637140193,
    "high_frequency_validation_latent_fraction": 0.00048828125,
    "reconstruction_bias_l2": 0.7051457087963938,
    "relative_error_l2": 0.19940604316070676,
    "reconstruction_norm_ratio": 0.9712028801441193,
    "l0_min": 29.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.16211292147636414,
    "relative_error_median": 0.2560614347457886,
    "relative_error_p95": 0.40176885128021234,
    "kl_ci_low": 0.13489939277933444,
    "kl_ci_high": 0.23327789180184477,
    "worst_sequence_relative_nll_pct": 85.98194885253906,
    "worst_sequence_kl": 0.6115438342094421,
    "sampled_decoder_nearest_cosine_median": 0.2410237342119217,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9173583984375,
    "final_training_corpus_dead_feature_fraction": 0.0826416015625,
    "final_training_corpus_rare_feature_fraction_lt10": 0.01629638671875,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.000732421875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.365081392228603,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 100663296,
    "optimizer_steps": 12288,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "21d4a1ac91122e51d0119b08d67f7affe88f8a4a193ed08564019bbc86f8a43c",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.998386496214472,
      -0.0016135037855278256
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


<!-- independentreplication trial0040_seed44 tokens134217728 -->
## Independent conventional replication milestone

trial0040_seed44, 134217728tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_134217728`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9495481103658676,
    "delta_nll": 0.130288391301292,
    "mse": 0.9292868813499808,
    "nmse": 0.03687834844458848,
    "explained_variance": 0.9443592000752687,
    "reconstruction_cosine": 0.9648276064544916,
    "kl_base_to_patched": 0.16103264174307697,
    "top1_agreement": 0.7276537893339992,
    "topk_set_overlap": 0.8119888603687286,
    "entropy_difference": 0.13621032737137284,
    "absolute_delta_nll": 0.13032482560083736,
    "relative_delta_nll_ci_low": 5.2239594022903475,
    "relative_delta_nll_ci_high": 16.809341711924933,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2225853316485882,
    "reconstruction_forward_seconds": 1.246934236958623,
    "reconstruction_inference_overhead_seconds": 0.024348905310034752,
    "relative_delta_nll_pct": 10.332789713749662,
    "mean_l0": 31.979272682139754,
    "activation_density": 0.0019518599049157565,
    "validation_dictionary_utilization": 0.89923095703125,
    "validation_unobserved_feature_fraction": 0.10076904296875,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.806970998644829,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9576294554127673,
    "token_weighted_kl": 0.1586886864387639,
    "relative_of_sequence_aggregate_nll_pct": 7.1616151908222525,
    "mean_l1_activation": 41.129282415038944,
    "conditional_nonzero_activation_magnitude": 1.2861231343141026,
    "high_frequency_validation_latent_fraction": 0.0006103515625,
    "reconstruction_bias_l2": 0.6872030564241924,
    "relative_error_l2": 0.18895867420360446,
    "reconstruction_norm_ratio": 0.9677996933460236,
    "l0_min": 23.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15484547913074492,
    "relative_error_median": 0.24628044664859772,
    "relative_error_p95": 0.38145475983619687,
    "kl_ci_low": 0.11910312738182256,
    "kl_ci_high": 0.2059842323469638,
    "worst_sequence_relative_nll_pct": 84.19239807128906,
    "worst_sequence_kl": 0.48880597949028015,
    "sampled_decoder_nearest_cosine_median": 0.25060299038887024,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9512939453125,
    "final_training_corpus_dead_feature_fraction": 0.0487060546875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.01007080078125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0008544921875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.378009248524904,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 16384,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "7ac8fb9548f4c89137383d02fa90fc30b37bc6ebfc7943616a613c83c17b64ed",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.979272682139754,
      -0.02072731786024562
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
    "patched_nll": 1.7382093665655702,
    "delta_nll": 0.09851544801092871,
    "mse": 0.7572287650546059,
    "nmse": 0.029990058905241312,
    "explained_variance": 0.9537666416727006,
    "reconstruction_cosine": 0.9722585307899863,
    "kl_base_to_patched": 0.14740575743780937,
    "top1_agreement": 0.7578177953837439,
    "topk_set_overlap": 0.8308184295892715,
    "entropy_difference": 0.08397517157504808,
    "absolute_delta_nll": 0.10413706504270692,
    "relative_delta_nll_ci_low": 5.847337525731632,
    "relative_delta_nll_ci_high": 8.626698770805955,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.761466167867184,
    "reconstruction_forward_seconds": 9.974900620058179,
    "reconstruction_inference_overhead_seconds": 0.21343445219099522,
    "relative_delta_nll_pct": 7.216887063074864,
    "mean_l0": 31.977000132776656,
    "activation_density": 0.001951721199510294,
    "validation_dictionary_utilization": 0.942138671875,
    "validation_unobserved_feature_fraction": 0.057861328125,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.415311131626368,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7349876234374633,
    "token_weighted_kl": 0.14534798132056254,
    "relative_of_sequence_aggregate_nll_pct": 6.00816063000352,
    "mean_l1_activation": 43.26708844625266,
    "conditional_nonzero_activation_magnitude": 1.3530690266940826,
    "high_frequency_validation_latent_fraction": 0.00067138671875,
    "reconstruction_bias_l2": 0.33246645894916355,
    "relative_error_l2": 0.1710459087335039,
    "reconstruction_norm_ratio": 0.9761352825444192,
    "l0_min": 23.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.14143634140491487,
    "relative_error_median": 0.21796531975269318,
    "relative_error_p95": 0.34221898615360247,
    "kl_ci_low": 0.13289549062392325,
    "kl_ci_high": 0.1631017729533596,
    "worst_sequence_relative_nll_pct": 85.83171081542969,
    "worst_sequence_kl": 0.8494858741760254,
    "sampled_decoder_nearest_cosine_median": 0.25060299038887024,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.9512939453125,
    "final_training_corpus_dead_feature_fraction": 0.0487060546875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.01007080078125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0008544921875,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.378009248524904,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 134217728,
    "optimizer_steps": 16384,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "7ac8fb9548f4c89137383d02fa90fc30b37bc6ebfc7943616a613c83c17b64ed",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.977000132776656,
      -0.02299986722334424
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


<!-- independentreplication trial0040_seed44 tokens201326592 -->
## Independent conventional replication milestone

trial0040_seed44, 201326592tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_201326592`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.938847839832306,
    "delta_nll": 0.11958810440773959,
    "mse": 0.9112928826361895,
    "nmse": 0.036203840165399015,
    "explained_variance": 0.945312837138772,
    "reconstruction_cosine": 0.965537479147315,
    "kl_base_to_patched": 0.15766401129076257,
    "top1_agreement": 0.7336874892935157,
    "topk_set_overlap": 0.8140587862581015,
    "entropy_difference": 0.1368586181779392,
    "absolute_delta_nll": 0.12303615703785908,
    "relative_delta_nll_ci_low": 4.680293735518353,
    "relative_delta_nll_ci_high": 15.501683212094933,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2268888670951128,
    "reconstruction_forward_seconds": 1.245953755453229,
    "reconstruction_inference_overhead_seconds": 0.01906488835811615,
    "relative_delta_nll_pct": 9.581745458883233,
    "mean_l0": 31.943899714533945,
    "activation_density": 0.0019497009103109097,
    "validation_dictionary_utilization": 0.94281005859375,
    "validation_unobserved_feature_fraction": 0.05718994140625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.8094881866127253,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9469464898360964,
    "token_weighted_kl": 0.15557671928115024,
    "relative_of_sequence_aggregate_nll_pct": 6.573449006433993,
    "mean_l1_activation": 40.994384492909894,
    "conditional_nonzero_activation_magnitude": 1.2833243548613487,
    "high_frequency_validation_latent_fraction": 0.000732421875,
    "reconstruction_bias_l2": 0.6623492129430306,
    "relative_error_l2": 0.1870565377175808,
    "reconstruction_norm_ratio": 0.9685246273875237,
    "l0_min": 15.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15283447802066802,
    "relative_error_median": 0.24334558844566345,
    "relative_error_p95": 0.3796627938747406,
    "kl_ci_low": 0.11621741069247946,
    "kl_ci_high": 0.2017924452506122,
    "worst_sequence_relative_nll_pct": 74.65696716308594,
    "worst_sequence_kl": 0.485682874917984,
    "sampled_decoder_nearest_cosine_median": 0.2580066919326782,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.98199462890625,
    "final_training_corpus_dead_feature_fraction": 0.01800537109375,
    "final_training_corpus_rare_feature_fraction_lt10": 0.0030517578125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.00103759765625,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.394922161474824,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 201326592,
    "optimizer_steps": 24576,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "de29e97188f7661bbf3d887fddaf97398f1a8d13afa718136b8324e84bdf6093",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.943899714533945,
      -0.056100285466055055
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


<!-- independentreplication trial0040_seed44 tokens268435456 -->
## Independent conventional replication milestone

trial0040_seed44, 268435456tokens. ReservedconfirmationNOTRUN. Artifacts:`/home/svs25/SAE/results/20261213/independent_replications/trial0040_seed44/evaluation_268435456`.

```json
{
  "development": {
    "base_nll": 1.8192597292363644,
    "patched_nll": 1.9417490921914577,
    "delta_nll": 0.12248938849086244,
    "mse": 0.9042646670714021,
    "nmse": 0.03594916342990473,
    "explained_variance": 0.945706345140934,
    "reconstruction_cosine": 0.9656871072947979,
    "kl_base_to_patched": 0.15536205578246154,
    "top1_agreement": 0.7309813015162945,
    "topk_set_overlap": 0.8160098176449537,
    "entropy_difference": 0.1254970746813342,
    "absolute_delta_nll": 0.12495717409262852,
    "relative_delta_nll_ci_low": 4.765643351606559,
    "relative_delta_nll_ci_high": 16.073956038237156,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 1.2185896541923285,
    "reconstruction_forward_seconds": 1.2434979546815157,
    "reconstruction_inference_overhead_seconds": 0.02490830048918724,
    "relative_delta_nll_pct": 9.818598983045376,
    "mean_l0": 31.931364031277152,
    "activation_density": 0.0019489357929246308,
    "validation_dictionary_utilization": 0.9521484375,
    "validation_unobserved_feature_fraction": 0.0478515625,
    "n_sequences": 32,
    "n_clusters": 32,
    "n_valid_residue_tokens": 8057,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 3.7936623003333807,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.8321737558060194,
    "token_weighted_patched_nll": 1.9501934623073167,
    "token_weighted_kl": 0.15364480504216582,
    "relative_of_sequence_aggregate_nll_pct": 6.732923341655476,
    "mean_l1_activation": 40.97520377272868,
    "conditional_nonzero_activation_magnitude": 1.2832274791829432,
    "high_frequency_validation_latent_fraction": 0.00079345703125,
    "reconstruction_bias_l2": 0.6635384374215483,
    "relative_error_l2": 0.1862025181762874,
    "reconstruction_norm_ratio": 0.9690675120800734,
    "l0_min": 11.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.15015568137168883,
    "relative_error_median": 0.2418881207704544,
    "relative_error_p95": 0.3788289666175842,
    "kl_ci_low": 0.1145115648767387,
    "kl_ci_high": 0.1997917299107939,
    "worst_sequence_relative_nll_pct": 79.52896118164062,
    "worst_sequence_kl": 0.5039513111114502,
    "sampled_decoder_nearest_cosine_median": 0.2653179466724396,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.99102783203125,
    "final_training_corpus_dead_feature_fraction": 0.00897216796875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.00048828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0010986328125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.379279911518097,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 32768,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "f57bec09f915c87df4a25b2f672ff375f057cd59f5db58d3fa39f08dbc06d779",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.931364031277152,
      -0.06863596872284816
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
    "patched_nll": 1.7293215966783464,
    "delta_nll": 0.08962767597540733,
    "mse": 0.7247453200398013,
    "nmse": 0.028719518224534113,
    "explained_variance": 0.9557682655286044,
    "reconstruction_cosine": 0.9732988041359931,
    "kl_base_to_patched": 0.13994673694105586,
    "top1_agreement": 0.7668703419622034,
    "topk_set_overlap": 0.8363638541195542,
    "entropy_difference": 0.07364683939340466,
    "absolute_delta_nll": 0.09476682823265037,
    "relative_delta_nll_ci_low": 5.267796589094724,
    "relative_delta_nll_ci_high": 7.943752389300969,
    "uncertainty_scope": "sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty",
    "baseline_forward_seconds": 9.766548013314605,
    "reconstruction_forward_seconds": 9.97618949599564,
    "reconstruction_inference_overhead_seconds": 0.209641482681036,
    "relative_delta_nll_pct": 6.575814723793883,
    "mean_l0": 31.928934983697978,
    "activation_density": 0.0019487875356260973,
    "validation_dictionary_utilization": 0.9906005859375,
    "validation_unobserved_feature_fraction": 0.0093994140625,
    "n_sequences": 256,
    "n_clusters": 256,
    "n_valid_residue_tokens": 67783,
    "identity_max_abs_logit_difference": 0.0,
    "hook_equivalence_pass": true,
    "validation_wall_seconds": 30.42396197281778,
    "backbone_preserved": true,
    "token_weighted_base_nll": 1.6389647028238779,
    "token_weighted_patched_nll": 1.7264679414620325,
    "token_weighted_kl": 0.13817090257791814,
    "relative_of_sequence_aggregate_nll_pct": 5.466122279520501,
    "mean_l1_activation": 42.96092146479851,
    "conditional_nonzero_activation_magnitude": 1.3455168951527245,
    "high_frequency_validation_latent_fraction": 0.0009765625,
    "reconstruction_bias_l2": 0.34180667108857754,
    "relative_error_l2": 0.16712339626974426,
    "reconstruction_norm_ratio": 0.9767671397421509,
    "l0_min": 11.0,
    "l0_p05": 32.0,
    "l0_median": 32.0,
    "l0_p95": 32.0,
    "l0_max": 32.0,
    "relative_error_p05": 0.13668422400951385,
    "relative_error_median": 0.21299658715724945,
    "relative_error_p95": 0.33759809434413907,
    "kl_ci_low": 0.12550803485992218,
    "kl_ci_high": 0.15497920360694478,
    "worst_sequence_relative_nll_pct": 86.11058044433594,
    "worst_sequence_kl": 0.9326911568641663,
    "sampled_decoder_nearest_cosine_median": 0.2653179466724396,
    "decoder_similarity_scope": "128 evenly indexed query directions vs all directions; geometry only",
    "final_training_corpus_dictionary_utilization": 0.99102783203125,
    "final_training_corpus_dead_feature_fraction": 0.00897216796875,
    "final_training_corpus_rare_feature_fraction_lt10": 0.00048828125,
    "final_training_corpus_high_prevalence_fraction_ge10pct": 0.0010986328125,
    "final_training_corpus_residue_tokens": 1361206,
    "final_training_corpus_sequences": 5136,
    "final_dictionary_evaluation_seconds": 7.379279911518097,
    "dictionary_quality_scope": "fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity",
    "tokens_processed": 268435456,
    "optimizer_steps": 32768,
    "seed": 44,
    "data_seed": 42,
    "source_trial": 40,
    "checkpoint_sha256": "f57bec09f915c87df4a25b2f672ff375f057cd59f5db58d3fa39f08dbc06d779",
    "training_dictionary_utilization": 1.0,
    "gradient_clipping_fraction": 0.0,
    "qualified": false,
    "qualification_failures": [
      "nonfinite_or_missing_metrics",
      "insufficient_training_dictionary_use"
    ],
    "below_original_5pct_target": false,
    "sparsity_constraints": [
      -15.928934983697978,
      -0.07106501630202189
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


## Sprint 6B — Independent Replication Analysis and Cross-Seed Dictionary Characterization

### Prespecified scope and hypotheses

Inspect commit5654c12530a43f6c3fcb0cd5fe655ad263f0bbaf (title238M; actual budget268435456). Completed replica writer must be absent before source correction. Historical metrics/checkpoints remain read-only. Audit all28 milestones, provenance and sample streams before dependent analyses. Diagnose cumulative inactivity metadata from saved firing counts; no threshold relaxation or substitution of final-snapshot inactivity.

Freeze `results/20261213/sprint6b/protocols/analysis_protocol.json` before cross-seed outcomes. Use sample SD across three seeds and paired whole-cluster bootstrap2000draws/seed42 conditional on fixed models. H1–H4 concern replicated nonmonotonic utilization, supported gross recovery, configuration-dependent recovery and concentration versus activity. Signed exact blockwise decoder matching includes width/dimension-matched isotropic and anisotropy-preserving rotated-target nulls. Activation matching and assessment use separate cached benign development panels; no reserved368 outcomes or new extraction. No semantic, causal or production claims follow from geometric matching. Geometry/activation GPU work requires idle-device checks, synthetic tests and bounded resource preflight.

Preserve the unmerged documentation worktree and branch; do not merge, commit or push. All new outputs are separately versioned; historical preservation inventory is frozen before implementation. No substantial training is authorized.


### Sprint6B exploratory null amendment

After inspecting primary geometric matching, freeze an additional **exploratory** null matching empirical decoder-direction means and covariance in shared coordinates. The primary isotropic and rotated-target results remain unchanged. This sensitivity addresses shared coordinate anisotropy; it is not retrospectively prespecified or a semantic negative control. All six seed-pair comparisons and all null results will be reported. Protocol: `results/20261213/sprint6b/protocols/exploratory_covariance_null.json`. No training or backbone extraction.


<!-- SPRINT6B_FINAL_ANALYSIS -->

### Sprint6B Executive Summary

The completed four-run campaign passes the technical integrity audit:28milestones, full268435456-token budgets, original identities and fixed data streams verified. Missing cumulative inactivity was an evaluator metadata bug; separately versioned corrections restore technical qualification for all four replicas without retraining or changing measured behavior. Aggregate performance, nonmonotonic dictionary formation and increasing mass concentration reproduce across the tested seeds. Cross-seed decoder correspondence exceeds all reported nulls, including an explicitly exploratory moment-matched sensitivity. A bounded internal activation pilot supports correspondence for an assessable subset, not semantics or universality. Production and causal promotion remain BLOCKED.


### Repository State and Historical Preservation

Actual commit `5654c12530a43f6c3fcb0cd5fe655ad263f0bbaf`, branchmain, initially clean. Commit title238M is a label error; actual budget268435456. Read reports and existing implementations before changes. The cleanup branch/worktree remains unmerged and untouched; its navigation structure informs new main-tree docs, not an automatic merge. Historical inventory is frozen before implementation. Original report bytes remain an exact prefix. No reserved368 outcomes accessed.


### Completed Independent Replication Campaign Audit

COMPLETE/PASS. Runtime10243.107641s =2h50m43.108s, measured from campaign status; peak allocatedGPU3.5049GiB. PID3272434 absent and lock released before source correction.28/28 JSONreport records and evaluation checkpoint SHAs reconcile. All7milestones per replica match schedule; fullvalidation33/67/134/268M,32-protein development at other recorded milestones, fulltraining-residue dictionary atall7. Models/Adam/latest-vs-finalarchive state agree exactly; CPU restore passes. Every training sample-index hash replays; seeds43/44 share exact within-configuration streams and match seed42 sampler at33M. Different batch sizes imply different optimizer-step groupings. Freshness evidence is verified frozen source, explicit fresh-init provenance and histories beginning atstep1; no original step0 tensor digest was saved. RNG completeness/restore checks retain the earlier exact same-device short recovery scope; full campaigns were not artificially interrupted.

| trial | seed | status | tokens | steps | fresh_initialization_evidence | first_loss | CPU_restore_exact | sampler_exact | optimizer_latest_archive_exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 43 | PASS | 268435456 | 65536 | verified frozen source/provenance; history starts step1 with fresh-scale loss; no saved step0 tensor digest | 1.033141 | True | True | True |
| 140 | 44 | PASS | 268435456 | 65536 | verified frozen source/provenance; history starts step1 with fresh-scale loss; no saved step0 tensor digest | 1.03748 | True | True | True |
| 40 | 43 | PASS | 268435456 | 32768 | verified frozen source/provenance; history starts step1 with fresh-scale loss; no saved step0 tensor digest | 1.05057 | True | True | True |
| 40 | 44 | PASS | 268435456 | 32768 | verified frozen source/provenance; history starts step1 with fresh-scale loss; no saved step0 tensor digest | 1.058444 | True | True | True |


### Qualification Metadata Discrepancy and Correction

Original evaluator omitted `training_dead_feature_fraction`; strict qualify() therefore emitted nonfinite_or_missing_metrics and insufficient_training_dictionary_use. Saved integer firing tensors have the right width, finite nonnegative counts, and cumulative utilization1.0/inactivity0.0 at the final snapshots. New shared helper validates width, counts and reported consistency; evaluator now records both complementary cumulative fields. Final-snapshot dead fractions are deliberately not substituted. Original metrics/report records remain byte-identical. Corrected JSONs live under `corrected_qualification/`; CSV records original path/SHA, method, original failure and corrected status. All four fresh final technical qualifications PASS; production remains false. The original readiness source hash is intentionally not rewritten: future full launches require a new reviewed readiness version.

| trial | seed | missing_field | reconstructed_value | original_qualified | corrected_qualified | remaining_failures | production_qualified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 43 | training_dead_feature_fraction | 0 | False | True | [] | False |
| 140 | 44 | training_dead_feature_fraction | 0 | False | True | [] | False |
| 40 | 43 | training_dead_feature_fraction | 0 | False | True | [] | False |
| 40 | 44 | training_dead_feature_fraction | 0 | False | True | [] | False |


### Final Individual-Seed Results

Primary support:256proteins/256recordedclusters/67783alignedresidue targets, identical support reconciled by accession/sourceID/cluster/count. Initialization42 remains the historical eligible reference. Allnewmeasurements are originalsavedoutputs, not hardcoded expectations.

| trial | init_seed | relative_delta_nll_pct | kl_base_to_patched | mean_l0 | nmse | explained_variance | top1_agreement | final_training_corpus_dictionary_utilization |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 42 | 5.629018 | 0.1334951 | 31.93034 | 0.02805088 | 0.9567912 | 0.7743033 | 0.914978 |
| 140 | 43 | 5.667227 | 0.1330263 | 31.95494 | 0.02809034 | 0.9567531 | 0.7722515 | 0.9111328 |
| 140 | 44 | 5.558453 | 0.1339673 | 31.93122 | 0.02795665 | 0.9570301 | 0.7721956 | 0.9171448 |
| 40 | 42 | 6.611595 | 0.1404686 | 31.94354 | 0.02867049 | 0.9558556 | 0.7677206 | 0.9910889 |
| 40 | 43 | 6.649314 | 0.1410184 | 31.94143 | 0.02944584 | 0.9546739 | 0.7651272 | 0.9918823 |
| 40 | 44 | 6.575815 | 0.1399467 | 31.92893 | 0.02871952 | 0.9557683 | 0.7668703 | 0.9910278 |


### Between-Seed Reproducibility

Sample SD usesddof1 across exactly three initializations. Full canonical table includes means/SD/median/min/max/range for all specified numerical, behavioral and dictionary metrics. This is conditional evidence for fixed configurations, corpus, dataorder andbudget; three initializations estimate population variance imprecisely. Protein-bootstrap confidence intervals are distinct. No pooling of1536model-protein rows or residues as independent training replicates.

| trial | metric | mean | sd | minimum | maximum | range |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | relative_delta_nll_pct | 6.612241 | 0.03675391 | 6.575815 | 6.649314 | 0.07349931 |
| 40 | kl_base_to_patched | 0.1404779 | 0.0005359146 | 0.1399467 | 0.1410184 | 0.001071708 |
| 40 | final_training_corpus_dictionary_utilization | 0.991333 | 0.0004766998 | 0.9910278 | 0.9918823 | 0.0008544922 |
| 140 | relative_delta_nll_pct | 5.618233 | 0.05518332 | 5.558453 | 5.667227 | 0.1087742 |
| 140 | kl_base_to_patched | 0.1334962 | 0.0004704826 | 0.1330263 | 0.1339673 | 0.000940963 |
| 140 | final_training_corpus_dictionary_utilization | 0.9144185 | 0.003044782 | 0.9111328 | 0.9171448 | 0.006011963 |


### Trial140 versus Trial40 Comparison

All seed-labeled configuration contrasts favor140 for NLL andKL. Conditional mean-over-seed advantage is0.994009pp NLL(95%clusterCI0.787212–1.214217),15.03% relative to40; KLadvantage0.0069817nats(95%CI0.005023–0.009067),4.97%. SampleSD of seed-labeled differences is0.020226pp NLL/.001006KL. Seedlabels are not matched initial tensors across architectures. Learningrate,batchsize,weightdecay andwidth differ; not causalwidth evidence. Conditional bootstrap preserves allsix outcomes per cluster.

| seed | scope | relative_nll_degradation_pct | relative_nll_degradation_pct_ci_low | relative_nll_degradation_pct_ci_high | kl_base_to_patched | kl_base_to_patched_ci_low | kl_base_to_patched_ci_high | metric | mean | ci_low | ci_high | seed_difference_sd | relative_advantage_pct | direction_consistent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 140-minus40; seed-labeled descriptive contrast, configurations differ beyond width | -0.9825773 | -1.268357 | -0.669972 | -0.006973568 | -0.00954185 | -0.004554029 | — | — | — | — | — | — | — |
| 43 | 140-minus40; seed-labeled descriptive contrast, configurations differ beyond width | -0.9820869 | -1.258351 | -0.7300764 | -0.007992142 | -0.01068045 | -0.005571519 | — | — | — | — | — | — | — |
| 44 | 140-minus40; seed-labeled descriptive contrast, configurations differ beyond width | -1.017362 | -1.355059 | -0.7188846 | -0.005979471 | -0.009025554 | -0.00316805 | — | — | — | — | — | — | — |
| mean_of3_conditional | — | — | — | — | — | — | — | relative_nll_degradation_pct | -0.9940087 | -1.214217 | -0.7872121 | 0.02022586 | 15.03285 | True |
| mean_of3_conditional | — | — | — | — | — | — | — | kl_base_to_patched | -0.006981727 | -0.009067381 | -0.005022513 | 0.00100636 | 4.969981 | True |


### Replicated Behavioral Convergence

Allsix cumulative NLL trajectories improve; improvement peradditionalmilliontokens declines across each of the three increments. Trial140NLLSD decreases.40076→.18792→.12258→.05518pp; trial40.11921→.12254→.08698→.03675, so not monotonic at everycheckpoint. Final140seed44NLLbenefitCI includeszero and itsKL increases~.000703: preserve this negative counterexample. No mathematicalconvergence claim or automatic536M. Measured-minute metrics use fresh contiguous evaluationcompletion windows and historical seed42 saved active-candidate windows, including evaluation/I-O, not isolatedoptimizerprofiling.

| trial | seed | relative_nll_degradation_pct_change | relative_nll_degradation_pct_ci_low | relative_nll_degradation_pct_ci_high | kl_base_to_patched_change | nll_improvement_pp_per_million_tokens |
| --- | --- | --- | --- | --- | --- | --- |
| 140 | 42 | -0.2937588 | -0.5310995 | -0.0510554 | -0.002268928 | 0.002188674 |
| 140 | 43 | -0.3028554 | -0.5541524 | -0.06273036 | -0.003915659 | 0.002256449 |
| 140 | 44 | -0.1796582 | -0.4666939 | 0.1128713 | 0.0007029941 | 0.001338558 |
| 40 | 42 | -0.5164403 | -0.7352744 | -0.3070017 | -0.005859335 | 0.00384778 |
| 40 | 43 | -0.3936208 | -0.5989288 | -0.1895972 | -0.005040125 | 0.002932703 |
| 40 | 44 | -0.6410723 | -0.9008783 | -0.3899248 | -0.00745902 | 0.004776361 |


### Numerical Repeatability and Sensitivity

Final native meanNLL seed42=1.6397413767 versusfresh=1.6396939219; mean drift−0.00004745484nats/residue. Maximum individual nativeNLL drift~.010767; savedscalaragreement never establishes native-logit equality. Allprotein supports match; masks/logits were not separately stored, so only source/count consistency is established. Common-denominator/common-native sensitivity preserves the substantial configuration gap and small seed-difference directions. Historical42early33→67 and67→134 have nonzero native drift; final134→268 and fresh trajectories are explicitly characterized in convergence_native_sensitivity.csv. No unnecessary fullvalidation rerun.

| trial | seed | mean_native_drift | max_abs | primary_change | common_denominator_change | common_native_change |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | 43 | -4.745484e-05 | 0.01076698 | 0.03771863 | 0.03695438 | 0.0335187 |
| 40 | 44 | -4.745484e-05 | 0.01076698 | -0.03578069 | -0.03676102 | -0.04019696 |
| 140 | 43 | -4.745484e-05 | 0.01076698 | 0.03820909 | 0.03735124 | 0.03391499 |
| 140 | 44 | -4.745484e-05 | 0.01076698 | -0.0705651 | -0.07170288 | -0.07513914 |


### Replicated Dictionary Recovery

H1 supported descriptively inall6: utilization falls fromfirstsnapshot thenrecovers. Report minimum **measured** utilization, notcontinuousminimum. Trial140min occurs67M for allseeds;40min at50M(seed42) or100M(seeds43/44). H3configurations differ descriptively, without isolatedwidthcausality.

| trial | seed | initial_utilization | minimum_measured_utilization | minimum_tokens | recovery_from_minimum | final_utilization |
| --- | --- | --- | --- | --- | --- | --- |
| 140 | 42 | 0.8023376 | 0.7398987 | 67108864 | 0.1750793 | 0.914978 |
| 140 | 43 | 0.8153992 | 0.7158203 | 67108864 | 0.1953125 | 0.9111328 |
| 140 | 44 | 0.8725281 | 0.7295837 | 67108864 | 0.187561 | 0.9171448 |
| 40 | 42 | 0.9851074 | 0.9240723 | 50331648 | 0.0670166 | 0.9910889 |
| 40 | 43 | 0.9893188 | 0.9260864 | 100663296 | 0.0657959 | 0.9918823 |
| 40 | 44 | 0.9932251 | 0.9173584 | 100663296 | 0.07366943 | 0.9910278 |


### Individual Feature-State Transitions

Saved featurearrays share1361206trainingresidues/5136proteins, tuple6 caches andwholeprotein specialexclusion. Inactive0,rare1–9,supported>=10. Alladjacent plus67→268,first→final andminimum→final transitions are computed. H2 supported: recoveredactivity predominantly supported. Grossreactivation andnet activechange differ; feature indices track withinoneinitialization only. Persistent inactivity/support, repeatedchanges,new support andlosses retained.

| trial | seed | gross_reactivated67_final | net_active_change67_final | recovered_supported | recovered_supported_fraction | persistent_inactive | persistent_supported | repeated_state_changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 42 | 6593 | 5737 | 6445 | 0.9775519 | 245 | 18036 | 10902 |
| 140 | 43 | 7088 | 6400 | 6898 | 0.9731941 | 198 | 18440 | 10767 |
| 140 | 44 | 6869 | 6146 | 6718 | 0.9780172 | 182 | 18521 | 10824 |
| 40 | 42 | 907 | 840 | 901 | 0.9933848 | 0 | 13424 | 1973 |
| 40 | 43 | 973 | 913 | 970 | 0.9969168 | 3 | 13359 | 2012 |
| 40 | 44 | 1115 | 1052 | 1109 | 0.9946188 | 2 | 13476 | 2013 |


### Activation Concentration Dynamics

H4 supported acrossall6: utilization rises fromitsmeasuredminimum whiletop1% massshare rises andinverse-Simpson effectivecount falls. Top5% shares,prevalence andconditionalmagnitude quantiles retained. Moreobservedactivefeatures doesnot implymoreeffectiveorsemanticdiversity. Established effectivecount=1/sum(p²), notentropy exponent; aninitialimplementationusedthewrongdefinition andwasrejected before conclusions, preservedlocally andregeneratedfromsavedarrays. Seed42exactlyreproduces historicalconcentration.

| trial | seed | top1pct_mass_at_min | top1pct_mass_final | effective_at_min | effective_final |
| --- | --- | --- | --- | --- | --- |
| 40 | 42 | 0.2515238 | 0.3036494 | 1573.356 | 1196.989 |
| 40 | 43 | 0.2843269 | 0.3069685 | 1308.756 | 1178.639 |
| 40 | 44 | 0.2811709 | 0.3029174 | 1322.245 | 1195.42 |
| 140 | 42 | 0.3277813 | 0.3553304 | 1425.119 | 1231.36 |
| 140 | 43 | 0.3323328 | 0.3595814 | 1435.409 | 1250.093 |
| 140 | 44 | 0.3327879 | 0.3572323 | 1403.585 | 1232.62 |


### Within-Trajectory Feature Geometry

Comparisons67→268,134→268 andminimum→final, withsame-indexdecoder/encoder cosines,normchanges andzero-norm exclusions. Reactivated meansinactiveatthatcontraststart andactiveatendpoint; no crossseedID assumption. Decoderreactivatedmedian134→268≈.053–.068 versuspersistentsupported≈.933–.944 acrossall6. This reproducesgeometricdrift, notrecoveryofaknownconcept. Rare-to-supported andsupported-to-inactive groupsincluded; emptygroups remainmissing.

| trial | seed | group | n_features | cosine_median | norm_change_median |
| --- | --- | --- | --- | --- | --- |
| 140 | 42 | reactivated | 2858 | 0.06723903 | 6.228554e-05 |
| 140 | 42 | persistent_supported | 18036 | 0.9328448 | -1.342705e-05 |
| 140 | 43 | reactivated | 3015 | 0.06495301 | 5.504246e-05 |
| 140 | 43 | persistent_supported | 18440 | 0.932965 | -1.998464e-05 |
| 140 | 44 | reactivated | 2679 | 0.06793344 | 6.171009e-05 |
| 140 | 44 | persistent_supported | 18521 | 0.9340956 | -1.635159e-05 |
| 40 | 42 | reactivated | 574 | 0.05802988 | 0.0001434994 |
| 40 | 42 | persistent_supported | 13424 | 0.944465 | -4.30744e-05 |
| 40 | 43 | reactivated | 641 | 0.05347332 | 0.0001496756 |
| 40 | 43 | persistent_supported | 13359 | 0.9420955 | -4.99188e-05 |
| 40 | 44 | reactivated | 679 | 0.05536826 | 0.0001349802 |
| 40 | 44 | persistent_supported | 13476 | 0.9428276 | -4.2524e-05 |


### Cross-Seed Correspondence Protocol

Prespecified primary6withinconfigurationpairs (42/43,42/44,43/44 for140and40). Signed unitdecodercolumncosine, exact512query×4096candidatetiles,FP32/TF32off,lowestcandidateindex ties,top2gap<.02ambiguity, thresholds.8/.9/.95. No full32Ksquarematrix. Isotropic dimension/widthmatched androtated-targetGram-preservingnulls werefrozenbeforeoutcomes. Anadditional shared-coordinate momentGaussian null was frozen as explicitlyEXPLORATORY afterprimaryresults. Allnullresultsretained, no favorablemodelselection. Unequal-widthsecondaryinterface validatedsynthetically butsubstantivecrossconfigurationmatching NOTRUN. CrossseedencoderNN matching NOTRUN; withintrajectoryencoderdrift isseparate.


### Cross-Seed Geometric Correspondence

Realnearest similarities exceedallreportednulls; reciprocalmatching andambiguity aremeasured. Acrosspair/direction means,140actualcos≈.538 versusisotropic.209/rotated.208/exploratorymoment.240;40actual≈.589 versus.201/.200/.233. Reciprocalfractions≈.617/.680, notcompletebijection. Only~13.1%/~17.6%queries reachcos>=.8. Nulls addresswidth/extremevalues; rotationpreserves targetGram butnotsharedcoordinateframe; momentGaussian matchesmoments beforerenormalization butnothigherorderstructure. Noempiricalbiologicalunrelateddictionarycontrol, semanticequivalence oruniversalityclaim.

| trial | kind | mean_cosine | reciprocal_fraction | fraction_ge0.8 | ambiguity_fraction_gap_lt02 |
| --- | --- | --- | --- | --- | --- |
| 40 | EXPLORATORY_coordinate_moment_matched | 0.2331858 | 0.4667969 | 0 | 0.7717183 |
| 40 | actual | 0.5886766 | 0.6797892 | 0.1756694 | 0.1106873 |
| 40 | isotropic_width_matched | 0.2009507 | 0.4991862 | 0 | 0.8132629 |
| 40 | rotated_target_Gram_preserved | 0.2000839 | 0.4685059 | 0 | 0.8159485 |
| 140 | EXPLORATORY_coordinate_moment_matched | 0.2402956 | 0.4566345 | 0 | 0.7913513 |
| 140 | actual | 0.5378622 | 0.6165466 | 0.1309204 | 0.1833903 |
| 140 | isotropic_width_matched | 0.2090056 | 0.4997152 | 0 | 0.8246206 |
| 140 | rotated_target_Gram_preserved | 0.2078484 | 0.4609884 | 0 | 0.8291626 |


### Activation Correspondence Methodology and Results

COMPLETE boundedinternalpilot, notexternalconfirmation. Same frozen-normalized tuple6states for64cached benignproteins;32development8502residues and32assessment8471residues, clusterdisjoint. Geometricmatching usesnoactivationdata; alternativecontrols chosenfromdevelopmentprevalence beforeassessment. Bothfeaturesneed>=10assessmentfirings andnonzerovariance; allunassessablematches counted. Actualassessablecounts~4168–4266/32768 and4760–4841/16384. Oncommonassessablepairs, geometricmeanPearson~.511–.539 versuscontrols~.0017–.0034. Geometry/activationSpearman amongactualeligiblepairs~.696–.712. Cooccurrence,Jaccard,conditionalcosine,top10positionoverlap andtokenhalf stability retained. Thesearemodel-pairdescriptors, notindependentfeature-replicate inference orsemanticlabels. Manyfeaturesremainunassessable.

| trial | seed_a | seed_b | kind | eligible_matches | unassessable_matches | common_eligible_n | pearson_common_mean | geometric_activation_spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 140 | 42 | 43 | geometric_match | 4266 | 28502 | 1906 | 0.5254529 | 0.7078469 |
| 140 | 42 | 43 | development_prevalence_control | 2500 | 30268 | 1906 | 0.002767538 | 0.02927772 |
| 140 | 42 | 44 | geometric_match | 4170 | 28598 | 1917 | 0.5348823 | 0.7088736 |
| 140 | 42 | 44 | development_prevalence_control | 2457 | 30311 | 1917 | 0.003434329 | -0.01544257 |
| 140 | 43 | 44 | geometric_match | 4168 | 28600 | 1897 | 0.538527 | 0.7123056 |
| 140 | 43 | 44 | development_prevalence_control | 2443 | 30325 | 1897 | 0.002414292 | -0.04637415 |
| 40 | 42 | 43 | geometric_match | 4763 | 11621 | 1999 | 0.5193527 | 0.6966892 |
| 40 | 42 | 43 | development_prevalence_control | 2348 | 14036 | 1999 | 0.002530283 | 0.03408532 |
| 40 | 42 | 44 | geometric_match | 4760 | 11624 | 2396 | 0.527029 | 0.7023713 |
| 40 | 42 | 44 | development_prevalence_control | 2996 | 13388 | 2396 | 0.002013134 | 0.005125446 |
| 40 | 43 | 44 | geometric_match | 4841 | 11543 | 2497 | 0.5106994 | 0.6958682 |
| 40 | 43 | 44 | development_prevalence_control | 3043 | 13341 | 2497 | 0.001724811 | 0.02788663 |


### Sequence-Level Behavioral Consistency

Acrossseedpairs, NLLrankSpearman≈.892–.918 andPearson≈.974–.987; difficultproteins tendtoremaindifficult. Top26-of256errorproteinsetJaccard≈.793–.857. Perproteinmean/sampleSD forNLL,absoluteΔNLL,KL,top1 andNMSE retainall256proteins; upper tailsareplotted ratherthanexcluded. Mean-overseedconfigurationdifferences includeheterogeneousproteins; nocausesinferred.

| trial | seed_a | seed_b | pearson | spearman | top10pct_jaccard |
| --- | --- | --- | --- | --- | --- |
| 140 | 42 | 43 | 0.97937 | 0.8919118 | 0.8571429 |
| 140 | 42 | 44 | 0.9741101 | 0.8983434 | 0.7931034 |
| 140 | 43 | 44 | 0.9811984 | 0.9090002 | 0.8571429 |
| 40 | 42 | 43 | 0.9836661 | 0.8969 | 0.8571429 |
| 40 | 42 | 44 | 0.9870195 | 0.9178109 | 0.7931034 |
| 40 | 43 | 44 | 0.9843037 | 0.8954817 | 0.8571429 |


### Updated Reference Model Roles

Retaintrial140asprimaryconventionalfidelityconfiguration,trial40ashighutilizationcontrast,trial150asdense singlediagnostic. Preserve seed42historicalcheckpointidentities; no bestseedreplacement. Versionedreplicated_reference_manifest.json recordsall6primarycheckpoints plusseparatedense150, exactSHAs/configs/norm/corpus/backbone andoriginalfrozenfingerprints. Originalreference lockunchanged.


### Production Qualification

Technicalqualification aftermetadatarepair isdistinctfromscientificproductionqualification. All6primarymodels haveL0within16–32 andEV>=.95, buteach failsmeanNLL,upperNLLCI,KL andtop1requirements. Trial140also failsfinalutilization/inactivity;40passesdictionarycoverage. Threeinitializationscompleted, finalindependentbenignconfirmationNOTRUN. Everyindividualcriterion retained; averagingnevererasesindividualfailure. Dense150remainsdiagnosticonly.

| trial | seed | criterion | observed | target | status |
| --- | --- | --- | --- | --- | --- |
| 140 | 42 | mean_relative_nll | 5.629018 | 5 | FAIL |
| 140 | 42 | KL | 0.1334951 | 0.05 | FAIL |
| 140 | 42 | top1 | 0.7743033 | 0.85 | FAIL |
| 140 | 42 | final_utilization | 0.914978 | 0.95 | FAIL |
| 140 | 42 | independent_seeds | 3 | 3 | PASS |
| 140 | 42 | independent_confirmation | — | — | NOT RUN |
| 140 | 43 | mean_relative_nll | 5.667227 | 5 | FAIL |
| 140 | 43 | KL | 0.1330263 | 0.05 | FAIL |
| 140 | 43 | top1 | 0.7722515 | 0.85 | FAIL |
| 140 | 43 | final_utilization | 0.9111328 | 0.95 | FAIL |
| 140 | 43 | independent_seeds | 3 | 3 | PASS |
| 140 | 43 | independent_confirmation | — | — | NOT RUN |
| 140 | 44 | mean_relative_nll | 5.558453 | 5 | FAIL |
| 140 | 44 | KL | 0.1339673 | 0.05 | FAIL |
| 140 | 44 | top1 | 0.7721956 | 0.85 | FAIL |
| 140 | 44 | final_utilization | 0.9171448 | 0.95 | FAIL |
| 140 | 44 | independent_seeds | 3 | 3 | PASS |
| 140 | 44 | independent_confirmation | — | — | NOT RUN |
| 40 | 42 | mean_relative_nll | 6.611595 | 5 | FAIL |
| 40 | 42 | KL | 0.1404686 | 0.05 | FAIL |
| 40 | 42 | top1 | 0.7677206 | 0.85 | FAIL |
| 40 | 42 | final_utilization | 0.9910889 | 0.95 | PASS |
| 40 | 42 | independent_seeds | 3 | 3 | PASS |
| 40 | 42 | independent_confirmation | — | — | NOT RUN |
| 40 | 43 | mean_relative_nll | 6.649314 | 5 | FAIL |
| 40 | 43 | KL | 0.1410184 | 0.05 | FAIL |
| 40 | 43 | top1 | 0.7651272 | 0.85 | FAIL |
| 40 | 43 | final_utilization | 0.9918823 | 0.95 | PASS |
| 40 | 43 | independent_seeds | 3 | 3 | PASS |
| 40 | 43 | independent_confirmation | — | — | NOT RUN |
| 40 | 44 | mean_relative_nll | 6.575815 | 5 | FAIL |
| 40 | 44 | KL | 0.1399467 | 0.05 | FAIL |
| 40 | 44 | top1 | 0.7668703 | 0.85 | FAIL |
| 40 | 44 | final_utilization | 0.9910278 | 0.95 | PASS |
| 40 | 44 | independent_seeds | 3 | 3 | PASS |
| 40 | 44 | independent_confirmation | — | — | NOT RUN |


### Behavior-Aware Methodological Readiness

GateZPARTIAL. Earlierfixedweightserial/padded/equallengthrepeats0 andidentity0verifiedfromactualoutputs; layoutdifferencespersistwithoutpadding. Earlier8vs4restore4 model/Adam/RNG/order/loss0verified. Serialcanonicalconvention andonce-per-stepversusper-forwardprojection remainexplicitfactors. Futurecomparison protocol prepared: matchedMSE versusMSE+.1alignedKL withsameinitialization,exposures,optimizer,execution/masks/projection, development-only selection anddisjointbenignassessment. Futurefirstpilotbounded8steps/tworeferences withstopcriteria; substantialbudgetneedsauthorization. Nopredictiveobjectivesuperiorityclaim.


### Observational Interpretability Readiness

GateAAPARTIAL. Newexplicitstates distinguishverifiedpositive,verifiednegative,unknown,missing andambiguous. Onlyindependentlyverifiedbinarylabelsenterassociation; absentcrossrefisnotnegative. Localizationrequirescoordinateconvention/source/evidence/sequenceversion andverifiedresidue↔CLMtokenmapping, neversequencefamilylabels expandedtoresidues. Existingfamilycrossrefs lackvettednegatives/localitycontracts; reusedinternaldata notindependentconfirmation. Minimum10positive/10verifiednegative,clusterdisjointroles,BHprespecifiedtests,selection-onlythresholdsandmatchednative/PCA/randombaselines remainrequirements. No newsemanticassociation orcausalfeatureinterpretation.


### Scientific Validation Gates

Preserve A–AA definitions/scopes. VnowPASSforcompletion/integrity only; YPASSaugmentedversionedlock. ABPARTIALoverallwithgeometriccorrectnessPASS andboundedactivationpilotcomplete; observationalsemanticsNOTRUN. Q/Fblocked,WNOTRUN,Z/AAPARTIAL. ExistinghistoricalsourcefingerprintPASS pertainsoriginalrun; postcampaignsourcecorrectiondoesnotrewriteit.

| gate | status | evidence |
| --- | --- | --- |
| A | PASS | Inherited scoped evidence: Retained verified tuple6=block5out/block6in and live/cache equivalence |
| B | PASS | Inherited scoped evidence: Exact identity in new paired validation and isolated backend fixture |
| C | PARTIAL | Allsixsparsepoints>5%; originaldense150pointpass remainsdiagnostic only. |
| D | PASS | Inherited scoped evidence: Signed next-token scoring retained; new analytical differentiable KL alignment test passes |
| E | PARTIAL | Inherited scoped evidence: Cluster-disjoint internal data; no untouched external confirmation |
| F | BLOCKED | No semantic,causalcontrol orfunctionalvalidation. |
| G | PASS | Inherited scoped evidence: Paired same-process protocol retained; strict cross-process backbone equality unresolved |
| H | PASS | Inherited scoped evidence: Prior matched conventional controls retained within old training-domain scope; new-domain baselines NOT RUN |
| I | PASS | Inherited scoped evidence: Completed equal-token bounded screening reconciles; not convergence |
| J | PARTIAL | Reproducedsupportrecovery andhighermassconcentration; notsemanticdiversity. |
| K | PARTIAL | Initializationreplication complete; independentfinalconfirmation NOTRUN. |
| L | PASS | Inherited scoped evidence: Frozen study read-only; all records/checkpoint hashes reconcile |
| M | PASS | Historical scopedlauncher evidence retained; newisolatedfreshlauncher closedstdin/SIGTERM/resume validated. |
| N | PASS | Inherited scoped evidence: Frozen conservative benign corpus and boundaries retained; preferred scale not met |
| O | PASS | Inherited scoped evidence: Prior cache provenance/integrity retained; no new extraction or payload changes |
| P | PARTIAL | Diminishing per-token NLLreturns reproduced inall6; no mathematicalconvergence proof. |
| Q | BLOCKED | Everyprimaryseed failsmean/upperNLL,KL,top1requirements;140alsofinalutilization. No finalconfirmation. |
| R | PASS | Inherited scoped evidence: 200 source records/objectives/constraints/checkpoints reconcile;0 discrepancies |
| S | PASS | Inherited scoped evidence: Five contrasting finalists frozen before new training outcomes |
| T | PASS | All5final state/sample-stream audits; fresh6stepGPU stop/resume exactmodel/Adam/sampler/RNG; separateCPU historicalprefixparity. |
| U | PARTIAL | All3seed trajectories characterized through268M;140seed44finalKL rises andNLLbenefitCIspanszero; noautomatic536M. |
| V | PASS | Prespecified4freshreplicas/28milestones/sample-stream/provenance/checkpointaudit pass; tested3-seeddescriptive performance only, notproductionqualification or all-initializationrobustness. |
| W | NOT RUN | Reserved368outcomes untouched. |
| X | PASS | Historical268Mdecision preserved and stagecompleted. Doesnotauthorize536M. |
| Y | PASS | Original140/40/150 seed42identities unchanged; versionedreplicatedmanifest adds allsix references withoutbestseedselection. |
| Z | PARTIAL | Existing boundedidentity/recovery/gradientpasses retained; batchingwithoutpadding andprojectionpolicyfactor unresolved; no newtraining. |
| AA | PARTIAL | Annotationstate/coordinatecontracts prepared; vettednegative/localitydata andindependentconfirmation notestablished. |
| AB | PARTIAL | Geometricmatchingcorrectness PASS (exact signedblockwise/permutation/ties); realgeometricrecurrence measured; activationmethodvalidated andboundedinternalheldoutpilotCOMPLETE; insufficientactivityformanyfeatures; semantic/externalcorrespondence NOTRUN. |


### Publication-Quality Figures

SixnewfocusedfiguresPDF+300dpiPNG, onecanonicalmanifest incompactsummary; noSVGorplot-dataCSVduplication. PrimaryREADMEfigures1/2/3; geometric/activation/sequence evidence4/5/6. Earlier15-figure suiteunchanged. Figure5isactualboundedheldoutinternaldata, notfabricatedplaceholder. Plotcommand `python -m analysis.sprint6b_figures` readscompacttablesdirectly, withhistoricaldense150fromSprint6A.

| figure_number | title | status | source_tables |
| --- | --- | --- | --- |
| 1 | reproducible_behavioral_convergence | COMPLETE | results/summaries/sprint6b_independent_replication/seed_checkpoint_metrics.csv;results/summaries/sprint6b_independent_replication/final_seed_metrics.csv;results/summaries/sprint6b_independent_replication/between_seed_summary.csv |
| 2 | reproducible_dictionary_formation | COMPLETE | results/summaries/sprint6b_independent_replication/dictionary_utilization_summary.csv;results/summaries/sprint6b_independent_replication/feature_recovery_summary.csv |
| 3 | fidelity_dictionary_tradeoff | COMPLETE | results/summaries/sprint6b_independent_replication/final_seed_metrics.csv;results/summaries/sprint6b_independent_replication/../sprint6a_conventional_final/checkpoint_metrics.csv |
| 4 | cross_seed_geometric_correspondence | COMPLETE | results/summaries/sprint6b_independent_replication/cross_seed_geometry_summary.csv;results/summaries/sprint6b_independent_replication/cross_seed_geometry_quantiles.csv |
| 5 | heldout_activation_correspondence | COMPLETE | results/summaries/sprint6b_independent_replication/activation_correspondence_summary.csv;results/summaries/sprint6b_independent_replication/activation_correspondence_quantiles.csv;results/summaries/sprint6b_independent_replication/geometric_activation_bins.csv |
| 6 | sequence_behavioral_reproducibility | COMPLETE | results/summaries/sprint6b_independent_replication/per_protein_seed_summary.csv;results/summaries/sprint6b_independent_replication/sequence_consistency_summary.csv;results/summaries/sprint6b_independent_replication/configuration_comparison.csv |


### Compact Canonical Summaries

Singleauthoritativecompactdirectory `results/summaries/sprint6b_independent_replication/`. Localrawper-featuremaps,codes/checkpointsremainignored. Onecanonicaltableperscientificresult; auxiliaryquantile/bin tables supportcheckpoint-freefigures. Newnarrow.gitignoreexceptions onlyCSV/JSON/README. Noforce-add/deletionofhistoricalsummaries. READMEdocumentsestimands,sampling,nulls,resource/interpretationlimits andcommands.


### Repository Documentation Updates

MainREADMEupdatedafterauditPASS with exactly3findings and3newprimaryfigures. Newdocsprovidecurrentstatus,methodology,reproducibility,resultsindex andexplicitcleanup-handoff. Separateunmergeddocumentationworktree/branch preserved; no automaticmerge,push,commit orstructuralmoves. No historicalreportrewritten.


### Code Changes

New analysis.replication_statistics andanalysis.dictionary_correspondence providevalidatedreusablehelpers. NewSprint6Banalysis/geometry/activation/supplement/figures/covariancenull/finalize modules composeexistingloaders/pairedbootstrap/dictionaryhelpers. Newtopk_sae.sweeps.cumulative validatescumulativefiringaccounting; oneexisting evaluatorlineusesit. Existingqualify() andthresholds untouched. Tests,testedmasks/loadersemantics andoldlaunchersremainconsistent.


### Regression Tests and Warnings

Baseline143passed/23warnings; focused17passed/2warnings; final160passed/23warnings. Executed`PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q` andfocusedtests/test_sprint6b.py.17newcases covermetadatarepair/missing/inconsistent/nonfinite/width, sampleSD/conditionalbootstrap, schedule/gross-versusnet, signedpermutation/blockwise/reciprocity/ties/unequalwidth/nullreproducibility, activitysupport/constants/sparse-versusdense/panelseparation andinverse-Simpsondefinition. Existingprovenance/append-only/restoretests retained. UpstreamAMPdeprecations/OptunaexperimentalAPI/manualheartbeatwarnings unsuppressed. Initialaudit/statisticsattemptfailedonschemaassumption(dead_feature_fractionversusactualvalidation_dictionary_utilization); narrowmatchingtestsfoundargsortstable keyword-onlyAPI. Fixedbothwithoutchangingrawdata. Effective-massdefinitionerrorrejectedandregeneratedfromsavedarrays; firstattemptsyntaxerrorfixedbeforeexecution. Failedlogs/initialrejectedtable retained. Noexperimentreruntoobtainfavorableoutcome.


### Computational Resources

ColtraneGPU7UUIDGPU-5fbc02bc-7a1b-5150-fbef-222b4714867c,L40S,environment/occupancy/schedulerpolicycheckedbyexistinghardwarehelper beforeeachsequentialboundedGPUtask. Nootheruserdeviceused,nocoincidentlargejobs,noenvironmentchanges. Geometrypeak~.35GiB;activation~.81GiB; sixSAEsoneatatime,no backboneextraction. Allaudits/statistics/plots/testsCPU; successfulaudit/statisticsrun~51.76s. Trainingruntime10243.108s ismeasured, notoldprojection. Resourcelimits600sprimary/activation,180sexploratorynull respected.

| task | seconds | peak_gpu_bytes | status |
| --- | --- | --- | --- |
| geometry | 11.57034 | 377487872 | COMPLETE |
| covariance_null_exploratory | 8.456707 | 272629760 | COMPLETE_EXPLORATORY |
| cached_activation_pilot | 23.09707 | 866899968 | COMPLETE_BOUNDED_INTERNAL_PILOT |


### Remaining Limitations

Threeinitializationsimprecise; fixeddataorder/corpus/internalreusedcohort; noexternalconfirmation. Nodecoderfeatureidentityassumption, nosemanticlabeling/universality/splitting/absorptionclaim. Activationpilotlimitedto64proteins;most32Kfeaturesunassessable atsupportthreshold. NullGaussianmomentsnotcompletehigher-ordercontrols; noempiricalbiologicalunrelateddictionarycontrol orcrossseedencoderNNanalysis. Snapshotminimaaremeasuredonly. Unsavedlogits/masks preventretrospective exacttensorclaims. LatestchecksrestoredCPUwithpriorGPUrecoveryscope, notrerunfullGPUtraining. Oldsourcefingerprintcontracts intentionallyunchangedaftermetadatafix; futurelaunchneedsnewreadiness. Reserved368,536M,AuxK/newsweep andsubstantialbehaviortrainingNOTRUN.


### Prioritized Research Recommendations

1. Reviewqualifiedreplicationandcorrespondenceresults; retainlockedseed42references.
2. Nextscientificallyuseful experiment: explicitlyauthorized boundedmatchedbehavior-preservationpilot undercanonicalserialexecution, withdecoderprojectionpolicycontrolled andheldoutbenignassessment, beforeanysubstantialtraining. Do nottuneonreused256validation.
3. Expandactivityassessmentonlyafterresource/supportreview, thenestablishannotationnegative/localitycontracts andmatchedrepresentationbaselines.
4. Independentlyconfirmfidelityonlyaftercandidate/protocolfreeze; noautomatic536M orcausalpromotion.


### Artifact Manifest

`manifests/experiment_manifest.json`, `artifact_manifest.csv` andhistoricalbefore/after/integrity inventories recordactualstates,commands,software/hardware,inputs/outputs,failures andpreservation. Canonicalfigure_manifest.csv issolefiguremanifest. Historicalreports/canonicaldata/checkpoints remainunchangedexceptappend-onlytodayreport; authorizedexisting-sourcecorrection isexplicitlylisted. No commit/push.


### Sprint6B closing validation and readable handoff

The final suite now passes **161 tests with23 unsuppressed warnings**, including **18 Sprint6B tests**. The added integration regression regenerates all six figures in a temporary directory using only compact committed-style sources, with GPU visibility disabled, and verifies bit-identical PNG output. PDF metadata timestamps are not treated as scientific changes. The final figure layout was visually reviewed and refined for readable labels; no plotted values changed. Earlier160-test counts above describe the preceding test stage.

The independent campaign audit passed for all four fresh runs and all28 milestones. Corrected technical qualification is PASS; production qualification remains BLOCKED. The missing metric was cumulative optimizer-history inactivity, not final-snapshot inactivity. Its reconstruction uses saved integer firing counts and changes no training result. The evaluator fix is small and postdates the completed writer and original source-fingerprint audit. Original raw metrics, checkpoints and readiness manifests were not rewritten.

Across the three tested seeds, trial140 has mean relative NLL degradation5.618233% (sampleSD.055183 percentage points), KL.1334962, and utilization91.4419%. Trial40 has6.612241% (SD.036754), KL.1404779, and utilization99.1333%. Trial140’s conditional mean NLL advantage is.994009 points, with a whole-cluster95% interval.787212–1.214217, preserving all six model outcomes per resampled protein. This interval is conditional on these models, not an estimate over all possible initializations.

All six dictionaries decline in measured utilization and recover. Gross inactive67M-to-active268M counts are6593/7088/6869 for trial140 seeds42/43/44, and907/973/1115 for trial40. Supported recoveries are6445/6898/6718 and901/970/1109, respectively. Utilization rises while top1% activation-mass share rises and the established inverse-Simpson effective count falls. More active slots therefore do not establish more effective or semantic diversity.

Exact signed blockwise matching finds partial geometric recurrence: average nearest-neighbor cosine is approximately.538 for trial140 and.589 for trial40. Primary isotropic/rotated-target null means are around.20–.21. The additional **exploratory** shared-coordinate moment-matched Gaussian null gives approximately.240/.233; it was frozen after primary outcomes and is not retroactively confirmatory. Only about13.1%/17.6% of queries exceed cosine.8. Nulls do not establish biological semantics or universal features.

The bounded cached activation pilot used32 correspondence-development proteins and32 disjoint assessment proteins,8502/8471 residues. On common assessable pairs, geometric-match mean activation Pearson correlation is approximately.511–.539, versus.0017–.0034 for development-prevalence controls. Most32K features lack sufficient assessment support; every such exclusion remains counted. This is internal representation correspondence, not external or semantic confirmation. No backbone extraction or SAE training was performed.

Negative and unresolved findings remain explicit: trial140 seed44’s final-stage NLL benefit interval includes zero and its KL increases; sparse models still fail behavioral production targets; native scalar NLL drift does not establish logit equality; batching discrepancies and decoder-projection policy keep GateZ PARTIAL; missing vetted negative/localization annotations and independent data keep GateAA PARTIAL. GateV passes campaign completion/integrity, GateY remains PASS, GateAB is PARTIAL overall, GateW is NOT RUN, and GatesQ/F remain BLOCKED.

The next recommended experiment is a separately authorized, bounded matched behavior-preservation pilot under canonical serial execution with projection policy controlled and a disjoint benign assessment panel. No automatic536M continuation, Optuna sweep, AuxK training, reserved368 evaluation, substantial behavior-aware campaign or causal promotion was launched.

The main README retains exactly three findings and references the new primary figures1–3. The separate documentation-consolidation worktree and unmerged branch remain preserved. All raw feature/matching intermediates stay local; `results/summaries/sprint6b_independent_replication/` is the single canonical compact numerical source. Historical preservation is checked against the before inventory, with explicit scope for full hashes versus large-file metadata. This report was updated append-only; no commit or push occurred.

### Sprint6B final support, tails and integrity checks

The final-code suite passes161 tests with23 warnings; focused tests pass18 with2 warnings. All six source evaluations were explicitly checked to have identical protein-key order before the conditional mean-over-seeds calculation. The implementation now fails closed if that ordering contract is violated. Sequence-tail and configuration-case summaries are reproducibly generated by `analysis.sprint6b_supplement.sequence_summaries()`.

Final per-protein95th-percentile NLL degradation is22.17–22.76% across trial140 seeds and23.68–25.89% across trial40 seeds; maxima are70.26–73.02% and77.61–86.40%. Trial140 has lower mean-over-seeds degradation on192/256 proteins, not all proteins. Twenty proteins improve relative to native under140 while worsening under40; three show the reverse. Mean-over-seeds protein difficulty ranks correlate at Spearman.9552 across configurations. These are descriptive cases without inferred biological causes.

A separately versioned secondary unequal-width matching specification is PREPARED/NOT RUN; no forced bijection or causal width interpretation is permitted. The main six within-configuration comparisons remain the measured cross-seed result. Final documentation links resolve, compilation and diff-whitespace checks pass, and all3898 historical inventory checks pass with the stated full-hash/large-file-metadata scope. No automatic commit, merge, push or additional training was performed.
