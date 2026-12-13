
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
