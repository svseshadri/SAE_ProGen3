"""Append measured Sprint5B report and finalize isolated reproducibility manifests."""
from pathlib import Path
import json,hashlib,subprocess
import pandas as pd
from topk_sae.sweeps.study_state import atomic_json
from topk_sae.sweeps.continuation import sha256_file
from topk_sae.sweeps.finalization import append_once
BASE=Path('results/20261211/sprint5b');REPORT=Path('project_reports/PROJECT_UPDATE_121126.md');FIG=Path('figures/20261211/sprint5b');SUMMARY=Path('results/summaries/training_convergence_67m')


def table(f):
    lines=['| '+' | '.join(map(str,f.columns))+' |','|'+'|'.join(['---']*len(f.columns))+'|']
    for row in f.itertuples(index=False,name=None):lines.append('| '+' | '.join((f'{x:.7g}' if isinstance(x,float) else str(x)).replace('|','/') for x in row)+' |')
    return '\n'.join(lines)


def integrity():
    before=json.loads((BASE/'manifests/historical_before.json').read_text());errors=[]
    for name,old in before.items():
        p=Path(name)
        if not p.exists():errors.append({'path':name,'issue':'missing'});continue
        if p==REPORT:
            if hashlib.sha256(p.read_bytes()[:old['bytes']]).hexdigest()!=old['sha256']:errors.append({'path':name,'issue':'original prefix changed'})
        else:
            st=p.stat()
            if st.st_size!=old['bytes'] or st.st_mtime_ns!=old['mtime_ns']:errors.append({'path':name,'issue':'size/mtime changed'})
            if old.get('sha256') and sha256_file(p)!=old['sha256']:errors.append({'path':name,'issue':'SHA changed'})
    result={'status':'PASS' if not errors else 'FAIL','historical_paths':len(before),'changes':errors,'report_original_prefix_bytes':before[str(REPORT)]['bytes'],'report_original_prefix_sha256':before[str(REPORT)]['sha256'],'large_payload_policy':'Existing verified metadata/checkpoint hashes plus unchanged size/mtime; no redundant enormous activation rehash'}
    atomic_json(BASE/'manifests/historical_after.json',result)
    if errors:raise RuntimeError(errors)
    return result


def main():
    m=pd.read_csv(BASE/'histories/checkpoint_metrics.csv');latest=m[m.cohort.eq('validation')&m.tokens.eq(67108864)];before=m[m.cohort.eq('validation')&m.tokens.eq(33554432)];effects=pd.read_csv(BASE/'paired/paired_checkpoint_changes.csv');dictionary=pd.read_csv(BASE/'dictionary/dictionary_utilization_summary.csv');lineage=pd.read_csv(BASE/'dictionary/feature_lineage_summary.csv');tails=pd.read_csv(BASE/'paired/sequence_tail_summary.csv');dev=pd.read_csv(BASE/'paired/development_checkpoint_changes.csv');runtime=pd.read_csv(BASE/'protocols/next_stage_runtime_projection.csv');audit=json.loads((BASE/'audit/campaign_audit.json').read_text());behavior=json.loads((BASE/'behavior_aware/feasibility.json').read_text());nextstage=json.loads((BASE/'protocols/next_stage_readiness.json').read_text());decision=json.loads((BASE/'protocols/subsequent_budget_decision.json').read_text());figures=pd.read_csv(FIG/'figure_manifest.csv')
    finaltests=(BASE/'logs/pytest_after_final.log').read_text();assert '118 passed, 23 warnings' in finaltests
    assert '19 passed, 2 warnings' in (BASE/'logs/pytest_focused_final.log').read_text()
    h=integrity()
    for p in SUMMARY.iterdir():assert subprocess.run(['git','check-ignore','-q',str(p)]).returncode==1,p
    assert subprocess.run(['git','check-ignore','-q','results/20261211/sprint5/convergence/trial_0140/latest.pt']).returncode==0
    gates=pd.read_csv('results/20261211/sprint5/manifests/scientific_gates.csv')
    updates={'C':('FAIL','All latest meanNLL>5%;150dense and118L0upper violation also fail eligibility'), 'J':('PARTIAL','All snapshots/transitions audited;140/40 lose utilization,38improves;no combined quality success'), 'M':('PASS','Existing launcher previously tested; source/design hashes and idle-GPU/lock/restore preflight retained for134M'), 'P':('PARTIAL','Actual doubling improves paired validation means; budget adequacy/plateau not established'), 'Q':('BLOCKED','MeanNLL/KL/top1 fail; seeds and independent confirmation NOT RUN'), 'T':('PASS','Prior exact same-device GPU recovery retained; current five latest payloads audit/CPU restore/sample-stream pass'), 'U':('PARTIAL','Measured67.11M stage improves all five validation means; local development divergence/tails and dictionary decline; no convergence claim'), 'V':('NOT RUN','Independent expanded finalist initseeds42/43/44 prepared, budget not locked'), 'W':('NOT RUN','Reserved368 outcomes untouched; prerequisites not satisfied')}
    for gate,(state,evidence) in updates.items():gates.loc[gates.gate.eq(gate),['status','evidence']]=[state,evidence]
    gates.to_csv(BASE/'manifests/scientific_gates.csv',index=False)
    pd.DataFrame([('campaign_audit','COMPLETE','audit/campaign_audit.json'),('history_reconciliation','COMPLETE','histories/trial_NNNN_full_history.csv'),('paired_validation','COMPLETE','paired/paired_checkpoint_changes.csv'),('dictionary_lineage','COMPLETE','dictionary/feature_lineage_summary.csv'),('figures_and_compact_regeneration','COMPLETE','logs/figures_verified.log; figures/20261211/sprint5b/figure_manifest.csv'),('fourstep_behavior_fixture','COMPLETE','behavior_aware/feasibility.json; scientific statusPARTIAL'),('134M_campaign','NOT RUN','protocols/NEXT_STAGE.md; requires user authorization'),('dictionary_auxiliary_methods','NOT RUN','protocols/dictionary_methods.json; designonly'),('expanded_independent_seeds','NOT RUN','protocols/seed_replication.json'),('reserved_confirmation','NOT RUN','reserved368 outcomes not accessed'),('causal_promotion','BLOCKED','prohibited research scope')],columns=['experiment','state','evidence']).to_csv(BASE/'manifests/experiment_manifest.csv',index=False)
    code=[*Path('analysis').glob('sprint5b*.py'),Path('tests/test_sprint5b.py')];fingerprints={str(p):sha256_file(p) for p in code};fingerprints.update(json.loads(Path('results/20261211/sprint5/convergence/readiness.json').read_text())['source_sha256']);atomic_json(BASE/'manifests/source_fingerprints.json',fingerprints)
    command=(BASE/'protocols/NEXT_STAGE.md').read_text().split('```bash\n',1)[1].split('```',1)[0]
    compact_sizes=sum(p.stat().st_size for p in SUMMARY.iterdir())
    text=f'''

### Sprint 5B Executive Summary

Completed the read-only five-finalist convergence audit, source/continuation history reconciliation, paired sequence/cluster comparisons, dictionary feature-state transitions, numerical–behavioral diagnostics, and eleven publication figure sets. All five full-validation means improve after another33,554,432 tokens, but none reaches the original strict5% target. Trial140 remains best within strict sparsity but loses final dictionary support; trial40 improves most in NLL percentage points; trial38 retains high utilization. Trial150 remains dense diagnostic and trial118 is narrowly outside the L0 bound. Convergence is not established. The next134,217,728-token stage is READY, NOT LAUNCHED; seeds and reserved final confirmation are NOT RUN; causal promotion BLOCKED.

### Completed Convergence Campaign Audit

Actual inspected commit `{audit['commit']}`, initial working tree clean. Read the complete historical reports and reconciled every one of ten existing continuation milestone JSON records exactly with canonical local metrics. All five latest checkpoints reached67,108,864 tokens; all10 milestone checkpoint hashes and5latest status hashes match. Source checkpoint identities, exact configurations, normalization tensors/hash, corpus manifest hash, backbone fingerprints, seed42/dataorder42, optimizer groups/state and token/update accounting agree. Replayed every continuation batch from the original coverage sampler; every logged sample hash and final sampler state match. Every latest checkpoint restores model and optimizer state exactly on CPU; this metadata/state test does not replace prior same-device GPU trajectory tests or establish cross-device trajectory equality. All same-run identity metrics0 and hook checksPASS. Cohort accessions, source IDs/cluster identifiers, residue support and tokenL0 arrays reconcile. No duplicate, missing or reset continuation-step rows. Original screening logs are sparse observations and were not backfilled.

Actual campaign runtime **{audit['actual_campaign_wall_seconds']:.6f}s = {audit['actual_campaign_wall_seconds']/60:.3f}min**, not the earlier planning estimate. Audit artifacts: `audit/candidate_audit.csv`, `audit/checkpoint_hashes.csv`, `audit/runtime.csv`, `audit/campaign_audit.json`. Existing campaign lock is free, oldPID exited, no incomplete evaluations or failure file. Reserved final outcomes not accessed. Final campaign CUDA peak memory was not recorded; no substitute value is claimed.

### Verified 67.11M-Token Results

Each candidate evaluated on the same256proteins/256recordedclusters/67,783next-residue targets, fresh same-process native/identity for each reconstructed forward.

{table(latest[['trial_number','relative_delta_nll_pct','relative_delta_nll_ci_low','relative_delta_nll_ci_high','kl_base_to_patched','mean_l0','nmse','explained_variance','top1_agreement','final_training_corpus_dictionary_utilization']])}

The32-protein development results are separate rows/figures, not intermediate full-validation outcomes. Canonical source: `results/20261211/sprint5/convergence/trial_NNNN/evaluation_67108864/metrics.json` and matching validation_sequence_metrics.csv. The quoted expected results were verified, not hardcoded into generated results.

### Unified Training and Validation Histories

Original `training_history.csv` and `validation_history.csv` joined with continuation `training_history.csv` in separate Sprint5B files. Source histories cover first recorded optimizer update through33,554,432; continuation begins exactly sourcebudget+batch and ends67,108,864. Loss=mean square of train-normalized all-CLM activations, not residue-only raw hidden-space error. Total objective equals reconstruction loss for theseTopK/BatchTopK candidates; regularizer0. Constant learning rate, source float32SAE/bf16backbone, frozen normalization/corpus and whole-coverage sampling preserved. Exact source-specific batch sizes mean optimizer-step comparisons are not equal-token comparisons. Full local histories retain all measured rows; compact plotting tables keep all original sparse rows and deterministic≤512 actual continuation observations including endpoints, no smoothing or invented measurements.

Three distinct numerical scopes stay separate: original fixed4096activation-prefix normalized-space diagnostic; live32protein behavioral-development metrics at50.33M/67.11M; full256protein validation at33.55M/67.11M. No33.55M32-protein or50.33Mfull-validation measurements exist and none were fabricated. No retrospective GPU checkpoint evaluation was necessary. Figures label missing scope explicitly and never join different cohorts into one validation curve.

### Numerical and Behavioral Convergence

All five full-validation NMSE values decrease, EV and top1 improve, and relativeNLL/KL decrease from33.55M to67.11M. HighEV still does not imply behavioral equivalence: even140EV.953906 has6.804308%NLL degradation andKL.146615. Two matched full-validation points establish improvement, not a plateau or asymptotic threshold attainment. Original prefix/single-batch training traces cannot substitute for behavioral estimates.

On development32, trial38 NMSE improves .042292→.040844 while NLL worsens13.957878→14.153679% (+.195801pp), paired95%CI[−.588794,1.056719], inconclusive. Trial150 development NMSE slightly worsens .028394→.028515 while NLL improves7.960144→7.638590%. These local discrepancies are retained, not removed to produce monotone curves, and are not causal proof of an objective mismatch. Figure6 separates these development trajectories from full validation. Development paired effects: `paired/development_checkpoint_changes.csv`.

### Paired Checkpoint Comparisons

Join accession+source_sequence_id+cluster_id one-to-one, verify identical residue target counts, then resample whole recorded homology clusters2000times/seed42. All256sequences are one per cluster. Changes are AFTER−BEFORE; negative favors fidelity. Positive `nll_improvement_pp` is BEFORE−AFTER. Bootstrap ratios are paired per-sequence native-relative changes; no substitution of ratio-of-aggregates. These are exploratory comparisons on adaptively selected/reused validation data, not independent confirmation; no causal claims.

{table(effects[['trial_number','nll_improvement_pp','relative_nll_degradation_pct_change_ci_low','relative_nll_degradation_pct_change_ci_high','delta_nll_change','delta_nll_change_ci_low','delta_nll_change_ci_high','kl_base_to_patched_change','kl_base_to_patched_change_ci_low','kl_base_to_patched_change_ci_high']])}

Native mean drift across separate evaluation runs is−0.0000474548433nats, maxper-sequence absolute drift0.0107669830nats. Fresh paired same-process baselines were retained within each checkpoint; cross-process exact repeatability is not claimed. Paired bootstrap estimates biological-sequence variability, not numerical-run uncertainty; the baseline drift remains a limitation. Per-sequence native drift is available in the paired table.

### Marginal Training Benefit

All candidates received another33,554,432tokens. Actual additional updates depend on original batch; no optimizerreset. Runtime-adjusted values use observed candidate wall windows, including loading, checkpoint and evaluation overhead, rather than a fabricated pure training timer.

{table(effects[['trial_number','additional_tokens','additional_updates','nll_relative_reduction_pct','kl_relative_reduction_pct','nll_improvement_pp_per_million_tokens','nll_improvement_pp_per_1000_updates','nll_improvement_pp_per_minute_window','observed_candidate_window_seconds']])}

Numerical and dictionary changes are reported separately in paired_checkpoint_changes.csv. More training improves fidelity but does not predict eventual5%success; the marginal benefit differs across candidates.

### Dictionary Utilization and Feature-State Dynamics

Same full1,361,206training residues in5136proteins, fixed checkpoint parameters, whole-protein CLM inference pooling at each milestone, four specials excluded from counts. Inactive=count0;rare=1–9;supported≥10; disjoint and exhaustive. Cumulative history activity and validation non-observation remain separate. Within-trajectory feature indices follow the same parameter lineage; index equality is not evidence of unchanged semantics and is not cross-seed correspondence.

{table(dictionary[['trial_number','tokens','utilization','inactive','rare','supported','top1pct_mass_share','effective_mass_features']])}

{table(lineage)}

Trial140 loses2046net active features:4,662become inactive and2,616become active across endpoints. Trial40 loses742net;38gains159net;118gains2. Trial140 top1%-feature activation mass rises30.9671%→32.7781%, and inverse-concentration effective mass features fall1600.51→1425.12. Yet its supported≥10 fraction rises57.2021%→63.3575% while rare and totalactive fractions shrink. Thus finalutilization alone does not capture all support dynamics. Increased concentration is observed, but feature competition/absorption/redundancy/semantic explanations remain hypotheses. All adjacent and direct endpoint3×3state transitions, prevalence quantiles and active-conditional magnitude quantiles are saved. Rare+inactive may be added only because the verified categories are disjoint.

### Sequence-Level Behavioral Heterogeneity

{table(tails[['trial_number','stage','n_sequences','fraction_improved','fraction_worsened','relative_nll_degradation_pct_q0.5','relative_nll_degradation_pct_q0.9','relative_nll_degradation_pct_q0.95','relative_nll_degradation_pct_q1','fraction_degradation_gt10','fraction_degradation_gt50']])}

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

Serial versus padded objective difference **{behavior['serial_vs_padded_objective_abs_difference']:.9f}**, so exactbatching equivalence is not claimed. The fixture uses unit decoder initialization then disables per-forward projection, as the earlier gradientfixture; this differs from productiontraining and prevents using these4stepcurves as a controlled production-objective comparison. RNG states are saved/restored, but end-state RNG equality was not independently reported by this fixture; prior conventional continuation tests retain their separate exactRNGscope. No multiseed,long-run,throughputmatched or productionrecovery campaign. Status **PARTIAL**, productiondisabled. Wall{behavior['wall_seconds']:.3f}s,peak{behavior['peak_gpu_memory_bytes']/2**30:.3f}GiB. Stepmetrics/protocol/checkpoint saved only underSprint5B.

### Seed Replication Preparation

PREPARED, NOT RUN. Init42/43/44 with dataorder42 to isolate initialization effects; each independentseed is freshtraining, not a continued copy of42. Lock candidate subset/commonbudget from134M or conditionally268M evidence, plus exactsourcehyperparameters,normalization,trainmanifest,checkpointselection andevaluation before newseed outcomes. Reportallindividualseeds,mean/SD/range separately fromsequencebootstrapCI; neverchooseonlybestseed. Reserved368outcomes remain untouched untilallselection/budget/seed prerequisites locked. This internal reserved cohort is not untouchedexternalconfirmation. Full protocol:protocols/seed_replication.json.

### Scientific Validation Gates

{table(gates)}

GateUisPARTIAL for measured continuingimprovement, not PASSforconvergence. GateCFAIL,Q/F BLOCKED,V/W NOT RUN. Behavior-aware feasibility is independent of productiontraining readiness.

### Figures Generated

{table(figures[['figure_number','title','output_paths']])}

Allten requestedsets plus optimizerdiagnostic supplement: vectorPDF/SVG and300dpiPNG. Whitebackground,colorblindtrialpalette,panellabels,units anduncertainty; actualdata/commands/interpretation/limitations inmanifest. Fulltrainingloss/tokenandupdate views,distinctcohortnumericalcurves,behavioralCIs,pairedbenefit,dictionarytransitions,localdivergence,activation/sparsity,sequenceECDF/tails,qualitytradeoffs andeveryproductiontarget included. Complete principal figures regenerated successfully solely fromcompactCSV/JSON summaries, without models/checkpoints/SQLite. Plotdata deterministic actualrows; no smoothing orfabricatedmissingmeasurements.

### Code Changes

Added analysis/sprint5b_convergence.py, sprint5b_behavior.py, sprint5b_figures.py, sprint5b_protocols.py, sprint5b_summary.py and sprint5b_report.py; tests/test_sprint5b.py. Modified.gitignoreonlyfornarrowcompactsummaryexceptions; reportappendonly. Existing continuation/training/evaluation/sampler/architecture/model/submodule sources andreadiness fingerprints unchanged. Sharedrestoration,coverage,alignedKL,dictionarycategories,atomicJSON andappendOnce helpers reused.

### Tests and Reproducibility

Baseline110passed/23warnings; focused19passed/2warnings; finalcomplete118passed/23warnings. Testscover source/continuedhistoryduplicate/gap/boundary/accounting/LR/metriccontracts,identifier/residuesupportjoins,clusterbootstrap/zeroeffects,statecategories/transitions,strictproductionthresholds/margins/NOTRUNseeds,measured-pointplotdataandunequalresidueweightedlossgradients. Existing reportappend/preservation/checkpoint/RNG/architecture testsretained. No warnings suppressed; FlashAttentiondeprecatedAMPdecorators andOptunaexperimental/heartbeat noticesremain. Ask/tellheartbeats do not replaceexplicitprocess/lockchecks. Exactlogs inSprint5B/logs. `bash -n scripts/launch_sprint5_convergence.sh`PASS;compact-onlyfigure regenerationPASS;normalGittrackingcheckPASS;historicalintegrityPASS.

Commands: task-local coherentOptuna4.5 via`PYTHONPATH=$PWD/results/20261210/sprint4/runtime_packages`; interpreter`/home/svs25/.conda/envs/sae/bin/python`. `python -m analysis.statistics.convergence_statistics`; `python -m experiments.training_convergence.convergence_134m_protocols`; `python -m experiments.training_convergence.convergence_134m_summary`; `python -m experiments.training_convergence.convergence_134m_figures --from-summary results/summaries/training_convergence_67m`; `python -m pytest -q`. Shortbehaviorfixturecommand recorded inlogs/protocol,CUDA_VISIBLE_DEVICESGPU7UUID,CUBLAS_WORKSPACE_CONFIG=:4096:8,TF32off,seed42. No expensivecheckpointoutcomes rerun; noactivationextraction.

### GPU Resources and Runtime Estimates

HostColtrane,physicalGPU7UUIDGPU-5fbc02bc-7a1b-5150-fbef-222b4714867c,L40S; verifiedidle/no foreigncompute processes,~44.98GiBfree atpreflight;~895GiBdiskfree. Directexecutionauthorization/scheduler environment checkedbysharedhardwarehelper. GPUisrecheckedbylauncher,notreservedbythisreport. No nextstageprocessstarted.

{table(runtime[['trial_number','approx_tokens_per_second','observed_candidate_window_seconds','projected_training_seconds','projected_evaluation_seconds','observed_loading_IO_residual_seconds','projected_candidate_seconds']])}

Measuredcampaign25.695min;projectednextstage**{nextstage['projected_seconds_from_measured_stage']/60:.3f}min**,with20%planningheadroom**{nextstage['projected_seconds_from_measured_stage']/60*1.2:.3f}min**. Additional67,108,864tokenspercandidate. Trainingestimate subtractssavedintermediateevaluatorclocksfromactualstepintervals,includesperiodiccheckpointI/O,excludesfirstupdate; residualwindowcapturesloading/hashing/finalcheckpointoverhead. Evaluationpatternstayssame(two development/fulltrainingdictionary plus one256validation). These are projections,not measurednextstagecost. CampaignpeakmemoryNOTRECORDED;prior3.505GiBsmokeiscontextonly. Atleasttwonewretainedmilestonepayloadspercandidateplus latestatomicreplacementandlogs;20GiBfree-spaceguard. Exact payloadsizes available in checkpoint audit; no sourceweights overwritten.

### Verified Launch and Resume Commands

Notexecutedbythissprint. Exactsupportedcommand:

```bash
{command}```

Monitor`tail -f "$RUN_DIR/campaign.log"`, `cat "$RUN_DIR/status.json"`, `ps -p "$(cat "$RUN_DIR/campaign.pid")" -o pid,etime,args`, `nvidia-smi -i 7`. AfterverifyingrecordedPIDandcommandbelongtothiscampaign,`kill -TERM "$(cat "$RUN_DIR/campaign.pid")"`;waitSTOPPED/releasedlock;repeatidenticallaunchtoresumefromlatestdurablecheckpoint. Abruptfailurecanrepeatstepsafterlast60scheckpoint;futurehistoryauditmustflagduplicatesratherthansilentlydeduplicate. Source/readiness/designandGPUchecksremainmandatory. FuturemilestoneresultsappendactualAmerica/New_Yorkresearchdate. `protocols/NEXT_STAGE.md`containscopy-pasteinstructions.

### Remaining Blockers

No5%candidate,noKL≤.05/top1≥.85candidate;150dense,118strictsparsityviolation;140dictionarydecline. No convergenceplateau,newfinalistindependentseeds orreservedconfirmation. Cross-processbackboneequalityunresolved;pairedCIsdonotcoverthatnumericaluncertainty. Some tails worsen despite aggregateimprovement. Paddedbehaviorfixturelossdiff andproductiondecoderpolicycomparabilityunresolved. ConventionalcampaignCUDApeakwasnotlogged. Training/devmetricsdifferentcohortsandcoordinatesremainnotinterchangeable. Originalcacheextractioncommitprovenanceandremotehomologylimitationsretainedfromearlierreports. Allnegativefindingspreserved.

### Research Conclusions and Immediate Next Steps

Proceedonlywithuserauthorizedallfive134Mstageusingunchangedcheckpointsandhyperparameters. AssesspairedNLL/KLbenefit,tails,strictL0anddictionarysupportbeforeconditional268Mdecision. Trial40isabalanceddevelopmentcandidatebutnowbelowutiltarget;140strongestfeasiblefidelityhasdecliningdictionarysupport;38highutilneedsbehavioralimprovement. Dense150cannotqualifysolelybycrossing5%. KeepAuxK/tiedinitandbehavior-awaremethodologyseparateandgated. Lockbudget/candidatesbeforefreshindependentseeds,thenreserveconfirmation. Noarchitecturalsuperiority,mechanisticcause,productionreadinessorcausalpromotionclaimed.

### Git-Trackable Scientific Summaries

`results/summaries/training_convergence_67m/`:19compactfiles,~{compact_sizes/2**20:.2f}MiB,includingall12requestedfilenamespluspairedsequence/featuredistribution/lineage/family/runtime/developmentpairedsupplementsneededtoregeneratefigures. READMEdocumentsestimands,cohorts,sampling,sourcepaths,fingerprints,baselineandtiminglimitations,subsamplingandregenerationcommands. Narrowignoreexceptionsallowordinarytracking;checkpoints/SQLite/activationsremainignored. Noadd/forceadd/commit/push/reset/discard.

### Historical Artifact Integrity

PASS: **{h['historical_paths']}historicalpaths**checked;alloriginalfilesunchangedexceptpermittedappendtotodayreport. Originalreportprefix**{h['report_original_prefix_bytes']}bytes**,SHA256`{h['report_original_prefix_sha256']}`,preservedexactlyincludingalltenmilestones. Before/aftermanifestssaved. SmallartifactsandDBSHAchecked;largeimmutablepayloadsuseexistingverifiedmetadataandunchangedsize/mtimepluscheckpointauditSHA,avoidingredundantenormousactivationhashing. Existingcampaignsource/readiness/checkpoints/results/figuresnotmodified.

### Artifact Manifest

`manifests/experiment_manifest.csv`explicitstates;`manifests/artifact_manifest.csv`newfiles/sizes/SHA/purposes;`source_fingerprints.json`newcodeandfrozencampaignhashes;`historical_before.json`/`historical_after.json`;`scientific_gates.csv`;figures/20261211/sprint5b/figure_manifest.csv. Summaryfilesnormallytrackable;runtimeoutputsisolatedandnotcommitted.
'''
    append_once(REPORT,'<!-- Sprint5B complete measured analysis v1 -->','\n\n<!-- Sprint5B complete measured analysis v1 -->\n'+text,BASE/'manifests/report.lock')
    h=integrity()
    rows=[]
    for root in [BASE,FIG,SUMMARY]:
        for p in root.rglob('*'):
            if p.is_file() and p.name!='artifact_manifest.csv':
                st=p.stat();rows.append({'path':str(p),'bytes':st.st_size,'sha256':sha256_file(p) if st.st_size<=2097152 and not p.name.startswith('report_final') else '', 'purpose':p.parent.name})
    pd.DataFrame(rows).to_csv(BASE/'manifests/artifact_manifest.csv',index=False)
    print('Report appended; historical integrityPASS; nextstageNOTLAUNCHED; manifests generated')
if __name__=='__main__':main()
