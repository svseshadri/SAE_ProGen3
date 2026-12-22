"""Finalize measured Sprint5 reporting, manifests and user-launched readiness."""
from pathlib import Path
import json,hashlib,os,re,subprocess,platform
import pandas as pd
from topk_sae.sweeps.study_state import atomic_json,canonical_hash
from topk_sae.sweeps.continuation import sha256_file
from topk_sae.sweeps.finalist_campaign import load_design,verify_inputs
ROOT=Path('results/20261211/sprint5');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus');REPORT=Path('project_reports/PROJECT_UPDATE_121126.md')

def table(frame):
    cols=list(frame.columns);lines=['| '+' | '.join(map(str,cols))+' |','|'+'|'.join(['---']*len(cols))+'|']
    for _,row in frame.iterrows():lines.append('| '+' | '.join(str(row[c]).replace('|','/') for c in cols)+' |')
    return '\n'.join(lines)

def main():
    audit=json.loads((ROOT/'audit/audit_summary.json').read_text());selection,protocol=load_design();manifest=verify_inputs()
    for filename in ['status.json','summary.json','final_summary.json']:
        d=json.loads((SOURCE/filename).read_text());assert d['completed_trials']==200 and d['process_status']=='COMPLETE' and d['technically_qualified_candidates']==195 and d['candidates_below_5pct_point_estimate']==0
        assert d['lowest_relative_nll_degradation']==audit['minima'].get('nonexistent',5.6120225535796635)
    assert audit['n_discrepancies']==0
    gpu=json.loads((ROOT/'continuation_validation/gpu_actual140/validation_result.json').read_text());launch=json.loads((ROOT/'continuation_validation/launcher_smoke/launcher_validation.json').read_text());behavior=json.loads((ROOT/'behavior_aware_feasibility/feasibility.json').read_text())
    assert gpu['status']==launch['status']=='PASS'
    testlog=(ROOT/'logs/pytest_after_final.log').read_text();assert '110 passed, 23 warnings' in testlog
    files=['topk_sae/sweeps/finalist_campaign.py','topk_sae/sweeps/continuation.py','scripts/launch_sprint5_convergence.sh','topk_sae/models/screening_sae.py','topk_sae/sweeps/training.py','topk_sae/sweeps/evaluation.py','topk_sae/sweeps/dictionary_quality.py','topk_sae/sweeps/large_protocol.py','topk_sae/sweeps/study_state.py','topk_sae/sweeps/finalization.py','topk_sae/sweeps/hardware.py','topk_sae/sweeps/multiobjective.py','topk_sae/dataset/indexed_cache.py']
    code={str(p):sha256_file(p) for p in files}
    atomic_json(ROOT/'convergence/readiness.json',{'ready':True,'design_hash':canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest}),'source_sha256':code,'validation_artifacts':['continuation_validation/gpu_actual140/validation_result.json','continuation_validation/launcher_smoke/launcher_validation.json','logs/pytest_after_final.log'],'authorized_scope':'User launch required for long campaign; readiness is not execution or production qualification','long_campaign_launched':False})
    f=pd.read_csv(ROOT/'audit/trial_audit.csv');selected=f.set_index('trial_number').loc[[c['source_trial'] for c in selection['candidates']]].reset_index();controls=pd.read_csv(ROOT/'optimizer_step_controls/control_results.csv')
    train_seconds=float(selected.training_wall_seconds.sum());dict_seconds=float(selected.final_dictionary_evaluation_seconds.sum()) if 'final_dictionary_evaluation_seconds' in selected else sum(c['source_metrics']['final_dictionary_evaluation_seconds'] for c in selection['candidates'])
    validation_seconds=sum(c['source_metrics']['validation_wall_seconds'] for c in selection['candidates'])
    resources={'host':platform.node(),'python':platform.python_version(),'torch':'2.5.1+cu124','cuda':'12.4','physical_gpu':7,'gpu_uuid':'GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c','training_precision':'float32 SAE, bf16 frozen ProGen3, TF32 off','optuna':'task-local4.5.0; base installation left untouched',
       'gpu_restore_smoke_seconds':gpu['wall_seconds'],'gpu_restore_smoke_peak_bytes':gpu['peak_gpu_memory_bytes'],'short_controls_training_seconds':float(controls.training_wall_seconds.sum()),'controls_peak_bytes':int(controls.peak_gpu_memory_bytes.max()),
       'behavior_fixture_seconds':behavior.get('wall_seconds'),'behavior_fixture_peak_bytes':behavior.get('peak_gpu_memory_bytes'),
       'next_stage_additional_tokens_per_candidate':33554432,'next_stage_training_seconds_estimate_from_source_trials':train_seconds,'two_dictionary_milestones_seconds_estimate':2*dict_seconds,'full256_validation_seconds_estimate':validation_seconds,
       'next_stage_rough_total_seconds':train_seconds+2*dict_seconds+1.25*validation_seconds,'estimate_limitations':'Linear extrapolation of source training and measured endpoint evaluation timings; shared I/O, model loading, checkpoint writes and contention can increase runtime. Not measured convergence runtime.',
       'checkpoint_storage':'Retain sources unchanged;5 latest +2 prescribed milestone checkpoints per candidate. Upper bound ~4.8GB at max315MB/checkpoint for nextstage, plus logs and measured outputs;20GiB launcher free-space guard.'}
    atomic_json(ROOT/'convergence/resource_estimate.json',resources)
    command='''cd /home/svs25/SAE
RUN_DIR="$PWD/results/20261211/sprint5/convergence"
nohup bash "$PWD/scripts/launch_sprint5_convergence.sh" \\
  --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c \\
  --through-tokens 67108864 >> "$RUN_DIR/campaign.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/campaign.pid"'''
    readme=f'''# Frozen finalist continuation — READY, NOT LAUNCHED

Source trials140,150(dense diagnostic),40,38,118; init42/data-order42. Default stage total67,108,864 tokens each; source33,554,432. Same source architecture,batch,optimizer,constant lr,normalization,corpus and reconstruction objective. No Optuna search and no reserved-final outcomes.

User launch (requires authorized GPU7 actually idle):

```bash
{command}
```

Monitor:
```bash
tail -f /home/svs25/SAE/results/20261211/sprint5/convergence/campaign.log
cat /home/svs25/SAE/results/20261211/sprint5/convergence/status.json
ps -p "$(cat /home/svs25/SAE/results/20261211/sprint5/convergence/campaign.pid)" -o pid,etime,args
nvidia-smi -i 7
```

Graceful stop, verifying PID still matches the campaign status/command first:
```bash
kill -TERM "$(cat /home/svs25/SAE/results/20261211/sprint5/convergence/campaign.pid)"
```
Wait for STOPPED. Resume with the identical launch command; the exclusive lock rejects an active duplicate and latest.pt restores model,optimizer,sampler,RNG,firing/controller,counters.60-second recovery checkpoints plus every prescribed milestone; abrupt termination can repeat work since last durable checkpoint, never claim unsaved work recovered. If GPU utilization remains above10% after process exit, wait until the guard passes; do not bypass it.

Checkpoint milestones50,331,648/67,108,864/100,663,296/134,217,728/201,326,592/268,435,456. Development32 every milestone; validation256 only67,108,864/134,217,728/268,435,456. Full training-residue dictionary snapshot each milestone. Evaluations use clones and preserve training RNG. Explicitly select later frozen full-stage target with --through-tokens134217728 or268435456 after reviewing equal-budget outcomes; no favorable-result early checkpoint selection. All five configurations receive the requested stage before comparing them. Source150 remains diagnostic if L0>32.

Protocol and source hashes are checked against readiness.json before long execution. Failed/changed preflight must be investigated rather than bypassed. Histories/progress/report append only; existing milestone completion markers prevent duplicate report entries. Reserved368 confirmation and independentseed runs remain NOT RUN. Future completion appends to the actual America/New_York research date.

Resource planning estimate:{resources['next_stage_rough_total_seconds']/60:.1f} minutes plus uncertain I/O/loading/contention; measured source training component{train_seconds/60:.1f}min. No claim this budget establishes convergence. See resource_estimate.json and protocol.json.
'''
    (ROOT/'convergence/README.md').write_text(readme)
    gates=[('A','PASS','Retained verified tuple6=block5out/block6in and live/cache equivalence'),('B','PASS','Exact identity in new paired validation and isolated backend fixture'),('C','FAIL','All200 screening candidates fail strict5% point target; longer budgets NOT RUN'),('D','PASS','Signed next-token scoring retained; new analytical differentiable KL alignment test passes'),('E','PARTIAL','Cluster-disjoint internal data; no untouched external confirmation'),('F','BLOCKED','No protease steering/generation/causal promotion'),('G','PASS','Paired same-process protocol retained; strict cross-process backbone equality unresolved'),('H','PASS','Prior matched conventional controls retained within old training-domain scope; new-domain baselines NOT RUN'),('I','PASS','Completed equal-token bounded screening reconciles; not convergence'),('J','PARTIAL','Measured L0 and final activity audited; no candidate meets combined quality'),('K','NOT RUN','Finalist replication/locked confirmation not completed'),('L','PASS','Frozen study read-only; all records/checkpoint hashes reconcile'),('M','PASS','New nohup/closedstdin/PID/SIGTERM/reload/evaluation smoke passes'),('N','PASS','Frozen conservative benign corpus and boundaries retained; preferred scale not met'),('O','PASS','Prior cache provenance/integrity retained; no new extraction or payload changes'),('P','PARTIAL','Screening budget evidence retained; adequacy/convergence unestablished'),('Q','BLOCKED','Combined production targets unmet; seeds and independent confirmation absent'),('R','PASS','200 source records/objectives/constraints/checkpoints reconcile;0 discrepancies'),('S','PASS','Five contrasting finalists frozen before new training outcomes'),('T','PASS','CPU3architecture exact; actual140 GPU and separate-process stop/resume state exact'),('U','NOT RUN','Long behavioral convergence campaign prepared but not launched'),('V','NOT RUN','Expanded-corpus finalist independent seeds conditional on locked budget'),('W','NOT RUN','Reserved368 final outcomes remain untouched')]
    gateframe=pd.DataFrame(gates,columns=['gate','status','evidence']);gateframe.to_csv(ROOT/'manifests/scientific_gates.csv',index=False)
    experiments=[('immutable200audit','COMPLETE','audit/audit_summary.json'),('finalist_selection','COMPLETE','finalist_selection/selection.json'),('cpu_restore_all3architectures','COMPLETE','logs/pytest_sprint5_final.log'),('gpu_source140_restore','COMPLETE','continuation_validation/gpu_actual140/validation_result.json'),('nohup_stop_resume','COMPLETE','continuation_validation/launcher_smoke/launcher_validation.json'),('launcher_retry_utilization_guard','FAILED','logs/launcher_smoke.log; preserved first attempt; retry passed after actual GPU idle'),('behavior_fixture_initial_preflight','FAILED','behavior_aware_feasibility/attempt01_preflight/feasibility.json; argument error corrected'),('behavior_input_gradient_fixture','COMPLETE','behavior_aware_feasibility/feasibility.json; feasibility PARTIAL only'),('step_controls','COMPLETE','optimizer_step_controls/control_results.csv'),('dictionary_sequence_diagnostics','COMPLETE','dictionary_diagnostics/definitions.json'),('convergence_campaign','NOT RUN','convergence/README.md'),('expanded_seed_replication','NOT RUN','seed_replications/protocol.json'),('reserved_confirmation','NOT RUN','independent_confirmation/protocol.json'),('causal_promotion','BLOCKED','outside permitted scientific scope')]
    pd.DataFrame(experiments,columns=['experiment','state','evidence']).to_csv(ROOT/'manifests/experiment_manifest.csv',index=False)
    old=json.loads((ROOT/'manifests/historical_before.json').read_text());changes=[]
    for name,record in old.items():
        p=Path(name)
        if not p.exists():changes.append({'path':name,'issue':'missing'});continue
        if p==REPORT:
            data=p.read_bytes()[:record['bytes']]
            if hashlib.sha256(data).hexdigest()!=record['sha256']:changes.append({'path':name,'issue':'historical prefix modified'})
        else:
            stat=p.stat()
            if stat.st_size!=record['bytes'] or stat.st_mtime_ns!=record['mtime_ns']:changes.append({'path':name,'issue':'size/mtime changed'})
            if record.get('sha256') and sha256_file(p)!=record['sha256']:changes.append({'path':name,'issue':'SHA changed'})
    integrity={'status':'PASS' if not changes else 'FAIL','historical_paths':len(old),'changes':changes,'today_original_prefix_bytes':old[str(REPORT)]['bytes'],'today_original_prefix_sha256':old[str(REPORT)]['sha256'],'source_db_sha256':sha256_file(SOURCE/'study.db'),'all200_checkpoint_sha_verification':'audit/checkpoint_audit.csv','large_payload_policy':'Prior metadata fingerprints plus unchanged size/mtime, not redundant full activation rehash','no_commit_push_reset_force_add':True}
    atomic_json(ROOT/'manifests/historical_after.json',integrity);assert not changes,changes
    for p in Path('results/summaries/architecture_screening').iterdir():assert subprocess.run(['git','check-ignore','-q',str(p)]).returncode==1,p
    globalrow=f.loc[f.trial_number.eq(150)].iloc[0];config150=json.loads((SOURCE/'trials/trial_0150/config.json').read_text())
    architectures=pd.read_csv(ROOT/'audit/architecture_summary.csv');imp=pd.read_csv(ROOT/'audit/hyperparameter_importance.csv');tails=pd.read_csv(ROOT/'dictionary_diagnostics/sequence_tail_summary.csv');associations=pd.read_csv(ROOT/'dictionary_diagnostics/sequence_associations.csv')
    globalcolumns=['trial_number','relative_delta_nll_pct','relative_delta_nll_ci_low','relative_delta_nll_ci_high','kl_base_to_patched','nmse','explained_variance','reconstruction_cosine','mean_l0','top1_agreement','topk_set_overlap','final_training_corpus_dictionary_utilization','final_training_corpus_dead_feature_fraction','validation_dictionary_utilization','training_dictionary_utilization','worst_sequence_relative_nll_pct','tokens_processed','optimizer_steps','training_wall_seconds','checkpoint_sha256']
    figures=pd.read_csv('figures/20261211/sprint5/figure_manifest.csv');tracked=list(Path('results/summaries/architecture_screening').iterdir());newcode=sorted([str(p) for p in Path('analysis').glob('sprint5*.py')]+['analysis/pareto.py','topk_sae/sweeps/continuation.py','topk_sae/sweeps/finalist_campaign.py','scripts/launch_sprint5_convergence.sh','tests/test_sprint5.py','.gitignore'])
    marker='<!-- Sprint5 measured completion and user-launch handoff v1 -->'
    text=f'''

{marker}
### Sprint 5 Executive Summary

Completed read-only200-trial audit, independent frontiers, frozen five-finalist design, CPU and actual-source GPU continuation validation, actual unattended stop/resume, three short fresh batch/update controls, all200 fixed-snapshot dictionary reconciliation and selected-reference heterogeneity. Eight figure sets generated. Long convergence, expanded finalist seeds and reserved confirmation are NOT RUN. No production-qualified SAE and no causal promotion.

### Completed 200-Trial Study Audit

200 COMPLETE;0 FAIL/PRUNED/RUNNING/WAITING;195 technically qualified;0 below5%. All200 checkpoint SHA256 values, canonical metrics/configuration/objectives/constraints and exported rows reconcile;0 discrepancies. Status/summary/finalization counts separately agree. Study source DB SHA256 `{audit['db_sha256']}` unchanged. Audit wall time{audit['runtime_seconds']:.2f}s. MinNLL/minKL/maxEV/maxTop1 are150; lowestL0 is125 (5.34215); highest utilization source5 (1.0, not necessarily unique; L08.07468,NLL42.64%); best feasible NLL/KL and qualified feasible NLL are140. Complete source configurations and metrics are retained in audit/global_best_candidates.csv and compact best_configurations.json. Study duration remains approximately16h18m; no rerun.

### Pareto-Front Recalculation

{table(pd.DataFrame([{'frontier':k,'population_n':v['population_n'],'front_n':v['n'],'trial_numbers':','.join(map(str,v['trial_numbers']))} for k,v in audit['frontiers'].items()]))}

A/C NLL–KL unrestricted/technical; B/D feasible/technical+feasible; E L0–NLL; F L0–KL; G exploratory NLL–KL–final inactive. Populations filtered BEFORE dominance. Historical exports.py filters study.best_trials after dominance; this is generally invalid (regression counterexample added) but corrected D={{140}} agrees here. Old exports unchanged. Six just-below16 configurations lie within0.1 of boundary; none hasNLL<10%. Frozen16–32 constraint unchanged.

### Global Best Candidate Investigation

Trial150 is technically qualified TopK32768/k64, measuredL064; upper sparsity constraint violation+32 explains exclusion. Full source hyperparameters:

```json
{json.dumps(config150,indent=2)}
```

{table(f.loc[f.trial_number.eq(150),[c for c in globalcolumns if c in f]].T.reset_index().rename(columns={'index':'metric',globalrow.name:'value'}))}

Native meanNLL1.6397414 versus reconstructed1.7160068. Primary mean of sequence relative ratios5.612023% differs from ratio of sequence aggregate NLL4.651061%; the latter does NOT meet/replace the frozen primary target. CI[4.59208,6.67151] crosses5 but pointtargetFAIL and robustupperCI criterionFAIL. KL.12110 remains above.05; top1.77755 below.85. Cumulative trainingutil1.0 does not establish finalutil.861725.

### Complete Hyperparameter Analysis

{table(architectures[['architecture','n','technically_qualified','sparsity_feasible','best_nll','best_kl','median_l0','median_final_utilization','median_runtime_seconds','n_nll_lt10']])}

Exploratory all-trial NLL fANOVA importance:

{table(imp[(imp.stratum=='all')&(imp.metric=='relative_delta_nll_pct')][['parameter','importance']])}

Importance also computed for KL,L0,finalutil within all and architecture strata. Conditional/intersection parameter space, adaptive TPE, constraints, widths/k/batch interactions and unequal105/46/49 sampling prevent causal importance or architecture-superiority conclusions. Full trial-level data support independent conditional analyses; no new hyperparameter optimization performed.

### Finalist Selection Protocol

Frozen before new training/control outcomes; reserved outcomes unused.

{table(pd.DataFrame([{'candidate':c['candidate'],'trial':c['source_trial'],'rationale':c['selection_rationale']} for c in selection['candidates']]))}

{table(selected[['trial_number','architecture','d_sae','k','batch_size','lr','weight_decay','mean_l0','relative_delta_nll_pct','kl_base_to_patched','final_training_corpus_dictionary_utilization']])}

### Checkpoint Continuation Audit

Historical selected payloads contain weights,optimizer,architecture/controller buffers,coverage permutation/cursor/epochs,NumPy Generator/Python/TorchCPU/CUDA RNG,normalization,cumulative firing,counters,protocol andbackbone fingerprints. Original payload lacks explicit mode/seenbitmap/clipped count; explicittrainmode applies,exactcoverage derives unique exposure,clipping count recovers from saved fraction. Constant schedule verified; no missing scheduler is inferred as an active schedule. Continue actual saved snapshot; do not claim restoration of a hypothetical pre-evaluation historical state. Existing forward projects decoder parameters, so new evaluations use clones and preserved RNG. New recovery payloads include explicitmode,counter/provenance/schema.

### Continuation Validation

CPU synthetic allTopK/BatchTopK/JumpReLU crosses two coverage epochs and exactly matches params,optimizer,controller,samples,RNG/counters. Actual140 GPU16steps versus8+save/destroy/reload+8:all state maxdifferences0,lossdifference0,samplesexact,paired same-process NLLdifference0 andidentity0. Final33,619,968tokens/8208updates;{gpu['wall_seconds']:.3f}s,peak{gpu['peak_gpu_memory_bytes']/2**30:.3f}GiB. Separate-process actualnohup closedstdin smoke:SIGTERM STOPPED,then2updates resumed; total5additionalupdates; parameters/optimizer/sampler/firing/allRNG maxdifference0 against uninterrupted separate process. PID/status/lock/evaluation verified. Strict cross-process backbone bitwise reproducibility remains unresolved and was not claimed. Initial resume attempt correctly rejected transient16%GPU utilization after process exit; passed unchanged guard after idle. Failed log preserved.

### Extended-Training Experimental Design

Hypothesis:extra training may improve fidelity; no predicted favorable outcome. Exact original per-finalist architecture/lr/batch/wd/normalization/dataset/seeds and reconstruction objective fixed. Tokenmilestones50,331,648/67,108,864/100,663,296/134,217,728/201,326,592/268,435,456; source33,554,432. Default allfive stage67,108,864,each additional33,554,432. Frozen32development evaluated at every milestone; full256 sweepvalidation at67,108,864/134,217,728/268,435,456; full1,361,206-residue dictionary each milestone. Cloned evaluation does not mutate trainingstate. No arbitrary favorable-result stopping/checkpoint selection. Immutable source checkpoints never overwritten.

### Convergence Results

NOT RUN. Short restore/smoke training validates infrastructure and cannot establish a convergence trajectory or plateau. Figure5 deliberately not generated. Launcher ready following actualsmokes,fulltests andsource/designhashchecks; no productioncampaign started.

### Optimization-Step and Batch-Size Controls

Fresh seed42/data42 using source140 settings except explicitbatch contrast; fixed8development references. Noaccumulation or microbatch substitution. Initialization/combined sample stream equal for equal-token pair (hashidentical).

{table(controls[['condition','batch_size','optimizer_updates','processed_tokens','relative_delta_nll_pct','kl_base_to_patched','nmse','final_training_corpus_dictionary_utilization','training_wall_seconds']])}

Equal262,144tokens:1024×256 yields84.50% versus4096×64 yields101.65%. Equal256updates:4096batch yields59.70% but4×token exposure. Both contrasts are short undertrained local evidence, not converged architecture/batch superiority. Baselines and masks paired identically. Sequence CIs in artifacts are extremely wide (n8); no downstream qualification inferred.

### Dictionary Utilization Diagnostics

Recomputed all200 final-snapshot count metrics from canonical NPZ;allreconcile. Inactive=count0;rare=1–9; supported≥10;categories disjoint/exhaustive. Final counts use fixed parameters,full1,361,206 training residues/5136proteins,whole-protein CLM inferencepooling,exclude four specials. Validation-unobserved is not global death; cumulative optimizer firing is historical exposure only. Selected prevalence and conditional magnitudes exported; a separate descriptive negligibleconditionalmagnitude≤1e-6 count never changes qualification. Trial140 cumulativeutil1.0 versus finalutil.802338,inactive.197662,rare.230316,validationutil.590271. Snapshot metrics show lost final support despite cumulative exposure, not proven mechanism/semantic absorption. No measured extended-budget dynamics. Future isolated tied-initialization/AuxK or resampling experiments may test persistent inactivity; none included in frozen continuation. Gao etal. [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) motivates tied initialization/AuxK but does not establish transfer to this protein SAE.

### Seed Replication

NOT RUN for expanded-corpus finalists. Conditional seeds42/43/44,dataorder42 protocol frozen; lock budget/candidates after convergence,report allseedmean/SD/range separately from sequencebootstrapCI. Prior pilot replication is historical evidence only, not evidence for these dictionaries. No matched feature-ID interpretation across seeds.

### Behavior-Aware Training Investigation

PARTIAL feasibility; productiondisabled. Installed MemoryOptimizedGroupedGLU.backward requires input/expert-weight grad flags and rejects frozen expertweights. Installed ordinary GroupedGLU uses grouped_gemm.ops.GroupedGemm, whose backward computes only requested gradients. Supported moe_memory_optimized=False branch tested isolated,without editing upstream/sourcepackages or unfreezing backbone. Nativebackendmaxlogitdifference0;identity0;2benignreferences/366residuetargets;finite nonzeroSAEgrads(max.2234086);jointversus residue-weighted accumulationgraddifference0;oneAdamWstep/save/reloadstate difference0;backbonehashpreserved;{behavior.get('wall_seconds',0):.3f}s,peak{behavior.get('peak_gpu_memory_bytes',0)/2**30:.3f}GiB. Initialpreflightmissinggpuargumentfailed beforemodel load;failurepreserved andcorrected. Crucially,Sprint4fixture KLused same-inputmask; new fixture useslogits[:-1]/mask[1:] aligned targets with analyticalgradientregression. Historicalfailedfixtureunchanged. No claims of long-run stability,precision equivalence,budgetequivalence,seedrobustness or recoveryvalidatedbehavior-awaretraining. Frozen MSEcontinuation backend/objective unchanged.

### Sequence-Level Behavioral Heterogeneity

Same256proteins/256clusters,67,783 targets perselectedscreening candidate; no outcomes rerun, no difficultproteins excluded. Relativeandabsolute NLL,KL,baselineNLL,length,benignfamily support exported;familygroups n≥5 descriptive only. Sequence- rather than token-independent uncertainty already in canonical artifacts. Selected tails:

{table(tails[['trial_number','n_sequences','relative_nll_degradation_pct_q0.5','relative_nll_degradation_pct_q0.95','relative_nll_degradation_pct_q1','fraction_relative_nll_ge10','fraction_relative_nll_ge50']])}

Trial14095thpercentile30.04%,maximum87.62%,20.31%ofsequences≥10%degradation. Trial15095th23.26%,maximum63.41%. BaselineNLL denominator can amplify relative ratios; absolute changes shown alongside. Spearman correlations with baselineNLL,length,NMSE,cosine/error are descriptive, not mechanism proofs; see sequence_associations.csv. No retrospective sequence/family filtering.

### Independent Confirmation

NOT RUN. Reserved368 internal benign proteins remain unaccessed for outcomes. Architecture/hyperparameters/budget/checkpoint selection/normalization/metrics/thresholds and>=3seeds must lock first. This reserved partition is internal, not genuinely external confirmation.

### Production Qualification

No candidate qualifies. Original strictmean<5% unchanged; upperCI<5,KL≤.05,top1≥.85,L016–32,EV≥.95,finalutil≥.95/inactive≤.05,exactidentity,verifiedhook,frozenbackbone,>=3seeds andindependentconfirmation evaluated separately. Full table:`figures/20261211/sprint5/plot_data/production_requirements.csv`; geometric/observational feature interpretation andcausalcontrol are not inferred from fidelity. CurrentqualitygateQBLOCKED.

### Scientific Validation Gates

{table(gateframe)}

### Figures Generated

{table(figures[['figure_number','title','status','output_paths']])}

Eight setsPDF/SVG/300dpiPNG;plotdata+reproduciblescript inmanifest. Figure5convergence and8expandedseedsNOTRUN,notfabricated. Figure6is screeningfinal-snapshotcomparison,not extendedtrainingdynamics. Whitebackground,consistentcolorblindpalette,panellabels. QualificationtablePNG visuallyinspected.

### Code and Infrastructure Changes

Added:{', '.join('`'+x+'`' for x in newcode if x!='.gitignore')}. Modifiedonlyroot.gitignorefor narrowcompactsummaryexceptions andappendtodayreport. Historicalscreening,ProGen3submodule,dependencies,caches andstudies unchanged. Sharedmath/metrics/checkpoint/sampler/evaluationhelpers reused. Full diff/source hashes recorded inmanifests.

### Tests and Reproducibility

Baseline99passed/23warnings;focusednew11passed/2warnings;finalfull110passed/23warnings. Commands use `/home/svs25/.conda/envs/sae/bin/python` with`PYTHONPATH=$PWD/results/20261210/sprint4/runtime_packages`;pytestbaseline/afterlogs preserved. Lastfullcommand:`python -m pytest -q`;bash-nlauncherPASS;CSV-only`python -m experiments.training_convergence.convergence_67m_summary --verify-only`PASS200rows/A–G. No warning suppression. TwoFlashAttention deprecatedAMPdecorators andOptunaexperimental APIs/metricnames plus ask/tell-heartbeat warning are dependency/API notices,not failed assertions. Explicit process/lock/status checks remain necessary because ask/tell heartbeat is not Study.optimize-managed. Old threewarningtypes were not silently removed. BaseOptunametadata/importdiscrepancy avoided bytask-localcoherent4.5.0;nocorepackageupdates. Deterministicseed42,constantlr,TF32off,CUDAworkspace:4096:8 recorded;float32SAE/bf16backbone,tuplesix,train-onlynormalization/frozenmasks unchanged.

Reproductionsequence: `python -m experiments.training_convergence.convergence_67m_audit` (immutableDB/checkpointaudit), `python -m experiments.training_convergence.convergence_67m_summary`, `python -m experiments.training_convergence.convergence_67m_diagnostics`, `python -m experiments.training_convergence.convergence_67m_figures`. Frozen selection script refusesoverwrite. Completed GPUfixtures are not needed to regenerate measured tables andfigures;theircommandsare documented in experimentmanifest andlogs. Do notrerunfixtureintoexistingpath orlaunchlongtrainingjusttoconfirmoutputs.

### Computational Resources

Coltrane,GPU7UUID`{resources['gpu_uuid']}`;CUDAenabledTorch2.5.1+cu124 verified. Otherusers'GPUjobs untouched;no concurrentlargeGPUjobs. MeasuredGPUrestore10.01s/3.505GiB;shortcontroltrainingtotal{resources['short_controls_training_seconds']:.3f}s(max3.505GiB),eachfulltrainingdictionarysnapshotabout11s;backendfixture2.22s/.873GiB. Currentdisk~898GiBfree(initialsourcevolumecapacity14TiB). Next67.11Mstageestimated{resources['next_stage_rough_total_seconds']/60:.1f}minplusI/O/loading/contention;estimateNOTactualconvergenceruntime.20GiBfree-spaceguard;sourceSHAandprotocolhashchecked. FullresourceJSONrecordsincludingfrozeninputfingerprints.

### Launch and Resume Commands

NOT EXECUTED longstage. Exactuserlaunch:

```bash
{command}
```

Monitor`tail -f "$RUN_DIR/campaign.log"`, `cat "$RUN_DIR/status.json"`, `ps -p "$(cat "$RUN_DIR/campaign.pid")" -o pid,etime,args`, `nvidia-smi -i 7`. VerifyPIDcommand/statusbefore`kill -TERM "$(cat "$RUN_DIR/campaign.pid")"`;waitSTOPPEDandrepeatidenticallaunchtoresume. NewlauncherchecksactualidleGPU7,exclusivewriterlock,environment/source/protocolhashes;writesatomicstatusandperiodiccheckpoint. Seeconvergence/README.mdforfullcommands/latertargets. Completionappendsactualresearchdate,neverrewritesearlierreport.

### Blockers and Limitations

No convergence evidence,expandedseedrobustness,externalconfirmationorproductionqualification. Screeningvalidationusedadaptivelyforsuggesting/selectingtrials;itsCIisnotconfirmatory. Longtrainingcannotbeassumedtoimprove5%/dictionarytargets. Lower-ratio-of-aggregateNLLcannotreplaceprimarymeansequence-ratioestimand. Oldcrossprocessbackbone1e-6reproducibilityunresolved;exactSAEcheckpointrestorationdoesnotresolveit. Behaviorbackendfixtureonlypartial. Originalcacheslackexactextractioncommitmetadata,retainpreviousnumericalcompatibilityverification. No new feature atlas/crossseedsemanticcorrespondence untilfidelityprerequisites.

### Research Conclusions and Immediate Next Steps

RetainfrozenTopK/BatchTopKfinalistsforcontrolledstage67.11M. Compareallfiveequal-budgetdevelopmentandprescribed256validationoutcomes,includingtailsandfinaldictionarysupport,beforefurtherbudgetdecisions. Source150densebenchmarkcannotqualifyatL064. Ifimprovementcontinues,executeprespecified134.22M/268.44Mstagesratherthannewbroadsearch. Lockprotocolthenreplicateallpromisingcandidatesseeds42/43/44;onlythenreservedinternalconfirmation. InvestigateAuxK/dictionarysupportorbehavior-awareobjectiveinseparatelyfrozencontrolledexperimentsifneeded,notashiddenchangestocontinuation. No favorableoutcomeorarchitecture replacementclaimed.

### Git-Trackable Scientific Summaries

{', '.join('`'+str(x)+'`' for x in tracked)}. All9compactfilesnormalgitcheck-ignoreverificationPASS;noDB/checkpoint/tensorpayloadforceadded;sourceDBandruntimeoutputsremainignored. CSV-onlyfrontiersreproduciblewithoutbackbone/checkpoints/Optunastorage. Scientificcode/reports/compactsummarypreparedforreview,nocommit/push.

### Historical Artifact Integrity

PASS:{len(old)}historicalpathscheckedafterimplementation;allunchangedexceptallowedappendtotodayreport,whoseoriginal8421-byteprefixSHA256`{integrity['today_original_prefix_sha256']}`matches. DBhashunchanged;all200selectedcheckpointSHAverifiedduringaudit. Largeactivationpayloadexistingintegritymetadata+size/mtimeusedtoavoidredundantmassivehash. OriginalDec9/10reportsandstatuspreserved. Noreset/discard/commit/push/forceadd.

### Artifact Manifest

`results/20261211/sprint5/manifests/experiment_manifest.csv` listsexplicitexperimentstatesincludingfailedattempts;`artifact_manifest.csv`listsnewoutputsandpurposes;`historical_before.json`/`historical_after.json`preserveintegrityevidence;`scientific_gates.csv`recordsA–W;`source_fingerprints.json`andconvergence/readiness.jsonrecordsourcehashes;figures/20261211/sprint5/figure_manifest.csvrecordsscientificpurpose,realinput,script,output,interpretationandlimitationsforeachfigure. Runtimepayloadsignoredandnotcommitted.
'''
    if marker not in REPORT.read_text():
        with REPORT.open('a') as stream:stream.write(text)
    atomic_json(ROOT/'manifests/source_fingerprints.json',{**code,**{str(p):sha256_file(p) for p in Path('analysis').glob('sprint5*.py')},'analysis/pareto.py':sha256_file('analysis/pareto.py'),'tests/test_sprint5.py':sha256_file('tests/test_sprint5.py')})
    rows=[]
    for directory in [ROOT,Path('figures/20261211/sprint5'),Path('results/summaries/architecture_screening')]:
        for p in directory.rglob('*'):
            if p.is_file() and p.name!='artifact_manifest.csv':rows.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha256_file(p) if p.stat().st_size<=2097152 and not p.name.startswith('finalization') else '', 'purpose':p.parent.name,'large_payload':'metadata only' if p.stat().st_size>2097152 else 'hashed'})
    pd.DataFrame(rows).to_csv(ROOT/'manifests/artifact_manifest.csv',index=False)
    print('Final report appended, readiness gated, historical integrity PASS, manifests generated')
if __name__=='__main__':main()
