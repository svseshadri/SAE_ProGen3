"""Conditional engineering preflight and evidence-driven follow-up protocols; never launches."""
from pathlib import Path
import json,subprocess,fcntl
import pandas as pd
import torch,optuna
from topk_sae.sweeps.continuation import sha256_file
from topk_sae.sweeps.finalist_campaign import load_design,verify_inputs
from topk_sae.sweeps.study_state import atomic_json,canonical_hash
from topk_sae.sweeps.hardware import check_gpu,disk_check
ROOT=Path('results/20261211/sprint5c');CAM=Path('results/20261211/sprint5/convergence')

def main():
    decision=json.loads((ROOT/'continuation_decision/continuation_decision.json').read_text());readiness={'scientific_gate':decision['gate_X'],'campaign_launched':False,'engineering_state':'NOT RUN'}
    selection,protocol=load_design();manifest=verify_inputs();ready=json.loads((CAM/'readiness.json').read_text());status=json.loads((CAM/'status.json').read_text());assert status['target_total_tokens']==134217728
    assert ready['design_hash']==status['design_hash']==canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest});assert 268435456 in protocol['sweep_validation_evaluation_milestones']
    for name,h in ready['source_sha256'].items():assert sha256_file(name)==h
    with (CAM/'study.lock').open('r') as f:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(f.fileno(),fcntl.LOCK_UN)
    assert not subprocess.run(['ps','-p',str(status['PID']),'-o','args='],capture_output=True,text=True).stdout.strip()
    for c in status['candidates']:assert sha256_file(c['checkpoint'])==c['checkpoint_sha256']
    free=disk_check(ROOT,20);sizes=[Path(c['checkpoint']).stat().st_size for c in status['candidates']];runtime=pd.read_csv(ROOT/'protocols/next_stage_runtime_projection.csv');estimate=float(runtime.projected_candidate_seconds.sum())
    atomic_json(ROOT/'protocols/resource_projection.json',{'measured134_stage_seconds':status['elapsed_seconds'],'projected268_stage_seconds':estimate,'planning_headroom_fraction':.2,'planning_seconds_with_headroom':estimate*1.2,'additional_tokens_each':134217728,'aggregate_additional_tokens_all5':671088640,'incremental_retained_checkpoint_bytes':2*sum(sizes),'largest_atomic_temp_payload_bytes':max(sizes),'peak_GPU_memory':'NOT RECORDED for actual campaign','timing_model':'2× measured134-stage training interval less intermediate evaluator clocks, plus same development/full-validation/dictionary clock pattern and measured loading/I-O residual. Includes checkpoint cost in training estimate; excludes firstupdate. No extrapolated behavioral results. Filesystem/GPU contention may alter runtime.'})
    if decision['gate_X']=='PASS':
        try:
            hardware=check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');assert torch.cuda.is_available() and torch.version.cuda is not None and optuna.__version__=='4.5.0'
            readiness.update(engineering_state='READY_NOT_LAUNCHED',hardware_at_check=hardware,free_disk_gib=free,torch=torch.__version__,CUDA=torch.version.cuda,optuna=optuna.__version__,source_fingerprints_match=True,latest_checkpoint_hashes_match=True,exact_command_supported=True)
        except Exception as e:readiness.update(engineering_state='BLOCKED',reason=repr(e))
    atomic_json(ROOT/'protocols/conditional_launcher_preflight.json',readiness)
    if readiness['engineering_state']=='READY_NOT_LAUNCHED':
        command='''cd /home/svs25/SAE
RUN_DIR="$PWD/results/20261211/sprint5/convergence"
nohup bash "$PWD/scripts/launch_sprint5_convergence.sh" \\
  --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c \\
  --through-tokens 268435456 \\
  >> "$RUN_DIR/campaign.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/campaign.pid"'''
        (ROOT/'protocols/CONDITIONAL_268M.md').write_text(f'''# Scientific gate PASS; engineering READY; NOT LAUNCHED

Recommendation: {decision['recommendation']} User authorization is required before execution. Allfive configurations remain unchanged; no subset. This is a resource/benefit decision, not production qualification. Trial140 supplies corroborated trigger;40formal pass retains development disagreement. Do not use150dense or118infeasible results to satisfy sparse trigger.

Verified command:
```bash
{command}
```

Monitor:
```bash
tail -f "$RUN_DIR/campaign.log"
cat "$RUN_DIR/status.json"
ACTIVE_PID=$(/home/svs25/.conda/envs/sae/bin/python -c 'import json; print(json.load(open("results/20261211/sprint5/convergence/status.json"))["PID"])')
ps -p "$ACTIVE_PID" -o pid,etime,args
nvidia-smi -i 7
```
The oldcampaign.pid was overwritten by a rejected duplicate attempt; status.jsonPID, exact command and exclusive lock are authoritative. Always verify currentPID and command belong to this campaign before graceful stop:
```bash
kill -TERM "$ACTIVE_PID"
```
Wait for STOPPED and releasedlock. Resume with the identical launch command; it restores latestmodel/Adam/RNG/sampler/controller/firing/counters. Periodic60second durablecheckpoints bound abrupt-loss replay; audit duplicate histories rather than silently deduplicate. Do not bypass source/design/GPU checks. Existing milestones and reports retained; completion appends actual America/New_York researchdate. New prescribeddevelopment/fulltrainingdictionary checkpoints201,326,592 and268,435,456; full256validation only268,435,456. Reserved368 outcomes untouched.

Measured preceding stage{status['elapsed_seconds']/60:.2f}minutes. Projection for268M stage{estimate/60:.1f}minutes, or{estimate*1.2/60:.1f}with20%planningheadroom. This adds134,217,728tokens each,671,088,640total. New retained checkpoint payload~{2*sum(sizes)/2**30:.3f}GiB plus temporaryatomicreplacement/logs/evaluations;20GiBfreeguard. Actual campaign GPUpeak NOT RECORDED. GPUavailability checked now but not reserved; launcherchecksagain. No training invoked bythispreflight.
''')
    behavior=json.loads(Path('results/20261211/sprint5b/behavior_aware/feasibility.json').read_text());methods=json.loads(Path('results/20261211/sprint5b/protocols/dictionary_methods.json').read_text());seeds=json.loads(Path('results/20261211/sprint5b/protocols/seed_replication.json').read_text())
    atomic_json(ROOT/'methodology/follow_up_assessment.json',{'behavior_aware_status':'PARTIAL','existing_evidence':behavior,'unresolved':['Serial vs padded objective difference0.00851495; isolate masks, padding, native/patch precision and MoEbatch effects before equivalence claims','Decoder normalization disabled after unitinit in fixture differs from production per-forward projection; compare oneoptimizerboundary at a time with one canonical normalization policy','Foursteps are not long-run stability; endRNG equality, nonfinite/grad checks, interruptedrecovery and throughput-matched costs need larger controlled evidence','No independentseed robustness or validated productiontrainer'],
      'proposed_control':'Separate synthetic analytical next-token/masking tests, then2→8fixed benign sequences under one frozen backbone, serialweighted versuspadded repeatednative/identity/reconstruction with logged denominator/targetcounts. Freezeprecision/decoderprojection and evaluate both objectives under same normalization. Benchmark finite inputgradients and exact recovery before bounded64–256step pilot. No favorablecoefficientselection.',
      'resource_plan':'CPU toys first; existing4step2protein fixture3.59s/~.852GiB is contextual, not a guarantee at largerbatch/production projection. Measure smoke resource before64–256steps or production-scale budgets. No GPUexperiments executedthissprint; optional same-process conventional comparison not needed to resolve leadingtrigger after robust scalar sensitivity.',
      'priority':'Worth separate validation because KL/top1 remain far from targets even when meanNLL approaches5%; do not claim behavior-aware objective superiority or modify conventional campaign.',
      'dictionary_status':'DESIGN_ONLY_NOT_RUN','dictionary_reassessment':'140/40 final activity recovers under unchanged training;677/17features respectively inactive acrossallfive snapshots. Treat inactivity as potentially transient; prioritizing immediateAuxK/resampling solely from67Minactivity is no longer justified. Preserve tiedinit/AuxK factorial option after next conventional endpoint and seed evidence; support/mass concentration/geometry are not semantics.',
      'historical_dictionary_protocol_sha256':sha256_file('results/20261211/sprint5b/protocols/dictionary_methods.json'),'historical_seed_protocol_sha256':sha256_file('results/20261211/sprint5b/protocols/seed_replication.json'),'dictionary_prerequisites':methods['prerequisites'],'causal_promotion':'BLOCKED','reserved_confirmation':'NOT RUN'})
    atomic_json(ROOT/'protocols/seed_replication_recommendation.json',{'status':'PREPARED_NOT_RUN','init_seeds':[42,43,44],'data_order_seed':42,'primary_configurations':[140,40],'dense_diagnostic_optional':150,'lower_priority_references':[38,118],
       'budget_recommendation':'Because original268Mresource/benefit gatepasses, evaluate allfive unchanged at268Mbeforelocking primary replicatedbudget. If268Mnot authorized,134Mmay be separately locked for developmental replication, explicitly not productionconfirmation. Do not mixbudgets or choose favorablecheckpoint/seed.',
       'locking_procedure':'Freeze architecture/width/k/lr/batch/wd/normalization/trainingcorpus/dataorder/initseedset/constantLR/decoderprojection/lastbudgetcheckpoint/evaluationcohorts/estimands/thresholds before freshseed outcomes. Hash exactconfig and checkpoints; report allseeds mean/SD/range separately fromwhole-sequenceCI. Seed42trajectory andcopies are not independent.',
       'resources':'Freshseed budgets require processing full lockedtokenbudget. At268M eachfreshseed trainingtime roughly4× latest67M-added-stage training estimate;2newseeds for140/40 plus optionalfresh42 if protocolrequires. This is a linear planning estimate; measure newrunstartup/coverage/retention/evaluation costs before launch. Existingseed42can count only if exactlockedmethod andbudget match.',
       'reserved368':'NOT RUN; do not evaluate untilcandidate/budget/checkpointselection/seeds/metrics/normalization locked; internalreserve is not untouchedexternalconfirmation'})
    print(readiness['engineering_state'], 'projectedminutes',estimate/60)
if __name__=='__main__':main()
