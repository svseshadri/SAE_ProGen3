"""Freeze subsequent decisions and validate, but never launch, the existing campaign."""
from pathlib import Path
import json,os,fcntl,subprocess
import pandas as pd
from topk_sae.sweeps.study_state import atomic_json,canonical_hash
from topk_sae.sweeps.continuation import sha256_file
from topk_sae.sweeps.finalist_campaign import load_design,verify_inputs
from topk_sae.sweeps.hardware import check_gpu,disk_check
BASE=Path('results/20261211/sprint5b');CAM=Path('results/20261211/sprint5/convergence')


def main():
    selection,protocol=load_design();manifest=verify_inputs();ready=json.loads((CAM/'readiness.json').read_text());status=json.loads((CAM/'status.json').read_text());assert ready['design_hash']==canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest})==status['design_hash']
    for name,h in ready['source_sha256'].items():assert sha256_file(name)==h
    with (CAM/'study.lock').open('r') as f:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(f.fileno(),fcntl.LOCK_UN)
    assert subprocess.run(['ps','-p',str(status['PID']),'-o','args='],capture_output=True,text=True).stdout.strip()==''
    hardware=check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');free=disk_check(BASE,20);assert 134217728 in protocol['sweep_validation_evaluation_milestones']
    r=pd.read_csv(BASE/'audit/runtime.csv');r['additional_tokens_next_stage']=67108864;r['projected_training_seconds']=2*r.training_interval_less_evaluation_seconds;r['projected_evaluation_seconds']=r.recorded_evaluation_seconds;r['observed_loading_IO_residual_seconds']=(r.observed_candidate_window_seconds-r.training_interval_less_evaluation_seconds-r.recorded_evaluation_seconds).clip(lower=0)
    r['projected_candidate_seconds']=r.projected_training_seconds+r.projected_evaluation_seconds+r.observed_loading_IO_residual_seconds
    r.to_csv(BASE/'protocols/next_stage_runtime_projection.csv',index=False)
    sizes=[Path(c['checkpoint']).stat().st_size for c in status['candidates']]
    atomic_json(BASE/'protocols/next_stage_readiness.json',{'status':'READY_NOT_LAUNCHED','target_total_tokens':134217728,'additional_tokens_each':67108864,'current_five_latest_checkpoint_bytes':sum(sizes),'two_new_milestones_incremental_bytes':2*sum(sizes),'largest_atomic_replacement_payload_bytes':max(sizes),'all_five_retained':True,'design_hash':ready['design_hash'],'campaign_source_fingerprints_unchanged':True,'existing_lock_available':True,'old_process_exited':True,'hardware_at_check':hardware,'free_disk_gib':free,'projected_seconds_from_measured_stage':float(r.projected_candidate_seconds.sum()),'prior_campaign_measured_seconds':status['elapsed_seconds'],'projection_limitations':'Training-interval estimates include periodic checkpoint I/O and exclude first update; evaluator clocks recorded. Extrapolation is not measured next-stage time; allow contention and filesystem variability. Campaign peak CUDA memory was not recorded; do not substitute old smoke peak.',
       'storage':'Two more retained milestone checkpoints plus overwritten latest per candidate: 1.737GiB incremental retained checkpoint payload (computed byte counts recorded below), transient atomic replacement and logs/evaluation data;20GiB free-space guard. Original source/milestone checkpoints preserved. Next invocation appends current stage logs/status as designed; this analysis changes none.',
       'authorization':'Substantial stage requires explicit user authorization; not launched by this module'})
    decisions={'status':'FROZEN BEFORE134M OUTCOMES','comparison':'67,108,864 versus134,217,728 on same256 validation proteins, whole-cluster paired2000draw seed42; corroborate32development and retained prefix training diagnostics',
      'next_stage':'All5 fixed candidates to134,217,728; no optimizer reset or changed objective/data/normalization',
      'conditional268M_recommendation':'Recommend further controlled stage only if at least one sparsity-feasible development candidate has >=0.25pp primary NLL improvement with upper95%paired changeCI<0 AND KL decreases>=0.003nats with upper95%paired changeCI<0, no nonfinite/identity/backbone failures, and final-utilization loss<=0.02absolute. If selected subset differs from frozen all5 campaign, require separately reviewed protocol; do not silently drop candidates or alter launcher.',
      'rationale':'0.25pp is below the smallest observed33.55M→67.11M improvement0.4007pp but material versus remaining feasible gap1.8043pp;0.003KL is below observed minimum0.00541. These are prospective project-specific marginal-benefit floors, not production-target changes or guarantees of repeatability. Two-percentage-point utilization guard flags substantial support loss seen in140/40. Per-sequence baseline drift remains a numerical limitation; paired bootstrap does not remove it.',
      'inconclusive':'If CIs overlapzero, denominator/baseline drift grows materially, or development and validation disagree, mark benefit inconclusive and investigate rather than automatic extension.',
      'dictionary_decline':'If numerical/behavioral error improves but utilization loses>0.02 or activation mass concentrates, preserve result; prioritize separate dictionary-method comparison, not hidden auxiliary loss in continuation.',
      'dense150':'May remain diagnostic; crossing5% alone atL0~64 does not qualify production or count as feasible-candidate success.',
      '118':'LatestL032.057241 fails strict constraint; no rounding/tolerance qualification. Future feasibility judged actual measurement.',
      'no_indefinite_training':True,'no_automatic_launch':True}
    atomic_json(BASE/'protocols/subsequent_budget_decision.json',decisions)
    atomic_json(BASE/'protocols/dictionary_methods.json',{'status':'DESIGN_ONLY_NOT_RUN','observations':'140/40 lose final support while fidelity improves; some rare features become supported; cumulative exposure is not final use. These data do not prove feature competition or semantic redundancy.',
      'hypotheses':['Competition may concentrate activation mass in large dictionaries','Initialization may affect persistent inactivity','Residual-fitting auxiliary gradients may revive low-support features without preserving behavior'],
      'source':'Gao etal. Scaling and evaluating sparse autoencoders https://arxiv.org/abs/2406.04093; existing ScreeningSAE uses ordinary initialization and noAuxK forTopK/BatchTopK; existing JumpReLU regularizer is sparsity penalty, not dead-latent revival',
      'comparison':'Separate fresh benign TopK pilot: reconstruction-only current init; reconstruction-only encoder=decoder-transpose tied init; same tied init plus separately specified AuxK. Use2x2 objective/init factorial if resources permit; no broad sweep. Do not retrofit finalist checkpoints.',
      'held_fixed':'Frozen train/dataorder/normalization,shared widths/k/lr/batches/budget; initseeds42/43/44 after synthetic gates; compare both equal-token cost and recorded wall cost; no final cohort',
      'prerequisites':'Analytical toy checks of dead-feature eligibility/window, residual target detach, gradients/sign/shape, zero-aux identity; encoder/decoder orientation; displacement bias invariants; checkpoint/RNG recovery. Freeze exact AuxK coefficient/dead-window/k_aux and training budgets before outcomes. Not yet implemented/authorized as a campaign.',
      'metrics':'Fixed final full-training counts,mass concentration,rare→supported and inactive→active transitions,NMSE,EV,NLL/KL/CI,L0,top1,runtime/memory. Cumulative activity cannot substitute; revived features need independent support/stability and interpretability evidence.',
      'resource_plan':'Start synthetic4–16dim CPU and<=1024-feature short benign smoke; estimate memory/throughput before one matched33.55M pilot, then seed replication only if gates pass. Current finalist widths cannot be extrapolated as guaranteed AuxK memory cost.'})
    atomic_json(BASE/'protocols/seed_replication.json',{'status':'PREPARED_NOT_RUN','init_seeds':[42,43,44],'data_order_seed':42,'candidate_selection':'After134M evidence, freeze candidate subset/common budget using behavioral,strict sparsity and fixed dictionary targets; retain allseed outcomes. None currently production-ready; do not launchlarge replication merely because stage completed.',
      'protocol':'Exact source architecture/lr/batch/wd/reconstruction objective,trainmanifest,normalization,decoder normalization policy,evaluation masks/cohorts andlast prescribed-budget checkpoint; fresh init eachseed, not copies of seed42continuations. Record SHA before confirmation.',
      'selection_priority':'140 feasible fidelity leader but utilization declining;40 balanced/nearutilizationtarget;38 high utilization but fidelity gap;150 dense diagnostic;118 highutilization but sparsity/fidelity limitation. No favorable checkpoint/seed selection.',
      'budget_lock':'Choose134M or conditionally268M from prespecified convergence decision before newseed outcomes; no optimizerreset in nominal continuations, fresh runs explicitly labeled for independentseeds.',
      'report':'Individual seeds,mean,SD,range; separate sequence-bootstrap uncertainty. Thresholds unchanged. Independent feature correspondence must be measured; numericfeatureIDs across seeds not equivalent.',
      'reserved368':'NOT RUN until architecture/hyperparameters/commonbudget/normalization/checkpointselection/seeds/evaluation locked; internal reserved does not equal untouched external confirmation'})
    command='''cd /home/svs25/SAE
RUN_DIR="$PWD/results/20261211/sprint5/convergence"
nohup bash "$PWD/scripts/launch_sprint5_convergence.sh" \\
  --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c \\
  --through-tokens 134217728 \\
  >> "$RUN_DIR/campaign.log" 2>&1 < /dev/null &
echo $! > "$RUN_DIR/campaign.pid"'''
    (BASE/'protocols/NEXT_STAGE.md').write_text(f'''# Next frozen stage — READY, NOT LAUNCHED

Requires user authorization. Existing five latest checkpoints audited/restorable at67,108,864tokens. Same source/configuration/optimizer/sampler/RNG/normalization/corpus. Prescribed development at100,663,296and134,217,728; full256validation at134,217,728. No reserved final evaluation.

```bash
{command}
```

Monitor:
```bash
tail -f "$RUN_DIR/campaign.log"
cat "$RUN_DIR/status.json"
ps -p "$(cat "$RUN_DIR/campaign.pid")" -o pid,etime,args
nvidia-smi -i 7
```

After verifying PID/command/status belong to this campaign, graceful stop:
```bash
kill -TERM "$(cat "$RUN_DIR/campaign.pid")"
```
Wait for STOPPED and released lock. Resume with the identical launch command, restoring latest durable checkpoint. Abrupt failure may repeat work after the last60-second checkpoint; logs then need duplicate-aware reconciliation before analysis, not silent deduplication. Source/readiness checks must pass; do not bypass guards. The same command rejects an active duplicate. Later268M stage is conditional on subsequent_budget_decision.json, never automatic.

Measured first continuation1541.717s(25.70min). Nextstage projected{r.projected_candidate_seconds.sum()/60:.1f}min, using measured per-candidate training intervals doubled plus same evaluation pattern and observed I/O residual; allow20% planning headroom ({r.projected_candidate_seconds.sum()/60*1.2:.1f}min). This is a projection, not an executed result. Actual campaign peakmemory was not logged; old smoke3.505GiB is contextual only. GPU7checked idle at preflight; launcher checks again. See next_stage_runtime_projection.csv andnext_stage_readiness.json.
''')
    print('NextstageREADY_NOT_LAUNCHED; projectedminutes',r.projected_candidate_seconds.sum()/60)
if __name__=='__main__':main()
