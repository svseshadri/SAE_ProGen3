"""User-launched staged finalist continuation; no Optuna search or final-data access."""
from __future__ import annotations
import argparse,csv,gc,json,os,signal,time,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.continuation import RestorableTrainer,preserve_rng,sha256_file
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.sweeps.evaluation import EvaluationContext,ProtocolFailure
from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
from topk_sae.sweeps.large_protocol import quality
from topk_sae.sweeps.study_state import atomic_json,canonical_hash,exclusive_study_lock,utc_now
from topk_sae.sweeps.hardware import check_gpu,disk_check
from topk_sae.sweeps.finalization import append_once

ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/20261211/sprint5';DEFAULT=BASE/'convergence';DATA=ROOT/'results/20261210/sprint4/data'
APPROVED='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c';STOP=False

def stop_requested(signum,frame):
    global STOP
    STOP=True

def verify_inputs():
    # Pure validation helper: no storage object is initialized against the frozen study.
    from topk_sae.sweeps.multiobjective import read_configuration
    configuration,manifest=read_configuration(ROOT/'topk_sae/sweeps/optuna_20261210_large_corpus')
    if Path(configuration['data_directory']).resolve()!=DATA.resolve():raise ProtocolFailure('Frozen corpus path changed')
    return manifest

def load_design():
    selection=json.loads((BASE/'finalist_selection/selection.json').read_text());protocol=json.loads((DEFAULT/'protocol.json').read_text())
    return selection,protocol

def evaluate_snapshot(path,destination,context,milestone,protocol,source_trial,source_sha,smoke=False):
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'evaluation_complete.json').exists():return json.loads((destination/'metrics.json').read_text())
    payload=torch.load(path,map_location='cpu',weights_only=False)
    with preserve_rng():
        clone=build_screening_sae(payload['config']).to('cuda:0');clone.load_state_dict(payload['model_state_dict'],strict=True)
        mean=payload['input_mean'].cuda();std=payload['input_std'].cuda();dictionary,arrays=evaluate_final_dictionary(clone,mean,std,DATA)
        np.savez_compressed(destination/'final_dictionary.npz',**arrays)
        original=context.cohort.copy();cohorts=[('development',original.iloc[:4] if smoke else original)]
        if not smoke and milestone in protocol['sweep_validation_evaluation_milestones']:
            cohorts.append(('validation',pd.read_csv(DATA/'validation_cohort.csv')))
        all_metrics={}
        for name,cohort in cohorts:
            context.cohort=cohort
            metrics,sequences=context.evaluate(clone,mean,std);sequences.to_csv(destination/f'{name}_sequence_metrics.csv',index=False)
            metrics.update(dictionary);metrics.update(tokens_processed=milestone,optimizer_steps=payload['step'],source_trial=source_trial,
              training_dictionary_utilization=float((payload['training_firing_counts']>0).float().mean()),
              training_dead_feature_fraction=float((payload['training_firing_counts']==0).float().mean()),
              gradient_clipping_fraction=payload['clipped_steps']/max(payload['step'],1),
              checkpoint_sha256=sha256_file(path),source_checkpoint_sha256=source_sha,
              stage='short launcher smoke only' if smoke else 'controlled extended finalist trajectory',seed=payload['config'].get('seed',42))
            metrics.update(quality(metrics,milestone));all_metrics[name]=metrics
            if context.last_diagnostics:np.savez_compressed(destination/f'{name}_dictionary_diagnostics.npz',**context.last_diagnostics)
        context.cohort=original
        del clone,payload;gc.collect();torch.cuda.empty_cache()
    atomic_json(destination/'metrics.json',all_metrics);atomic_json(destination/'evaluation_complete.json',{'completed_utc':utc_now(),'checkpoint':str(path),'tokens':milestone})
    if not smoke:
        date=datetime.now(ZoneInfo('America/New_York'));report=ROOT/'project_reports'/f'PROJECT_UPDATE_{date:%m%d%y}.md'
        marker=f'<!-- Sprint5 milestone trial{source_trial} tokens{milestone} source{source_sha} -->'
        text=f'\n\n{marker}\n## Sprint 5 continuation milestone — {date:%Y-%m-%d}\n\nSource trial{source_trial}; total tokens{milestone}; exact source checkpointSHA{source_sha}. Evaluation remains internal development/sweep-validation; reserved final outcomes NOT RUN. Artifacts:`{destination}`.\n\n```json\n'+json.dumps(all_metrics,indent=2)+'\n```\n'
        append_once(report,marker,text,BASE/'manifests/report.lock')
    return all_metrics

def run(directory,gpu,through_tokens=67108864,smoke_steps=None,smoke_evaluate=False):
    global STOP
    STOP=False;directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    if smoke_steps is not None and (directory==DEFAULT.resolve() or not 1<=smoke_steps<=256):raise ValueError('Short smoke must use separate directory and1–256 steps')
    selection,protocol=load_design();manifest=verify_inputs();design_hash=canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest})
    if through_tokens not in protocol['sweep_validation_evaluation_milestones']:raise ValueError('Choose a frozen full-stage target:67,108,864 /134,217,728 /268,435,456')
    if smoke_steps is None:
        ready_path=DEFAULT/'readiness.json'
        if not ready_path.exists():raise ProtocolFailure('Campaign preflight has not been finalized')
        ready=json.loads(ready_path.read_text())
        if not ready.get('ready') or ready['design_hash']!=design_hash:raise ProtocolFailure('Frozen campaign readiness/design changed')
        for name,expected in ready['source_sha256'].items():
            if sha256_file(name)!=expected:raise ProtocolFailure('Source changed since campaign validation')
    signal.signal(signal.SIGTERM,stop_requested);signal.signal(signal.SIGINT,stop_requested)
    with exclusive_study_lock(directory) as owner:
        hardware=check_gpu(gpu,authorized_uuid=APPROVED);free=disk_check(directory,20)
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=APPROVED:raise ProtocolFailure('Expected single authorized GPU UUID visibility')
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
        context=None;trainer=None;started=time.perf_counter()
        def status(state,**values):
            record={'process_status':state,'PID':os.getpid(),'hostname':owner['host'],'launch_utc':owner['started_utc'],'heartbeat':utc_now(),
              'gpu':hardware,'experiment_directory':str(directory),'design_hash':design_hash,'target_total_tokens':through_tokens,
              'smoke_only':smoke_steps is not None,'elapsed_seconds':time.perf_counter()-started,**values}
            atomic_json(directory/'status.json',record);return record
        status('STARTING');atomic_json(directory/'environment.json',{'torch':torch.__version__,'CUDA':torch.version.cuda,'GPU':hardware,'disk_free_gib':free,'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),'data_manifest_sha256':sha256_file(DATA/'data_manifest.json'),'normalization_sha256':manifest['normalization_sha256']})
        try:
            context=EvaluationContext(DATA,cohort='budget_development',rich_metrics=True)
            if smoke_steps is not None:context.cohort=context.cohort.iloc[:4]
            raw=IndexedActivationCache(DATA/'train_index.csv');norm=torch.load(DATA/'normalization.pt',weights_only=False)
            candidates=selection['candidates'][:1] if smoke_steps is not None else selection['candidates'];completed=[]
            for chosen in candidates:
                number=chosen['source_trial'];candidate_dir=directory/f'trial_{number:04d}';candidate_dir.mkdir(exist_ok=True)
                source=Path(chosen['source_checkpoint'])
                if sha256_file(source)!=chosen['source_checkpoint_sha256']:raise ProtocolFailure('Historical source checkpoint changed')
                latest=candidate_dir/'latest.pt';origin=latest if latest.exists() else source
                payload=torch.load(origin,map_location='cpu',weights_only=False)
                if origin==latest:
                    if payload['protocol_hash']!=design_hash:raise ProtocolFailure('Resume checkpoint belongs to another frozen design')
                elif payload['config']!=chosen['config']:raise ProtocolFailure('Source architecture/hyperparameters changed')
                if payload['backbone_fingerprint']!=context.fingerprint:raise ProtocolFailure('Frozen backbone fingerprint mismatch')
                trainer=RestorableTrainer.restore(payload,len(raw),'cuda:0',norm['input_mean'],norm['input_std']);del payload
                trainer.provenance={'source_trial':number,'source_checkpoint':str(source),'source_checkpoint_sha256':chosen['source_checkpoint_sha256'],
                  'dataset_manifest_sha256':sha256_file(DATA/'data_manifest.json'),'normalization_sha256':manifest['normalization_sha256'],
                  'source_snapshot_semantics':'continue actual saved state; no inferred pre-evaluation restoration','smoke_only':smoke_steps is not None}
                limit=trainer.tokens+smoke_steps*trainer.config['batch_size'] if smoke_steps is not None else through_tokens
                # Recover any completed-but-not-evaluated milestone without evaluating later weights at an earlier budget.
                if smoke_steps is None:
                    for milestone in protocol['target_token_milestones']:
                        path=candidate_dir/f'milestone_{milestone}.pt'
                        if milestone<=through_tokens and path.exists():evaluate_snapshot(path,candidate_dir/f'evaluation_{milestone}',context,milestone,protocol,number,chosen['source_checkpoint_sha256'])
                history_path=candidate_dir/'training_history.csv';new_file=not history_path.exists();last_status=0.;last_save=time.perf_counter()
                with history_path.open('a',newline='') as log:
                    writer=None
                    while trainer.tokens<limit:
                        if STOP:break
                        record=trainer.advance(raw);record['elapsed_invocation_seconds']=time.perf_counter()-started
                        if writer is None:
                            writer=csv.DictWriter(log,fieldnames=list(record))
                            if new_file:writer.writeheader()
                        writer.writerow(record)
                        if time.perf_counter()-last_status>10 or smoke_steps is not None:
                            log.flush();print(f'trial={number} tokens={trainer.tokens} steps={trainer.step_count} loss={record["loss"]:.7f}',flush=True)
                            status('RUNNING',source_trial=number,current_training_progress=record,resumed_from=str(origin));last_status=time.perf_counter()
                        milestone=trainer.tokens in protocol['target_token_milestones'] and smoke_steps is None
                        if milestone or time.perf_counter()-last_save>=60:
                            trainer.save(latest,design_hash,context.fingerprint);last_save=time.perf_counter()
                        if milestone:
                            path=candidate_dir/f'milestone_{trainer.tokens}.pt';trainer.save(path,design_hash,context.fingerprint)
                            evaluate_snapshot(path,candidate_dir/f'evaluation_{trainer.tokens}',context,trainer.tokens,protocol,number,chosen['source_checkpoint_sha256'])
                            status('RUNNING',source_trial=number,completed_milestone=trainer.tokens)
                    trainer.save(latest,design_hash,context.fingerprint)
                if smoke_steps is not None and smoke_evaluate and not STOP:
                    evaluate_snapshot(latest,candidate_dir/f'smoke_evaluation_{trainer.tokens}',context,trainer.tokens,protocol,number,chosen['source_checkpoint_sha256'],smoke=True)
                record={'source_trial':number,'tokens':trainer.tokens,'steps':trainer.step_count,'checkpoint':str(latest),'checkpoint_sha256':sha256_file(latest),'complete_to_requested_target':trainer.tokens>=through_tokens if smoke_steps is None else False}
                atomic_json(candidate_dir/'progress.json',record);completed.append(record)
                if STOP:
                    return status('STOPPED',source_trial=number,tokens_processed=trainer.tokens,optimizer_steps=trainer.step_count,checkpoint=str(latest))
                del trainer;trainer=None;gc.collect();torch.cuda.empty_cache()
            final=status('SMOKE_COMPLETE' if smoke_steps is not None else 'COMPLETE_TO_REQUESTED_STAGE',candidates=completed)
            atomic_json(directory/'summary.json',final)
            return final
        except BaseException:
            if trainer is not None:
                trainer.save(directory/f'trial_{number:04d}'/'latest.pt',design_hash,context.fingerprint)
            atomic_json(directory/'failure.json',{'utc':utc_now(),'traceback':traceback.format_exc()});status('FAILED');raise
        finally:
            trainer=None;context=None;gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment-dir',default=str(DEFAULT));p.add_argument('--gpu',required=True);p.add_argument('--through-tokens',type=int,default=67108864);p.add_argument('--smoke-steps',type=int);p.add_argument('--smoke-evaluate',action='store_true');a=p.parse_args()
    run(a.experiment_dir,a.gpu,a.through_tokens,a.smoke_steps,a.smoke_evaluate)
if __name__=='__main__':main()
