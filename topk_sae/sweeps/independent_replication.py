"""Isolated four-run fresh-init replication, user-launched only after readiness."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,json,signal,time,csv,gc,os,traceback
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.replication import advance_replica
from topk_sae.sweeps.cumulative import cumulative_dictionary_metrics
from topk_sae.sweeps.continuation import RestorableTrainer,sha256_file,preserve_rng
from topk_sae.sweeps.study_state import atomic_json,canonical_hash,exclusive_study_lock,utc_now
from topk_sae.sweeps.hardware import check_gpu,disk_check
from topk_sae.sweeps.finalization import append_once
from topk_sae.sweeps.evaluation import EvaluationContext,ProtocolFailure
from topk_sae.dataset.indexed_cache import IndexedActivationCache
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/20261213/sprint6a';PREP=BASE/'replication_preparation';DATA=ROOT/'results/20261210/sprint4/data';DEFAULT=ROOT/'results/20261213/independent_replications';UUID='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c';STOP=False


def stopping(*_):
    global STOP
    STOP=True


def run(directory,gpu,smoke_steps=None):
    global STOP
    STOP=False;directory=Path(directory).resolve()
    if smoke_steps is not None and (not 1<=smoke_steps<=64 or directory==DEFAULT.resolve()):raise ValueError('Shortsmoke requires separate directory and1–64steps')
    directory.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((PREP/'replication_manifest.json').read_text());digest=canonical_hash(manifest)
    if smoke_steps is None:
        ready=json.loads((PREP/'readiness.json').read_text())
        if not ready.get('ready') or ready['manifest_hash']!=digest:raise ProtocolFailure('Replicationpreflightincomplete')
        for name,h in ready['source_sha256'].items():
            if sha256_file(name)!=h:raise ProtocolFailure('Replication source changed')
    if gpu not in ['7',UUID] or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID:raise ProtocolFailure('OnlyauthorizedGPU7UUIDvisibilitysupported')
    hardware=check_gpu(gpu,authorized_uuid=UUID);disk_check(directory,20);signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    with exclusive_study_lock(directory) as owner:
        start=time.perf_counter();context=EvaluationContext(DATA,cohort='budget_development',rich_metrics=True)
        if smoke_steps is not None:context.cohort=context.cohort.iloc[:4]
        raw=IndexedActivationCache(DATA/'train_index.csv');dev=IndexedActivationCache(DATA/'development_index.csv')[:4096];norm=torch.load(DATA/'normalization.pt',weights_only=False)
        assert sha256_file(DATA/'normalization.pt')==manifest['normalization_sha256'] and sha256_file(DATA/'data_manifest.json')==manifest['dataset_manifest_sha256']
        jobs=manifest['jobs'][:1] if smoke_steps is not None else manifest['jobs'];trainer=None
        def status(state,**values):
            r={'process_status':state,'PID':os.getpid(),'host':owner['host'],'heartbeat':utc_now(),'manifest_hash':digest,'elapsed_seconds':time.perf_counter()-start,'smoke_only':smoke_steps is not None,'hardware':hardware,**values};atomic_json(directory/'status.json',r);return r
        status('STARTING');completed=[]
        try:
            for job in jobs:
                name=job['name'];folder=directory/name;folder.mkdir(parents=True,exist_ok=True);latest=folder/'latest.pt'
                if latest.exists():
                    p=torch.load(latest,map_location='cpu',weights_only=False);assert p['protocol_hash']==digest and p['config']==job['config'];trainer=RestorableTrainer.restore(p,len(raw),'cuda:0',norm['input_mean'],norm['input_std']);del p
                else:trainer=RestorableTrainer.fresh(job['config'],raw,norm['input_mean'],norm['input_std'],'cuda:0')
                trainer.provenance={'fresh_independent_initialization':True,'source_trial':job['source_trial'],'reference_sha256':job['reference_sha256'],'initialization_seed':job['config']['seed'],'data_order_seed':42,'dataset_manifest_sha256':manifest['dataset_manifest_sha256'],'normalization_sha256':manifest['normalization_sha256'],'legacy_prefix_policy':'train-modeprojection at8/16/24/33Mbeforemetrics; subsequentmetricsclone/RNGisolated'}
                limit=trainer.tokens+smoke_steps*job['config']['batch_size'] if smoke_steps is not None else manifest['token_budget']
                protocol={'sweep_validation_evaluation_milestones':manifest['full_validation_milestones']};last_save=last_log=time.perf_counter();history=folder/'training_history.csv';empty=not history.exists()
                if smoke_steps is None:
                    for token in manifest['evaluation_milestones']:
                        archived=folder/f'milestone_{token}.pt'
                        if archived.exists():evaluate_replica(archived,folder,context,token,job,manifest)
                with history.open('a',newline='') as stream:
                    writer=None
                    while trainer.tokens<limit and not STOP:
                        row=advance_replica(trainer,raw,dev);row.pop('legacy_prefix',None)
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(row))
                            if empty:writer.writeheader()
                        writer.writerow(row)
                        if smoke_steps is not None or time.perf_counter()-last_log>10:
                            stream.flush();status('RUNNING',job=name,tokens=trainer.tokens,step=trainer.step_count);print(name,trainer.tokens,row['loss'],flush=True);last_log=time.perf_counter()
                        milestone=smoke_steps is None and trainer.tokens in manifest['evaluation_milestones']
                        if milestone or time.perf_counter()-last_save>=60:trainer.save(latest,digest,context.fingerprint);last_save=time.perf_counter()
                        if milestone:
                            path=folder/f'milestone_{trainer.tokens}.pt';trainer.save(path,digest,context.fingerprint);evaluate_replica(path,folder,context,trainer.tokens,job,manifest)
                    trainer.save(latest,digest,context.fingerprint)
                if STOP:return status('STOPPED',job=name,tokens=trainer.tokens,steps=trainer.step_count,checkpoint=str(latest))
                if smoke_steps is not None:
                    # Small livebehavior and fulltrainingdictionarypath; never countsasfinalvalidation.
                    from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
                    with preserve_rng():
                        clone=trainer.evaluation_clone();metrics,seq=context.evaluate(clone,trainer.mean,trainer.std);dictionary,arrays=evaluate_final_dictionary(clone,trainer.mean,trainer.std,DATA);metrics.update(dictionary);np.savez_compressed(folder/'smoke_dictionary.npz',**arrays);seq.to_csv(folder/'smoke_sequences.csv',index=False);atomic_json(folder/'smoke_metrics.json',metrics)
                completed.append({'job':name,'tokens':trainer.tokens,'steps':trainer.step_count,'checkpoint_sha256':sha256_file(latest)});del trainer;trainer=None;gc.collect();torch.cuda.empty_cache()
            return status('SMOKE_COMPLETE' if smoke_steps is not None else 'COMPLETE',jobs=completed,wall_seconds=time.perf_counter()-start,peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
        except BaseException:
            if trainer is not None:trainer.save(latest,digest,context.fingerprint)
            atomic_json(directory/'failure.json',{'traceback':traceback.format_exc()});status('FAILED');raise


def evaluate_replica(path,folder,context,token,job,manifest):
    """Same validated metrics/dictionary, isolated from training; no old report writes."""
    destination=folder/f'evaluation_{token}'
    if (destination/'complete.json').exists():return
    from topk_sae.models.screening_sae import build_screening_sae
    from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
    from topk_sae.sweeps.large_protocol import quality
    destination.mkdir(exist_ok=True)
    with preserve_rng():
        p=torch.load(path,map_location='cpu',weights_only=False);clone=build_screening_sae(p['config']).cuda();clone.load_state_dict(p['model_state_dict']);mean=p['input_mean'].cuda();std=p['input_std'].cuda();dictionary,arrays=evaluate_final_dictionary(clone,mean,std,DATA);np.savez_compressed(destination/'final_dictionary.npz',**arrays);original=context.cohort.copy();groups=[]
        if token!=33554432:groups.append(('development',original))
        if token in manifest['full_validation_milestones']:groups.append(('validation',pd.read_csv(DATA/'validation_cohort.csv')))
        all_metrics={}
        for name,cohort in groups:
            context.cohort=cohort;m,seq=context.evaluate(clone,mean,std);m.update(dictionary);m.update(tokens_processed=token,optimizer_steps=p['step'],seed=job['config']['seed'],data_seed=42,source_trial=job['source_trial'],checkpoint_sha256=sha256_file(path));m.update(cumulative_dictionary_metrics(p['training_firing_counts'],p['config']['d_sae']));m['gradient_clipping_fraction']=p['clipped_steps']/p['step'];m.update(quality(m,token));all_metrics[name]=m;seq.to_csv(destination/f'{name}_sequences.csv',index=False)
            if context.last_diagnostics:np.savez_compressed(destination/f'{name}_diagnostics.npz',**context.last_diagnostics)
        context.cohort=original;atomic_json(destination/'metrics.json',all_metrics);atomic_json(destination/'complete.json',{'tokens':token,'checkpoint_sha256':sha256_file(path),'completed_utc':utc_now()})
    date=datetime.now(ZoneInfo('America/New_York'));report=ROOT/'project_reports'/f'PROJECT_UPDATE_{date:%m%d%y}.md';marker=f'<!-- independentreplication {job["name"]} tokens{token} -->'
    append_once(report,marker,'\n\n'+marker+f'\n## Independent conventional replication milestone\n\n{job["name"]}, {token}tokens. ReservedconfirmationNOTRUN. Artifacts:`{destination}`.\n\n```json\n'+json.dumps(all_metrics,indent=2)+'\n```\n',PREP/'report.lock')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',required=True);parser.add_argument('--experiment-dir',default=str(DEFAULT));parser.add_argument('--smoke-steps',type=int);a=parser.parse_args();run(a.experiment_dir,a.gpu,a.smoke_steps)
if __name__=='__main__':main()
