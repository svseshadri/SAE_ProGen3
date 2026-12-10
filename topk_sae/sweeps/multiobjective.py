"""Single-writer persistent, paired-behavior/L0 architecture screening.

Production is user-launched only. This module is also used by isolated smoke studies.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import yaml
import optuna
import torch
from optuna.trial import TrialState
from topk_sae.sweeps.evaluation import EvaluationContext, CandidateNumerics, ProtocolFailure
from topk_sae.sweeps.training import train_candidate, atomic_checkpoint, InterruptedTrial
from topk_sae.sweeps.study_state import (atomic_json, canonical_hash, create_study, exclusive_study_lock,
    remaining_budget, recover_stale_running, sqlite_locking_probe, utc_now)
from topk_sae.sweeps.search_protocol import suggest_configuration,validate_configuration,qualify
from topk_sae.sweeps.exports import export_study,save_sampler
from topk_sae.sweeps.hardware import check_gpu,disk_check

STOP_REQUESTED=False


def request_stop(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_configuration(directory,total_trials=None):
    directory=Path(directory).resolve()
    config=yaml.safe_load((directory/'sweep_config.yaml').read_text())
    required={'study_name','total_trials','token_budget','data_directory','enabled_architectures','production','consecutive_failure_limit'}
    if required-set(config):raise ValueError(f'Missing configuration fields {required-set(config)}')
    if total_trials is not None and total_trials!=config['total_trials']:raise ValueError('CLI budget cannot change the frozen study total')
    expected_total=200 if config.get('sampler_type')=='tpe_constrained' else 100
    if config['production'] and config['total_trials']!=expected_total:raise ValueError(f'Production requires exactly {expected_total} terminal attempts')
    if not set(config['enabled_architectures']).issubset({'topk','batchtopk','jumprelu'}):raise ValueError('Unsupported architecture')
    if config.get('training_objectives',['reconstruction'])!=['reconstruction']:raise ValueError('Behavior-aware training is excluded until separately validated')
    if config['token_budget']<=0 or config['token_budget']%8192:raise ValueError('Frozen screening token budget must be positive and divisible by all activation-token batches')
    from topk_sae.sweeps.search_protocol import QUALIFICATION
    if config.get('qualification')!=QUALIFICATION:raise ProtocolFailure('Qualification configuration differs from implemented frozen rules')
    if config.get('sampler_type')=='tpe_constrained':
        from topk_sae.sweeps.large_protocol import PRODUCTION_QUALITY
        if config.get('production_quality')!=PRODUCTION_QUALITY:raise ProtocolFailure('Production targets differ from implemented frozen criteria')
        space=config['search_space']
        if not set(space['widths']).issubset({1024,4096,8192,16384,32768}) or not set(space['target_sparsities']).issubset({8,16,24,32,48,64}):raise ProtocolFailure('Unvalidated architecture search choices')
        if not 0<space['lr_min']<=space['lr_max']:raise ProtocolFailure('Invalid learning-rate range')
    data=Path(config['data_directory']).resolve()
    manifest=json.loads((data/'data_manifest.json').read_text())
    if config.get('sampler_type')=='tpe_constrained':
        if file_hash(data/'eligibility_policy.json')!=manifest['policy_sha256']:raise ProtocolFailure('Eligibility policy changed')
        if file_hash(manifest['eligibility_catalog_path'])!=manifest['eligibility_catalog_sha256']:raise ProtocolFailure('Functional catalog changed')
        for entry in manifest['cache_fingerprints']:
            source=Path(entry['path']);stat=source.stat()
            if stat.st_size!=entry['bytes'] or stat.st_mtime_ns!=entry['mtime_ns']:raise ProtocolFailure('Frozen source cache changed')
            if entry.get('sha256') and file_hash(source)!=entry['sha256']:raise ProtocolFailure('Cache metadata changed')
    for name,entry in manifest['partitions'].items():
        if file_hash(data/f'{name}_cohort.csv')!=entry['cohort_sha256']:raise ProtocolFailure('Frozen cohort changed')
        if name!='final':
            if 'index_sha256' in entry:
                if file_hash(data/f'{name}_index.csv')!=entry['index_sha256']:raise ProtocolFailure('Frozen activation index changed')
                from topk_sae.dataset.indexed_cache import IndexedActivationCache
                IndexedActivationCache(data/f'{name}_index.csv')
            elif file_hash(data/f'{name}_activations.npy')!=entry['activation_sha256']:raise ProtocolFailure('Frozen activations changed')
    if file_hash(data/'normalization.pt')!=manifest['normalization_sha256']:raise ProtocolFailure('Normalization changed')
    config['data_directory']=str(data)
    return config,manifest


def verify_readiness(directory,config):
    if not config['production']:return
    path=Path(directory)/'readiness.json'
    if not path.exists():raise ProtocolFailure('Production preflight not finalized; do not launch')
    ready=json.loads(path.read_text())
    if not ready.get('ready'):raise ProtocolFailure('Production launch gates have not all passed')
    if ready['config_sha256']!=file_hash(Path(directory)/'sweep_config.yaml'):raise ProtocolFailure('Configuration changed after preflight')
    for name,expected in ready['source_sha256'].items():
        if file_hash(name)!=expected:raise ProtocolFailure(f'Source changed after preflight: {name}')
    if optuna.__version__!='4.5.0':raise ProtocolFailure('Pinned Optuna version changed')


def initialize(directory):
    directory=Path(directory).resolve();config,manifest=read_configuration(directory)
    for name in ['checkpoints','trials','figures','logs','manifests']: (directory/name).mkdir(exist_ok=True)
    with exclusive_study_lock(directory):
        probe=sqlite_locking_probe(directory/'logs')
        study=create_study(directory,config['study_name'],42)
        protocol={'configuration':config,'dataset_manifest':manifest,'config_sha256':file_hash(directory/'sweep_config.yaml'),
                  'objective_1':'mean(sequence 100*(NLL_full_SAE_reconstruction-NLL_same_process_baseline)/NLL_same_process_baseline)',
                  'objective_2':('sequence-weighted mean KL(native||reconstruction) over residue-prediction positions; measured L0 constrained16–32' if config.get('sampler_type')=='tpe_constrained' else 'mean actual count(z>0) over frozen validation residue tokens; token-weighted'),
                  'directions':['minimize','minimize'],'active_coefficient_convention':'strictly >0, after ReLU/top-k or JumpReLU gating',
                  'batchtopk_evaluation_unit':'all nonpadding CLM tokens of one protein; measured residue L0, not configured k',
                  'training_objective':'normalized reconstruction MSE plus JumpReLU-specific surrogate L0 regularizer where applicable',
                  'checkpoint_selection':'final common-token-budget parameters, not early best',
                  'initialization':'fresh SAE each trial, init seed42 and independent data RNG seed42; JumpReLU training-only 128-token threshold calibration',
                  'recovery':'retain completed records; verified stale RUNNING becomes FAIL; graceful interrupted trial PRUNED; no within-trial resume',
                  'sampler_resume':'persisted pickle after callbacks; exact uninterrupted suggestion stream not guaranteed after abrupt process death',
                  'sqlite_probe':probe,'qualification':config['qualification'],'qualification_rationale':config['qualification_rationale']}
        fingerprint=canonical_hash({'configuration':config,'dataset_manifest':manifest})
        previous=study.user_attrs.get('protocol_hash')
        if previous and previous!=fingerprint:raise ProtocolFailure('Persistent study protocol changed')
        study.set_user_attr('protocol_hash',fingerprint)
        atomic_json(directory/'protocol.json',protocol)
        import pandas as pd
        inputs=[]
        for partition,entry in manifest['partitions'].items():
            inputs.append({'partition':partition,'path':str(Path(config['data_directory'])/f'{partition}_cohort.csv'),'sha256':entry['cohort_sha256'],'scope':'cohort metadata only' if partition=='final' else 'frozen cohort'})
            if partition!='final' and 'activation_sha256' in entry:inputs.append({'partition':partition,'path':str(Path(config['data_directory'])/f'{partition}_activations.npy'),'sha256':entry['activation_sha256'],'scope':'cached all-CLM activations'})
        for partition,entry in manifest['partitions'].items():
            if 'index_sha256' in entry:inputs.append({'partition':partition,'path':str(Path(config['data_directory'])/f'{partition}_index.csv'),'sha256':entry['index_sha256'],'scope':'indexed metadata; reserved final outcomes not read' if partition=='final' else 'zero-copy activation index'})
        inputs.append({'partition':'train','path':str(Path(config['data_directory'])/'normalization.pt'),'sha256':manifest['normalization_sha256'],'scope':'training-only normalization'})
        pd.DataFrame(inputs).to_csv(directory/'manifests/input_manifest.csv',index=False)
        export_study(study,directory,config['total_trials'],'NOT_STARTED')
    return config


def run(directory,gpu,total_trials=None,max_attempts_this_run=None):
    global STOP_REQUESTED
    STOP_REQUESTED=False;directory=Path(directory).resolve()
    config,manifest=read_configuration(directory,total_trials);verify_readiness(directory,config)
    if config['production'] and max_attempts_this_run is not None:raise ValueError('Limited invocation is smoke-only')
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    with exclusive_study_lock(directory) as owner:
        gpu_info=check_gpu(gpu,authorized_uuid=config.get('authorized_gpu_uuid'));disk_free=disk_check(directory,config.get('minimum_disk_gb',40))
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu_info['uuid']:raise ProtocolFailure('Launcher did not pin the approved GPU UUID')
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['WANDB_MODE']='disabled'
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
        torch.manual_seed(42)
        config_hash=canonical_hash({'configuration':config,'dataset_manifest':manifest})
        study=create_study(directory,config['study_name'],42)
        if study.user_attrs.get('protocol_hash')!=config_hash:raise ProtocolFailure('Study must be initialized with the same frozen protocol')
        if config.get('enqueue_reference_trials'):
            from topk_sae.sweeps.large_protocol import enqueue_startup
            enqueue_startup(study,config['enqueue_reference_trials'])
        recovered=recover_stale_running(study,True)
        for number in recovered:
            trial_dir=directory/'trials'/f'trial_{number:04d}';trial_dir.mkdir(parents=True,exist_ok=True)
            atomic_json(trial_dir/'recovery_status.json',{'state':'FAIL','reason':'previous writer absent; verified exclusive ownership; interrupted attempt counts toward total','utc':utc_now()})
        remaining=remaining_budget(study,config['total_trials'])
        atomic_json(directory/'environment.json',{'pid':os.getpid(),'host':owner['host'],'gpu':gpu_info,'torch':torch.__version__,
            'torch_cuda':torch.version.cuda,'optuna':optuna.__version__,'python':sys.executable,'config_hash':config_hash,
            'disk_free_gib':disk_free,'launch_timestamp':owner['started_utc'],'offline':True,'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG')})
        export_study(study,directory,config['total_trials'],'STARTING',gpu=gpu_info)
        context=None;consecutive=0;invocation_completed=0
        for previous in reversed(study.get_trials(deepcopy=False)):
            if previous.state==TrialState.FAIL:consecutive+=1
            elif previous.state in {TrialState.COMPLETE,TrialState.PRUNED}:break
        if consecutive>=config['consecutive_failure_limit']:raise ProtocolFailure('Persisted consecutive-failure safeguard requires investigation')
        def export(status='RUNNING',progress=None):
            return export_study(study,directory,config['total_trials'],status,progress,gpu_info)
        def objective(trial):
            trial_dir=directory/'trials'/f'trial_{trial.number:04d}';trial_dir.mkdir(parents=True,exist_ok=True)
            log=(trial_dir/'trial.log').open('a',buffering=1);model=None;payload=None
            if config.get('sampler_type')=='tpe_constrained':
                from topk_sae.sweeps.large_protocol import suggest,validate
                candidate=suggest(trial,config['enabled_architectures'],config['search_space']);validate(candidate,config['token_budget'],config['search_space'])
            else:
                candidate=suggest_configuration(trial,config['enabled_architectures'],config.get('search_space'))
                validate_configuration(candidate,config['token_budget'])
            atomic_json(trial_dir/'config.json',candidate)
            trial.set_user_attr('configuration',candidate);trial.set_user_attr('protocol_hash',config_hash)
            trial.set_user_attr('backbone_fingerprint',context.fingerprint)
            trial.set_user_attr('init_seed',42);trial.set_user_attr('data_seed',42)
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            def progress(**record):
                log.write(json.dumps(record)+'\n');print(f'trial={trial.number} tokens={record["tokens_processed"]}/{config["token_budget"]} loss={record["loss"]:.6f}',flush=True)
                export(progress={'current_trial_number':trial.number,**record})
            try:
                if not config['production'] and trial.number in config.get('injected_failure_trials',[]):
                    raise CandidateNumerics('Controlled smoke-only trial failure')
                model,mean,std,training,payload=train_candidate(candidate,config['token_budget'],config['data_directory'],trial_dir,
                    'cuda:0',config_hash,context.fingerprint,progress,lambda:STOP_REQUESTED)
                dictionary_metrics={}
                if config.get('sampler_type')=='tpe_constrained':
                    from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
                    dictionary_metrics,dictionary_arrays=evaluate_final_dictionary(model,mean,std,config['data_directory'])
                    import numpy as np
                    np.savez_compressed(trial_dir/'final_dictionary_diagnostics.npz',**dictionary_arrays)
                metrics,per_sequence=context.evaluate(model,mean,std)
                metrics.update(dictionary_metrics)
                per_sequence.to_csv(trial_dir/'sequence_metrics.csv',index=False)
                if context.last_diagnostics:
                    import numpy as np
                    np.savez_compressed(trial_dir/'dictionary_diagnostics.npz',**context.last_diagnostics)
                metrics.update(training)
                metrics['training_calibration_tokens']=128 if candidate['architecture']=='jumprelu' else 0
                metrics['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated()
                metrics['total_trial_wall_seconds']=time.perf_counter()-start
                if config.get('sampler_type')=='tpe_constrained':
                    from topk_sae.sweeps.large_protocol import quality
                    metrics.update(quality(metrics,config['token_budget']));trial.set_user_attr('sparsity_constraints',metrics['sparsity_constraints'])
                else:metrics.update(qualify(metrics,config['token_budget']))
                checkpoint=directory/'checkpoints'/f'trial_{trial.number:04d}.pt';payload['metrics']=metrics
                atomic_checkpoint(checkpoint,payload)
                metrics.update(checkpoint_path=str(checkpoint),checkpoint_bytes=checkpoint.stat().st_size,checkpoint_sha256=file_hash(checkpoint))
                atomic_json(trial_dir/'metrics.json',metrics)
                for key in ['qualified','qualification_failures','below_original_5pct_target']:trial.set_user_attr(key,metrics[key])
                trial.set_user_attr('metrics',metrics)
                recovery=trial_dir/'recovery.pt'
                if recovery.exists():recovery.unlink()  # only this new successful trial's redundant recovery, never historical checkpoints
                objectives=[metrics['relative_delta_nll_pct'],metrics['kl_base_to_patched'] if config.get('sampler_type')=='tpe_constrained' else metrics['mean_l0']]
                log.write(json.dumps({'state':'COMPLETE','objectives':objectives,'objective_names':study.metric_names})+'\n')
                return tuple(objectives)
            except InterruptedTrial as error:
                trial.set_user_attr('failure_reason',str(error));atomic_json(trial_dir/'metrics.json',{'state':'PRUNED','interrupted':True,'reason':str(error)})
                raise optuna.TrialPruned(str(error)) from error
            except BaseException as error:
                reason=traceback.format_exc();trial.set_user_attr('failure_reason',reason);log.write(reason)
                atomic_json(trial_dir/'metrics.json',{'state':'FAIL','exception_type':type(error).__name__,'reason':reason})
                raise
            finally:
                log.close();model=None;payload=None;gc.collect();torch.cuda.empty_cache()
        def callback(study,trial):
            nonlocal consecutive,invocation_completed
            invocation_completed+=1;consecutive=consecutive+1 if trial.state==TrialState.FAIL else 0
            save_sampler(study,directory);export()
            from topk_sae.sweeps.sweep_figures import generate_figures
            try:generate_figures(directory)
            except Exception: (directory/'logs'/'plot_failures.log').open('a').write(traceback.format_exc())
            if consecutive>=config['consecutive_failure_limit']:raise ProtocolFailure('Consecutive trial-failure safeguard triggered')
            if STOP_REQUESTED or (max_attempts_this_run and invocation_completed>=max_attempts_this_run):study.stop()
        try:
            if remaining:
                context=EvaluationContext(config['data_directory'],cohort=config.get('evaluation_cohort','validation'),rich_metrics=config.get('sampler_type')=='tpe_constrained')
                atomic_json(directory/'runtime_protocol_verification.json',context.preflight)
                study.optimize(objective,n_trials=remaining,n_jobs=1,callbacks=[callback],
                               catch=(CandidateNumerics,torch.cuda.OutOfMemoryError),gc_after_trial=True)
            status='COMPLETE' if remaining_budget(study,config['total_trials'])==0 else 'STOPPED'
            summary=export(status)
            if status=='COMPLETE':
                from topk_sae.sweeps.finalization import finalize
                finalize(directory,config,study,summary)
            return summary
        except BaseException:
            atomic_json(directory/'fatal_error.json',{'utc':utc_now(),'traceback':traceback.format_exc()});export('FATAL')
            raise
        finally:
            context=None;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',required=True);p.add_argument('--gpu',required=False)
    p.add_argument('--analyze-only',action='store_true');p.add_argument('--total-trials',type=int);p.add_argument('--initialize-only',action='store_true');p.add_argument('--max-attempts-this-run',type=int)
    a=p.parse_args()
    if a.analyze_only:
        directory=Path(a.study_dir).resolve();config,_=read_configuration(directory)
        with exclusive_study_lock(directory):
            study=create_study(directory,config['study_name'],42)
            export_study(study,directory,config['total_trials'],'ANALYZED')
            from topk_sae.sweeps.sweep_figures import generate_figures
            generate_figures(directory)
    elif a.initialize_only:initialize(a.study_dir)
    else:
        if not a.gpu:p.error('--gpu is required for execution')
        run(a.study_dir,a.gpu,a.total_trials,a.max_attempts_this_run)

if __name__=='__main__':main()
