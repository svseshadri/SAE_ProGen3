"""Atomic convenient summaries; Optuna SQLite remains authoritative."""
from __future__ import annotations
import json
import os
from pathlib import Path
import pickle
import tempfile
import pandas as pd
from optuna.trial import TrialState
from topk_sae.sweeps.study_state import atomic_json, utc_now, TERMINAL


def atomic_csv(frame,path):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp');frame.to_csv(temporary,index=False);os.replace(temporary,path)


def save_sampler(study,directory):
    path=Path(directory)/'sampler.pkl'
    fd,temporary=tempfile.mkstemp(dir=path.parent,prefix='sampler.',suffix='.tmp')
    with os.fdopen(fd,'wb') as stream:pickle.dump(study.sampler,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def load_sampler(directory):
    path=Path(directory)/'sampler.pkl'
    if path.exists():
        with path.open('rb') as stream:return pickle.load(stream)
    return None


def export_study(study,directory,total,status='RUNNING',progress=None,gpu=None):
    directory=Path(directory);rows=[]
    kl_objective=study.metric_names==['relative_delta_nll_pct','kl_base_to_patched']
    for trial in study.get_trials(deepcopy=False):
        row={'trial_number':trial.number,'state':trial.state.name,
             'relative_delta_nll_pct':trial.values[0] if trial.values else None,
             'mean_l0':trial.values[1] if trial.values and not kl_objective else trial.user_attrs.get('metrics',{}).get('mean_l0'),
             'kl_base_to_patched':trial.values[1] if trial.values and kl_objective else trial.user_attrs.get('metrics',{}).get('kl_base_to_patched'),
             'started':str(trial.datetime_start),'completed':str(trial.datetime_complete),
             'qualified':trial.user_attrs.get('qualified',False),
             'below_original_5pct_target':trial.user_attrs.get('below_original_5pct_target',False),
             'failure_reason':trial.user_attrs.get('failure_reason','')}
        row.update(trial.user_attrs.get('configuration',{}));row.update(trial.params)
        row['qualification_failures']=json.dumps(trial.user_attrs.get('qualification_failures',[]))
        row.update({key:value for key,value in trial.user_attrs.get('metrics',{}).items() if isinstance(value,(int,float,bool,str))})
        rows.append(row)
    columns=['trial_number','state','relative_delta_nll_pct','kl_base_to_patched','mean_l0','qualified','below_original_5pct_target','failure_reason']
    frame=pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    atomic_csv(frame,directory/'trials.csv')
    front_numbers={trial.number for trial in study.best_trials}
    front=frame.loc[frame.trial_number.isin(front_numbers)]
    atomic_csv(front,directory/'pareto_front.csv')
    if kl_objective:
        import numpy as np
        valid=frame.loc[frame.state.eq('COMPLETE')]
        points=valid[['relative_delta_nll_pct','mean_l0']].to_numpy()
        keep=[not np.any(np.all(points<=p,axis=1)&np.any(points<p,axis=1)) for p in points]
        atomic_csv(valid.loc[keep],directory/'sparsity_fidelity_front.csv')
    qualified=front.loc[front.qualified.eq(True)]
    atomic_json(directory/'best_configurations.json',{'pareto_trial_numbers':sorted(front_numbers),
        'qualified_pareto_configurations':[{k:(None if pd.isna(v) else v) for k,v in row.items()} for row in qualified.to_dict(orient='records')],
        'objective_names':study.metric_names,
        'confirmation':'screening only; no independent final evaluation or seed replication',
        'sampler_resume':'sampler pickle persisted after terminal callbacks; abrupt death can lose uncommitted suggestion RNG progress; SQLite trial records remain authoritative'})
    counts={state.name:sum(t.state==state for t in study.get_trials(deepcopy=False)) for state in TrialState}
    completed=[t for t in study.get_trials(deepcopy=False) if t.state==TrialState.COMPLETE and t.values]
    summary={'study_name':study.study_name,'process_id':os.getpid(),'hostname':__import__('socket').gethostname(),
       'last_heartbeat':utc_now(),'process_status':status,'completed_trials':counts['COMPLETE'],'failed_trials':counts['FAIL'],
       'pruned_trials':counts['PRUNED'],'waiting_trials':counts['WAITING'],'running_trials':counts['RUNNING'],
       'terminal_attempts':sum(counts[s.name] for s in TERMINAL),'total_terminal_budget':total,
       'remaining_trials':max(0,total-sum(counts[s.name] for s in TERMINAL)),'pareto_front_size':len(front),
       'lowest_relative_nll_degradation':min((t.values[0] for t in completed),default=None),
       'study_directory':str(directory.resolve()),
       'lowest_kl_divergence':min((t.user_attrs['metrics']['kl_base_to_patched'] for t in completed if 'kl_base_to_patched' in t.user_attrs.get('metrics',{})),default=None),
       'technically_qualified_candidates':sum(t.user_attrs.get('qualified',False) for t in completed),
       'candidates_below_5pct_point_estimate':sum(t.values[0]<5 for t in completed),
       'lowest_mean_l0':min((t.user_attrs.get('metrics',{}).get('mean_l0',t.values[1] if not kl_objective else float('inf')) for t in completed),default=None),
       'qualified_trials_below_5pct':sum(t.user_attrs.get('below_original_5pct_target',False) for t in completed),
       'current_training_progress':progress or {},'current_trial_number':(progress or {}).get('current_trial_number'),
       'physical_gpu_index':(gpu or {}).get('physical_index'),'gpu_uuid':(gpu or {}).get('uuid'),
       'logical_cuda_device':(gpu or {}).get('logical_device'),'launch_timestamp':json.loads((directory/'owner.json').read_text()).get('started_utc') if (directory/'owner.json').exists() else None,'gpu':gpu or {}}
    atomic_json(directory/'status.json',summary)
    if status in {'COMPLETE','STOPPED','FATAL'}:atomic_json(directory/'summary.json',summary)
    manifest=[]
    for t in study.get_trials(deepcopy=False):
        m=t.user_attrs.get('metrics',{})
        if m.get('checkpoint_path'):
            manifest.append({'trial_number':t.number,'path':m['checkpoint_path'],'bytes':m.get('checkpoint_bytes'),
                             'sha256':m.get('checkpoint_sha256'),'selection':'final common-budget checkpoint'})
    (directory/'manifests').mkdir(exist_ok=True)
    atomic_csv(pd.DataFrame(manifest,columns=['trial_number','path','bytes','sha256','selection']),directory/'manifests/checkpoint_manifest.csv')
    atomic_csv(frame,directory/'manifests/experiment_manifest.csv')
    return summary
