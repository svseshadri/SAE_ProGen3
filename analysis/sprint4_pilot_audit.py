"""Read-only reconciliation of the frozen pilot; no Optuna storage writes."""
from pathlib import Path
import json,sqlite3,hashlib
import numpy as np
import pandas as pd
import optuna
from optuna.trial import create_trial,TrialState
from optuna.distributions import json_to_distribution
import torch

PILOT=Path('topk_sae/sweeps/optuna_20261209')
OUT=Path('results/20261210/sprint4/pilot_analysis')

def nondominated(values):
    values=np.asarray(values)
    return np.array([not np.any(np.all(values<=p,axis=1)&np.any(values<p,axis=1)) for p in values])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=hashlib.sha256((PILOT/'study.db').read_bytes()).hexdigest()
    connection=sqlite3.connect(f'file:{(PILOT/"study.db").resolve()}?mode=ro&immutable=1',uri=True)
    exported=pd.read_csv(PILOT/'trials.csv').set_index('trial_number');audits=[];frozen=[];dynamics=[]
    for tid,number,state in connection.execute('SELECT trial_id,number,state FROM trials ORDER BY number'):
        assert state=='COMPLETE'
        attrs={key:json.loads(value) for key,value in connection.execute('SELECT key,value_json FROM trial_user_attributes WHERE trial_id=?',(tid,))}
        config=attrs['configuration'];metrics=attrs['metrics'];params={};distributions={}
        for name,value,distribution in connection.execute('SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?',(tid,)):
            dist=json_to_distribution(distribution);params[name]=dist.to_external_repr(value);distributions[name]=dist
        values=[r[0] for r in connection.execute('SELECT value FROM trial_values WHERE trial_id=? ORDER BY objective',(tid,))]
        directory=PILOT/'trials'/f'trial_{number:04d}';saved=json.loads((directory/'metrics.json').read_text())
        checkpoint=Path(metrics['checkpoint_path']);payload=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        checks={'configuration_agrees':config==json.loads((directory/'config.json').read_text())==payload['config'],
          'metrics_agree':all(saved[k]==v for k,v in metrics.items()),
          'objectives_agree':np.allclose(values,[metrics['relative_delta_nll_pct'],metrics['mean_l0']],rtol=0,atol=1e-12),
          'csv_agrees':all(np.isclose(exported.loc[number,k],metrics[k],rtol=1e-12,atol=1e-12) for k in ['relative_delta_nll_pct','mean_l0','nmse','kl_base_to_patched']),
          'checkpoint_tokens_agree':payload['tokens_processed']==metrics['tokens_processed']==4194304,
          'checkpoint_sha_agrees':hashlib.sha256(checkpoint.read_bytes()).hexdigest()==metrics['checkpoint_sha256'],
          'identity_exact':metrics['identity_max_abs_logit_difference']==0,'backbone_preserved':metrics['backbone_preserved'],
          'technical_qualified':attrs['qualified']}
        assert all(checks.values()),(number,checks)
        audits.append({'trial_number':number,**checks,**config,**metrics})
        frozen.append(create_trial(params=params,distributions=distributions,values=values,user_attrs=attrs))
        history=pd.read_csv(directory/'training_history.csv');dev=pd.read_csv(directory/'validation_history.csv')
        dynamics.append({'trial_number':number,'architecture':config['architecture'],'last_normalized_mse':dev.development_nmse.iloc[-1],
           'previous_normalized_mse':dev.development_nmse.iloc[-2],
           'last_quarter_relative_nmse_improvement':1-dev.development_nmse.iloc[-1]/dev.development_nmse.iloc[-2],
           'max_gradient_norm':history.gradient_norm.max(),'clipped_record_fraction':float(history.gradient_norm.gt(1).mean()),
           'scope':'sparse saved numerical records; no intermediate behavioral measurements'})
    connection.close();assert before==hashlib.sha256((PILOT/'study.db').read_bytes()).hexdigest()
    frame=pd.DataFrame(audits);frame.to_csv(OUT/'pilot_trial_audit.csv',index=False)
    front=frame.loc[nondominated(frame[['relative_delta_nll_pct','mean_l0']])]
    assert len(front)==8 and set(front.trial_number)==set(pd.read_csv(PILOT/'pareto_front.csv').trial_number)
    front.to_csv(OUT/'pilot_pareto_front_verified.csv',index=False)
    pd.DataFrame(dynamics).to_csv(OUT/'pilot_training_dynamics.csv',index=False)
    summaries=[]
    for parameter in ['architecture','d_sae','k','batch_size','weight_decay_enabled','jump_bandwidth_fraction']:
        if parameter=='weight_decay_enabled':groups=frame.groupby(frame.weight_decay.gt(0))
        else:groups=frame.groupby(parameter,dropna=False)
        for value,group in groups:
            summaries.append({'parameter':parameter,'value':value,'n':len(group),'median_relative_nll_pct':group.relative_delta_nll_pct.median(),
               'min_relative_nll_pct':group.relative_delta_nll_pct.min(),'median_l0':group.mean_l0.median(),'median_kl':group.kl_base_to_patched.median(),
               'median_utilization_train':group.training_dictionary_utilization.median(),'median_utilization_validation':group.validation_dictionary_utilization.median()})
    for value,group in frame.groupby(pd.cut(np.log10(frame.lr),[-5,-4,-3.5,-3,-2.5],include_lowest=True),observed=True):
        summaries.append({'parameter':'log10_lr_bin','value':str(value),'n':len(group),'median_relative_nll_pct':group.relative_delta_nll_pct.median(),'min_relative_nll_pct':group.relative_delta_nll_pct.min()})
    pd.DataFrame(summaries).to_csv(OUT/'pilot_hyperparameter_summary.csv',index=False)
    importance=[]
    for architecture in ['all','topk','batchtopk','jumprelu']:
        memory=optuna.create_study(directions=['minimize','minimize'])
        memory.add_trials([t for t in frozen if architecture=='all' or t.params['architecture']==architecture])
        for metric,index in [('relative_delta_nll_pct',0),('mean_l0',1),('kl_base_to_patched',None)]:
            target=(lambda t,i=index:t.values[i]) if index is not None else (lambda t:t.user_attrs['metrics']['kl_base_to_patched'])
            values=optuna.importance.get_param_importances(memory,target=target,evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42,n_trees=64))
            importance.extend({'stratum':architecture,'metric':metric,'parameter':p,'importance':v,'n':len(memory.trials),'scope':'exploratory conditional/intersection-space fANOVA; adaptive unequal sampling'} for p,v in values.items())
    pd.DataFrame(importance).to_csv(OUT/'pilot_hyperparameter_importance.csv',index=False)
    best_jump=int(frame.loc[frame.architecture.eq('jumprelu')].sort_values('relative_delta_nll_pct').trial_number.iloc[0])
    chosen=[67,82,58,best_jump]
    selection={'frozen_before_replication':True,'no_final_outcomes_accessed':True,'candidates':[
        {'source_trial':n,'configuration':next(t.user_attrs['configuration'] for t in frozen if t.user_attrs['configuration']==json.loads((PILOT/'trials'/f'trial_{n:04d}'/'config.json').read_text())),
         'new_init_seeds':[43,44] if n==67 else [43],'data_seed':42,'original_seed_reference':42,
         'rationale':{67:'best behavioral fidelity',82:'sparser TopK Pareto tradeoff',58:'BatchTopK Pareto sparse tradeoff',best_jump:'best JumpReLU fidelity'}[n]} for n in chosen]}
    (OUT/'pilot_candidate_selection.json').write_text(json.dumps(selection,indent=2))
    recommendation={'status':'PROPOSED; freeze only after expanded-data budget/resource checks','architectures':['topk','batchtopk','jumprelu'],
        'widths':[4096,8192,16384,32768],'target_sparsities':[8,16,24,32,48,64],
        'lr_log_range':[.0003,.003],'batch_sizes':[1024,2048,4096,8192],'weight_decay_nonzero_log_range':[1e-6,1e-3],
        'rationale':'All-100-trial evidence; remove lowest learning-rate region only after inspecting grouped support. Larger widths provisional, resource gate required. Retain alternative architectures; no controlled superiority inferred.',
        'lr_schedule':'constant reference; decay unvalidated','auxiliary_losses':'not enabled; utilization diagnostics required',
        'jump_bandwidth_fraction':[.05,.1,.2],'jump_penalty_log_range':[1e-4,1e-2]}
    (OUT/'pilot_search_space_recommendations.json').write_text(json.dumps(recommendation,indent=2))
    (OUT/'pilot_analysis_report.md').write_text(f'# Frozen pilot analysis\n\n100 COMPLETE records reconciled, checkpoint SHA/config/tokens verified. Database SHA unchanged: {before}. Eight Pareto configurations independently verified. No candidate meets5%.\n\nTrial67 has better fidelity than historical context but different training/normalization/budget. Other favorable configurations and architecture alternatives warrant replication. Grouped tables and per-architecture fANOVA describe associations, not controlled causes. Dictionary width, k, lr, batch-dependent optimizer-step count and limited budget are confounded.\n\nNumerical late-quarter improvement median: {pd.DataFrame(dynamics).last_quarter_relative_nmse_improvement.median():.6f}; positive late numerical improvement does not prove behavioral undertraining. No intermediate NLL/KL fabricated. Replication candidates/seeds frozen in pilot_candidate_selection.json.\n')
    print('Reconciled100; Pareto',front.trial_number.tolist(),'replication',chosen)
if __name__=='__main__':main()
