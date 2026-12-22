"""Immutable SQLite200-trial reconciliation and independently filtered frontiers."""
from pathlib import Path
import json,sqlite3,hashlib,time,gc
import pandas as pd
import numpy as np
import torch
import optuna
from optuna.distributions import json_to_distribution
from optuna.trial import create_trial
from analysis.dictionary.pareto import population_front

SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus');OUT=Path('results/20261211/sprint5')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(8388608),b''):h.update(block)
 return h.hexdigest()

def read_only_connection(path):
    """Immutable SQLite access prevents accidental study mutations."""
    return sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro&immutable=1',uri=True)

def main():
    audit=OUT/'audit';audit.mkdir(exist_ok=True);start=time.perf_counter();before=sha(SOURCE/'study.db')
    connection=read_only_connection(SOURCE/"study.db")
    states=connection.execute('SELECT state,COUNT(*) FROM trials GROUP BY state').fetchall();assert states==[('COMPLETE',200)],states
    exported=pd.read_csv(SOURCE/'trials.csv').set_index('trial_number');all_rows=[];issues=[];trials=[];curve_rows=[];checkpoint_rows=[]
    for tid,number,state in connection.execute('SELECT trial_id,number,state FROM trials ORDER BY number'):
        attrs={k:json.loads(v) for k,v in connection.execute('SELECT key,value_json FROM trial_user_attributes WHERE trial_id=?',(tid,))}
        system={k:json.loads(v) for k,v in connection.execute('SELECT key,value_json FROM trial_system_attributes WHERE trial_id=?',(tid,))}
        config=attrs['configuration'];metrics=attrs['metrics'];directory=SOURCE/'trials'/f'trial_{number:04d}'
        params={};distributions={}
        for name,value,dist_json in connection.execute('SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?',(tid,)):
            dist=json_to_distribution(dist_json);params[name]=dist.to_external_repr(value);distributions[name]=dist
        values=[v[0] for v in connection.execute('SELECT value FROM trial_values WHERE trial_id=? ORDER BY objective',(tid,))]
        local=json.loads((directory/'metrics.json').read_text());local_config=json.loads((directory/'config.json').read_text())
        sequences=pd.read_csv(directory/'sequence_metrics.csv');arrays=np.load(directory/'dictionary_diagnostics.npz')
        actual_l0=float(arrays['token_l0'].mean());actual_nll=float(sequences.relative_nll_degradation_pct.mean());actual_kl=float(sequences.kl_base_to_patched.mean())
        expected_constraints=[16-metrics['mean_l0'],metrics['mean_l0']-32]
        checkpoint=Path(metrics['checkpoint_path']);payload=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        digest=sha(checkpoint)
        checks={'objective_values_match':bool(np.allclose(values,[actual_nll,actual_kl],rtol=0,atol=1e-10)),
          'measured_l0_match':abs(actual_l0-metrics['mean_l0'])<1e-12,
          'constraint_attrs_match':bool(np.allclose(attrs['sparsity_constraints'],expected_constraints,atol=1e-12,rtol=0)),
          'sampler_constraints_match':bool(np.allclose(system.get('constraints',expected_constraints),expected_constraints,atol=1e-12,rtol=0)),
          'local_config_match':config==local_config==payload['config'],
          'local_metrics_match':all(local[k]==v for k,v in metrics.items()),
          'csv_match':all(np.isclose(exported.loc[number,k],metrics[k],atol=1e-10,rtol=1e-12) for k in ['relative_delta_nll_pct','kl_base_to_patched','mean_l0','final_training_corpus_dictionary_utilization']),
          'checkpoint_hash_match':digest==metrics['checkpoint_sha256'],
          'checkpoint_token_step_match':payload['tokens_processed']==metrics['tokens_processed']==33554432 and payload['step']==metrics['optimizer_steps']==33554432//config['batch_size'],
          'qualification_match':attrs['qualified']==metrics['qualified']==bool(exported.loc[number,'qualified']),
          'identity_exact':metrics['identity_max_abs_logit_difference']==0.,'backbone_preserved':metrics['backbone_preserved'],
          'history_final_step_match':False}
        history=pd.read_csv(directory/'training_history.csv');development=pd.read_csv(directory/'validation_history.csv')
        checks['history_final_step_match']=int(history.tokens_processed.iloc[-1])==33554432 and int(history.optimizer_step.iloc[-1])==payload['step']
        issues.extend({'trial_number':number,'check':k,'status':'DISCREPANCY'} for k,v in checks.items() if not v)
        all_rows.append({'trial_number':number,'state':state,**config,**metrics,'constraint_low':expected_constraints[0],'constraint_high':expected_constraints[1],
          'sparsity_feasible_recomputed':16<=actual_l0<=32,**{f'audit_{k}':v for k,v in checks.items()}})
        checkpoint_rows.append({'trial_number':number,'path':str(checkpoint),'sha256':digest,'bytes':checkpoint.stat().st_size,'payload_keys':'|'.join(sorted(payload)),
          'model_state_keys':'|'.join(payload['model_state_dict']),'coverage_sampler_present':'coverage_sampler' in payload,'optimizer_state_present':'optimizer_state_dict' in payload,
          'scheduler_state':str(payload.get('scheduler_state_dict')),'source_mode_saved':'model_training' in payload,'seen_array_saved':'seen' in payload,'metrics_present':'metrics' in payload})
        curve_rows.append({'trial_number':number,'architecture':config['architecture'],'batch_size':config['batch_size'],'optimizer_updates':payload['step'],'processed_tokens':payload['tokens_processed'],
          'last_development_nmse':development.development_nmse.iloc[-1],'previous_development_nmse':development.development_nmse.iloc[-2],
          'last_quarter_nmse_relative_improvement':1-development.development_nmse.iloc[-1]/development.development_nmse.iloc[-2],
          'recorded_max_gradient_norm':history.gradient_norm.max(),'scope':'saved numerical diagnostics only; no intermediate behavior measured'})
        trials.append(create_trial(params=params,distributions=distributions,values=values,user_attrs=attrs))
        del payload;arrays.close();gc.collect()
        if number%20==0:print('verified trial',number,flush=True)
    connection.close();assert before==sha(SOURCE/'study.db')
    f=pd.DataFrame(all_rows);f.to_csv(audit/'trial_audit.csv',index=False);pd.DataFrame(checkpoint_rows).to_csv(audit/'checkpoint_audit.csv',index=False)
    pd.DataFrame(issues,columns=['trial_number','check','status']).to_csv(audit/'discrepancies.csv',index=False);pd.DataFrame(curve_rows).to_csv(audit/'training_curve_summary.csv',index=False)
    finite=np.isfinite(f[['relative_delta_nll_pct','kl_base_to_patched']]).all(axis=1);feasible=f.mean_l0.between(16,32);qualified=f.qualified.eq(True)
    specs={'A':(['relative_delta_nll_pct','kl_base_to_patched'],finite),'B':(['relative_delta_nll_pct','kl_base_to_patched'],finite&feasible),
      'C':(['relative_delta_nll_pct','kl_base_to_patched'],finite&qualified),'D':(['relative_delta_nll_pct','kl_base_to_patched'],finite&feasible&qualified),
      'E':(['mean_l0','relative_delta_nll_pct'],None),'F':(['mean_l0','kl_base_to_patched'],None),'G':(['relative_delta_nll_pct','kl_base_to_patched','final_training_corpus_dead_feature_fraction'],None)}
    fronts=[];front_summary={}
    for label,(objectives,population) in specs.items():
        front=population_front(f,objectives,population);front.to_csv(OUT/'pareto_analysis'/f'frontier_{label}.csv',index=False)
        fronts.append(front.assign(frontier=label));front_summary[label]={'trial_numbers':front.trial_number.tolist(),'n':len(front),'objectives':objectives,'population_n':int(population.sum()) if population is not None else len(f)}
    pd.concat(fronts).to_csv(OUT/'pareto_analysis/all_frontiers.csv',index=False)
    original=pd.read_csv(SOURCE/'pareto_front.csv');old_best=json.loads((SOURCE/'best_configurations.json').read_text())
    old_qualified=set(original.loc[original.qualified.eq(True)].trial_number);correct=set(front_summary['D']['trial_numbers'])
    effect={'old_export_trial_numbers':original.trial_number.tolist(),'old_qualified_frontier':sorted(old_qualified),'qualified_population_first_frontier':sorted(correct),
      'posthoc_frontier_filter_is_generally_incorrect':True,'practical_difference_in_this_study':sorted(old_qualified^correct),
      'frontier_counts':front_summary,'historical_exports_overwritten':False}
    (OUT/'pareto_analysis/comparison_to_historical.json').write_text(json.dumps(effect,indent=2))
    requests=[('lowest_nll',f,'relative_delta_nll_pct',False),('lowest_kl',f,'kl_base_to_patched',False),('lowest_l0',f,'mean_l0',False),
      ('highest_final_utilization',f,'final_training_corpus_dictionary_utilization',True),('highest_ev',f,'explained_variance',True),('highest_top1',f,'top1_agreement',True),
      ('lowest_nll_feasible',f[feasible],'relative_delta_nll_pct',False),('lowest_kl_feasible',f[feasible],'kl_base_to_patched',False),('lowest_nll_qualified_feasible',f[qualified&feasible],'relative_delta_nll_pct',False)]
    best=[]
    for category,population,metric,maximize in requests:
        row=population.sort_values(metric,ascending=not maximize).iloc[0].to_dict();best.append({'category':category,**row})
    pd.DataFrame(best).to_csv(audit/'global_best_candidates.csv',index=False)
    stats=f.groupby('architecture').agg(n=('trial_number','size'),technically_qualified=('qualified','sum'),sparsity_feasible=('sparsity_feasible_recomputed','sum'),best_nll=('relative_delta_nll_pct','min'),best_kl=('kl_base_to_patched','min'),median_l0=('mean_l0','median'),median_final_utilization=('final_training_corpus_dictionary_utilization','median'),median_runtime_seconds=('total_trial_wall_seconds','median'))
    for name,g in f.groupby('architecture'):
        stats.loc[name,'n_nll_lt5']=int(g.relative_delta_nll_pct.lt(5).sum())
        stats.loc[name,'n_nll_lt10']=int(g.relative_delta_nll_pct.lt(10).sum())
        stats.loc[name,'n_outside_l0_within_0p1']=int(((g.mean_l0.ge(15.9)&g.mean_l0.lt(16))|(g.mean_l0.gt(32)&g.mean_l0.le(32.1))).sum())
        for column in ['mean_l0','final_training_corpus_dictionary_utilization','total_trial_wall_seconds']:
            for q in [.25,.75]:stats.loc[name,f'{column}_q{q}']=g[column].quantile(q)
    stats.to_csv(audit/'architecture_summary.csv')
    constraints=f[['trial_number','architecture','qualified','relative_delta_nll_pct','kl_base_to_patched','mean_l0','constraint_low','constraint_high']].copy()
    constraints['near_but_outside_within_0p1']=~feasible&f.mean_l0.between(15.9,32.1)
    constraints['near_threshold_nll_lt10']=f.relative_delta_nll_pct.lt(10)
    constraints.to_csv(audit/'constraint_summary.csv',index=False)
    f[['trial_number','architecture','d_sae','training_dictionary_utilization','final_training_corpus_dictionary_utilization','final_training_corpus_dead_feature_fraction','final_training_corpus_rare_feature_fraction_lt10','validation_dictionary_utilization']].to_csv(audit/'dictionary_quality_summary.csv',index=False)
    importance=[]
    for architecture in ['all','topk','batchtopk','jumprelu']:
        memory=optuna.create_study(directions=['minimize','minimize']);memory.add_trials([t for t in trials if architecture=='all' or t.params['architecture']==architecture])
        if len(memory.trials)<10:continue
        for metric in ['relative_delta_nll_pct','kl_base_to_patched','mean_l0','final_training_corpus_dictionary_utilization']:
            try:
                values=optuna.importance.get_param_importances(memory,target=lambda t,m=metric:t.user_attrs['metrics'][m],evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42,n_trees=64))
                importance.extend({'stratum':architecture,'metric':metric,'parameter':p,'importance':v,'n':len(memory.trials),'scope':'exploratory conditional/intersection-space;adaptive TPE and constraints confound interpretation'} for p,v in values.items())
            except ValueError as error:importance.append({'stratum':architecture,'metric':metric,'parameter':'NOT_ESTIMABLE','importance':None,'n':len(memory.trials),'scope':str(error)})
    pd.DataFrame(importance).to_csv(audit/'hyperparameter_importance.csv',index=False)
    summary={'db_sha256':before,'trial_states':dict(states),'n_discrepancies':len(issues),'technical_qualified':int(qualified.sum()),'n_below_5pct':int(f.relative_delta_nll_pct.lt(5).sum()),
      'minima':{row['category']:int(row['trial_number']) for row in best},'frontiers':front_summary,'near_outside_within_0p1_count':int(constraints.near_but_outside_within_0p1.sum()),'runtime_seconds':time.perf_counter()-start,'historical_db_unchanged':True}
    (audit/'audit_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
