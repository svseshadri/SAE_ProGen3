"""Explicit Sprint4 NLL/KL objectives and measured sparsity constraints."""
import math
import optuna

PRODUCTION_QUALITY={
 'relative_delta_nll_pct_strict_max':5.,'relative_delta_nll_ci_high_strict_max':5.,
 'preferred_mean_l0_min':16.,'preferred_mean_l0_max':32.,'explained_variance_min':.95,
 'kl_base_to_patched_max':.05,'top1_agreement_min':.85,
 'full_training_dead_feature_fraction_max':.05,'full_training_dictionary_utilization_min':.95,
 'independent_init_seeds_min':3,'independent_benign_confirmation_required':True,
 'identity_max_abs_logit_difference':0.,'hook_equivalence_required':True,'backbone_preservation_required':True,
 'rationale':'Except historical strict5% and exact identity, prospective project-specific research targets, not universal standards. CI bound is a robust confirmation guard, not a replacement estimand. Training dead=never fired over documented full corpus coverage; validation inactivity is not global death.'}

def constraints(trial):
    # Missing/invalid metrics are infeasible, never silently unconstrained.
    return trial.user_attrs.get('sparsity_constraints',[1e6,1e6])

def sampler(seed=42,startup_trials=32):
    return optuna.samplers.TPESampler(seed=seed,n_startup_trials=startup_trials,constraints_func=constraints,
        multivariate=True,group=True)

def suggest(trial,architectures,space):
    c={'architecture':trial.suggest_categorical('architecture',architectures),'d_in':384,
      'd_sae':trial.suggest_categorical('d_sae',space['widths']),'k':trial.suggest_categorical('k',space['target_sparsities']),
      'lr':trial.suggest_float('lr',space['lr_min'],space['lr_max'],log=True),
      'batch_size':trial.suggest_categorical('batch_size',space['batch_sizes']),
      'training_objective':'reconstruction','seed':42,'data_seed':42,'learning_rate_schedule':'constant'}
    enabled=trial.suggest_categorical('weight_decay_enabled',[False,True])
    c['weight_decay']=trial.suggest_float('weight_decay',1e-6,1e-3,log=True) if enabled else 0.
    c['expansion_ratio']=c['d_sae']/384
    if c['architecture']=='jumprelu':
        c['jump_bandwidth_fraction']=trial.suggest_categorical('jump_bandwidth_fraction',[.05,.1,.2])
        c['jump_penalty']=trial.suggest_float('jump_penalty',1e-4,1e-2,log=True)
    return c

def validate(c,budget,space):
    if c['architecture'] not in ['topk','batchtopk','jumprelu'] or c['d_in']!=384:raise ValueError('Unvalidated representation')
    if c['d_sae'] not in space['widths'] or c['k'] not in space['target_sparsities'] or c['k']>c['d_sae']:raise ValueError('Invalid width/sparsity')
    if c['batch_size'] not in space['batch_sizes'] or budget%c['batch_size'] or budget<c['batch_size']:raise ValueError('Unequal token budget')
    if not space['lr_min']<=c['lr']<=space['lr_max'] or not 0<=c['weight_decay']<=1e-3:raise ValueError('Invalid optimizer')
    if c['training_objective']!='reconstruction':raise ValueError('Unvalidated training objective')

def quality(metrics,token_budget):
    from topk_sae.sweeps.search_protocol import qualify
    result=qualify(metrics,token_budget)
    l0=metrics['mean_l0'];result['sparsity_constraints']=[16.-l0,l0-32.]
    result['sparsity_feasible']=16<=l0<=32
    result['behavioral_point_target_met']=metrics['relative_delta_nll_pct']<5.
    result['promising_screening']=bool(result['qualified'] and result['sparsity_feasible'] and metrics['relative_delta_nll_pct']<5 and metrics['kl_base_to_patched']<=.05)
    result['production_qualified']=False  # no independent confirmation/replicate aggregation in screening
    result['production_confirmation_status']='NOT RUN; independent>=3 seeds, frozen checkpoint/budget and held-out benign confirmation required'
    result['production_metric_targets_met']=bool(result['qualified'] and result['sparsity_feasible'] and metrics['relative_delta_nll_pct']<5 and
        metrics.get('relative_delta_nll_ci_high',math.inf)<5 and metrics['explained_variance']>=.95 and metrics['kl_base_to_patched']<=.05 and metrics['top1_agreement']>=.85 and
        metrics.get('final_training_corpus_dictionary_utilization',0.)>=.95 and metrics.get('final_training_corpus_dead_feature_fraction',1.)<=.05)
    return result

def enqueue_startup(study,references):
    """Queue fresh comparisons once, including after a partial enqueue interruption."""
    existing={t.user_attrs.get('startup_design_id') for t in study.get_trials(deepcopy=False)}
    for reference in references:
        if reference['id'] not in existing:
            study.enqueue_trial(reference['params'],user_attrs={'startup_design_id':reference['id'],'source_pilot_trial':reference['source_pilot_trial'],'historical_objectives_imported':False})
            existing.add(reference['id'])
