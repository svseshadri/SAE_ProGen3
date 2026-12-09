"""Frozen conditional search space and scientific candidate qualification."""
from __future__ import annotations
import math

ARCHITECTURES=['topk','batchtopk','jumprelu']
WIDTHS=[1024,2048,4096,8192,16384]
SPARSITIES=[8,16,32,48,64,96,128]
BATCHES=[1024,2048,4096,8192]
QUALIFICATION={
    'minimum_mean_l0':1.,'maximum_mean_l0':256.,'maximum_activation_density':.25,
    'minimum_training_dictionary_utilization':.2,'maximum_training_dead_feature_fraction':.8,
    'identity_max_abs_logit_difference':1e-6,
}
QUALIFICATION_RATIONALE={
    'mean_l0':'Reject zero/constant-code degeneracy; at most twice the largest proposed target (128) during variable-sparsity screening.',
    'density':'At most 25% of dictionary coefficients active per residue; a new screening rule, not the original fidelity target.',
    'utilization':'At least 20% of directions fire over the full common TRAIN token budget; screening guard, not proof of semantic quality.',
    'identity':'Retains the verified same-process tolerance, not a relaxed cross-process comparison.',
    'behavior':'Original behavioral target remains strictly <5%; KL and prediction agreement are always reported even for negative NLL changes.',
}


def suggest_configuration(trial,enabled_architectures=ARCHITECTURES,space=None):
    space=space or {}
    config={'d_in':384,'architecture':trial.suggest_categorical('architecture',list(enabled_architectures)),
            'd_sae':trial.suggest_categorical('d_sae',space.get('widths',WIDTHS)),'k':trial.suggest_categorical('k',space.get('target_sparsities',SPARSITIES)),
            'lr':trial.suggest_float('lr',space.get('lr_min',1e-5),space.get('lr_max',3e-3),log=True),'batch_size':trial.suggest_categorical('batch_size',space.get('batch_sizes',BATCHES)),
            'training_objective':trial.suggest_categorical('training_objective',['reconstruction']),'seed':42}
    enabled=trial.suggest_categorical('weight_decay_enabled',[False,True])
    config['weight_decay']=trial.suggest_float('weight_decay',1e-6,1e-3,log=True) if enabled else 0.
    if config['architecture']=='jumprelu':
        config['jump_bandwidth_fraction']=trial.suggest_categorical('jump_bandwidth_fraction',[.05,.1,.2])
        config['jump_penalty']=trial.suggest_float('jump_penalty',1e-4,1e-2,log=True)
    config['expansion_ratio']=config['d_sae']/384
    return config


def validate_configuration(config,token_budget):
    if config['architecture'] not in ARCHITECTURES:raise ValueError('Unverified architecture')
    if config['d_sae'] not in WIDTHS or config['k'] not in SPARSITIES or config['k']>config['d_sae']:raise ValueError('Invalid dictionary/sparsity')
    if config['batch_size'] not in BATCHES or token_budget<config['batch_size'] or token_budget%config['batch_size']:
        raise ValueError('Common token budget must be an exact multiple of effective activation-token batch size')
    if not 1e-5<=config['lr']<=3e-3 or not 0<=config['weight_decay']<=1e-3:raise ValueError('Invalid optimizer parameters')
    if config['training_objective']!='reconstruction':raise ValueError('Behavior-aware accumulation/gradient protocol is not production-enabled')
    if config['d_in']!=384:raise ValueError('Hidden dimension is fixed')


def qualify(metrics,token_budget):
    reasons=[]
    required=['relative_delta_nll_pct','mean_l0','nmse','mse','explained_variance','kl_base_to_patched',
              'top1_agreement','topk_set_overlap','training_dictionary_utilization','training_dead_feature_fraction']
    if any(not math.isfinite(float(metrics.get(key,float('nan')))) for key in required):reasons.append('nonfinite_or_missing_metrics')
    l0=metrics.get('mean_l0',float('nan'))
    if not 1<=l0<=256:reasons.append('realized_l0_outside_screening_bounds')
    if metrics.get('activation_density',1)>.25:reasons.append('insufficient_sparsity')
    if metrics.get('training_dictionary_utilization',0)<.2 or metrics.get('training_dead_feature_fraction',1)>.8:
        reasons.append('insufficient_training_dictionary_use')
    if metrics.get('tokens_processed')!=token_budget:reasons.append('incomplete_common_training_budget')
    if not metrics.get('hook_equivalence_pass',False) or metrics.get('identity_max_abs_logit_difference',1)>1e-6:
        reasons.append('evaluation_invariant_failed')
    if not metrics.get('backbone_preserved',False):reasons.append('backbone_changed')
    return {'qualified':not reasons,'qualification_failures':reasons,
            'below_original_5pct_target':bool(not reasons and metrics.get('relative_delta_nll_pct',float('inf'))<5)}
