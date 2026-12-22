import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
import optuna
from topk_sae.dataset.indexed_cache import IndexedActivationCache,CoverageSampler
from topk_sae.sweeps.large_protocol import constraints,sampler,suggest,validate,quality,PRODUCTION_QUALITY
from topk_sae.sweeps.study_state import create_study,remaining_budget,recover_stale_running,exclusive_study_lock


def cache_fixture(tmp_path):
    data=np.arange(18*384,dtype=np.float16).reshape(18,384);binary=tmp_path/'data.bin';data.tofile(binary)
    meta=tmp_path/'meta.json';meta.write_text(json.dumps({'shape':[18,384],'dtype':'float16','hidden_index':6,'model_name':'Profluent-Bio/progen3-112m'}))
    frame=pd.DataFrame([{'embedding_path':str(binary),'metadata_path':str(meta),'embedding_offset':6,'valid_token_count':6,'residue_count':2,'source_sequence_id':1,'source_split':'train'},
                        {'embedding_path':str(binary),'metadata_path':str(meta),'embedding_offset':0,'valid_token_count':6,'residue_count':2,'source_sequence_id':0,'source_split':'train'}])
    path=tmp_path/'index.csv';frame.to_csv(path,index=False);return data,path

def test_index_mapping_boundaries_and_special_tokens(tmp_path):
    data,path=cache_fixture(tmp_path);view=IndexedActivationCache(path)
    assert np.array_equal(view[np.array([0,5,6,11])],data[[6,11,0,5]])
    assert np.array_equal(view.sequence(0,True),data[8:10])
    assert len(view)==12
    with pytest.raises(IndexError):view[np.array([12])]
    frame=pd.read_csv(path);frame.loc[0,'embedding_offset']=17;frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='Offset'):IndexedActivationCache(path)

def test_coverage_before_repeat_and_checkpoint_recovery():
    first=CoverageSampler(23,42);a=first.next(9);state=first.state_dict();second=CoverageSampler(23,2);second.load_state_dict(state)
    assert np.array_equal(first.next(20),second.next(20))
    all_first=CoverageSampler(23,42).next(23);assert len(set(all_first))==23
    assert first.unique_tokens_encountered==23

def test_positive_annotation_screening_missing_not_negative():
    from experiments.architecture_screening.benign_corpus_preparation import eligibility
    catalog=pd.DataFrame({'ENTRY_AC':['IPR001','IPR002'],'ENTRY_TYPE':['Family','Family'],'ENTRY_NAME':['Triosephosphate isomerase','Toxin']})
    frame=pd.DataFrame({'class_label':[0]*4,'reviewed':[True]*4,'sequence':['ACDE']*4,'interpro_ids':['IPR001;',None,'IPR001;IPR002;','IPR001;'],'has_ps00134':[False,False,False,True],'has_ps00135':[False]*4,'cluster_id':['a','b','c','d']})
    decision=eligibility(frame,catalog,{'IPR001':{'name':'Triosephosphate isomerase','functional_group':'central'}})
    assert decision.eligible.tolist()==[True,False,False,False]

def test_constrained_tpe_two_objective_and_resume(tmp_path):
    import yaml
    (tmp_path/'sweep_config.yaml').write_text(yaml.safe_dump({'sampler_type':'tpe_constrained','startup_trials':2}))
    study=create_study(tmp_path,'tpe_test',42)
    assert isinstance(study.sampler,optuna.samplers.TPESampler)
    assert study.metric_names==['relative_delta_nll_pct','kl_base_to_patched']
    def objective(t):
        x=t.suggest_float('x',0,1);l0=8+32*x;t.set_user_attr('sparsity_constraints',[16-l0,l0-32]);return x,1-x
    study.optimize(objective,n_trials=6)
    assert all(all(v<=0 for v in t.user_attrs['sparsity_constraints']) for t in study.best_trials)
    assert remaining_budget(study,8)==2
    from topk_sae.sweeps.exports import save_sampler
    save_sampler(study,tmp_path);loaded=create_study(tmp_path,'tpe_test',42);loaded.optimize(objective,n_trials=remaining_budget(loaded,8))
    assert len(loaded.trials)==8
    stale=loaded.ask()
    with exclusive_study_lock(tmp_path):assert recover_stale_running(loaded,True)==[stale.number]
    assert remaining_budget(loaded,9)==0

def test_large_space_and_actual_constraints():
    space={'widths':[32768],'target_sparsities':[24],'batch_sizes':[8192],'lr_min':.0003,'lr_max':.003}
    study=optuna.create_study(directions=['minimize','minimize']);t=study.ask();config=suggest(t,['jumprelu'],space);validate(config,33554432,space)
    assert config['k']==24 and config['d_sae']==32768 and constraints(t)==[1e6,1e6]
    from topk_sae.sweeps.search_protocol import qualify
    metrics={key:1. for key in ['relative_delta_nll_pct','mean_l0','nmse','mse','explained_variance','kl_base_to_patched','top1_agreement','topk_set_overlap','training_dictionary_utilization']}
    metrics.update(mean_l0=24.,training_dead_feature_fraction=0.,activation_density=.01,tokens_processed=33554432,hook_equivalence_pass=True,identity_max_abs_logit_difference=0.,backbone_preserved=True)
    result=quality(metrics,33554432);assert result['sparsity_feasible'] and result['sparsity_constraints']==[-8.,-8.]
    assert not result['production_qualified']
    metrics['mean_l0']=8.;assert not quality(metrics,33554432)['sparsity_feasible']


def test_startup_reference_enqueue_is_idempotent():
    from topk_sae.sweeps.large_protocol import enqueue_startup
    study=optuna.create_study(directions=['minimize','minimize'])
    refs=[{'id':'pilot67','source_pilot_trial':67,'params':{'d_sae':8192}},{'id':'newdesign','source_pilot_trial':None,'params':{'d_sae':4096}}]
    enqueue_startup(study,refs);enqueue_startup(study,refs)
    assert len(study.trials)==2 and remaining_budget(study,200)==200
    assert study.trials[0].user_attrs['source_pilot_trial']==67 and not study.trials[0].user_attrs['historical_objectives_imported']


def test_train_normalization_and_partition_integrity():
    root=Path('results/20261210/sprint4/data')
    if not (root/'data_manifest.json').exists():pytest.skip('Local indexed preflight data absent')
    import hashlib
    meta=json.loads((root/'data_manifest.json').read_text());parts={}
    for name,entry in meta['partitions'].items():
        path=root/f'{name}_cohort.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['cohort_sha256'];parts[name]=pd.read_csv(path)
    for a,first in parts.items():
        for b,second in parts.items():
            if a>=b:continue
            for key in ['accession','sequence','cluster_id']:assert not set(first[key])&set(second[key])
    norm=torch.load(root/'normalization.pt',weights_only=False)
    assert norm['fit_partition']=='train' and norm['n_tokens']==parts['train'].valid_token_count.sum()
    assert norm['index_sha256']==meta['partitions']['train']['index_sha256']


def test_kl_objective_export_does_not_substitute_l0(tmp_path):
    import yaml
    from topk_sae.sweeps.exports import export_study
    (tmp_path/'sweep_config.yaml').write_text(yaml.safe_dump({'sampler_type':'tpe_constrained','startup_trials':2}))
    study=create_study(tmp_path,'export_kl',42)
    def objective(t):
        t.set_user_attr('metrics',{'mean_l0':24.,'kl_base_to_patched':.12});t.set_user_attr('sparsity_constraints',[-8.,-8.]);return 8.,.12
    study.optimize(objective,n_trials=1);status=export_study(study,tmp_path,200)
    frame=pd.read_csv(tmp_path/'trials.csv');assert frame.loc[0,'mean_l0']==24 and frame.loc[0,'kl_base_to_patched']==.12
    assert status['lowest_mean_l0']==24 and status['lowest_kl_divergence']==.12
    assert (tmp_path/'sparsity_fidelity_front.csv').exists()


def test_final_dictionary_pass_uses_fixed_weights_and_excludes_specials(tmp_path):
    from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
    from topk_sae.models.screening_sae import ScreeningSAE
    data,path=cache_fixture(tmp_path);path.rename(tmp_path/'train_index.csv')
    model=ScreeningSAE(384,8,2)
    with torch.no_grad():model.encoder.weight.zero_();model.encoder.bias.copy_(torch.arange(8,dtype=torch.float32))
    metrics,arrays=evaluate_final_dictionary(model,torch.zeros(384),torch.ones(384),tmp_path,device='cpu')
    assert metrics['final_training_corpus_residue_tokens']==4 and metrics['final_training_corpus_dictionary_utilization']==.25
    assert metrics['final_training_corpus_dead_feature_fraction']==.75
    assert arrays['final_training_feature_firing_counts'].tolist()==[0,0,0,0,0,0,4,4]


def test_production_dictionary_targets_require_final_snapshot_and_confirmation():
    m={'relative_delta_nll_pct':1.,'relative_delta_nll_ci_high':2.,'mean_l0':24.,'nmse':.01,'mse':.01,'explained_variance':.97,
      'kl_base_to_patched':.01,'top1_agreement':.95,'topk_set_overlap':.95,'training_dictionary_utilization':1.,'training_dead_feature_fraction':0.,
      'tokens_processed':8192,'activation_density':.01,'hook_equivalence_pass':True,'identity_max_abs_logit_difference':0.,'backbone_preserved':True}
    assert not quality(m,8192)['production_metric_targets_met']
    m.update(final_training_corpus_dictionary_utilization=.98,final_training_corpus_dead_feature_fraction=.02)
    result=quality(m,8192);assert result['production_metric_targets_met'] and not result['production_qualified']
