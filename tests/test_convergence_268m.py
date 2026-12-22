import numpy as np
import pandas as pd
import pytest
from experiments.training_convergence.convergence_268m_analysis import gate_conditions,drift_diagnostics,lineage_counts,runtime_projection


def valid_inputs():
    m={'mean_l0':32.,'identity_max_abs_logit_difference':0.,'hook_equivalence_pass':True,'backbone_preserved':True}
    e={'nll_improvement_pp':.3,'relative_nll_degradation_pct_change_ci_high':-.01,'kl_base_to_patched_change':-.004,'kl_base_to_patched_change_ci_high':-.0001,'final_training_corpus_dictionary_utilization_change':-.02}
    return m,e


def test_frozen_gate_passes_exact_inclusive_floors_and_util_guard():
    m,e=valid_inputs();e['nll_improvement_pp']=.25;e['kl_base_to_patched_change']=-.003
    rows,state=gate_conditions(m,e);assert state=='PASS' and all(r['status']=='PASS' for r in rows)


@pytest.mark.parametrize('field,value',[('relative_nll_degradation_pct_change_ci_high',0.),('relative_nll_degradation_pct_change_ci_high',.01),('kl_base_to_patched_change',-.002999),('kl_base_to_patched_change_ci_high',0.),('final_training_corpus_dictionary_utilization_change',-.02000001),('nll_improvement_pp',.249999)])
def test_frozen_gate_independent_failure_modes(field,value):
    m,e=valid_inputs();e[field]=value;assert gate_conditions(m,e)[1]=='FAIL'


@pytest.mark.parametrize('l0',[32.0000001,64.,15.999999])
def test_dense_or_boundary_candidate_cannot_trigger_sparse_gate(l0):
    m,e=valid_inputs();m['mean_l0']=l0;assert gate_conditions(m,e)[1]=='FAIL'


def test_dictionary_improvement_does_not_replace_behavior_and_invalid_missing():
    m,e=valid_inputs();e['final_training_corpus_dictionary_utilization_change']=.1;e['nll_improvement_pp']=0
    assert gate_conditions(m,e)[1]=='FAIL'
    for key in ['nll_improvement_pp','relative_nll_degradation_pct_change_ci_high']:
        m,e=valid_inputs();e[key]=np.nan;assert gate_conditions(m,e)[1]=='INCONCLUSIVE'
    m,e=valid_inputs();del e['kl_base_to_patched_change'];assert gate_conditions(m,e)[1]=='INCONCLUSIVE'
    m,e=valid_inputs();assert gate_conditions(m,e,False)[1]=='FAIL'


def test_drift_sensitivity_matches_algebra_and_keeps_primary_separate():
    p=pd.DataFrame({'accession':['a'],'source_sequence_id':[1],'cluster_id':['c'],'base_nll_before':[2.],'base_nll_after':[2.1],'patched_nll_before':[2.2],'patched_nll_after':[2.25],'delta_nll_before':[.2],'delta_nll_after':[.15],'relative_nll_degradation_pct_change':[100*.15/2.1-10]})
    r=drift_diagnostics(p).iloc[0]
    assert r.native_nll_drift==pytest.approx(.1) and r.common_denominator_change==pytest.approx(-2.5)
    assert r.common_native_change==pytest.approx(2.5)
    assert r.denominator_component==pytest.approx(r.primary_relative_change-r.common_denominator_change)


def test_longitudinal_reactivation_and_rarity_are_not_conflated():
    counts=[np.array([0,10,0,20]),np.array([0,10,1,0]),np.array([0,10,0,0]),np.array([1,10,5,0]),np.array([12,10,1,0])]
    r=lineage_counts(counts)
    assert r['reactivated_67_to134']==2 and r['recovered_supported_at134']==1 and r['recovered_rare_at134']==1
    assert r['persistent_supported_all5']==1 and r['recovered_active_at100']==2 and r['recovered_previously_active33_or50']==1
    assert r['repeated_state_changes_ge2']>=1


def test_runtime_projection_uses_measured_training_plus_recorded_overheads():
    f=pd.DataFrame({'training_interval_less_evaluation_seconds':[100.],'recorded_evaluation_seconds':[10.],'loading_IO_residual_seconds':[5.]})
    result=runtime_projection(f);assert result.projected_training_seconds.iloc[0]==200 and result.projected_candidate_seconds.iloc[0]==215


def test_sample_replay_detects_corruption_and_retains_boundary_state():
    from topk_sae.dataset.indexed_cache import CoverageSampler
    from topk_sae.sweeps.continuation import maximum_state_difference
    from experiments.training_convergence.convergence_268m_analysis import replay_sample_stream
    import copy,hashlib
    sampler=CoverageSampler(17,42);sampler.next(8);source=copy.deepcopy(sampler.state_dict());rows=[]
    for step in range(3,9):rows.append({'optimizer_step':step,'tokens_processed':step*4,'sample_indices_sha256':hashlib.sha256(sampler.next(4).tobytes()).hexdigest()})
    f=pd.DataFrame(rows);actual,boundary,n=replay_sample_stream(source,f,4,16)
    assert n==6 and boundary['processed']==16 and maximum_state_difference(actual.state_dict(),sampler.state_dict())==0
    f.loc[2,'sample_indices_sha256']='wrong'
    with pytest.raises(ValueError,match='hash mismatch'):replay_sample_stream(source,f,4)


def test_multistage_history_keeps_actual_coordinates_and_duplicate_fails(monkeypatch):
    import analysis.statistics.convergence_statistics as old
    monkeypatch.setattr(old,'BUDGET',8)
    def frame(steps):return pd.DataFrame({'optimizer_step':steps,'tokens_processed':np.array(steps)*4,'learning_rate':.001,'loss':1.,'normalized_reconstruction_mse':1.})
    source=frame([1,2]);cont=pd.concat([frame([3,4]),frame([5,6,7,8])],ignore_index=True)
    f=old.merge_histories(source,cont,4,.001);assert f.tokens_processed.tolist()==list(range(4,33,4))
    with pytest.raises(ValueError):old.merge_histories(source,pd.concat([cont,cont.iloc[-1:]]),4,.001)
