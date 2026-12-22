import numpy as np
import pandas as pd
import pytest
from analysis.statistics.convergence_statistics import merge_histories,paired_sequences,paired_bootstrap,feature_transitions,production_distances


def test_history_reconciliation_rejects_duplicates_gaps_and_changed_contract(monkeypatch):
    import analysis.statistics.convergence_statistics as module
    monkeypatch.setattr(module,'BUDGET',8)
    def frame(steps):return pd.DataFrame({'optimizer_step':steps,'tokens_processed':np.array(steps)*4,'learning_rate':.001,'loss':1.,'normalized_reconstruction_mse':1.})
    a=frame([1,2]);b=frame([3,4,5]);out=merge_histories(a,b,4,.001)
    assert out.tokens_processed.tolist()==[4,8,12,16,20] and out.regularizer.eq(0).all()
    assert out.stage.tolist()==['screening','screening','continuation','continuation','continuation']
    for broken in [frame([3,3,4]),frame([4,5]),frame([3,5])]:
        with pytest.raises(ValueError):merge_histories(a,broken,4,.001)
    with pytest.raises(ValueError):merge_histories(a,b,4,.002)
    broken=b.copy();broken.loc[0,'tokens_processed']=13
    with pytest.raises(ValueError):merge_histories(a,broken,4,.001)


def fixture():
    f=pd.DataFrame({'accession':['a','b'],'source_sequence_id':[1,2],'cluster_id':['c1','c2'],'n_target_residues':[2,3]})
    for name in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','base_nll','nmse','explained_variance','top1_agreement']:f[name]=[1.,2.]
    return f


def test_paired_join_is_identifier_aligned_and_support_checked():
    before=fixture();after=before.iloc[::-1].copy();after['delta_nll']+=.5
    f=paired_sequences(before,after);assert f.delta_nll_change.eq(.5).all()
    with pytest.raises(ValueError,match='support'):paired_sequences(before,after.iloc[:1])
    with pytest.raises(ValueError,match='Duplicate'):paired_sequences(before,pd.concat([after,after.iloc[:1]]))
    after.loc[after.index[0],'n_target_residues']=99
    with pytest.raises(ValueError,match='Residue'):paired_sequences(before,after)


def test_paired_bootstrap_resamples_whole_clusters_and_preserves_zero():
    mean,lo,hi=paired_bootstrap([0.,2.,10.],['a','a','b'])
    assert mean==4 and lo==1 and hi==10
    assert paired_bootstrap([0,0],['a','b'])==(0.,0.,0.)
    assert paired_bootstrap([1,2,3],['a','b','c'])==paired_bootstrap([1,2,3],['a','b','c'])
    with pytest.raises(ValueError):paired_bootstrap([1,np.nan],['a','b'])
    with pytest.raises(ValueError):paired_bootstrap([1,2],['a',None])


def test_feature_state_transitions_are_exhaustive_disjoint_and_directional():
    rows=feature_transitions([0,0,1,9,10,100],[0,1,0,10,9,100]);d={(r['before'],r['after']):r['n_features'] for r in rows}
    assert sum(d.values())==6 and sum(r['dictionary_fraction'] for r in rows)==pytest.approx(1)
    assert d[('inactive','rare_1_to_9')]==1 and d[('rare_1_to_9','inactive')]==1 and d[('supported_ge10','rare_1_to_9')]==1
    with pytest.raises(ValueError):feature_transitions([1],[1,2])


def test_production_strict_thresholds_do_not_round_boundary_or_infer_confirmation():
    m={'relative_delta_nll_pct':5.,'relative_delta_nll_ci_high':5.,'mean_l0':32.05724149122936,'explained_variance':.95,'kl_base_to_patched':.05,'top1_agreement':.85,'final_training_corpus_dictionary_utilization':.95,'final_training_corpus_dead_feature_fraction':.05,'identity_max_abs_logit_difference':0,'hook_equivalence_pass':True,'backbone_preserved':True}
    r={x['criterion']:x for x in production_distances(m)}
    assert r['mean_relative_nll']['status']==r['upper_ci']['status']==r['l0_upper']['status']=='FAIL'
    assert r['KL']['status']==r['identity']['status']=='PASS'
    assert r['independent_seeds']['status']==r['independent_confirmation']['status']=='NOT RUN'
    assert r['l0_upper']['signed_margin']==pytest.approx(-.05724149122936)


def test_history_metric_definitions_cannot_be_silently_overwritten(monkeypatch):
    import analysis.statistics.convergence_statistics as module
    monkeypatch.setattr(module,'BUDGET',4)
    a=pd.DataFrame({'optimizer_step':[1],'tokens_processed':[4],'learning_rate':[.001],'loss':[1.],'normalized_reconstruction_mse':[1.],'loss_definition':['absolute error']})
    b=a.copy();b['optimizer_step']=2;b['tokens_processed']=8
    with pytest.raises(ValueError,match='Incompatible'):merge_histories(a,b,4,.001)


def test_compact_plot_history_retains_original_and_true_measured_endpoints():
    from analysis.statistics.convergence_statistics import compact_history
    f=pd.DataFrame({'trial_number':[140]*12,'stage':['screening']*2+['continuation']*10,'tokens_processed':np.arange(1,13)*4,'loss':np.arange(12)/10})
    compact=compact_history(f,3)
    assert compact.tokens_processed.iloc[0]==4 and compact.tokens_processed.iloc[-1]==48
    assert compact.stage.eq('screening').sum()==2 and compact.stage.eq('continuation').sum()==3
    assert set(compact.tokens_processed)<=set(f.tokens_processed)
    assert compact_history(f,3).equals(compact)


def test_residue_weighted_unequal_sequence_loss_matches_pooled_gradient():
    import torch
    x=torch.tensor(2.,requires_grad=True);weights=torch.tensor([2.,3.]);losses=torch.stack([(x-1)**2,(x-3)**2]);weighted=(losses*weights/weights.sum()).sum()
    pooled=torch.stack([(x-1)**2]*2+[(x-3)**2]*3).mean()
    assert weighted==pooled
    a=torch.autograd.grad(weighted,x,retain_graph=True)[0];b=torch.autograd.grad(pooled,x)[0];assert torch.allclose(a,b)
