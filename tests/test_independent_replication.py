import copy
import numpy as np
import pandas as pd
import pytest
import torch
from topk_sae.sweeps.cumulative import cumulative_dictionary_metrics
from topk_sae.sweeps.search_protocol import qualify
from topk_sae.sweeps.large_protocol import quality
from analysis.statistics.replication_statistics import seed_summary,recovery_summary,validate_schedule,conditional_seed_mean_bootstrap
from analysis.dictionary.dictionary_correspondence import nearest_directions,reciprocal,activation_pair,verify_panel_separation
from analysis.statistics.convergence_statistics import paired_sequences


def metrics():return dict(relative_delta_nll_pct=6.,mean_l0=32,nmse=.03,mse=.04,explained_variance=.96,kl_base_to_patched=.14,top1_agreement=.77,topk_set_overlap=.8,activation_density=.1,training_dictionary_utilization=.75,tokens_processed=8,hook_equivalence_pass=True,identity_max_abs_logit_difference=0,backbone_preserved=True)

def test_missing_cumulative_inactivity_is_repaired_without_production_promotion():
    m=metrics();assert not qualify(m,8)['qualified'];m.update(cumulative_dictionary_metrics(torch.tensor([0,2,7,3]),4,m));assert qualify(m,8)['qualified'];assert not quality(m,8)['production_qualified'];assert m['training_dead_feature_fraction']==.25
    m['final_training_corpus_dead_feature_fraction']=.9;assert qualify(m,8)['qualified']

@pytest.mark.parametrize('counts,width',[(torch.tensor([1,float('nan')]),2),(torch.tensor([-1,2]),2),(torch.tensor([.1,2]),2),(torch.ones(3),2)])
def test_invalid_cumulative_counts(counts,width):
    with pytest.raises(ValueError):cumulative_dictionary_metrics(counts,width)

def test_inconsistent_cumulative_report_rejected():
    with pytest.raises(ValueError):cumulative_dictionary_metrics(torch.ones(4),4,{'training_dead_feature_fraction':.2})

def test_seed_statistics_sample_sd_and_conditional_protein_bootstrap():
    s=seed_summary([1,2,3]);assert s['sd']==1 and s['range']==2 and s['mean']==2
    assert conditional_seed_mean_bootstrap([[1,2,3],[2,3,4]],['a','b'])==conditional_seed_mean_bootstrap([[1,2,3],[2,3,4]],['a','b'])
    with pytest.raises(ValueError):seed_summary([1,float('nan')])

def test_seven_milestones_and_gross_recovery_not_net():
    validate_schedule(range(7),range(7))
    with pytest.raises(ValueError):validate_schedule([0,1,1,3,4,5,6],range(7))
    c=np.array([[0,12,0],[0,12,0],[0,12,0],[1,1,0],[10,0,0],[10,0,0],[10,0,0]])
    r=recovery_summary(c,list(range(7)));assert r['gross_reactivated67_final']==1 and r['net_active_change67_final']==0 and r['recovered_supported_fraction']==1 and r['minimum_measured_utilization']==pytest.approx(1/3)

def test_blockwise_signed_matching_permutation_reciprocal_and_unequal_width():
    a=torch.eye(5);p=torch.tensor([3,0,4,2,1]);b=a[p];scores,ix=nearest_directions(a,b,2,2);back=nearest_directions(b,a,3,2)[1][:,0];assert np.allclose(scores[:,0],1);assert np.array_equal(p[ix[:,0]],np.arange(5));assert reciprocal(ix[:,0],back).all()
    vals,ids=nearest_directions(a,torch.cat([a,-a]),3,3);assert np.array_equal(ids[:,0],np.arange(5))
    dense=a@torch.cat([a,-a]).T;assert np.allclose(vals[:,0],dense.max(1).values)

def test_tie_break_lowest_index_and_chunk_invariance():
    a=torch.eye(3);b=torch.cat([a,a]);x=nearest_directions(a,b,1,2);y=nearest_directions(a,b,3,6);assert np.array_equal(x[1],y[1]);assert np.array_equal(x[1][:,0],np.arange(3));assert np.allclose(x[0],y[0])

def test_null_reproducibility_and_signed_opposites():
    gen=torch.Generator().manual_seed(42);a=torch.randn(7,4,generator=gen);b=torch.randn(9,4,generator=gen);x=nearest_directions(a,b,3,4);assert np.array_equal(x[1],nearest_directions(a,b,2,2)[1]);q=torch.tensor([[1.,0.]]);t=torch.tensor([[-1.,0.],[0.,1.]]);assert nearest_directions(q,t)[1][0,0]==1

def test_support_constant_and_panel_separation():
    assert not activation_pair(np.ones(20),np.ones(20))['eligible'];assert not activation_pair(np.r_[1,np.zeros(19)],np.ones(20))['eligible'];assert activation_pair(np.arange(20),np.arange(20))['pearson']==pytest.approx(1)
    with pytest.raises(ValueError):verify_panel_separation(['a'],['a'])
    verify_panel_separation(['a'],['b'])

def test_paired_support_requires_identical_targets():
    f=pd.DataFrame({'accession':['a'],'source_sequence_id':[1],'cluster_id':['c'],'n_target_residues':[2],**{c:[0.] for c in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','base_nll','nmse','explained_variance','top1_agreement']}})
    g=f.copy();g.n_target_residues=3
    with pytest.raises(ValueError):paired_sequences(f,g)

def test_sparse_activation_metrics_match_independent_dense_fixture():
    from scipy import sparse
    from analysis.dictionary.dictionary_correspondence import sparse_activation_pairs
    x=np.stack([np.arange(20),np.ones(20),np.zeros(20)],axis=1).astype(float);y=2*x
    result=sparse_activation_pairs(sparse.csr_matrix(x),sparse.csr_matrix(y));dense=activation_pair(x[:,0],y[:,0]);assert result['pearson'][0]==pytest.approx(dense['pearson']);assert result['jaccard'][0]==dense['jaccard'];assert result['conditional_cosine'][0]==pytest.approx(1);assert result['eligible'].tolist()==[True,False,False]
    x[0,0]=np.nan
    with pytest.raises(ValueError):sparse_activation_pairs(sparse.csr_matrix(x),sparse.csr_matrix(y))

def test_prevalence_control_uses_development_counts_and_excludes_match():
    from analysis.dictionary.cross_seed_activation import controls
    c=controls(np.array([0,0,2,5]),np.array([0,1,2,3]));assert c.tolist()==[1,0,0,2]

def test_effective_activation_mass_uses_established_inverse_simpson():
    from analysis.statistics.replication_statistics import activation_mass_summary
    assert activation_mass_summary([3,1])['effective_mass_features']==pytest.approx(1.6)

def test_covariance_null_is_seed_reproducible_and_keeps_dimensions():
    from analysis.dictionary.cross_seed_covariance_null import moment_matched_dictionary
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.],[1.,1.,0.],[1.,-1.,0.]])
    a=moment_matched_dictionary(x,42);b=moment_matched_dictionary(x,42);assert torch.equal(a,b);assert a.shape==x.shape and torch.equal(a[:,2],torch.zeros(4))

def test_figure_reproduction_from_only_compact_sources(tmp_path):
    import hashlib,os,shutil,subprocess,sys
    from pathlib import Path
    from analysis.visualization.replication_figures import FIGURE_TARGETS
    root=Path(__file__).resolve().parents[1];target=tmp_path/'results/summaries';target.mkdir(parents=True)
    shutil.copytree(root/'results/summaries/independent_replication',target/'independent_replication')
    (target/'training_convergence_268m').mkdir();shutil.copyfile(root/'results/summaries/training_convergence_268m/checkpoint_metrics.csv',target/'training_convergence_268m/checkpoint_metrics.csv')
    env=os.environ.copy();env['PYTHONPATH']=str(root)+os.pathsep+env.get('PYTHONPATH','');env['CUDA_VISIBLE_DEVICES']=''
    result=subprocess.run([sys.executable,'-m','analysis.visualization.replication_figures'],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stderr
    out=tmp_path/'figures'
    assert len(list(out.rglob('*.png')))==6
    assert len(list(out.rglob('*.pdf')))==0
    assert len(list(out.rglob('*.svg')))==0
    for rel_p in FIGURE_TARGETS.values():
        assert hashlib.sha256((out/rel_p).read_bytes()).digest()==hashlib.sha256((root/'figures'/rel_p).read_bytes()).digest()
