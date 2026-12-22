import numpy as np
import pandas as pd
import pytest
import torch
from analysis.statistics.grouped_validation import resample_groups, grouped_bootstrap, bh_fdr, leave_one_group_out
from analysis.fidelity.autoregressive_metrics import next_token_signed_deltas, clm_residue_mask


def test_group_resampling_preserves_repeated_observations():
    f = pd.DataFrame({'seq': ['a','a','b','b'], 'dose': [0,1,0,1], 'x': [1,2,3,4]})
    out = resample_groups(f, 'seq', np.random.default_rng(2))
    assert out.groupby('_bootstrap_group').dose.apply(list).tolist() == [[0,1],[0,1]]
    a, ci = grouped_bootstrap(f, 'seq', lambda x: x.x.mean(), 20, 4)
    b, _ = grouped_bootstrap(f, 'seq', lambda x: x.x.mean(), 20, 4)
    assert np.array_equal(a,b) and ci[0] <= ci[1]
    assert len(leave_one_group_out(f,'seq',lambda x: x.x.mean())) == 2
    with pytest.raises(ValueError):
        resample_groups(f.assign(seq=None),'seq',np.random.default_rng(0))


def test_fdr_preserves_missing_tests():
    q = bh_fdr([.01, np.nan, .04])
    assert np.allclose(q[[0,2]], [.02,.04]) and np.isnan(q[1])


def test_next_token_alignment_sign_and_batch_mask():
    base = torch.zeros(2,5,5)
    patched = base.clone()
    labels = torch.tensor([[0,1,2,3,4],[0,1,3,4,4]])
    mask = torch.tensor([[False,False,True,True,False],[False,False,True,False,False]])
    patched[0,1,2] = 3  # predicts first residue at token index 2
    patched[0,2,3] = -3
    out = next_token_signed_deltas(base,patched,labels,mask)
    assert out[0,1] > 0 and out[0,2] < 0
    assert torch.isnan(out[0,0]) and torch.isnan(out[0,3])
    assert out[1,1] == 0 and torch.isnan(out[1,2])
    identity = next_token_signed_deltas(base,base,labels,mask)
    assert torch.all(identity[mask[:,1:]] == 0)
    assert clm_residue_mask(torch.arange(6),torch.tensor(2)).tolist() == [False,False,True,True,False,False]
    with pytest.raises(ValueError):
        next_token_signed_deltas(base,patched,labels[:1],mask)


def test_atlas_missing_labels_and_constant_features():
    from analysis.interpretability.feature_atlas import label_metrics
    result=label_metrics([1,0,np.nan],[0,0,100])
    assert result['n_labeled']==2 and result['auroc']==.5 and result['auprc']==.5
    assert result['status']=='constant_score'
    assert np.isnan(label_metrics([1,1],[1,2])['auroc'])
    with pytest.raises(ValueError): label_metrics([2,0],[1,2])


def test_atlas_accepts_integer_and_boolean_labels():
    from analysis.interpretability.feature_atlas import label_metrics
    for labels in [[1,0,1,0],[True,False,True,False]]:
        result=label_metrics(labels,[2,0,1,0])
        assert result['n_labeled']==4 and result['auroc']==1


def test_atlas_end_to_end_cache_mapping_and_token_exclusion(tmp_path):
    import json
    from analysis.interpretability.feature_atlas import characterize
    from topk_sae.models.train_topk_sae import TopKSAE
    sae=TopKSAE(3,4,1)
    with torch.no_grad():
        sae.encoder.weight.zero_();sae.encoder.bias.copy_(torch.tensor([1.,2.,-1.,-2.]))
    checkpoint=tmp_path/'checkpoint.pt'
    torch.save({'config':{'d_in':3,'d_sae':4,'k':1},'model_state_dict':sae.state_dict(),
                'input_mean':torch.zeros(3),'input_std':torch.ones(3),'metrics':{}},checkpoint)
    for split in ['train','val','test']:
        f=pd.DataFrame({'sequence':['AC','GGG','TT'],'accession':[split+str(i) for i in range(3)],
            'cluster_id':[split+str(i) for i in range(3)],'class_label':[1,0,1],
            'has_ps00134':[True,False,True],'has_ps00135':[False,False,True],
            'has_both_catalytic_motifs':[False,False,True]})
        f.to_csv(tmp_path/f'{split}.csv',index=False)
        lengths=torch.tensor([6,7,6])
        torch.save({'activations':torch.ones(19,3),'lengths':lengths,'hidden_index':6,
            'sequence_ids':torch.repeat_interleave(torch.arange(3),lengths),
            'token_positions':torch.cat([torch.arange(i) for i in lengths])},tmp_path/f'{split}.pt')
    out=tmp_path/'atlas'
    atlas=characterize(checkpoint,str(tmp_path/'{split}.pt'),str(tmp_path/'{split}.csv'),out,3,'cpu',42)
    assert atlas.n_tokens.eq(7).all()
    assert atlas.loc[atlas.feature_id==1,'activation_frequency'].eq(1).all()
    assert atlas.loc[atlas.feature_id==0,'activation_frequency'].eq(0).all()
    assert atlas.loc[atlas.feature_id==1,'conditional_mean_activation'].eq(2).all()
    association=pd.read_csv(out/'associations.csv')
    assert association.n_labeled.eq(3).all()
    meta=json.loads((out/'metadata.json').read_text())
    assert meta['inputs'][0]['n_special_tokens_excluded']==12
    assert meta['split_overlaps']['train_test']['clusters']==0


def test_legacy_same_position_scoring_has_different_sign_than_next_token():
    from scripts.causal_feature_3256_signed_directionality import token_signed_deltas
    base=torch.zeros(1,4,5);patched=base.clone();patched[0,1,2]=3
    labels=torch.tensor([[0,1,2,4]])
    mask=torch.tensor([[False,False,True,False]])
    correct=next_token_signed_deltas(base,patched,labels,mask)
    legacy=token_signed_deltas(base,patched,labels,4)
    assert correct[0,1]>0
    assert legacy[1]['token_position']==1 and legacy[1]['signed_delta_logprob']<0
