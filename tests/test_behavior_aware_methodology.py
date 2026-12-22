import copy
import numpy as np
import pandas as pd
import pytest
import torch
from topk_sae.sweeps.continuation import RestorableTrainer,maximum_state_difference
from topk_sae.sweeps.replication import independent_config,advance_replica
from topk_sae.sweeps.methodology import decoder_step_projection,objective_components


def configuration(seed=42):return {'architecture':'topk','d_in':4,'d_sae':16,'k':3,'batch_size':8,'lr':.001,'weight_decay':.00001,'seed':seed,'data_seed':42,'training_objective':'reconstruction','learning_rate_schedule':'constant'}


def test_replica_matches_legacy_training_including_prefix_projection(tmp_path):
    from topk_sae.sweeps.training import train_candidate
    raw=np.random.default_rng(3).normal(size=(37,4)).astype(np.float32);dev=raw[:17];data=tmp_path/'data';data.mkdir();np.save(data/'train_activations.npy',raw);np.save(data/'development_activations.npy',dev)
    # The original indexed-cache branch uses coverage; inject indexed views so
    # this meaningful fixture tests the exact historical sampler path.
    import topk_sae.dataset.indexed_cache as cache
    original=cache.IndexedActivationCache
    class Fake:
        def __init__(self,path):self.data=raw if str(path).endswith('train_index.csv') else dev
        def __len__(self):return len(self.data)
        def __getitem__(self,x):return self.data[x]
    (data/'train_index.csv').write_text('fixture')
    torch.save({'input_mean':torch.zeros(4),'input_std':torch.ones(4)},data/'normalization.pt')
    cache.IndexedActivationCache=Fake
    try:_,_,_,_,expected=train_candidate(configuration(),64,data,tmp_path/'legacy','cpu','p','b')
    finally:cache.IndexedActivationCache=original
    t=RestorableTrainer.fresh(configuration(),raw,torch.zeros(4),torch.ones(4))
    for _ in range(8):advance_replica(t,raw,dev,(16,32,48,64))
    actual=t.payload('p','b')
    for key in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch']:
        assert maximum_state_difference(expected[key],actual[key])==0,key


def test_independent_initializations_hold_data_order_fixed_and_restore():
    raw=np.random.default_rng(3).normal(size=(37,4)).astype(np.float32);states=[];streams=[]
    for seed in [42,43,44]:
        t=RestorableTrainer.fresh(independent_config(configuration(),seed),raw,torch.zeros(4),torch.ones(4));states.append(copy.deepcopy(t.model.encoder.weight));streams.append([t.advance(raw,True)['indices'] for _ in range(3)])
        saved=copy.deepcopy(t.payload('p','b'));restored=RestorableTrainer.restore(saved,len(raw));a=t.advance(raw,True);b=restored.advance(raw,True)
        assert np.array_equal(a['indices'],b['indices']) and a['loss']==b['loss']
    assert not torch.equal(states[0],states[1]) and not torch.equal(states[1],states[2])
    assert all(np.array_equal(a,b) for stream in streams[1:] for a,b in zip(streams[0],stream))


def test_decoder_policy_single_forward_matches_and_restores_flag():
    from topk_sae.models.screening_sae import ScreeningSAE
    a=ScreeningSAE(4,16,3);b=copy.deepcopy(a);x=torch.randn(9,4)
    expected=a(x)['x_hat']
    with decoder_step_projection(b):
        assert not b.normalize_decoder
        actual=b(x)['x_hat'];assert torch.equal(expected,actual)
        weights=b.decoder.weight.clone();b(x);assert torch.equal(weights,b.decoder.weight)
    assert b.normalize_decoder
    expected.sum().backward();actual.sum().backward()
    assert maximum_state_difference({n:p.grad for n,p in a.named_parameters()},{n:p.grad for n,p in b.named_parameters()})==0


def test_methodological_objective_masks_and_alignment():
    x=torch.zeros(2,6,4);rec=torch.ones_like(x,requires_grad=True);mask=torch.tensor([[0,0,1,1,0,0],[0,0,1,1,1,0]],dtype=torch.bool);base=torch.zeros(2,6,3);patched=base.clone().requires_grad_()
    mse,kl=objective_components(x,rec,mask,base,patched);assert mse==1 and kl==0
    (mse+kl).backward();assert rec.grad[~mask].abs().sum()==0
    with pytest.raises(ValueError):objective_components(x,rec,mask&False,base,patched)


def test_observational_missing_labels_fdr_and_role_separation():
    from analysis.interpretability.observational_benchmark import explicit_labels,bh_preserving_missing,verify_role_separation
    labels=explicit_labels([True,False,False],[False,True,False]);assert labels[0]==1 and labels[1]==0 and np.isnan(labels[2])
    with pytest.raises(ValueError):explicit_labels([True],[True])
    adjusted=bh_preserving_missing([.01,.04,np.nan]);assert adjusted[0]==pytest.approx(.02) and adjusted[1]==pytest.approx(.04) and np.isnan(adjusted[2])
    a=pd.DataFrame({'accession':['a'],'cluster_id':['c']});b=pd.DataFrame({'accession':['b'],'cluster_id':['d']});verify_role_separation({'selection':a,'evaluation':b})
    with pytest.raises(ValueError):verify_role_separation({'selection':a,'evaluation':a})


def test_replication_smoke_isolated_from_full_directory():
    from topk_sae.sweeps.independent_replication import run,DEFAULT
    with pytest.raises(ValueError):run(DEFAULT,'7',smoke_steps=1)

@pytest.mark.parametrize('steps',[0,65])
def test_replication_rejects_unbounded_smoke_before_writes(tmp_path,steps):
    from topk_sae.sweeps.independent_replication import run
    target=tmp_path/'forbidden'
    with pytest.raises(ValueError):run(target,'7',smoke_steps=steps)
    assert not target.exists()


def test_decoder_projection_restores_flag_on_failure():
    from topk_sae.models.screening_sae import ScreeningSAE
    model=ScreeningSAE(4,16,3)
    with pytest.raises(RuntimeError):
        with decoder_step_projection(model):
            assert not model.normalize_decoder
            raise RuntimeError('fixture')
    assert model.normalize_decoder
