import numpy as np
import torch

from scripts.evaluate_reconstruction import (
    additive_sae_intervention,
    compute_explained_variance,
    compute_mean_kl,
    compute_nmse,
    relative_nll_degradation_pct,
    top1_agreement,
)


def test_relative_degradation_and_kl_helpers():
    base = 10.0
    patched = 11.5
    assert np.isclose(relative_nll_degradation_pct(base, patched), 15.0)

    base_logits = torch.tensor([[[3.0, 1.0], [1.0, 3.0]]], dtype=torch.float32)
    patched_logits = torch.tensor([[[2.8, 1.2], [0.8, 3.2]]], dtype=torch.float32)
    kl = compute_mean_kl(base_logits, patched_logits)
    assert np.isfinite(kl)
    assert kl >= 0.0

    agreement = top1_agreement(base_logits, patched_logits)
    assert 0.0 <= agreement <= 1.0


def test_nmse_and_explained_variance_are_reasonable():
    x = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float32)
    x_hat = torch.tensor([[1.0, 1.0], [2.0, 4.0]], dtype=torch.float32)

    nmse = compute_nmse(x, x_hat)
    assert nmse >= 0.0
    assert np.isfinite(nmse)

    ev = compute_explained_variance(x, x_hat)
    assert ev >= 0.0
    assert ev <= 1.0
    assert np.isfinite(ev)


def test_additive_identity_intervention_is_exact_noop():
    torch.manual_seed(0)
    hidden = torch.randn(2, 5, dtype=torch.float32)
    dec_weight = torch.randn(5, 4, dtype=torch.float32)

    class DummySAE:
        def __init__(self):
            self.decoder = type("D", (), {"weight": dec_weight})()

        def __call__(self, x):
            z = torch.relu(x[:, :4])
            return {"z": z}

        def decode(self, z):
            return z @ dec_weight.T

    sae = DummySAE()
    out = additive_sae_intervention(hidden, sae, feature_id=0, target_activation=torch.relu(hidden[:, 0]), input_mean=None, input_std=None)
    assert torch.allclose(out, hidden, atol=1e-6, rtol=0.0)


def test_additive_bias_normalization_batch_mask_and_inactive_features():
    from topk_sae.models.train_topk_sae import TopKSAE
    torch.manual_seed(7)
    sae=TopKSAE(3,4,2,normalize_decoder=False)
    with torch.no_grad():
        sae.encoder.weight.zero_(); sae.encoder.bias.fill_(-10)
        sae.decoder.bias.fill_(123)
    hidden=torch.randn(2,4,3)
    mean=torch.tensor([10.,20.,30.]); std=torch.tensor([2.,3.,4.])
    mask=torch.tensor([[False,True,True,False],[False,True,False,False]])
    identity=additive_sae_intervention(hidden,sae,2,input_mean=mean,input_std=std,token_mask=mask)
    assert torch.equal(identity,hidden)
    assert torch.equal(additive_sae_intervention(hidden,sae,2,0.,mean,std,mask),hidden)
    targets=torch.arange(8,dtype=torch.float32)
    out=additive_sae_intervention(hidden,sae,2,targets,mean,std,mask)
    expected=hidden+targets.reshape(2,4,1)*sae.decoder.weight[:,2]*std*mask.unsqueeze(-1)
    assert torch.allclose(out,expected)
    assert torch.equal(out[~mask],hidden[~mask])
    assert torch.equal(out,additive_sae_intervention(hidden,sae,2,targets,mean,std,mask))
    # Displacements exclude both decoder bias and normalization mean.
    with torch.no_grad(): sae.decoder.bias.fill_(-999)
    assert torch.equal(out,additive_sae_intervention(hidden,sae,2,targets,mean,std,mask))


def test_additive_invalid_shapes_features_and_nonfinite_targets():
    import pytest
    from topk_sae.models.train_topk_sae import TopKSAE
    sae=TopKSAE(3,4,2)
    hidden=torch.zeros(2,3)
    for feature in [-1,4]:
        with pytest.raises(ValueError): additive_sae_intervention(hidden,sae,feature)
    with pytest.raises(ValueError): additive_sae_intervention(hidden,sae,0,float('nan'))
    with pytest.raises(ValueError): additive_sae_intervention(hidden,sae,0,token_mask=torch.ones(2,1,dtype=torch.bool))
    with pytest.raises(ValueError): additive_sae_intervention(hidden,sae,0,input_mean=torch.zeros(3))


def test_explicit_hidden_index_maps_to_trained_representation(monkeypatch):
    import scripts.evaluate_reconstruction as module
    from types import SimpleNamespace
    states=tuple(torch.full((1,2,3),float(i)) for i in range(11))
    outputs=SimpleNamespace(hidden_states=states)
    assert module.get_hidden_state_by_index(outputs,6) is states[6]
    assert module.get_layer_hidden_state(outputs,6) is states[7]  # preserved legacy meaning
    called={}
    def patch(model,batch,target_layer,replacement):
        called['block']=target_layer
        return replacement
    monkeypatch.setattr(module,'forward_with_replaced_hidden_state',patch)
    model=SimpleNamespace(model=SimpleNamespace(layers=list(range(10))),config=SimpleNamespace(hidden_size=3))
    batch={"input_ids":torch.zeros(1,2,dtype=torch.long)}
    assert module.forward_with_replaced_hidden_index(model,batch,6,states[6]) is states[6]
    assert called['block']==5
    import pytest
    with pytest.raises(ValueError): module.get_hidden_state_by_index(outputs,0)
    with pytest.raises(ValueError): module.forward_with_replaced_hidden_index(model,{},10,states[10])


def test_explicit_patch_api_rejects_cross_batch_broadcast():
    import pytest
    from types import SimpleNamespace
    from scripts.evaluate_reconstruction import forward_with_replaced_hidden_index
    model=SimpleNamespace(model=SimpleNamespace(layers=list(range(10))),config=SimpleNamespace(hidden_size=3))
    with pytest.raises(ValueError):
        forward_with_replaced_hidden_index(model,{"input_ids":torch.zeros(2,4,dtype=torch.long)},6,torch.zeros(1,4,3))
