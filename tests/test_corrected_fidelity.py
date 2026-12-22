from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from analysis.fidelity.autoregressive_metrics import next_token_signed_deltas
from analysis.fidelity.fidelity_metrics import behavior_metrics, matched_error_controls, representation_metrics, signed_response_summary
from analysis.fidelity.representation_validation import audit_boundaries, capture_boundaries, hidden_index_mapping
from scripts.corrected_fidelity_benchmark import select_references, summarize


def test_mapping_distinguishes_final_normalized_state():
    mapping = hidden_index_mapping(10)
    assert mapping[6]['block_input'] == 6 and mapping[6]['block_output'] == 5
    assert 'final model.norm' in mapping[10]['location']
    assert mapping[0]['block_output'] is None


def test_actual_module_boundaries_and_hook_cleanup():
    class Block(nn.Module):
        def forward(self, x):
            return (x + torch.tensor([1., 2., 3.]),)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(5, 3)
            self.model.embed_seq_id = nn.Embedding(1, 3)
            self.model.layers = nn.ModuleList([Block() for _ in range(10)])
            self.model.norm = nn.LayerNorm(3)
        def forward(self, tokens):
            x = self.model.embed_tokens(tokens) + self.model.embed_seq_id(torch.zeros_like(tokens))
            states = []
            for block in self.model.layers:
                states.append(x)
                x = block(x)[0]
            states.append(self.model.norm(x))
            return SimpleNamespace(hidden_states=tuple(states))
    model = Model().eval()
    with capture_boundaries(model) as capture:
        outputs = model(torch.tensor([[1, 2]]))
    assert all(row['passed'] for row in audit_boundaries(model, outputs, capture))
    assert not model.model.layers[5]._forward_hooks
    capture['block_5_output'] += 1
    assert not all(row['passed'] for row in audit_boundaries(model, outputs, capture))


def test_signed_scoring_analytic_reference_masks_and_cancellation():
    labels = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 3, 4, 5, 5]])
    mask = torch.tensor([[False, False, True, True, False, False],
                         [False, False, True, False, False, False]])
    base = torch.zeros(2, 6, 6)
    patched = base.clone()
    # Choose logits so that true-token probability changes by exp(+a), exp(-a).
    a = .2
    for batch, logit_position, target, sign in [(0, 1, 2, 1), (0, 2, 3, -1), (1, 1, 3, 1)]:
        probability = np.exp(sign * a) / 6
        patched[batch, logit_position, target] = np.log(5 * probability / (1 - probability))
    delta = next_token_signed_deltas(base, patched, labels, mask)
    assert np.allclose(delta[mask[:, 1:]].numpy(), [a, -a, a], atol=2e-7)
    independent = []
    for b, target_position in [(0, 2), (0, 3), (1, 2)]:
        logits = patched[b, target_position - 1].numpy().astype(float)
        probability = np.exp(logits) / np.exp(logits).sum()
        independent.append(np.log(probability[labels[b, target_position]]) + np.log(6))
    assert np.allclose(independent, delta[mask[:, 1:]].numpy(), atol=2e-7)
    assert torch.isnan(delta[~mask[:, 1:]]).all()  # BOS, EOS, terminators and padding excluded
    summary = signed_response_summary([a, -a, np.nan])
    assert summary['signed_mean'] == 0 and summary['mean_absolute'] == a
    assert summary['positive_fraction'] == summary['negative_fraction'] == .5
    zero = next_token_signed_deltas(base, base, labels, mask)
    assert torch.all(zero[mask[:, 1:]] == 0)


def test_behavior_identity_and_representation_formulas():
    logits = torch.randn(1, 6, 7)
    labels = torch.tensor([[0, 1, 2, 3, 4, 5]])
    mask = torch.tensor([[False, False, True, True, False, False]])
    metric, tokens = behavior_metrics(logits, logits, labels, mask)
    assert metric['delta_nll'] == metric['kl_base_to_patched'] == metric['entropy_difference'] == 0
    assert metric['top1_agreement'] == metric['topk_set_overlap'] == 1
    assert len(tokens['base_nll']) == 2
    h = torch.tensor([[[0., 0.], [1., 2.], [2., 4.]]])
    m = torch.tensor([[False, True, True]])
    metrics, per_token = representation_metrics(h, .5 * h, m)
    assert metrics['nmse'] == .25 and metrics['relative_error_l2'] == .5
    assert np.isclose(metrics['explained_variance'], .75)
    assert len(per_token['error_norm']) == 2


def test_matched_controls_preserve_token_norms():
    residual = torch.randn(2, 4, 5)
    residual[0, 0] = 0
    rotation = torch.linalg.qr(torch.randn(5, 5)).Q
    gaussian, rotated = matched_error_controls(residual, torch.Generator().manual_seed(42), rotation)
    assert torch.allclose(gaussian.norm(dim=-1), residual.norm(dim=-1), atol=1e-6)
    assert torch.allclose(rotated.norm(dim=-1), residual.norm(dim=-1), atol=1e-6)
    assert torch.all(gaussian[0, 0] == 0)


def test_reference_selection_is_cluster_aware_and_excludes_proteases():
    frame = pd.DataFrame({'class_label': [0, 0, 0, 1], 'entry_name': ['KCY_A', 'KCY_B', 'DYR_A', 'TRY_A'],
                          'cluster_id': ['a', 'a', 'b', 'c']})
    sample = select_references(frame, 2, 42)
    assert len(sample) == sample.cluster_id.nunique() == 2
    assert (sample.class_label == 0).all()
    assert sample.equals(select_references(frame, 2, 42))
    with pytest.raises(ValueError):
        select_references(frame, 3)


def test_summary_distinguishes_sequence_and_token_estimands(tmp_path):
    from analysis.fidelity.fidelity_metrics import behavior_metrics, representation_metrics
    rows = []
    for sid, length in [(0, 2), (1, 4)]:
        logit = torch.zeros(1, length + 2, 5)
        other = logit.clone(); other[..., 2] = sid + 1.
        labels = torch.full((1, length + 2), 2)
        mask = torch.ones_like(labels, dtype=torch.bool); mask[:, 0] = False; mask[:, -1] = False
        metrics, _ = behavior_metrics(logit, other, labels, mask)
        rep, _ = representation_metrics(torch.ones(1, length + 2, 3), torch.ones(1, length + 2, 3), mask)
        rows.append({'sequence_id': sid, 'cluster_id': sid, 'condition': 'test', 'restored_residual_fraction': 0., **metrics, **rep})
    summarize(rows, tmp_path, 42, 50)
    output = pd.read_csv(tmp_path / 'aggregate_metrics.csv').set_index('weighting')
    assert np.isclose(output.loc['sequence', 'delta_nll'], np.mean([x['delta_nll'] for x in rows]))
    assert np.isclose(output.loc['token', 'delta_nll'], np.average([x['delta_nll'] for x in rows], weights=[2, 4]))
    assert not np.isclose(output.loc['sequence', 'delta_nll'], output.loc['token', 'delta_nll'])


def test_masked_sentinel_targets_are_excluded_not_scored():
    logits = torch.zeros(1, 5, 4)
    labels = torch.tensor([[0, 1, 2, -100, -100]])
    mask = torch.tensor([[False, False, True, False, False]])
    result = next_token_signed_deltas(logits, logits, labels, mask)
    assert result[0, 1] == 0 and torch.isnan(result[0, 2:]).all()
    mask[0, 3] = True
    with pytest.raises(ValueError):
        next_token_signed_deltas(logits, logits, labels, mask)


def test_pca_fitting_can_match_training_token_scope(monkeypatch):
    import scripts.corrected_fidelity_benchmark as module
    frame = pd.DataFrame({'sequence': ['AA', 'CCC'], 'cluster_id': ['a', 'b']})
    activations = torch.full((13, 3), 100.)
    activations[2:4] = 1.; activations[8:11] = 1.
    raw = {'activations': activations, 'lengths': torch.tensor([6, 7])}
    monkeypatch.setattr(module.pd, 'read_csv', lambda *args, **kwargs: frame)
    monkeypatch.setattr(module.torch, 'load', lambda *args, **kwargs: raw)
    checkpoint = {'input_mean': torch.zeros(3), 'input_std': torch.ones(3)}
    residue = module.fit_linear_baselines(checkpoint, 2, 42)
    all_clm = module.fit_linear_baselines(checkpoint, 2, 42, include_special_tokens=True)
    assert int(residue['n_fit_tokens']) == 5 and int(all_clm['n_fit_tokens']) == 13
    assert np.array_equal(residue['fit_sequence_ids'], all_clm['fit_sequence_ids'])
    assert np.allclose(residue['center'], 1)
    assert np.all(all_clm['center'] > 1)
