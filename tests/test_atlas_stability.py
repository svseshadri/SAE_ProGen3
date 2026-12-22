import numpy as np
import pandas as pd
import pytest
from analysis.interpretability.atlas_stability import disjoint_cluster_samples, summary_from_arrays


def test_sampling_excludes_clusters_and_uses_original_noncontiguous_ids():
    frame = pd.DataFrame({'cluster_id': ['x', 'x', 'a', 'b', 'c', 'd'], 'x': range(6)}, index=[2, 5, 8, 12, 19, 24])
    samples = disjoint_cluster_samples(frame, {'x'}, 2, 2, 42)
    assert set(samples[0]).isdisjoint(samples[1])
    assert set(sum(samples, [])) == {8, 12, 19, 24}
    assert samples == disjoint_cluster_samples(frame, {'x'}, 2, 2, 42)
    with pytest.raises(ValueError):
        disjoint_cluster_samples(frame, {'x'}, 3, 2)


def test_feature_summary_sparsity_entropy_constant_and_undefined_metrics():
    arrays = {'counts': np.array([[2, 0], [2, 0]]), 'sums': np.array([[2., 0], [2., 0]]),
              'maxes': np.array([[1., 0], [1., 0]]), 'means': np.array([[1., 0], [1., 0]]),
              'lengths': np.array([2, 2]), 'zlogz': np.zeros((2, 2))}
    out = summary_from_arrays('test', 'test', 2, arrays, np.ones(4), np.zeros(4, dtype=int))
    assert out.loc[0, 'activation_frequency'] == 1
    assert out.loc[0, 'sequence_prevalence'] == 1
    assert out.loc[0, 'conditional_mean_activation'] == out.loc[0, 'nonzero_q50'] == 1
    assert np.isclose(out.loc[0, 'activation_mass_token_entropy_nats'], np.log(4))
    assert np.isclose(out.loc[0, 'normalized_activation_mass_entropy'], 1)
    assert out.loc[0, 'between_sequence_mean_variance'] == 0
    assert np.isnan(out.loc[1, 'conditional_mean_activation'])
    assert np.isnan(out.loc[1, 'activation_mass_token_entropy_nats'])


def test_direction_similarity_normalization_and_effective_rank():
    from analysis.dictionary.dictionary_structure import normalize_directions, effective_dimension
    directions = np.array([[2., 0.], [0., 3.], [0., 0.]])
    normalized, norms = normalize_directions(directions)
    assert np.allclose(norms, [2, 3, 0])
    assert np.allclose(normalized[:2] @ normalized[:2].T, np.eye(2))
    assert np.all(normalized[2] == 0)
    values, summary = effective_dimension(normalized.astype(float))
    assert summary['numerical_rank'] == 2 and np.isclose(summary['entropy_effective_rank'], 2)
    _, empty = effective_dimension(np.zeros((3, 2)))
    assert empty['entropy_effective_rank'] == 0
