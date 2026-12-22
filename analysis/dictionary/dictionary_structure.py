"""Blockwise dictionary geometry and sequence activation similarities, not semantics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def normalize_directions(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    normalized = np.divide(matrix, norms[:, None], out=np.zeros_like(matrix), where=norms[:, None] > 0)
    return normalized.astype(np.float32), norms


def effective_dimension(matrix):
    eigenvalues = np.maximum(np.linalg.eigvalsh(matrix.T @ matrix)[::-1], 0)
    if eigenvalues.sum() == 0:
        return eigenvalues, {'entropy_effective_rank': 0., 'participation_ratio': 0., 'numerical_rank': 0}
    probability = eigenvalues / eigenvalues.sum(); valid = probability > 0
    return eigenvalues, {'entropy_effective_rank': float(np.exp(-(probability[valid]*np.log(probability[valid])).sum())),
                        'participation_ratio': float(eigenvalues.sum()**2/(eigenvalues**2).sum()),
                        'numerical_rank': int((eigenvalues > eigenvalues[0]*1e-8).sum())}


def run(output='results/20261209/sprint2/dictionary', atlas='results/20261209/sprint2/atlas_stability'):
    output = Path(output); output.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)
    checkpoint = torch.load('results/topk_sae_layer6_d4096_k32_run1/best.pt', map_location='cpu', weights_only=False)
    weight = checkpoint['model_state_dict']
    decoder, decoder_norm = normalize_directions(weight['decoder.weight'].numpy().T)
    encoder, encoder_norm = normalize_directions(weight['encoder.weight'].numpy())
    sequence = np.load(Path(atlas) / 'test_AplusB_sequence_summaries.npz')
    active = (sequence['counts'] > 0).astype(np.float32)
    means = sequence['means'].astype(np.float32); centered = means - means.mean(0)
    denominator = np.linalg.norm(centered, axis=0)
    correlation_vectors = np.divide(centered, denominator, out=np.zeros_like(centered), where=denominator > 0)
    n_sequences, width = means.shape
    counts = active.sum(0); bins = np.linspace(-1, 1, 81); histogram = np.zeros(80, dtype=np.int64)
    hist_encoder = np.zeros(80, dtype=np.int64)
    pairs = []; seen = set()
    for start in range(0, width, 256):
        stop = min(start+256, width)
        cosine = np.clip(decoder[start:stop] @ decoder.T, -1, 1)
        enc_cosine = np.clip(encoder[start:stop] @ encoder.T, -1, 1)
        intersection = active[:, start:stop].T @ active
        union = counts[start:stop, None] + counts[None, :] - intersection
        jaccard = np.divide(intersection, union, out=np.full_like(intersection, np.nan), where=union > 0)
        correlation = correlation_vectors[:, start:stop].T @ correlation_vectors
        for local, feature in enumerate(range(start, stop)):
            histogram += np.histogram(cosine[local, feature+1:], bins=bins)[0]
            hist_encoder += np.histogram(enc_cosine[local, feature+1:], bins=bins)[0]
            geometry = cosine[local].copy(); geometry[feature] = -np.inf
            overlap = np.nan_to_num(jaccard[local], nan=-np.inf); overlap[feature] = -np.inf
            candidates = np.unique(np.r_[np.argsort(geometry)[-5:], np.argsort(overlap)[-5:]])
            for other in candidates:
                a, b = sorted([feature, int(other)])
                if a == b or (a, b) in seen:
                    continue
                seen.add((a, b))
                valid_correlation = denominator[feature] > 0 and denominator[other] > 0
                pairs.append({'feature_a': a, 'feature_b': b, 'decoder_cosine': float(cosine[local, other]),
                              'encoder_cosine': float(enc_cosine[local, other]),
                              'sequence_coactivation_frequency': float(intersection[local, other]/n_sequences),
                              'sequence_jaccard': float(jaccard[local, other]),
                              'p_b_active_given_a_active': float(intersection[local, other]/counts[a]) if counts[a] else np.nan,
                              'p_a_active_given_b_active': float(intersection[local, other]/counts[b]) if counts[b] else np.nan,
                              'sequence_mean_activation_correlation': float(correlation[local, other]) if valid_correlation else np.nan,
                              'n_active_a': int(counts[a]), 'n_active_b': int(counts[b]), 'n_sequences_clusters': n_sequences})
    pair = pd.DataFrame(pairs); pair.to_csv(output / 'candidate_feature_pairs.csv', index=False)
    pd.DataFrame({'bin_left': bins[:-1], 'bin_right': bins[1:], 'decoder_pair_count': histogram,
                  'encoder_pair_count': hist_encoder}).to_csv(output / 'geometry_distributions.csv', index=False)
    pd.DataFrame({'feature_id': np.arange(width), 'decoder_norm': decoder_norm, 'encoder_norm': encoder_norm,
                  'n_active_sequences': counts.astype(int), 'sequence_mean_activation_sd': means.std(0)}).to_csv(output / 'direction_norms.csv', index=False)
    spectrum = []; ranks = []
    for name, matrix in [('decoder_normalized_directions', decoder.astype(float)), ('encoder_normalized_directions', encoder.astype(float))]:
        eigenvalues, rank = effective_dimension(matrix)
        ranks.append({'representation': name, 'n_directions': width, 'ambient_dimension': matrix.shape[1], **rank})
        spectrum.extend({'representation': name, 'component': i+1, 'eigenvalue': v} for i, v in enumerate(eigenvalues))
    pd.DataFrame(spectrum).to_csv(output / 'dictionary_eigenspectrum.csv', index=False)
    pd.DataFrame(ranks).to_csv(output / 'effective_rank.csv', index=False)
    # Candidate graph requires both geometric and activity evidence, with explicit support.
    linked = pair.loc[(pair.decoder_cosine >= .8) & (pair.sequence_mean_activation_correlation >= .5) &
                      (pair.n_active_a >= 10) & (pair.n_active_b >= 10)].copy()
    linked['status'] = 'candidate overlapping representation; semantic relationship NOT established'
    linked.to_csv(output / 'candidate_group_edges.csv', index=False)
    parent = list(range(width))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for _, row in linked.iterrows():
        a, b = find(int(row.feature_a)), find(int(row.feature_b)); parent[b] = a
    components = {}
    for feature in range(width):
        components.setdefault(find(feature), []).append(feature)
    groups = [{'group_id': i, 'feature_ids': ';'.join(map(str, values)), 'n_features': len(values),
               'status': 'candidate geometry/activity group; no absorption/splitting/polysemanticity claim'}
              for i, values in enumerate(v for v in components.values() if len(v)>1)]
    pd.DataFrame(groups, columns=['group_id','feature_ids','n_features','status']).to_csv(output / 'candidate_feature_groups.csv', index=False)
    (output / 'metadata.json').write_text(json.dumps({'selection': 'top five decoder-cosine and top five sequence-Jaccard neighbors for every latent',
        'activation_unit': 'sequence means and any-active overlap; 256 distinct test homology clusters',
        'histogram_scope': 'all unordered distinct dictionary pairs', 'group_thresholds': {'decoder_cosine_min':.8, 'activation_correlation_min':.5, 'active_sequence_support_min':10},
        'limitations': ['conditional coactivation is directional and undefined when conditioning support is zero',
                        'rare and constant features have undefined activation correlations',
                        'ambient rank <=384 is a linear algebra bound, not proof of semantic redundancy',
                        'similarity does not establish semantic identity, splitting, absorption or polysemanticity'],
        'n_candidate_groups': len(groups)}, indent=2))
    print(pd.DataFrame(ranks).to_string(index=False)); print('Candidate groups:', len(groups))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='results/20261209/sprint2/dictionary')
    p.add_argument('--atlas', default='results/20261209/sprint2/atlas_stability'); a = p.parse_args(); run(a.output, a.atlas)
