"""Staged, homology-disjoint cached-activation stability; observational only."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from analysis.interpretability.feature_atlas import cached_residue_activations, label_metrics
from topk_sae.models.train_topk_sae import TopKSAE

FIXED_FEATURES = [1, 727, 1644, 2942, 3256, 3228]


def disjoint_cluster_samples(frame, excluded, n_per_sample=128, n_samples=2, seed=42):
    if frame.cluster_id.isna().any():
        raise ValueError('Missing cluster IDs cannot be treated as independent')
    available = frame.loc[~frame.cluster_id.isin(excluded)]
    groups = list(available.groupby('cluster_id', sort=True).indices.values())
    # groupby.indices are positions in available, not original row IDs.
    rng = np.random.default_rng(seed)
    if len(groups) < n_per_sample * n_samples:
        raise ValueError('Insufficient disjoint homology-cluster support')
    chosen = rng.choice(len(groups), n_per_sample * n_samples, replace=False)
    members = [int(available.iloc[int(rng.choice(groups[i]))].name) for i in chosen]
    return [members[i*n_per_sample:(i+1)*n_per_sample] for i in range(n_samples)]


def summary_from_arrays(sample, split, n, arrays, values=None, feature_indices=None, position_sum=None, position_count=None):
    counts, sums = arrays['counts'][:n].sum(0), arrays['sums'][:n].sum(0)
    n_tokens = int(arrays['lengths'][:n].sum())
    maximum = arrays['maxes'][:n].max(0)
    means = arrays['means'][:n]
    conditional = np.divide(sums, counts, out=np.full(len(sums), np.nan), where=counts > 0)
    entropy = np.full(len(sums), np.nan)
    nonzero = sums > 0
    entropy[nonzero] = np.log(sums[nonzero]) - arrays['zlogz'][:n].sum(0)[nonzero] / sums[nonzero]
    rows = pd.DataFrame({'sample': sample, 'split': split, 'n_sequences': n, 'n_clusters': n,
        'n_tokens': n_tokens, 'feature_id': np.arange(len(sums)), 'active_tokens': counts,
        'activation_frequency': counts / n_tokens, 'conditional_mean_activation': conditional,
        'max_activation': maximum, 'sequence_prevalence': (arrays['counts'][:n] > 0).mean(0),
        'between_sequence_mean_variance': means.var(0, ddof=1),
        'activation_mass_token_entropy_nats': entropy,
        'normalized_activation_mass_entropy': entropy / np.log(n_tokens)})
    rows['nonzero_q50'] = np.nan; rows['nonzero_q95'] = np.nan; rows['preferred_position_decile'] = np.nan
    if values is not None:
        order = np.argsort(feature_indices, kind='stable'); sorted_ids = feature_indices[order]; vals = values[order]
        cuts = np.searchsorted(sorted_ids, np.arange(len(sums) + 1))
        for feature in range(len(sums)):
            v = vals[cuts[feature]:cuts[feature+1]]
            if len(v):
                rows.loc[feature, ['nonzero_q50', 'nonzero_q95']] = np.quantile(v, [.5, .95])
    if position_sum is not None:
        rate = position_sum / np.maximum(position_count[:, None], 1)
        rows.loc[counts > 0, 'preferred_position_decile'] = np.argmax(rate[:, counts > 0], axis=0)
    return rows


def encode_sample(name, split, ids, frame, raw, sae, mean, std, device):
    offsets = np.r_[0, np.cumsum(raw['lengths'].numpy())]
    counts = []; sums = []; means = []; maxes = []; zlogz = []; lengths = []; nz_values = []; nz_ids = []
    position_sum = np.zeros((10, sae.d_sae)); position_count = np.zeros(10, dtype=int)
    started = time.time()
    with torch.inference_mode():
        for sid in ids:
            z = cached_residue_activations(raw, sid, len(frame.iloc[sid].sequence), offsets, sae, mean, std, device)
            active = z > 0
            counts.append(active.sum(0)); sums.append(z.sum(0, dtype=np.float64)); means.append(z.mean(0)); maxes.append(z.max(0))
            zlogz.append((z * np.log(np.maximum(z, 1e-20))).sum(0, dtype=np.float64)); lengths.append(len(z))
            _, feature = np.nonzero(active); nz_ids.append(feature); nz_values.append(z[active])
            decile = np.minimum(np.arange(len(z))*10//len(z), 9)
            for b in range(10):
                position_sum[b] += z[decile == b].sum(0, dtype=np.float64); position_count[b] += (decile == b).sum()
    arrays = {key: np.asarray(value) for key, value in [('counts', counts), ('sums', sums), ('means', means),
        ('maxes', maxes), ('zlogz', zlogz), ('lengths', lengths), ('sequence_ids', ids)]}
    values, feature_ids = np.concatenate(nz_values), np.concatenate(nz_ids)
    summary = []
    for n in sorted(set([min(32, len(ids)), min(64, len(ids)), len(ids)])):
        summary.append(summary_from_arrays(name, split, n, arrays, values if n == len(ids) else None,
                       feature_ids if n == len(ids) else None, position_sum if n == len(ids) else None, position_count))
    return pd.concat(summary, ignore_index=True), arrays, values, feature_ids, position_sum, position_count, time.time() - started


def run(output='results/20261209/sprint2/atlas_stability', n_per_sample=128, device='cuda', seed=42):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if (output / 'feature_statistics.csv').exists():
        raise FileExistsError('Use a new output path for a completed stability evaluation')
    started = time.time(); torch.set_num_threads(4); torch.manual_seed(seed)
    checkpoint_path = 'results/topk_sae_layer6_d4096_k32_run1/best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    sae = TopKSAE(**checkpoint['config']).to(device).eval(); sae.load_state_dict(checkpoint['model_state_dict'])
    mean, std = (checkpoint[k].to(device) for k in ['input_mean', 'input_std'])
    previous = json.loads(Path('results/20261209/atlas/metadata.json').read_text())
    frames = {s: pd.read_csv(f'data/processed/s1a70/s1a70_{s}.csv') for s in ['train', 'test', 'val']}
    exclusions = {s: set() for s in frames}
    for item in previous['inputs']:
        exclusions[item['split']].update(frames[item['split']].iloc[item['selected_sequence_ids']].cluster_id)
    causal = pd.read_csv('results/causal_feature_dose_response.csv')
    exclusions['test'].update(frames['test'].iloc[sorted(causal.sequence_id.unique())].cluster_id)
    benchmark = Path('results/20261209/sprint2/benchmark/reference_cohort.csv')
    if benchmark.exists():
        exclusions['test'].update(pd.read_csv(benchmark).cluster_id)
    smoke = json.loads(Path('results/20261209/atlas_smoke/metadata.json').read_text())
    for item in smoke['inputs']:
        exclusions[item['split']].update(frames[item['split']].iloc[item['selected_sequence_ids']].cluster_id)
    cohorts = []
    for split in ['train', 'test', 'val']:
        number = 1 if split == 'val' else 2
        groups = disjoint_cluster_samples(frames[split], exclusions[split], n_per_sample, number, seed)
        for j, ids in enumerate(groups):
            for sid in ids:
                r = frames[split].iloc[sid]
                cohorts.append({'sample': f'{split}_{chr(65+j)}', 'split': split, 'sequence_id': sid,
                                'cluster_id': r.cluster_id, 'accession': r.accession, 'class_label': r.class_label})
    cohort = pd.DataFrame(cohorts); cohort.to_csv(output / 'cohort_plan.csv', index=False)
    plan = {'seed': seed, 'n_per_sample': n_per_sample, 'sampling_unit': 'homology cluster, one sequence per cluster',
            'exclusions': 'prior atlas/smoke clusters, prior causal clusters, new reconstruction benchmark clusters',
            'nested_prefixes': [32, 64, n_per_sample], 'fixed_features': FIXED_FEATURES,
            'independence_scope': 'new cluster-disjoint observational cohorts; test partition was previously used for global reconstruction and some candidate selection; not external independent confirmation',
            'validation_split_scope': 'SAE early-stopping partition, not independent model selection confirmation',
            'estimated_peak_dense_temporary': 'one sequence x 4096 features (~4 MB for 256 residues), never all tokens x all features',
            'entropy_definition': 'Shannon entropy of normalized activation mass across residue tokens, in nats; normalized by log(total residue tokens)',
            'quantiles': 'exact conditional nonzero quantiles at full cohort endpoints only; prefix quantiles explicitly missing'}
    (output / 'predeclared_plan.json').write_text(json.dumps(plan, indent=2))
    all_summary = []; associations = []; data = {}; runtime = []
    for name, g in cohort.groupby('sample', sort=False):
        split = g.split.iloc[0]; frame = frames[split]
        raw = torch.load(f'data/embeddings/s1a70_{split}_layer6_raw.pt', mmap=True, map_location='cpu', weights_only=False)
        if raw['hidden_index'] != 6: raise ValueError('Cache hidden-index mismatch')
        ids = g.sequence_id.to_list()
        summary, arrays, values, fids, psum, pcount, elapsed = encode_sample(name, split, ids, frame, raw, sae, mean, std, device)
        all_summary.append(summary); data[name] = (arrays, values, fids, psum, pcount)
        np.savez_compressed(output / f'{name}_sequence_summaries.npz', **arrays)
        for label in ['class_label', 'has_ps00134', 'has_ps00135', 'has_both_catalytic_motifs']:
            for feature in range(sae.d_sae):
                associations.append({'sample': name, 'split': split, 'feature_id': feature, 'annotation': label,
                                     **label_metrics(frame.iloc[ids][label], arrays['maxes'][:, feature])})
        runtime.append({'sample': name, 'n_sequences': len(ids), 'n_tokens': int(arrays['lengths'].sum()), 'encoding_seconds': elapsed})
        print(f'{name}: {len(ids)} clusters, {int(arrays["lengths"].sum())} residue tokens', flush=True)
    # Pooled A+B is a larger nested sample, not a third independent replicate.
    for split in ['train', 'test']:
        a, b = data[f'{split}_A'], data[f'{split}_B']
        pooled = {k: np.concatenate([a[0][k], b[0][k]], axis=0) for k in a[0]}
        name = f'{split}_AplusB'
        summary = summary_from_arrays(name, split, 2*n_per_sample, pooled, np.r_[a[1], b[1]], np.r_[a[2], b[2]], a[3]+b[3], a[4]+b[4])
        all_summary.append(summary)
        np.savez_compressed(output / f'{name}_sequence_summaries.npz', **pooled)
    statistics = pd.concat(all_summary, ignore_index=True)
    statistics.to_csv(output / 'feature_statistics.csv', index=False)
    pd.DataFrame(associations).to_csv(output / 'annotation_associations.csv', index=False)
    stability = []
    for split in ['train', 'test']:
        first = statistics.loc[(statistics['sample'] == f'{split}_A') & (statistics.n_sequences == n_per_sample)].set_index('feature_id')
        second = statistics.loc[(statistics['sample'] == f'{split}_B') & (statistics.n_sequences == n_per_sample)].set_index('feature_id')
        for metric in ['activation_frequency', 'conditional_mean_activation', 'sequence_prevalence']:
            good = np.isfinite(first[metric]) & np.isfinite(second[metric])
            stability.append({'comparison': f'{split}_A_vs_B_disjoint_clusters', 'metric': metric, 'n_features': int(good.sum()),
                              'spearman_r': spearmanr(first.loc[good, metric], second.loc[good, metric]).statistic,
                              'median_absolute_difference': np.median(np.abs(first.loc[good, metric]-second.loc[good, metric]))})
    statistics_old = pd.read_csv('results/20261209/atlas/feature_atlas.csv')
    for split in ['train', 'test']:
        first = statistics_old.loc[statistics_old.split == split].set_index('feature_id')
        second = statistics.loc[statistics['sample'] == f'{split}_AplusB'].set_index('feature_id')
        stability.append({'comparison': f'{split}_prior128_vs_new256_disjoint_clusters', 'metric': 'activation_frequency', 'n_features': 4096,
                          'spearman_r': spearmanr(first.activation_frequency, second.activation_frequency).statistic,
                          'median_absolute_difference': np.median(np.abs(first.activation_frequency-second.activation_frequency))})
    pd.DataFrame(stability).to_csv(output / 'feature_rank_stability.csv', index=False)
    candidate_ci = []
    for name, g in cohort.groupby('sample', sort=False):
        arrays = data[name][0]; frame = frames[g.split.iloc[0]].iloc[g.sequence_id.to_list()]
        rng = np.random.default_rng(seed); y = frame.has_ps00134.astype(int).to_numpy()
        for feature in FIXED_FEATURES:
            point = label_metrics(y, arrays['maxes'][:, feature]); draws = []
            for _ in range(500):
                idx = rng.integers(len(y), size=len(y))
                value = label_metrics(y[idx], arrays['maxes'][idx, feature])['auroc']
                if np.isfinite(value): draws.append(value)
            lo, hi = np.quantile(draws, [.025, .975]) if draws else [np.nan, np.nan]
            candidate_ci.append({'sample': name, 'feature_id': feature, 'annotation': 'has_ps00134', **point,
                                 'auroc_ci_low': lo, 'auroc_ci_high': hi, 'n_valid_bootstrap': len(draws), 'seed': seed,
                                 'resampling_unit': 'sequence = recorded homology cluster'})
    pd.DataFrame(candidate_ci).to_csv(output / 'fixed_feature_cluster_uncertainty.csv', index=False)
    pd.DataFrame(runtime).to_csv(output / 'runtime.csv', index=False)
    plan.update(total_runtime_seconds=time.time()-started, n_sequences=len(cohort), n_clusters=cohort.cluster_id.nunique(),
                n_residue_tokens=int(sum(x[0]['lengths'].sum() for x in data.values())))
    (output / 'metadata.json').write_text(json.dumps(plan, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='results/20261209/sprint2/atlas_stability')
    p.add_argument('--n-per-sample', type=int, default=128); p.add_argument('--device', default='cuda'); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); run(a.output, a.n_per_sample, a.device, a.seed)
