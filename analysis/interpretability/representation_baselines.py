"""Small train-only linear-probe pilot on benign housekeeping family proxies."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from scripts.corrected_fidelity_benchmark import select_references, DEFAULT_CHECKPOINT
from topk_sae.models.train_topk_sae import TopKSAE
from analysis.interpretability.feature_atlas import cached_residue_activations


def feature_vectors(frame, cohort, cache_path, checkpoint, linear):
    raw = torch.load(cache_path, mmap=True, map_location='cpu', weights_only=False)
    offsets = np.r_[0, np.cumsum(raw['lengths'].numpy())]
    mean, std = checkpoint['input_mean'], checkpoint['input_std']
    sae = TopKSAE(**checkpoint['config']).eval(); sae.load_state_dict(checkpoint['model_state_dict'])
    feature = {name: [] for name in ['native_384', 'pca_32', 'pca_128', 'random_32', 'sae_4096']}
    active = {name: [0, 0] for name in feature}; cost = {name: 0. for name in feature}
    center = torch.from_numpy(linear['center'])
    with torch.inference_mode():
        for sid in cohort.sequence_id:
            start = offsets[sid] + 2; stop = start + len(frame.iloc[sid].sequence)
            x = (raw['activations'][start:stop].float() - mean) / std
            representations = {'native_384': x}
            for name, basis in [('pca_32', linear['components'][:, :32]), ('pca_128', linear['components'][:, :128]),
                                ('random_32', linear['random_basis'][:, :32])]:
                begin = time.perf_counter(); representations[name] = (x - center) @ torch.from_numpy(basis)
                cost[name] += time.perf_counter() - begin
            begin = time.perf_counter()
            representations['sae_4096'] = torch.from_numpy(cached_residue_activations(raw, sid, len(x), offsets, sae, mean, std, 'cpu'))
            cost['sae_4096'] += time.perf_counter() - begin
            for name, values in representations.items():
                feature[name].append(values.mean(0).numpy())
                active[name][0] += int((values.abs() > 1e-8).sum()); active[name][1] += values.numel()
    return {k: np.array(v) for k, v in feature.items()}, active, cost


def run(output='results/20261209/sprint2/baseline_pilot', n_train=64, seed=42):
    output = Path(output); output.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)
    train = pd.read_csv('data/processed/s1a70/s1a70_train.csv')
    test = pd.read_csv('data/processed/s1a70/s1a70_test.csv')
    cohort_train = select_references(train, n_train, seed)
    cohort_test = pd.read_csv('results/20261209/sprint2/benchmark/reference_cohort.csv')
    if set(cohort_train.cluster_id) & set(cohort_test.cluster_id):
        raise ValueError('Train/test cluster overlap')
    label = lambda f: f.entry_name.str.match(r'^(RS\d+[A-Z]?|RL\d+[A-Z]?)_').astype(int).to_numpy()
    y_train, y_test = label(cohort_train), label(cohort_test)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError('Insufficient family-proxy class support')
    cohort_train.assign(partition='train', ribosomal_proxy=y_train).to_csv(output / 'train_cohort.csv', index=False)
    cohort_test.assign(partition='test', ribosomal_proxy=y_test).to_csv(output / 'test_cohort.csv', index=False)
    checkpoint = torch.load(DEFAULT_CHECKPOINT, map_location='cpu', weights_only=False)
    linear = np.load('results/20261209/sprint2/benchmark/linear_baseline_fit.npz')
    x_train, active_train, cost_train = feature_vectors(train, cohort_train, 'data/embeddings/s1a70_train_layer6_raw.pt', checkpoint, linear)
    x_test, active_test, cost_test = feature_vectors(test, cohort_test, 'data/embeddings/s1a70_test_layer6_raw.pt', checkpoint, linear)
    rows = []; prediction_rows = []
    for name in x_train:
        scaler = StandardScaler().fit(x_train[name])
        model = LogisticRegression(C=1., solver='liblinear', random_state=seed, max_iter=2000)
        begin = time.perf_counter(); model.fit(scaler.transform(x_train[name]), y_train); elapsed = time.perf_counter() - begin
        probability = model.predict_proba(scaler.transform(x_test[name]))[:, 1]
        auc = roc_auc_score(y_test, probability); draws = []; rng = np.random.default_rng(seed)
        for _ in range(1000):
            idx = rng.integers(len(y_test), size=len(y_test))
            if len(np.unique(y_test[idx])) == 2:
                draws.append(roc_auc_score(y_test[idx], probability[idx]))
        lo, hi = np.quantile(draws, [.025, .975])
        rows.append({'representation': name, 'dimensions': x_train[name].shape[1], 'n_train_sequences_clusters': len(y_train),
                     'n_test_sequences_clusters': len(y_test), 'n_positive_train': int(y_train.sum()), 'n_positive_test': int(y_test.sum()),
                     'test_auroc': auc, 'test_auroc_ci_low': lo, 'test_auroc_ci_high': hi,
                     'test_auprc': average_precision_score(y_test, probability), 'test_accuracy': accuracy_score(y_test, probability >= .5),
                     'train_token_nonzero_fraction': active_train[name][0] / active_train[name][1],
                     'test_token_nonzero_fraction': active_test[name][0] / active_test[name][1],
                     'cpu_transform_seconds_train': cost_train[name], 'cpu_transform_seconds_test': cost_test[name],
                     'probe_fit_seconds': elapsed, 'probe_iterations': int(model.n_iter_.max()), 'seed': seed,
                     'status': 'pilot; no tuning; no biological causal interpretation'})
        prediction_rows.extend({'representation': name, 'sequence_id': int(sid), 'label': int(y), 'probability': float(p)}
                               for sid, y, p in zip(cohort_test.sequence_id, y_test, probability))
        np.savez_compressed(output / f'{name}_probe.npz', coefficients=model.coef_, intercept=model.intercept_,
                            scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
    pd.DataFrame(rows).to_csv(output / 'representation_pilot.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'test_predictions.csv', index=False)
    (output / 'metadata.json').write_text(json.dumps({'seed': seed, 'task': 'ribosomal-entry-name proxy vs other selected housekeeping references',
        'label_provenance': 'stored UniProt entry-name prefixes, not experimentally verified function',
        'training_only': 'PCA covariance/mean, representation scaling, probe fit, all model choices; no test tuning',
        'feature_pooling': 'mean residue representation, signed for native/PCA/random; SAE nonnegative mean',
        'linear_baseline_fit': 'benchmark/linear_baseline_fit.npz; 256 train clusters',
        'bootstrap_unit': 'one test sequence per recorded cluster',
        'limitations': ['small family proxy pilot, not catalytic/function validation',
                        'unequal representation widths/capacity; no architecture superiority claim',
                        'CPU transform timings exclude disk I/O and are descriptive; native is a no-transform reference',
                        'test cohort already used for reconstruction; not a new independent biochemical dataset']}, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='results/20261209/sprint2/baseline_pilot')
    p.add_argument('--n-train', type=int, default=64); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); run(a.output, a.n_train, a.seed)
