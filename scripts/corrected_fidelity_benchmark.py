"""Versioned trained-index reconstruction benchmark; no latent-specific steering."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.fidelity_metrics import behavior_metrics, matched_error_controls, representation_metrics
from analysis.fidelity.representation_validation import audit_boundaries, capture_boundaries, compare_tensors, hidden_index_mapping
from scripts.evaluate_reconstruction import (
    ProGen3BatchPreparer, ProGen3ForCausalLM, forward_with_replaced_hidden_index,
    get_hidden_state_by_index, load_sae_checkpoint, sae_reconstruct_hidden,
)

DEFAULT_CHECKPOINT = 'results/topk_sae_layer6_d4096_k32_run1/best.pt'
DEFAULT_OUTPUT = 'results/20261209/sprint2/benchmark'
REFERENCE_PATTERN = r'^(KCY|KAD|DYR|SOD[A-Z0-9]*|TPI|PGK|G3P[A-Z0-9]*|MDH|ENO|G6PI|NDK|THIO|RS\d+[A-Z]?|RL\d+[A-Z]?)_'
LAMBDAS = [.1, .25, .5, .75, .9, .95, 1.0]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_references(frame, n_sequences, seed=42):
    """Known housekeeping entry-name families, no outcome-based selection."""
    eligible = frame.loc[(frame.class_label == 0) & frame.entry_name.str.match(REFERENCE_PATTERN)].copy()
    eligible['sequence_id'] = eligible.index
    # One uniformly chosen member per recorded cluster, then a uniform cluster sample.
    rng = np.random.default_rng(seed)
    representatives = [g.iloc[int(rng.integers(len(g)))] for _, g in eligible.groupby('cluster_id', sort=True)]
    if len(representatives) < n_sequences:
        raise ValueError(f'Requested {n_sequences} reference clusters; only {len(representatives)} available')
    selected = rng.choice(len(representatives), n_sequences, replace=False)
    return pd.DataFrame([representatives[i] for i in selected]).sort_values('sequence_id').reset_index(drop=True)


def fit_linear_baselines(checkpoint, n_sequences=256, seed=42, include_special_tokens=False):
    """Fit normalized-space PCA mean/covariance from training clusters only."""
    frame = pd.read_csv('data/processed/s1a70/s1a70_train.csv')
    raw = torch.load('data/embeddings/s1a70_train_layer6_raw.pt', mmap=True, map_location='cpu', weights_only=False)
    offsets = np.r_[0, np.cumsum(raw['lengths'].numpy())]
    rng = np.random.default_rng(seed)
    groups = list(frame.groupby('cluster_id', sort=True).indices.values())
    chosen = rng.choice(len(groups), min(n_sequences, len(groups)), replace=False)
    ids = sorted(int(rng.choice(groups[i])) for i in chosen)
    mean = checkpoint['input_mean'].numpy().astype(np.float64)
    std = checkpoint['input_std'].numpy().astype(np.float64)
    total = np.zeros(len(mean)); second = np.zeros((len(mean), len(mean))); n_tokens = 0
    for sid in ids:
        a = offsets[sid] if include_special_tokens else offsets[sid] + 2
        b = offsets[sid + 1] if include_special_tokens else a + len(frame.iloc[sid].sequence)
        x = (raw['activations'][a:b].numpy().astype(np.float64) - mean) / std
        total += x.sum(0); second += x.T @ x; n_tokens += len(x)
    center = total / n_tokens
    covariance = second / n_tokens - np.outer(center, center)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    random_basis = np.linalg.qr(np.random.default_rng(seed + 1).normal(size=(len(mean), len(mean))))[0]
    return {'center': center.astype(np.float32), 'components': eigenvectors[:, order].astype(np.float32),
            'eigenvalues': eigenvalues[order], 'random_basis': random_basis.astype(np.float32),
            'fit_sequence_ids': np.array(ids), 'n_fit_tokens': np.array(n_tokens)}


def summarize(rows, output, seed=42, n_bootstrap=2000):
    frame = pd.DataFrame(rows)
    numeric = ['base_nll', 'patched_nll', 'delta_nll', 'relative_nll_degradation_pct',
               'kl_base_to_patched', 'top1_agreement', 'topk_set_overlap', 'entropy_difference',
               'mse', 'nmse', 'explained_variance', 'reconstruction_cosine', 'relative_error_l2']
    records = []; draws = []
    for (condition, fraction), g in frame.groupby(['condition', 'restored_residual_fraction'], dropna=False, sort=False):
        g = g.sort_values('sequence_id')
        indices = np.random.default_rng(seed).integers(0, len(g), size=(n_bootstrap, len(g)))
        count = g.n_target_residues.to_numpy()
        values = g[numeric].to_numpy()
        for weighting in ['sequence', 'token']:
            if weighting == 'sequence':
                estimates = values.mean(0)
                bs = values[indices].mean(1)
            else:
                estimates = np.average(values, axis=0, weights=count)
                bs = (values[indices] * count[indices, None]).sum(1) / count[indices].sum(1)[:, None]
            lo, hi = np.quantile(bs, [.025, .975], axis=0)
            record = {'condition': condition, 'restored_residual_fraction': fraction, 'weighting': weighting,
                      'n_sequences': len(g), 'n_clusters': g.cluster_id.nunique(), 'n_residue_targets': int(count.sum()),
                      'bootstrap_unit': 'sequence = homology cluster (one sequence per cluster)',
                      'bootstrap_replicates': n_bootstrap, 'seed': seed}
            for j, metric in enumerate(numeric):
                record[metric] = estimates[j]; record[metric + '_ci_low'] = lo[j]; record[metric + '_ci_high'] = hi[j]
            record['relative_of_aggregate_nll_pct'] = 100 * (record['patched_nll'] - record['base_nll']) / record['base_nll']
            ratio = 100 * (bs[:, 1] - bs[:, 0]) / bs[:, 0]
            record['relative_of_aggregate_nll_ci_low'], record['relative_of_aggregate_nll_ci_high'] = np.quantile(ratio, [.025, .975])
            record['base_perplexity_from_aggregate_nll'] = np.exp(record['base_nll'])
            record['patched_perplexity_from_aggregate_nll'] = np.exp(record['patched_nll'])
            records.append(record)
            if weighting == 'sequence':
                draws.extend({'condition': condition, 'restored_residual_fraction': fraction, 'iteration': i,
                              'relative_nll_degradation_pct': v} for i, v in enumerate(bs[:, 3]))
    pd.DataFrame(records).to_csv(output / 'aggregate_metrics.csv', index=False)
    pd.DataFrame(draws).to_csv(output / 'bootstrap_relative_nll.csv', index=False)


def run(output, n_sequences=64, device='cuda', checkpoint_path=DEFAULT_CHECKPOINT, seed=42, baseline_sequences=256):
    started = time.time(); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if (output / 'sequence_metrics.csv').exists():
        raise FileExistsError('Use an isolated output directory; completed benchmark exists')
    torch.set_num_threads(4); torch.manual_seed(seed)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint['config'] != {'d_in': 384, 'd_sae': 4096, 'k': 32}:
        raise ValueError('Unexpected existing SAE configuration')
    frame = pd.read_csv('data/processed/s1a70/s1a70_test.csv')
    references = select_references(frame, n_sequences, seed)
    references.to_csv(output / 'reference_cohort.csv', index=False)
    plan = {
        'hidden_tuple_index': 6, 'zero_based_block_output': 5, 'next_block_input': 6,
        'checkpoint': checkpoint_path, 'checkpoint_sha256': sha256(checkpoint_path), 'checkpoint_configuration': checkpoint['config'],
        'model': 'Profluent-Bio/progen3-112m', 'model_revision': '006a4f9bde532c0813d7b7d52838b24f9f3adfb1',
        'seed': seed, 'device': device, 'model_dtype': 'bfloat16', 'sae_and_metrics_dtype': 'float32',
        'n_sequences_requested': n_sequences, 'cohort_selection': REFERENCE_PATTERN + '; uniform clusters, one member per cluster',
        'primary_estimand': 'mean sequence relative NLL degradation, 100*(NLL_patched-NLL_base)/NLL_base',
        'behavioral_target_pct': 5.0, 'target_rule': 'strictly less than 5%, fixed before outcomes',
        'target_provenance': 'repo_layout.txt:36 documents approx 5%; user Sprint 2 specifies strict <5%',
        'numerical_target': 'no original numeric pass cutoff recovered; report metrics, do not invent one',
        'interpolation': 'h_hat + lambda*(h-h_hat); lambda=0 reconstruction, lambda=1 identity',
        'patch_scope': 'primary all nonpadding CLM tokens; secondary sae_residue_only explicitly preserves specials',
        'evaluation_mask': 'residue targets only: target token indices 2..AA_length+1, logits at target-1',
        'kl_direction': 'KL(p_baseline || p_condition)',
        'topk_agreement': 'mean |top5(base) intersection top5(condition)|/5 at residue prediction positions',
        'identity_tolerance_max_abs_logits': 1e-6,
        'cache_gate': {'relative_l2_max': .01, 'mean_cosine_min': .999, 'max_abs_over_max_hidden_max': .02},
        'cache_tolerance_rationale': 'cache fp16 vs live bf16 kernels; 1% aggregate relative error and cosine .999 permit quantization, not adjacent-block differences; exact live boundary equality independently required',
        'baseline_fit_partition': 'train only; normalized-space covariance; 32/128 PCs and 32 random orthonormal directions',
        'random_control': 'baseline + per-token norm-matched Gaussian or globally orthogonal-rotated residual',
    }
    (output / 'predeclared_protocol.json').write_text(json.dumps(plan, indent=2))
    baselines = fit_linear_baselines(checkpoint, baseline_sequences, seed)
    np.savez(output / 'linear_baseline_fit.npz', **baselines)
    raw = torch.load('data/embeddings/s1a70_test_layer6_raw.pt', mmap=True, map_location='cpu', weights_only=False)
    offsets = np.r_[0, np.cumsum(raw['lengths'].numpy())]
    sae, normalization = load_sae_checkpoint(checkpoint_path, device)
    model = ProGen3ForCausalLM.from_pretrained(plan['model'], revision=plan['model_revision'], local_files_only=True,
                                            torch_dtype=torch.bfloat16).to(device).eval()
    preparer = ProGen3BatchPreparer()
    rotation = torch.linalg.qr(torch.randn(384, 384, generator=torch.Generator().manual_seed(seed + 2))).Q.to(device)
    tensors = {k: torch.as_tensor(baselines[k], device=device) for k in ['center', 'components', 'random_basis']}
    input_mean, input_std = (normalization[k].to(device) for k in ['input_mean', 'input_std'])
    sequence_rows = []; token_rows = []; boundary_rows = []; cache_rows = []; insertion_rows = []
    covariance_sum = np.zeros(384); covariance_second = np.zeros((384, 384)); residual_count = 0
    try:
        with torch.inference_mode():
            for number, row in references.iterrows():
                sid = int(row.sequence_id)
                batch = preparer.get_batch_kwargs([row.sequence], device=torch.device(device), reverse=False)
                with capture_boundaries(model) as captured:
                    baseline = model(**batch, output_hidden_states=True, return_dict=True, use_cache=False)
                boundary = audit_boundaries(model, baseline, captured, 6)
                boundary_rows.extend({'sequence_id': sid, **r} for r in boundary)
                if not all(r['passed'] for r in boundary):
                    raise RuntimeError('Gate A: exact live boundary equivalence failed')
                hidden = get_hidden_state_by_index(baseline, 6)
                a, b = offsets[sid:sid + 2]
                cached = raw['activations'][a:b].to(device).unsqueeze(0)
                cache = compare_tensors(hidden, cached)
                cache['max_abs_over_max_hidden'] = cache['max_abs_difference'] / max(float(hidden.float().abs().max()), 1e-12)
                cache['passed'] = cache['relative_l2_error'] <= .01 and cache['mean_cosine'] >= .999 and cache['max_abs_over_max_hidden'] <= .02
                cache_rows.append({'sequence_id': sid, **cache})
                if not cache['passed']:
                    raise RuntimeError(f'Gate A: cache equivalence outside predeclared tolerance for {sid}')
                mask = clm_residue_mask(torch.arange(batch['input_ids'].shape[1], device=device)[None], len(row.sequence))
                reconstructed = sae_reconstruct_hidden(sae, hidden, input_mean, input_std)
                residual = hidden.float() - reconstructed
                generator = torch.Generator(device=device).manual_seed(seed + sid)
                gaussian, rotated = matched_error_controls(residual, generator, rotation)
                x = (hidden.float() - input_mean) / input_std
                center = tensors['center']
                conditions = [('baseline', np.nan, hidden), ('identity', 1., hidden), ('sae', 0., reconstructed),
                              ('sae_residue_only', 0., torch.where(mask[..., None], reconstructed, hidden.float()))]
                conditions += [('residual_interpolation', lam, hidden if lam == 1 else reconstructed + lam * residual) for lam in LAMBDAS]
                conditions += [('gaussian_error_control', np.nan, hidden.float() + gaussian),
                               ('rotated_residual_control', np.nan, hidden.float() + rotated)]
                for rank in [32, 128]:
                    basis = tensors['components'][:, :rank]
                    approximation = ((x - center) @ basis @ basis.T + center) * input_std + input_mean
                    conditions.append((f'pca_{rank}', np.nan, approximation))
                basis = tensors['random_basis'][:, :32]
                approximation = ((x - center) @ basis @ basis.T + center) * input_std + input_mean
                conditions.append(('random_projection_32', np.nan, approximation))
                native_r = residual[mask].cpu().numpy().astype(np.float64)
                covariance_sum += native_r.sum(0); covariance_second += native_r.T @ native_r; residual_count += len(native_r)
                for condition, fraction, replacement in conditions:
                    if condition == 'baseline':
                        logits = baseline.logits
                    else:
                        if number == 0:
                            with capture_boundaries(model) as insertion:
                                logits = forward_with_replaced_hidden_index(model, batch, 6, replacement)
                            observed = insertion['block_6_input']
                            metric = compare_tensors(replacement.to(hidden.dtype), observed)
                            insertion_rows.append({'sequence_id': sid, 'condition': condition, **metric,
                                                   'passed': metric['max_abs_difference'] == 0})
                            if metric['max_abs_difference'] != 0:
                                raise RuntimeError('Reconstruction not observed at the verified insertion point')
                        else:
                            logits = forward_with_replaced_hidden_index(model, batch, 6, replacement)
                    behavior, per_target = behavior_metrics(baseline.logits, logits, batch['labels'], mask)
                    representation, per_input = representation_metrics(hidden, replacement.to(hidden.dtype), mask)
                    full_logit_difference = float((baseline.logits.float() - logits.float()).abs().max())
                    if condition == 'identity' and full_logit_difference > 1e-6:
                        raise RuntimeError('Gate B: identity failed; stopping before larger benchmark')
                    sequence_rows.append({'sequence_id': sid, 'accession': row.accession, 'cluster_id': row.cluster_id,
                        'condition': condition, 'restored_residual_fraction': fraction,
                        'full_max_abs_logit_difference': full_logit_difference, **behavior, **representation})
                    if condition in ['sae', 'identity']:
                        for position in range(len(row.sequence)):
                            token_rows.append({'sequence_id': sid, 'condition': condition, 'residue_position_1based': position + 1,
                                'relative_position': position / max(len(row.sequence) - 1, 1),
                                'representation_semantics': 'input residue p; behavior target residue p uses logit at preceding token',
                                **{k: float(v[position]) for k, v in per_input.items()},
                                **{k: float(v[position]) for k, v in per_target.items()}})
                print(f'{number + 1}/{len(references)} completed sequence_id={sid}', flush=True)
                del captured, conditions, baseline
    finally:
        pd.DataFrame(boundary_rows).to_csv(output / 'boundary_equivalence.csv', index=False)
        pd.DataFrame(cache_rows).to_csv(output / 'cache_equivalence.csv', index=False)
        pd.DataFrame(insertion_rows).to_csv(output / 'insertion_equivalence.csv', index=False)
        pd.DataFrame(sequence_rows).to_csv(output / 'sequence_metrics.csv', index=False)
        pd.DataFrame(token_rows).to_csv(output / 'residue_metrics.csv', index=False)
    summarize(sequence_rows, output, seed)
    covariance = covariance_second / residual_count - np.outer(covariance_sum / residual_count, covariance_sum / residual_count)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
    pd.DataFrame({'component': np.arange(1, 385), 'eigenvalue': eigenvalues,
                  'cumulative_variance_fraction': np.cumsum(eigenvalues) / eigenvalues.sum()}).to_csv(output / 'residual_eigenspectrum.csv', index=False)
    probability = eigenvalues / eigenvalues.sum()
    effective_rank = np.exp(-(probability[probability > 0] * np.log(probability[probability > 0])).sum())
    plan.update(runtime_seconds=time.time() - started, n_completed_sequences=len(references), model_eval=not model.training,
                residual_covariance_effective_rank=float(effective_rank), residual_covariance_participation_ratio=float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum()),
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0)
    (output / 'run_metadata.json').write_text(json.dumps(plan, indent=2))
    pd.DataFrame(hidden_index_mapping(len(model.model.layers))).to_csv(output / 'hidden_index_mapping.csv', index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=DEFAULT_OUTPUT); p.add_argument('--n-sequences', type=int, default=64)
    p.add_argument('--baseline-sequences', type=int, default=256); p.add_argument('--device', default='cuda')
    p.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT); p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    run(args.output, args.n_sequences, args.device, args.checkpoint, args.seed, args.baseline_sequences)

if __name__ == '__main__':
    main()
