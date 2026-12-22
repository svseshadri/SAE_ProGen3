"""Descriptive residual diagnostics from saved corrected benchmark data only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def analyze(benchmark='results/20261209/sprint2/benchmark'):
    root = Path(benchmark)
    sequence = pd.read_csv(root / 'sequence_metrics.csv')
    sequence = sequence.loc[sequence.condition == 'sae'].copy()
    tokens = pd.read_csv(root / 'residue_metrics.csv')
    tokens = tokens.loc[tokens.condition == 'sae'].sort_values(['sequence_id', 'residue_position_1based'])
    # Input residue p contributes to the logit predicting residue p+1, not p.
    tokens['delta_nll_next_residue'] = -tokens.groupby('sequence_id').signed_logprob_delta.shift(-1)
    tokens['position_decile'] = np.minimum((tokens.relative_position * 10).astype(int), 9)
    concentration = []
    for sid, group in tokens.groupby('sequence_id'):
        ordered = np.sort(group.error_squared_norm.to_numpy())[::-1]
        for fraction in [.01, .05, .1]:
            n = max(1, int(np.ceil(len(ordered) * fraction)))
            concentration.append({'sequence_id': sid, 'top_position_fraction': fraction,
                                  'n_positions': n, 'fraction_total_squared_error': ordered[:n].sum() / ordered.sum()})
    pd.DataFrame(concentration).to_csv(root / 'residual_error_concentration.csv', index=False)
    tokens.groupby(['sequence_id', 'position_decile']).agg(
        n_residues=('error_norm', 'size'), mean_error_norm=('error_norm', 'mean'),
        mean_relative_error=('relative_error_norm', 'mean'),
        mean_delta_nll_next_residue=('delta_nll_next_residue', 'mean')).reset_index().to_csv(root / 'residual_position_profiles.csv', index=False)
    correlations = []
    for metric in ['mse', 'nmse', 'reconstruction_cosine', 'relative_error_l2', 'mean_error_norm']:
        x, y = sequence[metric].to_numpy(), sequence.delta_nll.to_numpy()
        bootstrap = []
        rng = np.random.default_rng(42)
        for _ in range(1000):
            idx = rng.integers(len(x), size=len(x))
            bootstrap.append(spearmanr(x[idx], y[idx]).statistic if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0 else np.nan)
        valid = np.asarray(bootstrap); valid = valid[np.isfinite(valid)]
        lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
        correlations.append({'level': 'sequence (one per homology cluster)', 'metric': metric,
                             'response': 'delta_nll', 'n': len(x), 'spearman_r': spearmanr(x, y).statistic,
                             'ci_low': lo, 'ci_high': hi, 'bootstrap_replicates': 1000, 'seed': 42,
                             'interpretation': 'descriptive, no multiple-tested significance claim'})
    paired = tokens.dropna(subset=['delta_nll_next_residue'])
    correlations.append({'level': 'token (descriptive only, correlated within sequence)', 'metric': 'error_squared_norm',
                         'response': 'delta_nll_next_residue', 'n': len(paired),
                         'spearman_r': spearmanr(paired.error_squared_norm, paired.delta_nll_next_residue).statistic,
                         'ci_low': np.nan, 'ci_high': np.nan, 'bootstrap_replicates': 0, 'seed': 42,
                         'interpretation': 'no iid-token p-value or confidence interval'})
    pd.DataFrame(correlations).to_csv(root / 'residual_behavior_correlations.csv', index=False)
    aggregate = pd.read_csv(root / 'aggregate_metrics.csv')
    view = aggregate.loc[(aggregate.weighting == 'sequence') & aggregate.condition.isin(['sae', 'gaussian_error_control', 'rotated_residual_control'])]
    view.to_csv(root / 'residual_matched_control_comparison.csv', index=False)
    # Rank explanations by directness of the available observations, not plausibility as biological mechanism.
    explanations = [
        {'rank': 1, 'explanation': 'Euclidean reconstruction and predicted-token fidelity measure different properties.',
         'evidence_type': 'direct metric comparison', 'test': 'Compare SAE NMSE/cosine with paired delta NLL and KL.'},
        {'rank': 2, 'explanation': 'Residual direction may matter beyond its size.',
         'evidence_type': 'controlled diagnostic, not universal mechanism', 'test': 'Compare native reconstruction displacement with norm-matched Gaussian/rotated controls.'},
        {'rank': 3, 'explanation': 'Sequence and position heterogeneity can dominate mean error summaries.',
         'evidence_type': 'descriptive support', 'test': 'Inspect per-sequence residuals, concentration and position profiles.'},
        {'rank': 4, 'explanation': 'A behavior-aware objective might preserve predictive directions better.',
         'evidence_type': 'untested hypothesis', 'test': 'Future prespecified train-only architecture comparison; no retraining performed.'},
    ]
    pd.DataFrame(explanations).to_csv(root / 'ranked_residual_explanations.csv', index=False)
    print(pd.DataFrame(correlations).to_string(index=False))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--benchmark', default='results/20261209/sprint2/benchmark')
    a = p.parse_args(); analyze(a.benchmark)
