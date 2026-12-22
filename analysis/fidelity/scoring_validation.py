"""Analytic signed-next-token validation, independent reference and benign checks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis.fidelity.autoregressive_metrics import next_token_signed_deltas
from analysis.interpretability.feature_atlas import label_metrics
from analysis.fidelity.fidelity_metrics import signed_response_summary


def validate(output='results/20261209/sprint2/scoring', benchmark='results/20261209/sprint2/benchmark'):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = []
    def check(name, expected, actual, tolerance=1e-6):
        passed = bool(np.isclose(expected, actual, atol=tolerance, rtol=0))
        rows.append({'validation': name, 'expected': expected, 'observed': actual,
                     'absolute_error': abs(actual - expected), 'tolerance': tolerance,
                     'status': 'PASS' if passed else 'FAIL'})
    labels = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 3, 4, -100, -100]])
    mask = torch.tensor([[False, False, True, True, False, False],
                         [False, False, True, False, False, False]])
    base = torch.zeros(2, 6, 6); patched = base.clone(); amplitude = .2
    for batch, position, target, sign in [(0, 1, 2, 1), (0, 2, 3, -1), (1, 1, 3, 1)]:
        probability = np.exp(sign * amplitude) / 6
        patched[batch, position, target] = np.log(5 * probability / (1 - probability))
    result = next_token_signed_deltas(base, patched, labels, mask)
    check('positive_target_probability', .2, float(result[0, 1]))
    check('negative_target_probability', -.2, float(result[0, 2]))
    check('independent_second_batch_unequal_length', .2, float(result[1, 1]))
    identity = next_token_signed_deltas(base, base, labels, mask)
    check('exact_identity', 0., float(identity[mask[:, 1:]].abs().max()), 0)
    check('BOS_EOS_terminator_padding_excluded', 0, int(torch.isfinite(result[~mask[:, 1:]]).sum()), 0)
    summary = signed_response_summary([amplitude, -amplitude, np.nan])
    check('opposing_effects_signed_mean', 0., summary['signed_mean'], 0)
    check('opposing_effects_absolute_mean', amplitude, summary['mean_absolute'], 0)
    check('opposing_effects_positive_fraction', .5, summary['positive_fraction'], 0)
    check('missing_annotations_excluded', 2, label_metrics([1, np.nan, 0], [1, 10, 0])['n_labeled'], 0)
    examples = []
    for b in range(2):
        for t in range(5):
            if not mask[b, t + 1]:
                continue
            target = int(labels[b, t + 1]); logits = patched[b, t].numpy().astype(np.float64)
            shifted = logits - logits.max()
            independent = shifted[target] - np.log(np.exp(shifted).sum()) + np.log(6)
            check(f'independent_numpy_logprob_batch{b}_logit{t}', independent, float(result[b, t]))
            old_target = int(labels[b, t])
            old = float((patched[b, t].log_softmax(-1) - base[b, t].log_softmax(-1))[old_target])
            examples.append({'batch': b, 'logit_position': t, 'predicted_target_position': t + 1,
                             'target_id': target, 'signed_next_token_delta': float(result[b, t]),
                             'absolute_next_token_delta': abs(float(result[b, t])),
                             'legacy_same_position_signed_delta': old, 'legacy_same_position_absolute_delta': abs(old)})
    pd.DataFrame(examples).to_csv(output / 'synthetic_alignment_examples.csv', index=False)
    benchmark = Path(benchmark)
    if (benchmark / 'sequence_metrics.csv').exists():
        live = pd.read_csv(benchmark / 'sequence_metrics.csv')
        check('benign_forward_signed_mean_equals_minus_delta_NLL', 0., (live.signed_signed_mean + live.delta_nll).abs().max(), 2e-6)
        check('benign_identity_exact_signed_zero', 0., live.loc[live.condition == 'identity', 'signed_mean_absolute'].max(), 0)
        check('benign_magnitudes_do_not_conceal_cancellation', 0., float((live.signed_mean_absolute + 1e-7 < live.signed_signed_mean.abs()).sum()), 0)
        benign_status = 'PASS'
    else:
        benign_status = 'NOT RUN'
    table = pd.DataFrame(rows); table.to_csv(output / 'scoring_validation.csv', index=False)
    definitions = {
        'signed_next_token_logprob_delta': 'log p_condition(x[t+1] | prefix through t) - log p_base(x[t+1] | prefix through t)',
        'NLL_delta': 'negative mean signed next-token logprob delta over the fixed residue target mask',
        'absolute_delta': 'absolute value of each signed token delta before averaging; does not encode direction',
        'cancellation_reporting': 'signed mean plus mean absolute, positive/negative/zero fractions, and token observations',
        'legacy_metric': 'top-k absolute same-position label logprob change minus remaining-position mean; neither biologically localized nor correctly shifted',
        'mask': 'target positions identify residues; BOS, term_1, term_2, EOS and padding excluded. Masked sentinel labels allowed.',
        'missing_annotations': 'unknown/NaN excluded from labeled support; never converted to biological absence',
        'gate_D': 'PASS' if table.status.eq('PASS').all() and benign_status == 'PASS' else 'PARTIAL',
    }
    (output / 'metric_definitions.json').write_text(json.dumps(definitions, indent=2))
    if not table.status.eq('PASS').all():
        raise RuntimeError('Signed scoring validation failed')
    print(table.to_string(index=False)); print('Gate D:', definitions['gate_D'])

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='results/20261209/sprint2/scoring')
    p.add_argument('--benchmark', default='results/20261209/sprint2/benchmark')
    a = p.parse_args(); validate(a.output, a.benchmark)
