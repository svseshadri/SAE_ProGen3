"""Evidence matrix for future architecture comparisons; never starts training."""
from pathlib import Path
import pandas as pd


def main():
    output = Path('results/20261209/sprint2')
    architectures = [
        ('Current Top-K, k=32', 'retain as frozen reference and observational atlas',
         'Corrected full replacement fails behavioral target; retain residual-preserving hypothesis separately.', 'measured current checkpoint'),
        ('Top-K with alternative k', 'test sparsity versus representation/behavior trade-off',
         'Determine whether extra active directions improve behavioral fidelity with acceptable interpretability.', 'NOT RUN'),
        ('BatchTopK', 'test allocation of sparsity across heterogeneous token contexts',
         'Compare rare/common context coverage under matched average activation budget.', 'NOT RUN'),
        ('JumpReLU', 'test alternative activation-threshold parameterization',
         'Compare feature prevalence/stability and behavior at matched numerical error/sparsity.', 'NOT RUN'),
        ('Matryoshka', 'test representation organization across dictionary sizes',
         'Compare nested-capacity stability and geometric/activity overlap.', 'NOT RUN'),
        ('End-to-end behavior-aware SAE', 'test adding a downstream behavioral objective',
         'Corrected NLL/KL failure directly motivates a prospective trade-off test; biochemical effects remain unknown.', 'NOT RUN'),
    ]
    rows = []
    for name, purpose, limitation, status in architectures:
        rows.append({'architecture': name, 'purpose': purpose, 'observed_limitation_to_test': limitation,
                     'status': status, 'numerical_reconstruction': 'raw and normalized MSE/NMSE/EV; fixed residue mask',
                     'behavioral_fidelity': 'predeclared <5% mean sequence relative NLL degradation; KL and uncertainty also required',
                     'sparsity': 'report per-token L0 and cohort distributions; match budgets for comparisons',
                     'dead_feature_fraction': 'same full held-out support; sample-unobserved is not dead',
                     'interpretability': 'prespecified observational concepts, missing-label handling, no causal inference',
                     'stability': 'new cluster-disjoint cohorts and external confirmation where possible',
                     'dictionary_redundancy': 'geometry and activation agreement with support; no semantic labels from similarity alone',
                     'computational_cost': 'matched hardware/precision/token count; train/inference time and peak memory',
                     'acceptance': 'freeze train/validation/test rules and thresholds before training; include native/PCA/random baselines'})
    pd.DataFrame(rows).to_csv(output / 'architecture_evaluation_matrix.csv', index=False)
    (output / 'architecture_research_decision.md').write_text('''# Architecture decision

Retain the existing frozen Top-K SAE for observational analysis and as the
reference checkpoint. Its corrected full-state replacement fails the original
behavioral fidelity target on the 39-cluster housekeeping benchmark. Do not call
it a behaviorally faithful full replacement. This failure does not settle the
validity of residual-preserving displacement methods, which remain a separately
gated question. No protease-specific causal promotion or generation is authorized.

Alternative architectures merit a prespecified evaluation, not an automatic
replacement decision. The matrix records hypotheses to test; no alternative
architecture was trained or measured in this sprint. Behavior-aware training is
motivated by actual corrected NLL/KL failures, not only by the historical indexing
mistake. Improved numerical error alone is insufficient: the PCA-128 pilot has
lower numerical error than PCA-32 but worse behavioral NLL in this cohort.
The easy benign family-proxy probe is near ceiling for several representations
and does not demonstrate an interpretability advantage for the SAE.

Before any training sweep, freeze comparable data, active-feature budgets,
normalization, masks, numerical/behavioral metrics, uncertainty units, evaluation
costs, and independent observational tasks. Require training-only fitting and
untouched confirmation rather than feature reselection on the current tests.
''')

if __name__ == '__main__':
    main()
