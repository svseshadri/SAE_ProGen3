"""Investigate, without suppressing, the warnings inherited from Sprint 1."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from analysis.statistics.confirmatory_causal_statistics import load_causal_data


def main():
    rows = []
    synthetic = []
    for sid in range(12):
        for dose in [-1., 0., 1., 2.]:
            concept = int(sid >= 6)
            synthetic.append({'sequence_id': sid, 'dose_centered': dose, 'concept_positive_int': concept,
                              'motif_specificity_score': .2 + .1*dose + .3*concept + .7*dose*concept + .01*sid})
    data = pd.DataFrame(synthetic)
    model = smf.ols('motif_specificity_score ~ dose_centered * concept_positive_int', data=data).fit()
    robust = model.get_robustcov_results(cov_type='cluster', groups=data.sequence_id)
    diagonal = np.diag(robust.cov_params())
    rows.append({'source': 'noiseless synthetic clustered OLS fixture', 'warning': 'invalid sqrt(covariance diagonal)',
                 'min_covariance_diagonal': diagonal.min(), 'classification': 'degenerate slope uncertainty; roundoff-sized negative variance',
                 'action': 'Do not interpret its uncertainty. Add balanced deterministic sequence slope variation to the regression fixture; preserve known interaction coefficient.'})
    canonical = load_causal_data('results/causal_feature_dose_response.csv')
    for feature in [1644, 2942, 3256]:
        g = canonical.loc[canonical.feature_id == feature]
        model = smf.ols('motif_specificity_score ~ dose_centered * concept_positive_int', data=g).fit()
        robust = model.get_robustcov_results(cov_type='cluster', groups=g.sequence_id)
        diagonal = np.diag(robust.cov_params())
        rows.append({'source': f'canonical feature {feature}', 'warning': 'covariance verification',
                     'min_covariance_diagonal': diagonal.min(),
                     'classification': 'finite positive diagonal' if np.all(np.isfinite(diagonal)) and np.all(diagonal >= 0) else 'unresolved',
                     'action': 'Historical numerical statistics unchanged; layer/metric limitations remain.'})
    for direction in ['custom_fwd', 'custom_bwd']:
        rows.append({'source': 'upstream flash_attn.ops.triton.layer_norm', 'warning': f'torch.cuda.amp.{direction} deprecated',
                     'classification': 'API deprecation; current runtime still works, future compatibility risk',
                     'action': 'Leave visible; no upstream submodule or package change. Identity/control tests verify current numerical path.'})
    rows.append({'source': 'legacy checkpoint loader', 'warning': 'implicit torch.load weights_only default',
                 'classification': 'future API default change',
                 'action': 'Existing trusted local checkpoint format requires optimizer/config metadata; make weights_only=False explicit, no checkpoint content change.'})
    output = Path('results/20261209/sprint2')
    pd.DataFrame(rows).to_csv(output / 'warning_audit.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == '__main__':
    main()
