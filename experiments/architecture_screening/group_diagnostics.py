"""Descriptive worst-family summaries on the fixed internal sweep-validation cohort."""
from pathlib import Path
import pandas as pd
root=Path('results/20261210/sprint4');out=root/'full_validation_pilot67'
sequences=pd.read_csv(out/'sequence_metrics.csv');cohort=pd.read_csv(root/'data/validation_cohort.csv')
f=sequences.merge(cohort[['accession','family','functional_groups']],on='accession',validate='one_to_one')
summary=f.groupby('family').agg(n_sequences=('accession','size'),mean_relative_degradation=('relative_nll_degradation_pct','mean'),mean_kl=('kl_base_to_patched','mean'),max_relative_degradation=('relative_nll_degradation_pct','max')).sort_values('mean_relative_degradation',ascending=False)
summary.to_csv(out/'family_performance_summary.csv');f.nlargest(20,'relative_nll_degradation_pct').to_csv(out/'worst_sequences_with_family.csv',index=False)
