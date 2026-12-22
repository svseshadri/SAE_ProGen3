"""Descriptive confounding and similarity diagnostics from the saved atlas only."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.interpretability.feature_atlas import label_metrics, safe_spearman
from analysis.statistics.grouped_validation import grouped_bootstrap


def run(directory='results/20261209/atlas', n_bootstrap=500, seed=42):
    directory=Path(directory)
    seq=pd.read_csv(directory/'sequence_features.csv')
    rows=[];uncertainty=[];within=[]
    for split,g in seq.groupby('split'):
        metadata=pd.read_csv(f'data/processed/s1a70/s1a70_{split}.csv').reset_index(names='sequence_id')
        merged=g.merge(metadata[['sequence_id','has_ps00134','has_ps00135']],on='sequence_id',validate='many_to_one')
        for (feature,cl),f in merged.groupby(['feature_id','class_label']):
            rows.append({'split':split,'feature_id':feature,'class_label':cl,'n_sequences':len(f),'n_clusters':f.cluster_id.nunique(),
                'sequence_prevalence':(f.max_activation>0).mean(),'mean_sequence_activation':f.mean_activation.mean(),
                'median_sequence_activation':f.mean_activation.median(),
                'within_class_length_spearman':safe_spearman(f.length,f.mean_activation),
                'winsorized_95pct_mean':f.mean_activation.clip(upper=f.mean_activation.quantile(.95)).mean()})
        for feature,f in merged.groupby('feature_id'):
            draws,ci=grouped_bootstrap(f,'cluster_id',lambda x:x.mean_activation.mean(),n_bootstrap,seed)
            uncertainty.append({'split':split,'feature_id':feature,'n_sequences':len(f),'n_clusters':f.cluster_id.nunique(),
                'mean_sequence_activation':f.mean_activation.mean(),'ci_low':ci[0],'ci_high':ci[1],
                'resampling_unit':'homology cluster','n_bootstrap':n_bootstrap,'seed':seed,
                'status':'descriptive sampled-cohort estimate'})
            # Conditional on broad family proxy: annotation discrimination within S1A.
            s1a=f.loc[f.class_label==1]
            for label in ['has_ps00134','has_ps00135']:
                within.append({'split':split,'feature_id':feature,'annotation':label,'stratum':'class_label=1',
                               **label_metrics(s1a[label],s1a.max_activation)})
    pd.DataFrame(rows).to_csv(directory/'candidate_class_strata.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(directory/'candidate_grouped_uncertainty.csv',index=False)
    pd.DataFrame(within).to_csv(directory/'within_family_proxy_associations.csv',index=False)
    atlas=pd.read_csv(directory/'feature_atlas.csv')
    atlas.pivot(index='feature_id',columns='split',values=['activation_frequency','conditional_mean_activation','sequence_prevalence']).to_csv(directory/'feature_summary.csv')
    pairs=pd.read_csv(directory/'pair_diagnostics.csv');pairs=pairs.loc[pairs.feature_a<pairs.feature_b].copy()
    pairs['interpretation']='exploratory pair indicator only; not proof of redundancy, absorption, splitting or polysemanticity'
    pd.concat([pairs.nlargest(10,'decoder_cosine'),pairs.nlargest(10,'sequence_jaccard')]).drop_duplicates(['feature_a','feature_b']).to_csv(directory/'candidate_similarity_pairs.csv',index=False)
    associations=pd.read_csv(directory/'associations.csv')
    top=associations.loc[(associations.status=='descriptive') & (associations.auroc>=.8)].copy()
    top.groupby(['split','feature_id']).agg(n_associated_annotation_proxies=('annotation','size'),annotations=('annotation',';'.join)).assign(
        interpretation='overlapping labels prevent identifying polysemanticity from these associations').to_csv(directory/'multiple_annotation_indicators.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',default='results/20261209/atlas')
    p.add_argument('--n-bootstrap',type=int,default=500);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();run(a.directory,a.n_bootstrap,a.seed)
