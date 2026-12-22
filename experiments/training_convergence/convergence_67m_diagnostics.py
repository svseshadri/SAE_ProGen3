"""Read-only final-snapshot dictionary and selected-sequence diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from analysis.dictionary.dictionary_structure import normalize_directions
from topk_sae.sweeps.study_state import atomic_json
ROOT=Path('results/20261211/sprint5');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus')

def dictionary_categories(counts):
    counts=np.asarray(counts)
    if counts.ndim!=1 or np.any(counts<0):raise ValueError('Invalid firing counts')
    return {'inactive':counts==0,'rare_1_to_9':(counts>0)&(counts<10),'supported_ge10':counts>=10}

def main():
    rows=[];prevalence=[];sequences=[];tails=[];families=[];associations=[];normrows=[]
    selected=json.loads((ROOT/'finalist_selection/selection.json').read_text())['candidates'];chosen={x['source_trial'] for x in selected}
    cohort=pd.read_csv('results/20261210/sprint4/data/validation_cohort.csv')[['accession','family','functional_groups','length']]
    for number in range(200):
        p=SOURCE/'trials'/f'trial_{number:04d}';metrics=json.loads((p/'metrics.json').read_text());arrays=np.load(p/'final_dictionary_diagnostics.npz')
        counts=arrays['final_training_feature_firing_counts'];sums=arrays['final_training_feature_activation_sum'];cats=dictionary_categories(counts)
        row={'trial_number':number,'width':len(counts),'residues':metrics['final_training_corpus_residue_tokens'],'inactive_n':int(cats['inactive'].sum()),'rare_n':int(cats['rare_1_to_9'].sum()),'supported_ge10_n':int(cats['supported_ge10'].sum())}
        for key,actual in [('final_training_corpus_dictionary_utilization',(counts>0).mean()),('final_training_corpus_dead_feature_fraction',cats['inactive'].mean()),('final_training_corpus_rare_feature_fraction_lt10',cats['rare_1_to_9'].mean())]:
            assert np.isclose(metrics[key],actual,atol=1e-12);row[key]=float(actual)
        row['active_conditional_magnitude_le1e_6_n']=int(((counts>0)&(sums/np.maximum(counts,1)<=1e-6)).sum())
        rows.append(row)
        if number not in chosen:continue
        payload=torch.load(metrics['checkpoint_path'],mmap=True,map_location='cpu',weights_only=False)
        _,encoder_norm=normalize_directions(payload['model_state_dict']['encoder.weight'].numpy())
        _,decoder_norm=normalize_directions(payload['model_state_dict']['decoder.weight'].numpy().T)
        pd.DataFrame({'feature_id':np.arange(len(counts)),'final_training_count':counts,'training_residue_prevalence':counts/row['residues'],
          'conditional_magnitude':np.where(counts>0,sums/np.maximum(counts,1),np.nan),'encoder_norm':encoder_norm,'decoder_norm':decoder_norm}).to_csv(ROOT/'dictionary_diagnostics'/f'trial_{number:04d}_feature_diagnostics.csv',index=False)
        for kind,values in [('encoder',encoder_norm),('decoder',decoder_norm)]:
            normrows.append({'trial_number':number,'direction_type':kind,'min':float(values.min()),'median':float(np.median(values)),'max':float(values.max()),'zero_norm_n':int((values==0).sum()),'sampled_decoder_nearest_cosine_median':metrics['sampled_decoder_nearest_cosine_median'],'similarity_scope':metrics['decoder_similarity_scope']})
        del payload
        for q in [0,.05,.25,.5,.75,.95,1]:prevalence.append({'trial_number':number,'quantile':q,'all_feature_residue_prevalence':float(np.quantile(counts/row['residues'],q)),'active_conditional_magnitude':float(np.quantile(sums[counts>0]/counts[counts>0],q))})
        f=pd.read_csv(p/'sequence_metrics.csv').merge(cohort,on='accession',validate='one_to_one');f['trial_number']=number;assert len(f)==256 and f.cluster_id.nunique()==256;sequences.append(f)
        out={'trial_number':number,'n_sequences':len(f),'n_clusters':f.cluster_id.nunique()}
        for c in ['base_nll','delta_nll','relative_nll_degradation_pct','kl_base_to_patched']:
            for q in [.5,.9,.95,1]:out[f'{c}_q{q:g}']=float(f[c].quantile(q))
        for threshold in [5,10,25,50]:out[f'fraction_relative_nll_ge{threshold}']=float(f.relative_nll_degradation_pct.ge(threshold).mean())
        tails.append(out)
        for group,g in f.groupby('family',dropna=False):
            if len(g)>=5:families.append({'trial_number':number,'family':group,'n_sequences':len(g),'n_clusters':g.cluster_id.nunique(),'mean_relative_nll_pct':g.relative_nll_degradation_pct.mean(),'mean_delta_nll':g.delta_nll.mean(),'mean_kl':g.kl_base_to_patched.mean(),'descriptive_only':True})
        for x in ['base_nll','length','nmse','reconstruction_cosine','relative_error_l2']:
            for y in ['relative_nll_degradation_pct','delta_nll']:
                associations.append({'trial_number':number,'x':x,'y':y,'spearman_r':f[x].corr(f[y],method='spearman'),'n':len(f),'scope':'selected screening cohort, descriptive association, no causal inference'})
    dest=ROOT/'dictionary_diagnostics';dest.mkdir(exist_ok=True)
    pd.DataFrame(normrows).to_csv(dest/'selected_direction_norms.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'all200_count_reconciliation.csv',index=False);pd.DataFrame(prevalence).to_csv(dest/'selected_prevalence_quantiles.csv',index=False)
    pd.concat(sequences).to_csv(dest/'selected_sequence_metrics.csv',index=False);pd.DataFrame(tails).to_csv(dest/'sequence_tail_summary.csv',index=False);pd.DataFrame(families).to_csv(dest/'family_summary.csv',index=False);pd.DataFrame(associations).to_csv(dest/'sequence_associations.csv',index=False)
    atomic_json(dest/'definitions.json',{'all200_final_counts_reconcile':True,'inactive':'count==0 on 1,361,206 training residue positions, fixed final parameters','rare':'0<count<10; disjoint from inactive','negligible':'conditional activation sum/count<=1e-6 among active features; descriptive scale-specific threshold, not changed qualification',
      'prevalence':'counts/total eligible training residues; all-feature quantiles include zeros','scope':'No new backbone extraction, no extended-training dictionary trajectory inferred, no final outcomes accessed','future_mitigation':'Do not change frozen continuation objective. Separately controlled future AuxK/tied initialization/resampling experiments could test persistent inactivity; none executed. Changing objective or initialization defines a new experiment.',
      'reference':'Gao et al. Scaling and evaluating sparse autoencoders https://arxiv.org/abs/2406.04093'})
    print('All200 dictionary snapshots reconciled; selected5 sequence diagnostics generated')
if __name__=='__main__':main()
