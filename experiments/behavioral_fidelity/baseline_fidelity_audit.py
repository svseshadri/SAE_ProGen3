"""Read-only canonical artifact audit and separately versioned sensitivity analysis."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from analysis.statistics.confirmatory_causal_statistics import load_causal_data, fit_clustered_interaction, bootstrap_sequence_interactions
from analysis.statistics.grouped_validation import bh_fdr


def audit(root='.', output='results/20261209'):
    root=Path(root); out=Path(output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    def check(experiment, source, metric, reported, actual, limitation='', tolerance=1e-8):
        valid=bool(np.isclose(reported,actual,atol=tolerance,rtol=tolerance))
        rows.append({'experiment_name':experiment,'source_artifact':str(source),'metric':metric,
            'reported_result':reported,'recomputed_result':actual,'verification_status':'VERIFIED' if valid else 'DISCREPANCY',
            'relevant_limitations':limitation})
    recon=pd.read_csv(root/'results/reconstruction_evaluation.csv')
    summary=json.loads((root/'results/reconstruction_evaluation.summary.json').read_text())
    for name,g in [('global',recon),('positive',recon.loc[recon.class_label==1]),('background',recon.loc[recon.class_label==0])]:
        for metric,col in [('mean_base_nll','base_nll'),('mean_patched_nll','patched_nll'),('mean_delta_nll','delta_nll')]:
            check('reconstruction', 'results/reconstruction_evaluation.csv',name+'_'+metric,summary[name][metric],g[col].mean())
        relative=100*(g.patched_nll-g.base_nll)/g.base_nll.abs()
        check('reconstruction','results/reconstruction_evaluation.csv',name+'_mean_relative_nll_degradation_pct',
            summary[name]['mean_relative_nll_degradation_pct'],relative.mean(),
            'Mean of sequence ratios differs from ratio of mean NLLs; both are valid distinct estimands.')
    fidelity=pd.DataFrame([{'n_sequences':len(recon),'mean_base_nll':recon.base_nll.mean(),'mean_patched_nll':recon.patched_nll.mean(),
        'mean_delta_nll':recon.delta_nll.mean(),'mean_sequence_relative_pct':(100*recon.delta_nll/recon.base_nll).mean(),
        'relative_of_means_pct':100*recon.delta_nll.mean()/recon.base_nll.mean(),'mean_raw_hidden_nmse':recon.nmse.mean(),
        'mean_raw_hidden_explained_variance':recon.explained_variance.mean()}])
    fidelity.to_csv(out/'fidelity_summary.csv',index=False)
    for file in ['identity_patch_check','identity_patch_evaluation']:
        identity=pd.read_csv(root/f'results/{file}.csv')
        for col in ['delta_nll','mean_kl','nmse']:
            check('identity',f'results/{file}.csv','max_abs_'+col,0,identity[col].abs().max(),
                  'Pre-correction historical failed diagnostic; corrected identity_patch_evaluation passes.' if file=='identity_patch_check' else 'Corrected historical patch identity; does not verify SAE training-layer alignment.')
    residual=pd.read_csv(root/'results/residual_sensitivity_subset.csv')
    residual.groupby('lambda').agg(n_sequences=('sequence_id','nunique'),mean_delta_nll=('sae_delta_nll','mean'),
        mean_random_delta_nll=('random_noise_delta_nll','mean')).reset_index().to_csv(out/'residual_summary.csv',index=False)
    # Approximate values explicitly stated in the historical report.
    for lam,expected in [(0,.449),(.1,.383),(.25,.273),(.5,.109),(.75,.024),(.9,.003),(1,0)]:
        value=residual.loc[np.isclose(residual['lambda'],lam),'sae_delta_nll'].mean()
        check('residual interpolation','results/residual_sensitivity_subset.csv',f'lambda_{lam}_mean_delta_nll',expected,value,
              'Historical rounded summary; subset differs from complete reconstruction cohort.',tolerance=.002)
    causal=load_causal_data(root/'results/causal_feature_dose_response.csv')
    check('causal metric identity','results/causal_feature_dose_response.csv','max_concentration_formula_error',0,
        (causal.motif_specificity_score-(causal.motif_delta_logprob-causal.nonmotif_delta_logprob)).abs().max(),
        'Legacy metric is unsigned top-k perturbation concentration at same-position labels, includes special tokens; no biological mask.')
    check('causal nll','results/causal_feature_dose_response.csv','max_delta_nll_formula_error',0,
        (causal.delta_nll-(causal.patched_nll-causal.base_nll)).abs().max())
    stats=pd.read_csv(root/'results/confirmatory_causal_statistics.csv')
    boot=pd.read_csv(root/'results/confirmatory_causal_bootstrap.csv')
    fitted=[];sensitivity=[];convergence=[];homology=[]
    metadata=pd.read_csv(root/'data/processed/s1a70/s1a70_test.csv').reset_index(names='sequence_id')
    metadata.sequence_id=metadata.sequence_id.astype(str)
    for feature,g in causal.groupby('feature_id'):
        fit=fit_clustered_interaction(g);fitted.append(asdict(fit))
        historical=stats.loc[stats.feature_id==feature].iloc[0]
        if not fit.estimable: continue
        for metric in ['beta_dose_x_concept','interaction_clustered_se','interaction_ci_low','interaction_ci_high','interaction_p',
                       'n_concept_positive_sequences','n_concept_negative_sequences']:
            check('confirmatory statistics','results/confirmatory_causal_statistics.csv',f'{feature}_{metric}',historical[metric],getattr(fit,metric))
        draws=boot.loc[boot.feature_id==feature,'beta_dose_x_concept'].to_numpy()
        replay,_=bootstrap_sequence_interactions(g,20,int(historical.bootstrap_seed)+int(feature))
        stored=boot.loc[boot.feature_id==feature].merge(replay,on=['feature_id','bootstrap_iteration'],suffixes=('_stored','_replay'))
        check('bootstrap deterministic replay','results/confirmatory_causal_bootstrap.csv',f'{feature}_first_20_max_error',0,
            (stored.beta_dose_x_concept_stored-stored.beta_dose_x_concept_replay).abs().max(),
            'Replays first 20 iterations using stored base seed + feature id; all 5000 intervals separately recomputed from saved draws.')
        for metric,value in [('bootstrap_n_valid',len(draws)),('bootstrap_mean',np.mean(draws)),('bootstrap_median',np.median(draws)),
                             ('bootstrap_ci_low',np.quantile(draws,.025)),('bootstrap_ci_high',np.quantile(draws,.975)),
                             ('bootstrap_fraction_positive',np.mean(draws>0))]:
            check('sequence bootstrap','results/confirmatory_causal_bootstrap.csv',f'{feature}_{metric}',historical[metric],value)
        for n in [100,500,1000,2500,5000]:
            lo,hi=np.quantile(draws[:n],[.025,.975]);convergence.append({'feature_id':feature,'n_replicates':min(n,len(draws)),
                'ci_low':lo,'ci_high':hi,'fraction_positive':np.mean(draws[:n]>0)})
        for seq in g.sequence_id.unique():
            omit=fit_clustered_interaction(g.loc[g.sequence_id!=seq])
            sensitivity.append({'feature_id':feature,'omitted_sequence_id':seq,'beta_dose_x_concept':omit.beta_dose_x_concept,
                'interaction_ci_low':omit.interaction_ci_low,'interaction_ci_high':omit.interaction_ci_high})
        merged=g.merge(metadata[['sequence_id','cluster_id']],on='sequence_id',validate='many_to_one')
        if merged.cluster_id.isna().any(): raise ValueError('Missing cohort cluster mapping')
        model=smf.ols('motif_specificity_score ~ dose_centered * concept_positive_int',data=merged).fit()
        robust=model.get_robustcov_results(cov_type='cluster',groups=merged.cluster_id)
        idx=model.model.exog_names.index('dose_centered:concept_positive_int');ci=robust.conf_int()[idx]
        homology.append({'feature_id':feature,'n_sequences':merged.sequence_id.nunique(),'n_clusters':merged.cluster_id.nunique(),
            'beta_dose_x_concept':robust.params[idx],'ci_low':ci[0],'ci_high':ci[1],'p':robust.pvalues[idx],
            'status':'exploratory homology-cluster robust sensitivity; legacy unsigned response'})
    fitted=pd.DataFrame(fitted);valid=fitted.estimable & fitted.feature_id.isin([727,1644,2942,3256])
    fitted.loc[valid,'interaction_q']=bh_fdr(fitted.loc[valid,'interaction_p'])
    for _,r in fitted.loc[valid].iterrows():
        check('BH FDR','results/confirmatory_causal_statistics.csv',f'{int(r.feature_id)}_q',
              stats.set_index('feature_id').loc[r.feature_id,'interaction_q'],r.interaction_q)
    fitted.to_csv(out/'refit_statistics.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'leave_one_sequence_out.csv',index=False)
    pd.DataFrame(convergence).to_csv(out/'bootstrap_prefix_stability.csv',index=False)
    homology=pd.DataFrame(homology)
    homology['q']=bh_fdr(homology.p)
    homology.to_csv(out/'homology_robust_sensitivity.csv',index=False)
    # Annotation coordinates are recovered external evidence, not inferred from binary labels.
    seq=pd.read_csv(root/'results/ps00134_scanprosite_sequence_audit.csv')
    pos=pd.read_csv(root/'results/ps00134_position_annotations.csv')
    check('PS00134 provenance','results/ps00134_position_annotations.csv','residue_rows',324,len(pos))
    check('PS00134 provenance','results/ps00134_scanprosite_sequence_audit.csv','cohort_sequences',64,len(seq))
    enrichment=pd.read_csv(root/'results/global_feature_enrichment.csv')
    # Verify stored support against the actual discovery split, without interpreting absent annotations as negatives.
    train=pd.read_csv(root/'data/processed/s1a70/s1a70_train.csv')
    for annotation,g in enrichment.groupby('annotation'):
        if annotation in train:
            y=train[annotation].astype(int)
            check('enrichment support','results/global_feature_enrichment.csv',annotation+'_n_positive',g.n_positive.iloc[0],int(y.sum()),
                'Discovery cohort; absent annotation is not a verified biological negative.')
    # Match FDR convention only when it can be identified numerically from available artifact.
    for pcol in ['fisher_p','point_biserial_p']:
        q=bh_fdr(enrichment[pcol]);error=np.nanmax(np.abs(q-enrichment.q_value))
        rows.append({'experiment_name':'enrichment FDR audit','source_artifact':'results/global_feature_enrichment.csv',
            'metric':'global_BH_'+pcol,'reported_result':'q_value','recomputed_result':error,
            'verification_status':'VERIFIED' if error<1e-8 else 'NOT_MATCHED',
            'relevant_limitations':'Candidate correction scope check; mismatch is not proof of historical bug; compare within annotation too.'})
        error=max(np.nanmax(np.abs(bh_fdr(g[pcol])-g.q_value)) for _,g in enrichment.groupby('annotation'))
        rows.append({'experiment_name':'enrichment FDR audit','source_artifact':'results/global_feature_enrichment.csv',
            'metric':'within_annotation_BH_'+pcol,'reported_result':'q_value','recomputed_result':error,
            'verification_status':'VERIFIED' if error<1e-8 else 'NOT_MATCHED',
            'relevant_limitations':'Numerical consistency only; full enrichment recomputation requires original complete sequence feature matrix.'})
    import torch
    from analysis.fidelity.autoregressive_metrics import next_token_signed_deltas
    base=torch.zeros(1,4,5);patched=base.clone();patched[0,1,2]=3
    labels=torch.tensor([[0,1,2,4]]);mask=torch.tensor([[False,False,True,False]])
    correct=next_token_signed_deltas(base,patched,labels,mask)
    old=(patched.log_softmax(-1)-base.log_softmax(-1))[0,1,1]
    pd.DataFrame([{'fixture':'synthetic_next_token_boost','logit_position':1,'predicted_target_position':2,
                  'correct_next_token_signed_delta':float(correct[0,1]),'legacy_same_position_signed_delta':float(old),
                  'interpretation':'Sign differs because legacy scores a different token; not a biological experiment.'}]).to_csv(out/'next_token_scoring_regression.csv',index=False)
    ckpt=torch.load(root/'results/topk_sae_layer6_d4096_k32_run1/best.pt',map_location='cpu',weights_only=False)
    for key,expected in [('d_in',384),('d_sae',4096),('k',32)]:
        check('checkpoint configuration','results/topk_sae_layer6_d4096_k32_run1/best.pt',key,expected,ckpt['config'][key])
    for key,expected in [('val_nmse',.1176),('val_explained_variance',.8824),('dead_latent_fraction',0)]:
        check('checkpoint metrics','results/topk_sae_layer6_d4096_k32_run1/best.pt',key,expected,ckpt['metrics'][key],tolerance=.0001)
    if (out/'layer_alignment_audit.csv').exists():
        layer=pd.read_csv(out/'layer_alignment_audit.csv')
        check('training/intervention layer alignment','data/embeddings/s1a70_test_layer6_raw.pt; scripts/evaluate_reconstruction.py',
            'legacy_hidden_tuple_index_at_layer_argument_6',6,7,
            'Confirmed mismatch: cache/training tuple index 6; historical zero-based block 6 uses tuple index 7. Corrected API identity only; nonzero experiments need separate reruns.')
        rows.append({'experiment_name':'autoregressive scoring audit','source_artifact':'scripts/causal_feature_dose_response.py',
            'metric':'legacy_target_token_offset_from_logit_position','reported_result':'next-token (+1) required',
            'recomputed_result':'same-position (0)','verification_status':'DISCREPANCY',
            'relevant_limitations':'Source audit and synthetic regression: localized legacy metrics use unshifted labels and include special tokens. Global sequence NLL is shifted correctly.'})
        old=pd.read_csv(root/'results/feature_3256_native_activation_summary.csv').set_index('feature_id').loc[3256]
        new=pd.read_csv(out/'native_3256_scope_comparison.csv').iloc[0]
        check('native activation scope/layer comparison','results/feature_3256_native_activation_summary.csv; '+str(out/'native_3256_scope_comparison.csv'),
            '3256_mean_all_CLM_tokens',old['mean'],new['mean'],
            'Different representations: old live runner uses tuple index 7, new native cache uses trained tuple index 6; neither file overwritten.')
    pd.DataFrame(rows).to_csv(out/'artifact_audit.csv',index=False)
    # New names document correspondence; historical files remain unchanged.
    renamed=causal.rename(columns={'motif_specificity_score':'legacy_same_position_topk_abs_perturbation_contrast',
        'motif_delta_logprob':'legacy_same_position_topk_mean_abs_logprob_delta',
        'nonmotif_delta_logprob':'legacy_same_position_remaining_mean_abs_logprob_delta'})
    renamed.to_csv(out/'legacy_response_with_explicit_names.csv',index=False)
    print(pd.DataFrame(rows).verification_status.value_counts().to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--output',default='results/20261209')
    args=p.parse_args();audit(args.root,args.output)
