"""Fair-support correspondence controls and existing-artifact methodology contracts."""
from pathlib import Path
import json,itertools
import numpy as np
import pandas as pd
from experiments.independent_replication.replication_analysis import OUT,SUMMARY
from analysis.statistics.convergence_statistics import paired_bootstrap
from topk_sae.sweeps.study_state import atomic_json

def sequence_summaries():
    from experiments.independent_replication.replication_analysis import load_sequences,TOKENS
    rows=[]
    for n in [140,40]:
        for seed in [42,43,44]:
            f=load_sequences(n,seed,TOKENS[-1]);r={'trial':n,'seed':seed,'n_sequences':len(f)}
            for c in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','nmse']:
                for q in [.5,.9,.95,1]:r[f'{c}_q{q}']=f[c].quantile(q)
            rows.append(r)
    pd.DataFrame(rows).to_csv(SUMMARY/'sequence_tail_summary.csv',index=False)
    f=pd.read_csv(SUMMARY/'per_protein_seed_summary.csv');keys=['accession','source_sequence_id','cluster_id'];a=f[f.trial==140].set_index(keys);b=f[f.trial==40].set_index(keys);assert a.index.equals(b.index)
    x=a.relative_nll_degradation_pct_mean;y=b.relative_nll_degradation_pct_mean
    pd.DataFrame([{'n_proteins':len(a),'140_lower_degradation_than40':int((x<y).sum()),'140_improves_native_40_worsens':int(((x<0)&(y>0)).sum()),'40_improves_native_140_worsens':int(((y<0)&(x>0)).sum()),'both_worsen_native':int(((x>0)&(y>0)).sum()),'mean_seed_degradation_rank_spearman':x.corr(y,method='spearman'),'scope':'descriptive per-protein means across3seeds; no biologicalcauses inferred'}]).to_csv(SUMMARY/'configuration_sequence_cases.csv',index=False)


def main():
    sequence_summaries()
    f=pd.read_csv(SUMMARY/'activation_correspondence_summary.csv');quant=pd.read_csv(SUMMARY/'activation_correspondence_quantiles.csv');extra=[];categories=[]
    for n in [140,40]:
        for a,b in itertools.combinations([42,43,44],2):
            root=OUT/'activation_correspondence';x=pd.read_csv(root/f'trial{n}_{a}_{b}_geometric_match_per_feature.csv');y=pd.read_csv(root/f'trial{n}_{a}_{b}_development_prevalence_control_per_feature.csv');common=x.eligible&y.eligible
            for kind,g in [('geometric_match',x),('development_prevalence_control',y)]:
                select=(f.trial==n)&(f.seed_a==a)&(f.seed_b==b)&(f.kind==kind);f.loc[select,'common_eligible_n']=int(common.sum());f.loc[select,'pearson_common_mean']=g.loc[common,'pearson'].mean();f.loc[select,'jaccard_common_mean']=g.loc[common,'jaccard'].mean()
                for q in np.linspace(0,1,101):extra.append(dict(trial=n,seed_a=a,seed_b=b,kind='common_eligible_'+kind,metric='pearson',quantile=q,value=g.loc[common,'pearson'].quantile(q)))
            categories.append(dict(trial=n,seed_a=a,seed_b=b,strong_geometry_ge08=int((x.geometric_cosine>=.8).sum()),strong_geometry_assessable=int(((x.geometric_cosine>=.8)&x.eligible).sum()),strong_geometry_insufficient_activity=int(((x.geometric_cosine>=.8)&~x.eligible).sum()),remaining_lower_geometry=int((x.geometric_cosine<.8).sum()),semantic_evidence='NOT ESTABLISHED; activity-supported geometric relation only'))
    f.to_csv(SUMMARY/'activation_correspondence_summary.csv',index=False);pd.concat([quant[~quant.kind.str.startswith('common_eligible')],pd.DataFrame(extra)],ignore_index=True).to_csv(SUMMARY/'activation_correspondence_quantiles.csv',index=False);pd.DataFrame(categories).to_csv(SUMMARY/'correspondence_categories.csv',index=False)
    drift=pd.read_csv(OUT/'numerical_repeatability/per_sequence_drift.csv');summary=pd.read_csv(SUMMARY/'numerical_repeatability_summary.csv')
    for keys,g in drift.groupby(['trial','seed','tokens']):
        select=(summary.trial==keys[0])&(summary.seed==keys[1])&(summary.tokens==keys[2])
        for c in ['primary_relative_change','common_denominator_change','common_native_change']:
            mean,lo,hi=paired_bootstrap(g[c],g.cluster_id);summary.loc[select,c+'_ci_low']=lo;summary.loc[select,c+'_ci_high']=hi
    summary.to_csv(SUMMARY/'numerical_repeatability_summary.csv',index=False)
    old=Path('results/20261213/sprint6a/behavior_aware_methodology');fixed=json.loads((old/'fixed_weight_batching/result.json').read_text());recovery=json.loads((old/'validation.json').read_text());assert fixed['same_layout_identity']==0 and all(x['max_valid_tensor_repeat_difference']==0 for x in fixed['repeats']);assert all(v==0 for v in recovery['recovery_max_differences'].values())
    atomic_json(OUT/'methodology/next_comparison_protocol.json',{'status':'PREPARED_NOT_RUN','hypothesis':'Atmatchedarchitecture/sparsity/exposure, an explicit aligned predictive objective may reduce native||patchedKL beyond reconstructionMSE; no efficacyclaimyet','reference':'Trial140 conventional3-seed performance nowaudited; not interchangeable withchangedexecution/projection control','factors':['MSE versusMSE+.1KL(retainfixedfixturecoefficient, notoutcometuned)','perforward versusonceperstep detacheddecoderprojection explicitfactor'],'canonical_execution':'serial oneprotein; identicalnative/identity/patch andresidueweighted accumulation forbothobjectives; FP32SAE/bf16backbone/TF32off','prerequisites':['same-layoutidentity andrepeatability','frozenbackbonegradsnone/hashfixed','gradientfiniteness','mask/reduction/scoringalignment','exactstop/resume/model/Adam/RNG/dataorder','explicitdecoderprojectionfactor'],'existing_bounded_evidence':{'same_layout_repeatability_zero':True,'eight_vs4restore4_exact':True,'batch_layout_discrepancy_without_padding':True},'heldout':'prespecify benign development-only training/assessment clusterdisjoint panel; not tuneon reused256validation or reserved368','statistics':'pairedproteinclusterbootstrap conditionalonmodels; reportseedvariation separately','resource_limit':'Future firstpilot<=8optimizersteps/two benignreferences; any substantialbudget requires new explicitauthorization','stop_conditions':['identity/supportfailure','nonfinitegradients','backbonechange','recoverymismatch','resourcecap'],'Gate_Z':'PARTIAL','no_training_launched':True})
    atomic_json(OUT/'observational_benchmark/annotation_contract.json',{'status':'PARTIAL_PREPARED','schema':{'VERIFIED_POSITIVE':'explicitconceptpresent withsource/revision/evidence','VERIFIED_NEGATIVE':'explicitvalidatedabsence withinreliableassay/annotationcoverage; notmissingxref','UNKNOWN':'recordexists butconceptstatusundetermined','MISSING':'noannotationrecord available','AMBIGUOUS':'conflicting/equivocal evidence, excludesbinaryassociation'},'localization_required':['sourcecoordinateconvention/start/end/evidence/revision','explicitsequenceversion/accession','verifiedresidue-to-tokenmap: CLM2leadingpositions, residues then2trailingpositions','alignmentverification forinsertions/truncation; neverexpandsequencefamily labeltoresidues'],'statistical_contract':['methoddevelopment/featureselection/assessment clusterdisjoint','selection-onlyfeature/concept/threshold','BHacrossallprespecifiedestimabletests','minimum10verifiedpositives and10verifiednegatives','unknown/missing/ambiguous excluded explicitly','wholeprotein/cluster uncertainty, supportcounts retained'],'current_data':'Existing familycrossrefs supplypositives butnovettedexplicitnegative/localitycatalog. Internalpanels reusedfromhistoricalselection; notexternalconfirmation. No newassociation results','controls':'matchednative/PCA/randomobservational baselines trainfittedonly, identicalannotationcontracts andmasking','Gate_AA':'PARTIAL','causal_promotion':'BLOCKED'})
    pd.DataFrame([{'annotation_state':s,'binary_label':v,'included':s in ['VERIFIED_POSITIVE','VERIFIED_NEGATIVE']} for s,v in [('VERIFIED_POSITIVE',1),('VERIFIED_NEGATIVE',0),('UNKNOWN',np.nan),('MISSING',np.nan),('AMBIGUOUS',np.nan)]]).to_csv(SUMMARY/'annotation_states.csv',index=False)
    print('Common-support controls, native sensitivity CIs, methodology and annotationcontracts completed; no training')
if __name__=='__main__':main()
