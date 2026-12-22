"""Prospective benign observational benchmark roles and missing-label-safe helpers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from topk_sae.sweeps.study_state import atomic_json
ROOT=Path('results/20261213/sprint6a/observational_benchmark');DATA=Path('results/20261210/sprint4/data')


def explicit_labels(positive,negative):
    """Only independent explicit negative evidence is negative; missing stays NaN."""
    a=np.asarray(positive,dtype=bool);b=np.asarray(negative,dtype=bool)
    if a.shape!=b.shape or (a&b).any():raise ValueError('Conflicting/unaligned annotation evidence')
    out=np.full(a.shape,np.nan);out[a]=1.;out[b]=0.;return out


def verify_role_separation(frames):
    names=list(frames)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            for key in ['accession','cluster_id']:
                if set(frames[a][key])&set(frames[b][key]):raise ValueError(f'Overlapping {key}: {a}/{b}')


def bh_preserving_missing(values):
    p=np.asarray(values,dtype=float);valid=np.isfinite(p);out=np.full(p.shape,np.nan)
    if ((p[valid]<0)|(p[valid]>1)).any():raise ValueError('Invalid pvalues')
    if valid.any():out[valid]=multipletests(p[valid],method='fdr_bh')[1]
    return out


def main():
    development=pd.read_csv(DATA/'development_cohort.csv');method=pd.read_csv(DATA/'budget_development_cohort.csv');selection=development[~development.cluster_id.isin(method.cluster_id)].copy();evaluation=pd.read_csv(DATA/'validation_cohort.csv')
    roles={'methodology_development':method,'feature_concept_selection':selection,'observational_evaluation_internal':evaluation};verify_role_separation(roles)
    rows=[];support=[]
    for role,f in roles.items():
        assert f.cluster_id.nunique()==len(f) and f.annotation_provenance.notna().all()
        for _,r in f.iterrows():rows.append({'role':role,'accession':r.accession,'cluster_id':r.cluster_id,'family':r.family,'functional_groups':r.functional_groups,'annotation_provenance':r.annotation_provenance,'positive_interpro_ids':r.positive_interpro_ids,'source_sequence_id':r.source_sequence_id,'source_split':r.source_split})
        for family,g in f.groupby('family'):support.append({'role':role,'family':family,'n_sequences':len(g),'n_clusters':g.cluster_id.nunique()})
    pd.DataFrame(rows).to_csv(ROOT/'data_roles.csv',index=False);pd.DataFrame(support).to_csv(ROOT/'annotation_support.csv',index=False)
    atomic_json(ROOT/'benchmark_protocol.json',{'status':'PREPARED_PARTIAL','roles':{k:len(v) for k,v in roles.items()},'role_independence':'accession/recordedcluster disjoint amongroles; originaldevelopment/validation influencedSAEselection, so observational-evaluationinternal is NOTindependentconfirmation',
      'provenance':'FrozenreviewedUniProt/InterProfamilycrossrefs plus documented EBIcatalog snapshot; no newannotation scan, familyhierarchies overlap; assignedprimaryfamily alone doesnotproveabsenceofanotherfamily',
      'concepts':'Prespecify benignmetabolic/maintenancefamily panel using selection support>=10positives and>=10independentlyverifiednegatives. Missing/crossrefabsence staysunknown; currentinputs havepositives but no vettedexplicitnegative catalog, so featureassociation experiment isBLOCKED untilnegativecontract established.',
      'support_metrics':'Residueprevalence,sequenceprevalence,conditionalpositive magnitude,counts/quantiles,between-sample stability with whole-sequence/recordedcluster bootstrap; existingfulltrainingcounts canbe reused as descriptive support, not concept evidence',
      'association_metrics':'Selection-only feature/concept selection andthresholdcalibration; heldoutAUROC/AUPRC,prevalencebaseline,precision/recall atlockedthreshold,effectsize/wholeclusterCI; BH across allpreplannedestimable feature×concepttests, missing/degenerate hypotheses explicit. Unknownannotations excluded, notnegative.',
      'localization':'NOTRUN; require independentverifiedresidueannotations; sequencefamilylabels cannot be expanded intoresiduelabels. Nohistoricalprotease-specific motif reuse asnewtarget.',
      'correspondence':'CONDITIONAL afterfreshseedruns: sameconfiguration acrossseeds, chunkeddecodernearestcandidates plus activationcorrelation onsharedbenignanchors, mutualmatches/unmatchedfeatures, nullpermutation andholdoutstability; geometry,activity,conceptassociation reportedseparately. IDs never assumedmatched, no absorption/splitting/polysemanticity claims fromsimilarity alone.',
      'baselines':'Native384dimensions plus train-onlynormalizedPCA andseededrandomprojections withmatchedfeature/evaluationbudgets; identicalcohorts/masks/transforms. Historical39reference baselines use differenttraincohort/normalization andcannot be copied asnewmatchedresults. Learnedtransforms/probes fittedtraining/selectiononly.',
      'external_confirmation':'NOTRUN; acquire newreviewedbenignproteins withpositiveandexplicitnegative/positionannotationcontracts,standardAAandeligibility, jointlycluster againstallhistoricalpartitions andfreeze hashes before outcomes. Prepareacquisition plan only; do notacquire/extractlargecorpusnow.',
      'reserved368':'Not consumed for exploratoryannotationtuning oroutcomeevaluation; only metadata manifests used earlier forpartitioncontracts. No reserved outcomes accessed.',
      'source_literature':['https://www.nature.com/articles/s41592-025-02836-7','https://arxiv.org/abs/2405.12241'],'literature_scope':'ProteinSAE conceptmapping andlanguage-model end-to-endKL motivate separate benchmark/behavior objectives; publishedothermodels do not establish success inProGen3.',
      'statuses':{'data_roles_and_positive_provenance':'VALIDATED','synthetic_missing_label_FDR_helpers':'VALIDATED_BY_TESTS','explicit_negative_and_localization_contract':'NOT_READY','new_observational_concept_evidence':'NOTRUN','independent_observational_confirmation':'NOTRUN','causal_validation':'BLOCKED'},'Gate_AA':'PARTIAL'})
    pd.DataFrame([{'example':'knownpositive','label':explicit_labels([True],[False])[0]},{'example':'explicitnegative','label':explicit_labels([False],[True])[0]},{'example':'unknown','label':explicit_labels([False],[False])[0]}]).to_csv(ROOT/'synthetic_label_validation.csv',index=False)
    print({k:len(v) for k,v in roles.items()},'AA PARTIAL; no featureassociation or external data collection launched')
if __name__=='__main__':main()
