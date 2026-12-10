"""Inventory, positive functional screening and zero-copy cached benign corpus."""
from pathlib import Path
import hashlib,json,re,time
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.benign_data import housekeeping_representatives
from scripts.corrected_fidelity_benchmark import REFERENCE_PATTERN
from topk_sae.dataset.indexed_cache import IndexedActivationCache

OUT=Path('results/20261210/sprint4/data');OUT.mkdir(parents=True,exist_ok=True)
ROOT=Path('.').resolve()
# Positive primary-metabolism / routine cellular-maintenance family evidence.
POSITIVE={
'central_metabolism':r'triosephosphate isomerase|phosphoglycerate mutase|phosphoglycerate kinase|malate dehydrogenase|enolase|glucose-6-phosphate isomerase|ribose.?5.?phosphate isomerase|deoxyribose.phosphate aldolase|fructose.bisphosphate aldolase|transaldolase|transketolase|ribulose.phosphate|phosphoglucomutase|phosphoglucose isomerase|pyruvate kinase|citrate synthase|aconitase|fumarate hydratase',
'amino_acid_metabolism':r'histidine biosynth|shikimate|acetylglutamate kinase|glutamate/acetylglutamate kinase|dihydrodipicolinate|hydroxy.tetrahydrodipicolinate|diaminopimelate epimerase|aspartate carbamoyltransferase|aspartate/ornithine carbamoyltransferase|homoserine|tryptophan synthase|anthranilate|chorismate|phosphoribosylanthranilate|serine hydroxymethyltransferase|phosphoserine|threonine synthase|cysteine synthase|cysteine desulfurase|acetolactate|ketol.acid reductoisomerase',
'cofactor_metabolism':r'pantoate|pantothenate kinase|ketopantoate|tetrahydrofolate dehydrogenase|hydroxyethylthiazole kinase|thiazole synthase|thiamine.phosphate|thiamin.*biosynth|porphobilinogen deaminase|ubiquinone biosynthesis|queuosine biosynthesis|nad\(\+\) synthetase|nad kinase|pyridoxal phosphate.*biosynthesis|adenosylcobinamide|riboflavin synthase|riboflavin biosynthesis|lumazine synthase|biotin synthase|dethiobiotin|lipoate synthase|molybdopterin biosynthesis|pyridoxine.*synth|uroporphyrinogen|hydroxymethylbilane|coproporphyrinogen',
'nucleotide_metabolism':r'thymidylate synthase|uridylate kinase|orotidine.*phosphate decarboxylase|adenylate kinase|ump.cmp kinase|nucleoside diphosphate kinase|purine nucleoside phosphorylase|phosphoribosyl.*(synthetase|isomerase|carboxylase)|guanylate kinase|cytidylate kinase|deoxycytidylate deaminase|uridine phosphorylase|uracil phosphoribosyltransferase|adenine phosphoribosyltransferase',
'cellular_translation':r'ribosomal protein|ribosomal rna adenine dimethylase|pseudouridine synthase|trna.*(methyltransferase|sulfurtransferase|thiouridylase)|methionyl.trna formyltransferase|translation initiation factor|translation elongation factor|trna dimethylallyltransferase',
'genome_maintenance':r'formamidopyrimidine.dna glycosylase|uracil.dna glycosylase|ribonuclease hii|ribonuclease ph,|ribonuclease iii|ribonuclease ph$|dna repair protein reca|dna repair protein recn|dna repair protein rad',
'core_lipid_metabolism':r'acetyl.coa carboxylase.*(alpha|beta)|phosphatidylserine decarboxylase|enoyl.acyl.carrier.protein reductase|malonyl.coa.acyl carrier protein transacylase|acyl carrier protein$|glycerol.3.phosphate dehydrogenase',
'cellular_redox':r'superoxide dismutase|thioredoxin$|thioredoxin reductase|glutaredoxin|peroxiredoxin|catalase|glutathione reductase',
}
DENY=r'toxin|toxicity|virulence|venom|cytolysin|haemolysin|hemolysin|effector|enterotoxin|neurotoxin|protease|peptidase|proteinase|pathogen|bacteriocin|antibiotic|resistance|siderophore|polyketide|non.ribosomal peptide|erm\b|allergen'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def safe_bool(series):return series.fillna(False).astype(str).str.lower().eq('true')

def eligibility(frame,catalog,allowed):
    decisions=[]
    lookup=catalog.set_index('ENTRY_AC').to_dict('index')
    for _,row in frame.iterrows():
        ids=[i for i in str(row.interpro_ids).split(';') if i.startswith('IPR')]
        names=[lookup[i]['ENTRY_NAME'] for i in ids if i in lookup]
        matches=[i for i in ids if i in allowed]
        reasons=[]
        if row.class_label!=0:reasons.append('historical_protease_associated_class')
        if str(row.reviewed).lower()!='true':reasons.append('not_reviewed')
        if not isinstance(row.sequence,str) or not set(row.sequence)<=set('ACDEFGHIKLMNPQRSTVWY'):reasons.append('invalid_sequence')
        if not matches:reasons.append('no_positive_approved_functional_family')
        if re.search(DENY,';'.join(names),re.I):reasons.append('excluded_annotation_function')
        if any(i in ids for i in ['IPR001314']) or any(safe_bool(pd.Series([row[k]])).iloc[0] for k in ['has_ps00134','has_ps00135']):reasons.append('recorded_protease_annotation')
        if pd.isna(row.cluster_id):reasons.append('missing_cluster')
        decisions.append({'eligible':not reasons,'eligibility_reasons':';'.join(reasons) if reasons else 'positive_reviewed_functional_family',
            'positive_interpro_ids':';'.join(matches),'family':matches[0] if matches else '',
            'functional_groups':';'.join(sorted({allowed[i]['functional_group'] for i in matches})),
            'annotation_provenance':'stored reviewed UniProt InterPro crossrefs + frozen EBI entry.list Family names; not new per-sequence annotation scan'})
    return pd.concat([frame.reset_index(drop=True),pd.DataFrame(decisions)],axis=1)

def main():
    if (OUT/'data_manifest.json').exists():raise FileExistsError('Expanded corpus already frozen')
    catalog=pd.read_csv('results/20261210/sprint4/interpro_entry_list.tsv',sep='\t');allowed={}
    for _,entry in catalog.loc[catalog.ENTRY_TYPE.eq('Family')].iterrows():
        for group,pattern in POSITIVE.items():
            if re.search(pattern,entry.ENTRY_NAME,re.I) and not re.search(DENY,entry.ENTRY_NAME,re.I):
                allowed[entry.ENTRY_AC]={'name':entry.ENTRY_NAME,'functional_group':group};break
    pd.DataFrame([{'interpro_id':i,**v} for i,v in allowed.items()]).to_csv(OUT/'approved_functional_families.csv',index=False)
    policy={'version':'20261210-v1','positive_rules':POSITIVE,'excluded_annotation_regex':DENY,'requires_reviewed':True,'requires_positive_InterPro_Family':True,
        'scope':'Conservative annotated primary-metabolism/cellular-maintenance reference corpus. Positive family annotation is evidence, not experimental proof of every function or universal biosafety certification.',
        'not_eligibility':'class0, absent S1A annotation, missing annotation, or sequence deduplication alone do not establish eligibility',
        'annotation_source':'https://ftp.ebi.ac.uk/pub/databases/interpro/current_release/entry.list','catalog_sha256':sha('results/20261210/sprint4/interpro_entry_list.tsv'),
        'catalog_limit':'current names map historical stored membership IDs; no claim of newly recomputed sequence memberships; unresolved IDs cannot supply positive evidence'}
    (OUT/'eligibility_policy.json').write_text(json.dumps(policy,indent=2))
    inventories=[];caches=[];audit=[];all_rows=[];filtering=[];cohorts={}
    for split in ['train','val','test']:
        csv=Path(f'data/processed/s1a70/s1a70_{split}.csv');frame=pd.read_csv(csv);frame['source_sequence_id']=np.arange(len(frame));frame['source_split']=split
        raw_path=Path(f'data/embeddings/s1a70_{split}_layer6_raw.pt');raw=torch.load(raw_path,map_location='cpu',mmap=True,weights_only=False)
        lengths=raw['lengths'].numpy().astype(np.int64);offsets=np.r_[0,np.cumsum(lengths)]
        if raw['hidden_index']!=6 or raw['model_name']!='Profluent-Bio/progen3-112m' or raw['activations'].shape!=(int(offsets[-1]),384):raise ValueError('Cache provenance mismatch')
        if not np.array_equal(lengths,frame.sequence.str.len().to_numpy()+4):raise ValueError('Sequence lengths fail cache mapping')
        meta=Path(f'data/embeddings_memmap/layer6/s1a70_{split}_acts.meta.json');binary=Path(f'data/embeddings_memmap/layer6/s1a70_{split}_acts.f16.bin');spec=json.loads(meta.read_text())
        if spec['hidden_index']!=6 or spec['model_name']!=raw['model_name'] or list(raw['activations'].shape)!=spec['shape']:raise ValueError('Memmap metadata mismatch')
        mm=np.memmap(binary,mode='r',dtype=np.float16,shape=tuple(spec['shape']))
        if binary.stat().st_size!=mm.size*2:raise ValueError('Memmap size mismatch')
        # Every sequence ID and token position validated, plus each raw/memmap sequence boundary.
        for sid,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])):
            if not torch.all(raw['sequence_ids'][a:b]==sid) or not torch.equal(raw['token_positions'][a:b],torch.arange(b-a)):raise ValueError('ID/position alignment')
            if not np.array_equal(mm[[a,b-1]],raw['activations'][[a,b-1]].numpy()):raise ValueError('Raw/memmap boundary mismatch')
        rng=np.random.default_rng(42);sample=rng.integers(len(mm),size=4096)
        if not np.array_equal(mm[sample],raw['activations'][sample].numpy()):raise ValueError('Memmap random row mismatch')
        inventories.append({'partition':split,'path':str(csv),'format':'CSV','bytes':csv.stat().st_size,'sha256':sha(csv),'sequences':len(frame),'background_sequences':int(frame.class_label.eq(0).sum()),'s1a_sequences':int(frame.class_label.eq(1).sum()),'residues':int(frame.sequence.str.len().sum()),'activation_tokens':int(offsets[-1]),'clusters':int(frame.cluster_id.nunique())})
        for path,fmt in [(raw_path,'torch mmap'),(binary,'raw float16 memmap')]:
            caches.append({'partition':split,'path':str(path),'format':fmt,'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns,'shape':str(spec['shape']),'dtype':'float16','hidden_tuple_index':6,'model_name':raw['model_name'],'model_revision':'not embedded in historical cache; pinned live revision comparison required','sequence_count':len(frame),'activation_tokens':int(offsets[-1]),'integrity':'all IDs/positions/lengths + boundary comparisons +4096 random raw/memmap rows pass','metadata_sha256':sha(meta)})
        stages=[('all source split',frame,'historical split boundaries'),('background class',frame.loc[frame.class_label.eq(0)],'class restriction alone not benign'),('historical housekeeping whitelist',frame.loc[frame.class_label.eq(0)&frame.entry_name.str.match(REFERENCE_PATTERN,na=False)],'narrow entry-name proxy'),('one per eligible cluster',housekeeping_representatives(frame),'seeded one representative per cluster')]
        previous=None
        for label,sub,rationale in stages:
            tokens=int(sub.sequence.str.len().sum()+4*len(sub));residues=int(sub.sequence.str.len().sum())
            filtering.append({'source_split':split,'step':label,'input_sequences':len(frame) if previous is None else previous[0],'excluded_sequences':0 if previous is None else previous[0]-len(sub),'remaining_sequences':len(sub),'retained_residues':residues,'retained_activation_tokens':tokens,'input_residues':int(frame.sequence.str.len().sum()) if previous is None else previous[1],'input_activation_tokens':int(offsets[-1]) if previous is None else previous[2],'rationale':rationale})
            previous=(len(sub),residues,tokens)
        # Original pilot did not independently filter annotation completeness or caches before representative selection.
        eligible=eligibility(frame,catalog,allowed);eligible['embedding_path']=str(binary.resolve());eligible['metadata_path']=str(meta.resolve());eligible['embedding_offset']=offsets[:-1];eligible['valid_token_count']=lengths;eligible['residue_count']=lengths-4;eligible['special_token_positions']='0,1,length-2,length-1'
        audit.append(eligible[['source_split','source_sequence_id','accession','eligible','eligibility_reasons','positive_interpro_ids']]);cohorts[split]=eligible.loc[eligible.eligible].copy();all_rows.append(eligible)
    pd.DataFrame(inventories).to_csv(OUT/'existing_dataset_inventory.csv',index=False);pd.DataFrame(caches).to_csv(OUT/'existing_embedding_cache_inventory.csv',index=False)
    pd.DataFrame(filtering).to_csv(OUT/'pilot_dataset_filtering_audit.csv',index=False)
    pd.concat(audit).to_csv(OUT/'eligibility_decisions.csv',index=False)
    for a in cohorts:
        for b in cohorts:
            if a>=b:continue
            for column in ['accession','sequence','cluster_id']:
                if set(cohorts[a][column])&set(cohorts[b][column]):raise ValueError('Historical overlap '+column)
    # Preserve entire original clusters. No one-per-cluster restriction in training.
    pilot_val=pd.read_csv('topk_sae/sweeps/optuna_20261209/data/validation_cohort.csv')
    pilot_final=pd.read_csv('topk_sae/sweeps/optuna_20261209/data/final_cohort.csv')
    val=cohorts['val'].loc[~cohorts['val'].cluster_id.isin(pilot_final.cluster_id)]
    clusters=np.array(sorted(val.cluster_id.unique()));np.random.default_rng(42).shuffle(clusters)
    n_dev=min(512,len(clusters)//3);dev_clusters=clusters[:n_dev];final_clusters=clusters[n_dev:]
    candidates=cohorts['test'].loc[~cohorts['test'].cluster_id.isin(pilot_val.cluster_id)]
    validation=candidates.groupby('cluster_id',sort=True).head(1).sample(n=min(256,candidates.cluster_id.nunique()),random_state=42)
    dev=val.loc[val.cluster_id.isin(dev_clusters)].groupby('cluster_id',sort=True).head(1)
    final=val.loc[val.cluster_id.isin(final_clusters)].groupby('cluster_id',sort=True).head(1)
    parts={'train':cohorts['train'],'development':dev,'validation':validation,'final':final}
    for a,first in parts.items():
        for b,second in parts.items():
            if a>=b:continue
            for column in ['accession','sequence','cluster_id']:
                if set(first[column])&set(second[column]):raise ValueError('Logical split overlap '+column)
    manifest={'seed':42,'hidden_tuple_index':6,'input_dimension':384,'policy_sha256':sha(OUT/'eligibility_policy.json'),'partitions':{},'normalization':'per-dimension train-only float64 streaming moments, stored float32, var floor1e-6','token_scope':'all CLM tokens, four specials; scoring/L0 residue positions only','partition_limit':'recorded 70% clustering does not exclude remote homologs; original data had historical research use; final is newly reserved for new candidates, NOT untouched external confirmation'}
    for name,part in parts.items():
        part.to_csv(OUT/f'{name}_cohort.csv',index=False);part.to_csv(OUT/f'{name}_index.csv',index=False)
        manifest['partitions'][name]={'n_sequences':len(part),'n_clusters':int(part.cluster_id.nunique()),'residue_tokens':int(part.residue_count.sum()),'activation_tokens':int(part.valid_token_count.sum()),'cohort_sha256':sha(OUT/f'{name}_cohort.csv'),'index_sha256':sha(OUT/f'{name}_index.csv')}
    pd.concat([p.assign(logical_partition=name) for name,p in parts.items()]).to_csv(OUT/'expanded_eligible_sequence_manifest.csv',index=False)
    train=IndexedActivationCache(OUT/'train_index.csv');start=time.perf_counter();n=0;mean=np.zeros(384);m2=np.zeros(384)
    for a in range(0,len(train),65536):
        x=train[a:min(a+65536,len(train))].astype(np.float64)
        if not np.isfinite(x).all():raise ValueError('Nonfinite training cache')
        k=len(x);chunk_mean=x.mean(0);chunk_m2=((x-chunk_mean)**2).sum(0);delta=chunk_mean-mean
        mean+=delta*k/(n+k);m2+=chunk_m2+delta**2*n*k/(n+k);n+=k
    torch.save({'input_mean':torch.tensor(mean,dtype=torch.float32),'input_std':torch.tensor(np.sqrt(np.maximum(m2/n,1e-6)),dtype=torch.float32),'n_tokens':n,'fit_partition':'train','index_sha256':manifest['partitions']['train']['index_sha256']},OUT/'normalization.pt')
    manifest['normalization_sha256']=sha(OUT/'normalization.pt');manifest['normalization_fit_seconds']=time.perf_counter()-start
    manifest['normalization_cache_tokens_per_second']=n/manifest['normalization_fit_seconds'];manifest['cache_reuse']={'sequences':sum(len(p) for name,p in parts.items() if name!='final'),'activation_tokens':sum(int(p.valid_token_count.sum()) for name,p in parts.items() if name!='final'),'reserved_final_cached_tokens_not_used_for_training_or_outcome_evaluation':int(final.valid_token_count.sum()),'newly_extracted_sequences':0,'newly_extracted_activation_tokens':0}
    (OUT/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
    diversity=[]
    for name,part in parts.items():
        counts=part.family.value_counts();cluster=part.cluster_id.value_counts();taxa=part.taxon_id.value_counts()
        diversity.append({'partition':name,'families':len(counts),'functional_groups':len(part.functional_groups.str.split(';').explode().unique()),'taxa':len(taxa),'annotation_completeness':1.,'median_length':float(part.residue_count.median()),'min_length':int(part.residue_count.min()),'max_length':int(part.residue_count.max()),'max_family_fraction':float(counts.max()/len(part)),'max_cluster_fraction':float(cluster.max()/len(part)),'cluster_effective_count':float(len(part)**2/(cluster**2).sum())})
        counts.rename_axis('family').reset_index(name='n').assign(partition=name).to_csv(OUT/f'{name}_family_diversity.csv',index=False)
        cluster.rename_axis('cluster_id').reset_index(name='n').assign(partition=name).to_csv(OUT/f'{name}_cluster_distribution.csv',index=False)
    pd.DataFrame(diversity).to_csv(OUT/'dataset_diversity.csv',index=False)
    (OUT/'cache_reuse_summary.json').write_text(json.dumps(manifest['cache_reuse'],indent=2))
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':main()
