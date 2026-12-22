"""Supplemental all-source inventory and precise benign support/shortfalls."""
from pathlib import Path
import hashlib,json
import pandas as pd
OUT=Path('results/20261210/sprint4/data')

def main():
    rows=[]
    for pattern in ['data/fasta/*','data/mmseqs/*/*.tsv','data/mmseqs/*/*.fasta','data/raw/*.csv','data/processed/*.csv','data/processed/s1a70/*.csv','data/processed/s1a70/*.txt','data/embeddings_memmap/layer6/*.json','data/utils/*.py','data/generate_L6_embeddings.ipynb']:
        for path in Path('.').glob(pattern):
            record={'path':str(path),'bytes':path.stat().st_size,'format':path.suffix,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            if path.suffix=='.fasta':
                lines=path.read_text().splitlines();record.update(n_sequences=sum(line.startswith('>') for line in lines),n_residues=sum(len(line) for line in lines if not line.startswith('>')))
            elif path.suffix=='.csv':
                frame=pd.read_csv(path);record['n_rows']=len(frame)
                if 'sequence' in frame:record.update(n_sequences=len(frame),n_residues=int(frame.sequence.str.len().sum()))
            elif path.suffix=='.tsv':
                frame=pd.read_csv(path,sep='\t',header=None);record.update(n_rows=len(frame),n_clusters=int(frame[0].nunique()))
            rows.append(record)
    pd.DataFrame(rows).drop_duplicates('path').to_csv(OUT/'all_source_resource_inventory.csv',index=False)
    decisions=pd.read_csv(OUT/'eligibility_decisions.csv');exclusions=decisions.loc[~decisions.eligible]
    exclusions.assign(reason=exclusions.eligibility_reasons.str.split(';')).explode('reason').groupby(['source_split','reason']).size().rename('n_sequences').reset_index().to_csv(OUT/'exclusion_reason_support.csv',index=False)
    train=pd.read_csv(OUT/'train_cohort.csv');summary=json.loads((OUT/'data_manifest.json').read_text())
    summary={'eligible_train_sequences':len(train),'distinct_exact_train_sequences':train.sequence.nunique(),'recorded_training_clusters':train.cluster_id.nunique(),
        'indexed_training_tokens':int(train.valid_token_count.sum()),'preferred_5M_token_shortfall':max(0,5000000-int(train.valid_token_count.sum())),
        'preferred_20000_protein_shortfall':max(0,20000-len(train)),
        'development_proteins':summary['partitions']['development']['n_sequences'],'validation_proteins':summary['partitions']['validation']['n_sequences'],'reserved_final_proteins':summary['partitions']['final']['n_sequences'],
        'independent_external_confirmation':'NOT AVAILABLE; new acquisition required before production SAE confirmation',
        'additional_sequences_acquired':0,'additional_activations_extracted':0,
        'decision':'Support a bounded cellular-maintenance expanded screening experiment, not claimed broad proteome coverage or preferred-scale corpus. Expansion targets are planning goals; no eligibility relaxation.',
        'clustering':'Historical recorded ~70% identity clusters, positive/background originally clustered separately; remote/domain homology not ruled out. All logical partitions respect original split and cluster boundaries.'}
    (OUT/'dataset_support_and_shortfall.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
