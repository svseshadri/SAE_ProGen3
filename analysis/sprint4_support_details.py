"""All eligible source support, including held-out sequences not selected for evaluation."""
from pathlib import Path
import json
import pandas as pd
OUT=Path('results/20261210/sprint4/data')
def main():
    decisions=pd.read_csv(OUT/'eligibility_decisions.csv');pieces=[];summaries=[]
    for split in ['train','val','test']:
        frame=pd.read_csv(f'data/processed/s1a70/s1a70_{split}.csv');frame['source_sequence_id']=range(len(frame));frame['source_split']=split
        eligible=decisions.loc[decisions.source_split.eq(split)&decisions.eligible,'source_sequence_id']
        selected=frame.loc[frame.source_sequence_id.isin(eligible)].copy();pieces.append(selected)
        summaries.append({'source_split':split,'eligible_sequences':len(selected),'eligible_clusters':selected.cluster_id.nunique(),'eligible_residues':int(selected.sequence.str.len().sum()),'eligible_activation_tokens':int(selected.sequence.str.len().sum()+4*len(selected))})
    pd.concat(pieces).to_csv(OUT/'eligible_source_pool.csv',index=False);pd.DataFrame(summaries).to_csv(OUT/'available_eligible_source_support.csv',index=False)
    plan={'status':'PROPOSED; no sequences acquired','reason':'Preferred5M training-token target lacks3,618,250 tokens; independent external final confirmation unavailable.',
        'candidate_sources':['reviewed UniProtKB/Swiss-Prot with positive primary-function annotations','InterPro/Pfam family membership for corroboration','benign structural reference annotations where available'],
        'criteria':['positive reviewed functional evidence, not missing-label negatives','audit functional/annotation exclusions','widen supported family/taxon/length coverage deliberately','joint homology checks against all existing train/development/validation/final data before selection','freeze external final cohort before outcomes'],
        'current_scope':'The existing bounded178-family corpus supports initial expanded screening; it does not meet preferred broad-corpus scale or external-confirmation criteria.',
        'structural_annotation_status':'NOT AVAILABLE in retained source columns; no absence-of-structure inference',
        'new_extraction':'Only for newly eligible sequences with no validated existing layer6 cache; resumable independently validated shards would be required then. No such extraction is currently necessary.'}
    (OUT/'data_expansion_plan.json').write_text(json.dumps(plan,indent=2))
if __name__=='__main__':main()
