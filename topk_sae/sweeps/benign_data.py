"""Freeze benign-only cached activation partitions without loading final outcomes."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.corrected_fidelity_benchmark import REFERENCE_PATTERN


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def housekeeping_representatives(frame, seed=42):
    eligible=frame.loc[frame.class_label.eq(0) & frame.entry_name.str.match(REFERENCE_PATTERN,na=False)].copy()
    if eligible.cluster_id.isna().any():raise ValueError('Missing homology clusters')
    eligible['source_sequence_id']=eligible.index
    rng=np.random.default_rng(seed)
    rows=[g.iloc[int(rng.integers(len(g)))] for _,g in eligible.groupby('cluster_id',sort=True)]
    return pd.DataFrame(rows)


def prepare(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    if (directory/'data_manifest.json').exists():raise FileExistsError('Frozen data already exist')
    frames={s:pd.read_csv(f'data/processed/s1a70/s1a70_{s}.csv') for s in ['train','val','test']}
    train=housekeeping_representatives(frames['train'])
    heldout=housekeeping_representatives(frames['val']).sample(frac=1,random_state=42)
    if len(heldout)<32:raise ValueError(f'Only {len(heldout)} eligible validation clusters; need 16 development + 16 reserved final')
    dev=heldout.iloc[:16].copy(); final=heldout.iloc[16:32].copy()
    validation=pd.read_csv('results/20261209/sprint2/benchmark/reference_cohort.csv').rename(columns={'sequence_id':'source_sequence_id'})
    for frame in [train,dev,final,validation]:
        if not frame.class_label.eq(0).all() or not frame.entry_name.str.match(REFERENCE_PATTERN).all():
            raise ValueError('Non-housekeeping or protease-associated row in candidate data')
    partitions={'train':('train',train),'development':('val',dev),'validation':('test',validation),'final':('val',final)}
    seen={};manifest={'seed':42,'hidden_tuple_index':6,'input_dimension':384,
        'benign_rule':REFERENCE_PATTERN+' and class_label=0; positive housekeeping family-name proxy, not missing-annotation negativity',
        'training_token_scope':'all nonpadding CLM tokens: BOS,term1,residues,term2,EOS; validation L0 and scores use residue tokens only',
        'normalization':'exact mean/std of selected benign TRAIN activation tokens only; variance floor 1e-6',
        'final_scope':'reserved for new screening candidates; original SAE used this original validation partition for early stopping, so external independent confirmation remains BLOCKED',
        'partitions':{}}
    for name,(source,frame) in partitions.items():
        frame=frame.copy();frame['source_split']=source
        for other,previous in seen.items():
            if set(frame.accession)&set(previous.accession) or set(frame.cluster_id)&set(previous.cluster_id) or set(frame.sequence)&set(previous.sequence):
                raise ValueError(f'Partition overlap: {name} vs {other}')
        seen[name]=frame
        frame.to_csv(directory/f'{name}_cohort.csv',index=False)
        manifest['partitions'][name]={'source_split':source,'n_sequences':len(frame),'n_clusters':frame.cluster_id.nunique(),
            'cohort_sha256':sha256(directory/f'{name}_cohort.csv'),'n_residue_tokens':int(frame.sequence.str.len().sum()),
            'n_clm_tokens':int(frame.sequence.str.len().sum()+4*len(frame))}
        # Never load final cache rows for screening or preflight.
        if name=='final':continue
        raw=torch.load(f'data/embeddings/s1a70_{source}_layer6_raw.pt',map_location='cpu',mmap=True,weights_only=False)
        if raw['hidden_index']!=6 or raw['model_name']!='Profluent-Bio/progen3-112m':raise ValueError('Cache provenance mismatch')
        offsets=np.r_[0,np.cumsum(raw['lengths'].numpy())]; pieces=[]
        for _,row in frame.iterrows():
            sid=int(row.source_sequence_id);a,b=offsets[sid:sid+2]
            if b-a!=len(row.sequence)+4 or not torch.all(raw['sequence_ids'][a:b]==sid) or not torch.equal(raw['token_positions'][a:b],torch.arange(b-a)):
                raise ValueError('Cache mapping mismatch')
            pieces.append(raw['activations'][a:b].numpy())
        tokens=np.concatenate(pieces)
        if not np.isfinite(tokens).all():raise ValueError('Nonfinite cached states')
        np.save(directory/f'{name}_activations.npy',tokens)
        manifest['partitions'][name]['activation_sha256']=sha256(directory/f'{name}_activations.npy')
        if name=='train':
            x=tokens.astype(np.float64);mean=x.mean(0);std=np.sqrt(np.maximum(x.var(0),1e-6))
            torch.save({'input_mean':torch.tensor(mean,dtype=torch.float32),'input_std':torch.tensor(std,dtype=torch.float32),
                        'fit_partition':'train','n_tokens':len(tokens)},directory/'normalization.pt')
    manifest['normalization_sha256']=sha256(directory/'normalization.pt')
    manifest['partition_overlap_check']='zero accession, exact sequence and recorded homology-cluster intersections across all four partitions'
    (directory/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',required=True)
    prepare(p.parse_args().directory)
