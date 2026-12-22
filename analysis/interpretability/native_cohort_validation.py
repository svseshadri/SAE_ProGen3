"""Observational activation localization on the existing, selected causal cohort."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis.statistics.grouped_validation import grouped_bootstrap, leave_one_group_out
from topk_sae.models.train_topk_sae import TopKSAE


def run(output='results/20261209', device='cpu', n_bootstrap=1000, seed=42):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    ckpt_path=Path('results/topk_sae_layer6_d4096_k32_run1/best.pt')
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    sae=TopKSAE(**ckpt['config']).to(device).eval();sae.load_state_dict(ckpt['model_state_dict'])
    mean,std=(ckpt[x].to(device) for x in ['input_mean','input_std'])
    raw=torch.load('data/embeddings/s1a70_test_layer6_raw.pt',map_location='cpu',mmap=True,weights_only=False)
    frame=pd.read_csv('data/processed/s1a70/s1a70_test.csv')
    causal=pd.read_csv('results/causal_feature_dose_response.csv')
    ids=sorted(causal.loc[causal.feature_id==3256,'sequence_id'].unique())
    annotations=pd.read_csv('results/ps00134_position_annotations.csv')
    offsets=np.r_[0,np.cumsum(raw['lengths'].numpy())]
    seq_rows=[];token_rows=[];all_values=[];residue_values=[]
    with torch.inference_mode():
        for sid in ids:
            row=frame.iloc[sid];a,b=offsets[sid:sid+2];x=raw['activations'][a:b].float().to(device)
            z=sae((x-mean)/std)['z'][:,3256].cpu().numpy();all_values.extend(z)
            residues=z[2:2+len(row.sequence)];residue_values.extend(residues)
            ann=annotations.loc[annotations.sequence_id==sid]
            motif=np.zeros(len(residues),dtype=bool)
            for _,r in ann.iterrows():
                p=int(r.residue_position_1_based)-1
                if row.sequence[p]!=r.residue_identity: raise ValueError('Annotation residue mismatch')
                motif[p]=True
            if bool(row.has_ps00134)!=bool(motif.any()): raise ValueError('Recovered annotation mismatch')
            seq_rows.append({'sequence_id':sid,'cluster_id':row.cluster_id,'has_ps00134':bool(row.has_ps00134),
                'n_residues':len(residues),'n_motif_residues':int(motif.sum()),'mean_activation':float(residues.mean()),
                'motif_mean_activation':float(residues[motif].mean()) if motif.any() else np.nan,
                'nonmotif_mean_activation':float(residues[~motif].mean()),
                'motif_minus_nonmotif':float(residues[motif].mean()-residues[~motif].mean()) if motif.any() else np.nan,
                'active_fraction':float((residues>0).mean())})
            token_rows.extend({'sequence_id':sid,'residue_position_1based':i+1,'activation':float(v),'ps00134_pattern_position':bool(motif[i])}
                              for i,v in enumerate(residues))
    df=pd.DataFrame(seq_rows);df.to_csv(out/'native_3256_cohort_sequences.csv',index=False)
    pd.DataFrame(token_rows).to_csv(out/'native_3256_cohort_residues.csv',index=False)
    stats=[]
    for scope,vals in [('all_CLM_tokens_legacy_scope',all_values),('residues_only',residue_values)]:
        vals=np.array(vals)
        stats.append({'scope':scope,'n_tokens':len(vals),'n_sequences':len(ids),'mean':vals.mean(),'sd':vals.std(),
            'fraction_zero':(vals==0).mean(),'min':vals.min(),'q25':np.quantile(vals,.25),'q50':np.quantile(vals,.5),
            'q75':np.quantile(vals,.75),'q95':np.quantile(vals,.95),'max':vals.max()})
    pd.DataFrame(stats).to_csv(out/'native_3256_scope_comparison.csv',index=False)
    pos=df.loc[df.has_ps00134].copy()
    summaries=[];draws=[]
    for group in ['sequence_id','cluster_id']:
        vals,ci=grouped_bootstrap(pos,group,lambda f:f.motif_minus_nonmotif.mean(),n_bootstrap,seed)
        summaries.append({'resampling_unit':group,'n_sequences':len(pos),'n_groups':pos[group].nunique(),
            'mean_paired_activation_difference':pos.motif_minus_nonmotif.mean(),'ci_low':ci[0],'ci_high':ci[1],
            'n_bootstrap':n_bootstrap,'seed':seed,'interpretation':'observational selected cohort; no signed output/causal claim'})
        draws.extend({'resampling_unit':group,'iteration':i,'mean_difference':v} for i,v in enumerate(vals))
    pd.DataFrame(summaries).to_csv(out/'native_3256_localization_summary.csv',index=False)
    pd.DataFrame(draws).to_csv(out/'native_3256_localization_bootstrap.csv',index=False)
    leave_one_group_out(pos,'cluster_id',lambda f:f.motif_minus_nonmotif.mean()).to_csv(out/'native_3256_leave_cluster_out.csv',index=False)
    (out/'native_3256_metadata.json').write_text(json.dumps({'seed':seed,'n_bootstrap':n_bootstrap,'device':device,
        'checkpoint':str(ckpt_path),'inputs':['data/embeddings/s1a70_test_layer6_raw.pt','data/processed/s1a70/s1a70_test.csv',
        'results/causal_feature_dose_response.csv','results/ps00134_position_annotations.csv'],
        'index_semantics':'native activation at input residue position p+1; no predicted-output localization implied',
        'limitation':'exact historical selected cohort; cached fp16 states may differ from live backbone states; no independent confirmation'},indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='results/20261209');p.add_argument('--device',default='cpu')
    p.add_argument('--n-bootstrap',type=int,default=1000);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();run(args.output,args.device,args.n_bootstrap,args.seed)
