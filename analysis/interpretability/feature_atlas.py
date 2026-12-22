"""Streaming, residue-only observational atlas from existing mapped embeddings.

No backbone inference. Selection is deterministic uniform by sequence, not label.
Metrics are descriptive; cluster separation does not remove candidate-selection bias.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from topk_sae.models.train_topk_sae import TopKSAE
from analysis.fidelity.autoregressive_metrics import clm_residue_mask

CANDIDATES = [1, 727, 1644, 2942, 3256, 3228]


def label_metrics(labels, scores):
    """Unknown labels remain excluded; constant score is explicitly uninformative."""
    y = pd.to_numeric(pd.Series(labels), errors='coerce').to_numpy(dtype=float)
    x = np.asarray(scores, dtype=float)
    known = np.isfinite(y) & np.isfinite(x)
    y, x = y[known], x[known]
    if not np.isin(y, [0,1]).all():
        raise ValueError('Labels must be binary or missing')
    result = {'n_labeled':len(y), 'n_positive':int((y==1).sum()), 'n_negative':int((y==0).sum()),
              'auroc':np.nan, 'auprc':np.nan, 'status':'insufficient_label_support'}
    if len(np.unique(y)) == 2:
        result.update(auroc=float(roc_auc_score(y,x)), auprc=float(average_precision_score(y,x)),
                      status='constant_score' if np.ptp(x)==0 else 'descriptive')
    return result


def safe_spearman(x, y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return float(spearmanr(x,y).statistic)


def cached_residue_activations(raw, sequence_id, aa_length, offsets, sae, mean, std, device, feature_ids=None):
    """Shared cache mapping, residue mask and unchanged SAE normalization/encoding."""
    start, stop = offsets[sequence_id:sequence_id + 2]
    positions = raw['token_positions'][start:stop]
    if stop - start != aa_length + 4 or not torch.equal(positions, torch.arange(stop - start)):
        raise ValueError('Cache token layout differs from forward CLM contract')
    if not torch.all(raw['sequence_ids'][start:stop] == sequence_id):
        raise ValueError('Cache sequence mapping mismatch')
    mask = clm_residue_mask(positions, aa_length)
    x = raw['activations'][start:stop][mask].float().to(device)
    z = sae((x - mean) / std)['z']
    if feature_ids is not None:
        z = z[:, feature_ids]
    values = z.cpu().numpy()
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Invalid native activations')
    return values


def characterize(checkpoint, cache, dataset, output, n_sequences=128, device='cpu', seed=42, feature_ids=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed); torch.set_num_threads(4)
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    sae=TopKSAE(**ckpt['config']).to(device).eval()
    sae.load_state_dict(ckpt['model_state_dict'])
    mean=ckpt['input_mean'].to(device); std=ckpt['input_std'].to(device)
    width=ckpt['config']['d_sae']
    features=np.arange(width) if feature_ids is None else np.array(feature_ids,dtype=int)
    if len(set(features))!=len(features) or np.any(features<0) or np.any(features>=width):
        raise ValueError('Invalid feature identifiers')
    all_rows=[]; seq_rows=[]; position_rows=[]; pair_rows=[]; example_rows=[]; association_rows=[]
    metadata={'seed':seed,'device':device,'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              'configuration':ckpt['config'],'training_metrics':ckpt['metrics'],'python':platform.python_version(),
              'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if device.startswith('cuda') else None,
              'selection':'uniform sequence sampling without replacement, seed 42; no annotation stratification',
              'scope':'observational, exploratory; test split used in historical candidate selection/intervention; not independent confirmation',
              'token_contract':'forward CLM: BOS,1,AA...,2,EOS; retain only token positions [2,AA_length+2)',
              'inputs':[], 'feature_ids':features.tolist()}
    matrices={}; seq_tables={}
    for split in ['train','test']:
        frame=pd.read_csv(str(dataset).format(split=split))
        raw=torch.load(str(cache).format(split=split),map_location='cpu',weights_only=False,mmap=True)
        if len(frame)!=len(raw['lengths']) or raw['hidden_index']!=6:
            raise ValueError('Cache/dataset contract mismatch')
        lengths=frame.sequence.str.len().to_numpy()
        if not np.array_equal(raw['lengths'].numpy(), lengths+4):
            raise ValueError('Expected unpadded CLM token lengths AA+4')
        ids=raw['sequence_ids'].numpy(); positions=raw['token_positions'].numpy()
        offsets=np.r_[0,np.cumsum(raw['lengths'].numpy())]
        if offsets[-1]!=len(ids): raise ValueError('Cache row count mismatch')
        # Check actual row IDs and token positions, rather than reconstructing assumed layout.
        for sid in range(len(frame)):
            a,b=offsets[sid:sid+2]
            if not np.all(ids[a:b]==sid) or not np.array_equal(positions[a:b], np.arange(b-a)):
                raise ValueError('Cache mapping is not contiguous unpadded CLM')
        selected=np.sort(np.random.default_rng(seed).choice(len(frame), min(n_sequences,len(frame)),replace=False))
        selected_frame=frame.iloc[selected].copy(); selected_frame['sequence_id']=selected
        seq_tables[split]=selected_frame
        count=np.zeros(len(features),dtype=np.int64); sums=np.zeros(len(features)); maxima=np.zeros(len(features))
        sequence_means=[]; sequence_max=[]; sequence_prevalence=[]; active_values=[]; active_ids=[]
        position_sum=np.zeros((10,len(features))); position_count=np.zeros(10,dtype=int)
        ntokens=0
        with torch.inference_mode():
            for seq_id in selected:
                z=cached_residue_activations(raw,seq_id,len(frame.iloc[seq_id].sequence),offsets,sae,mean,std,device,features)
                length=len(z); ntokens+=length
                active=z>0; count+=active.sum(0); sums+=z.sum(0,dtype=np.float64); maxima=np.maximum(maxima,z.max(0))
                sequence_means.append(z.mean(0)); sequence_max.append(z.max(0)); sequence_prevalence.append(active.mean(0))
                nz=np.nonzero(active); active_ids.append(nz[1]); active_values.append(z[nz])
                bins=np.minimum(np.arange(length)*10//max(length,1),9)
                for bn in range(10):
                    position_sum[bn]+=z[bins==bn].sum(0,dtype=np.float64); position_count[bn]+=(bins==bn).sum()
                for f in CANDIDATES:
                    if f not in features: continue
                    j=int(np.where(features==f)[0][0])
                    seq_rows.append({'split':split,'sequence_id':int(seq_id),'accession':frame.iloc[seq_id].accession,
                        'cluster_id':frame.iloc[seq_id].cluster_id,'class_label':int(frame.iloc[seq_id].class_label),
                        'feature_id':f,'length':length,'token_prevalence':float(active[:,j].mean()),
                        'mean_activation':float(z[:,j].mean()),'max_activation':float(z[:,j].max())})
                    if len(example_rows)<20000 and seq_id in selected[:4]:
                        example_rows.extend({'split':split,'sequence_id':int(seq_id),'feature_id':f,
                            'residue_position_1based':i+1,'relative_position':i/max(length-1,1),'activation':float(v)} for i,v in enumerate(z[:,j]))
        means=np.array(sequence_means); maxes=np.array(sequence_max); prevalence=np.array(sequence_prevalence)
        matrices[split]=(means,maxes,prevalence)
        values=np.concatenate(active_values); fids=np.concatenate(active_ids)
        order=np.argsort(fids,kind='stable'); values=values[order]; fids=fids[order]
        cuts=np.searchsorted(fids,np.arange(len(features)+1))
        for j,f in enumerate(features):
            nz=values[cuts[j]:cuts[j+1]]
            qs=np.quantile(nz,[.25,.5,.75,.95]) if len(nz) else np.full(4,np.nan)
            all_rows.append({'split':split,'feature_id':int(f),'n_tokens':ntokens,'n_sequences':len(selected),'n_clusters':selected_frame.cluster_id.nunique(),
                'active_tokens':int(count[j]),'activation_frequency':count[j]/ntokens,'zero_fraction':1-count[j]/ntokens,
                'conditional_mean_activation':sums[j]/count[j] if count[j] else np.nan,'max_activation':maxima[j],
                'nonzero_q25':qs[0],'nonzero_q50':qs[1],'nonzero_q75':qs[2],'nonzero_q95':qs[3],
                'sequence_prevalence':float((maxes[:,j]>0).mean()),
                'length_spearman_sequence_mean':safe_spearman(lengths[selected],means[:,j]),
                'length_spearman_sequence_prevalence':safe_spearman(lengths[selected],prevalence[:,j]),
                'preferred_position_decile':int(np.argmax(position_sum[:,j]/np.maximum(position_count,1))) if count[j] else np.nan})
            for bn in range(10):
                position_rows.append({'split':split,'feature_id':int(f),'position_decile':bn,'n_tokens':int(position_count[bn]),
                    'mean_activation':position_sum[bn,j]/position_count[bn] if position_count[bn] else np.nan})
            for label in ['class_label','has_ps00134','has_ps00135','has_both_catalytic_motifs']:
                labels=selected_frame[label]
                metrics=label_metrics(labels,maxes[:,j])
                association_rows.append({'split':split,'feature_id':int(f),'annotation':label,**metrics})
        metadata['inputs'].append({'split':split,'cache':str(cache).format(split=split),'dataset':str(dataset).format(split=split),
            'dataset_sha256':hashlib.sha256(Path(str(dataset).format(split=split)).read_bytes()).hexdigest(),
            'selected_sequence_ids':selected.tolist(),'n_residue_tokens':ntokens,'n_special_tokens_excluded':4*len(selected),
            'n_padding_tokens':0,'mapping_verified_for_sequences':len(frame)})
    # Pair diagnostics are intentionally a manageable candidate/top-prevalence subset.
    test=matrices['test']; top=np.argsort(-(test[2]>0).mean(0))[:26]
    subset=np.unique(np.r_[top,[np.where(features==f)[0][0] for f in CANDIDATES if f in features]])
    decoder=sae.decoder.weight.detach().float().cpu().numpy()[:,features[subset]]
    decoder/=np.maximum(np.linalg.norm(decoder,axis=0),1e-12)
    cosine=decoder.T@decoder
    binary=(test[1][:,subset]>0).astype(float)
    for a,i in enumerate(subset):
        for b,j in enumerate(subset):
            union=np.logical_or(binary[:,a],binary[:,b]).sum()
            pair_rows.append({'feature_a':int(features[i]),'feature_b':int(features[j]),'decoder_cosine':float(cosine[a,b]),
                'sequence_coactivation_frequency':float((binary[:,a]*binary[:,b]).mean()),
                'sequence_jaccard':float((binary[:,a]*binary[:,b]).sum()/union) if union else np.nan})
    for name,rows in [('feature_atlas',all_rows),('sequence_features',seq_rows),('position_profiles',position_rows),
                      ('pair_diagnostics',pair_rows),('representative_activations',example_rows),('associations',association_rows)]:
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)
    # Cross-split overlap, including homology clusters, is checked on complete split metadata.
    frames={s:pd.read_csv(str(dataset).format(split=s)) for s in ['train','val','test']}
    metadata['split_overlaps']={f'{a}_{b}':{'accessions':len(set(frames[a].accession)&set(frames[b].accession)),
        'exact_sequences':len(set(frames[a].sequence)&set(frames[b].sequence)),
        'clusters':len(set(frames[a].cluster_id)&set(frames[b].cluster_id))} for a,b in [('train','val'),('train','test'),('val','test')]}
    metadata['limitations']=['Family labels are broad class/prosite cross-reference proxies, not orthogonal protein-family assignments.',
        'No biochemical claims. Absent PROSITE cross-reference means annotation absence, not verified biological negative.',
        'AUROC/AUPRC use sequence maxima and no inferential p-values; no token-level independence assumption.',
        'No independent confirmation: candidate discovery used train; historical causal selection used test.',
        'Pair similarities are descriptive indicators, not proof of redundancy, absorption, splitting or polysemanticity.']
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    return pd.DataFrame(all_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='results/topk_sae_layer6_d4096_k32_run1/best.pt')
    p.add_argument('--cache',default='data/embeddings/s1a70_{split}_layer6_raw.pt')
    p.add_argument('--dataset',default='data/processed/s1a70/s1a70_{split}.csv')
    p.add_argument('--output',required=True);p.add_argument('--n-sequences',type=int,default=128)
    p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--features',type=int,nargs='+')
    args=p.parse_args()
    if args.n_sequences < 1: p.error('--n-sequences must be positive')
    characterize(args.checkpoint,args.cache,args.dataset,args.output,args.n_sequences,args.device,args.seed,args.features)

if __name__=='__main__': main()
