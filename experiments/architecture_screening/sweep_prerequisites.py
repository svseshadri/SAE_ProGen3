"""Complete versioned same-process reconstruction controls and variability evidence."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.fidelity_metrics import behavior_metrics, representation_metrics
from scripts.evaluate_reconstruction import (ProGen3BatchPreparer, ProGen3ForCausalLM, load_sae_checkpoint,
    get_hidden_state_by_index, forward_with_replaced_hidden_index, sae_reconstruct_hidden)
from scripts.corrected_fidelity_benchmark import summarize


def variability_summary():
    root=Path('results/20261209/sprint3/reproducibility')
    cases=[p.parent for p in root.glob('*/forward_samples.pt')]
    rows=[]
    for i,a in enumerate(cases):
        first=torch.load(a/'forward_samples.pt',weights_only=False)
        for b in cases[i+1:]:
            second=torch.load(b/'forward_samples.pt',weights_only=False)
            metric,_=behavior_metrics(first['logits'][:1],second['logits'][:1],first['labels'][None],first['residue_mask'][None])
            rows.append({'case_a':a.name,'case_b':b.name,**metric})
    frame=pd.DataFrame(rows);frame.to_csv(root/'all_pair_variability.csv',index=False)
    summary={'original_strict_cross_process_nll_tolerance':1e-6,'strict_cross_process_gate_pass':bool(frame.delta_nll.abs().max()<=1e-6),
        'observed_max_absolute_nll_difference':frame.delta_nll.abs().max(),'observed_max_logit_difference':frame.max_abs_logit_difference.max(),
        'observed_max_kl':frame.kl_base_to_patched.max(),'observed_min_top1_agreement':frame.top1_agreement.min(),
        'scope':'empirical bound on affected reference across six tested process/order/batch settings, not a universal numerical bound',
        'production_protocol':'bf16, TF32 off, fixed one-sequence shape per protein, deterministic flags, fresh paired unmodified baseline for each candidate/sequence, exact same-run identity enforced',
        'gate_G':'PASS for paired protocol; historical strict cross-process comparison remains FAIL',
        'not_relaxed':'The 1e-6 cross-process failure and original <5% fidelity target are unchanged. Finalist replication and uncertainty remain required.'}
    (root/'variability_summary.json').write_text(json.dumps(summary,indent=2))


def matched_baselines():
    torch.set_num_threads(4);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    out=Path('results/20261209/sprint3/matched_baselines');out.mkdir(parents=True,exist_ok=True)
    if (out/'aggregate_metrics.csv').exists():return
    sae,meta=load_sae_checkpoint('results/topk_sae_layer6_d4096_k32_run1/best.pt','cuda:0')
    fit=np.load('results/20261209/sprint2/linear_reconstruction_matched_fit/linear_baseline_fit.npz')
    mean,std=(meta[k].to('cuda:0') for k in ['input_mean','input_std'])
    center=torch.tensor(fit['center'],device='cuda:0');components=torch.tensor(fit['components'],device='cuda:0')
    random=torch.tensor(fit['random_basis'],device='cuda:0')
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',
            local_files_only=True,torch_dtype=torch.bfloat16).to('cuda:0').eval().requires_grad_(False)
    fingerprint=backbone_fingerprint(model);preparer=ProGen3BatchPreparer()
    cohort=pd.read_csv('results/20261209/sprint2/benchmark/reference_cohort.csv');rows=[]
    with torch.inference_mode():
        for _,row in cohort.iterrows():
            batch=preparer.get_batch_kwargs([row.sequence],device=torch.device('cuda:0'),reverse=False)
            outputs=model(**batch,output_hidden_states=True,use_cache=False,return_dict=True)
            h=get_hidden_state_by_index(outputs,6)
            mask=clm_residue_mask(torch.arange(h.shape[1],device='cuda:0')[None],len(row.sequence))
            x=(h.float()-mean)/std
            conditions=[('baseline',h),('identity',h),('frozen_historical_sae',sae_reconstruct_hidden(sae,h,mean,std)),
                        ('full_rank_identity',h.float()@torch.eye(384,device='cuda:0'))]
            for rank in [32,128,384]:
                w=components[:,:rank];conditions.append((f'pca_{rank}_all_clm_fit',((x-center)@w@w.T+center)*std+mean))
            w=random[:,:32];conditions.append(('random_32_all_clm_fit',((x-center)@w@w.T+center)*std+mean))
            for name,replacement in conditions:
                logits=outputs.logits if name=='baseline' else forward_with_replaced_hidden_index(model,batch,6,replacement)
                behavior,_=behavior_metrics(outputs.logits,logits,batch['labels'],mask)
                representation,_=representation_metrics(h,replacement.to(h.dtype),mask)
                full_difference=float((outputs.logits.float()-logits.float()).abs().max())
                if name in {'identity','full_rank_identity'} and full_difference>1e-6:raise RuntimeError('Same-run identity failed')
                rows.append({'sequence_id':row.sequence_id,'cluster_id':row.cluster_id,'condition':name,
                             'restored_residual_fraction':np.nan,'full_max_abs_logit_difference':full_difference,**behavior,**representation})
    if backbone_fingerprint(model)!=fingerprint:raise RuntimeError('Frozen backbone changed')
    pd.DataFrame(rows).to_csv(out/'sequence_metrics.csv',index=False);summarize(rows,out,42)
    (out/'metadata.json').write_text(json.dumps({'backbone_fingerprint':fingerprint,'same_process_paired':True,
       'reference_partition':'the same 39 known-development test references, not independent confirmation',
       'pca_fit':'reuses exact prior all-nonpadding-CLM training fit; no refitting or overwritten failed artifacts',
       'fit_scope_limit':'PCA fit subset and historical SAE use mixed protease/background training; newly screened candidates use benign-only training and are not training-domain-matched to that reference',
       'normalization':'historical checkpoint mean/std, shared with these reused PCA/random fits',
       'full_rank_reference':'raw-space identity matrix multiplication, not native residual restoration in an SAE candidate',
       'Gate_H':'COMPLETE under same-process paired comparison; old strict cross-process failure preserved'},indent=2))
    print(pd.read_csv(out/'aggregate_metrics.csv').query('weighting=="sequence"')[['condition','relative_nll_degradation_pct','nmse','kl_base_to_patched']].to_string(index=False))

if __name__=='__main__':
    variability_summary();matched_baselines()
