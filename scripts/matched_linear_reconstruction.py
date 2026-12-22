"""Supplementary PCA reconstruction fit to the same all-CLM training-token scope as SAE.

Preserves the earlier residue-fit PCA pilot; no SAE measurement is rerun.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from scripts.corrected_fidelity_benchmark import fit_linear_baselines, summarize, DEFAULT_CHECKPOINT
from scripts.evaluate_reconstruction import ProGen3BatchPreparer, ProGen3ForCausalLM, get_hidden_state_by_index, forward_with_replaced_hidden_index
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.fidelity_metrics import behavior_metrics, representation_metrics


def main():
    started = time.time(); torch.set_num_threads(4); torch.manual_seed(42)
    output = Path('results/20261209/sprint2/linear_reconstruction_matched_fit'); output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(DEFAULT_CHECKPOINT, map_location='cpu', weights_only=False)
    fit = fit_linear_baselines(checkpoint, 256, 42, include_special_tokens=True)
    np.savez(output/'linear_baseline_fit.npz', **fit)
    prior = np.load('results/20261209/sprint2/benchmark/linear_baseline_fit.npz')
    assert np.array_equal(fit['fit_sequence_ids'], prior['fit_sequence_ids'])
    cohort = pd.read_csv('results/20261209/sprint2/benchmark/reference_cohort.csv')
    previous = pd.read_csv('results/20261209/sprint2/benchmark/sequence_metrics.csv')
    previous = previous.loc[previous.condition=='baseline'].set_index('sequence_id')
    model = ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m', revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',
                                             local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
    preparer = ProGen3BatchPreparer(); mean, std = (checkpoint[k].to('cuda') for k in ['input_mean','input_std'])
    center = torch.as_tensor(fit['center'],device='cuda')
    rows=[]
    with torch.inference_mode():
        for _, row in cohort.iterrows():
            batch=preparer.get_batch_kwargs([row.sequence],device=torch.device('cuda'),reverse=False)
            baseline=model(**batch,output_hidden_states=True,return_dict=True,use_cache=False)
            h=get_hidden_state_by_index(baseline,6)
            mask=clm_residue_mask(torch.arange(h.shape[1],device='cuda')[None],len(row.sequence))
            original,_=behavior_metrics(baseline.logits,baseline.logits,batch['labels'],mask)
            difference = abs(original['base_nll']-previous.loc[row.sequence_id,'base_nll'])
            if difference > 1e-6:
                (output/'repeatability_failure.json').write_text(json.dumps({'sequence_id':int(row.sequence_id),'expected_base_nll':float(previous.loc[row.sequence_id,'base_nll']),'observed_base_nll':original['base_nll'],'absolute_difference':float(difference),'initial_tolerance':1e-6},indent=2))
                raise RuntimeError(f'Baseline does not reproduce matched benchmark: {difference}')
            x=(h.float()-mean)/std
            for name,basis in [('pca_32_all_clm_fit',fit['components'][:,:32]),('pca_128_all_clm_fit',fit['components'][:,:128]),
                               ('random_32_all_clm_fit',fit['random_basis'][:,:32])]:
                w=torch.as_tensor(basis,device='cuda')
                reconstructed=((x-center)@w@w.T+center)*std+mean
                logits=forward_with_replaced_hidden_index(model,batch,6,reconstructed)
                metrics,_=behavior_metrics(baseline.logits,logits,batch['labels'],mask)
                representation,_=representation_metrics(h,reconstructed.to(h.dtype),mask)
                rows.append({'sequence_id':row.sequence_id,'cluster_id':row.cluster_id,'condition':name,
                             'restored_residual_fraction':np.nan,**metrics,**representation})
    pd.DataFrame(rows).to_csv(output/'sequence_metrics.csv',index=False); summarize(rows,output,42)
    (output/'metadata.json').write_text(json.dumps({'purpose':'match SAE all-nonpadding-CLM training-token distribution for reconstruction baselines',
        'original_pilot':'benchmark PCA fit used residue-only training states; preserved, but special-token reconstruction was out of that fit distribution',
        'fit_sequence_ids':'exact same 256 training clusters as initial PCA pilot',
        'test_sequence_ids':'exact same 39 housekeeping references as benchmark',
        'n_train_tokens':int(fit['n_fit_tokens']),'seed':42,'runtime_seconds':time.time()-started,
        'normalization':'unchanged checkpoint input mean/std; PCA separately centered on training states only',
        'precision':'backbone bf16, transformation fp32, inserted state bf16',
        'unmodified_baseline_validation':'all 39 baseline NLLs reproduced within 1e-6',
        'limitations':'PCA ranks32/128 and SAE k32/width4096 have different total capacities; this is a pilot, not a matched-capacity architecture comparison'},indent=2))
    print(pd.read_csv(output/'aggregate_metrics.csv').query('weighting=="sequence"')[['condition','patched_nll','relative_nll_degradation_pct','nmse']].to_string(index=False))

if __name__=='__main__':main()
