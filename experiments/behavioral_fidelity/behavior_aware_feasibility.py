"""Separate benign gradient/accumulation feasibility fixture, not production training."""
from pathlib import Path
import copy,time
import pandas as pd
import torch
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from scripts.evaluate_reconstruction import ProGen3BatchPreparer,ProGen3ForCausalLM,get_hidden_state_by_index,forward_with_replaced_hidden_index
from topk_sae.models.screening_sae import ScreeningSAE
from topk_sae.sweeps.study_state import atomic_json

def main():
    torch.set_num_threads(4);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    out=Path('results/20261210/sprint4/behavior_aware');out.mkdir(exist_ok=True)
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,torch_dtype=torch.bfloat16).to('cuda:0').eval().requires_grad_(False)
    fingerprint=backbone_fingerprint(model);preparer=ProGen3BatchPreparer();cohort=pd.read_csv('topk_sae/sweeps/optuna_20261209/data/development_cohort.csv').iloc[:2]
    norm=torch.load('topk_sae/sweeps/optuna_20261209/data/normalization.pt',weights_only=False);mean=norm['input_mean'].cuda();std=norm['input_std'].cuda()
    native=[];identity=0.
    with torch.no_grad():
        for _,row in cohort.iterrows():
            batch=preparer.get_batch_kwargs([row.sequence],device=torch.device('cuda:0'),reverse=False)
            result=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False);h=get_hidden_state_by_index(result,6).detach()
            logits=forward_with_replaced_hidden_index(model,batch,6,h);identity=max(identity,float((logits-result.logits).abs().max()))
            mask=clm_residue_mask(torch.arange(h.shape[1],device='cuda:0')[None],len(row.sequence))
            native.append((batch,h,result.logits.detach(),mask))
    assert identity==0.
    sae=ScreeningSAE(384,1024,16).cuda();sae.normalize_decoder_weights_();sae.normalize_decoder=False
    other=copy.deepcopy(sae)
    # Freeze decoder renormalization within this gradient-comparison fixture so multiple graphs do not mutate parameters.
    total=sum(int(mask.sum()) for _,_,_,mask in native);tokens=sum(h.shape[1] for _,h,_,_ in native)
    def loss_for(sae,item):
        batch,h,base,mask=item;x=(h.float()-mean)/std;encoded=sae(x.reshape(-1,384));reconstructed=encoded['x_hat'].reshape_as(h)*std+mean
        logits=forward_with_replaced_hidden_index(model,batch,6,reconstructed)
        logp=base.float().log_softmax(-1);logq=logits.float().log_softmax(-1)
        kl=(logp.exp()*(logp-logq)).sum(-1)[mask].mean()
        mse=(encoded['x_hat'].reshape_as(x)-x).square()[mask].mean()
        return mse+.1*kl,kl
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();terms=[]
    for item in native:
        loss,kl=loss_for(sae,item);terms.append(loss*int(item[3].sum())/total)
    sum(terms).backward()
    for item in native:
        loss,kl=loss_for(other,item);(loss*int(item[3].sum())/total).backward()
    maxdiff=max(float((a.grad-b.grad).abs().max()) for a,b in zip(sae.parameters(),other.parameters()) if a.grad is not None)
    reference=max(float(a.grad.abs().max()) for a in sae.parameters() if a.grad is not None)
    assert reference>0 and maxdiff<=1e-4*max(1.,reference),(maxdiff,reference)
    assert all(p.grad is None for p in model.parameters())
    optimizer=torch.optim.AdamW(other.parameters(),lr=.0003);optimizer.step()
    assert backbone_fingerprint(model)==fingerprint
    atomic_json(out/'feasibility.json',{'status':'PARTIAL','gradient_path_pass':True,'exact_identity':identity,'backbone_preserved':True,
        'all_sae_gradients_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in other.parameters()),
        'accumulation_vs_joint_max_gradient_difference':maxdiff,'reference_max_abs_gradient':reference,'residue_weighted_accumulation':True,
        'processed_clm_tokens':tokens,'loss_residue_targets':total,'wall_seconds':time.perf_counter()-start,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),
        'objective':'fixture-only residue normalized MSE +0.1 KL(native||reconstruction); coefficient not optimized',
        'limitations':'Two benign references, one optimizer step, fixed decoder normalization within gradient comparison. No long-run numerical/precision/checkpoint/recovery/budget-equivalence validation; excluded from main sweep.'})
if __name__=='__main__':main()
