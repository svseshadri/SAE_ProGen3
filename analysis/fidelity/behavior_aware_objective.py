"""Bounded backend feasibility fixture; never enables behavior-aware finalist training."""
from pathlib import Path
import copy,json,time,traceback
import pandas as pd
import torch
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from scripts.evaluate_reconstruction import ProGen3BatchPreparer,ProGen3ForCausalLM,get_hidden_state_by_index,forward_with_replaced_hidden_index
from topk_sae.models.screening_sae import ScreeningSAE
from topk_sae.sweeps.study_state import atomic_json
from topk_sae.sweeps.hardware import check_gpu
OUT=Path('results/20261211/sprint5/behavior_aware_feasibility')

def aligned_kl(native,reconstructed,residue_mask):
    """Mean KL over logits predicting valid next-residue targets."""
    lp=native[:,:-1].float().log_softmax(-1);lq=reconstructed[:,:-1].float().log_softmax(-1)
    return (lp.exp()*(lp-lq)).sum(-1)[residue_mask[:,1:]].mean()

def main():
    OUT.mkdir(exist_ok=True)
    protocol={'status':'FROZEN BEFORE FIXTURE','hypothesis':'Official moe_memory_optimized=False backend can propagate input gradients with frozen expert weights.',
      'controls':'same weights, dtype, benign references and native/identity outputs before backward; no dependency or upstream changes',
      'acceptance':'native max difference <=1e-6; identity exact; finite nonzero SAE gradients; joint vs residue-weighted accumulated gradients <=1e-4*max(1,max_gradient); backbone hash unchanged; checkpoint restore exact',
      'scope':'two references, one SAE step, no convergence or production enablement',
      'alignment':'KL(native||reconstructed) at logits[:-1], target mask[1:]; MSE on input residue mask; fixture-only MSE+0.1KL'}
    if (OUT/'protocol.json').exists():raise FileExistsError('Preserve earlier feasibility attempt')
    atomic_json(OUT/'protocol.json',protocol)
    check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c')
    torch.set_num_threads(4);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,torch_dtype=torch.bfloat16).to('cuda:0').eval().requires_grad_(False)
    fingerprint=backbone_fingerprint(model);preparer=ProGen3BatchPreparer();cohort=pd.read_csv('results/20261210/sprint4/data/development_cohort.csv').iloc[:2]
    norm=torch.load('results/20261210/sprint4/data/normalization.pt',weights_only=False);mean=norm['input_mean'].cuda();std=norm['input_std'].cuda()
    native=[]
    with torch.no_grad():
        for _,row in cohort.iterrows():
            batch=preparer.get_batch_kwargs([row.sequence],device=torch.device('cuda:0'),reverse=False)
            result=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False)
            native.append((batch,get_hidden_state_by_index(result,6).detach(),result.logits.detach(),clm_residue_mask(torch.arange(result.logits.shape[1],device='cuda:0')[None],len(row.sequence))))
    # This is a documented configuration branch on existing module arguments, not an upstream patch.
    changed=0
    for module in model.modules():
        if hasattr(module,'args') and hasattr(module.args,'memory_optimized_mlp') and module.args.memory_optimized_mlp:
            module.args.memory_optimized_mlp=False;changed+=1
    assert changed>0
    native_diff=identity=0.
    with torch.no_grad():
        for batch,h,base,mask in native:
            current=model(**batch,return_dict=True,use_cache=False).logits
            native_diff=max(native_diff,float((current-base).abs().max()))
            identity=max(identity,float((forward_with_replaced_hidden_index(model,batch,6,h)-base).abs().max()))
    assert native_diff<=1e-6 and identity==0.,(native_diff,identity)
    sae=ScreeningSAE(384,1024,16).cuda();sae.normalize_decoder_weights_();sae.normalize_decoder=False;other=copy.deepcopy(sae)
    total=sum(int(mask.sum()) for _,_,_,mask in native)
    def loss_for(sae,item):
        batch,h,base,mask=item;x=(h.float()-mean)/std;encoded=sae(x.reshape(-1,384));rec=encoded['x_hat'].reshape_as(h)*std+mean
        logits=forward_with_replaced_hidden_index(model,batch,6,rec)
        kl=aligned_kl(base,logits,mask)
        mse=(encoded['x_hat'].reshape_as(x)-x).square()[mask].mean()
        return mse+.1*kl
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    sum(loss_for(sae,x)*int(x[3].sum())/total for x in native).backward()
    for item in native:(loss_for(other,item)*int(item[3].sum())/total).backward()
    diff=max(float((a.grad-b.grad).abs().max()) for a,b in zip(sae.parameters(),other.parameters()) if a.grad is not None)
    maximum=max(float(a.grad.abs().max()) for a in sae.parameters() if a.grad is not None)
    finite=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in other.parameters())
    assert maximum>0 and finite and diff<=1e-4*max(1.,maximum),(diff,maximum)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    optimizer=torch.optim.AdamW(other.parameters(),lr=.0003);optimizer.step()
    torch.save({'model':other.state_dict(),'optimizer':optimizer.state_dict(),'fixture':protocol},OUT/'one_step.pt')
    saved=torch.load(OUT/'one_step.pt',weights_only=False);clone=copy.deepcopy(other);clone.load_state_dict(saved['model'])
    restored=torch.optim.AdamW(clone.parameters(),lr=.0003);restored.load_state_dict(saved['optimizer'])
    from topk_sae.sweeps.continuation import maximum_state_difference
    restore_diff=max(maximum_state_difference(other.state_dict(),clone.state_dict()),maximum_state_difference(optimizer.state_dict(),restored.state_dict()))
    assert restore_diff==0 and backbone_fingerprint(model)==fingerprint
    atomic_json(OUT/'feasibility.json',{'status':'PARTIAL','gradient_path_pass':True,'official_backend_flag':'moe_memory_optimized=False',
       'native_backend_max_logit_difference':native_diff,'identity_max_logit_difference':identity,'changed_argument_owners':changed,
       'accumulation_gradient_max_difference':diff,'max_abs_gradient':maximum,'finite_gradients':finite,'checkpoint_max_difference':restore_diff,
       'backbone_preserved':True,'backbone_parameters_frozen':True,'residue_targets':total,'wall_seconds':time.perf_counter()-start,
       'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'production_enabled':False,
       'limitations':'Two benign references, one fixture optimizer step. No long-run convergence, precision equivalence, multi-seed or production recovery evidence. New backend is isolated from frozen screening/continuation backend.'})
if __name__=='__main__':
    try:main()
    except Exception as exc:
        atomic_json(OUT/'feasibility.json',{'status':'BLOCKED','exception':repr(exc),'traceback':traceback.format_exc(),'production_enabled':False});raise
