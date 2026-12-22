"""Four-step benign behavior-aware stability/recovery fixture, never production training."""
from pathlib import Path
import copy,time,json,traceback,random
import numpy as np
import pandas as pd
import torch
from analysis.fidelity.behavior_aware_objective import aligned_kl
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from scripts.evaluate_reconstruction import ProGen3BatchPreparer,ProGen3ForCausalLM,get_hidden_state_by_index,forward_with_replaced_hidden_index
from topk_sae.models.screening_sae import ScreeningSAE
from topk_sae.sweeps.continuation import maximum_state_difference,preserve_rng
from topk_sae.sweeps.study_state import atomic_json
from topk_sae.sweeps.hardware import check_gpu
OUT=Path('results/20261211/sprint5b/behavior_aware')


def main():
    if (OUT/'protocol.json').exists():raise FileExistsError('Preserve previous fixture')
    atomic_json(OUT/'protocol.json',{'status':'FROZEN BEFORE OUTCOMES','seed':42,'steps':4,'split_step':2,'lr':.0003,'cohort':'first2 frozen development proteins','architecture':'TopK384/1024/k16 fresh, not finalist optimization',
      'objective':'residue-mean normalized MSE +0.1 aligned KL(native||reconstruction); pooled whole-sequence gradient accumulation weighted by residue count','control':'same init,optimizer,sequence order,masks,4steps,lambda0 MSE-only fixture',
      'acceptance':'finite nonzero gradients eachstep; frozen backbone hash; exact same-batch identity; masks exclude pads/specials; uninterrupted vs2+restore+2 params/optimizer/RNG/loss exact; paddedbatch accounting checked separately',
      'decoder_normalization':'unit initialization then fixed normalize_decoder=False as prior gradient fixture; differs from conventional production per-forward projection, so not a production objective comparison',
      'scope':'short methodological fixture only; no generalization, production qualification or optimization of coefficient'})
    hardware=check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False);fingerprint=backbone_fingerprint(model)
    prep=ProGen3BatchPreparer();cohort=pd.read_csv('results/20261210/sprint4/data/development_cohort.csv').iloc[:2];norm=torch.load('results/20261210/sprint4/data/normalization.pt',weights_only=False);mean=norm['input_mean'].cuda();std=norm['input_std'].cuda()
    native=[]
    with torch.no_grad():
        for seq in cohort.sequence:
            batch=prep.get_batch_kwargs([seq],device=torch.device('cuda:0'),reverse=False);o=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False);mask=clm_residue_mask(torch.arange(o.logits.shape[1],device='cuda:0')[None],len(seq));native.append((batch,get_hidden_state_by_index(o,6).detach(),o.logits.detach(),mask))
    for module in model.modules():
        if hasattr(module,'args') and hasattr(module.args,'memory_optimized_mlp'):module.args.memory_optimized_mlp=False
    identity=native_diff=0.
    with torch.no_grad():
        for batch,h,base,mask in native:
            current=model(**batch,return_dict=True,use_cache=False).logits;native_diff=max(native_diff,float((current-base).abs().max()));identity=max(identity,float((forward_with_replaced_hidden_index(model,batch,6,h)-base).abs().max()))
    assert native_diff<=1e-6 and identity==0
    total=sum(int(x[3].sum()) for x in native);assert total==int(cohort.length.sum())
    def terms(sae,item):
        batch,h,base,mask=item;x=(h.float()-mean)/std;out=sae(x.reshape(-1,384));rec=out['x_hat'].reshape_as(h)*std+mean;logits=forward_with_replaced_hidden_index(model,batch,6,rec)
        return (out['x_hat'].reshape_as(x)-x).square()[mask].mean(),aligned_kl(base,logits,mask)
    initial=ScreeningSAE(384,1024,16).cuda();initial.normalize_decoder_weights_();initial.normalize_decoder=False
    def fresh():
        sae=copy.deepcopy(initial);return sae,torch.optim.AdamW(sae.parameters(),lr=.0003)
    def advance(sae,opt,coefficient):
        opt.zero_grad(set_to_none=True);mse=kl=0.
        for item in native:
            a,b=terms(sae,item);w=int(item[3].sum())/total;((a+coefficient*b)*w).backward();mse+=float(a)*w;kl+=float(b)*w
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in sae.parameters());gradient=max(float(p.grad.abs().max()) for p in sae.parameters() if p.grad is not None);assert gradient>0
        torch.nn.utils.clip_grad_norm_(sae.parameters(),1.);opt.step();return {'mse':mse,'kl':kl,'objective':mse+coefficient*kl,'max_gradient':gradient}
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();sae,opt=fresh();uninterrupted=[advance(sae,opt,.1) for _ in range(4)];expectedmodel=copy.deepcopy(sae.state_dict());expectedoptimizer=copy.deepcopy(opt.state_dict())
    interrupted,optim=fresh();first=[advance(interrupted,optim,.1) for _ in range(2)]
    payload={'model':interrupted.state_dict(),'optimizer':optim.state_dict(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'steps':2,'sequence_accessions':cohort.accession.tolist(),'input_mean':mean,'input_std':std,'backbone':fingerprint,'coefficient':.1}
    torch.save(payload,OUT/'step2.pt');del interrupted,optim
    saved=torch.load(OUT/'step2.pt',weights_only=False);restored,optim=fresh();restored.load_state_dict(saved['model']);optim.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng_cpu']);torch.cuda.set_rng_state_all(saved['rng_cuda']);random.setstate(saved['rng_python']);np.random.set_state(saved['rng_numpy'])
    second=[advance(restored,optim,.1) for _ in range(2)];modeldiff=maximum_state_difference(expectedmodel,restored.state_dict());optdiff=maximum_state_difference(expectedoptimizer,optim.state_dict());lossdiff=max(abs(a['objective']-b['objective']) for a,b in zip(uninterrupted,first+second));assert modeldiff==optdiff==lossdiff==0
    control,controlopt=fresh();controlrows=[advance(control,controlopt,0.) for _ in range(4)]
    # Padded two-sequence batching is a separate accounting/identity probe, not presumed equivalent to serial bf16 execution.
    batch=prep.get_batch_kwargs(cohort.sequence.tolist(),device=torch.device('cuda:0'),reverse=False)
    with torch.no_grad():
        result=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False);h=get_hidden_state_by_index(result,6);mask=torch.stack([clm_residue_mask(torch.arange(h.shape[1],device='cuda:0'),len(seq)) for seq in cohort.sequence]);batch_identity=float((forward_with_replaced_hidden_index(model,batch,6,h)-result.logits).abs().max())
    assert int(mask.sum())==total and batch_identity==0 and not mask[batch['input_ids']==prep.pad_token_id].any()
    a,b=terms(control,(batch,h.detach(),result.logits.detach(),mask));batched_loss=float(a+.1*b)
    serial=sum((float(x)+.1*float(y))*int(item[3].sum())/total for item in native for x,y in [terms(control,item)])
    assert np.isfinite(batched_loss) and all(not p.requires_grad and p.grad is None for p in model.parameters()) and backbone_fingerprint(model)==fingerprint
    pd.DataFrame([{'condition':name,'step':i+1,**row} for name,rows in [('behavior_uninterrupted',uninterrupted),('behavior_restored',first+second),('MSE_only_fixture',controlrows)] for i,row in enumerate(rows)]).to_csv(OUT/'step_metrics.csv',index=False)
    atomic_json(OUT/'feasibility.json',{'status':'PARTIAL','short_multistep_pass':True,'steps':4,'native_backend_max_diff':native_diff,'identity':identity,'padded_batch_identity':batch_identity,'residue_targets':total,'padded_mask_targets':int(mask.sum()),'model_restore_max_diff':modeldiff,'optimizer_restore_max_diff':optdiff,'loss_restore_max_diff':lossdiff,'backbone_frozen_preserved':True,'serial_vs_padded_objective_abs_difference':abs(serial-batched_loss),'serial_padded_exact_equivalence_claim':False,'wall_seconds':time.perf_counter()-start,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'hardware':hardware,'production_enabled':False,'limitations':'Four steps/two benign proteins; no long-run, multi-seed, throughput-matched or production decoder-projection validation. Batched versus serial bf16 numerical equality not presumed.'})
if __name__=='__main__':
    try:main()
    except Exception as e:
        atomic_json(OUT/'failure.json',{'status':'BLOCKED','exception':repr(e),'traceback':traceback.format_exc(),'production_enabled':False});raise
