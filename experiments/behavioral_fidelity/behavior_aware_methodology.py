"""Bounded benign batching, decoder policy and full recovery characterization."""
from pathlib import Path
import copy,json,time,random,traceback
import numpy as np
import pandas as pd
import torch
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from scripts.evaluate_reconstruction import ProGen3BatchPreparer,ProGen3ForCausalLM,get_hidden_state_by_index,forward_with_replaced_hidden_index
from topk_sae.models.screening_sae import ScreeningSAE
from topk_sae.sweeps.methodology import decoder_step_projection,objective_components
from topk_sae.sweeps.continuation import maximum_state_difference,preserve_rng
from topk_sae.sweeps.training import atomic_checkpoint
from topk_sae.sweeps.study_state import atomic_json
from topk_sae.sweeps.hardware import check_gpu
ROOT=Path('results/20261213/sprint6a/behavior_aware_methodology')


def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state().clone(),'cuda':[x.clone() for x in torch.cuda.get_rng_state_all()]}
def restore_rng(s):random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state_all(s['cuda'])


def main():
    if (ROOT/'protocol.json').exists():raise FileExistsError('Preserve completed methodology outputs')
    cohort=pd.read_csv('results/20261210/sprint4/data/development_cohort.csv').iloc[:2]
    protocol={'status':'FROZEN_BEFORE_OUTCOMES','accessions':cohort.accession.tolist(),'lengths':cohort.length.tolist(),'seed':42,'data_order_seed':42,'layout_order':['serial','padded','serial','padded'],'repetitions_per_layout':2,'steps':8,'interrupt_after':4,'architecture':'TopK384/1024/k16','optimizer':'AdamW lr.0003 wd.01 clip1','objective':'normalized residueMSE +lambda KL(native||patched), alignednextresidue;lambda0 versus.1 retainedfrompriorfixture,notoptimized','reduction':'residue-weightedserialaccumulation;meanovervalidresidues and384dims forMSE;sumvocabKLmeantargets','decoder_policy':'onceperoptimizerstepdetachedprojection sharedbybothobjectives;normalize_decoderdisabledonlywithincontext. Explicit methodologicalfactor versus historical per-forward; conventionalreplicationunchanged','acceptance':'identicalsupport/labels,maskedpaddingexcluded,exactsame-layoutidentity,nativebackenddifference<=1e-6,allfiniteSAEgradsnonzero,frozenbackbonehash,8vs4+restore+4 model/optimizer/RNG/dataorder/counters/loss exact; layoutdifferences characterized not tolerance-relaxed','scope':'boundedmethodologyonly,no productionobjectivecomparisons or heldoutgeneralization'}
    atomic_json(ROOT/'protocol.json',protocol);hardware=check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False);fingerprint=backbone_fingerprint(model);prep=ProGen3BatchPreparer();norm=torch.load('results/20261210/sprint4/data/normalization.pt',weights_only=False);mean=norm['input_mean'].cuda();std=norm['input_std'].cuda()
    batches=[prep.get_batch_kwargs([s],device=torch.device('cuda:0'),reverse=False) for s in cohort.sequence];padded=prep.get_batch_kwargs(cohort.sequence.tolist(),device=torch.device('cuda:0'),reverse=False)
    def native(batch,lengths):
        with torch.no_grad():
            result=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False);h=get_hidden_state_by_index(result,6).detach();mask=torch.stack([clm_residue_mask(torch.arange(h.shape[1],device='cuda:0'),int(n)) for n in lengths]);return batch,h,result.logits.detach(),mask
    originals=[native(b,[n]) for b,n in zip(batches,cohort.length)];original_pad=native(padded,cohort.length)
    for module in model.modules():
        if hasattr(module,'args') and hasattr(module.args,'memory_optimized_mlp'):module.args.memory_optimized_mlp=False
    serial=[native(b,[n]) for b,n in zip(batches,cohort.length)];pad=native(padded,cohort.length);backend=max(float((a[2]-b[2]).abs().max()) for a,b in zip(originals+[original_pad],serial+[pad]));assert backend<=1e-6
    total=int(cohort.length.sum());assert sum(int(x[3].sum()) for x in serial)==int(pad[3].sum())==total
    assert not pad[3][padded['input_ids']==prep.pad_token_id].any()
    for i,n in enumerate(cohort.length):assert torch.equal(batches[i]['labels'][0,:int(n)+4],padded['labels'][i,:int(n)+4])
    torch.manual_seed(42);initial=ScreeningSAE(384,1024,16).cuda();initial.normalize_decoder_weights_()
    def terms(sae,item):
        batch,h,base,mask=item;x=(h.float()-mean)/std;out=sae(x.reshape(-1,384));rec=out['x_hat'].reshape_as(h)*std+mean;logits=forward_with_replaced_hidden_index(model,batch,6,rec);a,b=objective_components(x,out['x_hat'].reshape_as(x),mask,base,logits);return a,b,rec,logits
    rows=[];baseline_layout={};repeated=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for repetition,layout in enumerate(protocol['layout_order']):
        items=[native(b,[n]) for b,n in zip(batches,cohort.length)] if layout=='serial' else [native(padded,cohort.length)]
        with torch.no_grad(),decoder_step_projection(initial):
            value_mse=value_kl=0.;identity=0.;packed=[]
            for item in items:
                batch,h,base,mask=item;identity=max(identity,float((forward_with_replaced_hidden_index(model,batch,6,h)-base).abs().max()));a,b,rec,logits=terms(initial,item);w=int(mask.sum())/total;value_mse+=float(a)*w;value_kl+=float(b)*w;packed.append((h,base,rec,logits))
            assert identity==0
            if layout in baseline_layout:
                diff=max(float((a-b).abs().max()) for old,new in zip(baseline_layout[layout],packed) for a,b in zip(old,new));repeated.append({'layout':layout,'max_abs_repeat_tensor_difference':diff})
            else:baseline_layout[layout]=packed
            rows.append({'layout':layout,'repetition':repetition,'residue_targets':total,'mse':value_mse,'kl':value_kl,'objective':value_mse+.1*value_kl,'identity':identity})
    # Decompose shared valid positions: nativehidden, reconstructedhidden and
    # prediction differences may change with layout even though support is fixed.
    sh=sr=sn=sp=0.
    for i,n in enumerate(cohort.length):
        length=int(n)+4;s=baseline_layout['serial'][i];p=baseline_layout['padded'][0]
        sh=max(sh,float((s[0][0,:length].float()-p[0][i,:length].float()).abs().max()));sr=max(sr,float((s[2][0,:length]-p[2][i,:length]).abs().max()));sn=max(sn,float((s[1][0,:length].float()-p[1][i,:length].float()).abs().max()));sp=max(sp,float((s[3][0,:length].float()-p[3][i,:length].float()).abs().max()))
    def fresh():
        torch.manual_seed(42);random.seed(42);sae=copy.deepcopy(initial);return sae,torch.optim.AdamW(sae.parameters(),lr=.0003),np.random.default_rng(42)
    def advance(sae,opt,order,coefficient):
        indices=order.permutation(len(serial));opt.zero_grad(set_to_none=True);a_sum=b_sum=0.
        with decoder_step_projection(sae):
            for idx in indices:
                a,b,_,_=terms(sae,serial[int(idx)]);w=int(serial[int(idx)][3].sum())/total;((a+coefficient*b)*w).backward();a_sum+=float(a)*w;b_sum+=float(b)*w
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in sae.parameters());g=float(torch.nn.utils.clip_grad_norm_(sae.parameters(),1.));assert np.isfinite(g) and g>0;opt.step()
        return {'mse':a_sum,'kl':b_sum,'objective':a_sum+coefficient*b_sum,'gradient_norm':g,'order':','.join(map(str,indices))}
    sae,opt,order=fresh();expected=[advance(sae,opt,order,.1) for _ in range(8)];expected_model=copy.deepcopy(sae.state_dict());expected_opt=copy.deepcopy(opt.state_dict());expected_rng=rng_state();expected_order=copy.deepcopy(order.bit_generator.state)
    interrupted,opt,order=fresh();observed=[advance(interrupted,opt,order,.1) for _ in range(4)];atomic_checkpoint(ROOT/'step4.pt',{'model':interrupted.state_dict(),'optimizer':opt.state_dict(),'rng':rng_state(),'order':order.bit_generator.state,'step':4,'residue_exposures':4*total,'protocol':protocol});del interrupted,opt,order
    saved=torch.load(ROOT/'step4.pt',weights_only=False);restored,opt,order=fresh();restored.load_state_dict(saved['model']);opt.load_state_dict(copy.deepcopy(saved['optimizer']));order.bit_generator.state=copy.deepcopy(saved['order']);restore_rng(saved['rng']);observed.extend(advance(restored,opt,order,.1) for _ in range(4));actual_rng=rng_state()
    diffs={'model':maximum_state_difference(expected_model,restored.state_dict()),'optimizer':maximum_state_difference(expected_opt,opt.state_dict()),'rng':maximum_state_difference(expected_rng,actual_rng),'data_order':maximum_state_difference(expected_order,order.bit_generator.state),'loss':max(abs(a['objective']-b['objective']) for a,b in zip(expected,observed))};assert all(v==0 for v in diffs.values()) and [x['order'] for x in expected]==[x['order'] for x in observed]
    control,opt,order=fresh();control_rows=[advance(control,opt,order,0.) for _ in range(8)];assert all(not p.requires_grad and p.grad is None for p in model.parameters()) and backbone_fingerprint(model)==fingerprint
    pd.DataFrame(rows).to_csv(ROOT/'batching_components.csv',index=False);pd.DataFrame(repeated).to_csv(ROOT/'batch_repeatability.csv',index=False);pd.DataFrame([{'condition':name,'step':i+1,**r} for name,data in [('MSE_plus_KL_fixture',expected),('restored_fixture',observed),('MSE_only_fixture',control_rows)] for i,r in enumerate(data)]).to_csv(ROOT/'step_metrics.csv',index=False)
    atomic_json(ROOT/'validation.json',{'status':'PARTIAL','bounded_correctness_pass':True,'native_backend_max_diff':backend,'same_layout_identity':0.,'residue_targets':total,'same_layout_repeatability':repeated,'cross_layout_native_hidden_max_diff':sh,'cross_layout_reconstruction_max_diff':sr,'cross_layout_native_logits_max_diff':sn,'cross_layout_patched_logits_max_diff':sp,'recovery_max_differences':diffs,'final_steps':8,'final_residue_exposures':8*total,'frozen_backbone_preserved':True,'canonical_methodology':'serialoneprotein native/identity/patch, residue-weightedgradaccumulation, onceperstep projection sharedbetweenobjectives','policy_comparability':'singleforward matches conventionalperforward; accumulatedmicrobatches are explicitnewpolicyfactor, not retroactiveproductionchange','batching_interpretation':'Support/reductionidentical; crosslayoutnativehidden/logits vary underbf16backend. Exactlayout equality notpresumed and no toleranceincreased. Separate layout-specific baselines required.','wall_seconds':time.perf_counter()-start,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'hardware':hardware,'production_behavior_aware_ready':False,'limitations':'2references/8steps; no longrun,seedrobustness,heldoutbenefit or productionobjective superiority; matchedlargercomparison NOTRUN'})
    atomic_json(ROOT/'matched_comparison_protocol.json',{'status':'PREPARED_NOT_RUN','objective_conditions':['residueMSE','residueMSE +.1alignedKL'],'coefficient_rationale':'Retainhistoricalfixture.1forfixedfeasibility, notselectedfromoutcomes; measurecomponentmagnitudes beforefuturebudgetdecision','data':'fixedbenigndevelopment-onlyreferencepanel,selectedandhashedbeforetraining; same sequence exposures andseed','held_fixed':'architecture/init/dataorder/normalization/decoder-onceperstep policy/masks/optimizer/counters; no comparisonagainsthistoricalproduction as ifonlyobjectivechanges','prerequisites':'Reviewbatchingcharacterization/canonicalserialpolicy andprojectionfactor; prespecifyheldoutbenign evaluation independentfromtraining; largerfixedexposure/resourcebudgetrequiresseparateauthorization','no_production_enablement':True})
    print(json.dumps({'status':'PARTIAL','recovery':diffs,'batch_difference':abs(rows[0]['objective']-rows[1]['objective']),'wall_seconds':time.perf_counter()-start}))
if __name__=='__main__':
    try:main()
    except Exception as e:
        atomic_json(ROOT/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc(),'status':'BLOCKED'});raise
