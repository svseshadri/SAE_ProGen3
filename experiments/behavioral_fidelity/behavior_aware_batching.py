"""Fixed-SAE-weight serial/padded/equal-length batching diagnostic; no training."""
from pathlib import Path
import json,time
import pandas as pd
import torch
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.behavior_aware_objective import aligned_kl
from scripts.evaluate_reconstruction import ProGen3ForCausalLM,ProGen3BatchPreparer,get_hidden_state_by_index,forward_with_replaced_hidden_index
from topk_sae.models.screening_sae import ScreeningSAE
from topk_sae.sweeps.study_state import atomic_json
from topk_sae.sweeps.hardware import check_gpu
OUT=Path('results/20261213/sprint6a/behavior_aware_methodology/fixed_weight_batching')


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Preserve earlier fixedweighttest')
    cohort=pd.read_csv('results/20261210/sprint4/data/development_cohort.csv').iloc[:2]
    atomic_json(OUT/'protocol.json',{'status':'FROZEN_BEFORE_OUTCOMES','accessions':cohort.accession.tolist(),'order':['serial','padded','equal_length_duplicate','serial','padded','equal_length_duplicate'],'reps':2,'seed':42,'fixed_decoder':'normalizeoncebeforealllayouts;disableforwardprojection;hashbefore/after','controls':'duplicatedfirstreferencehasnopadding;compareitsvalidpositions tosamefirstserialsequence,notaggregateheterogeneouscohort','acceptance':'same-targetlabels/counts andexactwithinlayoutidentity;fixedSAE/backbonehash;noassumedcrosslayouttolerance;reportvalidresidues/nexttargetpositions separatelyfromspecials','rationale':'Priorlayoutloopreprojecteddecoderbetweenrepetitions, confoundingrepeatability; retained asdifferentprojection-policyfixture. Thisfollowup isolates fixedweights.'})
    hardware=check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');torch.set_num_threads(4);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    for module in model.modules():
        if hasattr(module,'args') and hasattr(module.args,'memory_optimized_mlp'):module.args.memory_optimized_mlp=False
    fingerprint=backbone_fingerprint(model);prep=ProGen3BatchPreparer();norm=torch.load('results/20261210/sprint4/data/normalization.pt',weights_only=False);mean=norm['input_mean'].cuda();std=norm['input_std'].cuda();torch.manual_seed(42);sae=ScreeningSAE(384,1024,16).cuda().eval().requires_grad_(False);sae.normalize_decoder_weights_();sae.normalize_decoder=False;saehash=backbone_fingerprint(sae);rows=[];snapshots={};repeats=[];start=time.perf_counter()
    for repetition,layout in enumerate(['serial','padded','equal_length_duplicate']*2):
        seqs=cohort.sequence.tolist() if layout!='equal_length_duplicate' else [cohort.sequence.iloc[0]]*2
        groups=[[s] for s in seqs] if layout=='serial' else [seqs];records=[]
        with torch.no_grad():
            for group in groups:
                batch=prep.get_batch_kwargs(group,device=torch.device('cuda:0'),reverse=False);result=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False);h=get_hidden_state_by_index(result,6);identity=float((forward_with_replaced_hidden_index(model,batch,6,h)-result.logits).abs().max());assert identity==0
                x=(h.float()-mean)/std;encoded=sae(x.reshape(-1,384));rec=encoded['x_hat'].reshape_as(h)*std+mean;patched=forward_with_replaced_hidden_index(model,batch,6,rec)
                for i,seq in enumerate(group):
                    n=len(seq);mask=clm_residue_mask(torch.arange(h.shape[1],device='cuda:0')[None],n);a=(encoded['x_hat'].reshape_as(x)[i:i+1]-x[i:i+1]).square()[mask].mean();kl=aligned_kl(result.logits[i:i+1],patched[i:i+1],mask)
                    native=result.logits[i,1:n+1].float();pred=patched[i,1:n+1].float();targets=batch['labels'][i,2:n+2];nll=torch.nn.functional.cross_entropy(native,targets);pnll=torch.nn.functional.cross_entropy(pred,targets)
                    records.append((h[i,2:n+2].clone(),rec[i,2:n+2].clone(),native.clone(),pred.clone()));rows.append({'layout':layout,'repetition':repetition,'sequence_index':len(records)-1,'residue_targets':n,'mse':float(a),'kl':float(kl),'objective':float(a+.1*kl),'native_nll':float(nll),'patched_nll':float(pnll),'identity':identity})
        if layout in snapshots:repeats.append({'layout':layout,'max_valid_tensor_repeat_difference':max(float((a-b).abs().max()) for old,new in zip(snapshots[layout],records) for a,b in zip(old,new))})
        else:snapshots[layout]=records
    comparisons=[]
    for layout in ['padded','equal_length_duplicate']:
        for i,new in enumerate(snapshots[layout]):
            old=snapshots['serial'][i if layout=='padded' else 0];lp=old[2].log_softmax(-1);lq=new[2].log_softmax(-1)
            comparisons.append({'layout':layout,'sequence_index':i,'native_hidden_relative_L2':float((old[0].float()-new[0].float()).norm()/old[0].float().norm()),'native_hidden_max_abs':float((old[0].float()-new[0].float()).abs().max()),'reconstructed_hidden_relative_L2':float((old[1]-new[1]).norm()/old[1].norm()),'native_logits_max_abs':float((old[2]-new[2]).abs().max()),'patched_logits_max_abs':float((old[3]-new[3]).abs().max()),'KL_native_serial_to_layout':float((lp.exp()*(lp-lq)).sum(-1).mean())})
    assert backbone_fingerprint(model)==fingerprint and backbone_fingerprint(sae)==saehash
    pd.DataFrame(rows).to_csv(OUT/'objective_components.csv',index=False);pd.DataFrame(comparisons).to_csv(OUT/'layout_differences.csv',index=False);pd.DataFrame(repeats).to_csv(OUT/'repeatability.csv',index=False)
    atomic_json(OUT/'result.json',{'status':'PARTIAL','fixed_weights_preserved':True,'backbone_preserved':True,'same_layout_identity':0.,'repeats':repeats,'canonical_choice':'serialsingle-protein pairednative/identity/reconstruction, sameasconventionalevaluation;fixedtargetsupport andresidue-weightedobjective','interpretation':'Differences persisting in equal-lengthduplicate control cannot be attributed solely to padding. Numerical/backend batchlayout dependence remains; no assertionofexactcrosslayout equivalence or relaxedtolerance. Earlier repeatloopprojectionconfound is separatelypreserved.','hardware':hardware,'wall_seconds':time.perf_counter()-start,'no_training':True})
    print(pd.DataFrame(comparisons).to_string(index=False))
if __name__=='__main__':main()
