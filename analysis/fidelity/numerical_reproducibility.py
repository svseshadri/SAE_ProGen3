"""Controlled independent-process ProGen-3 numerical preflight (benign references)."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def tensor_fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(-1).view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def backbone_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode()); digest.update(str(tensor.dtype).encode()); digest.update(str(list(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().view(-1).view(__import__('torch').uint8).numpy().tobytes())
    return digest.hexdigest()


def worker(output, precision, order, deterministic, padded):
    import torch
    import pandas as pd
    from scripts.evaluate_reconstruction import (ProGen3ForCausalLM, ProGen3BatchPreparer, load_sae_checkpoint,
        get_hidden_state_by_index, forward_with_replaced_hidden_index)
    from analysis.fidelity.autoregressive_metrics import clm_residue_mask
    from analysis.fidelity.fidelity_metrics import behavior_metrics
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    meta = {'precision':precision, 'load_order':order, 'deterministic_algorithms':deterministic, 'padded_batch':padded,
            'torch':torch.__version__, 'torch_cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(0),
            'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'), 'TF32_matmul':False,'TF32_cudnn':False,
            'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG'), 'seed':42}
    try:
        if order == 'sae_first':
            retained_sae, _ = load_sae_checkpoint('results/topk_sae_layer6_d4096_k32_run1/best.pt','cuda:0')
        model = ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',
            revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,
            torch_dtype=torch.bfloat16 if precision=='bf16' else torch.float32).to('cuda:0').eval()
        model.requires_grad_(False)
        meta['parameter_fingerprint_before'] = backbone_fingerprint(model)
        meta['config'] = model.config.to_dict(); meta['model_eval']=not model.training
        frame = pd.read_csv('data/processed/s1a70/s1a70_test.csv')
        sequences = [frame.iloc[2693].sequence]
        if padded: sequences.append(frame.iloc[2701].sequence)
        preparer = ProGen3BatchPreparer()
        batch = preparer.get_batch_kwargs(sequences,device=torch.device('cuda:0'),reverse=False)
        meta['batch']={key:{'shape':list(value.shape),'dtype':str(value.dtype),'sha256':tensor_fingerprint(value),
                           'values':value.cpu().tolist()} for key,value in batch.items()}
        meta['tokenizer_sha256']=hashlib.sha256(preparer.tokenizer.to_str().encode()).hexdigest()
        meta['attention_mask']='No separate attention_mask in this ProGen-3 batch contract; causal attention, position_ids and sequence_ids recorded.'
        mask=clm_residue_mask(torch.arange(batch['input_ids'].shape[1],device='cuda:0')[None],
                              torch.tensor([len(s) for s in sequences],device='cuda:0')[:,None])
        rows=[]; saved=[]; reference=None
        with torch.inference_mode():
            for iteration in range(5):
                torch.cuda.synchronize(); start=time.perf_counter()
                outputs=model(**batch,output_hidden_states=True,return_dict=True,use_cache=False)
                torch.cuda.synchronize(); elapsed=time.perf_counter()-start
                if reference is None:reference=outputs.logits.detach().clone()
                # Evaluate the affected sequence only, even in the padded batch.
                metric,_=behavior_metrics(reference[:1],outputs.logits[:1],batch['labels'][:1],mask[:1])
                rows.append({'iteration':iteration,'seconds':elapsed,**metric,
                             'mean_abs_logit_difference':float((outputs.logits[:1].float()-reference[:1].float()).abs().mean())})
                saved.append(outputs.logits[0,:len(sequences[0])+4].float().cpu())
            hidden=get_hidden_state_by_index(outputs,6)
            patched=forward_with_replaced_hidden_index(model,batch,6,hidden)
            meta['same_run_identity_max_abs_logits']=float((outputs.logits.float()-patched.float()).abs().max())
        meta['parameter_fingerprint_after']=backbone_fingerprint(model)
        meta['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated()
        meta['status']='PASS' if meta['same_run_identity_max_abs_logits']==0 and meta['parameter_fingerprint_before']==meta['parameter_fingerprint_after'] else 'FAIL'
        torch.save({'logits':torch.stack(saved),'labels':batch['labels'][0,:len(sequences[0])+4].cpu(),
                    'residue_mask':mask[0,:len(sequences[0])+4].cpu()},output/'forward_samples.pt')
        pd.DataFrame(rows).to_csv(output/'same_process_repeats.csv',index=False)
    except Exception:
        meta['status']='UNSUPPORTED_OR_FAILED'; meta['exception']=traceback.format_exc()
        print(meta['exception'],file=sys.stderr)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2,default=str))
    print(json.dumps({key:meta.get(key) for key in ['status','precision','load_order','same_run_identity_max_abs_logits']}))


def orchestrate(output, gpu):
    import pandas as pd
    import torch
    from analysis.fidelity.fidelity_metrics import behavior_metrics
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cases=[('bf16_bare_a','bf16','bare',False,False),('bf16_bare_b','bf16','bare',False,False),
           ('bf16_sae_first','bf16','sae_first',False,False),('bf16_padded','bf16','bare',False,True),
           ('bf16_deterministic_a','bf16','bare',True,False),('bf16_deterministic_b','bf16','bare',True,False),
           ('fp32','fp32','bare',True,False)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
    for name,precision,order,deterministic,padded in cases:
        directory=output/name
        if (directory/'metadata.json').exists():continue
        command=[sys.executable,'-m','analysis.fidelity.numerical_reproducibility','--worker','--output',str(directory),
                 '--precision',precision,'--order',order]
        if deterministic:command.append('--deterministic')
        if padded:command.append('--padded')
        with (output/f'{name}.log').open('w') as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    reference=torch.load(output/'bf16_bare_a/forward_samples.pt',weights_only=False)
    rows=[]
    for name,*_ in cases:
        meta=json.loads((output/name/'metadata.json').read_text())
        if meta['status']!='PASS':
            rows.append({'case':name,'status':meta['status']});continue
        value=torch.load(output/name/'forward_samples.pt',weights_only=False)
        metric,_=behavior_metrics(reference['logits'][:1],value['logits'][:1],reference['labels'][None],reference['residue_mask'][None])
        rows.append({'case':name,'status':'PASS','backbone_fingerprint':meta['parameter_fingerprint_before'],
                     'tokenizer_fingerprint':meta['tokenizer_sha256'],
                     'mean_abs_logit_difference':float((reference['logits'][0]-value['logits'][0]).abs().mean()),**metric,
                     'strict_NLL_1e6_pass':abs(metric['delta_nll'])<=1e-6})
    pd.DataFrame(rows).to_csv(output/'cross_process_comparisons.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='results/20261209/sprint3/reproducibility')
    p.add_argument('--gpu',default='GPU-b7d60129-3c7c-be12-1d8b-000380b07136');p.add_argument('--worker',action='store_true')
    p.add_argument('--precision',default='bf16');p.add_argument('--order',default='bare');p.add_argument('--deterministic',action='store_true');p.add_argument('--padded',action='store_true')
    a=p.parse_args()
    if a.worker:worker(a.output,a.precision,a.order,a.deterministic,a.padded)
    else:orchestrate(a.output,a.gpu)
