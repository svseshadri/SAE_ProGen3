"""Compare a benign cached sequence to live hidden indices; no nonzero intervention."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
import torch
from scripts.evaluate_reconstruction import (ProGen3ForCausalLM,ProGen3BatchPreparer,get_hidden_state_by_index,
    forward_with_replaced_hidden_index,compute_mean_kl,sequence_nll,load_sae_checkpoint)


def run(output='results/20261209',device='cuda'):
    torch.manual_seed(42);torch.set_num_threads(4)
    frame=pd.read_csv('data/processed/s1a70/s1a70_test.csv')
    sid=int(frame.loc[frame.class_label==0].index[0]);sequence=frame.iloc[sid].sequence
    raw=torch.load('data/embeddings/s1a70_test_layer6_raw.pt',map_location='cpu',mmap=True,weights_only=False)
    cached=raw['activations'][raw['sequence_ids']==sid].float().to(device)
    model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',local_files_only=True,torch_dtype=torch.bfloat16).to(device).eval()
    batch=ProGen3BatchPreparer().get_batch_kwargs([sequence],device=torch.device(device),reverse=False)
    rows=[]
    with torch.inference_mode():
        outputs=model(**batch,return_dict=True,output_hidden_states=True,use_cache=False)
        for index in [6,7]:
            live=outputs.hidden_states[index][0].float()
            rows.append({'sequence_id':sid,'class_label':0,'hidden_tuple_index':index,'zero_based_block_index':index-1,
                'cache_relative_mse':float(((cached-live)**2).mean()/cached.square().mean()),
                'cache_max_absolute_difference':float((cached-live).abs().max()),
                'cache_mean_cosine':float(torch.nn.functional.cosine_similarity(cached,live).mean())})
        hidden=get_hidden_state_by_index(outputs,6)
        logits=forward_with_replaced_hidden_index(model,batch,6,hidden)
        identity={'hidden_index':6,'zero_based_block_index':5,'max_abs_logit_difference':float((outputs.logits-logits).abs().max()),
            'delta_nll':sequence_nll(logits[0],batch['labels'][0],model.config.pad_token_id)-sequence_nll(outputs.logits[0],batch['labels'][0],model.config.pad_token_id),
            'kl':compute_mean_kl(outputs.logits,logits)}
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'layer_alignment_audit.csv',index=False)
    (out/'layer_alignment_metadata.json').write_text(json.dumps({'sequence_id':sid,'accession':frame.iloc[sid].accession,
        'reference':'first stored background sequence, selected by metadata; no nonzero intervention',
        'model':'Profluent-Bio/progen3-112m','revision':'local cached snapshot; see environment metadata',
        'seed':42,'dtype':'bfloat16','device':device,'identity':identity,
        'finding':'Cache/training hidden tuple index 6 differs from legacy causal/reconstruction zero-based block index 6 (hidden tuple index 7).',
        'interpretation':'Legacy identity tests validate patch mechanics, not SAE layer alignment. Historical causal effects use an SAE outside its training representation.'},indent=2))
    print(pd.DataFrame(rows).to_string(index=False));print(identity)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='results/20261209');p.add_argument('--device',default='cuda')
    a=p.parse_args();run(a.output,a.device)
