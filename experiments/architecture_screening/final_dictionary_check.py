"""Measure final-snapshot full-corpus dictionary support for two preflight checkpoints."""
from pathlib import Path
import json
import numpy as np
import torch
from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.large_protocol import quality
from topk_sae.sweeps.study_state import atomic_json

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    root=Path('results/20261210/sprint4');output=root/'final_dictionary_check';output.mkdir(exist_ok=True)
    cases={'full_budget_pilot67':root/'budget_diagnostics/pilot67/selected.pt','largest_width_resource_topk':root/'architecture_resources/topk_d32768_b8192_k24/selected.pt'}
    for name,path in cases.items():
        payload=torch.load(path,map_location='cuda:0',weights_only=False);model=build_screening_sae(payload['config']).cuda();model.load_state_dict(payload['model_state_dict'])
        metrics,arrays=evaluate_final_dictionary(model,payload['input_mean'].cuda(),payload['input_std'].cuda(),root/'data')
        atomic_json(output/f'{name}.json',metrics);np.savez_compressed(output/f'{name}.npz',**arrays);print(name,metrics,flush=True)
        del model,payload;torch.cuda.empty_cache()
    full=json.loads((root/'full_validation_pilot67/metrics.json').read_text());training=json.loads((root/'budget_diagnostics/pilot67/training_metrics.json').read_text());final_dictionary=json.loads((output/'full_budget_pilot67.json').read_text())
    atomic_json(root/'full_validation_pilot67/qualification_with_final_dictionary.json',quality({**full,**training,**final_dictionary},33554432))
if __name__=='__main__':main()
