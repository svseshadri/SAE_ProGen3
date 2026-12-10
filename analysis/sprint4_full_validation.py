"""One frozen full-budget candidate on the new sweep-validation cohort, not final data."""
from pathlib import Path
import time,json
import numpy as np
import torch
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.study_state import atomic_json

def main():
    out=Path('results/20261210/sprint4/full_validation_pilot67');out.mkdir(exist_ok=True)
    if (out/'metrics.json').exists():return
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    context=EvaluationContext('results/20261210/sprint4/data',rich_metrics=True)
    checkpoint=torch.load('results/20261210/sprint4/budget_diagnostics/pilot67/selected.pt',map_location='cuda:0',weights_only=False)
    model=build_screening_sae(checkpoint['config']).cuda();model.load_state_dict(checkpoint['model_state_dict'])
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    metrics,rows=context.evaluate(model,checkpoint['input_mean'].cuda(),checkpoint['input_std'].cuda())
    metrics.update(full_validation_wall_seconds=time.perf_counter()-start,peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
        scope='Exploratory prespecified pilot67 configuration, final33,554,432-token checkpoint, expanded256-sequence sweep validation. Not reserved final/external confirmation; not a production trial.')
    atomic_json(out/'metrics.json',metrics);rows.to_csv(out/'sequence_metrics.csv',index=False)
    np.savez_compressed(out/'dictionary_diagnostics.npz',**context.last_diagnostics);atomic_json(out/'protocol_verification.json',context.preflight)
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
