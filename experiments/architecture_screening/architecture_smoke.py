"""GPU architecture, gradient/checkpoint and measured cost preflight; no production trials."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.training import train_candidate,atomic_checkpoint
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.study_state import atomic_json


def run(output='results/20261209/sprint3/architecture_smoke'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    data=Path('topk_sae/sweeps/optuna_20261209/data').resolve()
    context=EvaluationContext(data,cohort='development')
    atomic_json(output/'protocol_verification.json',context.preflight)
    records=[]
    cases=[(a,w,b,32) for a in ['topk','batchtopk','jumprelu'] for w in [1024,4096,16384] for b in [1024,8192]]
    cases += [(a,16384,8192,128) for a in ['topk','batchtopk','jumprelu']]
    for architecture,width,batch,k in cases:
        case=f'{architecture}_d{width}_b{batch}_k{k}';directory=output/case
        config={'architecture':architecture,'d_in':384,'d_sae':width,'k':k,'batch_size':batch,'lr':3e-4,
                'weight_decay':0.,'training_objective':'reconstruction','seed':42}
        torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
        model,mean,std,training,payload=train_candidate(config,16*batch,data,directory,'cuda:0','smoke-only',context.fingerprint)
        torch.cuda.synchronize();elapsed=time.perf_counter()-begin
        # Full 16-protein development behavior evaluation is needed only once per enabled architecture.
        metrics={}
        if width==1024 and batch==1024:
            metrics,sequence=context.evaluate(model,mean,std);sequence.to_csv(directory/'sequence_metrics.csv',index=False)
        checkpoint=directory/'recovery.pt';size=checkpoint.stat().st_size
        loaded=torch.load(checkpoint,map_location='cuda:0',weights_only=False)
        clone=build_screening_sae(config).to('cuda:0');clone.load_state_dict(loaded['model_state_dict'])
        sample=torch.randn(4,384,device='cuda:0')
        with torch.no_grad():difference=float((model(sample)['x_hat']-clone(sample)['x_hat']).abs().max())
        if difference>1e-6:raise RuntimeError('GPU checkpoint roundtrip failed')
        record={'architecture':architecture,'d_sae':width,'batch_size':batch,'k':k,'optimizer_steps':16,
                'tokens_processed':16*batch,'training_wall_seconds':training['training_wall_seconds'],
                'total_training_call_seconds':elapsed,'training_tokens_per_second':training['training_tokens_per_second'],
                'checkpoint_bytes':size,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),
                'checkpoint_roundtrip_max_abs':difference,'backbone_preserved':context.fingerprint==__import__('analysis.fidelity.numerical_reproducibility',fromlist=['backbone_fingerprint']).backbone_fingerprint(context.model),
                'training_dictionary_utilization':training['training_dictionary_utilization'],
                'training_dead_feature_fraction':training['training_dead_feature_fraction'],**metrics}
        if not record['backbone_preserved']:raise RuntimeError('Backbone fingerprint changed')
        if width==1024 and batch==1024:
            # Retain one validated GPU checkpoint per architecture; cost-only intermediates are redundant.
            checkpoint.rename(directory/'validated_smoke_checkpoint.pt')
        else:checkpoint.unlink()
        atomic_json(directory/'metrics.json',record);records.append(record)
        pd.DataFrame(records).to_csv(output/'resource_measurements.csv',index=False)
        print(f'completed {case}: {training["training_tokens_per_second"]:.1f} tokens/s; peak {record["peak_gpu_memory_bytes"]/2**30:.3f} GiB',flush=True)
        del model,clone,loaded,payload,mean,std,sample;gc.collect();torch.cuda.empty_cache()
    atomic_json(output/'summary.json',{'architectures':['topk','batchtopk','jumprelu'],'gpu_cases_passed':len(records),
        'backbone_preserved':True,'scope':'cost/smoke only; unequal smoke token budgets are not a scientific architecture comparison',
        'behavior_aware_excluded':'No production-validated full-backbone gradient/equal-token accumulation implementation; reconstruction-only search frozen explicitly.'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='results/20261209/sprint3/architecture_smoke')
    run(p.parse_args().output)
