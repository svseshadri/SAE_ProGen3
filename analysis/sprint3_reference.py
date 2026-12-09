"""Measure contextual historical SAE L0 under each frozen screening cohort."""
import json
from pathlib import Path
import torch
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.study_state import atomic_json
from scripts.evaluate_reconstruction import load_sae_checkpoint

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    root=Path('topk_sae/sweeps/optuna_20261209').resolve()
    model,meta=load_sae_checkpoint('results/topk_sae_layer6_d4096_k32_run1/best.pt','cuda:0')
    for cohort,destination in [('validation',root),('development',Path('results/20261209/sprint3/mini_study'))]:
        context=EvaluationContext(root/'data',cohort=cohort)
        metrics,rows=context.evaluate(model,meta['input_mean'].to('cuda:0'),meta['input_std'].to('cuda:0'))
        metrics['interpretation']='Context only: historical SAE trained on mixed domain, different normalization/budget; not a matched architecture comparison.'
        atomic_json(destination/'historical_reference.json',metrics)
        rows.to_csv(destination/'historical_reference_sequences.csv',index=False)
        del context;torch.cuda.empty_cache()
if __name__=='__main__':main()
