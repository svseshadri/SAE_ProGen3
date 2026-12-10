"""Prespecified seed replications on the frozen pilot dataset, never its database."""
import json,time,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.training import train_candidate,atomic_checkpoint
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.study_state import atomic_json

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    root=Path('results/20261210/sprint4/replications');root.mkdir(exist_ok=True)
    selection=json.loads(Path('results/20261210/sprint4/pilot_analysis/pilot_candidate_selection.json').read_text())
    original=Path('topk_sae/sweeps/optuna_20261209');context=EvaluationContext(original/'data');rows=[]
    for chosen in selection['candidates']:
        number=chosen['source_trial'];metrics=json.loads((original/'trials'/f'trial_{number:04d}'/'metrics.json').read_text())
        rows.append({'source_trial':number,'seed':42,'data_seed':42,'kind':'historical reference',**metrics})
        for seed in chosen['new_init_seeds']:
            directory=root/f'trial{number}_seed{seed}';directory.mkdir(exist_ok=True)
            if (directory/'metrics.json').exists():
                metrics=json.loads((directory/'metrics.json').read_text());rows.append({'source_trial':number,'seed':seed,'data_seed':42,'kind':'new replication',**metrics});continue
            config={**chosen['configuration'],'seed':seed,'data_seed':42};atomic_json(directory/'config.json',config)
            torch.cuda.reset_peak_memory_stats()
            model,mean,std,training,payload=train_candidate(config,4194304,original/'data',directory,'cuda:0','Sprint4-pilot-replication',context.fingerprint)
            metrics,sequences=context.evaluate(model,mean,std);metrics.update(training);metrics['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated()
            atomic_json(directory/'metrics.json',metrics);sequences.to_csv(directory/'sequence_metrics.csv',index=False)
            payload['metrics']=metrics;atomic_checkpoint(directory/'selected.pt',payload)
            (directory/'recovery.pt').unlink(missing_ok=True)
            rows.append({'source_trial':number,'seed':seed,'data_seed':42,'kind':'new replication',**metrics})
            print(number,seed,metrics['relative_delta_nll_pct'],flush=True)
            del model,payload;gc.collect();torch.cuda.empty_cache()
    frame=pd.DataFrame(rows);frame.to_csv(root/'replication_metrics.csv',index=False)
    summary=frame.groupby('source_trial').agg(n_init_seeds=('seed','nunique'),mean_degradation=('relative_delta_nll_pct','mean'),sd_degradation=('relative_delta_nll_pct','std'),min_degradation=('relative_delta_nll_pct','min'),max_degradation=('relative_delta_nll_pct','max'),mean_kl=('kl_base_to_patched','mean'))
    summary.to_csv(root/'between_seed_summary.csv');atomic_json(root/'protocol_verification.json',context.preflight)
if __name__=='__main__':main()
