"""Cache/live audit and prespecified expanded-data behavioral learning curves."""
from pathlib import Path
import json,gc,time
import pandas as pd
import torch
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.training import train_candidate,atomic_checkpoint
from topk_sae.sweeps.study_state import atomic_json

DATA=Path('results/20261210/sprint4/data')
OUT=Path('results/20261210/sprint4/budget_diagnostics')
CHECKPOINTS=[4194304,8388608,16777216,33554432]

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    pieces=[]
    for name in ['train','development','validation']:
        f=pd.read_csv(DATA/f'{name}_cohort.csv');pieces.append(f.groupby('family',sort=True).head(1).sample(n=min(12,f.family.nunique()),random_state=42))
    pd.concat(pieces).to_csv(DATA/'cache_probe_cohort.csv',index=False)
    # Development-only behavioral curves. Never access reserved final outcomes.
    dev=pd.read_csv(DATA/'development_cohort.csv').groupby('family',sort=True).head(1).sample(n=32,random_state=42)
    dev.to_csv(DATA/'budget_development_cohort.csv',index=False)
    context=EvaluationContext(DATA,cohort='cache_probe');atomic_json(OUT/'expanded_cache_live_validation.json',context.preflight)
    context.cohort=dev;context.cohort_name='budget_development'
    original=Path('topk_sae/sweeps/optuna_20261209');frame=pd.read_csv(original/'trials.csv')
    best_batch=int(frame.loc[frame.architecture.eq('batchtopk')].sort_values('relative_delta_nll_pct').trial_number.iloc[0])
    cases=[('pilot67',67),('best_batch',best_batch),('best_jump',68)]
    settings=[]
    for name,number in cases:
        config=json.loads((original/'trials'/f'trial_{number:04d}'/'config.json').read_text())
        config.update(data_seed=42,behavioral_checkpoints=CHECKPOINTS)
        settings.append({'name':name,'source_trial':number,'config':config})
    atomic_json(OUT/'prespecified_configurations.json',{'checkpoints':CHECKPOINTS,'evaluation_partition':'32 fixed development sequences/clusters','candidate_configs':settings,'selection':'pilot-informed before expanded-data candidate outcomes'})
    all_rows=[]
    for case in settings:
        name=case['name'];directory=OUT/name;directory.mkdir(exist_ok=True)
        if (directory/'completed_metrics.json').exists():
            all_rows.extend(json.loads((directory/'completed_metrics.json').read_text()));continue
        rows=[];torch.cuda.reset_peak_memory_stats()
        def evaluate(model,mean,std,tokens):
            metrics,per_sequence=context.evaluate(model,mean,std)
            metrics.update(tokens_processed=tokens,case=name,source_trial=case['source_trial'])
            atomic_json(directory/f'behavior_{tokens}.json',metrics);per_sequence.to_csv(directory/f'sequences_{tokens}.csv',index=False)
            rows.append(metrics);print(name,tokens,metrics['relative_delta_nll_pct'],metrics['kl_base_to_patched'],flush=True)
        model,mean,std,training,payload=train_candidate(case['config'],CHECKPOINTS[-1],DATA,directory,'cuda:0','Sprint4-expanded-budget',context.fingerprint,checkpoint_callback=evaluate)
        training['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated();atomic_json(directory/'training_metrics.json',training)
        atomic_checkpoint(directory/'selected.pt',payload);(directory/'recovery.pt').unlink(missing_ok=True)
        atomic_json(directory/'completed_metrics.json',rows);all_rows.extend(rows)
        del model,payload;gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(all_rows).to_csv(OUT/'behavioral_learning_curves.csv',index=False)
    atomic_json(OUT/'scope.json',{'screening_budget_status':'32M candidate; freeze only after actual curve review','behavioral_checkpoints':CHECKPOINTS,'final_outcomes_accessed':False,'new_extraction':0})
if __name__=='__main__':main()
