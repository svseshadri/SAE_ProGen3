"""Largest proposed width smoke tests on the actual indexed benign data."""
from pathlib import Path
import gc,json,time
import pandas as pd
import torch
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.training import train_candidate,atomic_checkpoint
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.study_state import atomic_json

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    root=Path('results/20261210/sprint4/architecture_resources');root.mkdir(exist_ok=True);data=Path('results/20261210/sprint4/data')
    context=EvaluationContext(data,cohort='budget_development',rich_metrics=True);context.cohort=context.cohort.iloc[:8];records=[]
    for architecture in ['topk','batchtopk','jumprelu']:
        for batch,k in [(1024,64),(8192,24)]:
            name=f'{architecture}_d32768_b{batch}_k{k}';directory=root/name;directory.mkdir(exist_ok=True)
            if (directory/'metrics.json').exists():records.append(json.loads((directory/'metrics.json').read_text()));continue
            c={'architecture':architecture,'d_in':384,'d_sae':32768,'k':k,'lr':.001,'batch_size':batch,'weight_decay':0.,'seed':42,'data_seed':42,'training_objective':'reconstruction'}
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            model,mean,std,training,payload=train_candidate(c,batch*16,data,directory,'cuda:0','Sprint4-width-resource-smoke',context.fingerprint)
            metrics,seq=context.evaluate(model,mean,std);seq.to_csv(directory/'sequence_metrics.csv',index=False)
            checkpoint=directory/'selected.pt';atomic_checkpoint(checkpoint,payload)
            saved=torch.load(checkpoint,map_location='cuda:0',weights_only=False);clone=build_screening_sae(saved['config']).cuda();clone.load_state_dict(saved['model_state_dict'])
            fixture=torch.randn(4,384,device='cuda:0')
            with torch.no_grad():difference=float((model(fixture)['x_hat']-clone(fixture)['x_hat']).abs().max())
            assert difference<=1e-6 and metrics['identity_max_abs_logit_difference']==0 and metrics['backbone_preserved']
            record={'architecture':architecture,'d_sae':32768,'batch_size':batch,'k':k,'checkpoint_roundtrip_max_abs':difference,'checkpoint_bytes':checkpoint.stat().st_size,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'total_smoke_wall_seconds':time.perf_counter()-start,**training,**metrics}
            atomic_json(directory/'metrics.json',record);records.append(record)
            (directory/'recovery.pt').unlink(missing_ok=True)
            print(name,record['peak_gpu_memory_bytes']/1024**3,metrics['mean_l0'],flush=True)
            del model,payload,clone,saved;gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(records).to_csv(root/'resource_measurements.csv',index=False)
    atomic_json(root/'scope.json',{'cases_passed':len(records),'data':'actual indexed expanded benign corpus','comparisons':'short resource/gradient/reload/evaluation checks only; unequal smoke budgets not architecture ranking','maximum_width':32768})
if __name__=='__main__':main()
