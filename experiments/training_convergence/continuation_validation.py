"""Short real-corpus same-device restore validation, not extended finalist training."""
from pathlib import Path
import copy,gc,json,time
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.continuation import RestorableTrainer,maximum_state_difference,preserve_rng,sha256_file
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.study_state import atomic_json

OUT=Path('results/20261211/sprint5/continuation_validation');DATA=Path('results/20261210/sprint4/data')

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    out=OUT/'gpu_actual140';out.mkdir(exist_ok=True)
    protocol={'source_trial':140,'source_tokens':33554432,'additional_steps':16,'interrupt_after_steps':8,
      'train_parameter_max_abs_tolerance':1e-6,'optimizer_max_abs_tolerance':1e-6,'sampling_counters_controller_exact':True,
      'behavioral_NLL_max_abs_tolerance':1e-5,'evaluation':'four fixed development proteins, same-process paired native/identity; no final data',
      'scope':'Short optimizer-state validation from actual saved screening snapshot; no claim of pre-evaluation historical trajectory or cross-process backbone equality.'}
    atomic_json(out/'prespecified_validation.json',protocol)
    context=EvaluationContext(DATA,cohort='budget_development');context.cohort=context.cohort.iloc[:4]
    data=IndexedActivationCache(DATA/'train_index.csv');norm=torch.load(DATA/'normalization.pt',weights_only=False)
    source=Path('topk_sae/sweeps/optuna_20261210_large_corpus/checkpoints/trial_0140.pt');source_sha=sha256_file(source)
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    uninterrupted=RestorableTrainer.restore(torch.load(source,map_location='cpu',weights_only=False),len(data),'cuda:0',norm['input_mean'],norm['input_std'])
    original_config=copy.deepcopy(uninterrupted.config);records=[uninterrupted.advance(data,True) for _ in range(16)]
    uninterrupted.save(out/'uninterrupted.pt','sprint5_restore_validation',context.fingerprint)
    with preserve_rng():
        model=uninterrupted.evaluation_clone();metrics,seq=context.evaluate(model,uninterrupted.mean,uninterrupted.std)
        seq.to_csv(out/'uninterrupted_sequences.csv',index=False);del model
    atomic_json(out/'uninterrupted_behavior.json',metrics)
    del uninterrupted;gc.collect();torch.cuda.empty_cache()
    interrupted=RestorableTrainer.restore(torch.load(source,map_location='cpu',weights_only=False),len(data),'cuda:0',norm['input_mean'],norm['input_std'])
    actual=[interrupted.advance(data,True) for _ in range(8)];interrupted.save(out/'interrupted.pt','sprint5_restore_validation',context.fingerprint)
    del interrupted;gc.collect();torch.cuda.empty_cache()
    restored=RestorableTrainer.restore(torch.load(out/'interrupted.pt',map_location='cpu',weights_only=False),len(data),'cuda:0',norm['input_mean'],norm['input_std'])
    actual.extend(restored.advance(data,True) for _ in range(8));restored.save(out/'restored.pt','sprint5_restore_validation',context.fingerprint)
    with preserve_rng():
        clone=restored.evaluation_clone();restored_metrics,seq=context.evaluate(clone,restored.mean,restored.std);seq.to_csv(out/'restored_sequences.csv',index=False)
    atomic_json(out/'restored_behavior.json',restored_metrics)
    a=torch.load(out/'uninterrupted.pt',map_location='cpu',weights_only=False);b=torch.load(out/'restored.pt',map_location='cpu',weights_only=False)
    differences={key:maximum_state_difference(a[key],b[key]) for key in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda']}
    sample_match=all(np.array_equal(x['indices'],y['indices']) for x,y in zip(records,actual));lossdiff=max(abs(x['loss']-y['loss']) for x,y in zip(records,actual))
    behavior_diff=abs(metrics['relative_delta_nll_pct']-restored_metrics['relative_delta_nll_pct']);nll_diff=abs(metrics['patched_nll']-restored_metrics['patched_nll'])
    assert sample_match and differences['model_state_dict']<=1e-6 and differences['optimizer_state_dict']<=1e-6 and nll_diff<=1e-5
    assert all(differences[key]==0 for key in ['coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda'])
    assert a['step']==b['step']==8192+16 and a['tokens_processed']==b['tokens_processed']==33554432+16*4096
    assert original_config==a['config']==b['config'] and source_sha==sha256_file(source)
    for name,rows in [('uninterrupted',records),('restored',actual)]:
        pd.DataFrame([{k:v for k,v in r.items() if k!='indices'} for r in rows]).to_csv(out/f'{name}_training.csv',index=False)
    atomic_json(out/'validation_result.json',{'status':'PASS','source_checkpoint_sha256':source_sha,'differences':differences,'sample_indices_exact':sample_match,
      'max_loss_difference':lossdiff,'same_process_patched_nll_difference':nll_diff,'same_process_relative_nll_difference_pp':behavior_diff,
      'final_tokens':a['tokens_processed'],'final_steps':a['step'],'wall_seconds':time.perf_counter()-start,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),
      'identity_uninterrupted':metrics['identity_max_abs_logit_difference'],'identity_restored':restored_metrics['identity_max_abs_logit_difference'],
      'source_snapshot_not_modified':True,'long_convergence_executed':False,'scope':protocol['scope']})
    print(json.dumps(json.loads((out/'validation_result.json').read_text()),indent=2),flush=True)
if __name__=='__main__':main()
