"""Prespecified short equal-token/equal-update controls; no convergence claims."""
from pathlib import Path
import json,time,gc,hashlib
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.continuation import RestorableTrainer,preserve_rng
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.sweeps.evaluation import EvaluationContext
from topk_sae.sweeps.dictionary_quality import evaluate_final_dictionary
from topk_sae.sweeps.study_state import atomic_json,canonical_hash

OUT=Path('results/20261211/sprint5/optimizer_step_controls');DATA=Path('results/20261210/sprint4/data')

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    design=json.loads((OUT/'design.json').read_text());context=EvaluationContext(DATA,cohort='budget_development',rich_metrics=True);context.cohort=context.cohort.iloc[:8]
    source=json.loads(Path('topk_sae/sweeps/optuna_20261210_large_corpus/trials/trial_0140/config.json').read_text());raw=IndexedActivationCache(DATA/'train_index.csv');norm=torch.load(DATA/'normalization.pt',weights_only=False)
    rows=[]
    for condition in design['conditions']:
        directory=OUT/condition['name'];directory.mkdir(exist_ok=True)
        c={**source,'batch_size':condition['batch_size']};trainer=RestorableTrainer.fresh(c,raw,norm['input_mean'],norm['input_std'],'cuda:0')
        trainer.provenance={'kind':'fresh short optimizer-step control','source_hyperparameter_trial':140,'source_checkpoint_continued':False}
        sample_hash=hashlib.sha256();records=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        for _ in range(condition['updates']):
            record=trainer.advance(raw,True);sample_hash.update(record.pop('indices').tobytes());records.append(record)
        train_seconds=time.perf_counter()-start;trainer.save(directory/'selected.pt',canonical_hash(design),context.fingerprint)
        with preserve_rng():
            clone=trainer.evaluation_clone();dictionary,arrays=evaluate_final_dictionary(clone,trainer.mean,trainer.std,DATA)
            metrics,seq=context.evaluate(clone,trainer.mean,trainer.std)
        seq.to_csv(directory/'sequence_metrics.csv',index=False);np.savez_compressed(directory/'final_dictionary.npz',**arrays)
        metrics.update(dictionary);metrics.update(condition=condition['name'],batch_size=c['batch_size'],optimizer_updates=trainer.step_count,processed_tokens=trainer.tokens,
            unique_tokens_encountered=trainer.coverage.unique_tokens_encountered,gradient_clipping_fraction=trainer.clipped_steps/trainer.step_count,
            training_wall_seconds=train_seconds,tokens_per_second=trainer.tokens/train_seconds,peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            sample_stream_sha256=sample_hash.hexdigest(),microbatch_size=c['batch_size'],gradient_accumulation=1,scope='fresh,short,development-only local control; not converged performance')
        assert trainer.tokens==condition['tokens'];atomic_json(directory/'metrics.json',metrics);pd.DataFrame(records).to_csv(directory/'training_history.csv',index=False);rows.append(metrics)
        print(condition['name'],metrics['relative_delta_nll_pct'],flush=True);del trainer,clone;gc.collect();torch.cuda.empty_cache()
    f=pd.DataFrame(rows);f.to_csv(OUT/'control_results.csv',index=False)
    assert rows[0]['sample_stream_sha256']==rows[1]['sample_stream_sha256']
    atomic_json(OUT/'contrast_validation.json',{'status':'PASS','equal_token_sample_stream_exact':True,'equal_token_conditions':[design['conditions'][0],design['conditions'][1]],
        'equal_update_conditions':[design['conditions'][0],design['conditions'][2]],'token_exposure_ratio_equal_updates':4.,'shared_init_seed':42,'shared_data_seed':42,
        'interpretation':'Equal-token contrasts vary update count; equal-update contrasts vary token exposure. Neither is a converged architecture or batch ranking.'})
if __name__=='__main__':main()
