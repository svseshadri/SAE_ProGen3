"""Common-token-budget reconstruction screening with atomic forensic checkpoints."""
from __future__ import annotations
import csv
import os
from pathlib import Path
import random
import tempfile
import time
import numpy as np
import torch
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.evaluation import CandidateNumerics


class InterruptedTrial(RuntimeError):
    pass


def atomic_checkpoint(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        torch.save(value,temporary)
        with open(temporary,'rb') as stream:os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def checkpoint_payload(model,optimizer,config,mean,std,step,tokens,rng,firing,protocol_hash,backbone_hash):
    return {'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':None,
        'config':config,'input_mean':mean.detach().cpu(),'input_std':std.detach().cpu(),'step':step,'tokens_processed':tokens,
        'rng_numpy':rng.bit_generator.state,'rng_python':random.getstate(),'rng_torch':torch.get_rng_state(),
        'rng_cuda':torch.cuda.get_rng_state_all() if model.decoder.weight.is_cuda else None,
        'training_firing_counts':firing.detach().cpu(),'protocol_hash':protocol_hash,'backbone_fingerprint':backbone_hash,
        'recovery_policy':'interrupted trial retained as terminal failure/prune; no exact within-trial resume claimed'}


def train_candidate(config,token_budget,data_directory,trial_directory,device,protocol_hash,backbone_hash,
                    progress=lambda **kw:None,stop_requested=lambda:False):
    data_directory=Path(data_directory);trial_directory=Path(trial_directory);trial_directory.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);random.seed(42);rng=np.random.default_rng(42)
    model=build_screening_sae(config).to(device)
    norm=torch.load(data_directory/'normalization.pt',map_location=device,weights_only=False)
    mean,std=norm['input_mean'],norm['input_std']
    raw=np.load(data_directory/'train_activations.npy',mmap_mode='r')
    dev=np.load(data_directory/'development_activations.npy',mmap_mode='r')
    calibration=torch.tensor(np.array(raw[:128],copy=True),device=device,dtype=torch.float32)
    model.calibrate_from_training((calibration-mean)/std)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    firing=torch.zeros(model.d_sae,device=device,dtype=torch.long)
    step=0;tokens=0;started=time.perf_counter();last_status=started
    interval=max(config['batch_size'],token_budget//4)
    fields=['optimizer_step','tokens_processed','normalized_reconstruction_mse','loss','mean_l0','gradient_norm','wall_seconds']
    with (trial_directory/'training_history.csv').open('w',newline='') as history,(trial_directory/'validation_history.csv').open('w',newline='') as validation:
        writer=csv.DictWriter(history,fieldnames=fields);writer.writeheader()
        vwriter=csv.DictWriter(validation,fieldnames=['optimizer_step','tokens_processed','development_nmse','development_mean_l0','training_dictionary_utilization']);vwriter.writeheader()
        try:
            while tokens<token_budget:
                if stop_requested():raise InterruptedTrial('Graceful stop requested at activation-token batch boundary')
                indices=rng.integers(len(raw),size=config['batch_size'])
                x=torch.tensor(np.array(raw[indices],copy=True),device=device,dtype=torch.float32)
                x=(x-mean)/std;optimizer.zero_grad(set_to_none=True)
                out=model(x);mse=(out['x_hat']-x).square().mean();loss=mse+out['regularizer']
                if not torch.isfinite(loss):raise CandidateNumerics('Nonfinite training loss')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise CandidateNumerics('Nonfinite SAE gradients')
                gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step();model.update_sparsity_controller(out['l0'])
                firing+=(out['z']>0).sum(0)
                step+=1;tokens+=config['batch_size']
                now=time.perf_counter()
                if step==1 or tokens%max(config['batch_size'],token_budget//32)==0 or tokens==token_budget or now-last_status>10:
                    record={'optimizer_step':step,'tokens_processed':tokens,'normalized_reconstruction_mse':float(mse),
                            'loss':float(loss),'mean_l0':float(out['l0']),'gradient_norm':float(gradient),'wall_seconds':now-started}
                    writer.writerow(record);history.flush();progress(**record);last_status=now
                if tokens%interval==0 or tokens==token_budget:
                    with torch.no_grad():
                        sample=torch.tensor(np.array(dev,copy=True),device=device,dtype=torch.float32)
                        sample=(sample-mean)/std;check=model(sample)
                        dev_nmse=float((check['x_hat']-sample).square().mean()/sample.square().mean().clamp_min(1e-8))
                        vwriter.writerow({'optimizer_step':step,'tokens_processed':tokens,'development_nmse':dev_nmse,
                            'development_mean_l0':float(check['l0']),'training_dictionary_utilization':float((firing>0).float().mean())})
                        validation.flush()
                    atomic_checkpoint(trial_directory/'recovery.pt',checkpoint_payload(model,optimizer,config,mean,std,step,tokens,rng,firing,protocol_hash,backbone_hash))
            elapsed=time.perf_counter()-started
        except BaseException:
            atomic_checkpoint(trial_directory/'recovery.pt',checkpoint_payload(model,optimizer,config,mean,std,step,tokens,rng,firing,protocol_hash,backbone_hash))
            raise
    del out,x,calibration
    metrics={'tokens_processed':tokens,'effective_batch_size':config['batch_size'],'optimizer_steps':step,
             'epoch_equivalents':tokens/len(raw),'training_wall_seconds':elapsed,'training_tokens_per_second':tokens/elapsed,
             'training_dictionary_utilization':float((firing>0).float().mean()),'training_dead_feature_fraction':float((firing==0).float().mean())}
    return model,mean,std,metrics,checkpoint_payload(model,optimizer,config,mean,std,step,tokens,rng,firing,protocol_hash,backbone_hash)
