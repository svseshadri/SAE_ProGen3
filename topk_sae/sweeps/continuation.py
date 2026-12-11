"""Isolated restorable reconstruction trainer; historical screening code is unchanged.

Restores the actual saved snapshot, not an inferred pre-evaluation model. Metrics
must run on clones with RNG preservation because forward() projects decoder weights.
"""
from __future__ import annotations
import copy,hashlib,random
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.dataset.indexed_cache import CoverageSampler
from topk_sae.sweeps.training import checkpoint_payload,atomic_checkpoint
from topk_sae.sweeps.evaluation import CandidateNumerics

REQUIRED={'model_state_dict','optimizer_state_dict','config','input_mean','input_std','step','tokens_processed','rng_numpy','rng_python','rng_torch','rng_cuda','training_firing_counts','coverage_sampler','protocol_hash','backbone_fingerprint'}

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8388608),b''):h.update(block)
    return h.hexdigest()

@contextmanager
def preserve_rng():
    python=random.getstate();numpy=np.random.get_state();cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:yield
    finally:
        random.setstate(python);np.random.set_state(numpy);torch.set_rng_state(cpu)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)

def validate_payload(payload,corpus_tokens):
    missing=REQUIRED-set(payload)
    if missing:raise ValueError(f'Incomplete continuation payload: {sorted(missing)}')
    c=payload['config'];coverage=payload['coverage_sampler'];tokens=int(payload['tokens_processed']);step=int(payload['step'])
    if c.get('training_objective','reconstruction')!='reconstruction':raise ValueError('Unsupported continuation objective')
    if c.get('learning_rate_schedule','constant')!='constant' or payload.get('scheduler_state_dict') is not None:raise ValueError('Only saved constant schedule validated')
    if tokens!=step*c['batch_size'] or tokens<0:raise ValueError('Token/optimizer-step accounting mismatch')
    if coverage['n']!=corpus_tokens or coverage['processed']!=tokens:raise ValueError('Coverage population/token mismatch')
    order=np.asarray(coverage['order']);cursor=coverage['offset'];epochs=coverage['epochs']
    if not 0<=cursor<corpus_tokens or epochs<0 or epochs*corpus_tokens+cursor!=tokens:raise ValueError('Invalid coverage cursor/epoch state')
    if order.shape!=(corpus_tokens,) or not np.array_equal(np.sort(order),np.arange(corpus_tokens)):raise ValueError('Invalid coverage permutation')
    if tuple(payload['training_firing_counts'].shape)!=(c['d_sae'],):raise ValueError('Firing-count shape mismatch')
    if tuple(payload['input_mean'].shape)!=(c['d_in'],) or tuple(payload['input_std'].shape)!=(c['d_in'],):raise ValueError('Normalization shape mismatch')
    if not torch.isfinite(payload['input_mean']).all() or not torch.isfinite(payload['input_std']).all() or not (payload['input_std']>0).all():raise ValueError('Invalid normalization')
    if not payload['optimizer_state_dict']['param_groups']:raise ValueError('Missing optimizer groups')
    if any(group['lr']!=c['lr'] or group['weight_decay']!=c['weight_decay'] for group in payload['optimizer_state_dict']['param_groups']):raise ValueError('Optimizer/config mismatch')
    return {'tokens':tokens,'step':step,'coverage_epochs':epochs,'coverage_cursor':cursor,'constant_schedule':True,
      'historical_diagnostic_gaps':'Original payload lacks explicit model mode/seen bitmap/clipped-step count; current architectures use explicit train mode, exact coverage reconstructs unique exposure, historical clipping count is recoverable from saved fraction where present.'}

class RestorableTrainer:
    def __init__(self,config,corpus_tokens,mean,std,device='cpu'):
        self.config=copy.deepcopy(config);self.device=torch.device(device);self.corpus_tokens=corpus_tokens
        seed=config.get('seed',42);random.seed(seed);torch.manual_seed(seed)
        self.model=build_screening_sae(config).to(self.device).train();self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
        self.mean=mean.detach().to(self.device).clone();self.std=std.detach().to(self.device).clone()
        self.coverage=CoverageSampler(corpus_tokens,config.get('data_seed',42));self.rng=np.random.default_rng(config.get('data_seed',42))
        self.firing=torch.zeros(config['d_sae'],device=self.device,dtype=torch.long);self.step_count=0;self.tokens=0;self.clipped_steps=0;self.provenance={}

    @classmethod
    def fresh(cls,config,raw,mean,std,device='cpu'):
        obj=cls(config,len(raw),mean,std,device)
        with torch.no_grad():
            calibration=torch.tensor(np.array(raw[:128],copy=True),device=obj.device,dtype=torch.float32)
            obj.model.calibrate_from_training((calibration-obj.mean)/obj.std)
        return obj

    @classmethod
    def restore(cls,payload,corpus_tokens,device='cpu',expected_mean=None,expected_std=None):
        validate_payload(payload,corpus_tokens)
        if expected_mean is not None and not torch.equal(payload['input_mean'].cpu(),expected_mean.cpu()):raise ValueError('Frozen normalization mean mismatch')
        if expected_std is not None and not torch.equal(payload['input_std'].cpu(),expected_std.cpu()):raise ValueError('Frozen normalization std mismatch')
        obj=cls(payload['config'],corpus_tokens,payload['input_mean'],payload['input_std'],device)
        obj.model.load_state_dict(payload['model_state_dict'],strict=True)
        # Deep copy prevents CPU optimizer tensors aliasing a caller's saved payload.
        obj.optimizer.load_state_dict(copy.deepcopy(payload['optimizer_state_dict']))
        obj.coverage.load_state_dict(copy.deepcopy(payload['coverage_sampler']));obj.rng.bit_generator.state=copy.deepcopy(payload['rng_numpy'])
        obj.firing=payload['training_firing_counts'].to(obj.device).clone();obj.step_count=int(payload['step']);obj.tokens=int(payload['tokens_processed'])
        if 'clipped_steps' in payload:obj.clipped_steps=int(payload['clipped_steps'])
        else:obj.clipped_steps=int(round(payload.get('metrics',{}).get('gradient_clipping_fraction',0.)*obj.step_count))
        obj.provenance=copy.deepcopy(payload.get('continuation_provenance',{}))
        obj.model.train()
        # Restore global RNG LAST, after constructors and loading/controller initialization.
        random.setstate(payload['rng_python']);torch.set_rng_state(payload['rng_torch'].cpu())
        if obj.device.type=='cuda':
            if payload['rng_cuda'] is None or len(payload['rng_cuda'])!=torch.cuda.device_count():raise ValueError('CUDA RNG visibility/state mismatch')
            torch.cuda.set_rng_state_all([state.cpu() for state in payload['rng_cuda']])
        elif payload['rng_cuda'] is not None:obj.provenance['device_transfer_warning']='CUDA-source checkpoint restored on CPU for metadata/testing only; no cross-device trajectory equality claim'
        return obj

    def advance(self,raw,return_indices=False):
        if len(raw)!=self.corpus_tokens:raise ValueError('Frozen corpus changed')
        indices=self.coverage.next(self.config['batch_size'])
        x=torch.tensor(np.array(raw[indices],copy=True),dtype=torch.float32,device=self.device);x=(x-self.mean)/self.std
        self.optimizer.zero_grad(set_to_none=True);output=self.model(x);mse=(output['x_hat']-x).square().mean();loss=mse+output['regularizer']
        if not torch.isfinite(loss):raise CandidateNumerics('Nonfinite continued reconstruction loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):raise CandidateNumerics('Nonfinite continued SAE gradients')
        gradient=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0)
        self.clipped_steps+=int(float(gradient)>1.);self.optimizer.step();self.model.update_sparsity_controller(output['l0']);self.firing+=(output['z']>0).sum(0)
        self.step_count+=1;self.tokens+=self.config['batch_size']
        record={'optimizer_step':self.step_count,'tokens_processed':self.tokens,'loss':float(loss),'normalized_reconstruction_mse':float(mse),
           'mean_l0':float(output['l0']),'gradient_norm':float(gradient),'learning_rate':self.optimizer.param_groups[0]['lr'],
           'unique_tokens_encountered':self.coverage.unique_tokens_encountered,'coverage_epochs':self.coverage.epochs,
           'sample_indices_sha256':hashlib.sha256(indices.tobytes()).hexdigest()}
        if return_indices:record['indices']=indices.copy()
        return record

    def payload(self,protocol_hash,backbone_hash):
        p=checkpoint_payload(self.model,self.optimizer,self.config,self.mean,self.std,self.step_count,self.tokens,self.rng,self.firing,protocol_hash,backbone_hash)
        p.update(coverage_sampler=copy.deepcopy(self.coverage.state_dict()),clipped_steps=self.clipped_steps,model_training=self.model.training,
            continuation_provenance=copy.deepcopy(self.provenance),checkpoint_schema='sprint5_optimizer_boundary_v1',
            recovery_policy='validated exact training-state restoration within measured same-device scope; no cross-process backbone bitwise claim')
        return p

    def save(self,path,protocol_hash,backbone_hash):
        atomic_checkpoint(path,self.payload(protocol_hash,backbone_hash))

    def evaluation_clone(self):
        with preserve_rng():
            model=build_screening_sae(self.config).to(self.device);model.load_state_dict(self.model.state_dict(),strict=True);model.eval()
        return model


def maximum_state_difference(a,b):
    """Exact keys/shapes/counters plus maximum tensor/numeric difference."""
    if isinstance(a,torch.Tensor):
        if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('Tensor metadata mismatch')
        return float((a.detach().cpu().double()-b.detach().cpu().double()).abs().max()) if a.numel() else 0.
    if isinstance(a,np.ndarray):
        if a.shape!=b.shape:raise ValueError('Array metadata mismatch')
        return float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    if isinstance(a,dict):
        if set(a)!=set(b):raise ValueError('State keys mismatch')
        return max((maximum_state_difference(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError('State length mismatch')
        return max((maximum_state_difference(x,y) for x,y in zip(a,b)),default=0.)
    if isinstance(a,(int,float,np.number)):return float(abs(a-b))
    if a!=b:raise ValueError('Nonnumeric state mismatch')
    return 0.
