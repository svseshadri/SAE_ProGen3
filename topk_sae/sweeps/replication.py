"""Fresh independent conventional replication with explicit historical prefix policy."""
from __future__ import annotations
from pathlib import Path
import copy
import numpy as np
import torch
from topk_sae.sweeps.continuation import RestorableTrainer

SCREENING_BUDGET=33554432
PREFIX_MILESTONES=(8388608,16777216,25165824,33554432)

@torch.no_grad()
def legacy_prefix_diagnostic(trainer,development):
    """Historical train-mode numerical forward; decoder projection is intentional."""
    x=torch.tensor(np.array(development,copy=True),device=trainer.device,dtype=torch.float32)
    x=(x-trainer.mean)/trainer.std;result=trainer.model(x)
    return {'development_nmse':float((result['x_hat']-x).square().mean()/x.square().mean().clamp_min(1e-8)), 'development_l0':float(result['l0'])}


def advance_replica(trainer,raw,development,prefix_milestones=PREFIX_MILESTONES):
    record=trainer.advance(raw)
    if trainer.tokens in prefix_milestones:record['legacy_prefix']=legacy_prefix_diagnostic(trainer,development)
    return record


def independent_config(reference,seed):
    if seed not in (42,43,44):raise ValueError('Unplanned initialization seed')
    result=copy.deepcopy(reference);result['seed']=seed;result['data_seed']=42
    return result
