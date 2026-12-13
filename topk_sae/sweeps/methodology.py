"""Isolated methodology policy; never changes conventional reference training."""
from contextlib import contextmanager
import torch
from analysis.sprint5_behavior_aware import aligned_kl

@contextmanager
def decoder_step_projection(sae):
    """One detached decoder projection per optimizer step, shared across objectives.

    This equals the conventional operation for one forward, but is an explicit
    policy factor for accumulated multiple forwards; it is not silently adopted
    in conventional replication.
    """
    previous=sae.normalize_decoder
    sae.normalize_decoder_weights_();sae.normalize_decoder=False
    try:yield
    finally:sae.normalize_decoder=previous


def objective_components(x,x_hat,mask,native_logits,patched_logits):
    if int(mask.sum())==0:raise ValueError('Empty residue support')
    if x.shape!=x_hat.shape or mask.shape!=x.shape[:2]:raise ValueError('Representation/mask shape mismatch')
    mse=(x_hat-x).square()[mask].mean()
    return mse,aligned_kl(native_logits,patched_logits,mask)
