"""Next-token scoring for new analyses; legacy same-position metrics are preserved."""
from __future__ import annotations
import torch


def next_token_signed_deltas(base_logits, patched_logits, labels, target_mask):
    """Return [batch, time-1] signed log-p deltas, NaN outside target_mask[:,1:].

    Logit position t predicts input token t+1. target_mask explicitly identifies
    residue targets; callers must exclude padding and all special tokens.
    """
    if base_logits.shape != patched_logits.shape or base_logits.ndim != 3:
        raise ValueError('Expected matching [batch,time,vocab] logits')
    if labels.shape != base_logits.shape[:2] or target_mask.shape != labels.shape:
        raise ValueError('Labels and target mask must match batch/time dimensions')
    if target_mask.dtype != torch.bool:
        raise ValueError('Target mask must be boolean')
    targets = labels[:, 1:]
    valid = target_mask[:, 1:]
    if (((targets < 0) | (targets >= base_logits.shape[-1])) & valid).any():
        raise ValueError('Unmasked token index outside vocabulary')
    # Excluded annotations/padding may use sentinel labels such as -100.
    targets = targets.masked_fill(~valid, 0)
    base = base_logits[:, :-1].float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    patched = patched_logits[:, :-1].float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (patched - base).masked_fill(~target_mask[:, 1:], float('nan'))


def clm_residue_mask(token_positions, sequence_lengths):
    """Forward CLM has <bos>,1,residues,2,<eos>; lengths are AA lengths."""
    return (token_positions >= 2) & (token_positions < sequence_lengths + 2)
