"""Residue-only representation and correctly shifted behavioral measurements."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from analysis.fidelity.autoregressive_metrics import next_token_signed_deltas


def signed_response_summary(values):
    """A signed mean is accompanied by magnitudes/sign support to expose cancellation."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "signed_mean": np.nan, "mean_absolute": np.nan,
                "positive_fraction": np.nan, "negative_fraction": np.nan, "zero_fraction": np.nan}
    return {"n": len(x), "signed_mean": float(x.mean()), "mean_absolute": float(np.abs(x).mean()),
            "positive_fraction": float((x > 0).mean()), "negative_fraction": float((x < 0).mean()),
            "zero_fraction": float((x == 0).mean())}


def representation_metrics(original, reconstructed, residue_mask):
    a, b = original[residue_mask].float(), reconstructed[residue_mask].float()
    if not len(a):
        raise ValueError("No residue positions to evaluate")
    error = a - b
    sse = error.square().sum(-1)
    original_square = a.square().sum(-1)
    denom = original_square.sum().clamp_min(1e-12)
    # EV uses centered residual/original variance. It is intentionally not clipped
    # below zero, unlike the legacy reconstruction-report helper; bad baselines remain visible.
    ev = 1 - error.var(0, unbiased=False).mean() / a.var(0, unbiased=False).mean().clamp_min(1e-12)
    per_token = {"error_squared_norm": sse.cpu().numpy(),
                 "error_norm": sse.sqrt().cpu().numpy(),
                 "hidden_norm": original_square.sqrt().cpu().numpy(),
                 "relative_error_norm": (sse.sqrt() / original_square.sqrt().clamp_min(1e-12)).cpu().numpy(),
                 "cosine": F.cosine_similarity(a, b).cpu().numpy()}
    return {"mse": float(error.square().mean()), "nmse": float(sse.sum() / denom),
            "explained_variance": float(ev), "reconstruction_cosine": float(F.cosine_similarity(a, b).mean()),
            "mean_error_norm": float(sse.sqrt().mean()), "mean_hidden_norm": float(original_square.sqrt().mean()),
            "relative_error_l2": float((sse.sum() / denom).sqrt()),
            "mean_token_relative_error": float((sse.sqrt() / original_square.sqrt().clamp_min(1e-12)).mean())}, per_token


def behavior_metrics(base_logits, patched_logits, labels, residue_mask, top_k=5):
    if labels.shape != residue_mask.shape:
        raise ValueError("Residue mask must match labels")
    valid = residue_mask[:, 1:]
    if not valid.any():
        raise ValueError("No residue targets")
    target = labels[:, 1:][valid]
    base = base_logits[:, :-1][valid].float()
    patched = patched_logits[:, :-1][valid].float()
    lp, lq = base.log_softmax(-1), patched.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    base_nll = -lp.gather(-1, target[:, None]).squeeze(-1)
    patched_nll = -lq.gather(-1, target[:, None]).squeeze(-1)
    signed = next_token_signed_deltas(base_logits, patched_logits, labels, residue_mask)[valid]
    kl = (p * (lp - lq)).sum(-1)  # KL(p_baseline || p_patched), no clamping
    base_entropy, patched_entropy = -(p * lp).sum(-1), -(q * lq).sum(-1)
    k = min(top_k, base.shape[-1])
    a, b = base.topk(k, -1).indices, patched.topk(k, -1).indices
    overlap = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean(-1)
    agreement = (base.argmax(-1) == patched.argmax(-1)).float()
    metrics = {"n_target_residues": int(valid.sum()), "base_nll": float(base_nll.mean()),
               "patched_nll": float(patched_nll.mean()), "delta_nll": float((patched_nll - base_nll).mean()),
               "relative_nll_degradation_pct": float(100 * (patched_nll.mean() - base_nll.mean()) / base_nll.mean()),
               "base_perplexity": float(base_nll.mean().exp()), "patched_perplexity": float(patched_nll.mean().exp()),
               "kl_base_to_patched": float(kl.mean()), "top1_agreement": float(agreement.mean()),
               "topk_set_overlap": float(overlap.mean()), "top_k": k,
               "base_entropy": float(base_entropy.mean()), "patched_entropy": float(patched_entropy.mean()),
               "entropy_difference": float((patched_entropy - base_entropy).mean()),
               "max_abs_logit_difference": float((base - patched).abs().max()),
               **{f"signed_{key}": value for key, value in signed_response_summary(signed.cpu().numpy()).items()}}
    tokens = {"base_nll": base_nll.cpu().numpy(), "patched_nll": patched_nll.cpu().numpy(),
              "signed_logprob_delta": signed.cpu().numpy(), "kl": kl.cpu().numpy(),
              "top1_agreement": agreement.cpu().numpy(), "entropy_difference": (patched_entropy - base_entropy).cpu().numpy()}
    return metrics, tokens


def matched_error_controls(residual, generator, rotation):
    """Gaussian and globally rotated residual; each token's L2 norm is matched."""
    norm = residual.float().norm(dim=-1, keepdim=True)
    noise = torch.randn(residual.shape, generator=generator, device=residual.device, dtype=torch.float32)
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12) * norm
    rotated = residual.float() @ rotation
    return noise, rotated
