"""Validate actual ProGen-3 hidden tuple, block boundaries and normalization.

Tuple i (0 < i < n_blocks) is block i's input / block i-1's output.
Tuple 0 is token+sequence-ID embeddings; tuple n_blocks is final-normalized.
"""
from __future__ import annotations

from contextlib import contextmanager
import torch
import torch.nn.functional as F


def hidden_index_mapping(n_blocks: int) -> list[dict]:
    if n_blocks < 2:
        raise ValueError("At least two transformer blocks required")
    records = [{"hidden_tuple_index": 0, "block_input": 0, "block_output": None,
                "location": "token_embedding + sequence_id_embedding, before block 0 normalization",
                "normalization": "no final normalization"}]
    for index in range(1, n_blocks):
        records.append({"hidden_tuple_index": index, "block_input": index,
                        "block_output": index - 1,
                        "location": f"post block {index - 1} residual stream / pre block {index}",
                        "normalization": "after preceding block residual additions; before next block input normalization"})
    records.append({"hidden_tuple_index": n_blocks, "block_input": None,
                    "block_output": n_blocks - 1,
                    "location": "final model.norm output (not raw final-block output)",
                    "normalization": "final RMSNorm applied"})
    return records


def compare_tensors(reference, observed) -> dict:
    if reference.shape != observed.shape:
        raise ValueError("Representation shapes differ")
    a, b = reference.float(), observed.float()
    difference = a - b
    return {
        "shape": str(list(reference.shape)), "reference_dtype": str(reference.dtype),
        "observed_dtype": str(observed.dtype),
        "max_abs_difference": float(difference.abs().max()),
        "mean_abs_difference": float(difference.abs().mean()),
        "relative_l2_error": float(difference.norm() / a.norm().clamp_min(1e-12)),
        "relative_mse": float(difference.square().mean() / a.square().mean().clamp_min(1e-12)),
        "mean_cosine": float(F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])).mean()),
    }


@contextmanager
def capture_boundaries(model):
    """Capture actual module boundaries; remove every hook even after failure."""
    captures = {}
    handles = []

    def pre(name):
        def hook(module, args):
            captures[name] = args[0].detach().clone()
        return hook

    def post(name):
        def hook(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            captures[name] = value.detach().clone()
        return hook

    for i, block in enumerate(model.model.layers):
        handles.append(block.register_forward_pre_hook(pre(f"block_{i}_input")))
        handles.append(block.register_forward_hook(post(f"block_{i}_output")))
    handles.append(model.model.norm.register_forward_pre_hook(pre("final_norm_input")))
    handles.append(model.model.norm.register_forward_hook(post("final_norm_output")))
    handles.append(model.model.embed_tokens.register_forward_hook(post("token_embedding")))
    handles.append(model.model.embed_seq_id.register_forward_hook(post("sequence_id_embedding")))
    try:
        yield captures
    finally:
        for handle in handles:
            handle.remove()


def audit_boundaries(model, outputs, captures, trained_hidden_index=6):
    """Exact live equivalence is required; cache precision is assessed separately."""
    n_blocks = len(model.model.layers)
    if not 1 <= trained_hidden_index < n_blocks:
        raise ValueError("SAE index must be an internal unnormalized residual stream")
    records = []
    for index in range(n_blocks):
        tuple_state = outputs.hidden_states[index]
        pairs = [(f"tuple_{index}_vs_block_{index}_input", captures[f"block_{index}_input"])]
        if index:
            pairs.append((f"tuple_{index}_vs_block_{index-1}_output", captures[f"block_{index-1}_output"]))
        else:
            pairs.append(("tuple_0_vs_embedding_sum", captures["token_embedding"] + captures["sequence_id_embedding"]))
        for name, observed in pairs:
            metric = compare_tensors(tuple_state, observed)
            records.append({"comparison": name, "hidden_tuple_index": index,
                            "model_eval": not model.training, **metric,
                            "passed": metric["max_abs_difference"] == 0})
    for name, a, b in [
        ("last_block_output_vs_final_norm_input", captures[f"block_{n_blocks-1}_output"], captures["final_norm_input"]),
        ("last_tuple_vs_final_norm_output", outputs.hidden_states[-1], captures["final_norm_output"]),
    ]:
        metric = compare_tensors(a, b)
        records.append({"comparison": name, "hidden_tuple_index": n_blocks,
                        "model_eval": not model.training, **metric,
                        "passed": metric["max_abs_difference"] == 0})
    return records
