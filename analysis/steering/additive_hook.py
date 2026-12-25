"""Canonical additive SAE steering harness for ProGen-3 (teacher-forced + KV-cache autoregressive).

Scientific invariants (AGENTS.md #2-#5):
  1. Preserves untouched ProGen-3 hidden state h; NEVER replaces h with SAE(h).
  2. Decodes ONLY the latent displacement:
       delta_z = z_steered - z
       delta_h_norm = delta_z @ W_dec.T
       delta_h = delta_h_norm * input_std   (NO decoder bias, NO input_mean reinsertion)
       h_steered = h + delta_h
  3. Exact zero-delta identity invariant:
       delta_z == 0 => delta_h == 0 => h_steered == h (bit-exact in native model dtype).
  4. Handles both full teacher-forced forward passes ([0..L+3]) AND ProGen-3 KV-cache
     autoregressive generation loops (prefill + 1-token incremental decode steps),
     tracking absolute sequence token offsets cleanly across cache steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


def make_matched_orthogonal_direction(
    decoder_col: torch.Tensor,
    seed: int,
    input_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct a deterministic unit-orthogonal direction matched in raw hidden-space L2 norm.

    If input_std is provided, matches the raw-space norm ||decoder_col * input_std||_2 and ensures
    exact orthogonality <v_raw, decoder_col * input_std> == 0 in raw hidden space (d_in=384).
    If input_std is None, decoder_col is treated as already in raw hidden space (e.g. a composite
    multi-latent raw-space steering direction).
    Returns a 1D float32 tensor of shape [d_in] on decoder_col.device in raw hidden space.
    """
    w = decoder_col.detach().float()
    if input_std is not None:
        raw_dir = w * input_std.detach().float().to(w.device)
    else:
        raw_dir = w
    target_norm = raw_dir.norm()
    if float(target_norm) == 0.0:
        return torch.zeros_like(raw_dir)
    unit_ref = raw_dir / target_norm

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rand = torch.randn(raw_dir.shape, generator=gen, dtype=torch.float32).to(w.device)
    # Gram-Schmidt orthogonalization against unit_ref
    orth = rand - torch.dot(rand, unit_ref) * unit_ref
    orth_norm = orth.norm()
    if float(orth_norm) < 1e-8:
        # Fallback deterministic basis vector
        basis = torch.zeros_like(raw_dir)
        basis[int(torch.argmin(unit_ref.abs()).item())] = 1.0
        orth = basis - torch.dot(basis, unit_ref) * unit_ref
        orth_norm = orth.norm()
    return (orth / orth_norm) * target_norm


def compute_additive_hidden_displacement(
    hidden_state: torch.Tensor,
    sae: nn.Module,
    feature_ids: list[int],
    mode: str = "noop_identity",
    dose: float = 0.0,
    input_mean: torch.Tensor | None = None,
    input_std: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    custom_raw_direction: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute canonical additive steering output h_steered = h + delta_h.

    Supported modes:
      - "noop_identity": sets z_steered = z (explicit zero-delta path; guarantees delta_h == 0).
      - "additive_shift": shifts z[:, j] -> clamp_min(z[:, j] + dose, 0) on active positions in mask.
      - "clamp": clamps z[:, j] = dose on positions in mask.
      - "impulse_direction": injects delta_h = dose * (W_dec[:, j] * input_std) directly at masked
        positions without altering other latents (exact Jacobian / logit-lens impulse).
      - "orthogonal_direction": injects delta_h = dose * custom_raw_direction (norm-matched orthogonal control).
    """
    if (input_mean is None) != (input_std is None):
        raise ValueError("Normalization requires both input_mean and input_std (or neither).")
    if input_std is not None and (not torch.isfinite(input_std).all() or (input_std <= 0).any()):
        raise ValueError("input_std must be strictly finite and positive.")
    if token_mask is not None and (
        token_mask.shape != hidden_state.shape[:-1] or token_mask.dtype != torch.bool
    ):
        raise ValueError(
            f"token_mask must be boolean with shape {tuple(hidden_state.shape[:-1])}, got {tuple(token_mask.shape)}"
        )

    w_dec = sae.decoder.weight  # [d_in, d_sae]
    d_in, d_sae = int(w_dec.shape[0]), int(w_dec.shape[1])
    if hidden_state.shape[-1] != d_in:
        raise ValueError(f"Hidden dim {hidden_state.shape[-1]} != SAE d_in {d_in}")
    for fid in feature_ids:
        if not (0 <= int(fid) < d_sae):
            raise ValueError(f"feature_id {fid} out of range [0, {d_sae})")

    # Fast exact-identity guard for zero dose in direct-impulse modes
    if mode in ("impulse_direction", "orthogonal_direction") and float(dose) == 0.0:
        return hidden_state, {"max_abs_delta_z": 0.0, "max_abs_delta_h": 0.0, "n_steered_tokens": 0}

    orig_dtype = hidden_state.dtype
    device = hidden_state.device
    flat_h = hidden_state.float().reshape(-1, d_in)
    if token_mask is not None:
        flat_mask = token_mask.reshape(-1).to(device)
    else:
        flat_mask = torch.ones(flat_h.shape[0], dtype=torch.bool, device=device)

    n_steered = int(flat_mask.sum().item())
    if n_steered == 0:
        return hidden_state, {"max_abs_delta_z": 0.0, "max_abs_delta_h": 0.0, "n_steered_tokens": 0}

    if mode in ("impulse_direction", "orthogonal_direction"):
        if mode == "impulse_direction":
            if len(feature_ids) != 1:
                raise ValueError("impulse_direction requires exactly one feature_id.")
            raw_dir = w_dec[:, int(feature_ids[0])].detach().float().to(device)
            if input_std is not None:
                raw_dir = raw_dir * input_std.detach().float().to(device)
        else:
            if custom_raw_direction is None:
                raise ValueError("orthogonal_direction requires custom_raw_direction.")
            raw_dir = custom_raw_direction.detach().float().to(device)
        delta_h_flat = torch.zeros_like(flat_h)
        delta_h_flat[flat_mask] = float(dose) * raw_dir.unsqueeze(0)
        delta_h = delta_h_flat.reshape_as(hidden_state)
        max_dh = float(delta_h.abs().max().item())
        h_steered = (hidden_state.float() + delta_h).to(orig_dtype)
        return h_steered, {
            "max_abs_delta_z": abs(float(dose)),
            "max_abs_delta_h": max_dh,
            "n_steered_tokens": n_steered,
        }

    # Encode h in normalized space (canonical SAE forward)
    x = flat_h
    if input_mean is not None and input_std is not None:
        mean_d = input_mean.detach().float().to(device)
        std_d = input_std.detach().float().to(device)
        x = (x - mean_d) / std_d
    else:
        std_d = None

    with torch.no_grad():
        out = sae(x)
        z = out["z"]  # [T, d_sae]
        z_steered = z.clone()
        if mode == "noop_identity":
            # Explicitly compute z_steered - z == 0 through the canonical displacement equation
            pass
        elif mode == "knockout":
            # Explicit feature ablation z_j -> 0 (delta_z_j = -z_j strictly on masked firing tokens)
            zero_t = torch.zeros((z.shape[0],), dtype=z.dtype, device=device)
            for fid in feature_ids:
                z_steered[:, int(fid)] = torch.where(flat_mask, zero_t, z[:, int(fid)])
        elif mode == "additive_shift":
            for fid in feature_ids:
                shifted = (z[:, int(fid)] + float(dose)).clamp_min(0.0)
                z_steered[:, int(fid)] = torch.where(flat_mask, shifted, z[:, int(fid)])
        elif mode == "clamp":
            target = torch.full((z.shape[0],), float(dose), dtype=z.dtype, device=device)
            for fid in feature_ids:
                z_steered[:, int(fid)] = torch.where(flat_mask, target, z[:, int(fid)])
        else:
            raise ValueError(f"Unknown additive steering mode: {mode}")

        delta_z = z_steered - z
        max_dz = float(delta_z.abs().max().item())
        if max_dz == 0.0:
            # Exact zero-delta invariant: bit-identical hidden state with zero fp cast drift
            return hidden_state, {
                "max_abs_delta_z": 0.0,
                "max_abs_delta_h": 0.0,
                "n_steered_tokens": n_steered,
            }

        # Decode ONLY latent displacement: NO b_dec, NO input_mean reinsertion!
        delta_h_norm = delta_z @ w_dec.detach().float().to(device).T
        delta_h_flat = delta_h_norm * std_d if std_d is not None else delta_h_norm
        delta_h = delta_h_flat.reshape_as(hidden_state)
        max_dh = float(delta_h.abs().max().item())
        h_steered = (hidden_state.float() + delta_h).to(orig_dtype)
        return h_steered, {
            "max_abs_delta_z": max_dz,
            "max_abs_delta_h": max_dh,
            "n_steered_tokens": n_steered,
        }


@dataclass
class AdditiveSteeringConfig:
    """Configuration for a canonical ProGen-3 Layer-k additive steering hook."""

    hidden_index: int = 6
    feature_ids: list[int] = field(default_factory=list)
    mode: str = "noop_identity"
    dose: float = 0.0
    # Optional explicit absolute token positions (in full [0..L+3] sequence coordinates) to steer.
    # None steers all tokens at every step (respecting skip_special_positions if set).
    target_positions: set[int] | None = None
    skip_leading_specials: int = 0
    custom_raw_direction: torch.Tensor | None = None


class ProGen3AdditiveSteeringHook:
    """Context manager attaching canonical additive steering at hidden_index (layers[hidden_index - 1]).

    Works transparently for:
      - Teacher-forced single forward passes (hidden_states shape [B, T, d_in], step_offset = 0)
      - Autoregressive KV-cache generation loops (prefill [B, T_prompt, d_in] followed by
        decode steps [B, 1, d_in]), tracking cumulative absolute token index automatically.
    """

    def __init__(
        self,
        model: nn.Module,
        sae: nn.Module,
        config: AdditiveSteeringConfig,
        input_mean: torch.Tensor | None = None,
        input_std: torch.Tensor | None = None,
    ) -> None:
        if config.hidden_index < 1:
            raise ValueError(f"hidden_index must be >= 1 (output of decoder layer hidden_index - 1), got {config.hidden_index}")
        self.model = model
        self.sae = sae
        self.config = config
        self.input_mean = input_mean
        self.input_std = input_std
        self._handle: Any = None
        self.step_offset: int = 0
        self.call_count: int = 0
        self.total_tokens_seen: int = 0
        self.total_tokens_steered: int = 0
        self.max_abs_delta_z: float = 0.0
        self.max_abs_delta_h: float = 0.0

    def reset_state(self) -> None:
        self.step_offset = 0
        self.call_count = 0
        self.total_tokens_seen = 0
        self.total_tokens_steered = 0
        self.max_abs_delta_z = 0.0
        self.max_abs_delta_h = 0.0

    def _resolve_target_layer(self) -> nn.Module:
        layers = getattr(getattr(self.model, "model", self.model), "layers", None)
        if layers is None:
            raise AttributeError("Model does not expose .model.layers or .layers")
        idx = self.config.hidden_index - 1
        if not (0 <= idx < len(layers)):
            raise IndexError(f"Layer index {idx} out of bounds for {len(layers)} layers")
        return layers[idx]

    def _build_token_mask(self, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        abs_pos = torch.arange(self.step_offset, self.step_offset + seq_len, device=device)
        if self.config.target_positions is not None:
            pos_mask = torch.tensor(
                [int(p.item()) in self.config.target_positions for p in abs_pos],
                dtype=torch.bool,
                device=device,
            )
        else:
            pos_mask = abs_pos >= int(self.config.skip_leading_specials)
        return pos_mask.unsqueeze(0).expand(batch_size, seq_len)

    def _hook_fn(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        if h.ndim != 3:
            raise ValueError(f"Expected 3D hidden state [B, T, D], got {tuple(h.shape)}")
        bsz, seq_len, _ = h.shape
        mask = self._build_token_mask(bsz, seq_len, h.device)

        h_steered, stats = compute_additive_hidden_displacement(
            hidden_state=h,
            sae=self.sae,
            feature_ids=self.config.feature_ids,
            mode=self.config.mode,
            dose=self.config.dose,
            input_mean=self.input_mean,
            input_std=self.input_std,
            token_mask=mask,
            custom_raw_direction=self.config.custom_raw_direction,
        )

        self.call_count += 1
        self.step_offset += seq_len
        self.total_tokens_seen += bsz * seq_len
        self.total_tokens_steered += int(stats["n_steered_tokens"])
        self.max_abs_delta_z = max(self.max_abs_delta_z, float(stats["max_abs_delta_z"]))
        self.max_abs_delta_h = max(self.max_abs_delta_h, float(stats["max_abs_delta_h"]))

        if is_tuple:
            return (h_steered,) + output[1:]
        return h_steered

    def __enter__(self) -> "ProGen3AdditiveSteeringHook":
        self.reset_state()
        target_layer = self._resolve_target_layer()
        self._handle = target_layer.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def summary(self) -> dict[str, Any]:
        return {
            "hidden_index": self.config.hidden_index,
            "layer_module_index": self.config.hidden_index - 1,
            "mode": self.config.mode,
            "dose": float(self.config.dose),
            "feature_ids": list(self.config.feature_ids),
            "hook_calls": int(self.call_count),
            "final_step_offset": int(self.step_offset),
            "total_tokens_seen": int(self.total_tokens_seen),
            "total_tokens_steered": int(self.total_tokens_steered),
            "max_abs_delta_z": float(self.max_abs_delta_z),
            "max_abs_delta_h": float(self.max_abs_delta_h),
        }


@torch.inference_mode()
def verify_hook_boundary_equivalence(
    model: nn.Module,
    batch_kwargs: dict[str, torch.Tensor],
    hidden_index: int = 6,
) -> float:
    """Verify layers[hidden_index - 1] output equals outputs.hidden_states[hidden_index] identically."""
    captured: list[torch.Tensor] = []
    layers = getattr(getattr(model, "model", model), "layers")

    def _cap(_m: nn.Module, _in: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach().clone())

    handle = layers[hidden_index - 1].register_forward_hook(_cap)
    try:
        outputs = model(**batch_kwargs, output_hidden_states=True, use_cache=False, return_dict=True)
    finally:
        handle.remove()
    hs_ref = outputs.hidden_states[hidden_index].detach()
    return float((captured[0].float() - hs_ref.float()).abs().max().item())
