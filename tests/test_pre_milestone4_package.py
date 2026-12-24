"""Unit and scientific-invariant tests for the Pre-Milestone 4 package.

Covers:
  - Canonical additive steering math (AGENTS.md Invariants #2-#5):
      * exact zero-delta identity (delta_z == 0 => delta_h == 0, bit-exact in fp32 & bf16)
      * no decoder bias b_dec leakage into latent displacement
      * no input_mean reinsertion into latent displacement
      * proper scaling by input_std only
  - Matched-norm orthogonal direction control (exact norm match & orthogonality |cos| < 1e-6)
  - ProGen3AdditiveSteeringHook across full teacher-forced passes AND simulated KV-cache
    prefill + incremental 1-token autoregressive decode loops
  - Curated 16-latent panel integrity (when generated) & S8 confounder exclusion
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    compute_additive_hidden_displacement,
    make_matched_orthogonal_direction,
)
from topk_sae.models.screening_sae import ScreeningSAE


class _TinyToyLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor, return_tuple: bool = True):
        out = self.proj(x)
        return (out, None) if return_tuple else out


class _TinyToyModel(nn.Module):
    def __init__(self, n_layers: int = 8, d_model: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyToyLayer(d_model) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)[0]
        return h


def _make_toy_sae(d_in: int = 16, d_sae: int = 64, k: int = 4) -> ScreeningSAE:
    torch.manual_seed(0)
    sae = ScreeningSAE(d_in=d_in, d_sae=d_sae, k=k, architecture="topk").eval()
    # Set intentionally large decoder bias to catch any accidental bias leakage!
    with torch.no_grad():
        sae.decoder.bias.fill_(100.0)
        sae.normalize_decoder_weights_()
    return sae


def test_zero_delta_identity_is_bit_exact_and_ignores_decoder_bias_and_mean():
    sae = _make_toy_sae()
    mu = torch.full((16,), 50.0)
    sd = torch.full((16,), 2.5)
    for dtype in (torch.float32, torch.bfloat16):
        h = torch.randn(2, 10, 16, dtype=dtype)
        h_out, stats = compute_additive_hidden_displacement(
            h, sae, feature_ids=[3], mode="noop_identity", dose=0.0, input_mean=mu, input_std=sd
        )
        assert stats["max_abs_delta_z"] == 0.0
        assert stats["max_abs_delta_h"] == 0.0
        assert torch.equal(h_out, h), f"Bit-exact identity failed for dtype={dtype}"


def test_impulse_displacement_has_no_bias_or_mean_leakage_and_scales_by_std_only():
    sae = _make_toy_sae()
    mu = torch.full((16,), 777.0)
    sd = torch.linspace(1.0, 4.0, 16)
    h = torch.randn(1, 6, 16)
    mask = torch.zeros((1, 6), dtype=torch.bool)
    mask[0, 3] = True
    dose = 2.5
    h_out, stats = compute_additive_hidden_displacement(
        h, sae, feature_ids=[7], mode="impulse_direction", dose=dose,
        input_mean=mu, input_std=sd, token_mask=mask,
    )
    expected_delta = dose * (sae.decoder.weight[:, 7].detach() * sd)
    actual_delta = h_out - h
    # Unmasked tokens strictly untouched
    assert torch.equal(h_out[0, :3], h[0, :3])
    assert torch.equal(h_out[0, 4:], h[0, 4:])
    # Masked token equals exact expected displacement (independent of huge b_dec=100 and mu=777)
    assert torch.allclose(actual_delta[0, 3], expected_delta, atol=1e-5)
    assert stats["n_steered_tokens"] == 1


def test_matched_orthogonal_direction_norm_and_orthogonality():
    sae = _make_toy_sae(d_in=32, d_sae=64)
    sd = torch.linspace(0.5, 3.0, 32)
    w = sae.decoder.weight[:, 11]
    raw_ref = w.detach().float() * sd
    orth = make_matched_orthogonal_direction(w, seed=50011, input_std=sd)
    assert torch.isclose(orth.norm(), raw_ref.norm(), rtol=1e-5, atol=1e-5)
    cos = torch.nn.functional.cosine_similarity(raw_ref.unsqueeze(0), orth.unsqueeze(0)).item()
    assert abs(cos) < 1e-6
    # Deterministic across repeated calls
    orth2 = make_matched_orthogonal_direction(w, seed=50011, input_std=sd)
    assert torch.equal(orth, orth2)


def test_steering_hook_tracks_kv_cache_prefill_and_decode_offsets():
    model = _TinyToyModel(n_layers=8, d_model=16).eval()
    sae = _make_toy_sae(d_in=16, d_sae=64)
    mu = torch.zeros(16)
    sd = torch.ones(16)

    # Target ONLY absolute token index 6 (which occurs during the 2nd incremental decode step after a 5-token prefill)
    cfg = AdditiveSteeringConfig(
        hidden_index=6, feature_ids=[5], mode="impulse_direction", dose=3.0, target_positions={6}
    )
    with ProGen3AdditiveSteeringHook(model, sae, cfg, input_mean=mu, input_std=sd) as hook:
        x_prefill = torch.randn(1, 5, 16)  # abs positions 0..4 -> untouched
        y_prefill = model(x_prefill)
        assert torch.allclose(y_prefill, x_prefill, atol=1e-6)
        assert hook.total_tokens_steered == 0

        x_step1 = torch.randn(1, 1, 16)  # abs position 5 -> untouched
        y_step1 = model(x_step1)
        assert torch.allclose(y_step1, x_step1, atol=1e-6)
        assert hook.total_tokens_steered == 0

        x_step2 = torch.randn(1, 1, 16)  # abs position 6 -> STEERED!
        y_step2 = model(x_step2)
        expected = x_step2 + 3.0 * sae.decoder.weight[:, 5].detach().view(1, 1, -1)
        assert torch.allclose(y_step2, expected, atol=1e-5)
        assert hook.total_tokens_steered == 1
        assert hook.call_count == 3
        assert hook.step_offset == 7


def test_curated_panel_contract_when_present():
    panel_path = Path("results/summaries/pre_milestone4/milestone4_curated_causal_panel.json")
    if not panel_path.exists():
        pytest.skip("Pre-Milestone 4 curated panel not yet generated")
    panel = json.loads(panel_path.read_text())
    lids = {t["latent_id"] for t in panel["targets"]}
    assert len(panel["targets"]) == 16
    # Rescued targets present
    for rescued_id in (4021, 23728, 31870):
        assert rescued_id in lids
    # S8 confounders excluded
    for conf_id in (24678, 30789):
        assert conf_id not in lids
    # Every target has matched random latent + orthogonal control with |cos| < 1e-5
    for t in panel["targets"]:
        assert t["matched_random_latent_id"] not in lids
        assert abs(t["orthogonal_direction_cos"]) < 1e-5
        assert abs(t["raw_direction_l2_norm"] - t["orthogonal_direction_l2_norm"]) < 1e-4
