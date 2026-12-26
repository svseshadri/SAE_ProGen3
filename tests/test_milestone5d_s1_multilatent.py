"""CPU unit and canonical-schema tests for Milestone 5D S1-pocket multi-latent diagnostic."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn as nn

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    compute_additive_hidden_displacement,
    make_composite_subspace_vectors,
)


SUMMARY_DIR = Path("results/summaries/milestone5d_s1_multilatent")
FIG_PATH = Path("figures/milestone5d_s1_multilatent/01_s1_multilatent_decay_vs_constant.png")


class _TinySAE(nn.Module):
    def __init__(self, d_in: int = 16, d_sae: int = 32):
        super().__init__()
        self.decoder = nn.Linear(d_sae, d_in, bias=False)


class _TinyLayer(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _TinyModel(nn.Module):
    def __init__(self, n_layers: int = 6):
        super().__init__()
        self.layers = nn.ModuleList([_TinyLayer() for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lyr in self.layers:
            x = lyr(x)
        return x


def test_composite_subspace_vectors_norm_budget_and_full_orthogonality() -> None:
    torch.manual_seed(137)
    w_dec = torch.randn(384, 64)
    input_std = torch.rand(384) + 0.5
    fids = [3, 11, 27, 42]
    signs = [1.0, 1.0, 1.0, 1.0]

    v_comp, v_orth = make_composite_subspace_vectors(
        w_dec=w_dec,
        feature_ids=fids,
        signs=signs,
        input_std=input_std,
        orth_seed=94021,
    )
    mean_single_norm = float(torch.stack([(w_dec[:, i] * input_std).norm() for i in fids]).mean().item())
    assert float(v_comp.norm().item()) == pytest.approx(mean_single_norm, rel=1e-5)
    assert float(v_orth.norm().item()) == pytest.approx(mean_single_norm, rel=1e-5)

    # v_orth must be strictly orthogonal to EVERY latent in the 4-latent subspace AND to v_comp
    for fid in fids:
        raw_col = w_dec[:, fid] * input_std
        cos = float(torch.dot(v_orth, raw_col) / (v_orth.norm() * raw_col.norm()))
        assert abs(cos) < 1e-5
    cos_comp = float(torch.dot(v_orth, v_comp) / (v_orth.norm() * v_comp.norm()))
    assert abs(cos_comp) < 1e-5


def test_exponential_decay_schedule_and_zero_delta_invariance() -> None:
    torch.manual_seed(7)
    sae = _TinySAE(d_in=16, d_sae=32)
    model = _TinyModel(n_layers=6)
    raw_dir = torch.zeros(16)
    raw_dir[0] = 1.0

    # Zero-dose must be bit-exact identity even with decay_tau configured
    h0 = torch.randn(1, 5, 16)
    cfg_zero = AdditiveSteeringConfig(
        hidden_index=6,
        feature_ids=[0, 1, 2, 3],
        mode="orthogonal_direction",
        dose=0.0,
        target_positions={2, 3, 4},
        custom_raw_direction=raw_dir,
        decay_tau=8.0,
        decay_start_position=2,
    )
    with ProGen3AdditiveSteeringHook(model, sae, cfg_zero):
        out_zero = model(h0)
    assert torch.equal(out_zero, h0)

    # Non-zero dose must decay exactly as dose * exp(-(pos - start) / tau)
    cfg_dec = AdditiveSteeringConfig(
        hidden_index=6,
        feature_ids=[0, 1, 2, 3],
        mode="orthogonal_direction",
        dose=4.0,
        target_positions={2, 3, 4},
        custom_raw_direction=raw_dir,
        decay_tau=8.0,
        decay_start_position=2,
    )
    with ProGen3AdditiveSteeringHook(model, sae, cfg_dec):
        out_dec = model(h0)
    diff = (out_dec - h0)[0, :, 0]
    assert float(diff[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(diff[1]) == pytest.approx(0.0, abs=1e-6)
    assert float(diff[2]) == pytest.approx(4.0 * math.exp(0.0 / 8.0), abs=1e-5)
    assert float(diff[3]) == pytest.approx(4.0 * math.exp(-1.0 / 8.0), abs=1e-5)
    assert float(diff[4]) == pytest.approx(4.0 * math.exp(-2.0 / 8.0), abs=1e-5)

    # Also test token_scales directly in compute_additive_hidden_displacement
    scales = torch.tensor([[1.0, 0.5, 0.25, 0.1, 0.0]])
    mask = torch.tensor([[True, True, True, True, True]])
    h_s, _ = compute_additive_hidden_displacement(
        h0, sae, [0], mode="orthogonal_direction", dose=2.0, token_mask=mask, custom_raw_direction=raw_dir, token_scales=scales
    )
    assert float((h_s - h0)[0, 1, 0]) == pytest.approx(1.0, abs=1e-5)


def test_canonical_milestone5d_artifacts_schema() -> None:
    sweep_csv = SUMMARY_DIR / "s1_multilatent_dose_schedule_sweep.csv"
    sc_json = SUMMARY_DIR / "s1_multilatent_scorecard.json"
    assert sweep_csv.exists()
    assert sc_json.exists()
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 20_000

    df = pd.read_csv(sweep_csv)
    sc = json.loads(sc_json.read_text())
    # 1 baseline + 6*2 decay_tau8 + 2*2 constant = 17 rows
    assert len(df) == 17
    assert set(df["schedule"].unique()) == {"baseline", "decay_tau8", "constant"}
    assert sc["b1_kv_cache_invariants"]["all_passed"] is True
    assert sc["cohort"]["reserved_368_cohort_untouched"] is True
    assert sc["cluster_latents"] == [4021, 13078, 21821, 17315]
