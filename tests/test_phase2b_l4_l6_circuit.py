"""CPU unit and schema tests for Phase 2B (L4 -> L6 Attribution & Dual-Layer L4 + L6 Synergy)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    ProGen3MultiLayerSteeringHooks,
    make_composite_subspace_vectors,
)


SUMMARY_DIR = Path("results/summaries/phase2b_l4_l6_circuit")
FIG_PATH = Path("figures/phase2b_l4_l6_circuit/01_l4_l6_circuit_and_synergy.png")


class _ToyLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(x),)


class _ToyBackbone(nn.Module):
    def __init__(self, n_layers: int = 8, d: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)[0]
        return x


class _ToyModel(nn.Module):
    def __init__(self, n_layers: int = 8, d: int = 16) -> None:
        super().__init__()
        self.model = _ToyBackbone(n_layers=n_layers, d=d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _ToySAE(nn.Module):
    def __init__(self, d_in: int = 16, d_sae: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Linear(d_in, d_sae, bias=False)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = torch.relu(self.encoder(x))
        return {"z": z, "x_hat": self.decoder(z)}


def test_dual_layer_hook_registration_and_zero_delta_invariance() -> None:
    """Simultaneous L4 + L6 hooks must reject duplicate layers and be bit-exact at zero delta."""
    torch.manual_seed(0)
    model = _ToyModel(n_layers=8, d=16).eval()
    sae4 = _ToySAE(16, 32).eval()
    sae6 = _ToySAE(16, 32).eval()
    x = torch.randn(1, 6, 16)

    with torch.no_grad():
        y_base = model(x)

    h4 = ProGen3AdditiveSteeringHook(
        model, sae4, AdditiveSteeringConfig(hidden_index=4, feature_ids=[0, 1], mode="noop_identity", dose=0.0)
    )
    h6 = ProGen3AdditiveSteeringHook(
        model, sae6, AdditiveSteeringConfig(hidden_index=6, feature_ids=[2, 3], mode="noop_identity", dose=0.0)
    )
    multi = ProGen3MultiLayerSteeringHooks([h4, h6])
    with multi, torch.no_grad():
        y_hook = model(x)
    assert torch.equal(y_base, y_hook)
    s = multi.summary()
    assert s["n_layers"] == 2
    assert s["hidden_indices"] == [4, 6]
    assert s["max_abs_delta_z"] == 0.0
    assert s["max_abs_delta_h"] == 0.0

    # Duplicate layer index must raise ValueError
    h4_dup = ProGen3AdditiveSteeringHook(
        model, sae4, AdditiveSteeringConfig(hidden_index=4, feature_ids=[0], mode="noop_identity", dose=0.0)
    )
    with pytest.raises(ValueError, match="Duplicate hidden_index=4"):
        ProGen3MultiLayerSteeringHooks([h4, h4_dup])


def test_per_layer_qr_subspace_orthogonality() -> None:
    """Both L4 and L6 orthogonal controls must be exact-norm and orthogonal to all 4 cluster columns."""
    torch.manual_seed(137)
    w_dec = torch.randn(384, 64)
    sd = torch.rand(384) + 0.5
    fids = [3, 11, 27, 45]
    signs = [1.0, -1.0, 1.0, -1.0]
    v_comp, v_orth = make_composite_subspace_vectors(w_dec, fids, signs, input_std=sd, orth_seed=94024)
    assert float(v_comp.norm()) == pytest.approx(float(v_orth.norm()), rel=1e-5)
    for fid in fids:
        raw_col = w_dec[:, fid] * sd
        cos = float(torch.dot(v_orth, raw_col) / (v_orth.norm() * raw_col.norm()))
        assert abs(cos) < 1e-5


def test_phase2b_canonical_summaries_schema() -> None:
    """Validate canonical Phase 2B attribution, synergy sweep, scorecard, and figure."""
    attr_path = SUMMARY_DIR / "l4_to_l6_attribution.csv"
    sweep_path = SUMMARY_DIR / "l4_l6_synergy_sweep.csv"
    sc_path = SUMMARY_DIR / "l4_l6_scorecard.json"

    assert attr_path.exists(), f"Missing {attr_path}"
    assert sweep_path.exists(), f"Missing {sweep_path}"
    assert sc_path.exists(), f"Missing {sc_path}"
    assert FIG_PATH.exists(), f"Missing {FIG_PATH}"

    adf = pd.read_csv(attr_path)
    assert len(adf) == 40
    assert int(adf["selected_for_stage2"].sum()) == 4
    for col in (
        "latent_id",
        "pool_source",
        "l4_to_l6_transfer_antisym",
        "sign_consistent_pos_vs_neg",
        "trypsin_aligned_sign",
        "dlogit_d189_minus_sgma_antisym",
    ):
        assert col in adf.columns

    sdf = pd.read_csv(sweep_path)
    assert len(sdf) == 25
    assert set(sdf["arm"].unique()) == {"baseline", "l4_only", "l6_only", "l4_plus_l6"}
    assert (sdf["n_completions"] == 192).all()

    sc = json.loads(sc_path.read_text())
    assert sc["status"] == "COMPLETE"
    assert sc["reserved_cohort_opened"] is False
    assert sc["invariants"]["dual_layer_zero_delta_exact_match_vs_hf_generate"] is True
    assert sc["invariants"]["max_abs_delta_z"] == 0.0
    assert sc["invariants"]["max_abs_delta_h"] == 0.0
    assert sc["stage1_attribution"]["n_panel_d189"] == 12
    assert sc["stage1_attribution"]["n_panel_sgma189"] == 12
    assert sc["decision_gate"]["verdict"] in {
        "PASS_L4_L6_ELIGIBLE_FOR_FINAL_COHORT",
        "FAIL_CLOSE_L4_L6_S1_POCKET",
    }
