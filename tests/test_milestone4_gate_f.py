"""Focused CPU regression and contract tests for Milestone 4 (Gate F).

Kept strictly CPU-only with zero `progen3` / `flash_attn` imports so GitHub
Actions CPU CI remains green.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    compute_additive_hidden_displacement,
    make_matched_orthogonal_direction,
)
from topk_sae.models.screening_sae import ScreeningSAE


def _make_toy_sae(d_in: int = 16, d_sae: int = 32, k: int = 4) -> torch.nn.Module:
    torch.manual_seed(123)
    sae = ScreeningSAE(d_in=d_in, d_sae=d_sae, k=k, architecture="topk").eval()
    with torch.no_grad():
        sae.decoder.bias.fill_(100.0)
        sae.normalize_decoder_weights_()
    return sae


def test_knockout_mode_exact_zero_delta_when_silent_and_exact_ablation_when_active() -> None:
    """mode='knockout' must produce exact zero delta when z_j == 0 and exact -z_j * W_dec[:, j] * std when active."""
    sae = _make_toy_sae()
    torch.manual_seed(7)
    mu = torch.randn(16)
    sd = torch.rand(16) + 0.5
    h = torch.randn(1, 5, 16)

    with torch.no_grad():
        x_norm = (h - mu) / sd
        z = sae(x_norm.reshape(-1, 16))["z"].reshape(1, 5, -1)
        active_pos = 2
        active_ids = torch.nonzero(z[0, active_pos] > 0, as_tuple=False).flatten().tolist()
        silent_ids = torch.nonzero(z[0, active_pos] == 0, as_tuple=False).flatten().tolist()
        assert len(active_ids) > 0 and len(silent_ids) > 0

        mask = torch.zeros(1, 5, dtype=torch.bool)
        mask[0, active_pos] = True

        # Silent feature knockout -> exact 0.0 displacement (no bias/mean leakage)
        h_silent, diag_silent = compute_additive_hidden_displacement(
            h,
            sae,
            feature_ids=[int(silent_ids[0])],
            mode="knockout",
            dose=0.0,
            input_mean=mu,
            input_std=sd,
            token_mask=mask,
        )
        assert float((h_silent - h).abs().max().item()) == 0.0
        assert diag_silent["max_abs_delta_h"] == 0.0

        # Active feature knockout -> exact -z_j * (W_dec[:, j] * sd) at active_pos only
        aid = int(active_ids[0])
        h_active, diag_active = compute_additive_hidden_displacement(
            h,
            sae,
            feature_ids=[aid],
            mode="knockout",
            dose=0.0,
            input_mean=mu,
            input_std=sd,
            token_mask=mask,
        )
        dh_active = h_active - h
        expected = (-z[0, active_pos, aid]) * (sae.decoder.weight[:, aid] * sd)
        assert torch.allclose(dh_active[0, active_pos], expected, atol=1e-6)
        assert diag_active["max_abs_delta_h"] > 0.0
        # Non-target positions remain strictly 0.0
        for t in range(5):
            if t != active_pos:
                assert float(dh_active[0, t].abs().max().item()) == 0.0


def test_composite_raw_direction_orthogonal_control() -> None:
    """make_matched_orthogonal_direction with input_std=None must preserve raw norm and orthogonality."""
    torch.manual_seed(99)
    comp = torch.randn(384) * 2.5
    orth = make_matched_orthogonal_direction(comp, seed=77777, input_std=None)
    assert orth.shape == comp.shape
    assert torch.isclose(orth.norm(), comp.norm(), rtol=1e-5, atol=1e-5)
    cos = float(torch.dot(comp, orth) / (comp.norm() * orth.norm()))
    assert abs(cos) < 1e-5


def test_gate_f_hook_context_cleanup_with_knockout() -> None:
    """Verify ProGen3AdditiveSteeringHook registers and removes cleanly under mode='knockout'."""
    sae = _make_toy_sae()

    class _DummyLayer(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            return (x,)

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_DummyLayer() for _ in range(7)])

    model = _DummyModel()
    cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[0], mode="knockout", dose=0.0)
    with ProGen3AdditiveSteeringHook(model, sae, cfg) as h:
        x = torch.randn(1, 3, 16)
        out = model.model.layers[5](x)[0]
        assert out.shape == x.shape
        assert h.call_count == 1
    assert len(model.model.layers[5]._forward_hooks) == 0


def test_gate_f_canonical_summaries_and_scorecard_contract() -> None:
    """Verify Gate F canonical outputs, schema, invariants, and scorecard consistency."""
    sdir = Path("results/summaries/milestone4_gate_f")
    if not (sdir / "gate_f_scorecard.json").exists():
        pytest.skip("Milestone 4 Gate F canonical summaries not present")

    sc = json.loads((sdir / "gate_f_scorecard.json").read_text())
    man = json.loads((sdir / "experiment_manifest_gate_f.json").read_text())
    tf = pd.read_csv(sdir / "gate_f_teacher_forced_dose_response.csv")
    spec = pd.read_csv(sdir / "gate_f_matched_kl_specificity.csv")
    ar = pd.read_csv(sdir / "gate_f_autoregressive_steering.csv")

    assert man["protected_artifacts_verified"] is True
    assert man["reserved_368_cohort_untouched"] is True
    assert sc["criteria"]["1_invariant_integrity"]["passed"] is True
    assert all(
        v == 0.0
        for v in sc["criteria"]["1_invariant_integrity"]["details"]["teacher_forced_max_abs_diff"].values()
    )
    assert all(
        v == 0.0
        for v in sc["criteria"]["1_invariant_integrity"]["details"]["layer6_suffix_equivalence_max_abs_diff"].values()
    )

    # Exact zero-delta rows in TF table must have 0.0 KL and 0.0 dlogit
    zero_rows = tf[tf["dose_label"] == "0.0"]
    assert len(zero_rows) > 0
    assert float(zero_rows["mean_kl_global"].abs().max()) == 0.0
    assert float(zero_rows["mean_on_target_dlogit_mean3"].abs().max()) == 0.0

    # Specificity table schema & scorecard match
    assert len(spec) == 192
    tf_pass = spec[(spec["beats_both_controls_ci95"]) & (spec["s1a_kl_off_target"] <= 0.10)]
    assert (
        len(tf_pass)
        == sc["criteria"]["2_teacher_forced_causal_specificity"]["n_rows_beating_both_controls_kl_le_010"]
    )

    # AR table covers both cutpoints across 12 proteins
    assert set(ar["cutpoint"].unique()) == {"catalytic_before_gly193", "s1_pocket_before_184"}
    assert ar["accession"].nunique() == 12


def test_gate_f_figures_registered_in_manifest() -> None:
    """Both Gate F 300-DPI PNG figures must exist and be registered in figures/figure_manifest.csv."""
    mf = pd.read_csv("figures/figure_manifest.csv")
    expected = [
        "figures/milestone4_gate_f/01_gate_f_dose_response_and_matched_kl_specificity.png",
        "figures/milestone4_gate_f/02_gate_f_autoregressive_motif_and_pocket_steering.png",
    ]
    for path in expected:
        assert Path(path).exists(), f"Missing figure: {path}"
        assert path in set(mf["figure_path"]), f"Figure not registered in manifest: {path}"


def test_gate_f_figure_module_imports_cleanly_on_cpu() -> None:
    """Verify Gate F plotting module imports cleanly without GPU/progen3 dependencies."""
    import analysis.visualization.milestone4_gate_f_figures as mod

    assert hasattr(mod, "generate_figure_1")
    assert hasattr(mod, "generate_figure_2")
    assert hasattr(mod, "generate_figure_3")


def test_gate_f_frontier_summaries_and_strict_directional_scorecard() -> None:
    """Verify Dec 25 Gate F autoregressive frontier CSVs, invariants, and strict directional scorecard."""
    sdir = Path("results/summaries/milestone4_gate_f")
    sc_path = sdir / "gate_f_frontier_scorecard.json"
    if not sc_path.exists():
        pytest.skip("Milestone 4 Gate F frontier summaries not present")

    sc = json.loads(sc_path.read_text())
    dose_df = pd.read_csv(sdir / "gate_f_frontier_dose_sweep.csv")
    pref_df = pd.read_csv(sdir / "gate_f_frontier_prefix_ablation.csv")
    off_df = pd.read_csv(sdir / "gate_f_frontier_offtarget_fluency.csv")

    assert sc["protected_artifacts_verified"] is True
    assert sc["reserved_368_cohort_untouched"] is True
    assert sc["strict_b1_invariants"]["all_passed"] is True
    assert sc["strict_b1_invariants"]["strict_b1_execution"] is True
    assert sc["strict_b1_invariants"]["greedy_nonzero_8s_hf_exact_match"] is True

    # All three frontier targets present in dose sweep, prefix ablation, and off-target check
    expected_targets = {"Gly193_z22583", "Cys191_220_z26019", "TrypChym_z17315"}
    assert set(dose_df["target_key"].unique()) == expected_targets
    assert set(pref_df["target_key"].unique()) == expected_targets
    assert set(off_df["target_key"].unique()) == expected_targets
    assert set(pref_df["prefix_regime"].unique()) == {"full_homologous", "medium_64aa", "short_24aa"}
    assert set(off_df["cohort"].unique()) == {"s8", "bg"}

    # Verify strict directional invariant on every passing condition in scorecard
    for hit in sc["strict_directional_passing_conditions"]:
        assert abs(hit["delta_fluency_nll"]) < 0.25
        assert hit["fisher_p_primary_vs_base"] < 0.01
        assert hit["fisher_p_primary_vs_orth"] < 0.01
        if hit["dose_sigma"] < 0:
            assert hit["primary_delta_vs_base"] < 0
            assert hit["primary_delta_vs_orth"] < 0
        else:
            assert hit["primary_delta_vs_base"] > 0
            assert hit["primary_delta_vs_orth"] > 0

    # Verify CSV strict pass count matches scorecard
    n_pass_csv = int(
        dose_df[(dose_df["condition_type"] == "target") & (dose_df["passes_gate_f_c3"])].shape[0]
        + pref_df[
            (pref_df["prefix_regime"] != "full_homologous")
            & (pref_df["condition_type"] == "target")
            & (pref_df["passes_gate_f_c3"])
        ].shape[0]
    )
    assert n_pass_csv == sc["n_strict_directional_passing_conditions"]


def test_gate_f_frontier_figure_registered_in_manifest() -> None:
    """Verify 300-DPI Gate F frontier figure exists and is registered in figures/figure_manifest.csv."""
    mf = pd.read_csv("figures/figure_manifest.csv")
    fig_path = "figures/milestone4_gate_f/03_gate_f_autoregressive_controllability_frontier.png"
    assert Path(fig_path).exists()
    assert fig_path in set(mf["figure_path"])


def test_gate_f_frontier_does_not_overwrite_historical_reports() -> None:
    """Dec 25 frontier report must exist separately while preserving Dec 24 report."""
    assert Path("project_reports/PROJECT_UPDATE_122426.md").exists()
    assert Path("project_reports/PROJECT_UPDATE_122526.md").exists()
