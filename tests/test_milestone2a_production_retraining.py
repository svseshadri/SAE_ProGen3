"""Unit, scientific-invariant, and output regression tests for Milestone 2A."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from topk_sae.models.in_distribution_training import (
    compute_additive_zero_delta_hidden,
    sha256_file,
)
from topk_sae.models.production_mix_training import (
    FROZEN_SCREENING_SAE_PATH,
    FROZEN_SCREENING_SAE_SHA256,
    compute_auxk_loss,
    compute_mixture_normalization,
)
from topk_sae.models.screening_sae import build_screening_sae


def test_frozen_screening_sae_file_untouched():
    assert sha256_file(FROZEN_SCREENING_SAE_PATH) == FROZEN_SCREENING_SAE_SHA256


def test_exact_mixture_normalization_matches_weighted_moments():
    rng = np.random.default_rng(7)
    b = (rng.normal(2.0, 1.5, size=(4000, 16))).astype(np.float16)
    s = (rng.normal(-3.0, 0.5, size=(1000, 16))).astype(np.float16)
    # Exact 20% S1A matches simple concatenation of 4000 benign + 1000 s1a!
    mu, sd, meta = compute_mixture_normalization(b, s, s1a_fraction=0.20, variance_floor=1e-6)
    cat = np.concatenate([b.astype(np.float64), s.astype(np.float64)], axis=0)
    expected_mu = cat.mean(axis=0)
    expected_sd = np.sqrt(np.maximum(cat.var(axis=0), 1e-6))
    assert np.allclose(mu.numpy(), expected_mu, atol=1e-5)
    assert np.allclose(sd.numpy(), expected_sd, atol=1e-5)
    assert meta["s1a_fraction"] == 0.20


def test_auxk_loss_only_updates_dead_latents_and_preserves_zero_delta():
    torch.manual_seed(42)
    cfg = {"d_in": 16, "d_sae": 64, "k": 4, "architecture": "topk"}
    model = build_screening_sae(cfg)
    x = torch.randn(32, 16)
    out = model(x)

    # Mark last 16 latents dead; verify AuxK loss is finite, positive, and does NOT push grad through x_hat
    dead_mask = torch.zeros(64, dtype=torch.bool)
    dead_mask[48:] = True
    aux_loss, n_dead = compute_auxk_loss(
        x=x,
        x_hat=out["x_hat"],
        z_pre=out["z_pre"],
        decoder_weight=model.decoder.weight,
        dead_mask=dead_mask,
        k_aux=8,
    )
    assert n_dead == 16
    assert torch.isfinite(aux_loss) and float(aux_loss) > 0.0
    aux_loss.backward()
    # Live encoder rows [0:48] must receive exact zero gradient from AuxK!
    assert float(model.encoder.weight.grad[:48].abs().max()) == 0.0
    assert float(model.encoder.weight.grad[48:].abs().max()) > 0.0

    # Zero-dead-latent edge case returns exact 0
    zero_loss, n0 = compute_auxk_loss(x, out["x_hat"], out["z_pre"], model.decoder.weight, torch.zeros(64, dtype=torch.bool), k_aux=8)
    assert n0 == 0 and float(zero_loss) == 0.0

    # Canonical additive zero-delta invariant holds exactly
    mu = torch.randn(16)
    sd = torch.ones(16) * 2.0
    h = torch.randn(1, 10, 16)
    _, max_diff = compute_additive_zero_delta_hidden(h, model, mu, sd)
    assert max_diff == 0.0


def test_milestone2a_outputs_and_png_only():
    summary_dir = Path("results/summaries/path_b_production_retraining")
    mpath = summary_dir / "experiment_manifest_m2a.json"
    if not mpath.exists():
        pytest.skip("Milestone 2A outputs not yet generated")

    manifest = json.loads(mpath.read_text())
    assert manifest["reserved_368_confirmation_untouched"] is True
    assert manifest["anti_leakage"]["zero_reserved_overlap_guaranteed"] is True
    assert manifest["protected_artifacts_post"]["screening_sae_py_untouched"] is True
    assert manifest["protected_artifacts_post"]["trial_140_checkpoint_untouched"] is True
    assert manifest["protected_artifacts_post"]["stage2_id_sae_checkpoint_untouched"] is True
    assert manifest["scientific_invariants"]["identity_patch_max_abs_logit_diff"] <= 1e-6
    assert manifest["scientific_invariants"]["additive_zero_delta_max_abs_hidden_diff"] == 0.0
    assert manifest["scientific_invariants"]["additive_zero_delta_max_abs_logit_diff"] <= 1e-6

    fid = pd.read_csv(summary_dir / "screen_fidelity_comparison.csv")
    assert {"m2a_s1a05_fullseq_auxk", "m2a_s1a10_fullseq_auxk", "trial_140_ood_benign"} <= set(fid["model"])
    assert {"full_sequence_patch", "residue_only_patch"} == set(fid["patch_mode"])

    interp = pd.read_csv(summary_dir / "screen_interpretability_comparison.csv")
    assert {"act_site_his_exact", "act_site_ser_exact"} <= set(interp["task"])

    fig_dir = Path("figures/path_b_production_retraining")
    for fname in [
        "01_m2a_fidelity_and_special_token_safety.png",
        "02_m2a_interpretability_and_utilization_tradeoff.png",
    ]:
        assert (fig_dir / fname).exists()
    assert list(fig_dir.glob("*.pdf")) == []
    assert list(fig_dir.glob("*.svg")) == []
