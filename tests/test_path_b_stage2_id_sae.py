"""Regression and scientific-invariant tests for Path B Stage 2 ID SAE training & fidelity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from topk_sae.models.in_distribution_training import (
    FROZEN_BENIGN_NORM_PATH,
    FROZEN_BENIGN_NORM_SHA256,
    FROZEN_TRIAL140_CHECKPOINT,
    FROZEN_TRIAL140_SHA256,
    apply_sae_reconstruction_patch,
    compute_additive_zero_delta_hidden,
    compute_residue_normalization,
    dictionary_diversity_from_counts,
    extract_residue_only_mask,
    train_in_distribution_sae,
    verify_frozen_artifacts_untouched,
    verify_split_disjointness,
)
from topk_sae.models.screening_sae import build_screening_sae


def test_residue_only_mask_excludes_exact_four_special_tokens():
    seq_lens = np.array([5, 10, 3], dtype=np.int64)
    raw_lens = seq_lens + 4
    mask = extract_residue_only_mask(raw_lens, seq_lens)
    assert int(mask.sum()) == int(seq_lens.sum())
    assert len(mask) == int(raw_lens.sum())
    # Sequence 0: indices 0..8 -> [0,1] and [7,8] False, [2..6] True
    assert not mask[0] and not mask[1]
    assert mask[2:7].all()
    assert not mask[7] and not mask[8]
    # Sequence 1: starts at 9, length 14 -> [9,10] and [21,22] False
    assert not mask[9] and not mask[10]
    assert mask[11:21].all()
    assert not mask[21] and not mask[22]
    # Bad boundary raises
    with pytest.raises(ValueError):
        extract_residue_only_mask(raw_lens + 1, seq_lens)


def test_residue_normalization_and_zero_delta_additive_invariant():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=2.5, scale=0.7, size=(512, 16)).astype(np.float16)
    x[:, 0] = 3.0  # constant column -> tests variance floor 1e-6
    mean, std = compute_residue_normalization(x, variance_floor=1e-6, chunk_size=128)
    assert mean.shape == (16,) and std.shape == (16,)
    assert np.isclose(float(std[0]), 1e-3, atol=1e-6)
    assert np.allclose(mean.numpy(), x.astype(np.float64).mean(axis=0), atol=1e-5)

    cfg = {"architecture": "topk", "d_in": 16, "d_sae": 64, "k": 4}
    sae = build_screening_sae(cfg).eval()
    # Nonzero decoder bias must NOT leak into additive zero-delta displacement!
    with torch.no_grad():
        sae.decoder.bias.fill_(5.0)
    hidden = torch.randn(1, 10, 16, dtype=torch.float32)
    h_steered, h_diff = compute_additive_zero_delta_hidden(hidden, sae, mean, std)
    assert h_diff == 0.0
    assert torch.equal(h_steered, hidden)

    # Residue-only patch must preserve [0, 1, -2, -1] untouched while modifying [2:-2]
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[:, 2:-2] = True
    h_res_patch, _ = apply_sae_reconstruction_patch(
        hidden, sae, mean, std, mask, patch_mode="residue_only_patch"
    )
    assert torch.equal(h_res_patch[:, :2, :], hidden[:, :2, :])
    assert torch.equal(h_res_patch[:, -2:, :], hidden[:, -2:, :])
    assert not torch.equal(h_res_patch[:, 2:-2, :], hidden[:, 2:-2, :])


def test_cpu_training_smoke_and_dictionary_diversity(tmp_path: Path):
    rng = np.random.default_rng(7)
    train_x = rng.normal(size=(256, 384)).astype(np.float16)
    test_x = rng.normal(size=(128, 384)).astype(np.float16)
    mean, std = compute_residue_normalization(train_x)
    cfg = {
        "architecture": "topk",
        "d_in": 384,
        "d_sae": 128,
        "k": 8,
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "batch_size": 64,
        "seed": 42,
        "data_seed": 42,
    }
    model, traj_df, summary = train_in_distribution_sae(
        train_residues_f16=train_x,
        test_residues_f16=test_x,
        input_mean=mean,
        input_std=std,
        output_dir=tmp_path,
        config=cfg,
        token_budget=128,
        milestone_tokens=(128,),
        checkpoint_milestones=(128,),
        device="cpu",
        backbone_hash="smoke",
    )
    assert summary["tokens_processed"] == 128
    assert summary["optimizer_steps"] == 2
    assert len(traj_df) == 1
    assert (tmp_path / "milestone_128.pt").exists()
    # Unit-norm decoder columns
    norms = model.decoder.weight.norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    div = dictionary_diversity_from_counts(np.array([10, 10, 0, 0]))
    assert np.isclose(div["utilization"], 0.5)
    assert np.isclose(div["inverse_simpson_effective_dict_size"], 2.0)


def test_stage2_outputs_invariants_and_anti_leakage():
    summary_dir = Path("results/summaries/path_b_id_protease_sae")
    manifest_path = summary_dir / "experiment_manifest_stage2.json"
    if not manifest_path.exists():
        pytest.skip("Path B Stage 2 outputs not yet generated")

    manifest = json.loads(manifest_path.read_text())
    assert manifest["anti_leakage"]["reserved_368_files_opened"] is False
    assert manifest["anti_leakage"]["zero_reserved_overlap_guaranteed"] is True
    assert manifest["frozen_artifacts_post"]["trial_140_checkpoint_sha256"] == FROZEN_TRIAL140_SHA256
    assert manifest["frozen_artifacts_post"]["benign_normalization_sha256"] == FROZEN_BENIGN_NORM_SHA256
    assert manifest["scientific_invariants"]["backbone_preserved"] is True
    assert manifest["scientific_invariants"]["hook_boundary_equivalence_passed"] is True
    assert manifest["scientific_invariants"]["identity_patch_max_abs_logit_diff"] <= 1e-6
    assert manifest["scientific_invariants"]["additive_zero_delta_max_abs_hidden_diff"] == 0.0
    assert manifest["scientific_invariants"]["additive_zero_delta_max_abs_logit_diff"] <= 1e-6

    fid = pd.read_csv(summary_dir / "stage2_behavioral_fidelity_comparison.csv")
    assert set(fid["model"]) == {"id_mixed_s1a70_l6_32k_k32", "trial_140_ood_benign"}
    assert set(fid["cohort"]) == {"benign_val_256", "s1a_val_256"}
    assert set(fid["patch_mode"]) == {"residue_only_patch", "full_sequence_patch"}
    assert len(fid) == 8

    fig_dir = Path("figures/path_b_id_protease_sae")
    assert (fig_dir / "03_stage2_id_sae_training_convergence.png").exists()
    assert (fig_dir / "04_stage2_behavioral_fidelity_id_vs_ood.png").exists()
    assert list(fig_dir.glob("*.pdf")) == []
    assert list(fig_dir.glob("*.svg")) == []

    # Verify split disjointness unconditionally (tracked CSVs) and live checkpoint hashes when local checkpoints exist
    if FROZEN_TRIAL140_CHECKPOINT.exists() and FROZEN_BENIGN_NORM_PATH.exists():
        frozen = verify_frozen_artifacts_untouched()
        assert frozen["trial_140_untouched"] and frozen["benign_normalization_untouched"]
    disjoint = verify_split_disjointness()
    assert disjoint["zero_reserved_overlap_guaranteed"]
