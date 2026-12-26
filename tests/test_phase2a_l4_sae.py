"""CPU unit and schema tests for Phase 2A (Layer 4 TopKSAE Training & M3B Screen)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.phase2a_l4_sae.run_phase2a_l4_sae import (
    HIDDEN_INDEX_L4,
    P00760_REF_SEQ,
    _align_p00760_anchors,
    _bh_fdr,
    _fast_auroc_matrix,
    _fast_point_biserial,
    build_l4_matched_config,
)
from topk_sae.models.in_distribution_training import TRIAL140_MATCHED_CONFIG, verify_split_disjointness


SUMMARY_DIR = Path("results/summaries/phase2a_l4_sae")
FIG_PATH = Path("figures/phase2a_l4_sae/01_l4_sae_training_and_m3b_screen.png")


def test_l4_config_parity_with_layer6_seed137() -> None:
    """Layer 4 config must match Layer 6 seed 137 identically except hidden_index=4."""
    cfg = build_l4_matched_config(seed=137)
    assert cfg["hidden_index"] == HIDDEN_INDEX_L4 == 4
    assert cfg["architecture"] == TRIAL140_MATCHED_CONFIG["architecture"] == "topk"
    assert cfg["d_in"] == 384
    assert cfg["d_sae"] == 32768
    assert cfg["k"] == 32
    assert cfg["lr"] == pytest.approx(TRIAL140_MATCHED_CONFIG["lr"])
    assert cfg["weight_decay"] == pytest.approx(TRIAL140_MATCHED_CONFIG["weight_decay"])
    assert cfg["batch_size"] == 4096
    assert cfg["seed"] == 137
    assert cfg["data_seed"] == 137
    assert cfg["s1a_fraction"] == pytest.approx(0.10)
    assert cfg["benign_fraction"] == pytest.approx(0.90)
    assert cfg["k_aux"] == 512
    assert cfg["alpha_aux"] == pytest.approx(1.0 / 32.0)
    assert cfg["dead_token_threshold"] == 4_194_304
    assert cfg["token_processing_policy"] == "full_sequence_[0..L+3]"


def test_zero_overlap_against_reserved_cohort_without_opening_it() -> None:
    """Split disjointness guarantees zero overlap with reserved 368-protein cohort without opening it."""
    res = verify_split_disjointness()
    assert res["reserved_368_files_opened"] is False
    assert res["zero_reserved_overlap_guaranteed"] is True
    for pair_key in ("train_vs_val", "test_vs_val", "train_vs_test"):
        assert res[pair_key]["accession_overlap"] == 0
        assert res[pair_key]["exact_sequence_overlap"] == 0
        assert res[pair_key]["cluster_id_overlap"] == 0


def test_p00760_anchor_alignment_and_stats_helpers() -> None:
    anc = _align_p00760_anchors(P00760_REF_SEQ)
    assert anc is not None
    assert anc["aa_189"] == "D"
    assert anc["aa_195"] == "S"
    assert anc["pos_195"] - anc["pos_184"] == 11

    # Synthetic perfect-separation and constant-column edge cases
    X = np.array([[0.0, 1.0, 5.0], [0.0, 2.0, 5.0], [10.0, 0.0, 5.0], [12.0, 0.0, 5.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    auroc = _fast_auroc_matrix(X, y)
    r, p = _fast_point_biserial(X, y)
    q = _bh_fdr(p)
    assert auroc[0] == pytest.approx(1.0)
    assert auroc[1] == pytest.approx(0.0)
    assert auroc[2] == pytest.approx(0.5)
    assert r[0] > 0.95
    assert r[1] < -0.90
    assert r[2] == pytest.approx(0.0)
    assert np.all((q >= 0.0) & (q <= 1.0))


def test_phase2a_canonical_summaries_schema() -> None:
    """Validate canonical Phase 2A summary outputs and publication figure."""
    scorecard_path = SUMMARY_DIR / "l4_sae_fidelity_scorecard.json"
    metrics_path = SUMMARY_DIR / "l4_sae_training_metrics.csv"
    cands_path = SUMMARY_DIR / "l4_m3b_s1a_top_candidates.csv"

    assert scorecard_path.exists(), f"Missing {scorecard_path}"
    assert metrics_path.exists(), f"Missing {metrics_path}"
    assert cands_path.exists(), f"Missing {cands_path}"
    assert FIG_PATH.exists(), f"Missing {FIG_PATH}"

    sc = json.loads(scorecard_path.read_text())
    assert sc["status"] == "COMPLETE"
    assert sc["reserved_cohort_opened"] is False
    assert sc["hidden_index"] == 4
    assert sc["tokens_processed"] == 268_435_456
    assert sc["optimizer_steps"] == 65_536
    assert sc["invariants"]["hook_boundary_equivalence_passed"] is True
    assert sc["invariants"]["identity_patch_max_abs_logit_diff"] <= 1e-6
    assert sc["invariants"]["additive_zero_delta_max_abs_hidden_diff"] <= 1e-7
    assert sc["invariants"]["additive_zero_delta_max_abs_logit_diff"] <= 1e-6
    assert sc["protected_artifacts_untouched_pre"] is True
    assert sc["protected_artifacts_untouched_post"] is True

    for cohort in ("benign_val_256", "s1a_val_256"):
        for pmode in ("full_sequence_patch", "residue_only_patch"):
            c = sc["cohorts"][cohort][pmode]
            assert c["n_sequences"] == 256
            assert 0.0 <= c["explained_variance_mean"] <= 1.0
            assert 0.0 <= c["reconstruction_cosine_mean"] <= 1.0
            assert np.isfinite(c["ce_loss_recovered_corpus"])

    mdf = pd.read_csv(metrics_path)
    assert len(mdf) >= 100
    assert int(mdf["tokens_processed"].max()) == 268_435_456
    for col in (
        "optimizer_step",
        "tokens_processed",
        "normalized_reconstruction_mse",
        "auxk_loss",
        "dead_latent_fraction_auxk",
        "mean_l0",
        "val_fvu",
        "val_r2",
    ):
        assert col in mdf.columns

    cdf = pd.read_csv(cands_path)
    assert len(cdf) == 50
    assert cdf["latent_id"].nunique() == 50
    for col in (
        "rank",
        "selection_category",
        "latent_id",
        "s1a_auroc",
        "s1a_point_biserial_r",
        "s1a_q_value_bh",
        "d189_vs_sgma189_auroc",
        "d189_vs_sgma189_r",
        "d189_vs_sgma189_q_bh",
        "val512_sigma_active",
    ):
        assert col in cdf.columns
