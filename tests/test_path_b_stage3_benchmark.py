"""Regression and scientific-invariant tests for Path B Stage 3 H2 benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from analysis.interpretability.path_b_stage3_benchmark import (
    EXPECTED_ID_NORM_SHA256,
    EXPECTED_ID_SAE_SHA256,
    cluster_cv_k_sparse_circuit,
    kish_effective_clusters,
    make_random_topk_matrix,
)
from topk_sae.models.in_distribution_training import (
    FROZEN_BENIGN_NORM_SHA256,
    FROZEN_TRIAL140_SHA256,
)


def test_k_sparse_circuit_recovers_compositional_two_feature_signal():
    rng = np.random.default_rng(11)
    n_clu = 60
    clu = np.repeat(np.arange(n_clu), 2)
    y_clu = np.array([1 if i < 30 else 0 for i in range(n_clu)], dtype=np.int8)
    y = np.repeat(y_clu, 2)
    # Two complementary sparse features (each captures ~half of positives cleanly)
    X = np.zeros((len(y), 40), dtype=np.float32)
    X[:30, 3] = 2.0 + rng.normal(0, 0.2, size=30)
    X[30:60, 7] = 2.0 + rng.normal(0, 0.2, size=30)
    X += np.maximum(0, rng.normal(-0.5, 0.3, size=X.shape)).astype(np.float32)

    res = cluster_cv_k_sparse_circuit(
        sp.csr_matrix(X), y, clu, k_values=(1, 2, 4), signed_directions=False, n_folds=5, seed=42, screen_top_m=12
    )
    from sklearn.metrics import roc_auc_score
    auc_k1 = roc_auc_score(y, res[1]["oof_scores"])
    auc_k2 = roc_auc_score(y, res[2]["oof_scores"])
    assert auc_k2 > auc_k1 + 0.15
    assert auc_k2 > 0.95


def test_kish_effective_clusters_and_random_projection_unit_norm():
    clu = np.array(["a", "a", "a", "a", "b", "c"])
    geff = kish_effective_clusters(clu)
    assert np.isclose(geff, 36.0 / (16.0 + 1.0 + 1.0))
    w = make_random_topk_matrix(16, 128, seed=1001)
    norms = np.linalg.norm(w, axis=0)
    assert np.allclose(norms, np.ones(128), atol=1e-5)


def test_stage3_outputs_reconciliation_and_png_only():
    summary_dir = Path("results/summaries/path_b_id_protease_sae")
    mpath = summary_dir / "experiment_manifest_stage3.json"
    if not mpath.exists():
        pytest.skip("Path B Stage 3 outputs not yet generated")

    manifest = json.loads(mpath.read_text())
    assert manifest["reserved_368_confirmation_untouched"] is True
    assert manifest["anti_leakage"]["zero_reserved_overlap_guaranteed"] is True
    assert manifest["id_sae_checkpoint_sha256"] == EXPECTED_ID_SAE_SHA256
    assert manifest["id_sae_norm_sha256"] == EXPECTED_ID_NORM_SHA256
    assert manifest["frozen_artifacts_post"]["trial_140_checkpoint_sha256"] == FROZEN_TRIAL140_SHA256
    assert manifest["frozen_artifacts_post"]["benign_normalization_sha256"] == FROZEN_BENIGN_NORM_SHA256
    # Verify recomputed GPU two-pass Trial 140 1-AA localization reconciles tightly
    # with the canonical CPU Stage 2 CSV (within 0.25 percentage points; exact same N/G/tokens)
    rec = manifest["canonical_trial140_reconciliation"]
    assert rec["trial_140_his_abs_diff"] < 2.5e-3
    assert rec["trial_140_ser_abs_diff"] < 2.5e-3

    loc = pd.read_csv(summary_dir / "id_vs_ood_localization.csv")
    assert set(loc["target"]) == {"act_site_his_exact", "act_site_ser_exact", "ps00134_span", "ps00135_span"}
    assert {"id_mixed_s1a70_l6_32k_k32", "trial_140_ood_benign", "random_32k_id_norm_5seed", "random_32k_benign_norm_5seed", "native_progen3_384", "pca_384_s1a70_residues"} <= set(loc["representation"])

    s1 = pd.read_csv(summary_dir / "id_vs_ood_s1_pocket.csv")
    assert {1, 2, 4, 8} <= set(s1[s1["method_type"] == "k_sparse_circuit"]["k_features"])

    spec = pd.read_csv(summary_dir / "id_vs_ood_specificity.csv")
    assert set(spec["cohort"]) == {"curation_matched", "hard_negative_s8"}
    assert set(spec["bg_fpr_ceiling"]) == {0.01, 0.05}

    red = pd.read_csv(summary_dir / "id_vs_ood_redundancy.csv")
    assert len(red) >= 6

    fig_dir = Path("figures/path_b_id_protease_sae")
    for fname in [
        "05_stage3_catalytic_localization_id_vs_ood.png",
        "06_stage3_s1_pocket_circuits_and_sparse_specificity.png",
        "07_stage3_redundancy_and_pocket_localization.png",
    ]:
        assert (fig_dir / fname).exists()
    assert list(fig_dir.glob("*.pdf")) == []
    assert list(fig_dir.glob("*.svg")) == []
