"""Focused regression & scientific-invariant tests for Stage 3 redundancy & synthesis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.interpretability.stage3_redundancy_and_synthesis import (
    THRESHOLD_SWEEP,
    analyze_candidate_pool_redundancy,
    cluster_average_activations,
    cluster_sweep_over_thresholds,
    compute_spectral_effective_dimensionality,
)


def test_spectral_effective_dimensionality_bounds_and_extremes():
    # Identity matrix (all orthogonal) -> PR == M, eRank == M
    I5 = np.eye(5)
    s_id = compute_spectral_effective_dimensionality(I5)
    assert np.isclose(s_id["participation_ratio"], 5.0)
    assert np.isclose(s_id["shannon_effective_rank"], 5.0)
    assert s_id["k_80pct_var"] == 4

    # All-ones matrix (perfect redundancy) -> PR == 1, eRank == 1
    O5 = np.ones((5, 5))
    s_one = compute_spectral_effective_dimensionality(O5)
    assert np.isclose(s_one["participation_ratio"], 1.0)
    assert np.isclose(s_one["shannon_effective_rank"], 1.0)
    assert s_one["k_95pct_var"] == 1


def test_threshold_sweep_is_monotone_and_decouples_geometry_vs_activation():
    rng = np.random.default_rng(17)
    # 12 features in 20-D space forming 3 orthogonal geometric blocks, but ONLY 2 activation blocks on S1A!
    d_in, m = 20, 12
    bases, _ = np.linalg.qr(rng.normal(size=(d_in, 3)))
    W = np.hstack([bases[:, i // 4 : i // 4 + 1] + 0.02 * rng.normal(size=(d_in, 1)) for i in range(m)])

    n_clu = 30
    clu_ids = np.repeat([f"c{i}" for i in range(n_clu)], 3)
    n_seq = len(clu_ids)
    # Two latent factors driving activations, orthogonal to block structure
    z_clu = rng.normal(size=(n_clu, 2))
    z_seq = np.repeat(z_clu, 3, axis=0)
    X_max = np.zeros((n_seq, m), dtype=np.float32)
    for j in range(m):
        X_max[:, j] = z_seq[:, j % 2] + 0.05 * rng.normal(size=n_seq)

    X_clu = cluster_average_activations(X_max, clu_ids)
    assert X_clu.shape == (n_clu, m)

    summ, sweep, raw = analyze_candidate_pool_redundancy(
        pool_name="syn",
        pool_description="synthetic",
        representation="mock",
        W_dec_pool=W,
        X_s1a_max_pool=X_max,
        X_s1a_mean_pool=X_max,
        s1a_clusters=clu_ids,
        thresholds=THRESHOLD_SWEEP,
    )
    assert summ["n_features"] == m
    assert summ["n_s1a_clusters"] == n_clu
    assert 2.5 <= summ["dec_participation_ratio"] <= 3.5
    assert 1.5 <= summ["act_clu_max_participation_ratio"] <= 2.5

    # UPGMA cluster count must be non-decreasing as similarity threshold tau increases!
    sw_df = pd.DataFrame(sweep)
    for mod, g in sw_df.groupby("similarity_modality"):
        g = g.sort_values("similarity_threshold")
        counts = g["n_clusters_upgma"].to_numpy()
        assert np.all(np.diff(counts) >= 0), f"Non-monotone cluster sweep for {mod}: {counts}"
        assert g["n_clusters_upgma"].iloc[0] >= 1 and g["n_clusters_upgma"].iloc[-1] <= m


def test_stage3_outputs_preregistration_and_png_only_figures(tmp_path):
    summary_dir = Path("results/summaries/trial_140_incremental_value")
    if not (summary_dir / "experiment_manifest_stage3.json").is_file():
        pytest.skip("Stage 3 summaries not yet generated")

    man = json.loads((summary_dir / "experiment_manifest_stage3.json").read_text())
    assert man["reserved_368_confirmation_untouched"] is True
    assert man["no_predetermined_cluster_count"] is True

    red = pd.read_csv(summary_dir / "redundancy_structure.csv")
    assert {"stage2_top66_pooling_pool", "broad_s1a_488_pool"}.issubset(set(red["pool_name"]))
    assert (red["act_clu_max_participation_ratio"] > 0).all()

    mat = pd.read_csv(summary_dir / "comparative_evidence_matrix.csv")
    assert {"trial_140_sae", "native_progen3_384", "pca_384_corpus_matched", "random_32k_topk32_5seed_mean"}.issubset(
        set(mat["representation"])
    )

    prereg = summary_dir / "preregistration_framework.md"
    assert prereg.is_file() and len(prereg.read_text()) > 1000

    from analysis.visualization.incremental_value_stage3_figures import generate_stage3_figures

    out = generate_stage3_figures(summary_dir=summary_dir, fig_dir=tmp_path)
    assert len(out["figures"]) == 2
    assert len(list(tmp_path.glob("*.png"))) == 2
    assert len(list(tmp_path.glob("*.pdf"))) == 0
    assert len(list(tmp_path.glob("*.svg"))) == 0
