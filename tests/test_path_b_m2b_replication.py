"""Unit, scientific-invariant, and output regression tests for Milestone 2B 3-seed replication."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from analysis.dictionary.cross_seed_mechanistic_correspondence import (
    cluster_averaged_feature_vector,
    evaluate_concept_pair_correspondence,
    normalize_decoder_columns,
    random_pair_cosine_null,
    residue_peak_overlap_metrics,
)


def test_cross_seed_correspondence_math_recovers_exact_match_and_null():
    rng = np.random.default_rng(7)
    w_a = normalize_decoder_columns(rng.normal(size=(32, 64)))
    w_b = normalize_decoder_columns(rng.normal(size=(32, 64)))
    # Plant exact copy of latent 5 from seed A into latent 19 of seed B
    w_b[:, 19] = w_a[:, 5]

    null = random_pair_cosine_null(w_a, w_b, n_pairs=2000, seed=42)
    assert abs(null["null_cos_mean"]) < 0.05
    assert 0.25 < null["null_cos_p99"] < 0.70

    # Plant identical cluster-level activations and residue peaks
    x_a = sp.csr_matrix(rng.uniform(0, 1, size=(20, 64)))
    x_b = sp.csr_matrix(rng.uniform(0, 1, size=(20, 64)))
    col = rng.uniform(0, 5, size=(20, 1))
    x_a_d = x_a.toarray(); x_a_d[:, 5] = col.ravel()
    x_b_d = x_b.toarray(); x_b_d[:, 19] = (2.0 * col.ravel())
    clusters = np.repeat(np.arange(10), 2)

    fired_a = np.array([True] * 10 + [False] * 10)
    peak_a = np.array([40] * 10 + [-1] * 10)
    ser_pos = np.array([26] * 20)  # offset = +14

    row = evaluate_concept_pair_correspondence(
        concept_name="synthetic_val213",
        match_type="task_matched_cv",
        seed_a=42,
        seed_b=137,
        latent_a=5,
        latent_b=19,
        w_a_unit=w_a,
        w_b_unit=w_b,
        x_s1a_a_csr=sp.csr_matrix(x_a_d),
        x_s1a_b_csr=sp.csr_matrix(x_b_d),
        s1a_clusters=clusters,
        null_stats=null,
        fired_a=fired_a,
        peak_a=peak_a,
        fired_b=fired_a.copy(),
        peak_b=peak_a.copy(),
        ser195_pos=ser_pos,
    )
    assert np.isclose(row["decoder_cosine"], 1.0, atol=1e-4)
    assert row["matched_is_top1_geom"] is True
    assert np.isclose(row["act_clu_pearson_r"], 1.0, atol=1e-4)
    assert np.isclose(row["act_clu_spearman_rho"], 1.0, atol=1e-4)
    assert row["peak_exact_match_rate"] == 1.0
    assert row["median_offset_vs_ser195_a"] == 14.0
    assert row["median_offset_vs_ser195_b"] == 14.0


def test_cluster_averaged_vector_and_peak_overlap_edge_cases():
    x = sp.csr_matrix(np.array([[2.0], [4.0], [10.0]]))
    v = cluster_averaged_feature_vector(x, 0, np.array(["c1", "c1", "c2"]))
    assert np.allclose(v, [3.0, 10.0])

    ov = residue_peak_overlap_metrics(
        np.array([True, False]), np.array([10, -1]),
        np.array([False, True]), np.array([-1, 10]),
    )
    assert ov["n_cofired_seqs"] == 0
    assert ov["cofiring_jaccard"] == 0.0
    assert np.isnan(ov["peak_exact_match_rate"])


def test_milestone2b_outputs_and_png_only():
    summary_dir = Path("results/summaries/path_b_production_retraining")
    mpath = summary_dir / "experiment_manifest_m2b.json"
    if not mpath.exists():
        pytest.skip("Milestone 2B outputs not yet generated")

    manifest = json.loads(mpath.read_text())
    assert manifest["seeds"] == [42, 137, 256]
    assert manifest["reserved_368_confirmation_untouched"] is True
    assert manifest["anti_leakage"]["zero_reserved_overlap_guaranteed"] is True
    assert manifest["protected_artifacts_post"]["screening_sae_py_untouched"] is True
    assert manifest["protected_artifacts_post"]["trial_140_checkpoint_untouched"] is True
    assert manifest["protected_artifacts_post"]["m2a_s1a10_seed42_checkpoint_untouched"] is True
    assert manifest["scientific_invariants"]["identity_patch_max_abs_logit_diff"] <= 1e-6
    assert manifest["scientific_invariants"]["additive_zero_delta_max_abs_hidden_diff"] == 0.0
    assert manifest["scientific_invariants"]["additive_zero_delta_max_abs_logit_diff"] <= 1e-6

    fid = pd.read_csv(summary_dir / "m2b_3seed_fidelity_summary.csv")
    assert {"m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256", "m2a_s1a10_3seed_mean", "m2a_s1a10_3seed_sd"} <= set(fid["model"])

    interp = pd.read_csv(summary_dir / "m2b_3seed_interpretability_summary.csv")
    assert {"m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256", "m2a_s1a10_3seed_mean", "m2a_s1a10_3seed_sd"} <= set(interp["model"])

    corr = pd.read_csv(summary_dir / "m2b_cross_seed_correspondence.csv")
    assert {"42-137", "42-256", "137-256"} == set(corr["seed_pair"])
    assert {"act_site_his_exact_1aa", "act_site_ser_exact_1aa"} <= set(corr["concept"])

    fig_dir = Path("figures/path_b_production_retraining")
    for fname in [
        "03_m2b_3seed_stability_fidelity_and_interpretability.png",
        "04_m2b_cross_seed_mechanistic_correspondence.png",
    ]:
        assert (fig_dir / fname).exists()
    assert list(fig_dir.glob("*.pdf")) == []
    assert list(fig_dir.glob("*.svg")) == []
