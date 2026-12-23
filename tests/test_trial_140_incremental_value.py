"""Regression and scientific-invariant tests for Stage 1 incremental interpretability."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    build_curation_matched_cohort,
    cluster_cv_single_best_equalized,
    compute_effective_sample_size,
    compute_population_composition,
)
from analysis.visualization.incremental_value_stage1_figures import generate_stage1_figures


def _make_synthetic_cohort(n_pos_clu: int = 12, n_neg_clu: int = 20, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    idx = 0
    for c in range(n_pos_clu):
        sz = 4 if c == 0 else int(rng.integers(1, 3))
        for _ in range(sz):
            rows.append(
                {
                    "accession": f"POS{idx:04d}",
                    "entry_name": f"P_{idx}",
                    "reviewed": c < 2,  # small reviewed subset
                    "organism": "OrgA",
                    "taxon_id": 100 + (c % 5),
                    "sequence": "A" * int(rng.integers(200, 280)),
                    "length": int(rng.integers(200, 280)),
                    "class_label": 1,
                    "class_name": "S1A",
                    "cluster_id": f"pos_c{c}",
                    "interpro_ids": "IPR001314",
                    "prosite_ids": "PS00134",
                }
            )
            idx += 1
    for c in range(n_neg_clu):
        sz = int(rng.integers(1, 3))
        for _ in range(sz):
            rows.append(
                {
                    "accession": f"NEG{idx:04d}",
                    "entry_name": f"N_{idx}",
                    "reviewed": True,
                    "organism": "OrgB",
                    "taxon_id": 200 + (c % 7),
                    "sequence": "C" * int(rng.integers(200, 280)),
                    "length": int(rng.integers(200, 280)),
                    "class_label": 0,
                    "class_name": "BG",
                    "cluster_id": f"neg_c{c}",
                    "interpro_ids": "IPR027417",
                    "prosite_ids": "",
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_effective_sample_size_and_cluster_weight_normalization():
    df = _make_synthetic_cohort()
    w = _sequence_and_cluster_weights(df["cluster_id"].to_numpy())
    # Each cluster must sum to exact 1.0, and total weight must equal number of clusters!
    per_clu_sum = df.assign(w=w).groupby("cluster_id")["w"].sum()
    assert np.allclose(per_clu_sum.to_numpy(), 1.0, atol=1e-12)
    assert np.isclose(w.sum(), df["cluster_id"].nunique(), atol=1e-12)

    ess = pd.DataFrame(compute_effective_sample_size(df, "syn"))
    pos_row = ess[ess["subgroup"] == "positive_s1a"].iloc[0]
    assert pos_row["n_clusters"] == 12
    assert pos_row["kish_effective_clusters"] <= pos_row["n_clusters"]
    assert pos_row["kish_design_effect"] >= 1.0
    assert 0.0 < pos_row["top10_clusters_seq_share"] <= 1.0


def test_population_composition_and_curation_matching_deterministic():
    df = _make_synthetic_cohort(n_pos_clu=15, n_neg_clu=30, seed=11)
    s1a = df[df["class_label"] == 1].copy()
    rev_bg = df[df["class_label"] == 0].copy()
    # Create synthetic unreviewed TrEMBL pool
    trembl = rev_bg.copy()
    trembl["accession"] = "TR_" + trembl["accession"]
    trembl["cluster_id"] = "tr_" + trembl["cluster_id"]
    trembl["reviewed"] = False

    cm1, m1 = build_curation_matched_cohort(s1a, rev_bg, trembl, target_bg_total=len(rev_bg), seed=42)
    cm2, m2 = build_curation_matched_cohort(s1a, rev_bg, trembl, target_bg_total=len(rev_bg), seed=42)
    pd.testing.assert_frame_equal(cm1, cm2)
    assert m1 == m2
    assert abs(m1["s1a_reviewed_frac"] - m1["bg_reviewed_frac"]) < 0.05

    comp = compute_population_composition(cm1, "cm_test")
    assert comp["n_sequences"] == len(cm1)
    assert comp["n_clusters"] == cm1["cluster_id"].nunique()
    assert 0.0 < comp["seq_weighted_prevalence_noskill_auprc"] < 1.0
    assert 0.0 < comp["cluster_weighted_prevalence_noskill_auprc"] < 1.0


def test_equalized_cv_and_weighted_bootstrap_reproducibility():
    df = _make_synthetic_cohort(n_pos_clu=15, n_neg_clu=25, seed=19)
    rng = np.random.default_rng(19)
    y = df["class_label"].to_numpy(dtype=np.int8)
    clu = df["cluster_id"].to_numpy()
    n = len(df)

    # Dense signed matrix where col 3 has NEGATIVE correlation with y -> signed search must flip it!
    X_dense = rng.normal(0, 1.0, size=(n, 8)).astype(np.float32)
    X_dense[:, 3] = -3.0 * y + rng.normal(0, 0.3, size=n)
    cv1 = cluster_cv_single_best_equalized(X_dense, y, clu, n_folds=5, seed=42, signed_directions=True)
    cv2 = cluster_cv_single_best_equalized(X_dense, y, clu, n_folds=5, seed=42, signed_directions=True)
    assert np.array_equal(cv1["oof_scores"], cv2["oof_scores"])
    assert cv1["fold_mean_auroc"] > 0.95

    # Sparse nonnegative matrix where col 5 has positive signal
    X_sp = np.maximum(0.0, rng.normal(0, 0.5, size=(n, 12))).astype(np.float32)
    X_sp[:, 5] = 2.5 * y + np.abs(rng.normal(0, 0.2, size=n))
    cv_sp = cluster_cv_single_best_equalized(sp.csr_matrix(X_sp), y, clu, n_folds=5, seed=42, signed_directions=False)
    assert cv_sp["fold_mean_auroc"] > 0.95

    boot = _paired_cluster_bootstrap_weighted(y, cv1["oof_scores"], cv_sp["oof_scores"], clu, n_boot=100, seed=42)
    assert boot["seq_oof_auroc"] > 0.95 and boot["cw_oof_auroc"] > 0.95
    assert boot["seq_oof_auroc_ci_low"] <= boot["seq_oof_auroc"] <= boot["seq_oof_auroc_ci_high"]
    assert boot["n_valid_bootstraps"] == 100


def test_stage1_provenance_and_figure_reproduction_png_only(tmp_path):
    summary_dir = Path("results/summaries/trial_140_incremental_value")
    if not (summary_dir / "experiment_manifest.json").is_file():
        pytest.skip("Stage 1 summaries not yet generated")

    prov = json.loads((summary_dir / "external_data_provenance.json").read_text())
    assert prov["trembl_background"]["mmseqs_screening"]["post_filter_70pct_hits_vs_s1a70_all"] == 0
    assert prov["s8_subtilisin_hard_negatives"]["mmseqs_screening"]["post_filter_70pct_hits_vs_s1a70_all"] == 0
    assert prov["progen3_extraction"]["live_vs_cached_checks_passed"] is True

    man = json.loads((summary_dir / "experiment_manifest.json").read_text())
    assert man["reserved_368_confirmation_untouched"] is True
    assert man["corpus_matched_pca_fit"]["s1a_sequences_in_fit_corpus"] == 0

    out = generate_stage1_figures(summary_dir=summary_dir, fig_dir=tmp_path)
    assert len(out["figures"]) == 3
    assert len(list(tmp_path.glob("*.png"))) == 3
    assert len(list(tmp_path.glob("*.pdf"))) == 0
    assert len(list(tmp_path.glob("*.svg"))) == 0
