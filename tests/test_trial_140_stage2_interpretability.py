"""Focused regression & scientific-invariant tests for Stage 2 interpretability benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from analysis.interpretability.stage2_interpretability import (
    PS00134_REGEX,
    PS00135_REGEX,
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _noskill_binary_metrics,
    _optimal_f1_threshold,
    _paired_cluster_bootstrap_binary,
    _strict_upper_threshold,
    evaluate_residue_localization_two_pass_gpu,
    evaluate_sparse_specificity_cv,
)


def test_strict_upper_threshold_handles_ties_and_ceilings():
    # Heavily tied sparse zeros: 96 zeros and 4 nonzeros out of 100 negatives
    neg = np.array([0.0] * 96 + [0.5, 1.0, 2.0, 3.0])
    tau5 = _strict_upper_threshold(neg, 0.05)
    assert (neg > tau5).mean() <= 0.05 + 1e-12
    assert tau5 == 0.0

    tau1 = _strict_upper_threshold(neg, 0.01)
    assert (neg > tau1).mean() <= 0.01 + 1e-12
    assert (neg > tau1).sum() == 1

    # All-tied negatives: strictly > tau must yield 0 FPR
    neg_tied = np.zeros(50)
    tau_t = _strict_upper_threshold(neg_tied, 0.05)
    assert (neg_tied > tau_t).sum() == 0


def test_sparse_specificity_cv_both_regimes_and_infeasible_dense_natural():
    rng = np.random.default_rng(123)
    n_pos_clu, n_neg_clu = 15, 30
    y_list, clu_list = [], []
    for c in range(n_pos_clu):
        y_list.extend([1, 1])
        clu_list.extend([f"p{c}", f"p{c}"])
    for c in range(n_neg_clu):
        y_list.extend([0, 0])
        clu_list.extend([f"n{c}", f"n{c}"])
    y = np.array(y_list, dtype=np.int8)
    clu = np.array(clu_list)
    n = len(y)

    # Sparse matrix where feature 4 fires on 90% of positives and 0% of negatives
    X_sp = np.zeros((n, 10), dtype=np.float32)
    X_sp[:, 0] = rng.uniform(0.1, 1.0, size=n)  # always fires (100% BG FPR)
    pos_idx = np.flatnonzero(y == 1)
    X_sp[pos_idx[: int(0.9 * len(pos_idx))], 4] = rng.uniform(1.0, 3.0, size=int(0.9 * len(pos_idx)))
    cv_nat = evaluate_sparse_specificity_cv(
        sp.csr_matrix(X_sp), y, clu, max_bg_fpr=0.05, regime="natural_zero_threshold", signed_directions=False, n_folds=5, seed=42
    )
    assert cv_nat["feasible"] is True
    bm = _paired_cluster_bootstrap_binary(y, cv_nat["oof_pred"], None, clu, n_boot=100, seed=42)
    assert bm["seq_actual_bg_fpr"] == 0.0
    assert bm["seq_recall"] >= 0.85
    assert bm["seq_f1_ci_low"] <= bm["seq_f1"] <= bm["seq_f1_ci_high"]

    # Dense strictly positive matrix (every feature > 0 everywhere) -> infeasible under natural_zero_threshold
    # but FEASIBLE with high F1 under oof_calibrated_threshold!
    X_dense = rng.uniform(1.0, 2.0, size=(n, 6)).astype(np.float32)
    X_dense[:, 2] = np.where(y == 1, 5.0, 1.5) + rng.normal(0, 0.1, size=n)
    cv_dense_nat = evaluate_sparse_specificity_cv(
        X_dense, y, clu, max_bg_fpr=0.05, regime="natural_zero_threshold", signed_directions=True, n_folds=5, seed=42
    )
    assert cv_dense_nat["feasible"] is False

    cv_dense_cal = evaluate_sparse_specificity_cv(
        X_dense, y, clu, max_bg_fpr=0.05, regime="oof_calibrated_threshold", signed_directions=True, n_folds=5, seed=42
    )
    assert cv_dense_cal["feasible"] is True
    bm_cal = _paired_cluster_bootstrap_binary(y, cv_dense_cal["oof_pred"], cv_nat["oof_pred"], clu, n_boot=100, seed=42)
    assert bm_cal["seq_recall"] > 0.90
    assert bm_cal["seq_actual_bg_fpr"] <= 0.10


def test_two_pass_residue_localization_and_binned_bootstrap_exactness():
    rng = np.random.default_rng(77)
    n_seq = 25
    seq_len = 40
    raw_acts = []
    y_tok_list = []
    clu = np.array([f"c{i}" for i in range(n_seq)])
    tok_seq_idx = []
    for i in range(n_seq):
        a = rng.normal(0, 0.2, size=(seq_len, 8)).astype(np.float32)
        yt = np.zeros(seq_len, dtype=np.int8)
        yt[15:18] = 1  # 3-AA motif
        a[15:18, 5] = 4.0 + rng.normal(0, 0.1, size=3)  # strong positive signal in dim 5
        raw_acts.append(a)
        y_tok_list.append(yt)
        tok_seq_idx.extend([i] * seq_len)

    y_tok = np.concatenate(y_tok_list)
    offsets = np.arange(0, (n_seq + 1) * seq_len, seq_len, dtype=np.int64)
    bundle = {
        "offsets": offsets,
        "lengths": np.full(n_seq, seq_len, dtype=np.int64),
        "total_tokens": n_seq * seq_len,
        "tok_seq_idx": np.array(tok_seq_idx, dtype=np.int32),
        "has_ps135": np.ones(n_seq, dtype=np.int8),
        "targets": {
            "mock_motif": {
                "y_tok": y_tok,
                "eval_mask": np.ones(n_seq * seq_len, dtype=np.bool_),
                "seq_mask": np.ones(n_seq, dtype=np.bool_),
            }
        },
    }
    res = evaluate_residue_localization_two_pass_gpu(
        s1a_raw_acts=raw_acts,
        s1a_clusters=clu,
        residue_bundle=bundle,
        encoder_fn=lambda xb: torch.relu(xb),
        d_rep=8,
        signed_directions=False,
        device="cpu",
        n_folds=5,
        seed=42,
        top_k_screen=4,
    )
    r = res["mock_motif"]
    assert r["fold_mean_auprc"] > 0.99
    assert all(d == (5, 1) for d in r["fold_dirs"])

    tok_cw = np.full(len(y_tok), 1.0 / seq_len, dtype=np.float64)
    _, tok_clu_inv = np.unique(clu[bundle["tok_seq_idx"]], return_inverse=True)
    ap = _fast_binned_cluster_bootstrap_auprc(
        y_tok=y_tok, scores_rep=r["oof_cal_scores"], scores_ref=None,
        tok_clu_inv=tok_clu_inv, n_clu=n_seq, tok_cw=tok_cw, n_boot=100, seed=42,
    )
    assert ap["tok_oof_auprc"] > 0.99
    assert ap["tok_oof_auprc_ci_low"] <= ap["tok_oof_auprc"] <= ap["tok_oof_auprc_ci_high"]

    ns = _noskill_binary_metrics(0.5, 0.05)
    assert np.isclose(ns["noskill_f1"], 2 * 0.5 * 0.05 / 0.55)
    assert PS00134_REGEX.search("LTAAHC") is not None
    assert PS00135_REGEX.search("DSCKGDSGGPLI") is not None


def test_stage2_outputs_and_png_only_figures(tmp_path):
    summary_dir = Path("results/summaries/trial_140_incremental_value")
    if not (summary_dir / "experiment_manifest_stage2.json").is_file():
        pytest.skip("Stage 2 summaries not yet generated")

    man = json.loads((summary_dir / "experiment_manifest_stage2.json").read_text())
    assert man["reserved_368_confirmation_untouched"] is True
    assert man["corpus_matched_pca_fit"]["s1a_sequences_in_fit_corpus"] == 0

    sp_df = pd.read_csv(summary_dir / "sparse_specificity.csv")
    assert set(sp_df["cohort"].unique()) == {"curation_matched", "hard_negative_s8"}
    assert set(sp_df["bg_fpr_ceiling"].unique()) == {0.05, 0.01}

    loc_df = pd.read_csv(summary_dir / "residue_localization.csv")
    assert {"ps00134_span", "ps00135_span", "act_site_his_exact", "act_site_ser_exact"}.issubset(set(loc_df["target"].unique()))

    wf_df = pd.read_csv(summary_dir / "within_family_baselines.csv")
    assert {"within_s1a_ps00134", "within_s1a_ps00135"}.issubset(set(wf_df["task"].unique()))

    from analysis.visualization.incremental_value_stage2_figures import generate_stage2_figures

    out = generate_stage2_figures(summary_dir=summary_dir, fig_dir=tmp_path)
    assert len(out["figures"]) == 3
    assert len(list(tmp_path.glob("*.png"))) == 3
    assert len(list(tmp_path.glob("*.pdf"))) == 0
    assert len(list(tmp_path.glob("*.svg"))) == 0
