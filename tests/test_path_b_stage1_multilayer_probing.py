"""Focused regression & scientific-invariant tests for Path B Stage 1 memmap audit & multi-layer probing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.interpretability.path_b_multilayer_probing import (
    _kish_effective_clusters,
    cluster_cv_l2_linear_probe,
    evaluate_token_layer_probes_gpu,
)


def test_cluster_cv_l2_linear_probe_recovers_multifeature_signal_without_leakage():
    rng = np.random.default_rng(101)
    n_pos_clu, n_neg_clu = 20, 20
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

    # Signal distributed across 4 features (individually noisy, jointly cleanly separable!)
    X = rng.normal(0.0, 1.0, size=(n, 16))
    for j in range(4):
        X[:, j] += 1.5 * y
    cv1 = cluster_cv_l2_linear_probe(X, y, clu, n_folds=5, seed=42, c_grid=(0.1, 1.0))
    cv2 = cluster_cv_l2_linear_probe(X, y, clu, n_folds=5, seed=42, c_grid=(0.1, 1.0))
    assert np.array_equal(cv1["oof_scores"], cv2["oof_scores"])
    assert cv1["fold_mean_auroc"] > 0.95
    assert np.isclose(_kish_effective_clusters(clu[y == 1]), 20.0)


def test_token_layer_probe_and_single_neuron_cpu_smoke():
    rng = np.random.default_rng(202)
    n_seq, seq_len, d = 25, 30, 12
    X = rng.normal(0.0, 0.5, size=(n_seq * seq_len, d)).astype(np.float16)
    y = np.zeros(n_seq * seq_len, dtype=np.int8)
    tok_seq_idx = np.repeat(np.arange(n_seq, dtype=np.int32), seq_len)
    clu = np.array([f"c{i}" for i in range(n_seq)])
    lengths = np.full(n_seq, seq_len, dtype=np.int64)
    eval_mask = np.ones(n_seq, dtype=bool)
    # Place 1-AA catalytic residue at position 10 in every sequence with multi-feature signal
    for i in range(n_seq):
        pos = i * seq_len + 10
        y[pos] = 1
        X[pos, 0] = 2.0
        X[pos, 1] = -2.0
        X[pos, 2] = 2.0

    out = evaluate_token_layer_probes_gpu(
        X_tok_f16=X,
        y_tok=y,
        tok_seq_idx=tok_seq_idx,
        seq_clusters=clu,
        seq_lengths=lengths,
        eval_seq_mask=eval_mask,
        device="cpu",
        n_folds=5,
        n_boot=100,
        seed=42,
    )
    assert out["l2_linear_probe"]["cw_oof_auprc"] > 0.95
    assert out["single_native_neuron"]["cw_oof_auprc"] > 0.50
    assert out["l2_linear_probe"]["cw_oof_auprc"] >= out["single_native_neuron"]["cw_oof_auprc"] - 0.05


def test_path_b_stage1_outputs_anti_leakage_and_png_only_figures(tmp_path):
    summary_dir = Path("results/summaries/path_b_id_protease_sae")
    if not (summary_dir / "experiment_manifest_stage1.json").is_file():
        pytest.skip("Path B Stage 1 summaries not yet generated")

    audit = json.loads((summary_dir / "mixed_memmap_audit.json").read_text())
    assert audit["anti_leakage"]["reserved_368_files_opened"] is False
    assert audit["anti_leakage"]["s1a70_train_vs_s1a70_val"]["zero_overlap_with_reserved_368_guaranteed"] is True
    assert audit["anti_leakage"]["s1a70_test_vs_s1a70_val"]["zero_overlap_with_reserved_368_guaranteed"] is True

    man = json.loads((summary_dir / "experiment_manifest_stage1.json").read_text())
    assert man["reserved_368_confirmation_untouched"] is True
    assert man["trial_140_frozen_untouched"] is True
    assert man["live_vs_cached_layer6_passed"] is True

    df = pd.read_csv(summary_dir / "multilayer_probe_scan.csv")
    assert set(df["layer_index"].unique()) == set(range(man["n_layers_scanned"]))
    assert {
        "within_s1a_ec_trypsin_vs_chymotrypsin",
        "within_s1a_ec_basic_vs_hydrophobic_s1",
        "act_site_his_exact",
        "act_site_ser_exact",
        "hard_negative_s8",
    }.issubset(set(df["task"].unique()))

    from analysis.visualization.path_b_stage1_figures import generate_path_b_stage1_figures

    out = generate_path_b_stage1_figures(summary_dir=summary_dir, fig_dir=tmp_path)
    assert len(out["figures"]) == 2
    assert len(list(tmp_path.glob("*.png"))) == 2
    assert len(list(tmp_path.glob("*.pdf"))) == 0
    assert len(list(tmp_path.glob("*.svg"))) == 0
