"""Targeted regression and scientific-invariant tests for Trial 140 observational feature discovery."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import statsmodels.api as sm
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from analysis.interpretability.observational_benchmark import bh_preserving_missing
from analysis.interpretability.trial_140_feature_discovery import (
    EXPECTED_TRIAL_140_CHECKPOINT,
    EXPECTED_TRIAL_140_SHA256,
    ConceptSpec,
    _sparse_exact_auroc_auprc,
    apply_reserved_cohort_exclusion,
    build_annotation_contract,
    categorize_candidates,
    cluster_block_permutation_pvalues,
    cluster_robust_cr1_tests,
    extract_dictionary_activations_streaming,
    screen_single_concept,
    validate_sequence_alignment_and_boundaries,
    validate_streaming_against_dense_reference,
    verify_trial_140_checkpoint,
)
from topk_sae.models.screening_sae import ScreeningSAE


def _synthetic_sae_and_raw(n_seq: int = 12, d_in: int = 16, d_sae: int = 32, k: int = 4, seed: int = 7):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sae = ScreeningSAE(d_in=d_in, d_sae=d_sae, k=k, architecture="topk").eval()
    # Force latent 0 to be dead (large negative bias) and latent 1 to fire strongly
    with torch.no_grad():
        sae.encoder.weight[0].zero_()
        sae.encoder.bias[0] = -1e6
    mean = torch.from_numpy(rng.normal(0, 0.5, size=(d_in,)).astype(np.float32))
    std = torch.from_numpy(rng.uniform(0.5, 2.0, size=(d_in,)).astype(np.float32))

    aa_lens = rng.integers(8, 20, size=n_seq)
    seqs = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=L)) for L in aa_lens]
    lengths = aa_lens + 4
    total_tok = int(lengths.sum())
    acts = rng.normal(0, 1.0, size=(total_tok, d_in)).astype(np.float16)
    seq_ids = np.repeat(np.arange(n_seq, dtype=np.int64), lengths)
    offsets = np.r_[0, np.cumsum(lengths)]
    tok_pos = np.arange(total_tok, dtype=np.int64) - np.repeat(offsets[:-1], lengths)

    df = pd.DataFrame(
        {
            "source_row_id": np.arange(n_seq, dtype=np.int64),
            "accession": [f"ACC{i:03d}" for i in range(n_seq)],
            "sequence": seqs,
            "length": aa_lens,
            "class_label": [1 if i < n_seq // 2 else 0 for i in range(n_seq)],
            "class_name": ["S1A_trypsin_chymotrypsin" if i < n_seq // 2 else "background" for i in range(n_seq)],
            "reviewed": [True] * n_seq,
            "has_ipr001314": [i < n_seq // 2 for i in range(n_seq)],
            "has_ps00134": [i < n_seq // 2 - 1 for i in range(n_seq)],
            "has_ps00135": [i < n_seq // 2 - 2 for i in range(n_seq)],
            "has_both_catalytic_motifs": [i < n_seq // 2 - 2 for i in range(n_seq)],
            "interpro_ids": ["IPR001314" if i < n_seq // 2 else "IPR027417" for i in range(n_seq)],
            "prosite_ids": ["PS00134;PS00135" if i < n_seq // 2 - 2 else "" for i in range(n_seq)],
            "cluster_id": [f"clu_{i // 2}" for i in range(n_seq)],
        }
    )
    raw = {
        "activations": torch.from_numpy(acts),
        "sequence_ids": torch.from_numpy(seq_ids),
        "token_positions": torch.from_numpy(tok_pos),
        "lengths": torch.from_numpy(lengths.astype(np.int64)),
        "hidden_index": 6,
        "model_name": "synthetic-progen3",
    }
    ckpt = {
        "config": {"architecture": "topk", "d_in": d_in, "d_sae": d_sae, "k": k, "seed": 42},
        "model_state_dict": sae.state_dict(),
        "input_mean": mean,
        "input_std": std,
        "tokens_processed": 268435456,
    }
    return df, raw, offsets, ckpt


def test_checkpoint_identity_enforcement(tmp_path):
    fake = tmp_path / "bad.pt"
    torch.save({"config": {"architecture": "topk", "d_in": 384, "d_sae": 4096, "k": 32, "seed": 42}}, fake)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_trial_140_checkpoint(fake, expected_sha256="0" * 64, normalization_path=None)
    with pytest.raises(ValueError, match="d_sae"):
        verify_trial_140_checkpoint(fake, expected_sha256="", normalization_path=None)

    if EXPECTED_TRIAL_140_CHECKPOINT.is_file():
        _, info = verify_trial_140_checkpoint()
        assert info["checkpoint_sha256"] == EXPECTED_TRIAL_140_SHA256
        assert info["d_sae"] == 32768 and info["k"] == 32 and info["d_in"] == 384
        assert info["normalization_matches_checkpoint"] is True


def test_alignment_and_special_token_masking():
    df, raw, offsets, ckpt = _synthetic_sae_and_raw(n_seq=6, d_in=384, d_sae=32, k=4)
    off2, report = validate_sequence_alignment_and_boundaries(df, raw)
    assert report["boundary_verification_passed"] is True
    assert np.array_equal(off2, offsets)

    # Corrupt token length -> must raise
    bad_raw = dict(raw)
    bad_lengths = raw["lengths"].clone()
    bad_lengths[0] -= 1
    bad_raw["lengths"] = bad_lengths
    with pytest.raises(ValueError, match="AA \\+ 4"):
        validate_sequence_alignment_and_boundaries(df, bad_raw)

    # Corrupt special tokens [0, 1, L+2, L+3] with massive spikes -> residue activations must be 100% unchanged!
    mats_a, sum_a, _ = extract_dictionary_activations_streaming(df, raw, offsets, ckpt, token_batch_size=32, num_threads=2)
    raw_spiked = dict(raw)
    acts_spiked = raw["activations"].clone()
    for i in range(len(df)):
        a, b = int(offsets[i]), int(offsets[i + 1])
        acts_spiked[a : a + 2] = 5000.0
        acts_spiked[b - 2 : b] = -5000.0
    raw_spiked["activations"] = acts_spiked
    mats_b, sum_b, _ = extract_dictionary_activations_streaming(df, raw_spiked, offsets, ckpt, token_batch_size=32, num_threads=2)
    assert np.array_equal(mats_a["max_act"].toarray(), mats_b["max_act"].toarray())
    assert np.array_equal(mats_a["argmax_pos_plus1"].toarray(), mats_b["argmax_pos_plus1"].toarray())
    assert np.array_equal(sum_a["global_token_fire_count"].to_numpy(), sum_b["global_token_fire_count"].to_numpy())


def test_streaming_equivalence_and_dead_feature_handling():
    df, raw, offsets, ckpt = _synthetic_sae_and_raw(n_seq=10, d_in=16, d_sae=32, k=4)
    ref = validate_streaming_against_dense_reference(df, raw, offsets, ckpt, n_ref_seqs=8, atol=1e-5)
    assert ref["passed"] is True
    assert ref["argmax_exact_match"] is True
    assert ref["global_count_exact_match"] is True

    mats, lat_sum, stats = extract_dictionary_activations_streaming(df, raw, offsets, ckpt, token_batch_size=32, num_threads=2)
    assert bool(lat_sum.loc[lat_sum["latent_id"] == 0, "is_dead"].iloc[0]) is True
    assert bool(lat_sum.loc[lat_sum["latent_id"] == 0, "is_constant"].iloc[0]) is True
    assert np.isnan(lat_sum.loc[lat_sum["latent_id"] == 0, "mean_active_magnitude"].iloc[0])
    assert stats["n_dead_latents"] >= 1


def test_sparse_auroc_auprc_matches_sklearn_exactly():
    rng = np.random.default_rng(123)
    n, d = 80, 25
    y = rng.integers(0, 2, size=n, dtype=np.int8)
    X = np.maximum(0.0, rng.normal(0.0, 1.0, size=(n, d))).astype(np.float32)
    X[X < 0.7] = 0.0
    X[:, 0] = 0.0  # dead feature
    X[:, 1] = 2.5  # constant positive feature
    X[:, 2] = np.round(X[:, 2], 1)  # heavy ties
    auroc, auprc = _sparse_exact_auroc_auprc(sp.csc_matrix(X), y)
    for j in range(d):
        exp_roc = roc_auc_score(y, X[:, j])
        exp_prc = average_precision_score(y, X[:, j])
        assert np.isclose(auroc[j], exp_roc, atol=1e-10), f"AUROC mismatch col {j}"
        assert np.isclose(auprc[j], exp_prc, atol=1e-10), f"AUPRC mismatch col {j}"


def test_cluster_robust_cr1_matches_statsmodels_exactly():
    rng = np.random.default_rng(99)
    n_clusters = 24
    # Unequal cluster sizes including mixed-label clusters
    cluster_ids = []
    y_list = []
    for c in range(n_clusters):
        sz = int(rng.integers(2, 7))
        cluster_ids.extend([f"C{c:02d}"] * sz)
        if c < 10:
            y_list.extend([1] * sz)
        elif c < 20:
            y_list.extend([0] * sz)
        else:
            # Mixed-label clusters
            y_list.extend([1 if i % 2 == 0 else 0 for i in range(sz)])
    y = np.array(y_list, dtype=np.int8)
    clusters = np.array(cluster_ids)
    n = len(y)
    X = np.maximum(0.0, rng.normal(0.3, 1.0, size=(n, 6))).astype(np.float64)
    X[:, 0] = 0.0  # dead
    X[:, 1] += 2.0 * y  # strong positive signal

    res = cluster_robust_cr1_tests(sp.csr_matrix(X), y, clusters, col_chunk=3)
    assert np.isnan(res["p_cr1"][0]) and np.isnan(res["t_cr1"][0])

    for j in range(1, 6):
        fit = sm.OLS(X[:, j], sm.add_constant(y.astype(float))).fit(
            cov_type="cluster", cov_kwds={"groups": clusters}, use_t=True
        )
        assert np.isclose(res["beta"][j], fit.params[1], atol=1e-10)
        assert np.isclose(res["se_cr1"][j], fit.bse[1], atol=1e-10)
        assert np.isclose(res["t_cr1"][j], fit.tvalues[1], atol=1e-10)
        assert np.isclose(res["p_cr1"][j], fit.pvalues[1], atol=1e-10)

    # Permutation test detects strong cluster signal on col 1
    p_perm = cluster_block_permutation_pvalues(sp.csr_matrix(X), y, clusters, n_perm=300, seed=42)
    assert np.isnan(p_perm[0])
    assert p_perm[1] < 0.02


def test_unknown_label_exclusion_and_reserved_cohort_exclusion():
    df, raw, offsets, ckpt = _synthetic_sae_and_raw(n_seq=12, d_in=16, d_sae=32, k=4)
    # Mark cluster clu_5 (2 sequences) as reserved confirmation (matching only 1 accession!)
    reserved = pd.DataFrame(
        {
            "accession": [df.iloc[10]["accession"]],
            "sequence": [df.iloc[10]["sequence"]],
            "cluster_id": [df.iloc[10]["cluster_id"]],
        }
    )
    annotated, summary = apply_reserved_cohort_exclusion(df, reserved)
    # Both sequences in clu_5 must be excluded!
    assert summary["n_reserved_excluded_sequences"] == 2
    assert summary["n_reserved_excluded_clusters"] == 1
    assert summary["reserved_leakage_verified_zero"] is True

    elig = annotated[~annotated["is_reserved_confirmation"]].copy().reset_index(drop=True)
    assert "clu_5" not in set(elig["cluster_id"])

    # Build annotation contract & check UNKNOWN exclusion on ps00134_vs_verified_bg
    specs, states, support = build_annotation_contract(annotated)
    ps_spec = [s for s in specs if s.concept_id == "ps00134_vs_verified_bg"][0]
    ps_states = states["ps00134_vs_verified_bg"]
    # Sequence 5 is S1A with has_ps00134=False -> must be UNKNOWN (not VERIFIED_NEGATIVE!)
    assert ps_states[5] == "UNKNOWN"

    mats, _, _ = extract_dictionary_activations_streaming(elig, raw, offsets, ckpt, token_batch_size=32, num_threads=2)
    res1 = categorize_candidates(screen_single_concept(ps_spec, ps_states, elig, mats, n_perm=50, seed=42))
    res2 = categorize_candidates(screen_single_concept(ps_spec, ps_states, elig, mats, n_perm=50, seed=42))
    # Verify UNKNOWN row excluded from n_pos + n_neg
    assert int(res1["n_pos"].iloc[0] + res1["n_neg"].iloc[0]) == int((ps_states != "UNKNOWN").sum())
    # Verify deterministic ranking & BH preservation of NaN on dead feature 0
    pd.testing.assert_frame_equal(res1, res2)
    dead_row = res1[res1["latent_id"] == 0].iloc[0]
    assert np.isnan(dead_row["p_cr1"]) and np.isnan(dead_row["q_cr1_within_concept"])
    assert dead_row["candidate_category"] == "dead_or_constant"
    assert bh_preserving_missing([np.nan, 0.01, 0.04]).tolist()[0] != bh_preserving_missing([np.nan, 0.01, 0.04]).tolist()[0]
