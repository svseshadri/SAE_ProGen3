"""Unit and output-invariant tests for Milestones 3A (Gate W) & 3B (Prospective Bio Confirmation)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from analysis.fidelity.independent_confirmation import (
    cluster_paired_bootstrap_fidelity,
    kish_effective_cluster_count,
)
from analysis.interpretability.prospective_bio_confirmation import (
    apply_frozen_k8_circuit,
    fit_frozen_k8_circuit_on_discovery,
    select_frozen_lt1pct_bg_latent_on_discovery,
)


def test_cluster_paired_bootstrap_fidelity_cw_vs_sw_and_kish():
    """Verify cluster-level resampling separates CW vs SW means and preserves exact paired deltas."""
    rows = []
    for model_name, shift in [("trial_140_ood_benign", 0.0), ("m2a_s1a10_seed42", -0.5)]:
        # Cluster A has 3 seqs (rel=10+shift), Cluster B has 1 seq (rel=2+shift)
        # CW mean = (10 + 2) / 2 = 6 + shift; SW mean = (10*3 + 2) / 4 = 8 + shift
        for acc, clu, val in [("a1", "A", 10.0), ("a2", "A", 10.0), ("a3", "A", 10.0), ("b1", "B", 2.0)]:
            rows.append(
                {
                    "model": model_name,
                    "patch_mode": "full_sequence_patch",
                    "accession": acc,
                    "cluster_id": clu,
                    "seq_len": 250,
                    "base_nll": 2.0,
                    "patched_nll": 2.1,
                    "delta_nll": 0.1,
                    "relative_nll_degradation_pct": val + shift,
                    "kl_base_to_patched": 0.15 + 0.01 * shift,
                    "top1_agreement": 0.75 - 0.01 * shift,
                    "explained_variance": 0.95,
                    "nmse": 0.03,
                    "reconstruction_cosine": 0.97,
                    "mean_l0": 32.0,
                }
            )
    df = pd.DataFrame(rows)
    out = cluster_paired_bootstrap_fidelity(
        df,
        cohort_label="unit_syn",
        patch_mode="full_sequence_patch",
        model_order=["trial_140_ood_benign", "m2a_s1a10_seed42"],
        n_bootstraps=300,
        seed=42,
    )
    r_ref = out[out["model"] == "trial_140_ood_benign"].iloc[0]
    r_id = out[out["model"] == "m2a_s1a10_seed42"].iloc[0]
    assert abs(r_ref["rel_delta_nll_pct_cw_mean"] - 6.0) < 1e-9
    assert abs(r_ref["rel_delta_nll_pct_sw_mean"] - 8.0) < 1e-9
    assert abs(r_id["paired_delta_rel_nll_cw"] - (-0.5)) < 1e-9
    assert abs(r_id["paired_delta_rel_nll_sw"] - (-0.5)) < 1e-9
    assert abs(r_id["paired_delta_rel_nll_cw_ci_low"] - (-0.5)) < 1e-9
    assert abs(r_id["paired_delta_rel_nll_cw_ci_high"] - (-0.5)) < 1e-9
    assert abs(kish_effective_cluster_count(["A", "A", "A", "B"]) - 1.6) < 1e-9


def test_frozen_k8_circuit_zero_refitting_and_lt1pct_selector():
    """Verify frozen discovery k-sparse circuit applies deterministically out-of-sample and respects <1% BG FPR."""
    rng = np.random.default_rng(7)
    n_disc, d = 120, 40
    y_disc = np.r_[np.ones(60, dtype=np.int8), np.zeros(60, dtype=np.int8)]
    clu_disc = np.array([f"c{i // 2}" for i in range(n_disc)])
    X = rng.uniform(0.0, 0.2, size=(n_disc, d)).astype(np.float32)
    # Plant clean signal in features 3 and 7, and a <1% BG selective feature at col 11
    X[:60, 3] += 2.5
    X[60:, 7] += 2.0
    X[:, 11] = 0.0
    X[:55, 11] = 3.0  # 0% BG FPR, 91.7% pos TPR
    X_csr = sp.csr_matrix(X)

    frozen = fit_frozen_k8_circuit_on_discovery(X_csr, y_disc, clu_disc, k=4, seed=42, screen_top_m=16)
    assert frozen["k"] == 4
    assert 3 in frozen["selected_latents"]

    # Deterministic out-of-sample application with zero refitting
    X_test = sp.csr_matrix(np.zeros((2, d), dtype=np.float32))
    X_test = X_test.tolil()
    X_test[0, 3] = 3.0  # positive-like
    X_test[1, 7] = 3.0  # negative-like
    sc = apply_frozen_k8_circuit(X_test.tocsr(), frozen)
    assert sc[0] > sc[1]

    sel_lt1 = select_frozen_lt1pct_bg_latent_on_discovery(X_csr, y_disc, clu_disc, max_bg_fpr=0.01)
    assert sel_lt1["frozen_latent_id"] == 11
    assert sel_lt1["discovery_cw_bg_fpr"] <= 0.01
    assert sel_lt1["discovery_cw_f1"] > 0.90


def test_milestone3_gate_w_and_prospective_bio_outputs():
    """Verify Gate W & Milestone 3B canonical summaries, invariants, and PNG-only figures."""
    sdir = Path("results/summaries/independent_confirmation")
    fdir = Path("figures/independent_confirmation")

    gw_spec = json.loads((sdir / "gate_w_preregistered_spec.json").read_text())
    gw_manifest = json.loads((sdir / "experiment_manifest_gate_w.json").read_text())
    gw_df = pd.read_csv(sdir / "gate_w_behavioral_confirmation.csv")

    assert gw_spec["reserved_cohort_opened_prior_to_lock"] is False
    assert gw_manifest["one_shot_execution_confirmed"] is True
    assert gw_manifest["reserved_cohort_audit"]["zero_overlap_verified"] is True
    assert gw_manifest["reserved_cohort_audit"]["final_cohort_n_clusters"] == 368
    assert gw_manifest["reserved_cohort_audit"]["expanded_reserved_n_sequences"] == 726
    inv = gw_manifest["scientific_invariants"]
    assert inv["backbone_preserved"] is True
    assert inv["hook_boundary_equivalence_passed"] is True
    assert inv["identity_patch_max_abs_logit_diff"] == 0.0
    assert inv["additive_zero_delta_max_abs_hidden_diff"] == 0.0
    assert inv["additive_zero_delta_max_abs_logit_diff"] == 0.0
    for block in ("protected_artifacts_pre", "protected_artifacts_post"):
        for k, v in gw_manifest[block].items():
            if k.endswith("_untouched"):
                assert v is True, f"Gate W protected flag false: {block}.{k}"
    assert set(gw_df["cohort"]) >= {"reserved_final_cohort_368", "reserved_clusters_726"}

    bio_audit = json.loads((sdir / "prospective_cohort_audit.json").read_text())
    bio_manifest = json.loads((sdir / "experiment_manifest_bio_confirmation.json").read_text())
    bio_df = pd.read_csv(sdir / "prospective_bio_confirmation.csv")

    assert bio_audit["all_cohorts_zero_prior_70id_overlap"] is True
    assert abs(bio_audit["anti_leakage_audit"]["bg_length_matched"]["smd_length_s1a_vs_bg"]) < 0.10
    assert bio_manifest["zero_feature_reselection_on_prospective_confirmed"] is True
    assert bio_manifest["zero_scaler_or_probe_refitting_on_prospective_confirmed"] is True
    assert bio_manifest["all_cohorts_zero_prior_70id_overlap"] is True
    for block in ("protected_artifacts_pre", "protected_artifacts_post"):
        for k, v in bio_manifest[block].items():
            if k.endswith("_untouched"):
                assert v is True, f"M3B protected flag false: {block}.{k}"
    assert set(bio_df["benchmark"]) >= {
        "tier1_catalytic_1aa_frozen",
        "tier1_2_s1_pocket_structural_anchor_frozen",
        "frozen_k8_s1_pocket_circuit",
        "frozen_lt1pct_bg_sparse_specificity",
    }

    # Verify PNG-only figures exist and are valid PNGs
    pngs = sorted(fdir.glob("*.png"))
    assert len(pngs) == 2
    assert len(list(fdir.glob("*.pdf"))) == 0
    assert len(list(fdir.glob("*.svg"))) == 0
    for p in pngs:
        assert p.stat().st_size > 20_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
