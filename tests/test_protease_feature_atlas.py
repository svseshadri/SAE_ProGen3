"""Unit and Exit-Gate invariant tests for Pre-Milestone 4 Protease Feature Atlas (Stage 1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.interpretability.protease_feature_atlas import (
    benjamini_hochberg_qvalues,
    classify_spatial_scope,
    compute_anti_triviality_flags,
)


def test_benjamini_hochberg_qvalues_monotonic_and_bounded():
    p = np.array([0.001, 0.01, 0.04, 0.50, np.nan])
    q = benjamini_hochberg_qvalues(p)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert q[0] <= q[1] <= q[2] <= q[3]
    assert abs(q[0] - 0.004) < 1e-12
    assert q[4] == 1.0


def test_spatial_scope_and_anti_triviality_preserves_specific_1aa_catalytic_motif():
    """Verify generic AA/terminal detectors are flagged trivial while context-specific 1-AA motifs are NOT."""
    assert classify_spatial_scope(1.0, 1.0, 50) == "local_1aa"
    assert classify_spatial_scope(2.0, 1.5, 50) == "local_1aa"
    assert classify_spatial_scope(6.0, 1.8, 50) == "local_motif"
    assert classify_spatial_scope(32.0, 1.4, 50) == "domain_span"
    assert classify_spatial_scope(120.0, 1.2, 50) == "global_sequence"
    assert classify_spatial_scope(float("nan"), float("nan"), 0) == "dead"

    # Latent 0: generic Trp detector (95% precision, 85% recall on Trp, fires on 90% BG seqs) -> TRIVIAL
    # Latent 1: context-specific catalytic His57 (99% precision on H, 3% recall on H, 0.5% BG firing) -> NOT TRIVIAL
    # Latent 2: fixed N-term detector (95% in pos 0..2, 60% BG firing, low entropy) -> TRIVIAL
    corpus_aa = np.full(20, 100.0, dtype=np.float64)
    aa_fire = np.zeros((3, 20), dtype=np.float64)
    aa_fire[0, 18] = 85.0
    aa_fire[0, 0] = 4.0
    aa_fire[1, 6] = 3.0
    aa_fire[2, :] = 5.0
    tot_fire = aa_fire.sum(axis=1)

    nterm = np.array([5.0, 0.0, 95.0], dtype=np.float64)
    cterm = np.array([5.0, 0.0, 0.0], dtype=np.float64)
    pos_bin = np.ones((3, 10), dtype=np.float64) * 10.0
    pos_bin[2] = np.array([98.0, 2.0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    bg_fire = np.array([0.90, 0.005, 0.60], dtype=np.float64)

    flags = compute_anti_triviality_flags(aa_fire, corpus_aa, tot_fire, nterm, cterm, pos_bin, bg_fire)
    assert bool(flags["is_trivial_aa_or_pos"][0]) is True
    assert bool(flags["is_trivial_aa_or_pos"][1]) is False
    assert bool(flags["is_trivial_aa_or_pos"][2]) is True


def test_stage1_protease_feature_atlas_outputs_and_exit_gate():
    """Verify all Stage 1 deliverables, Exit Gate criteria, protected invariants, and PNG-only figures."""
    sdir = Path("results/summaries/protease_feature_atlas")
    fdir = Path("figures/protease_feature_atlas")

    atlas_df = pd.read_csv(sdir / "seed137_32k_statistical_atlas.csv")
    ctrl_df = pd.read_csv(sdir / "stage1_learned_vs_random_concept_count.csv")
    hl_df = pd.read_csv(sdir / "protease_highlight_candidates.csv")
    audit = json.loads((sdir / "stage1_gate_audit.json").read_text())

    assert len(atlas_df) == 32768
    assert atlas_df[["seq_fire_rate_s1a", "seq_fire_rate_s8", "seq_fire_rate_bg"]].isna().sum().sum() == 0
    assert audit["stage2_executed"] is False
    assert audit["disjointness_audit"]["reserved_368_confirmation_untouched"] is True
    assert audit["disjointness_audit"]["reserved_files_opened"] is False
    assert audit["disjointness_audit"]["m3b_heldout_strictly_disjoint_70id"] is True

    eg = audit["exit_gate_criteria"]
    assert eg["criterion_1_full_dictionary_integrity"]["passed"] is True
    assert eg["criterion_2_positive_control_and_learned_over_random"]["passed"] is True
    assert eg["criterion_3_anti_triviality_funnel_discipline"]["passed"] is True
    assert eg["criterion_4_heldout_m3b_split_disjoint"]["passed"] is True
    assert eg["all_automated_stage1_gates_passed"] is True
    assert 200 <= len(hl_df) <= 500
    assert int(hl_df["is_trivial_aa_or_pos"].sum()) == 0
    assert set(ctrl_df["model"]) == {
        "m2a_s1a10_seed137",
        "random_32k_s1a10_norm_seed1001",
        "trial_140_ood_benign",
    }

    for block in ("protected_artifacts_pre", "protected_artifacts_post"):
        for k, v in audit[block].items():
            if k.endswith("_untouched"):
                assert v is True, f"Protected flag false: {block}.{k}"

    pngs = sorted(fdir.glob("*.png"))
    assert len(pngs) == 4
    assert len(list(fdir.glob("*.pdf"))) == 0
    assert len(list(fdir.glob("*.svg"))) == 0
    for p in pngs:
        assert p.stat().st_size > 20_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_budget_tracker_circuit_breaker_and_concept_entropy():
    """Verify hard USD circuit breaker triggers cleanly and concept entropy behaves monotonically."""
    import pytest
    from analysis.interpretability.multiscale_atlas_and_llm import (
        BudgetTracker,
        compute_concept_entropy,
    )
    from experiments.biological_feature_discovery.run_protease_feature_atlas_stage2_llm import (
        score_simulation_predictions,
    )

    bt = BudgetTracker(hard_cap_usd=50.0, circuit_breaker_usd=45.0, input_usd_per_m=2.5, output_usd_per_m=15.0)
    bt.record({"promptTokenCount": 1_000_000, "candidatesTokenCount": 500_000, "thoughtsTokenCount": 500_000})
    assert abs(bt.estimated_usd() - 17.5) < 1e-6
    bt.check_budget()
    bt.record({"promptTokenCount": 0, "candidatesTokenCount": 0, "thoughtsTokenCount": 2_000_000})
    assert bt.estimated_usd() >= 45.0
    with pytest.raises(RuntimeError, match="CIRCUIT BREAKER"):
        bt.check_budget()

    # Single supported concept -> entropy 0; 2 equal supported concepts -> ln(2)
    f1 = np.array([0.8, 0.8, 0.1])
    qv = np.array([1e-5, 1e-5, 1.0])
    nc = np.array([True, True, True])
    k1, h1 = compute_concept_entropy(np.array([0.8, 0.1, 0.1]), np.array([1e-5, 1.0, 1.0]), nc)
    k2, h2 = compute_concept_entropy(f1, qv, nc)
    assert k1 == 1 and h1 == 0.0
    assert k2 == 2 and abs(h2 - np.log(2.0)) < 1e-6

    sm = score_simulation_predictions(np.array([2.0, 1.5, 0.0, 0.0]), np.array([9.0, 8.0, 0.5, 0.0]))
    assert sm["pearson_r"] > 0.95 and sm["auroc"] == 1.0 and sm["binary_f1"] == 1.0


def test_stage1b_multiscale_atlas_outputs_and_preflight():
    """Verify Stage 1B multi-scale 3-seed discovery, M3B held-out confirmation, and pre-flight gate."""
    sdir = Path("results/summaries/protease_feature_atlas")
    ms_df = pd.read_csv(sdir / "stage1b_multiscale_concept_discovery.csv")
    repro_df = pd.read_csv(sdir / "stage1b_3seed_functional_reproducibility.csv")
    audit = json.loads((sdir / "stage1b_gate_audit.json").read_text())

    assert set(ms_df["model"]) == {
        "m2a_s1a10_seed42",
        "m2a_s1a10_seed137",
        "m2a_s1a10_seed256",
        "random_32k_s1a10_norm_seed1001",
        "trial_140_ood_benign",
    }
    assert set(["residue", "motif", "domain", "protein_function"]).issubset(set(ms_df["scale"]))
    pf = audit["preflight_gate"]
    assert pf["shuffled_null_fdr_lt_001"] is True
    assert pf["seed137_gt_random32k_unique_concepts"] is True
    assert pf["secret_git_ignored_and_untracked"] is True
    assert pf["gemini_neon_model_resolved_live"] is True
    assert pf["stage1b_preflight_passed"] is True
    assert audit["model_summaries"]["m2a_s1a10_seed137"]["unique_nonclade_recovered_disc"] > (
        audit["model_summaries"]["random_32k_s1a10_norm_seed1001"]["unique_nonclade_recovered_disc"]
    )
    assert audit["coverage_and_3seed_audit"]["bg_dominant_explained_pct"] > 20.0
    assert int((repro_df["n_seeds_recovered_any_latent"] == 3).sum()) >= 100
    assert audit["stage2_5latent_dry_run"]["projected_under_circuit_breaker_45"] is True


def test_stage2_gemini_neon_outputs_spend_and_steering_menu():
    """Verify Stage 2 Gemini Neon outputs, spend cap <= $50, blinded M3B > shuffled null, and Tier-1 menu."""
    sdir = Path("results/summaries/protease_feature_atlas")
    ann_df = pd.read_csv(sdir / "seed137_protease_and_bg_atlas_annotated.csv")
    t1_df = pd.read_csv(sdir / "milestone4_tier1_steering_menu.csv")
    man_txt = (sdir / "stage2_api_spend_manifest.json").read_text()
    man = json.loads(man_txt)

    # Zero API key material leaked into manifest
    assert "AIza" not in man_txt
    assert man["secret_security_audit"]["git_check_ignore_matched"] is True
    assert man["secret_security_audit"]["git_ls_files_empty"] is True
    assert "neon" in man["resolved_gemini_model"]["model_id"].lower()
    assert man["api_spend"]["within_budget"] is True
    assert man["api_spend"]["estimated_total_usd"] <= 50.0

    sim = man["heldout_m3b_simulation_verification"]
    assert sim["all_evaluated"]["mean_pearson_r"] > sim["shuffled_description_negative_control"]["mean_pearson_r"] + 0.30
    assert sim["matched_vs_shuffled_mwu_pvalue"] < 1e-10
    assert sim["positive_control_landmarks"]["mean_pearson_r"] > 0.60
    assert sim["background_unexplained"]["mean_pearson_r"] > 0.50

    assert len(ann_df) > 9000
    assert len(t1_df) >= 15
    assert (t1_df["min_cross_seed_cos"] >= 0.50).all()
    assert (t1_df["is_trivial_aa_or_pos"] == False).all()  # noqa: E712
    assert (t1_df["tok_fire_rate_bg"] < 0.001).all()
    assert 14459 in set(t1_df["latent_id"])
    assert 6413 in set(t1_df["latent_id"])
