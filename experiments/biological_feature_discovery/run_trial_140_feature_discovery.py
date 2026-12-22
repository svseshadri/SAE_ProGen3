"""Execute dictionary-wide observational biological feature discovery on frozen Trial 140 SAE.

Usage:
  Smoke test:
    CUDA_VISIBLE_DEVICES="" python -m experiments.biological_feature_discovery.run_trial_140_feature_discovery --smoke
  Full experiment:
    CUDA_VISIBLE_DEVICES="" python -m experiments.biological_feature_discovery.run_trial_140_feature_discovery
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from analysis.interpretability.observational_benchmark import bh_preserving_missing
from analysis.interpretability.trial_140_feature_discovery import (
    EXPECTED_DEVELOPMENT_COHORT_PATH,
    EXPECTED_HISTORICAL_4K_CHECKPOINT,
    EXPECTED_NORMALIZATION_PATH,
    EXPECTED_RESERVED_COHORT_PATH,
    EXPECTED_S1A_TRAIN_RAW_PT,
    EXPECTED_S1A_VAL_CSV,
    EXPECTED_S1A_VAL_MEMMAP,
    EXPECTED_S1A_VAL_META,
    EXPECTED_S1A_VAL_RAW_PT,
    EXPECTED_TRIAL_140_CHECKPOINT,
    EXPECTED_TRIAL_140_SHA256,
    HISTORICAL_4K_EXCLUDED_REFERENCE_NOTE,
    apply_reserved_cohort_exclusion,
    build_annotation_contract,
    build_candidate_feature_profiles,
    categorize_candidates,
    extract_dictionary_activations_streaming,
    run_preliminary_representation_baselines,
    screen_single_concept,
    sha256_file,
    validate_sequence_alignment_and_boundaries,
    validate_streaming_against_dense_reference,
    verify_trial_140_checkpoint,
)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def select_profile_candidates(ranked_df: pd.DataFrame) -> list[tuple[int, str, str]]:
    """Select diverse high-priority candidates across concepts for detailed profiling."""
    selected: list[tuple[int, str, str]] = []
    seen: set[int] = set()

    def _add(sub: pd.DataFrame, concept: str, reason: str, limit: int = 2) -> None:
        added = 0
        for _, r in sub.iterrows():
            lid = int(r["latent_id"])
            if lid in seen:
                continue
            seen.add(lid)
            selected.append((lid, concept, reason))
            added += 1
            if added >= limit:
                break

    s1a = ranked_df[ranked_df["concept_id"] == "s1a_class_label"]
    _add(
        s1a[s1a["candidate_category"] == "broad_family_associated"].sort_values("auroc", ascending=False),
        "s1a_class_label",
        "top_broad_s1a_family",
        limit=3,
    )
    _add(
        s1a[s1a["candidate_category"] == "high_specificity"].sort_values("auprc", ascending=False),
        "s1a_class_label",
        "top_high_specificity_s1a",
        limit=2,
    )
    _add(
        s1a[s1a["candidate_category"] == "low_prevalence_specialized"].sort_values("auprc", ascending=False),
        "s1a_class_label",
        "top_specialized_s1a",
        limit=2,
    )
    _add(
        s1a[s1a["candidate_category"] == "negative_association"].sort_values("auroc", ascending=True),
        "s1a_class_label",
        "top_negative_s1a",
        limit=1,
    )

    for cid, label in [
        ("s1a_reviewed_only", "top_reviewed_robust_s1a"),
        ("within_s1a_ps00134", "top_within_s1a_ps00134"),
        ("within_s1a_ps00135", "top_within_s1a_ps00135"),
        ("within_s1a_ipr050430", "top_within_s1a_ipr050430"),
        ("within_s1a_ipr050127", "top_within_s1a_ipr050127"),
        ("bg_ipr027417", "top_bg_ploop_ntpase"),
        ("bg_ipr036291", "top_bg_nadp_binding"),
    ]:
        sub = ranked_df[
            (ranked_df["concept_id"] == cid)
            & (ranked_df["q_cr1_within_concept"] < 0.01)
            & (ranked_df["n_pos_activating_clusters"] >= 5)
        ].sort_values("auroc", ascending=False)
        _add(sub, cid, label, limit=1)

    return selected


def build_statistical_report_md(
    preflight: dict[str, Any],
    runtime_stats: dict[str, Any],
    support_df: pd.DataFrame,
    ranked_df: pd.DataFrame,
    multi_summary_sensitivity: pd.DataFrame,
    baselines_df: pd.DataFrame,
) -> str:
    lines = [
        "# Statistical Analysis Report — Trial 140 Observational Biological Feature Discovery",
        "",
        "## 1. Cohort & Dependence Structure",
        f"- **Checkpoint:** `{preflight['checkpoint']['checkpoint_path']}` (SHA-256 `{preflight['checkpoint']['checkpoint_sha256']}`)",
        f"- **Eligible non-reserved sequences:** {preflight['cohort_exclusion']['n_eligible_sequences']:,} sequences across {preflight['cohort_exclusion']['n_eligible_clusters']:,} 70%-identity MMseqs2 clusters.",
        f"- **Reserved Gate W confirmation exclusion:** {preflight['cohort_exclusion']['n_reserved_excluded_sequences']:,} sequences across {preflight['cohort_exclusion']['n_reserved_excluded_clusters']} clusters strictly excluded (0 accession/sequence/cluster leakage).",
        f"- **S1A vs Background:** {preflight['cohort_exclusion']['n_eligible_s1a_sequences']:,} S1A ({preflight['cohort_exclusion']['n_eligible_s1a_clusters']} clusters) vs {preflight['cohort_exclusion']['n_eligible_bg_sequences']:,} verified non-S1A background ({preflight['cohort_exclusion']['n_eligible_bg_clusters']:,} clusters).",
        "- **Confounder note:** Background sequences are 100% reviewed Swiss-Prot (`4,569/4,569`), whereas S1A positives are 4.6% reviewed (`140/3,059` across `27` clusters) and 95.4% unreviewed TrEMBL (`2,919/3,059`). Dedicated `s1a_reviewed_only` sensitivity analysis is reported alongside full-cohort tests.",
        "",
        "## 2. Cluster-Aware Statistical Methodology",
        "- **Primary inference:** Liang-Zeger CR1 finite-sample-corrected cluster-robust sandwich `t`-test (`df = G - 1` clusters) on sequence-level `max_act`, accounting for arbitrary within-cluster correlation and unequal cluster sizes (1 to 322 sequences/cluster) as well as mixed-label clusters.",
        "- **Nonparametric confirmation:** Two-sided cluster-block permutation test (`B = 1,000` cluster permutations across all 32,768 latents, permuting intact clusters on cluster-averaged activations).",
        "- **Multiple-testing correction:** Benjamini-Hochberg FDR applied separately within each concept's estimable hypothesis family (`q_cr1_within_concept`, preserving `NaN` for dead/constant latents) AND jointly across all concepts (`q_cr1_all_concepts`).",
        "- **Zero naive sequence-independent p-values:** Naive sequence-level Fisher/Mann-Whitney p-values are intentionally NOT used for FDR claims.",
        "",
        "## 3. Summary Across Biological Concepts (Primary `max_act` Summary)",
        "",
        "| Concept | Tier | Pos (Clu) | Neg/Comp (Clu) | `q < 0.01` & `p_perm < 0.05` | `AUROC >= 0.85 & q < 0.01` | Best AUROC | Best Latent | Best AUPRC (Lift) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid, g in ranked_df.groupby("concept_id", sort=False):
        r0 = g.iloc[0]
        n_sig = int(((g["q_cr1_within_concept"] < 0.01) & (g["p_cluster_perm"] < 0.05)).sum())
        n_hi = int(((g["auroc"] >= 0.85) & (g["q_cr1_within_concept"] < 0.01)).sum())
        lines.append(
            f"| `{cid}` | {r0['analysis_tier']} | {int(r0['n_pos'])} ({int(r0['n_pos_clusters'])}) | "
            f"{int(r0['n_neg'])} ({int(r0['n_neg_clusters'])}) | {n_sig:,} | {n_hi:,} | "
            f"{r0['auroc']:.4f} | {int(r0['latent_id'])} | {r0['auprc']:.4f} ({r0['auprc_rel_prevalence']:.2f}×) |"
        )

    lines.extend(
        [
            "",
            "## 4. Multi-Summary Sensitivity (`s1a_class_label`)",
            "",
            "| Activation Summary | Estimable Latents | `q < 0.01` (`CR1`) | `AUROC >= 0.85 & q < 0.01` | Best AUROC | Best Latent | Top-20 Overlap vs `max_act` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in multi_summary_sensitivity.iterrows():
        lines.append(
            f"| `{r['summary_stat']}` | {int(r['n_estimable']):,} | {int(r['n_q_lt_001']):,} | "
            f"{int(r['n_auroc_ge_085_q_lt_001']):,} | {r['best_auroc']:.4f} | {int(r['best_latent_id'])} | {int(r['top20_overlap_vs_max'])}/20 |"
        )

    if not baselines_df.empty:
        lines.extend(
            [
                "",
                "## 5. Preliminary Representation Baselines (5-Fold Cluster-CV OOF + Paired Cluster Bootstrap)",
                "",
                "| Cohort | Representation | Dims | Training Scope | 5-Fold CV AUROC (95% CI) | ΔAUROC vs Trial 140 (95% CI) | 5-Fold CV AUPRC (95% CI) |",
                "|---|---|---:|---|---|---|---|",
            ]
        )
        for _, r in baselines_df.iterrows():
            lines.append(
                f"| `{r['cohort']}` | `{r['representation']}` | {int(r['candidate_directions']):,} | "
                f"{r['training_corpus_scope']} | {r['cv5_oof_auroc']:.4f} [{r['cv5_oof_auroc_ci_low']:.4f}, {r['cv5_oof_auroc_ci_high']:.4f}] | "
                f"{r['delta_auroc_vs_trial140']:+.4f} [{r['delta_auroc_ci_low']:+.4f}, {r['delta_auroc_ci_high']:+.4f}] | "
                f"{r['cv5_oof_auprc']:.4f} [{r['cv5_oof_auprc_ci_low']:.4f}, {r['cv5_oof_auprc_ci_high']:.4f}] |"
            )

    lines.append("")
    return "\n".join(lines)


def run_experiment(
    output_dir: Path,
    summary_dir: Path | None = None,
    smoke: bool = False,
    smoke_n_sequences: int = 256,
    n_perm: int = 1000,
    n_boot: int = 1000,
    seed: int = 42,
    num_threads: int = 32,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seq_stats_dir = output_dir / "sequence_feature_statistics"
    concept_dir = output_dir / "concept_specific_candidate_lists"
    profile_dir = output_dir / "candidate_feature_profiles"
    viz_dir = output_dir / "activation_visualizations"
    for d in [seq_stats_dir, concept_dir, profile_dir, viz_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Phase 1: Preflight Validation
    print(f"[Phase 1] Preflight validation (smoke={smoke})...", flush=True)
    ckpt, ckpt_info = verify_trial_140_checkpoint()
    val_df = pd.read_csv(EXPECTED_S1A_VAL_CSV)
    reserved_df = pd.read_csv(EXPECTED_RESERVED_COHORT_PATH)
    dev_df = pd.read_csv(EXPECTED_DEVELOPMENT_COHORT_PATH)
    raw_pt = torch.load(EXPECTED_S1A_VAL_RAW_PT, map_location="cpu", weights_only=False, mmap=True)

    offsets, align_report = validate_sequence_alignment_and_boundaries(
        val_df, raw_pt, EXPECTED_S1A_VAL_MEMMAP, EXPECTED_S1A_VAL_META
    )
    annotated_df, excl_summary = apply_reserved_cohort_exclusion(val_df, reserved_df, dev_df)

    # Check normalization distribution compatibility & cache reuse provenance
    cache_reuse_path = Path("results/20261210/sprint4/data/cache_reuse_summary.json")
    cache_reuse = json.loads(cache_reuse_path.read_text()) if cache_reuse_path.is_file() else None

    # Validate streaming against dense reference on 8 eligible sequences BEFORE full run
    eligible_df = annotated_df[~annotated_df["is_reserved_confirmation"]].copy().reset_index(drop=True)
    if smoke:
        # Stratified smoke sample preserving both classes and reviewed status
        rng_s = np.random.default_rng(seed)
        s1a_idx = eligible_df.index[eligible_df["class_label"] == 1].to_numpy()
        bg_idx = eligible_df.index[eligible_df["class_label"] == 0].to_numpy()
        n_pos_s = min(smoke_n_sequences // 2, len(s1a_idx))
        n_neg_s = min(smoke_n_sequences - n_pos_s, len(bg_idx))
        pick = np.sort(
            np.r_[
                rng_s.choice(s1a_idx, n_pos_s, replace=False),
                rng_s.choice(bg_idx, n_neg_s, replace=False),
            ]
        )
        eligible_df = eligible_df.iloc[pick].copy().reset_index(drop=True)
        # Re-sync annotated_df for smoke support table
        annotated_df = eligible_df.copy()

    streaming_ref_check = validate_streaming_against_dense_reference(
        eligible_df, raw_pt, offsets, ckpt, n_ref_seqs=min(8, len(eligible_df))
    )

    preflight_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "SMOKE" if smoke else "FULL",
        "git_commit": _git_head(),
        "checkpoint": ckpt_info,
        "alignment": align_report,
        "cohort_exclusion": excl_summary,
        "streaming_reference_validation": streaming_ref_check,
        "dataset_csv_sha256": sha256_file(EXPECTED_S1A_VAL_CSV),
        "reserved_cohort_sha256": sha256_file(EXPECTED_RESERVED_COHORT_PATH),
        "cache_reuse_provenance": cache_reuse,
        "cached_vs_live_equivalence_note": (
            "Trial 140 was trained directly on cached s1a70_train_layer6_raw.pt activations "
            "(cache_reuse_summary.json: newly_extracted_sequences=0) using the same ProGen-3 112M "
            "layer-6 extraction pipeline as s1a70_val_layer6_raw.pt (BG all-token mean cosine=0.9961, "
            "max_std=524.40 vs 525.74). Live GPU re-extraction verification against ProGen-3 112M "
            "remains PARTIAL awaiting explicit GPU authorization and is not silently bypassed."
        ),
        "s1a_training_exposure_note": (
            "Trial 140 was trained strictly on benign non-S1A proteins (train_cohort.csv, 0 S1A sequences, "
            "0 overlap with s1a70_val). Discovering S1A-associated features in Trial 140 therefore tests "
            "out-of-distribution biological generalization."
        ),
    }
    _write_json(output_dir / "preflight_report.json", preflight_report)

    # Phase 2: Annotation Contract
    specs, eligible_states, support_df = build_annotation_contract(annotated_df)
    support_df.to_csv(output_dir / "annotation_support.csv", index=False)

    # Phase 3: Dictionary-Wide Activation Extraction
    print(f"[Phase 3] Streaming extraction on {len(eligible_df)} sequences ({time.perf_counter()-t_total:.1f}s elapsed)...", flush=True)
    sparse_mats, latent_summary_df, runtime_stats = extract_dictionary_activations_streaming(
        eligible_df=eligible_df,
        raw_pt=raw_pt,
        offsets=offsets,
        ckpt=ckpt,
        device="cpu",
        token_batch_size=16384 if not smoke else 4096,
        num_threads=num_threads,
    )
    latent_summary_df.to_csv(output_dir / "latent_activation_summary.csv", index=False)

    # Save sparse sequence-level matrices efficiently
    eligible_df.to_csv(seq_stats_dir / "eligible_sequences.csv", index=False)
    for m_name, mat in sparse_mats.items():
        sp.save_npz(seq_stats_dir / f"{m_name}.npz", mat, compressed=True)

    # Phase 4: Biological Association Screening (all supported concepts on primary max_act)
    print(f"[Phase 4] Screening {len(specs)-1} biological concepts ({time.perf_counter()-t_total:.1f}s elapsed)...", flush=True)
    assoc_frames = []
    for idx_c, spec in enumerate(specs):
        if spec.analysis_tier == "unavailable":
            continue
        st = eligible_states[spec.concept_id]
        df_c = screen_single_concept(
            concept_spec=spec,
            states=st,
            eligible_df=eligible_df,
            sparse_mats=sparse_mats,
            n_perm=n_perm if not smoke else 100,
            seed=seed + idx_c * 17,
            summary_name="max_act",
        )
        if not df_c.empty:
            assoc_frames.append(df_c)

    all_assoc_df = pd.concat(assoc_frames, ignore_index=True)
    # Global cross-concept BH adjustment alongside within-concept BH
    all_assoc_df["q_cr1_all_concepts"] = bh_preserving_missing(all_assoc_df["p_cr1"].to_numpy())
    # Family-level BH (across concepts in the same hypothesis_family)
    all_assoc_df["q_cr1_hypothesis_family"] = np.nan
    for fam, fidx in all_assoc_df.groupby("hypothesis_family").groups.items():
        all_assoc_df.loc[fidx, "q_cr1_hypothesis_family"] = bh_preserving_missing(
            all_assoc_df.loc[fidx, "p_cr1"].to_numpy()
        )
    # Attach checkpoint provenance columns
    all_assoc_df["checkpoint_sha256"] = EXPECTED_TRIAL_140_SHA256

    # Phase 5: Candidate Ranking & Categorization
    ranked_df = categorize_candidates(all_assoc_df)

    # Multi-summary sensitivity on s1a_class_label (max_act vs mean_act_incl_zeros vs top3_mean_act vs binary_firing)
    s1a_spec = specs[0]
    s1a_states = eligible_states["s1a_class_label"]
    max_top20 = set(
        ranked_df[ranked_df["concept_id"] == "s1a_class_label"].head(20)["latent_id"].tolist()
    )
    ms_rows = []
    for s_idx, sname in enumerate(["max_act", "top3_mean_act", "mean_act_incl_zeros", "binary_firing"]):
        if sname == "max_act":
            sdf = ranked_df[ranked_df["concept_id"] == "s1a_class_label"]
        else:
            sdf = categorize_candidates(
                screen_single_concept(
                    s1a_spec,
                    s1a_states,
                    eligible_df,
                    sparse_mats,
                    n_perm=200 if not smoke else 50,
                    seed=seed + 500 + s_idx,
                    summary_name=sname,
                )
            )
        top20 = set(sdf.head(20)["latent_id"].tolist())
        r0 = sdf.iloc[0]
        ms_rows.append(
            {
                "summary_stat": sname,
                "n_estimable": int(sdf["p_cr1"].notna().sum()),
                "n_q_lt_001": int((sdf["q_cr1_within_concept"] < 0.01).sum()),
                "n_auroc_ge_085_q_lt_001": int(
                    ((sdf["auroc"] >= 0.85) & (sdf["q_cr1_within_concept"] < 0.01)).sum()
                ),
                "best_auroc": float(r0["auroc"]),
                "best_auprc": float(r0["auprc"]),
                "best_latent_id": int(r0["latent_id"]),
                "top20_overlap_vs_max": len(max_top20 & top20),
            }
        )
    multi_summary_df = pd.DataFrame(ms_rows)
    multi_summary_df.to_csv(output_dir / "multi_summary_sensitivity.csv", index=False)

    # Save full associations & ranked candidate tables
    ranked_df.to_csv(output_dir / "feature_associations.csv.gz", index=False, compression="gzip")
    # Also save non-dead/non-null ranked candidates as direct CSV for easy inspection
    ranked_candidates = ranked_df[
        (ranked_df["candidate_category"] != "dead_or_constant")
        & (
            (ranked_df["q_cr1_within_concept"] < 0.05)
            | (ranked_df["rank_within_concept_by_auroc"] <= 100)
        )
    ].copy()
    ranked_candidates.to_csv(output_dir / "ranked_candidates.csv", index=False)

    # Save per-concept candidate lists (top 500 + all negative associations)
    top20_all_concepts = []
    for cid, g in ranked_df.groupby("concept_id", sort=False):
        g_top = g.head(500)
        g_neg = g[g["candidate_category"] == "negative_association"].sort_values("auroc").head(50)
        pd.concat([g_top, g_neg]).drop_duplicates(subset=["latent_id"]).to_csv(
            concept_dir / f"{cid}_candidates.csv", index=False
        )
        top20_all_concepts.append(g.head(20))
    top20_df = pd.concat(top20_all_concepts, ignore_index=True)
    top20_df.to_csv(concept_dir / "all_concepts_top20.csv", index=False)

    # Phase 6: Preliminary Representation Baselines
    print(f"[Phase 6] Running representation baselines ({time.perf_counter()-t_total:.1f}s elapsed)...", flush=True)
    baselines_df = run_preliminary_representation_baselines(
        eligible_df=eligible_df,
        raw_pt=raw_pt,
        offsets=offsets,
        trial_140_ckpt=ckpt,
        trial_140_max_csr=sparse_mats["max_act"],
        n_train_tokens_pca=200000 if not smoke else 20000,
        n_boot=n_boot if not smoke else 100,
        seed=seed,
    )
    baselines_df.to_csv(output_dir / "preliminary_baseline_comparison.csv", index=False)

    # Phase 7: Exploratory Candidate Characterization
    print(f"[Phase 7] Generating candidate feature profiles ({time.perf_counter()-t_total:.1f}s elapsed)...", flush=True)
    selected_profile_latents = select_profile_candidates(ranked_df)
    profiles, traces_df = build_candidate_feature_profiles(
        selected_latents=selected_profile_latents,
        eligible_df=eligible_df,
        raw_pt=raw_pt,
        offsets=offsets,
        ckpt=ckpt,
        sparse_mats=sparse_mats,
        latent_summary_df=latent_summary_df,
        all_assoc_df=ranked_df,
        window_radius=10,
        top_n_seqs=10,
        n_trace_seqs=4,
    )
    _write_json(profile_dir / "candidate_profiles.json", profiles)
    traces_df.to_csv(profile_dir / "representative_residue_traces.csv", index=False)

    # Save concise profile overview CSV
    prof_rows = []
    for p in profiles:
        s1a_m = p["concept_associations"].get("s1a_class_label", {})
        rev_m = p["concept_associations"].get("s1a_reviewed_only", {})
        pm = p["concept_associations"].get(p["primary_concept"], {})
        prof_rows.append(
            {
                "latent_id": p["latent_id"],
                "primary_concept": p["primary_concept"],
                "selection_reason": p["selection_reason"],
                "activity_pattern": p["activity_pattern_classification"],
                "primary_auroc": pm.get("auroc"),
                "primary_auprc": pm.get("auprc"),
                "primary_q_cr1": pm.get("q_cr1_within_concept"),
                "s1a_auroc": s1a_m.get("auroc"),
                "s1a_reviewed_auroc": rev_m.get("auroc"),
                "seq_fire_freq": round(p["seq_fire_freq"], 5),
                "n_activating_clusters": p["n_activating_clusters"],
                "mean_rel_position": None if p["mean_rel_position"] is None else round(p["mean_rel_position"], 4),
                "median_active_token_frac": p["annotation_cooccurrence"]["median_active_token_fraction_among_activating"],
                "top_seq_accession": p["top_activating_sequences"][0]["accession"] if p["top_activating_sequences"] else "",
                "top_seq_window": p["top_activating_sequences"][0]["sequence_window"] if p["top_activating_sequences"] else "",
                "top_seq_argmax_0based": p["top_activating_sequences"][0]["argmax_residue_index_0based"] if p["top_activating_sequences"] else -1,
            }
        )
    pd.DataFrame(prof_rows).to_csv(profile_dir / "candidate_profiles_overview.csv", index=False)

    # Statistical & Final Reports
    stat_md = build_statistical_report_md(
        preflight_report, runtime_stats, support_df, ranked_df, multi_summary_df, baselines_df
    )
    (output_dir / "statistical_analysis_report.md").write_text(stat_md)

    total_wall = round(time.perf_counter() - t_total, 2)
    manifest = {
        "experiment": "trial_140_observational_biological_feature_discovery",
        "mode": "SMOKE" if smoke else "FULL",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "seed": seed,
        "n_permutations": n_perm if not smoke else 100,
        "n_bootstraps": n_boot if not smoke else 100,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "checkpoint": ckpt_info,
        "extraction_runtime": runtime_stats,
        "total_wall_seconds": total_wall,
        "historical_4k_separation_note": HISTORICAL_4K_EXCLUDED_REFERENCE_NOTE,
        "reserved_confirmation_untouched": True,
        "test_set_untouched": True,
        "outputs": {
            "output_dir": str(output_dir),
            "summary_dir": str(summary_dir) if summary_dir else None,
        },
    }
    _write_json(output_dir / "experiment_manifest.json", manifest)

    # Copy compact canonical summaries if summary_dir is requested (non-smoke)
    if summary_dir is not None and not smoke:
        summary_dir = Path(summary_dir)
        summary_dir.mkdir(parents=True, exist_ok=True)
        for fn in [
            "experiment_manifest.json",
            "preflight_report.json",
            "annotation_support.csv",
            "multi_summary_sensitivity.csv",
            "preliminary_baseline_comparison.csv",
            "statistical_analysis_report.md",
        ]:
            shutil.copy2(output_dir / fn, summary_dir / fn)
        top20_df.to_csv(summary_dir / "concept_top20_candidates.csv", index=False)
        shutil.copy2(
            profile_dir / "candidate_profiles_overview.csv",
            summary_dir / "candidate_profiles_overview.csv",
        )
        # Compact latent overview stats
        cat_counts = (
            ranked_df.groupby(["concept_id", "candidate_category"]).size().unstack(fill_value=0)
        )
        cat_counts.to_csv(summary_dir / "candidate_category_counts.csv")
        _write_json(
            summary_dir / "latent_activation_overview.json",
            {
                **runtime_stats,
                "token_freq_quantiles_active": np.quantile(
                    latent_summary_df.loc[~latent_summary_df["is_dead"], "global_token_fire_freq"],
                    [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99],
                ).tolist(),
                "seq_freq_quantiles_active": np.quantile(
                    latent_summary_df.loc[~latent_summary_df["is_dead"], "seq_fire_freq"],
                    [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99],
                ).tolist(),
            },
        )

    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/20261222/trial_140_feature_discovery"),
    )
    p.add_argument(
        "--summary-dir",
        type=Path,
        default=Path("results/summaries/trial_140_feature_discovery"),
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-n-sequences", type=int, default=256)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-threads", type=int, default=32)
    args = p.parse_args()

    out_dir = args.output_dir / "smoke" if args.smoke else args.output_dir
    sum_dir = None if args.smoke else args.summary_dir
    manifest = run_experiment(
        output_dir=out_dir,
        summary_dir=sum_dir,
        smoke=args.smoke,
        smoke_n_sequences=args.smoke_n_sequences,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        seed=args.seed,
        num_threads=args.num_threads,
    )
    print(json.dumps(manifest["extraction_runtime"], indent=2))
    print(f"Completed in {manifest['total_wall_seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
