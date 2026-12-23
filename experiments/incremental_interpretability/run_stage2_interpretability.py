"""Execute Stage 2: Sparse Specificity, Residue-Level Localization, Pooling Test, and Within-S1A Discrimination.

Evaluates frozen Trial 140 SAE vs Native ProGen-3 (384), Corpus-Matched benign-only PCA (384/32),
5-seed Random 32K TopK-32 (1001..1005), and segregated non-equivalent s1a70_train PCA (384).
Reserved 368-protein confirmation cohort remains completely untouched.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    cluster_cv_single_best_equalized,
    extract_equalized_representation_matrices,
    fit_corpus_matched_pca,
)
from analysis.interpretability.stage2_interpretability import (
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _noskill_binary_metrics,
    _paired_cluster_bootstrap_binary,
    build_s1a_residue_masks,
    evaluate_residue_localization_two_pass_gpu,
    evaluate_sparse_specificity_cv,
    run_pooling_mechanism_test_gpu,
)
from analysis.interpretability.trial_140_feature_discovery import (
    EXPECTED_S1A_VAL_CSV,
    EXPECTED_S1A_VAL_RAW_PT,
    verify_trial_140_checkpoint,
)
from experiments.incremental_interpretability.run_stage1_curation_and_baselines import (
    _fit_non_equivalent_s1a70_pca,
    _verify_gpu_before_extraction,
)
from topk_sae.models.screening_sae import build_screening_sae

RANDOM_SEEDS = (1001, 1002, 1003, 1004, 1005)


def _git_info() -> tuple[str, bool]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    clean = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() == ""
    return head, clean


def _load_stage1_cohorts_and_sources(
    local_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[torch.Tensor, int, int]]]:
    """Load curation_matched & hard_negative_s8 cohorts and build exact (tensor, start, len) slices.

    Only maps non-reserved accessions already present in Stage 1 cohorts; never reads reserved files.
    """
    ext_dir = local_dir / "external_data"
    cm_df = pd.read_csv(ext_dir / "curation_matched_cohort.csv")
    hn_df = pd.read_csv(ext_dir / "hard_negative_s8_cohort.csv")
    needed = set(cm_df["accession"].astype(str).tolist()) | set(hn_df["accession"].astype(str).tolist())

    sources: dict[str, tuple[torch.Tensor, int, int]] = {}

    # 1) Non-reserved s1a70_val sequences (via accession lookup on s1a70_val.csv, restricted strictly to `needed`)
    val_csv = pd.read_csv(EXPECTED_S1A_VAL_CSV, usecols=["accession", "sequence"])
    val_raw = torch.load(EXPECTED_S1A_VAL_RAW_PT, map_location="cpu", weights_only=False, mmap=True)
    val_lens = val_raw["lengths"].numpy().astype(np.int64)
    val_offs = np.r_[0, np.cumsum(val_lens)]
    val_acts = val_raw["activations"]
    for row_id, (acc, seq) in enumerate(zip(val_csv["accession"].astype(str), val_csv["sequence"].astype(str))):
        if acc in needed and acc not in sources:
            a = int(val_offs[row_id]) + 2
            L = int(val_lens[row_id]) - 4
            if L != len(seq):
                raise RuntimeError(f"Residue alignment mismatch for {acc}: tensor L={L} != seq len={len(seq)}")
            sources[acc] = (val_acts, a, L)

    # 2) Stage 1 external TrEMBL BG & S8 subtilisin sequences
    ext_pt = torch.load(local_dir / "activations/stage1_external_layer6_raw.pt", map_location="cpu", weights_only=False)
    ext_lens = ext_pt["lengths"].numpy().astype(np.int64)
    ext_offs = np.r_[0, np.cumsum(ext_lens)]
    ext_acts = ext_pt["activations"]
    for idx, acc in enumerate(ext_pt["accessions"]):
        acc = str(acc)
        if acc in needed and acc not in sources:
            a = int(ext_offs[idx]) + 2
            L = int(ext_lens[idx]) - 4
            sources[acc] = (ext_acts, a, L)

    missing = sorted(needed - set(sources.keys()))
    if missing:
        raise RuntimeError(f"Missing layer-6 activations for {len(missing)} Stage 2 accessions (first 5: {missing[:5]})")
    return cm_df, hn_df, sources


def run_stage2(
    summary_dir: Path = Path("results/summaries/trial_140_incremental_value"),
    local_dir: Path = Path("results/20261222/trial_140_incremental_value"),
    device: str = "cuda:0",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = _verify_gpu_before_extraction(device)

    print("[Stage 2.0] Loading Stage 1 cohorts, verified ProGen-3 activations, and frozen Trial 140 SAE...", flush=True)
    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(local_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().reset_index(drop=True)
    print(
        f"  curation_matched: {len(cm_df)} seqs ({cm_df['cluster_id'].nunique()} clu) | "
        f"hard_negative_s8: {len(hn_df)} seqs ({hn_df['cluster_id'].nunique()} clu) | "
        f"S1A: {len(s1a_df)} seqs ({s1a_df['cluster_id'].nunique()} clu)",
        flush=True,
    )

    trial_140_ckpt, ckpt_meta = verify_trial_140_checkpoint()
    pca_cm_center, pca_cm_comp, pca_cm_meta = fit_corpus_matched_pca(trial_140_ckpt, seed=seed)
    pca_ne_center, pca_ne_comp = _fit_non_equivalent_s1a70_pca(trial_140_ckpt, seed=seed)

    # Extract sequence-level max & mean representations for unique sequences in cm_df U hn_df
    uniq_accs = sorted(set(cm_df["accession"].astype(str).tolist()) | set(hn_df["accession"].astype(str).tolist()))
    uniq_sources = [seq_source_map[a] for a in uniq_accs]
    acc_to_idx = {a: i for i, a in enumerate(uniq_accs)}

    print(f"[Stage 2.0] Extracting equalized sequence representations for {len(uniq_accs)} unique sequences on {device}...", flush=True)
    t_ext = time.perf_counter()
    rep_mats = extract_equalized_representation_matrices(
        seq_sources=uniq_sources,
        trial_140_ckpt=trial_140_ckpt,
        pca_corpus_center=pca_cm_center,
        pca_corpus_components=pca_cm_comp,
        pca_s1a70_center=pca_ne_center,
        pca_s1a70_components=pca_ne_comp,
        random_seeds=RANDOM_SEEDS,
        device=device,
    )
    ext_secs = round(time.perf_counter() - t_ext, 2)
    print(f"  Sequence representations ready in {ext_secs}s.", flush=True)

    # Map canonical representation name -> prefix key in rep_mats
    rep_specs = [
        ("trial_140_sae", "trial_140_sae", 32768, False, "benign_train_only_no_s1a", True),
        ("native_progen3_384", "native_384", 384, True, "pretrained_progen3_no_sae_fit", True),
        ("pca_384_corpus_matched", "pca_384_corpus_matched", 384, True, "benign_train_only_no_s1a", True),
        ("pca_32_corpus_matched", "pca_32_corpus_matched", 32, True, "benign_train_only_no_s1a", True),
        ("pca_384_s1a70_train_non_equiv", "pca_384_s1a70_train_non_equiv", 384, True, "non_equivalent_includes_s1a", False),
    ]

    # =========================================================================
    # TASK 2.1: SPARSE SPECIFICITY (<5% and <1% BG ceilings) on BOTH
    #           curation_matched AND hard_negative_s8!
    # =========================================================================
    print("[Stage 2.1] Running Sparse Specificity (<5% & <1% BG ceilings) on curation_matched AND hard_negative_s8...", flush=True)
    t_21 = time.perf_counter()
    spec_rows: list[dict[str, Any]] = []
    spec_rand_rows: list[dict[str, Any]] = []

    for cohort_name, cdf in [("curation_matched", cm_df), ("hard_negative_s8", hn_df)]:
        idx_arr = np.array([acc_to_idx[str(a)] for a in cdf["accession"]], dtype=np.int64)
        y = cdf["class_label"].to_numpy(dtype=np.int8)
        clu = cdf["cluster_id"].to_numpy()
        cw = _sequence_and_cluster_weights(clu)
        seq_prev = float(y.mean())
        cw_prev = float(cw[y == 1].sum() / cw.sum())
        n_pos = int(y.sum())
        n_clu = int(len(np.unique(clu)))
        n_pos_clu = int(len(np.unique(clu[y == 1])))

        for ceiling in [0.05, 0.01]:
            ns_seq = _noskill_binary_metrics(seq_prev, ceiling)
            ns_cw = _noskill_binary_metrics(cw_prev, ceiling)
            for regime in ["natural_zero_threshold", "oof_calibrated_threshold"]:
                poolings = ["max"] if regime == "natural_zero_threshold" else ["max", "mean"]
                for pooling in poolings:
                    X_ref = rep_mats[f"trial_140_sae_{pooling}"][idx_arr]
                    cv_ref = evaluate_sparse_specificity_cv(
                        X_ref, y, clu, max_bg_fpr=ceiling, regime=regime, signed_directions=False, n_folds=5, seed=seed
                    )
                    ref_pred = cv_ref["oof_pred"] if cv_ref["feasible"] else None

                    for rname, mat_prefix, d_cand, signed, scope, eq_flag in rep_specs:
                        X_sub = rep_mats[f"{mat_prefix}_{pooling}"][idx_arr]
                        cv_r = (
                            cv_ref
                            if rname == "trial_140_sae"
                            else evaluate_sparse_specificity_cv(
                                X_sub, y, clu, max_bg_fpr=ceiling, regime=regime, signed_directions=signed, n_folds=5, seed=seed
                            )
                        )
                        if cv_r["feasible"]:
                            bm = _paired_cluster_bootstrap_binary(
                                y, cv_r["oof_pred"], ref_pred, clu, n_boot=n_boot, seed=seed
                            )
                        else:
                            bm = {
                                k: float("nan")
                                for k in [
                                    "seq_precision", "seq_recall", "seq_recall_ci_low", "seq_recall_ci_high",
                                    "seq_f1", "seq_f1_ci_low", "seq_f1_ci_high", "seq_actual_bg_fpr",
                                    "seq_actual_bg_fpr_ci_high", "cw_precision", "cw_recall", "cw_recall_ci_low",
                                    "cw_recall_ci_high", "cw_f1", "cw_f1_ci_low", "cw_f1_ci_high", "cw_actual_bg_fpr",
                                    "seq_delta_f1_vs_ref", "seq_delta_f1_ci_low", "seq_delta_f1_ci_high",
                                    "cw_delta_f1_vs_ref", "cw_delta_f1_ci_low", "cw_delta_f1_ci_high",
                                    "cw_delta_recall_vs_ref", "cw_delta_recall_ci_low", "cw_delta_recall_ci_high",
                                ]
                            }
                        spec_rows.append(
                            {
                                "cohort": cohort_name,
                                "bg_fpr_ceiling": ceiling,
                                "threshold_regime": regime,
                                "representation": rname,
                                "pooling": pooling,
                                "candidate_directions": d_cand,
                                "signed_direction_allowed": signed,
                                "training_corpus_scope": scope,
                                "corpus_matched_equalized": eq_flag,
                                "n_sequences": len(y),
                                "n_positive_sequences": n_pos,
                                "n_clusters": n_clu,
                                "n_positive_clusters": n_pos_clu,
                                "feasible_all_5_folds": cv_r["feasible"],
                                "n_natural_full_meeting_ceiling": cv_r["n_natural_full_meeting_ceiling"],
                                "n_unique_cv_dirs": cv_r["n_unique_cv_dirs"],
                                "seq_noskill_f1": round(ns_seq["noskill_f1"], 6),
                                "cw_noskill_f1": round(ns_cw["noskill_f1"], 6),
                                **bm,
                                "init_seed_count": 1,
                                "init_seq_f1_sd": float("nan"),
                                "init_cw_f1_sd": float("nan"),
                            }
                        )

                    # 5-seed Random 32K TopK-32
                    seed_recs = []
                    for rseed in RANDOM_SEEDS:
                        X_rs = rep_mats[f"random_32k_topk32_seed{rseed}_{pooling}"][idx_arr]
                        cv_rs = evaluate_sparse_specificity_cv(
                            X_rs, y, clu, max_bg_fpr=ceiling, regime=regime, signed_directions=False, n_folds=5, seed=seed
                        )
                        bm_rs = (
                            _paired_cluster_bootstrap_binary(y, cv_rs["oof_pred"], ref_pred, clu, n_boot=n_boot, seed=seed)
                            if cv_rs["feasible"]
                            else None
                        )
                        rec = {
                            "cohort": cohort_name,
                            "bg_fpr_ceiling": ceiling,
                            "threshold_regime": regime,
                            "pooling": pooling,
                            "random_seed": rseed,
                            "feasible_all_5_folds": cv_rs["feasible"],
                            "n_natural_full_meeting_ceiling": cv_rs["n_natural_full_meeting_ceiling"],
                            "n_unique_cv_dirs": cv_rs["n_unique_cv_dirs"],
                            **(bm_rs or {}),
                        }
                        seed_recs.append(rec)
                        spec_rand_rows.append(rec)

                    feas_recs = [r for r in seed_recs if r["feasible_all_5_folds"]]
                    if feas_recs:
                        med_rec = sorted(feas_recs, key=lambda r: r["seq_f1"])[len(feas_recs) // 2]
                        agg_bm = {}
                        for k in [
                            "seq_precision", "seq_recall", "seq_f1", "seq_actual_bg_fpr",
                            "cw_precision", "cw_recall", "cw_f1", "cw_actual_bg_fpr",
                            "seq_delta_f1_vs_ref", "cw_delta_f1_vs_ref", "cw_delta_recall_vs_ref",
                        ]:
                            agg_bm[k] = round(float(np.mean([r[k] for r in feas_recs])), 6)
                        for k in [
                            "seq_recall_ci_low", "seq_recall_ci_high", "seq_f1_ci_low", "seq_f1_ci_high",
                            "seq_actual_bg_fpr_ci_high", "cw_recall_ci_low", "cw_recall_ci_high",
                            "cw_f1_ci_low", "cw_f1_ci_high", "seq_delta_f1_ci_low", "seq_delta_f1_ci_high",
                            "cw_delta_f1_ci_low", "cw_delta_f1_ci_high", "cw_delta_recall_ci_low", "cw_delta_recall_ci_high",
                        ]:
                            agg_bm[k] = med_rec[k]
                        spec_rows.append(
                            {
                                "cohort": cohort_name,
                                "bg_fpr_ceiling": ceiling,
                                "threshold_regime": regime,
                                "representation": "random_32k_topk32_5seed_mean",
                                "pooling": pooling,
                                "candidate_directions": 32768,
                                "signed_direction_allowed": False,
                                "training_corpus_scope": "untrained_width_matched_k32_5seeds",
                                "corpus_matched_equalized": True,
                                "n_sequences": len(y),
                                "n_positive_sequences": n_pos,
                                "n_clusters": n_clu,
                                "n_positive_clusters": n_pos_clu,
                                "feasible_all_5_folds": len(feas_recs) == len(RANDOM_SEEDS),
                                "n_natural_full_meeting_ceiling": int(round(np.mean([r["n_natural_full_meeting_ceiling"] for r in seed_recs]))),
                                "n_unique_cv_dirs": med_rec["n_unique_cv_dirs"],
                                "seq_noskill_f1": round(ns_seq["noskill_f1"], 6),
                                "cw_noskill_f1": round(ns_cw["noskill_f1"], 6),
                                **agg_bm,
                                "init_seed_count": len(feas_recs),
                                "init_seq_f1_sd": round(float(np.std([r["seq_f1"] for r in feas_recs], ddof=1)), 6) if len(feas_recs) > 1 else float("nan"),
                                "init_cw_f1_sd": round(float(np.std([r["cw_f1"] for r in feas_recs], ddof=1)), 6) if len(feas_recs) > 1 else float("nan"),
                            }
                        )

    pd.DataFrame(spec_rows).to_csv(summary_dir / "sparse_specificity.csv", index=False)
    pd.DataFrame(spec_rand_rows).to_csv(summary_dir / "sparse_specificity_random_seeds.csv", index=False)
    print(f"  Stage 2.1 complete in {time.perf_counter() - t_21:.1f}s.", flush=True)

    # =========================================================================
    # TASK 2.2A: RESIDUE-LEVEL MOTIF LOCALIZATION (PS00134, PS00135, UniProt ACT_SITE)
    # =========================================================================
    print("[Stage 2.2A] Running exact two-pass GPU residue-level motif localization (PS00134, PS00135, ACT_SITE His/Ser)...", flush=True)
    t_22 = time.perf_counter()
    uniprot_s1a_tsv = local_dir / "external_data/uniprot_s1a_active_site_ec_merops.tsv"
    residue_bundle = build_s1a_residue_masks(s1a_df, uniprot_s1a_tsv)

    # Slice exact residue-only activations [L, 384] float16 for all 3,059 S1A sequences
    s1a_raw_acts = []
    for acc in s1a_df["accession"].astype(str):
        t_all, a, L = seq_source_map[acc]
        s1a_raw_acts.append(t_all[a : a + L].numpy().astype(np.float16, copy=False))
    s1a_clusters = s1a_df["cluster_id"].to_numpy()
    tok_seq_idx = residue_bundle["tok_seq_idx"]
    lengths = residue_bundle["lengths"]

    # Build GPU encoder callables mathematically identical to Stage 1 extract_equalized_representation_matrices!
    dev = torch.device(device)
    sae_gpu = build_screening_sae(trial_140_ckpt["config"]).to(dev).eval()
    sae_gpu.load_state_dict(trial_140_ckpt["model_state_dict"])
    nm_t = trial_140_ckpt["input_mean"].to(dev, dtype=torch.float32)
    ns_t = trial_140_ckpt["input_std"].to(dev, dtype=torch.float32)
    d_sae = int(trial_140_ckpt["config"]["d_sae"])
    k_sae = int(trial_140_ckpt["config"]["k"])

    pca_cm_c_t = torch.from_numpy(pca_cm_center).to(dev, dtype=torch.float32)
    pca_cm_w_t = torch.from_numpy(pca_cm_comp).to(dev, dtype=torch.float32)
    pca_ne_c_t = torch.from_numpy(pca_ne_center).to(dev, dtype=torch.float32)
    pca_ne_w_t = torch.from_numpy(pca_ne_comp).to(dev, dtype=torch.float32)

    def _enc_t140(xb: torch.Tensor) -> torch.Tensor:
        xn = (xb - nm_t) / ns_t
        vals, idxs = torch.topk(torch.relu(sae_gpu.encode_pre(xn)), k=k_sae, dim=-1)
        out = torch.zeros((xn.shape[0], d_sae), dtype=torch.float32, device=dev)
        out.scatter_(1, idxs, vals)
        return out

    def _enc_native(xb: torch.Tensor) -> torch.Tensor:
        return (xb - nm_t) / ns_t

    def _enc_pca_cm384(xb: torch.Tensor) -> torch.Tensor:
        xn = (xb - nm_t) / ns_t
        return (xn - pca_cm_c_t) @ pca_cm_w_t

    def _enc_pca_cm32(xb: torch.Tensor) -> torch.Tensor:
        xn = (xb - nm_t) / ns_t
        return (xn - pca_cm_c_t) @ pca_cm_w_t[:, :32]

    def _enc_pca_ne384(xb: torch.Tensor) -> torch.Tensor:
        xn = (xb - nm_t) / ns_t
        return (xn - pca_ne_c_t) @ pca_ne_w_t

    loc_encoders: list[tuple[str, Any, int, bool, str, bool]] = [
        ("trial_140_sae", _enc_t140, d_sae, False, "benign_train_only_no_s1a", True),
        ("native_progen3_384", _enc_native, 384, True, "pretrained_progen3_no_sae_fit", True),
        ("pca_384_corpus_matched", _enc_pca_cm384, 384, True, "benign_train_only_no_s1a", True),
        ("pca_32_corpus_matched", _enc_pca_cm32, 32, True, "benign_train_only_no_s1a", True),
        ("pca_384_s1a70_train_non_equiv", _enc_pca_ne384, 384, True, "non_equivalent_includes_s1a", False),
    ]

    loc_raw_results: dict[str, dict[str, dict[str, Any]]] = {}
    for rname, enc_fn, d_rep, signed, _, _ in loc_encoders:
        t_r = time.perf_counter()
        loc_raw_results[rname] = evaluate_residue_localization_two_pass_gpu(
            s1a_raw_acts=s1a_raw_acts,
            s1a_clusters=s1a_clusters,
            residue_bundle=residue_bundle,
            encoder_fn=enc_fn,
            d_rep=d_rep,
            signed_directions=signed,
            device=device,
            n_folds=5,
            seed=seed,
        )
        print(f"  Localized {rname} in {time.perf_counter() - t_r:.1f}s.", flush=True)

    # 5-seed Random 32K TopK-32 (exact same weight init & unit-column norm as Stage 1!)
    for rseed in RANDOM_SEEDS:
        t_r = time.perf_counter()
        w_np = np.random.default_rng(rseed).standard_normal((384, d_sae)).astype(np.float32)
        w_np /= np.maximum(np.linalg.norm(w_np, axis=0, keepdims=True), 1e-8)
        W_rand = torch.from_numpy(w_np).to(dev)

        def _enc_rand(xb: torch.Tensor, W: torch.Tensor = W_rand) -> torch.Tensor:
            xn = (xb - nm_t) / ns_t
            vals, idxs = torch.topk(torch.relu(xn @ W), k=k_sae, dim=-1)
            out = torch.zeros((xn.shape[0], d_sae), dtype=torch.float32, device=dev)
            out.scatter_(1, idxs, vals)
            return out

        loc_raw_results[f"random_32k_topk32_seed{rseed}"] = evaluate_residue_localization_two_pass_gpu(
            s1a_raw_acts=s1a_raw_acts,
            s1a_clusters=s1a_clusters,
            residue_bundle=residue_bundle,
            encoder_fn=_enc_rand,
            d_rep=d_sae,
            signed_directions=False,
            device=device,
            n_folds=5,
            seed=seed,
        )
        del W_rand
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  Localized random_32k_topk32_seed{rseed} in {time.perf_counter() - t_r:.1f}s.", flush=True)

    # Assemble residue_localization.csv
    loc_rows: list[dict[str, Any]] = []
    loc_rand_rows: list[dict[str, Any]] = []
    target_meta = {
        "ps00134_span": ("PROSITE PS00134 His motif (6-AA span)", "exact_regex_100pct_verified_vs_uniprot_and_ebi"),
        "ps00135_span": ("PROSITE PS00135 Ser motif (12-AA span)", "exact_regex_100pct_verified_vs_uniprot_and_ebi"),
        "act_site_his_exact": ("UniProtKB ACT_SITE Catalytic His (1-AA)", "verified_exact_seq_match_uniprot_2026_04"),
        "act_site_ser_exact": ("UniProtKB ACT_SITE Catalytic Ser (1-AA)", "verified_exact_seq_match_uniprot_2026_04"),
    }

    for tname, (tdesc, tcontract) in target_meta.items():
        ref_res = loc_raw_results["trial_140_sae"][tname]
        eval_idx = ref_res["eval_idx"]
        y_ev = ref_res["y_ev"]
        seq_idx_ev = tok_seq_idx[eval_idx]
        seq_mask = residue_bundle["targets"][tname]["seq_mask"]
        ev_clusters = s1a_clusters[seq_idx_ev]
        uniq_clu, tok_clu_inv = np.unique(ev_clusters, return_inverse=True)
        n_clu_ev = len(uniq_clu)
        n_seq_ev = int(seq_mask.sum())

        sub_seq_ids = np.flatnonzero(seq_mask)
        sub_cw_per_seq = _sequence_and_cluster_weights(s1a_clusters[sub_seq_ids])
        full_tok_w = np.zeros(len(lengths), dtype=np.float64)
        full_tok_w[sub_seq_ids] = sub_cw_per_seq / np.maximum(lengths[sub_seq_ids].astype(np.float64), 1.0)
        tok_cw = full_tok_w[seq_idx_ev]

        tw_noskill = float(y_ev.mean())
        cw_noskill = float(tok_cw[y_ev == 1].sum() / tok_cw.sum())
        ref_scores = ref_res["oof_cal_scores"]

        def _score_loc(r_dict: dict[str, Any], is_ref: bool) -> dict[str, Any]:
            ap_d = _fast_binned_cluster_bootstrap_auprc(
                y_tok=y_ev,
                scores_rep=r_dict["oof_cal_scores"],
                scores_ref=None if is_ref else ref_scores,
                tok_clu_inv=tok_clu_inv,
                n_clu=n_clu_ev,
                tok_cw=tok_cw,
                n_boot=n_boot,
                seed=seed,
            )
            if is_ref:
                for k in [
                    "tok_delta_auprc_vs_ref", "tok_delta_auprc_ci_low", "tok_delta_auprc_ci_high",
                    "cw_delta_auprc_vs_ref", "cw_delta_auprc_ci_low", "cw_delta_auprc_ci_high",
                ]:
                    ap_d[k] = 0.0
            opt_tw = _binary_metrics_weighted(y_ev, r_dict["oof_pred_opt"], None)
            opt_cw = _binary_metrics_weighted(y_ev, r_dict["oof_pred_opt"], tok_cw)
            nat_tw = _binary_metrics_weighted(y_ev, r_dict["oof_pred_nat"], None)
            return {
                **ap_d,
                "fold_mean_auprc": round(r_dict["fold_mean_auprc"], 6),
                "n_unique_cv_dirs": r_dict["n_unique_cv_dirs"],
                "tok_opt_precision": round(opt_tw["precision"], 6),
                "tok_opt_recall": round(opt_tw["recall"], 6),
                "tok_opt_f1": round(opt_tw["f1"], 6),
                "cw_opt_f1": round(opt_cw["f1"], 6),
                "tok_nat_zero_precision": round(nat_tw["precision"], 6),
                "tok_nat_zero_recall": round(nat_tw["recall"], 6),
                "tok_nat_zero_f1": round(nat_tw["f1"], 6),
            }

        for rname, _, d_rep, signed, scope, eq_flag in loc_encoders:
            sd_m = _score_loc(loc_raw_results[rname][tname], is_ref=(rname == "trial_140_sae"))
            loc_rows.append(
                {
                    "target": tname,
                    "target_description": tdesc,
                    "annotation_contract": tcontract,
                    "representation": rname,
                    "candidate_directions": d_rep,
                    "signed_direction_allowed": signed,
                    "training_corpus_scope": scope,
                    "corpus_matched_equalized": eq_flag,
                    "n_sequences": n_seq_ev,
                    "n_clusters": n_clu_ev,
                    "n_tokens": len(y_ev),
                    "n_positive_tokens": int(y_ev.sum()),
                    "tok_noskill_auprc": round(tw_noskill, 6),
                    "cw_noskill_auprc": round(cw_noskill, 6),
                    **sd_m,
                    "init_seed_count": 1,
                    "init_tok_auprc_sd": float("nan"),
                    "init_cw_auprc_sd": float("nan"),
                }
            )

        r_recs = []
        for rseed in RANDOM_SEEDS:
            sd_m = _score_loc(loc_raw_results[f"random_32k_topk32_seed{rseed}"][tname], is_ref=False)
            rec = {"target": tname, "random_seed": rseed, **sd_m}
            r_recs.append(rec)
            loc_rand_rows.append(rec)

        med_r = sorted(r_recs, key=lambda r: r["tok_oof_auprc"])[len(r_recs) // 2]
        agg_r = dict(med_r)
        for k in [
            "tok_oof_auprc", "cw_oof_auprc", "tok_delta_auprc_vs_ref", "cw_delta_auprc_vs_ref",
            "fold_mean_auprc", "tok_opt_precision", "tok_opt_recall", "tok_opt_f1", "cw_opt_f1",
            "tok_nat_zero_precision", "tok_nat_zero_recall", "tok_nat_zero_f1",
        ]:
            agg_r[k] = round(float(np.mean([r[k] for r in r_recs])), 6)
        agg_r.pop("target", None)
        agg_r.pop("random_seed", None)
        loc_rows.append(
            {
                "target": tname,
                "target_description": tdesc,
                "annotation_contract": tcontract,
                "representation": "random_32k_topk32_5seed_mean",
                "candidate_directions": d_sae,
                "signed_direction_allowed": False,
                "training_corpus_scope": "untrained_width_matched_k32_5seeds",
                "corpus_matched_equalized": True,
                "n_sequences": n_seq_ev,
                "n_clusters": n_clu_ev,
                "n_tokens": len(y_ev),
                "n_positive_tokens": int(y_ev.sum()),
                "tok_noskill_auprc": round(tw_noskill, 6),
                "cw_noskill_auprc": round(cw_noskill, 6),
                **agg_r,
                "init_seed_count": len(RANDOM_SEEDS),
                "init_tok_auprc_sd": round(float(np.std([r["tok_oof_auprc"] for r in r_recs], ddof=1)), 6),
                "init_cw_auprc_sd": round(float(np.std([r["cw_oof_auprc"] for r in r_recs], ddof=1)), 6),
            }
        )

    pd.DataFrame(loc_rows).to_csv(summary_dir / "residue_localization.csv", index=False)
    pd.DataFrame(loc_rand_rows).to_csv(summary_dir / "residue_localization_random_seeds.csv", index=False)
    print(f"  Stage 2.2A complete in {time.perf_counter() - t_22:.1f}s.", flush=True)

    # =========================================================================
    # TASK 2.2B: NEUTRAL POOLING MECHANISM TEST (max vs mean Trial 140 latents)
    # =========================================================================
    print("[Stage 2.2B] Running neutral max-vs-mean pooling mechanism test on Trial 140 latents...", flush=True)
    t_22b = time.perf_counter()
    cm_idx = np.array([acc_to_idx[str(a)] for a in cm_df["accession"]], dtype=np.int64)
    hn_idx = np.array([acc_to_idx[str(a)] for a in hn_df["accession"]], dtype=np.int64)
    pool_df, pool_stats = run_pooling_mechanism_test_gpu(
        s1a_raw_acts=s1a_raw_acts,
        residue_bundle=residue_bundle,
        trial140_encoder=_enc_t140,
        t140_cm_max=rep_mats["trial_140_sae_max"][cm_idx],
        t140_cm_mean=rep_mats["trial_140_sae_mean"][cm_idx],
        y_cm=cm_df["class_label"].to_numpy(dtype=np.int8),
        t140_hn_max=rep_mats["trial_140_sae_max"][hn_idx],
        y_hn=hn_df["class_label"].to_numpy(dtype=np.int8),
        top_n=50,
        device=device,
    )
    pool_df.to_csv(summary_dir / "pooling_mechanism_test.csv", index=False)
    print(f"  Stage 2.2B complete in {time.perf_counter() - t_22b:.1f}s.", flush=True)

    # =========================================================================
    # TASK 2.3: WITHIN-FAMILY S1A DISCRIMINATION
    # =========================================================================
    print("[Stage 2.3] Running head-to-head within-S1A discrimination benchmarks...", flush=True)
    t_23 = time.perf_counter()
    ec_arr = residue_bundle["ec_labels"]
    within_tasks: list[tuple[str, np.ndarray, np.ndarray, str, str]] = [
        (
            "within_s1a_ps00134",
            np.arange(len(s1a_df)),
            residue_bundle["has_ps134"],
            "PS00134 His motif present vs absent within S1A",
            "verified_exact_prosite_regex_100pct_agreement_with_uniprot_xref; motif_absent_may_still_be_divergent_s1a",
        ),
        (
            "within_s1a_ps00135",
            np.arange(len(s1a_df)),
            residue_bundle["has_ps135"],
            "PS00135 Ser motif present vs absent within S1A",
            "verified_exact_prosite_regex_100pct_agreement_with_uniprot_xref; motif_absent_may_still_be_divergent_s1a",
        ),
    ]
    is_tryp = np.array(["3.4.21.4" in e.split("; ") for e in ec_arr], dtype=bool)
    is_chym = np.array(["3.4.21.1" in e.split("; ") for e in ec_arr], dtype=bool)
    mask_tc = is_tryp ^ is_chym
    if mask_tc.sum() >= 50:
        within_tasks.append(
            (
                "within_s1a_ec_trypsin_vs_chymotrypsin",
                np.flatnonzero(mask_tc),
                is_tryp[mask_tc].astype(np.int8),
                "Authoritative UniProt EC 3.4.21.4 (Trypsin, basic S1) vs EC 3.4.21.1 (Chymotrypsin, aromatic S1)",
                "incomplete_ec_coverage_unannotated_excluded_as_unknown; trembl_ec_partially_rule_propagated",
            )
        )
    is_tk = np.array([any(c in e.split("; ") for c in ("3.4.21.4", "3.4.21.35")) for e in ec_arr], dtype=bool)
    is_ce = np.array([any(c in e.split("; ") for c in ("3.4.21.1", "3.4.21.36")) for e in ec_arr], dtype=bool)
    mask_tkce = is_tk ^ is_ce
    if mask_tkce.sum() >= 50:
        within_tasks.append(
            (
                "within_s1a_ec_basic_vs_hydrophobic_s1",
                np.flatnonzero(mask_tkce),
                is_tk[mask_tkce].astype(np.int8),
                "Authoritative UniProt EC 3.4.21.4/35 (Trypsin/Kallikrein basic S1) vs EC 3.4.21.1/36 (Chymotrypsin/Elastase hydrophobic S1)",
                "incomplete_ec_coverage_unannotated_excluded_as_unknown; trembl_ec_partially_rule_propagated",
            )
        )

    s1a_global_idx = np.array([acc_to_idx[str(a)] for a in s1a_df["accession"]], dtype=np.int64)
    wf_rows: list[dict[str, Any]] = []
    wf_rand_rows: list[dict[str, Any]] = []

    for task_name, sub_pos, y_sub, tdesc, contract in within_tasks:
        g_idx = s1a_global_idx[sub_pos]
        clu_sub = s1a_clusters[sub_pos]
        cw_sub = _sequence_and_cluster_weights(clu_sub)
        seq_ns = float(y_sub.mean())
        cw_ns = float(cw_sub[y_sub == 1].sum() / cw_sub.sum())
        n_pos = int(y_sub.sum())
        n_clu = int(len(np.unique(clu_sub)))
        n_pos_clu = int(len(np.unique(clu_sub[y_sub == 1])))
        print(f"  Within-S1A task {task_name}: N={len(y_sub)} ({n_pos} pos), G={n_clu} ({n_pos_clu} pos clu)", flush=True)

        for pooling in ["max", "mean"]:
            X_ref = rep_mats[f"trial_140_sae_{pooling}"][g_idx]
            cv_ref = cluster_cv_single_best_equalized(X_ref, y_sub, clu_sub, n_folds=5, seed=seed, signed_directions=False)
            ref_scores = cv_ref["oof_scores"]

            for rname, mat_prefix, d_cand, signed, scope, eq_flag in rep_specs:
                X_sub = rep_mats[f"{mat_prefix}_{pooling}"][g_idx]
                cv_r = (
                    cv_ref
                    if rname == "trial_140_sae"
                    else cluster_cv_single_best_equalized(X_sub, y_sub, clu_sub, n_folds=5, seed=seed, signed_directions=signed)
                )
                bm = _paired_cluster_bootstrap_weighted(y_sub, cv_r["oof_scores"], ref_scores, clu_sub, n_boot=n_boot, seed=seed)
                wf_rows.append(
                    {
                        "task": task_name,
                        "task_description": tdesc,
                        "annotation_contract": contract,
                        "representation": rname,
                        "pooling": pooling,
                        "candidate_directions": d_cand,
                        "signed_direction_allowed": signed,
                        "training_corpus_scope": scope,
                        "corpus_matched_equalized": eq_flag,
                        "n_sequences": len(y_sub),
                        "n_positive_sequences": n_pos,
                        "n_clusters": n_clu,
                        "n_positive_clusters": n_pos_clu,
                        "seq_noskill_auprc": round(seq_ns, 6),
                        "cw_noskill_auprc": round(cw_ns, 6),
                        "n_unique_cv_dirs": cv_r["n_unique_selected_dirs"],
                        "fold_mean_auroc": round(cv_r["fold_mean_auroc"], 6),
                        "fold_mean_auprc": round(cv_r["fold_mean_auprc"], 6),
                        **{k: round(float(v), 6) if isinstance(v, float) else v for k, v in bm.items()},
                        "init_seed_count": 1,
                        "init_auroc_sd": float("nan"),
                        "init_auprc_sd": float("nan"),
                        "ci_scope": "conditional_on_fixed_5fold_oof_predictions",
                    }
                )

            s_recs = []
            for rseed in RANDOM_SEEDS:
                X_rs = rep_mats[f"random_32k_topk32_seed{rseed}_{pooling}"][g_idx]
                cv_rs = cluster_cv_single_best_equalized(X_rs, y_sub, clu_sub, n_folds=5, seed=seed, signed_directions=False)
                bm_rs = _paired_cluster_bootstrap_weighted(y_sub, cv_rs["oof_scores"], ref_scores, clu_sub, n_boot=n_boot, seed=seed)
                rec = {
                    "task": task_name,
                    "pooling": pooling,
                    "random_seed": rseed,
                    "n_unique_cv_dirs": cv_rs["n_unique_selected_dirs"],
                    "fold_mean_auroc": round(cv_rs["fold_mean_auroc"], 6),
                    "fold_mean_auprc": round(cv_rs["fold_mean_auprc"], 6),
                    **{k: round(float(v), 6) if isinstance(v, float) else v for k, v in bm_rs.items()},
                }
                s_recs.append(rec)
                wf_rand_rows.append(rec)

            med = sorted(s_recs, key=lambda r: r["seq_oof_auroc"])[len(s_recs) // 2]
            agg = dict(med)
            for k in [
                "fold_mean_auroc", "fold_mean_auprc", "seq_oof_auroc", "seq_oof_auprc",
                "seq_delta_auroc_vs_ref", "seq_delta_auprc_vs_ref",
                "cw_oof_auroc", "cw_oof_auprc", "cw_delta_auroc_vs_ref", "cw_delta_auprc_vs_ref",
            ]:
                agg[k] = round(float(np.mean([r[k] for r in s_recs])), 6)
            for k in ("task", "pooling", "random_seed"):
                agg.pop(k, None)
            wf_rows.append(
                {
                    "task": task_name,
                    "task_description": tdesc,
                    "annotation_contract": contract,
                    "representation": "random_32k_topk32_5seed_mean",
                    "pooling": pooling,
                    "candidate_directions": d_sae,
                    "signed_direction_allowed": False,
                    "training_corpus_scope": "untrained_width_matched_k32_5seeds",
                    "corpus_matched_equalized": True,
                    "n_sequences": len(y_sub),
                    "n_positive_sequences": n_pos,
                    "n_clusters": n_clu,
                    "n_positive_clusters": n_pos_clu,
                    "seq_noskill_auprc": round(seq_ns, 6),
                    "cw_noskill_auprc": round(cw_ns, 6),
                    **agg,
                    "init_seed_count": len(RANDOM_SEEDS),
                    "init_auroc_sd": round(float(np.std([r["seq_oof_auroc"] for r in s_recs], ddof=1)), 6),
                    "init_auprc_sd": round(float(np.std([r["seq_oof_auprc"] for r in s_recs], ddof=1)), 6),
                    "ci_scope": "median_seed_cluster_ci_plus_5seed_init_sd",
                }
            )

    pd.DataFrame(wf_rows).to_csv(summary_dir / "within_family_baselines.csv", index=False)
    pd.DataFrame(wf_rand_rows).to_csv(summary_dir / "within_family_random_seeds.csv", index=False)
    print(f"  Stage 2.3 complete in {time.perf_counter() - t_23:.1f}s.", flush=True)

    # Save Stage 2 experiment manifest (preserving Stage 1 experiment_manifest.json keys intact!)
    git_head, working_clean = _git_info()
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    wall_secs = round(time.perf_counter() - t_start, 2)

    stage2_manifest = {
        "experiment": "trial_140_incremental_value_stage2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "working_tree_clean": working_clean,
        "source_snapshot_id": ckpt_meta["checkpoint_sha256"],
        "checkpoint": ckpt_meta,
        "corpus_matched_pca_fit": pca_cm_meta,
        "seeds": {"cv_and_bootstrap_seed": seed, "random_32k_seeds": list(RANDOM_SEEDS)},
        "n_folds": 5,
        "n_bootstraps": n_boot,
        "pooling_mechanism_summary": pool_stats,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "gpu_verification": gpu_info,
        "cli_invocation": "python -m experiments.incremental_interpretability.run_stage2_interpretability",
        "total_wall_seconds": wall_secs,
        "representation_extraction_seconds": ext_secs,
        "peak_rss_mb": peak_rss_mb,
        "reserved_368_confirmation_untouched": True,
        "outputs": {
            "summary_dir": str(summary_dir),
            "files": [
                "sparse_specificity.csv",
                "sparse_specificity_random_seeds.csv",
                "residue_localization.csv",
                "residue_localization_random_seeds.csv",
                "pooling_mechanism_test.csv",
                "within_family_baselines.csv",
                "within_family_random_seeds.csv",
                "stage2_external_provenance.json",
                "experiment_manifest_stage2.json",
            ],
        },
    }
    (summary_dir / "experiment_manifest_stage2.json").write_text(json.dumps(stage2_manifest, indent=2), encoding="utf-8")
    em_path = summary_dir / "experiment_manifest.json"
    if em_path.is_file():
        em = json.loads(em_path.read_text(encoding="utf-8"))
        em["stage2_manifest_path"] = str(summary_dir / "experiment_manifest_stage2.json")
        em["stage2_timestamp_utc"] = stage2_manifest["timestamp_utc"]
        em["stage2_total_wall_seconds"] = wall_secs
        em_path.write_text(json.dumps(em, indent=2), encoding="utf-8")

    print(f"Stage 2 COMPLETE in {wall_secs}s (peak RSS {peak_rss_mb} MiB) -> {summary_dir}", flush=True)
    return stage2_manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/trial_140_incremental_value"))
    p.add_argument("--local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_stage2(args.summary_dir, args.local_dir, args.device, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
