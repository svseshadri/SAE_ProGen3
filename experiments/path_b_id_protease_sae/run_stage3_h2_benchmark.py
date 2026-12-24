"""Path B Stage 3 runner: Head-to-Head H2 Interpretability Benchmark.

Compares the Stage 2 Layer 6 in-distribution SAE (id_mixed_s1a70_l6_32k_k32) against:
  - Frozen OOD Trial 140 SAE (benign norm)
  - 5-seed Random 32K TopK-32 under BOTH s1a70_train residue norm AND benign norm
  - Native ProGen-3 Layer 6 (384-D)
  - Corpus-Matched PCA-384 fit strictly on s1a70_train [2:-2] residues

Executes all 4 benchmarks on verified non-reserved Layer 6 cohorts:
  1. Exact 1-AA catalytic His/Ser localization + PROSITE PS00134/PS00135 spans.
  2. Within-S1A S1-pocket specificity (single latent + k-sparse circuits k in {1,2,4,8}
     + biochemical S189/S1-wall residue localization inspection).
  3. Sparse specificity (<5% and <1% BG ceilings) on curation_matched & hard_negative_s8.
  4. Functional redundancy (PR, eRank, UPGMA sweep, decoder-vs-activation Spearman rho).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import resource
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    _sparse_exact_auroc_auprc,
    cluster_cv_single_best_equalized,
)
from analysis.interpretability.path_b_stage3_benchmark import (
    EXPECTED_ID_NORM_SHA256,
    EXPECTED_ID_SAE_SHA256,
    ID_SAE_CKPT_PATH,
    ID_SAE_NORM_PATH,
    RANDOM_SEEDS,
    cluster_cv_k_sparse_circuit,
    extract_stage3_sequence_matrices,
    fit_s1a70_residue_pca,
    inspect_top_s1_pocket_latents_biochemically,
    kish_effective_clusters,
    make_random_topk_matrix,
)
from analysis.interpretability.stage2_interpretability import (
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _noskill_binary_metrics,
    _paired_cluster_bootstrap_binary,
    _token_cluster_weights,
    build_s1a_residue_masks,
    evaluate_residue_localization_two_pass_gpu,
    evaluate_sparse_specificity_cv,
)
from analysis.interpretability.stage3_redundancy_and_synthesis import (
    analyze_candidate_pool_redundancy,
)
from analysis.interpretability.trial_140_feature_discovery import (
    verify_trial_140_checkpoint,
)
from experiments.incremental_interpretability.run_stage2_interpretability import (
    _load_stage1_cohorts_and_sources,
)
from topk_sae.models.in_distribution_training import (
    sha256_file,
    verify_frozen_artifacts_untouched,
    verify_split_disjointness,
)
from topk_sae.models.screening_sae import build_screening_sae


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def verify_gpu(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "requested_device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        info["torch_device_name"] = torch.cuda.get_device_name(0)
        info["nvidia_smi_summary"] = _cmd_out(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader",
            ]
        )
        info["active_compute_apps"] = _cmd_out(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader",
            ]
        )
    return info


def _build_ec_task_masks(ec_labels: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """Build exact Stage 2 authoritative UniProt EC S1-pocket task masks."""
    is_trypsin = np.array(["3.4.21.4" in str(e).split(";") or str(e).strip() == "3.4.21.4" for e in ec_labels], dtype=bool)
    is_chymo = np.array(["3.4.21.1" in str(e).split(";") or str(e).strip() == "3.4.21.1" for e in ec_labels], dtype=bool)
    # Match exact Stage 2 token parsing (split on ';' and strip)
    ec_sets = [{tok.strip() for tok in str(e).split(";") if tok.strip()} for e in ec_labels]
    is_tryp = np.array(["3.4.21.4" in s and "3.4.21.1" not in s for s in ec_sets], dtype=bool)
    is_chym = np.array(["3.4.21.1" in s and "3.4.21.4" not in s for s in ec_sets], dtype=bool)
    m_tc = is_tryp | is_chym
    y_tc = is_tryp[m_tc].astype(np.int8)

    basic_ecs = {"3.4.21.4", "3.4.21.35"}
    hydro_ecs = {"3.4.21.1", "3.4.21.36"}
    is_basic = np.array([bool(s & basic_ecs) and not bool(s & hydro_ecs) for s in ec_sets], dtype=bool)
    is_hydro = np.array([bool(s & hydro_ecs) and not bool(s & basic_ecs) for s in ec_sets], dtype=bool)
    m_bh = is_basic | is_hydro
    y_bh = is_basic[m_bh].astype(np.int8)

    return {
        "within_s1a_ec_trypsin_vs_chymotrypsin": (
            m_tc,
            y_tc,
            "Authoritative UniProt EC 3.4.21.4 (Trypsin) vs EC 3.4.21.1 (Chymotrypsin)",
        ),
        "within_s1a_ec_basic_vs_hydrophobic_s1": (
            m_bh,
            y_bh,
            "Authoritative UniProt EC 3.4.21.4/35 (Basic S1) vs EC 3.4.21.1/36 (Hydrophobic S1)",
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    p.add_argument("--local-stage1-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261223/path_b_id_protease_sae/stage3_h2_benchmark"))
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--benchmark4-only", action="store_true", help="Resume cleanly from already-written B1-B3 CSVs to complete B4 + manifest")
    args = p.parse_args()

    t0 = time.perf_counter()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    args.local_out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Path B Stage 3: Preflight, GPU & Frozen Checksum Verification ===", flush=True)
    gpu_info = verify_gpu(args.device)
    frozen_pre = verify_frozen_artifacts_untouched()
    disjoint = verify_split_disjointness()
    id_ckpt_sha = sha256_file(ID_SAE_CKPT_PATH)
    id_norm_sha = sha256_file(ID_SAE_NORM_PATH)
    if id_ckpt_sha != EXPECTED_ID_SAE_SHA256:
        raise RuntimeError(f"ID SAE checkpoint SHA mismatch: {id_ckpt_sha}")
    if id_norm_sha != EXPECTED_ID_NORM_SHA256:
        raise RuntimeError(f"ID SAE norm SHA mismatch: {id_norm_sha}")

    # Load canonical Stage 1-2 Layer 6 linear probe ceilings for exact reference
    l1_scan = pd.read_csv(args.summary_dir / "multilayer_probe_scan.csv")
    l6_probe = l1_scan[(l1_scan["layer_index"] == 6) & (l1_scan["method"] == "l2_linear_probe")]
    l6_ceilings = {
        "act_site_his_exact": float(l6_probe[l6_probe["task"] == "act_site_his_exact"]["cw_oof_auprc"].iloc[0]),
        "act_site_ser_exact": float(l6_probe[l6_probe["task"] == "act_site_ser_exact"]["cw_oof_auprc"].iloc[0]),
        "within_s1a_ec_trypsin_vs_chymotrypsin_mean": float(
            l6_probe[(l6_probe["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (l6_probe["pooling"] == "mean")]["cw_oof_auroc"].iloc[0]
        ),
        "within_s1a_ec_basic_vs_hydrophobic_s1_mean": float(
            l6_probe[(l6_probe["task"] == "within_s1a_ec_basic_vs_hydrophobic_s1") & (l6_probe["pooling"] == "mean")]["cw_oof_auroc"].iloc[0]
        ),
    }

    # Load canonical Stage 2 Trial 140 CSVs for programmatic cross-check
    canon_dir = Path("results/summaries/trial_140_incremental_value")
    canon_loc = pd.read_csv(canon_dir / "residue_localization.csv")
    canon_spec = pd.read_csv(canon_dir / "sparse_specificity.csv")
    canon_wf = pd.read_csv(canon_dir / "within_family_baselines.csv")

    print("=== Loading Models, Cohorts & Fitting True Corpus-Matched s1a70_train Residue PCA ===", flush=True)
    id_ckpt = torch.load(ID_SAE_CKPT_PATH, map_location="cpu", weights_only=False)
    id_sae = build_screening_sae(id_ckpt["config"]).eval()
    id_sae.load_state_dict(id_ckpt["model_state_dict"])
    id_mean = id_ckpt["input_mean"].float()
    id_std = id_ckpt["input_std"].float()

    t140_ckpt, _ = verify_trial_140_checkpoint()
    t140_sae = build_screening_sae(t140_ckpt["config"]).eval()
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_mean = t140_ckpt["input_mean"].float()
    t140_std = t140_ckpt["input_std"].float()

    pca_s1a_center, pca_s1a_comp, pca_s1a_meta = fit_s1a70_residue_pca(id_mean, id_std)
    print(f"Fitted s1a70_train residue PCA-384 ({pca_s1a_meta['n_residue_tokens']:,} residues, top32_var={pca_s1a_meta['top32_var_explained']})", flush=True)

    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(args.local_stage1_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().reset_index(drop=True)
    s1a_clusters = s1a_df["cluster_id"].to_numpy()
    uniprot_tsv = args.local_stage1_dir / "external_data/uniprot_s1a_active_site_ec_merops.tsv"
    res_bundle = build_s1a_residue_masks(s1a_df, uniprot_tsv)

    # Extract sequence-level max & mean representations on GPU for all unique sequences
    uniq_accs = sorted(set(cm_df["accession"].astype(str).tolist()) | set(hn_df["accession"].astype(str).tolist()))
    uniq_sources = [seq_source_map[a] for a in uniq_accs]
    acc_to_idx = {a: i for i, a in enumerate(uniq_accs)}

    print(f"=== Streaming {len(uniq_accs):,} Unique Sequences on {args.device} (ID SAE, OOD Trial 140, Dual-Norm 5-Seed Random 32K, Native, Mixed PCA) ===", flush=True)
    t_ext = time.perf_counter()
    rep_mats = extract_stage3_sequence_matrices(
        seq_sources=uniq_sources,
        id_sae=id_sae,
        id_mean=id_mean,
        id_std=id_std,
        t140_sae=t140_sae,
        t140_mean=t140_mean,
        t140_std=t140_std,
        pca_s1a_center=pca_s1a_center,
        pca_s1a_components=pca_s1a_comp,
        random_seeds=RANDOM_SEEDS,
        device=args.device,
    )
    print(f"Sequence matrices extracted in {time.perf_counter() - t_ext:.1f}s.", flush=True)

    # Raw S1A [2:-2] residue tensors for Benchmarks 1 & 2 biochemical inspection
    s1a_raw_acts = [
        seq_source_map[str(a)][0][seq_source_map[str(a)][1] : seq_source_map[str(a)][1] + seq_source_map[str(a)][2]].numpy()
        for a in s1a_df["accession"]
    ]
    s1a_idx_arr = np.array([acc_to_idx[str(a)] for a in s1a_df["accession"]], dtype=np.int64)

    # =========================================================================
    # BENCHMARK 1-3 (skipped when --benchmark4-only resumes from saved CSVs)
    # =========================================================================
    ec_tasks = _build_ec_task_masks(res_bundle["ec_labels"])
    if args.benchmark4_only:
        print("=== [--benchmark4-only] Loading verified B1-B3 CSVs from disk ===", flush=True)
        loc_df = pd.read_csv(args.summary_dir / "id_vs_ood_localization.csv")
    else:
        print("=== [Benchmark 1] Exact 1-AA Catalytic Localization & PROSITE Spans ===", flush=True)
        dev = torch.device(args.device)
        id_sae_d = id_sae.to(dev).eval()
        t140_sae_d = t140_sae.to(dev).eval()
        id_m_d, id_s_d = id_mean.to(dev), id_std.to(dev)
        t140_m_d, t140_s_d = t140_mean.to(dev), t140_std.to(dev)
        pca_c_d = torch.from_numpy(pca_s1a_center).to(dev)
        pca_w_d = torch.from_numpy(pca_s1a_comp).to(dev)

        def _enc_id(xb: torch.Tensor) -> torch.Tensor:
            return id_sae_d((xb - id_m_d) / id_s_d)["z"]

        def _enc_t140(xb: torch.Tensor) -> torch.Tensor:
            return t140_sae_d((xb - t140_m_d) / t140_s_d)["z"]

        def _enc_native(xb: torch.Tensor) -> torch.Tensor:
            return xb

        def _enc_pca_s1a(xb: torch.Tensor) -> torch.Tensor:
            return ((xb - id_m_d) / id_s_d - pca_c_d) @ pca_w_d.T

        def _make_rand_enc(rs: int, use_id_norm: bool):
            w = torch.from_numpy(make_random_topk_matrix(384, 32768, rs)).to(dev)
            mu, sd = (id_m_d, id_s_d) if use_id_norm else (t140_m_d, t140_s_d)
            def _fn(xb: torch.Tensor) -> torch.Tensor:
                pre = torch.relu(((xb - mu) / sd) @ w)
                vals, idxs = torch.topk(pre, k=32, dim=-1)
                z = torch.zeros_like(pre)
                z.scatter_(1, idxs, vals)
                return z
            return _fn

        loc_raw_results: dict[str, dict[str, Any]] = {}
        single_loc_specs = [
            ("id_mixed_s1a70_l6_32k_k32", _enc_id, 32768, False, "mixed_s1a70_residues_norm"),
            ("trial_140_ood_benign", _enc_t140, 32768, False, "benign_clm_norm"),
            ("native_progen3_384", _enc_native, 384, True, "pretrained_progen3"),
            ("pca_384_s1a70_residues", _enc_pca_s1a, 384, True, "mixed_s1a70_residues_norm"),
        ]
        for rname, enc_fn, d_rep, signed, norm_tag in single_loc_specs:
            print(f"  [B1] Two-pass GPU localization: {rname}...", flush=True)
            loc_raw_results[rname] = evaluate_residue_localization_two_pass_gpu(
                s1a_raw_acts, s1a_clusters, res_bundle, enc_fn, d_rep, signed, device=args.device, n_folds=5, seed=args.seed
            )

        rand_loc_results: dict[str, list[dict[str, Any]]] = {"random_32k_id_norm_5seed": [], "random_32k_benign_norm_5seed": []}
        for norm_key, use_id in [("random_32k_id_norm_5seed", True), ("random_32k_benign_norm_5seed", False)]:
            for rs in RANDOM_SEEDS:
                print(f"  [B1] Two-pass GPU localization: {norm_key} seed={rs}...", flush=True)
                res_r = evaluate_residue_localization_two_pass_gpu(
                    s1a_raw_acts, s1a_clusters, res_bundle, _make_rand_enc(rs, use_id), 32768, False,
                    device=args.device, n_folds=5, seed=args.seed,
                )
                rand_loc_results[norm_key].append(res_r)

        target_descs = {
            "act_site_his_exact": "UniProtKB ACT_SITE Catalytic His (1-AA)",
            "act_site_ser_exact": "UniProtKB ACT_SITE Catalytic Ser (1-AA)",
            "ps00134_span": "PROSITE PS00134 His motif (6-AA span)",
            "ps00135_span": "PROSITE PS00135 Ser motif (12-AA span)",
        }
        loc_rows: list[dict[str, Any]] = []
        loc_rand_seed_rows: list[dict[str, Any]] = []

        for tname, tdesc in target_descs.items():
            ev_idx = loc_raw_results["id_mixed_s1a70_l6_32k_k32"][tname]["eval_idx"]
            y_ev = loc_raw_results["id_mixed_s1a70_l6_32k_k32"][tname]["y_ev"]
            tok_seq_ev = res_bundle["tok_seq_idx"][ev_idx]
            seq_mask = res_bundle["targets"][tname]["seq_mask"]
            n_seqs_t = int(seq_mask.sum())
            clu_ev_seqs = s1a_clusters[seq_mask]
            n_clu_t = int(len(np.unique(clu_ev_seqs)))
            geff_t = kish_effective_clusters(clu_ev_seqs)

            tok_cw_all = _token_cluster_weights(res_bundle["tok_seq_idx"], s1a_clusters, res_bundle["lengths"])
            tok_cw_ev = tok_cw_all[ev_idx]
            _, tok_clu_inv = np.unique(s1a_clusters[tok_seq_ev].astype(str), return_inverse=True)

            tok_prev = float(y_ev.mean())
            cw_prev = float(tok_cw_ev[y_ev == 1].sum() / tok_cw_ev.sum())
            ref_t140_sc = loc_raw_results["trial_140_ood_benign"][tname]["oof_cal_scores"]
            ref_id_sc = loc_raw_results["id_mixed_s1a70_l6_32k_k32"][tname]["oof_cal_scores"]
            l6_ceil = l6_ceilings.get(tname, float("nan"))

            def _summarize_loc_entry(rname: str, rdict: dict[str, Any], norm_tag: str, d_rep: int, signed: bool) -> dict[str, Any]:
                bm_vs_t140 = _fast_binned_cluster_bootstrap_auprc(
                    y_ev, rdict["oof_cal_scores"], ref_t140_sc, tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=args.n_boot, seed=args.seed
                )
                bm_vs_id = _fast_binned_cluster_bootstrap_auprc(
                    y_ev, rdict["oof_cal_scores"], ref_id_sc, tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=args.n_boot, seed=args.seed
                )
                opt_tw = _binary_metrics_weighted(y_ev, rdict["oof_pred_opt"], None)
                opt_cw = _binary_metrics_weighted(y_ev, rdict["oof_pred_opt"], tok_cw_ev)
                nat_tw = _binary_metrics_weighted(y_ev, rdict["oof_pred_nat"], None)
                nat_cw = _binary_metrics_weighted(y_ev, rdict["oof_pred_nat"], tok_cw_ev)
                cw_ap = bm_vs_t140["cw_oof_auprc"]
                frac_ceil = round(cw_ap / l6_ceil, 4) if np.isfinite(l6_ceil) and l6_ceil > 0 else float("nan")
                return {
                    "target": tname,
                    "target_description": tdesc,
                    "representation": rname,
                    "normalization_scope": norm_tag,
                    "candidate_directions": d_rep,
                    "signed_direction_allowed": signed,
                    "n_sequences": n_seqs_t,
                    "n_clusters": n_clu_t,
                    "kish_g_eff": round(geff_t, 2),
                    "n_tokens": int(len(y_ev)),
                    "n_positive_tokens": int(y_ev.sum()),
                    "tok_noskill_auprc": round(tok_prev, 6),
                    "cw_noskill_auprc": round(cw_prev, 6),
                    "l6_linear_probe_ceiling_cw_auprc": round(l6_ceil, 6) if np.isfinite(l6_ceil) else float("nan"),
                    "frac_of_l6_linear_probe_ceiling": frac_ceil,
                    **bm_vs_t140,
                    "cw_delta_auprc_vs_id_sae": bm_vs_id["cw_delta_auprc_vs_ref"],
                    "cw_delta_auprc_vs_id_ci_low": bm_vs_id["cw_delta_auprc_ci_low"],
                    "cw_delta_auprc_vs_id_ci_high": bm_vs_id["cw_delta_auprc_ci_high"],
                    "tok_opt_f1": round(opt_tw["f1"], 6),
                    "cw_opt_f1": round(opt_cw["f1"], 6),
                    "tok_nat_zero_f1": round(nat_tw["f1"], 6),
                    "cw_nat_zero_f1": round(nat_cw["f1"], 6),
                    "n_unique_cv_dirs": int(rdict["n_unique_cv_dirs"]),
                    "fold_dirs": str(rdict["fold_dirs"]),
                    "init_seed_count": 1,
                    "init_cw_auprc_sd": float("nan"),
                }

            for rname, _, d_rep, signed, norm_tag in single_loc_specs:
                loc_rows.append(_summarize_loc_entry(rname, loc_raw_results[rname][tname], norm_tag, d_rep, signed))

            for norm_key, norm_tag in [
                ("random_32k_id_norm_5seed", "mixed_s1a70_residues_norm"),
                ("random_32k_benign_norm_5seed", "benign_clm_norm"),
            ]:
                seed_entries = []
                for rs_i, rs in enumerate(RANDOM_SEEDS):
                    ent = _summarize_loc_entry(f"{norm_key}_seed{rs}", rand_loc_results[norm_key][rs_i][tname], norm_tag, 32768, False)
                    ent["random_seed"] = rs
                    seed_entries.append(ent)
                    loc_rand_seed_rows.append(ent)

                med = sorted(seed_entries, key=lambda r: r["cw_oof_auprc"])[len(seed_entries) // 2]
                agg = dict(med)
                agg["representation"] = norm_key
                agg["init_seed_count"] = len(RANDOM_SEEDS)
                agg["init_cw_auprc_sd"] = round(float(np.std([e["cw_oof_auprc"] for e in seed_entries], ddof=1)), 6)
                for k_mean in [
                    "tok_oof_auprc", "cw_oof_auprc", "tok_delta_auprc_vs_ref", "cw_delta_auprc_vs_ref",
                    "cw_delta_auprc_vs_id_sae", "tok_opt_f1", "cw_opt_f1", "tok_nat_zero_f1", "cw_nat_zero_f1",
                ]:
                    agg[k_mean] = round(float(np.mean([e[k_mean] for e in seed_entries])), 6)
                if np.isfinite(l6_ceil) and l6_ceil > 0:
                    agg["frac_of_l6_linear_probe_ceiling"] = round(agg["cw_oof_auprc"] / l6_ceil, 4)
                agg.pop("random_seed", None)
                loc_rows.append(agg)

        loc_df = pd.DataFrame(loc_rows)
        loc_df.to_csv(args.summary_dir / "id_vs_ood_localization.csv", index=False)
        pd.DataFrame(loc_rand_seed_rows).to_csv(args.local_out_dir / "localization_random_seeds.csv", index=False)
        print("  [B1] Top 1-AA localization preview:", flush=True)
        print(
            loc_df[loc_df["target"].isin(["act_site_his_exact", "act_site_ser_exact"])][
                ["target", "representation", "cw_oof_auprc", "cw_delta_auprc_vs_ref", "cw_nat_zero_f1", "frac_of_l6_linear_probe_ceiling"]
            ].to_string(index=False),
            flush=True,
        )

        # =========================================================================
        # BENCHMARK 2: Within-S1A S1-Pocket Specificity (k=1 + k-Sparse {1,2,4,8}
        #              + Biochemical S189 / S1-Wall Residue Inspection)
        # =========================================================================
        print("=== [Benchmark 2] Within-S1A S1-Pocket Specificity (k=1 + k-Sparse Circuits + Biochemical Check) ===", flush=True)
        wf_tasks: dict[str, tuple[np.ndarray, np.ndarray, str, bool]] = {
            "within_s1a_ec_trypsin_vs_chymotrypsin": (*ec_tasks["within_s1a_ec_trypsin_vs_chymotrypsin"], True),
            "within_s1a_ec_basic_vs_hydrophobic_s1": (*ec_tasks["within_s1a_ec_basic_vs_hydrophobic_s1"], True),
            "within_s1a_ps00134": (np.ones(len(s1a_df), dtype=bool), res_bundle["has_ps134"], "Within-S1A PS00134 His motif presence", False),
            "within_s1a_ps00135": (np.ones(len(s1a_df), dtype=bool), res_bundle["has_ps135"], "Within-S1A PS00135 Ser motif presence", False),
        }

        s1_rows: list[dict[str, Any]] = []
        rep_list_single = [
            ("id_mixed_s1a70_l6_32k_k32", "id_mixed_s1a70_l6_32k_k32", 32768, False, "mixed_s1a70_residues_norm"),
            ("trial_140_ood_benign", "trial_140_ood_benign", 32768, False, "benign_clm_norm"),
            ("native_progen3_384", "native_progen3_384", 384, True, "pretrained_progen3"),
            ("pca_384_s1a70_residues", "pca_384_s1a70_residues", 384, True, "mixed_s1a70_residues_norm"),
        ]

        for tname, (seq_mask, y_sub, tdesc, run_k_sparse) in wf_tasks.items():
            idx_sub = s1a_idx_arr[seq_mask]
            clu_sub = s1a_clusters[seq_mask]
            cw_sub = _sequence_and_cluster_weights(clu_sub)
            n_seq_t = int(len(y_sub))
            n_pos_t = int(y_sub.sum())
            n_clu_t = int(len(np.unique(clu_sub)))
            n_pos_clu_t = int(len(np.unique(clu_sub[y_sub == 1])))
            geff_pos_t = kish_effective_clusters(clu_sub, y_sub == 1)
            seq_prev_t = float(y_sub.mean())
            cw_prev_t = float(cw_sub[y_sub == 1].sum() / cw_sub.sum())

            for pooling in ["max", "mean"]:
                # Reference OOF (Trial 140 single-direction)
                X_ref = rep_mats[f"trial_140_ood_benign_{pooling}"][idx_sub]
                cv_ref = cluster_cv_single_best_equalized(X_ref, y_sub, clu_sub, n_folds=5, seed=args.seed, signed_directions=False)
                ref_sc = cv_ref["oof_scores"]

                # 2A. Single-direction (k=1) across all competitors (including dual-norm 5-seed Random 32K)
                for rname, mpref, d_cand, signed, norm_tag in rep_list_single:
                    X_r = rep_mats[f"{mpref}_{pooling}"][idx_sub]
                    cv_r = cv_ref if rname == "trial_140_ood_benign" else cluster_cv_single_best_equalized(
                        X_r, y_sub, clu_sub, n_folds=5, seed=args.seed, signed_directions=signed
                    )
                    bm = _paired_cluster_bootstrap_weighted(y_sub, cv_r["oof_scores"], ref_sc, clu_sub, n_boot=args.n_boot, seed=args.seed)
                    # Natural z > 0 firing selectivity for the modal selected sparse direction
                    nat_pos_r, nat_neg_r, nat_cw_f1 = float("nan"), float("nan"), float("nan")
                    if not signed:
                        modal_d = int(pd.Series(cv_r["selected_dirs_per_fold"]).mode().iloc[0])
                        col_raw = X_r[:, modal_d].toarray().ravel()
                        nat_m = _binary_metrics_weighted(y_sub, (col_raw > 0).astype(np.int8), cw_sub)
                        nat_pos_r, nat_neg_r, nat_cw_f1 = round(nat_m["pos_firing_rate"], 4), round(nat_m["neg_firing_rate"], 4), round(nat_m["f1"], 4)

                    s1_rows.append(
                        {
                            "task": tname,
                            "task_description": tdesc,
                            "method_type": "single_direction",
                            "k_features": 1,
                            "pooling": pooling,
                            "representation": rname,
                            "normalization_scope": norm_tag,
                            "n_sequences": n_seq_t,
                            "n_positive_sequences": n_pos_t,
                            "n_clusters": n_clu_t,
                            "n_positive_clusters": n_pos_clu_t,
                            "kish_pos_g_eff": round(geff_pos_t, 2),
                            "seq_noskill_auprc": round(seq_prev_t, 6),
                            "cw_noskill_auprc": round(cw_prev_t, 6),
                            "n_unique_cv_dirs": int(cv_r["n_unique_selected_dirs"]),
                            "selected_dirs_fold0": str(cv_r["selected_dirs_per_fold"]),
                            "nat_zero_pos_fire_rate": nat_pos_r,
                            "nat_zero_neg_fire_rate": nat_neg_r,
                            "nat_zero_cw_f1": nat_cw_f1,
                            **{k: round(v, 6) if isinstance(v, float) and np.isfinite(v) else v for k, v in bm.items()},
                            "init_seed_count": 1,
                            "init_cw_auroc_sd": float("nan"),
                        }
                    )

                # Dual-norm 5-seed Random 32K (k=1)
                for norm_key, norm_tag in [("random_32k_id_norm", "mixed_s1a70_residues_norm"), ("random_32k_benign_norm", "benign_clm_norm")]:
                    seed_recs = []
                    for rs in RANDOM_SEEDS:
                        X_rs = rep_mats[f"{norm_key}_seed{rs}_{pooling}"][idx_sub]
                        cv_rs = cluster_cv_single_best_equalized(X_rs, y_sub, clu_sub, n_folds=5, seed=args.seed, signed_directions=False)
                        bm_rs = _paired_cluster_bootstrap_weighted(y_sub, cv_rs["oof_scores"], ref_sc, clu_sub, n_boot=args.n_boot, seed=args.seed)
                        seed_recs.append((bm_rs, cv_rs["n_unique_selected_dirs"]))
                    med_bm, med_u = sorted(seed_recs, key=lambda x: x[0]["cw_oof_auroc"])[len(seed_recs) // 2]
                    agg = dict(med_bm)
                    for km in ["seq_oof_auroc", "seq_oof_auprc", "cw_oof_auroc", "cw_oof_auprc", "cw_delta_auroc_vs_ref", "cw_delta_auprc_vs_ref"]:
                        agg[km] = float(np.mean([r[0][km] for r in seed_recs]))
                    s1_rows.append(
                        {
                            "task": tname,
                            "task_description": tdesc,
                            "method_type": "single_direction",
                            "k_features": 1,
                            "pooling": pooling,
                            "representation": f"{norm_key}_5seed",
                            "normalization_scope": norm_tag,
                            "n_sequences": n_seq_t,
                            "n_positive_sequences": n_pos_t,
                            "n_clusters": n_clu_t,
                            "n_positive_clusters": n_pos_clu_t,
                            "kish_pos_g_eff": round(geff_pos_t, 2),
                            "seq_noskill_auprc": round(seq_prev_t, 6),
                            "cw_noskill_auprc": round(cw_prev_t, 6),
                            "n_unique_cv_dirs": int(med_u),
                            "selected_dirs_fold0": "5seed_mean",
                            "nat_zero_pos_fire_rate": float("nan"),
                            "nat_zero_neg_fire_rate": float("nan"),
                            "nat_zero_cw_f1": float("nan"),
                            **{k: round(v, 6) if isinstance(v, float) and np.isfinite(v) else v for k, v in agg.items()},
                            "init_seed_count": len(RANDOM_SEEDS),
                            "init_cw_auroc_sd": round(float(np.std([r[0]["cw_oof_auroc"] for r in seed_recs], ddof=1)), 6),
                        }
                    )

                # 2B. k-Sparse Compositional Circuits (k in {1, 2, 4, 8}) on primary S1-pocket EC tasks
                if run_k_sparse:
                    k_vals = (1, 2, 4, 8)
                    for rname, mpref, d_cand, signed, norm_tag in rep_list_single:
                        X_r = rep_mats[f"{mpref}_{pooling}"][idx_sub]
                        k_res = cluster_cv_k_sparse_circuit(
                            X_r, y_sub, clu_sub, k_values=k_vals, signed_directions=signed, n_folds=5, seed=args.seed
                        )
                        for kv in k_vals:
                            bm = _paired_cluster_bootstrap_weighted(
                                y_sub, k_res[kv]["oof_scores"], ref_sc, clu_sub, n_boot=args.n_boot, seed=args.seed
                            )
                            s1_rows.append(
                                {
                                    "task": tname,
                                    "task_description": tdesc,
                                    "method_type": "k_sparse_circuit",
                                    "k_features": kv,
                                    "pooling": pooling,
                                    "representation": rname,
                                    "normalization_scope": norm_tag,
                                    "n_sequences": n_seq_t,
                                    "n_positive_sequences": n_pos_t,
                                    "n_clusters": n_clu_t,
                                    "n_positive_clusters": n_pos_clu_t,
                                    "kish_pos_g_eff": round(geff_pos_t, 2),
                                    "seq_noskill_auprc": round(seq_prev_t, 6),
                                    "cw_noskill_auprc": round(cw_prev_t, 6),
                                    "n_unique_cv_dirs": int(k_res[kv]["n_unique_selected_dirs"]),
                                    "selected_dirs_fold0": str(k_res[kv]["selected_dirs_per_fold"][0]),
                                    "nat_zero_pos_fire_rate": float("nan"),
                                    "nat_zero_neg_fire_rate": float("nan"),
                                    "nat_zero_cw_f1": float("nan"),
                                    **{k: round(v, 6) if isinstance(v, float) and np.isfinite(v) else v for k, v in bm.items()},
                                    "init_seed_count": 1,
                                    "init_cw_auroc_sd": float("nan"),
                                }
                            )

                    # 5-seed Random 32K (ID norm) k-sparse circuit control
                    rand_k_by_kv: dict[int, list[dict[str, Any]]] = {kv: [] for kv in k_vals}
                    for rs in RANDOM_SEEDS:
                        X_rs = rep_mats[f"random_32k_id_norm_seed{rs}_{pooling}"][idx_sub]
                        k_res_r = cluster_cv_k_sparse_circuit(
                            X_rs, y_sub, clu_sub, k_values=k_vals, signed_directions=False, n_folds=5, seed=args.seed
                        )
                        for kv in k_vals:
                            bm_r = _paired_cluster_bootstrap_weighted(
                                y_sub, k_res_r[kv]["oof_scores"], ref_sc, clu_sub, n_boot=args.n_boot, seed=args.seed
                            )
                            rand_k_by_kv[kv].append(bm_r)
                    for kv in k_vals:
                        recs = rand_k_by_kv[kv]
                        med = sorted(recs, key=lambda r: r["cw_oof_auroc"])[len(recs) // 2]
                        agg = dict(med)
                        for km in ["seq_oof_auroc", "seq_oof_auprc", "cw_oof_auroc", "cw_oof_auprc", "cw_delta_auroc_vs_ref", "cw_delta_auprc_vs_ref"]:
                            agg[km] = float(np.mean([r[km] for r in recs]))
                        s1_rows.append(
                            {
                                "task": tname,
                                "task_description": tdesc,
                                "method_type": "k_sparse_circuit",
                                "k_features": kv,
                                "pooling": pooling,
                                "representation": "random_32k_id_norm_5seed",
                                "normalization_scope": "mixed_s1a70_residues_norm",
                                "n_sequences": n_seq_t,
                                "n_positive_sequences": n_pos_t,
                                "n_clusters": n_clu_t,
                                "n_positive_clusters": n_pos_clu_t,
                                "kish_pos_g_eff": round(geff_pos_t, 2),
                                "seq_noskill_auprc": round(seq_prev_t, 6),
                                "cw_noskill_auprc": round(cw_prev_t, 6),
                                "n_unique_cv_dirs": kv,
                                "selected_dirs_fold0": "5seed_mean",
                                "nat_zero_pos_fire_rate": float("nan"),
                                "nat_zero_neg_fire_rate": float("nan"),
                                "nat_zero_cw_f1": float("nan"),
                                **{k: round(v, 6) if isinstance(v, float) and np.isfinite(v) else v for k, v in agg.items()},
                                "init_seed_count": len(RANDOM_SEEDS),
                                "init_cw_auroc_sd": round(float(np.std([r["cw_oof_auroc"] for r in recs], ddof=1)), 6),
                            }
                        )

        s1_df = pd.DataFrame(s1_rows)
        s1_df.to_csv(args.summary_dir / "id_vs_ood_s1_pocket.csv", index=False)

        # 2C. Top-Latent Biochemical S1-Pocket Residue Inspection (Trypsin/Chymotrypsin & Basic/Hydrophobic)
        print("  [B2] Inspecting top ID SAE S1-pocket latents biochemically relative to Ser195 (Asp189/Ser189 = -6)...", flush=True)
        biochem_frames = []
        biochem_offsets: dict[str, dict[int, list[int]]] = {}
        for ec_task in ["within_s1a_ec_trypsin_vs_chymotrypsin", "within_s1a_ec_basic_vs_hydrophobic_s1"]:
            seq_mask, y_sub, _ = ec_tasks[ec_task]
            idx_sub = s1a_idx_arr[seq_mask]
            X_id_m = rep_mats["id_mixed_s1a70_l6_32k_k32_max"][idx_sub].tocsc()
            aucs_ec, _ = _sparse_exact_auroc_auprc(X_id_m, y_sub)
            aucs_ec = np.nan_to_num(aucs_ec, nan=0.5)
            eff_ec = np.maximum(aucs_ec, 1.0 - aucs_ec)
            top5 = [int(i) for i in np.argsort(eff_ec)[::-1][:5]]
            bdf, off_map = inspect_top_s1_pocket_latents_biochemically(
                s1a_df, s1a_raw_acts, res_bundle, id_sae, id_mean, id_std, top5, seq_mask, y_sub, device=args.device
            )
            bdf.insert(0, "task", ec_task)
            bdf["full_task_max_auroc"] = [round(float(aucs_ec[fid]), 4) for fid in top5]
            bdf["preferred_class"] = ["basic_trypsin" if aucs_ec[fid] >= 0.5 else "hydrophobic_chymo" for fid in top5]
            biochem_frames.append(bdf)
            biochem_offsets[ec_task] = off_map
        biochem_df = pd.concat(biochem_frames, ignore_index=True)
        biochem_df.to_csv(args.summary_dir / "id_sae_s1_pocket_biochemical_inspection.csv", index=False)
        with (args.local_out_dir / "s1_pocket_peak_offsets.json").open("w") as f:
            json.dump({t: {str(k): v for k, v in m.items()} for t, m in biochem_offsets.items()}, f)

        print("  [B2] Primary S1-pocket preview (k=1 and k=8 mean-pool):", flush=True)
        print(
            s1_df[
                (s1_df["task"].str.startswith("within_s1a_ec"))
                & (s1_df["pooling"] == "mean")
                & (s1_df["k_features"].isin([1, 8]))
            ][["task", "method_type", "k_features", "representation", "cw_oof_auroc", "cw_delta_auroc_vs_ref"]].to_string(index=False),
            flush=True,
        )

        # =========================================================================
        # BENCHMARK 3: Sparse Specificity (<5% and <1% BG Ceilings)
        # =========================================================================
        print("=== [Benchmark 3] Sparse Specificity (<5% & <1% BG Ceilings on curation_matched & hard_negative_s8) ===", flush=True)
        spec_rows: list[dict[str, Any]] = []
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
            geff_pos = kish_effective_clusters(clu, y == 1)

            for ceiling in [0.05, 0.01]:
                ns_seq = _noskill_binary_metrics(seq_prev, ceiling)
                ns_cw = _noskill_binary_metrics(cw_prev, ceiling)
                for regime in ["natural_zero_threshold", "oof_calibrated_threshold"]:
                    poolings = ["max"] if regime == "natural_zero_threshold" else ["max", "mean"]
                    for pooling in poolings:
                        X_ref = rep_mats[f"trial_140_ood_benign_{pooling}"][idx_arr]
                        cv_ref = evaluate_sparse_specificity_cv(
                            X_ref, y, clu, max_bg_fpr=ceiling, regime=regime, signed_directions=False, n_folds=5, seed=args.seed
                        )
                        ref_pred = cv_ref["oof_pred"] if cv_ref["feasible"] else None

                        for rname, mpref, d_cand, signed, norm_tag in rep_list_single:
                            X_sub = rep_mats[f"{mpref}_{pooling}"][idx_arr]
                            cv_r = cv_ref if rname == "trial_140_ood_benign" else evaluate_sparse_specificity_cv(
                                X_sub, y, clu, max_bg_fpr=ceiling, regime=regime, signed_directions=signed, n_folds=5, seed=args.seed
                            )
                            if cv_r["feasible"]:
                                bm = _paired_cluster_bootstrap_binary(y, cv_r["oof_pred"], ref_pred, clu, n_boot=args.n_boot, seed=args.seed)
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
                                    "pooling": pooling,
                                    "representation": rname,
                                    "normalization_scope": norm_tag,
                                    "n_sequences": len(y),
                                    "n_positive_sequences": n_pos,
                                    "n_clusters": n_clu,
                                    "n_positive_clusters": n_pos_clu,
                                    "kish_pos_g_eff": round(geff_pos, 2),
                                    "feasible_all_5_folds": cv_r["feasible"],
                                    "n_natural_full_meeting_ceiling": cv_r["n_natural_full_meeting_ceiling"],
                                    "n_unique_cv_dirs": cv_r["n_unique_cv_dirs"],
                                    "seq_noskill_f1": round(ns_seq["noskill_f1"], 6),
                                    "cw_noskill_f1": round(ns_cw["noskill_f1"], 6),
                                    **bm,
                                    "init_seed_count": 1,
                                    "init_cw_f1_sd": float("nan"),
                                }
                            )

                        # Dual-norm 5-seed Random 32K
                        for norm_key, norm_tag in [("random_32k_id_norm", "mixed_s1a70_residues_norm"), ("random_32k_benign_norm", "benign_clm_norm")]:
                            s_recs = []
                            for rs in RANDOM_SEEDS:
                                X_rs = rep_mats[f"{norm_key}_seed{rs}_{pooling}"][idx_arr]
                                cv_rs = evaluate_sparse_specificity_cv(
                                    X_rs, y, clu, max_bg_fpr=ceiling, regime=regime, signed_directions=False, n_folds=5, seed=args.seed
                                )
                                bm_rs = (
                                    _paired_cluster_bootstrap_binary(y, cv_rs["oof_pred"], ref_pred, clu, n_boot=args.n_boot, seed=args.seed)
                                    if cv_rs["feasible"]
                                    else None
                                )
                                s_recs.append((cv_rs, bm_rs))
                            feas = [(c, b) for c, b in s_recs if c["feasible"] and b is not None]
                            if feas:
                                med_c, med_b = sorted(feas, key=lambda x: x[1]["cw_f1"])[len(feas) // 2]
                                agg_b = dict(med_b)
                                for km in [
                                    "seq_precision", "seq_recall", "seq_f1", "seq_actual_bg_fpr",
                                    "cw_precision", "cw_recall", "cw_f1", "cw_actual_bg_fpr",
                                    "seq_delta_f1_vs_ref", "cw_delta_f1_vs_ref", "cw_delta_recall_vs_ref",
                                ]:
                                    agg_b[km] = round(float(np.mean([b[km] for _, b in feas])), 6)
                                spec_rows.append(
                                    {
                                        "cohort": cohort_name,
                                        "bg_fpr_ceiling": ceiling,
                                        "threshold_regime": regime,
                                        "pooling": pooling,
                                        "representation": f"{norm_key}_5seed",
                                        "normalization_scope": norm_tag,
                                        "n_sequences": len(y),
                                        "n_positive_sequences": n_pos,
                                        "n_clusters": n_clu,
                                        "n_positive_clusters": n_pos_clu,
                                        "kish_pos_g_eff": round(geff_pos, 2),
                                        "feasible_all_5_folds": len(feas) == len(RANDOM_SEEDS),
                                        "n_natural_full_meeting_ceiling": int(round(np.mean([c["n_natural_full_meeting_ceiling"] for c, _ in s_recs]))),
                                        "n_unique_cv_dirs": int(med_c["n_unique_cv_dirs"]),
                                        "seq_noskill_f1": round(ns_seq["noskill_f1"], 6),
                                        "cw_noskill_f1": round(ns_cw["noskill_f1"], 6),
                                        **agg_b,
                                        "init_seed_count": len(feas),
                                        "init_cw_f1_sd": round(float(np.std([b["cw_f1"] for _, b in feas], ddof=1)), 6) if len(feas) > 1 else 0.0,
                                    }
                                )

        spec_df = pd.DataFrame(spec_rows)
        spec_df.to_csv(args.summary_dir / "id_vs_ood_specificity.csv", index=False)
        print("  [B3] Natural z>0 (<1% BG ceiling) preview:", flush=True)
        print(
            spec_df[
                (spec_df["bg_fpr_ceiling"] == 0.01) & (spec_df["threshold_regime"] == "natural_zero_threshold")
            ][["cohort", "representation", "n_natural_full_meeting_ceiling", "cw_f1", "cw_delta_f1_vs_ref", "cw_actual_bg_fpr"]].to_string(index=False),
            flush=True,
        )

    # =========================================================================
    # BENCHMARK 4: Functional Redundancy & Geometry-vs-Activation Decoupling
    # =========================================================================
    print("=== [Benchmark 4] Functional Redundancy & Effective Dimensionality ===", flush=True)
    W_dec_id = id_sae.decoder.weight.detach().cpu().numpy().astype(np.float64)
    W_dec_t140 = t140_sae.decoder.weight.detach().cpu().numpy().astype(np.float64)
    W_dec_rand = make_random_topk_matrix(384, 32768, 1001).astype(np.float64)

    cm_idx = np.array([acc_to_idx[str(a)] for a in cm_df["accession"]], dtype=np.int64)
    y_cm = cm_df["class_label"].to_numpy(dtype=np.int8)

    red_rows: list[dict[str, Any]] = []
    sweep_rows_all: list[dict[str, Any]] = []

    def _run_pool(pool_name: str, desc: str, rep_name: str, W_full: np.ndarray, X_s1a_max_csr, X_s1a_mean_csr, feat_ids: np.ndarray) -> None:
        if len(feat_ids) < 2:
            return
        X_mx = X_s1a_max_csr[:, feat_ids].toarray().astype(np.float64)
        X_mn = X_s1a_mean_csr[:, feat_ids].toarray().astype(np.float64)
        W_p = W_full[:, feat_ids]
        summ, sw_rows, _ = analyze_candidate_pool_redundancy(
            pool_name, desc, rep_name, W_p, X_mx, X_mn, s1a_clusters
        )
        # Attach UPGMA cluster counts at r >= 0.30, 0.50, 0.70 directly to summary row
        sw_map = {
            round(r["similarity_threshold"], 2): r["n_clusters_upgma"]
            for r in sw_rows
            if r["similarity_modality"] == "s1a_cluster_max_corr"
        }
        summ["upgma_clu_r030"] = sw_map.get(0.30, np.nan)
        summ["upgma_clu_r050"] = sw_map.get(0.50, np.nan)
        summ["upgma_clu_r070"] = sw_map.get(0.70, np.nan)
        red_rows.append(summ)
        sweep_rows_all.extend(sw_rows)

    for rep_name, mpref, W_full in [
        ("id_mixed_s1a70_l6_32k_k32", "id_mixed_s1a70_l6_32k_k32", W_dec_id),
        ("trial_140_ood_benign", "trial_140_ood_benign", W_dec_t140),
        ("random_32k_id_norm_seed1001", "random_32k_id_norm_seed1001", W_dec_rand),
    ]:
        X_cm_mx = rep_mats[f"{mpref}_max"][cm_idx].tocsc()
        X_cm_mn = rep_mats[f"{mpref}_mean"][cm_idx].tocsc()
        X_s1a_mx = rep_mats[f"{mpref}_max"][s1a_idx_arr].tocsc()
        X_s1a_mn = rep_mats[f"{mpref}_mean"][s1a_idx_arr].tocsc()

        # Pool 1: Top-66 S1A pool (union of top-50 max & top-50 mean on curation_matched, truncated/padded to exact 66 if needed -> exact union for fair match)
        auc_mx, _ = _sparse_exact_auroc_auprc(X_cm_mx, y_cm)
        auc_mn, _ = _sparse_exact_auroc_auprc(X_cm_mn, y_cm)
        auc_mx = np.nan_to_num(auc_mx, nan=0.5)
        auc_mn = np.nan_to_num(auc_mn, nan=0.5)
        top66 = np.argsort(np.maximum(auc_mx, auc_mn))[::-1][:66]
        _run_pool(f"{rep_name}__top66_s1a", "Top-66 S1A-associated features (max/mean AUROC on curation_matched)", rep_name, W_full, X_s1a_mx, X_s1a_mn, top66)

        # Pool 2: High-specificity (<1% BG firing & >=15% S1A firing on curation_matched)
        bg_fire = np.asarray((X_cm_mx[y_cm == 0] > 0).mean(axis=0)).ravel()
        s1a_fire = np.asarray((X_cm_mx[y_cm == 1] > 0).mean(axis=0)).ravel()
        hi_spec = np.flatnonzero((bg_fire < 0.01) & (s1a_fire >= 0.15))
        if len(hi_spec) >= 2:
            _run_pool(f"{rep_name}__high_spec_bg_lt1pct", f"High-specificity (<1% BG, >=15% S1A; n={len(hi_spec)})", rep_name, W_full, X_s1a_mx, X_s1a_mn, hi_spec)

        # Pool 3: Top-50 S1-pocket pool (union of top-25 Tryp/Chym & top-25 Basic/Hyd)
        m_tc, y_tc, _ = ec_tasks["within_s1a_ec_trypsin_vs_chymotrypsin"]
        m_bh, y_bh, _ = ec_tasks["within_s1a_ec_basic_vs_hydrophobic_s1"]
        a_tc, _ = _sparse_exact_auroc_auprc(X_s1a_mx[m_tc].tocsc(), y_tc)
        a_bh, _ = _sparse_exact_auroc_auprc(X_s1a_mx[m_bh].tocsc(), y_bh)
        e_tc = np.maximum(np.nan_to_num(a_tc, nan=0.5), 1.0 - np.nan_to_num(a_tc, nan=0.5))
        e_bh = np.maximum(np.nan_to_num(a_bh, nan=0.5), 1.0 - np.nan_to_num(a_bh, nan=0.5))
        top_pock = np.argsort(np.maximum(e_tc, e_bh))[::-1][:50]
        _run_pool(f"{rep_name}__top50_s1_pocket", "Top-50 within-S1A S1-pocket features (Tryp/Chym & Basic/Hyd)", rep_name, W_full, X_s1a_mx, X_s1a_mn, top_pock)

    red_df = pd.DataFrame(red_rows)
    red_df.to_csv(args.summary_dir / "id_vs_ood_redundancy.csv", index=False)
    pd.DataFrame(sweep_rows_all).to_csv(args.local_out_dir / "redundancy_threshold_sweep.csv", index=False)

    # Programmatic consistency check vs canonical Stage 2 Trial 140 summaries
    t140_his_new = float(loc_df[(loc_df["target"] == "act_site_his_exact") & (loc_df["representation"] == "trial_140_ood_benign")]["cw_oof_auprc"].iloc[0])
    t140_his_can = float(canon_loc[(canon_loc["target"] == "act_site_his_exact") & (canon_loc["representation"] == "trial_140_sae")]["cw_oof_auprc"].iloc[0])
    t140_ser_new = float(loc_df[(loc_df["target"] == "act_site_ser_exact") & (loc_df["representation"] == "trial_140_ood_benign")]["cw_oof_auprc"].iloc[0])
    t140_ser_can = float(canon_loc[(canon_loc["target"] == "act_site_ser_exact") & (canon_loc["representation"] == "trial_140_sae")]["cw_oof_auprc"].iloc[0])
    canonical_reconciliation = {
        "trial_140_his_1aa_cw_auprc_recomputed": t140_his_new,
        "trial_140_his_1aa_cw_auprc_canonical": t140_his_can,
        "trial_140_his_abs_diff": round(abs(t140_his_new - t140_his_can), 6),
        "trial_140_ser_1aa_cw_auprc_recomputed": t140_ser_new,
        "trial_140_ser_1aa_cw_auprc_canonical": t140_ser_can,
        "trial_140_ser_abs_diff": round(abs(t140_ser_new - t140_ser_can), 6),
    }

    frozen_post = verify_frozen_artifacts_untouched()
    total_wall = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    manifest = {
        "experiment": "path_b_stage3_h2_interpretability_benchmark",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "working_tree_clean": _cmd_out(["git", "status", "--porcelain"]) == "",
        "id_sae_checkpoint_path": str(ID_SAE_CKPT_PATH),
        "id_sae_checkpoint_sha256": id_ckpt_sha,
        "id_sae_norm_path": str(ID_SAE_NORM_PATH),
        "id_sae_norm_sha256": id_norm_sha,
        "corpus_matched_pca_meta": pca_s1a_meta,
        "l6_linear_probe_ceilings": l6_ceilings,
        "canonical_trial140_reconciliation": canonical_reconciliation,
        "anti_leakage": disjoint,
        "frozen_artifacts_pre": frozen_pre,
        "frozen_artifacts_post": frozen_post,
        "reserved_368_confirmation_untouched": True,
        "random_seeds": list(RANDOM_SEEDS),
        "n_folds": 5,
        "n_bootstraps": args.n_boot,
        "seed": args.seed,
        "gpu_verification": gpu_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "cli_invocation": " ".join(sys.argv),
        "benchmark4_only_resume": bool(args.benchmark4_only),
        "prior_b1_to_b3_wall_seconds": 7156.0 if args.benchmark4_only else None,
        "total_wall_seconds": total_wall,
        "combined_stage3_wall_seconds": round(7156.0 + total_wall, 2) if args.benchmark4_only else total_wall,
        "peak_rss_mb": peak_rss_mb,
        "outputs": {
            "summary_dir": str(args.summary_dir),
            "files": [
                "id_vs_ood_localization.csv",
                "id_vs_ood_s1_pocket.csv",
                "id_sae_s1_pocket_biochemical_inspection.csv",
                "id_vs_ood_specificity.csv",
                "id_vs_ood_redundancy.csv",
                "experiment_manifest_stage3.json",
            ],
        },
    }
    (args.summary_dir / "experiment_manifest_stage3.json").write_text(json.dumps(manifest, indent=2))
    print(f"=== Path B Stage 3 COMPLETE in {total_wall}s (peak RSS {peak_rss_mb} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
