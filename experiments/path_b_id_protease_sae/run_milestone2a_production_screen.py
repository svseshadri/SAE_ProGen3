"""Milestone 2A: Controlled Layer 6 Production Retraining Screen (5% vs 10% S1A, Full [0..L+3], AuxK).

Trains two Layer 6 (hidden_index=6), 32K, TopK=32 candidates (seed=42) on native
full-sequence [0..L+3] CLM tokens (5% vs 10% S1A mixed with Trial 140's exact
benign CLM training pool) with AuxK dead-latent revival, evaluates paired
behavioral fidelity (full_sequence_patch & residue_only_patch) and core
interpretability retention (1-AA catalytic His/Ser, k=8 S1-pocket circuit +
pocket-wall biochemistry, <1% BG sparse specificity), and triggers the 536M-token
extension ONLY if the 268.4M leader satisfies the prespecified 5.0%-5.5% gate.
"""
from __future__ import annotations

import argparse
import datetime
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    _sparse_exact_auroc_auprc,
)
from analysis.interpretability.path_b_stage3_benchmark import (
    cluster_cv_k_sparse_circuit,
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
from analysis.interpretability.trial_140_feature_discovery import verify_trial_140_checkpoint
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import (
    _build_ec_task_masks,
    _load_stage1_cohorts_and_sources,
    verify_gpu,
)
from topk_sae.models.in_distribution_training import (
    TRIAL140_MATCHED_CONFIG,
    build_non_reserved_validation_cohorts,
    evaluate_models_behavioral_fidelity,
    evaluate_residue_corpus_numerical,
    load_residue_activations_from_pt,
    sha256_file,
    verify_split_disjointness,
)
from topk_sae.models.production_mix_training import (
    STAGE2_ID_NORM_PATH,
    STAGE2_ID_SAE_CHECKPOINT,
    compute_mixture_normalization,
    load_benign_and_s1a_full_clm_pools,
    train_full_sequence_auxk_mixture_sae,
    verify_all_protected_artifacts_untouched,
)
from topk_sae.models.screening_sae import build_screening_sae


RANDOM_SEEDS = (1001, 1002, 1003, 1004, 1005)


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<error: {exc}>"


@torch.inference_mode()
def _extract_sae_max_mean_csr(
    seq_sources: list[tuple[torch.Tensor, int, int]],
    sae: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_seqs: int = 32,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Stream exact [2:-2] residue activations through an SAE into sparse max & mean CSR matrices."""
    dev = torch.device(device)
    sae_d = sae.to(dev).eval()
    m_d = mean.to(dev, dtype=torch.float32)
    s_d = std.to(dev, dtype=torch.float32)

    n_seq = len(seq_sources)
    d_sae = int(sae.d_sae)
    rows_mx, cols_mx, vals_mx = [], [], []
    rows_mn, cols_mn, vals_mn = [], [], []

    for start in range(0, n_seq, batch_seqs):
        end = min(start + batch_seqs, n_seq)
        lens = [seq_sources[i][2] for i in range(start, end)]
        chunks = [seq_sources[i][0][seq_sources[i][1] : seq_sources[i][1] + seq_sources[i][2]] for i in range(start, end)]
        x_cat = torch.cat(chunks, dim=0).to(dev, dtype=torch.float32)
        z_cat = sae_d((x_cat - m_d) / s_d)["z"]
        off = 0
        for local_i, L in enumerate(lens):
            seq_i = start + local_i
            z_seq = z_cat[off : off + L]
            off += L
            z_mx = z_seq.max(dim=0).values
            nz_mx = torch.nonzero(z_mx > 0, as_tuple=False).squeeze(-1)
            if nz_mx.numel() > 0:
                rows_mx.append(np.full(nz_mx.numel(), seq_i, dtype=np.int32))
                cols_mx.append(nz_mx.cpu().numpy().astype(np.int32))
                vals_mx.append(z_mx[nz_mx].cpu().numpy().astype(np.float32))
                z_mn = z_seq[:, nz_mx].mean(dim=0)
                rows_mn.append(np.full(nz_mx.numel(), seq_i, dtype=np.int32))
                cols_mn.append(nz_mx.cpu().numpy().astype(np.int32))
                vals_mn.append(z_mn.cpu().numpy().astype(np.float32))

    mx_csr = sp.csr_matrix(
        (np.concatenate(vals_mx), (np.concatenate(rows_mx), np.concatenate(cols_mx))),
        shape=(n_seq, d_sae),
        dtype=np.float32,
    )
    mn_csr = sp.csr_matrix(
        (np.concatenate(vals_mn), (np.concatenate(rows_mn), np.concatenate(cols_mn))),
        shape=(n_seq, d_sae),
        dtype=np.float32,
    )
    return mx_csr, mn_csr


def _evaluate_candidate_interpretability(
    candidates: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]],
    t140_sae: torch.nn.Module,
    t140_mean: torch.Tensor,
    t140_std: torch.Tensor,
    local_stage1_dir: Path,
    stage3_summary_dir: Path,
    device: str,
    n_boot: int,
    seed: int,
    leader_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run core interpretability retention benchmark on non-reserved discovery cohorts."""
    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(local_stage1_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().reset_index(drop=True)
    s1a_clusters = s1a_df["cluster_id"].to_numpy()
    uniprot_tsv = local_stage1_dir / "external_data/uniprot_s1a_active_site_ec_merops.tsv"
    res_bundle = build_s1a_residue_masks(s1a_df, uniprot_tsv)
    ec_tasks = _build_ec_task_masks(res_bundle["ec_labels"])

    uniq_accs = sorted(set(cm_df["accession"].astype(str).tolist()) | set(hn_df["accession"].astype(str).tolist()))
    uniq_sources = [seq_source_map[a] for a in uniq_accs]
    acc_to_idx = {a: i for i, a in enumerate(uniq_accs)}
    s1a_idx_arr = np.array([acc_to_idx[str(a)] for a in s1a_df["accession"]], dtype=np.int64)
    s1a_raw_acts = [
        seq_source_map[str(a)][0][seq_source_map[str(a)][1] : seq_source_map[str(a)][1] + seq_source_map[str(a)][2]].numpy()
        for a in s1a_df["accession"]
    ]

    # Load canonical Stage 3 reference metrics (Trial 140, Stage 2 ID SAE, benign-norm 5-seed Random 32K)
    s3_loc = pd.read_csv(stage3_summary_dir / "id_vs_ood_localization.csv")
    s3_s1 = pd.read_csv(stage3_summary_dir / "id_vs_ood_s1_pocket.csv")
    s3_spec = pd.read_csv(stage3_summary_dir / "id_vs_ood_specificity.csv")
    s3_manifest = json.loads((stage3_summary_dir / "experiment_manifest_stage3.json").read_text())
    l6_ceilings = s3_manifest["l6_linear_probe_ceilings"]

    # Pre-extract Trial 140 sequence matrices for paired OOF bootstrap comparisons
    t140_mx, t140_mn = _extract_sae_max_mean_csr(uniq_sources, t140_sae, t140_mean, t140_std, device=device)

    # Also compute Trial 140 1-AA OOF scores on GPU for paired localization bootstrap deltas
    dev = torch.device(device)
    t140_d = t140_sae.to(dev).eval()
    t140_md, t140_sd = t140_mean.to(dev, dtype=torch.float32), t140_std.to(dev, dtype=torch.float32)

    # Restrict res_bundle targets to the two exact 1-AA catalytic targets for fast, focused screening
    res_bundle_1aa = {
        **res_bundle,
        "targets": {
            k: res_bundle["targets"][k]
            for k in ("act_site_his_exact", "act_site_ser_exact")
        },
    }

    print("  [Interp] Computing Trial 140 1-AA reference scores on GPU...", flush=True)
    t140_loc_ref = evaluate_residue_localization_two_pass_gpu(
        s1a_raw_acts, s1a_clusters, res_bundle_1aa,
        lambda xb: t140_d((xb - t140_md) / t140_sd)["z"],
        32768, False, device=device, n_folds=5, seed=seed,
    )

    # Compute 5-seed Random 32K control under the winning candidate's mixture normalization!
    _, win_mean, win_std = candidates[leader_name]
    win_md, win_sd = win_mean.to(dev, dtype=torch.float32), win_std.to(dev, dtype=torch.float32)
    rand_mix_loc: list[dict[str, Any]] = []
    for rs in RANDOM_SEEDS:
        print(f"  [Interp] 5-seed Random 32K ({leader_name} norm) 1-AA localization seed={rs}...", flush=True)
        w = torch.from_numpy(make_random_topk_matrix(384, 32768, rs)).to(dev)
        def _rand_fn(xb: torch.Tensor, _w=w) -> torch.Tensor:
            pre = torch.relu(((xb - win_md) / win_sd) @ _w)
            vals, idxs = torch.topk(pre, k=32, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(1, idxs, vals)
            return z
        rand_mix_loc.append(
            evaluate_residue_localization_two_pass_gpu(
                s1a_raw_acts, s1a_clusters, res_bundle_1aa, _rand_fn, 32768, False, device=device, n_folds=5, seed=seed
            )
        )

    rows: list[dict[str, Any]] = []
    biochem_frames: list[pd.DataFrame] = []

    # Add Stage 3 canonical reference rows for Trial 140, Stage 2 ID SAE, and benign-norm Random 32K
    for ref_rep in ["trial_140_ood_benign", "id_mixed_s1a70_l6_32k_k32", "random_32k_benign_norm_5seed"]:
        for tname in ["act_site_his_exact", "act_site_ser_exact"]:
            r = s3_loc[(s3_loc["target"] == tname) & (s3_loc["representation"] == ref_rep)].iloc[0]
            rows.append({
                "model": ref_rep,
                "benchmark": "localization_1aa",
                "task": tname,
                "pooling_or_regime": "token_single_latent",
                "metric_name": "cw_oof_auprc",
                "primary_value": float(r["cw_oof_auprc"]),
                "ci_low": float(r["cw_oof_auprc_ci_low"]),
                "ci_high": float(r["cw_oof_auprc_ci_high"]),
                "secondary_sw_value": float(r["tok_oof_auprc"]),
                "natural_zero_cw_f1": float(r["cw_nat_zero_f1"]),
                "delta_vs_trial140": float(r["cw_delta_auprc_vs_ref"]),
                "extra_info": f"frac_l6_probe={r['frac_of_l6_linear_probe_ceiling']};fold_dirs={r['fold_dirs']}",
            })
        if ref_rep != "random_32k_benign_norm_5seed":
            for pool in ["max", "mean"]:
                r = s3_s1[
                    (s3_s1["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin")
                    & (s3_s1["method_type"] == "k_sparse_circuit")
                    & (s3_s1["k_features"] == 8)
                    & (s3_s1["pooling"] == pool)
                    & (s3_s1["representation"] == ref_rep)
                ].iloc[0]
                rows.append({
                    "model": ref_rep,
                    "benchmark": "s1_pocket_k8",
                    "task": "within_s1a_ec_trypsin_vs_chymotrypsin",
                    "pooling_or_regime": f"{pool}_k8",
                    "metric_name": "cw_oof_auroc",
                    "primary_value": float(r["cw_oof_auroc"]),
                    "ci_low": float(r["cw_oof_auroc_ci_low"]),
                    "ci_high": float(r["cw_oof_auroc_ci_high"]),
                    "secondary_sw_value": float(r["seq_oof_auroc"]),
                    "natural_zero_cw_f1": float("nan"),
                    "delta_vs_trial140": float(r["cw_delta_auroc_vs_ref"]),
                    "extra_info": f"n_unique_dirs={r['n_unique_cv_dirs']}",
                })
        for cohort_name in ["curation_matched", "hard_negative_s8"]:
            r = s3_spec[
                (s3_spec["cohort"] == cohort_name)
                & (s3_spec["bg_fpr_ceiling"] == 0.01)
                & (s3_spec["threshold_regime"] == "natural_zero_threshold")
                & (s3_spec["pooling"] == "max")
                & (s3_spec["representation"] == ref_rep)
            ].iloc[0]
            rows.append({
                "model": ref_rep,
                "benchmark": "sparse_specificity_lt1pct",
                "task": cohort_name,
                "pooling_or_regime": "natural_zero_max",
                "metric_name": "cw_f1",
                "primary_value": float(r["cw_f1"]),
                "ci_low": float(r["cw_f1_ci_low"]),
                "ci_high": float(r["cw_f1_ci_high"]),
                "secondary_sw_value": float(r["seq_f1"]),
                "natural_zero_cw_f1": float(r["cw_f1"]),
                "delta_vs_trial140": float(r["cw_delta_f1_vs_ref"]),
                "extra_info": f"n_qual={int(r['n_natural_full_meeting_ceiling'])};bg_fpr={r['cw_actual_bg_fpr']:.4f}",
            })

    # Add dual-norm 5-seed Random 32K under leader mixture norm
    tok_cw_all = _token_cluster_weights(res_bundle["tok_seq_idx"], s1a_clusters, res_bundle["lengths"])
    for tname in ["act_site_his_exact", "act_site_ser_exact"]:
        ev_idx = t140_loc_ref[tname]["eval_idx"]
        y_ev = t140_loc_ref[tname]["y_ev"]
        tok_seq_ev = res_bundle["tok_seq_idx"][ev_idx]
        tok_cw_ev = tok_cw_all[ev_idx]
        _, tok_clu_inv = np.unique(s1a_clusters[tok_seq_ev].astype(str), return_inverse=True)
        n_clu_t = int(len(np.unique(s1a_clusters[res_bundle["targets"][tname]["seq_mask"]])))
        ref_sc = t140_loc_ref[tname]["oof_cal_scores"]

        seed_bms = []
        seed_nat_f1s = []
        for rs_i in range(len(RANDOM_SEEDS)):
            rd = rand_mix_loc[rs_i][tname]
            bm = _fast_binned_cluster_bootstrap_auprc(y_ev, rd["oof_cal_scores"], ref_sc, tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=n_boot, seed=seed)
            nat = _binary_metrics_weighted(y_ev, rd["oof_pred_nat"], tok_cw_ev)
            seed_bms.append(bm)
            seed_nat_f1s.append(nat["f1"])
        med = sorted(seed_bms, key=lambda d: d["cw_oof_auprc"])[len(seed_bms) // 2]
        mean_cw = float(np.mean([d["cw_oof_auprc"] for d in seed_bms]))
        sd_cw = float(np.std([d["cw_oof_auprc"] for d in seed_bms], ddof=1))
        rows.append({
            "model": f"random_32k_{leader_name}_norm_5seed",
            "benchmark": "localization_1aa",
            "task": tname,
            "pooling_or_regime": "token_single_latent",
            "metric_name": "cw_oof_auprc",
            "primary_value": round(mean_cw, 6),
            "ci_low": float(med["cw_oof_auprc_ci_low"]),
            "ci_high": float(med["cw_oof_auprc_ci_high"]),
            "secondary_sw_value": round(float(np.mean([d["tok_oof_auprc"] for d in seed_bms])), 6),
            "natural_zero_cw_f1": round(float(np.mean(seed_nat_f1s)), 6),
            "delta_vs_trial140": round(float(np.mean([d["cw_delta_auprc_vs_ref"] for d in seed_bms])), 6),
            "extra_info": f"seed_sd={sd_cw:.4f};frac_l6_probe={mean_cw / l6_ceilings[tname]:.4f}",
        })

    # Now evaluate every new Milestone 2A candidate across all 3 core interpretability benchmarks!
    seq_mask_tc, y_tc, _ = ec_tasks["within_s1a_ec_trypsin_vs_chymotrypsin"]
    idx_tc = s1a_idx_arr[seq_mask_tc]
    clu_tc = s1a_clusters[seq_mask_tc]
    seq_mask_bh, y_bh, _ = ec_tasks["within_s1a_ec_basic_vs_hydrophobic_s1"]
    idx_bh = s1a_idx_arr[seq_mask_bh]
    clu_bh = s1a_clusters[seq_mask_bh]

    # Trial 140 k=8 reference OOF scores
    t140_tc_ref = {
        "max": cluster_cv_k_sparse_circuit(t140_mx[idx_tc], y_tc, clu_tc, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=seed),
        "mean": cluster_cv_k_sparse_circuit(t140_mn[idx_tc], y_tc, clu_tc, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=seed),
    }
    t140_bh_ref = {
        "mean": cluster_cv_k_sparse_circuit(t140_mn[idx_bh], y_bh, clu_bh, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=seed),
    }

    # Trial 140 sparse specificity reference predictions
    t140_spec_ref = {}
    for cohort_name, cdf in [("curation_matched", cm_df), ("hard_negative_s8", hn_df)]:
        c_idx = np.array([acc_to_idx[str(a)] for a in cdf["accession"]], dtype=np.int64)
        c_y = cdf["class_label"].to_numpy(dtype=np.int8)
        c_clu = cdf["cluster_id"].to_numpy()
        t140_spec_ref[cohort_name] = evaluate_sparse_specificity_cv(
            t140_mx[c_idx], c_y, c_clu, max_bg_fpr=0.01, regime="natural_zero_threshold",
            signed_directions=False, n_folds=5, seed=seed,
        )["oof_pred"]

    for cname_m, (sae_m, mean_m, std_m) in candidates.items():
        print(f"=== [Interp] Evaluating {cname_m} ===", flush=True)
        sae_d = sae_m.to(dev).eval()
        md, sd = mean_m.to(dev, dtype=torch.float32), std_m.to(dev, dtype=torch.float32)

        # 1. Exact 1-AA catalytic His & Ser localization
        loc_m = evaluate_residue_localization_two_pass_gpu(
            s1a_raw_acts, s1a_clusters, res_bundle_1aa,
            lambda xb, _s=sae_d, _m=md, _sd=sd: _s((xb - _m) / _sd)["z"],
            32768, False, device=device, n_folds=5, seed=seed,
        )
        for tname in ["act_site_his_exact", "act_site_ser_exact"]:
            ev_idx = loc_m[tname]["eval_idx"]
            y_ev = loc_m[tname]["y_ev"]
            tok_seq_ev = res_bundle["tok_seq_idx"][ev_idx]
            tok_cw_ev = tok_cw_all[ev_idx]
            _, tok_clu_inv = np.unique(s1a_clusters[tok_seq_ev].astype(str), return_inverse=True)
            n_clu_t = int(len(np.unique(s1a_clusters[res_bundle["targets"][tname]["seq_mask"]])))
            bm = _fast_binned_cluster_bootstrap_auprc(
                y_ev, loc_m[tname]["oof_cal_scores"], t140_loc_ref[tname]["oof_cal_scores"],
                tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=n_boot, seed=seed,
            )
            nat = _binary_metrics_weighted(y_ev, loc_m[tname]["oof_pred_nat"], tok_cw_ev)
            rows.append({
                "model": cname_m,
                "benchmark": "localization_1aa",
                "task": tname,
                "pooling_or_regime": "token_single_latent",
                "metric_name": "cw_oof_auprc",
                "primary_value": float(bm["cw_oof_auprc"]),
                "ci_low": float(bm["cw_oof_auprc_ci_low"]),
                "ci_high": float(bm["cw_oof_auprc_ci_high"]),
                "secondary_sw_value": float(bm["tok_oof_auprc"]),
                "natural_zero_cw_f1": round(float(nat["f1"]), 6),
                "delta_vs_trial140": float(bm["cw_delta_auprc_vs_ref"]),
                "extra_info": f"frac_l6_probe={bm['cw_oof_auprc'] / l6_ceilings[tname]:.4f};fold_dirs={loc_m[tname]['fold_dirs']}",
            })

        # 2. Sequence-level max/mean CSR matrices for S1-pocket circuits + sparse specificity
        mx_m, mn_m = _extract_sae_max_mean_csr(uniq_sources, sae_m, mean_m, std_m, device=device)

        for pool, X_p in [("max", mx_m), ("mean", mn_m)]:
            k_res = cluster_cv_k_sparse_circuit(
                X_p[idx_tc], y_tc, clu_tc, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=seed
            )
            for kv in (1, 2, 4, 8):
                bm = _paired_cluster_bootstrap_weighted(
                    y_tc, k_res[kv]["oof_scores"], t140_tc_ref[pool][kv]["oof_scores"], clu_tc, n_boot=n_boot, seed=seed
                )
                rows.append({
                    "model": cname_m,
                    "benchmark": f"s1_pocket_k{kv}",
                    "task": "within_s1a_ec_trypsin_vs_chymotrypsin",
                    "pooling_or_regime": f"{pool}_k{kv}",
                    "metric_name": "cw_oof_auroc",
                    "primary_value": round(float(bm["cw_oof_auroc"]), 6),
                    "ci_low": round(float(bm["cw_oof_auroc_ci_low"]), 6),
                    "ci_high": round(float(bm["cw_oof_auroc_ci_high"]), 6),
                    "secondary_sw_value": round(float(bm["seq_oof_auroc"]), 6),
                    "natural_zero_cw_f1": float("nan"),
                    "delta_vs_trial140": round(float(bm["cw_delta_auroc_vs_ref"]), 6),
                    "extra_info": f"n_unique_dirs={k_res[kv]['n_unique_selected_dirs']};fold0={k_res[kv]['selected_dirs_per_fold'][0]}",
                })

        # Basic vs Hydrophobic S1 k=8 mean
        k_bh = cluster_cv_k_sparse_circuit(
            mn_m[idx_bh], y_bh, clu_bh, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=seed
        )
        bm_bh = _paired_cluster_bootstrap_weighted(
            y_bh, k_bh[8]["oof_scores"], t140_bh_ref["mean"][8]["oof_scores"], clu_bh, n_boot=n_boot, seed=seed
        )
        rows.append({
            "model": cname_m,
            "benchmark": "s1_pocket_k8",
            "task": "within_s1a_ec_basic_vs_hydrophobic_s1",
            "pooling_or_regime": "mean_k8",
            "metric_name": "cw_oof_auroc",
            "primary_value": round(float(bm_bh["cw_oof_auroc"]), 6),
            "ci_low": round(float(bm_bh["cw_oof_auroc_ci_low"]), 6),
            "ci_high": round(float(bm_bh["cw_oof_auroc_ci_high"]), 6),
            "secondary_sw_value": round(float(bm_bh["seq_oof_auroc"]), 6),
            "natural_zero_cw_f1": float("nan"),
            "delta_vs_trial140": round(float(bm_bh["cw_delta_auroc_vs_ref"]), 6),
            "extra_info": f"n_unique_dirs={k_bh[8]['n_unique_selected_dirs']}",
        })

        # Biochemical S1-pocket wall inspection (top-5 per EC task)
        for ec_task, seq_m_t, y_t in [
            ("within_s1a_ec_trypsin_vs_chymotrypsin", seq_mask_tc, y_tc),
            ("within_s1a_ec_basic_vs_hydrophobic_s1", seq_mask_bh, y_bh),
        ]:
            aucs_ec, _ = _sparse_exact_auroc_auprc(mx_m[s1a_idx_arr[seq_m_t]].tocsc(), y_t)
            aucs_ec = np.nan_to_num(aucs_ec, nan=0.5)
            eff_ec = np.maximum(aucs_ec, 1.0 - aucs_ec)
            top5 = [int(i) for i in np.argsort(eff_ec)[::-1][:5]]
            bdf, _ = inspect_top_s1_pocket_latents_biochemically(
                s1a_df, s1a_raw_acts, res_bundle, sae_m, mean_m, std_m, top5, seq_m_t, y_t, device=device
            )
            bdf.insert(0, "task", ec_task)
            bdf.insert(0, "model", cname_m)
            bdf["full_task_max_auroc"] = [round(float(aucs_ec[fid]), 4) for fid in top5]
            biochem_frames.append(bdf)

        # 3. <1% BG natural z>0 sparse specificity on curation_matched & hard_negative_s8
        for cohort_name, cdf in [("curation_matched", cm_df), ("hard_negative_s8", hn_df)]:
            c_idx = np.array([acc_to_idx[str(a)] for a in cdf["accession"]], dtype=np.int64)
            c_y = cdf["class_label"].to_numpy(dtype=np.int8)
            c_clu = cdf["cluster_id"].to_numpy()
            cv_sp = evaluate_sparse_specificity_cv(
                mx_m[c_idx], c_y, c_clu, max_bg_fpr=0.01, regime="natural_zero_threshold",
                signed_directions=False, n_folds=5, seed=seed,
            )
            if cv_sp["feasible"]:
                bm_sp = _paired_cluster_bootstrap_binary(
                    c_y, cv_sp["oof_pred"], t140_spec_ref[cohort_name], c_clu, n_boot=n_boot, seed=seed
                )
                rows.append({
                    "model": cname_m,
                    "benchmark": "sparse_specificity_lt1pct",
                    "task": cohort_name,
                    "pooling_or_regime": "natural_zero_max",
                    "metric_name": "cw_f1",
                    "primary_value": float(bm_sp["cw_f1"]),
                    "ci_low": float(bm_sp["cw_f1_ci_low"]),
                    "ci_high": float(bm_sp["cw_f1_ci_high"]),
                    "secondary_sw_value": float(bm_sp["seq_f1"]),
                    "natural_zero_cw_f1": float(bm_sp["cw_f1"]),
                    "delta_vs_trial140": float(bm_sp["cw_delta_f1_vs_ref"]),
                    "extra_info": f"n_qual={cv_sp['n_natural_full_meeting_ceiling']};bg_fpr={bm_sp['cw_actual_bg_fpr']:.4f}",
                })

    return pd.DataFrame(rows), pd.concat(biochem_frames, ignore_index=True), {"kish_tc": round(kish_effective_clusters(clu_tc, y_tc == 1), 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token-budget", type=int, default=268_435_456)
    p.add_argument("--ext-token-budget", type=int, default=536_870_912)
    p.add_argument("--k-aux", type=int, default=512)
    p.add_argument("--alpha-aux", type=float, default=1.0 / 32.0)
    p.add_argument("--dead-token-threshold", type=int, default=4_194_304)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--smoke-test", action="store_true", help="Run minimal 16-step end-to-end smoke check without overwriting canonical summaries.")
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/path_b_production_retraining"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_production_retraining"))
    p.add_argument("--stage1-local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--stage3-summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.smoke_test:
        args.local_out_dir = Path("/tmp/m2a_smoke_test")
        args.summary_dir = Path("/tmp/m2a_smoke_test/summaries")
        args.token_budget = 65_536  # 16 steps x 4096
        args.n_boot = 20

    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Milestone 2A: Preflight, GPU & Protected Artifact Verification ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_protected_artifacts_untouched()
    disjoint = verify_split_disjointness()
    print(f"GPU: {gpu_info['torch_device_name']} (CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']})", flush=True)
    print("Protected artifacts pre-check: ALL UNTOUCHED. Split disjointness: ZERO OVERLAP.", flush=True)

    # Load full [0..L+3] training pools + held-out s1a70_test residues for trajectory & dictionary audit
    benign_f16, s1a_f16, pool_meta = load_benign_and_s1a_full_clm_pools()
    print(
        f"Loaded full [0..L+3] pools: benign={pool_meta['benign_full_clm_tokens']:,} tok "
        f"({pool_meta['benign_sequences']:,} seqs), S1A={pool_meta['s1a_full_clm_tokens']:,} tok "
        f"({pool_meta['s1a_sequences']:,} seqs)",
        flush=True,
    )
    test_res_f16, test_meta = load_residue_activations_from_pt(
        Path("data/embeddings/s1a70_test_layer6_raw.pt"),
        Path("data/processed/s1a70/s1a70_test.csv"),
    )
    test_df_meta = pd.read_csv("data/processed/s1a70/s1a70_test.csv", usecols=["sequence", "class_label"])
    test_res_cls = np.repeat(
        test_df_meta["class_label"].to_numpy(dtype=np.int8),
        test_df_meta["sequence"].str.len().to_numpy(dtype=np.int64),
    )

    if args.smoke_test:
        milestones = (args.token_budget,)
        ckpt_milestones = (args.token_budget,)
    else:
        milestones = (33_554_432, 67_108_864, 134_217_728, 201_326_592, args.token_budget)
        ckpt_milestones = (67_108_864, 134_217_728, 201_326_592, args.token_budget)

    # Load frozen Trial 140 & Stage 2 ID SAE for paired fidelity comparison
    t140_ckpt, _ = verify_trial_140_checkpoint()
    t140_sae = build_screening_sae(t140_ckpt["config"]).eval()
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_mean, t140_std = t140_ckpt["input_mean"].float(), t140_ckpt["input_std"].float()

    s2_ckpt = torch.load(STAGE2_ID_SAE_CHECKPOINT, map_location="cpu", weights_only=False)
    s2_sae = build_screening_sae(s2_ckpt["config"]).eval()
    s2_sae.load_state_dict(s2_ckpt["model_state_dict"])
    s2_mean, s2_std = s2_ckpt["input_mean"].float(), s2_ckpt["input_std"].float()

    # =========================================================================
    # PHASE 1: Train Candidate A (5% S1A) and Candidate B (10% S1A), Full [0..L+3] + AuxK
    # =========================================================================
    candidate_specs = [
        ("m2a_s1a05_fullseq_auxk", 0.05),
        ("m2a_s1a10_fullseq_auxk", 0.10),
    ]
    trained_models: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]] = {}
    traj_frames: list[pd.DataFrame] = []
    dict_audit_rows: list[dict[str, Any]] = []
    train_summaries: dict[str, Any] = {}
    ckpt_provenance: dict[str, Any] = {}

    for cname, s1a_frac in candidate_specs:
        cdir = args.local_out_dir / f"{cname}_seed{args.seed}"
        cdir.mkdir(parents=True, exist_ok=True)
        norm_mean, norm_std, norm_meta = compute_mixture_normalization(benign_f16, s1a_f16, s1a_fraction=s1a_frac)
        norm_path = cdir / f"normalization_{cname}.pt"
        torch.save({"input_mean": norm_mean, "input_std": norm_std, "mean": norm_mean, "std": norm_std, "meta": norm_meta}, norm_path)

        cfg = {
            **TRIAL140_MATCHED_CONFIG,
            "seed": args.seed,
            "data_seed": args.seed,
            "token_processing_policy": "full_sequence_[0..L+3]",
            "s1a_fraction": s1a_frac,
            "benign_fraction": 1.0 - s1a_frac,
            "k_aux": args.k_aux,
            "alpha_aux": args.alpha_aux,
            "dead_token_threshold": args.dead_token_threshold,
            "training_objective": "reconstruction_plus_auxk",
        }
        print(f"\n=== Training {cname} ({s1a_frac:.0%} S1A / {1.0 - s1a_frac:.0%} Benign, full [0..L+3], AuxK) ===", flush=True)
        model, traj_df, tsum = train_full_sequence_auxk_mixture_sae(
            benign_f16=benign_f16,
            s1a_f16=s1a_f16,
            test_residues_f16=test_res_f16,
            input_mean=norm_mean,
            input_std=norm_std,
            output_dir=cdir,
            config=cfg,
            s1a_fraction=s1a_frac,
            token_budget=args.token_budget,
            milestone_tokens=milestones,
            checkpoint_milestones=ckpt_milestones,
            device=args.device,
        )
        traj_df.insert(0, "model", cname)
        traj_frames.append(traj_df)
        train_summaries[cname] = tsum
        ckpt_path = cdir / f"milestone_{args.token_budget}.pt"
        ckpt_provenance[cname] = {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "norm_path": str(norm_path),
            "norm_sha256": sha256_file(norm_path),
            "norm_meta": norm_meta,
        }
        trained_models[cname] = (model.cpu().eval(), norm_mean, norm_std)

        # Full s1a70_test numerical & dictionary utilization audit
        d_audit = evaluate_residue_corpus_numerical(
            model=model.to(args.device),
            residues_f16=test_res_f16[:32768] if args.smoke_test else test_res_f16,
            input_mean=norm_mean,
            input_std=norm_std,
            device=args.device,
            batch_size=8192,
            class_labels=test_res_cls[:32768] if args.smoke_test else test_res_cls,
        )
        dict_audit_rows.append({"model": cname, "tokens_processed": args.token_budget, "s1a_fraction": s1a_frac, **d_audit})
        model.cpu()
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: Paired Behavioral Fidelity (benign_val_256 & s1a_val_256; full_seq & residue_only)
    # =========================================================================
    print("\n=== Phase 2: Paired Behavioral Fidelity Evaluation (full_sequence_patch & residue_only_patch) ===", flush=True)
    cohorts = build_non_reserved_validation_cohorts(seed=args.seed)
    if args.smoke_test:
        cohorts = {k: v.head(4).copy() for k, v in cohorts.items()}

    models_for_fid = {
        "trial_140_ood_benign": (t140_sae, t140_mean, t140_std),
        "id_mixed_s1a70_l6_32k_k32": (s2_sae, s2_mean, s2_std),
        **trained_models,
    }
    fid_summary, fid_per_prot, fid_invariants = evaluate_models_behavioral_fidelity(
        models_spec=models_for_fid,
        cohorts=cohorts,
        device=args.device,
        patch_modes=("full_sequence_patch", "residue_only_patch"),
        n_bootstraps=args.n_boot,
        seed=args.seed,
    )
    print("\n--- 268.4M Paired Behavioral Fidelity Preview (full_sequence_patch) ---", flush=True)
    print(
        fid_summary[fid_summary["patch_mode"] == "full_sequence_patch"][
            ["model", "cohort", "relative_delta_nll_pct_mean", "kl_mean", "top1_agreement_mean", "val_dictionary_utilization"]
        ].to_string(index=False),
        flush=True,
    )

    # =========================================================================
    # PHASE 3: Check Prespecified 536M-Token Adaptive Extension Trigger
    # =========================================================================
    cand_benign_nll = {}
    for cname, _ in candidate_specs:
        r = fid_summary[
            (fid_summary["model"] == cname)
            & (fid_summary["cohort"] == "benign_val_256")
            & (fid_summary["patch_mode"] == "full_sequence_patch")
        ].iloc[0]
        cand_benign_nll[cname] = float(r["relative_delta_nll_pct_mean"])
    leader_268 = min(cand_benign_nll, key=cand_benign_nll.get)
    leader_nll = cand_benign_nll[leader_268]
    leader_traj = pd.concat(traj_frames, ignore_index=True)
    lt_sub = leader_traj[leader_traj["model"] == leader_268].sort_values("tokens_processed")
    ev_rising = bool(len(lt_sub) >= 2 and float(lt_sub["test_sub_explained_variance"].iloc[-1]) > float(lt_sub["test_sub_explained_variance"].iloc[-2]))
    util_rising = bool(len(lt_sub) >= 2 and float(lt_sub["test_sub_utilization"].iloc[-1]) > float(lt_sub["test_sub_utilization"].iloc[-2]))

    ext_triggered = (not args.smoke_test) and (5.0 <= leader_nll <= 5.5) and (ev_rising or util_rising)
    ext_decision = {
        "leader_at_268m": leader_268,
        "leader_benign_fullseq_delta_nll_pct": round(leader_nll, 4),
        "candidate_benign_fullseq_delta_nll_pct": {k: round(v, 4) for k, v in cand_benign_nll.items()},
        "ev_rising_201m_to_268m": ev_rising,
        "util_rising_201m_to_268m": util_rising,
        "extension_536m_triggered": ext_triggered,
        "trigger_rule": "5.0 <= benign_fullseq_delta_nll_pct <= 5.5 AND (ev_rising OR util_rising)",
    }
    print(f"\n=== 536M Extension Gate Decision: {json.dumps(ext_decision)} ===", flush=True)

    eval_leader_name = leader_268
    if ext_triggered:
        s1a_frac_ext = 0.05 if "s1a05" in leader_268 else 0.10
        ext_name = f"{leader_268}_536m"
        cdir = args.local_out_dir / f"{leader_268}_seed{args.seed}"
        resume_ckpt = cdir / f"milestone_{args.token_budget}.pt"
        _, norm_mean, norm_std = trained_models[leader_268]
        cfg_ext = {
            **TRIAL140_MATCHED_CONFIG,
            "seed": args.seed,
            "data_seed": args.seed,
            "token_processing_policy": "full_sequence_[0..L+3]",
            "s1a_fraction": s1a_frac_ext,
            "benign_fraction": 1.0 - s1a_frac_ext,
            "k_aux": args.k_aux,
            "alpha_aux": args.alpha_aux,
            "dead_token_threshold": args.dead_token_threshold,
            "training_objective": "reconstruction_plus_auxk",
        }
        print(f"=== Triggered 536M Extension for {leader_268} -> {ext_name} ===", flush=True)
        model_ext, traj_ext, tsum_ext = train_full_sequence_auxk_mixture_sae(
            benign_f16=benign_f16,
            s1a_f16=s1a_f16,
            test_residues_f16=test_res_f16,
            input_mean=norm_mean,
            input_std=norm_std,
            output_dir=cdir,
            config=cfg_ext,
            s1a_fraction=s1a_frac_ext,
            token_budget=args.ext_token_budget,
            milestone_tokens=(335_544_320, 402_653_184, 469_762_048, args.ext_token_budget),
            checkpoint_milestones=(402_653_184, args.ext_token_budget),
            device=args.device,
            resume_from=resume_ckpt,
        )
        traj_ext.insert(0, "model", ext_name)
        traj_frames.append(traj_ext)
        train_summaries[ext_name] = tsum_ext
        ext_ckpt_path = cdir / f"milestone_{args.ext_token_budget}.pt"
        ckpt_provenance[ext_name] = {
            "checkpoint_path": str(ext_ckpt_path),
            "checkpoint_sha256": sha256_file(ext_ckpt_path),
            "norm_path": ckpt_provenance[leader_268]["norm_path"],
            "norm_sha256": ckpt_provenance[leader_268]["norm_sha256"],
        }
        trained_models[ext_name] = (model_ext.cpu().eval(), norm_mean, norm_std)
        d_ext = evaluate_residue_corpus_numerical(
            model=model_ext.to(args.device),
            residues_f16=test_res_f16,
            input_mean=norm_mean,
            input_std=norm_std,
            device=args.device,
            batch_size=8192,
            class_labels=test_res_cls,
        )
        dict_audit_rows.append({"model": ext_name, "tokens_processed": args.ext_token_budget, "s1a_fraction": s1a_frac_ext, **d_ext})
        model_ext.cpu()
        torch.cuda.empty_cache()

        # Re-evaluate paired fidelity including 536M model against Trial 140
        fid_ext, fid_ext_pp, fid_ext_inv = evaluate_models_behavioral_fidelity(
            models_spec={"trial_140_ood_benign": (t140_sae, t140_mean, t140_std), ext_name: trained_models[ext_name]},
            cohorts=cohorts,
            device=args.device,
            patch_modes=("full_sequence_patch", "residue_only_patch"),
            n_bootstraps=args.n_boot,
            seed=args.seed,
        )
        fid_summary = pd.concat([fid_summary, fid_ext[fid_ext["model"] == ext_name]], ignore_index=True)
        fid_per_prot = pd.concat([fid_per_prot, fid_ext_pp[fid_ext_pp["model"] == ext_name]], ignore_index=True)
        eval_leader_name = ext_name

    # Attach s1a70_test held-out utilization & dead fraction onto screen_fidelity_comparison.csv
    dict_df = pd.DataFrame(dict_audit_rows)
    # Include Stage 2 canonical s1a70_test audit rows for Trial 140 and Stage 2 ID SAE
    s2_dict = pd.read_csv(args.stage3_summary_dir / "stage2_dictionary_and_normalization_comparison.csv")
    ref_test_util = {}
    for _, r in s2_dict.iterrows():
        if "model" in s2_dict.columns and "utilization" in s2_dict.columns:
            ref_test_util[str(r["model"])] = (float(r["utilization"]), float(r["dead_fraction"]), float(r["explained_variance"]))
    for _, r in dict_df.iterrows():
        ref_test_util[str(r["model"])] = (float(r["utilization"]), float(r["dead_fraction"]), float(r["explained_variance"]))

    fid_summary["test_s1a70_utilization"] = fid_summary["model"].map(lambda m: ref_test_util.get(m, (np.nan, np.nan, np.nan))[0])
    fid_summary["test_s1a70_dead_fraction"] = fid_summary["model"].map(lambda m: ref_test_util.get(m, (np.nan, np.nan, np.nan))[1])
    fid_summary["test_s1a70_explained_variance"] = fid_summary["model"].map(lambda m: ref_test_util.get(m, (np.nan, np.nan, np.nan))[2])

    # Save fidelity, trajectory & dictionary summaries immediately
    fid_summary.to_csv(args.summary_dir / "screen_fidelity_comparison.csv", index=False)
    pd.concat(traj_frames, ignore_index=True).to_csv(args.summary_dir / "screen_training_trajectory.csv", index=False)
    dict_df.to_csv(args.summary_dir / "screen_dictionary_audit.csv", index=False)
    fid_per_prot.to_csv(args.local_out_dir / "per_protein_fidelity_metrics.csv", index=False)

    # =========================================================================
    # PHASE 4: Core Interpretability Retention Benchmark
    # =========================================================================
    if args.smoke_test:
        print("=== Smoke test COMPLETE (skipping full 8,132-seq interpretability benchmark) ===", flush=True)
        return

    print("\n=== Phase 4: Core Interpretability Retention Benchmark (1-AA His/Ser, k=8 S1-Pocket, <1% BG Specificity) ===", flush=True)
    interp_df, biochem_df, interp_meta = _evaluate_candidate_interpretability(
        candidates=trained_models,
        t140_sae=t140_sae,
        t140_mean=t140_mean,
        t140_std=t140_std,
        local_stage1_dir=args.stage1_local_dir,
        stage3_summary_dir=args.stage3_summary_dir,
        device=args.device,
        n_boot=args.n_boot,
        seed=args.seed,
        leader_name=eval_leader_name,
    )
    interp_df.to_csv(args.summary_dir / "screen_interpretability_comparison.csv", index=False)
    biochem_df.to_csv(args.summary_dir / "screen_s1_pocket_biochemical_inspection.csv", index=False)

    protected_post = verify_all_protected_artifacts_untouched()
    total_wall = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    # Evaluate Exit Gate for each candidate
    exit_gate_eval = {}
    for cname in trained_models:
        b_row = fid_summary[(fid_summary["model"] == cname) & (fid_summary["cohort"] == "benign_val_256") & (fid_summary["patch_mode"] == "full_sequence_patch")].iloc[0]
        s_row = fid_summary[(fid_summary["model"] == cname) & (fid_summary["cohort"] == "s1a_val_256") & (fid_summary["patch_mode"] == "full_sequence_patch")].iloc[0]
        his_v = float(interp_df[(interp_df["model"] == cname) & (interp_df["task"] == "act_site_his_exact")]["primary_value"].iloc[0])
        ser_v = float(interp_df[(interp_df["model"] == cname) & (interp_df["task"] == "act_site_ser_exact")]["primary_value"].iloc[0])
        tc_max = float(interp_df[(interp_df["model"] == cname) & (interp_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (interp_df["pooling_or_regime"] == "max_k8")]["primary_value"].iloc[0])
        tc_mean = float(interp_df[(interp_df["model"] == cname) & (interp_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (interp_df["pooling_or_regime"] == "mean_k8")]["primary_value"].iloc[0])
        tc_best = max(tc_max, tc_mean)
        t_util = float(b_row["test_s1a70_utilization"])
        exit_gate_eval[cname] = {
            "benign_fullseq_delta_nll_pct": round(float(b_row["relative_delta_nll_pct_mean"]), 4),
            "benign_fullseq_kl": round(float(b_row["kl_mean"]), 5),
            "pass_benign_nll_lt5": bool(float(b_row["relative_delta_nll_pct_mean"]) < 5.0),
            "s1a_fullseq_delta_nll_pct": round(float(s_row["relative_delta_nll_pct_mean"]), 4),
            "s1a_fullseq_kl": round(float(s_row["kl_mean"]), 5),
            "pass_s1a_nll_lt2_kl_le005": bool(float(s_row["relative_delta_nll_pct_mean"]) < 2.0 and float(s_row["kl_mean"]) <= 0.05),
            "test_s1a70_utilization": round(t_util, 4),
            "pass_util_ge90": bool(t_util >= 0.90),
            "his_1aa_cw_auprc": round(his_v, 4),
            "ser_1aa_cw_auprc": round(ser_v, 4),
            "pass_his_ge090_ser_ge080": bool(his_v >= 0.90 and ser_v >= 0.80),
            "s1_pocket_k8_best_cw_auroc": round(tc_best, 4),
            "pass_s1_pocket_k8_ge078": bool(tc_best >= 0.78),
        }
        exit_gate_eval[cname]["all_exit_gates_passed"] = all(
            v for k, v in exit_gate_eval[cname].items() if k.startswith("pass_")
        )

    manifest = {
        "experiment": "path_b_milestone2a_production_retraining_screen",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "working_tree_clean": _cmd_out(["git", "status", "--porcelain"]) == "",
        "seed": args.seed,
        "token_budget_initial": args.token_budget,
        "auxk_config": {
            "k_aux": args.k_aux,
            "alpha_aux": args.alpha_aux,
            "dead_token_threshold": args.dead_token_threshold,
            "implemented_outside_frozen_screening_sae": True,
        },
        "training_pools_meta": pool_meta,
        "test_meta": test_meta,
        "training_summaries": train_summaries,
        "checkpoint_provenance": ckpt_provenance,
        "extension_536m_decision": ext_decision,
        "exit_gate_evaluation": exit_gate_eval,
        "scientific_invariants": fid_invariants,
        "anti_leakage": disjoint,
        "protected_artifacts_pre": protected_pre,
        "protected_artifacts_post": protected_post,
        "reserved_368_confirmation_untouched": True,
        "interp_meta": interp_meta,
        "gpu_verification": gpu_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "cli_invocation": " ".join(sys.argv),
        "total_wall_seconds": total_wall,
        "peak_rss_mb": peak_rss_mb,
        "outputs": {
            "summary_dir": str(args.summary_dir),
            "files": [
                "screen_fidelity_comparison.csv",
                "screen_training_trajectory.csv",
                "screen_dictionary_audit.csv",
                "screen_interpretability_comparison.csv",
                "screen_s1_pocket_biochemical_inspection.csv",
                "experiment_manifest_m2a.json",
            ],
        },
    }
    (args.summary_dir / "experiment_manifest_m2a.json").write_text(json.dumps(manifest, indent=2))
    print("\n=== Exit Gate Summary ===", flush=True)
    print(json.dumps(exit_gate_eval, indent=2), flush=True)
    print(f"=== Milestone 2A COMPLETE in {total_wall}s (peak RSS {peak_rss_mb} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
