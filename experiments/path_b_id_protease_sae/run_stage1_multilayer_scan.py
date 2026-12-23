"""Execute Path B Stage 1: Mixed Memmap Audit & Multi-Layer ProGen-3 112M Probe Scan.

1A. Audits existing mixed S1A/background memory-mapped activation splits (train/val/test)
    and verifies zero cluster/sequence overlap with the 368-protein reserved confirmation cohort
    without opening reserved outcome-bearing files.
1B. Runs a single-pass all-layer (tuple indices 0..10) frozen ProGen-3 112M scan on verified
    idle GPU, evaluating BOTH L2-regularized linear probes and best single native neurons via
    5-fold cluster-stratified CV on:
      - Within-S1A Trypsin vs Chymotrypsin (EC 3.4.21.4 vs 3.4.21.1)
      - Within-S1A Basic vs Hydrophobic S1 (EC 3.4.21.4/35 vs 3.4.21.1/36)
      - Exact 1-AA Catalytic His & Ser localization (UniProtKB ft_act_site)
      - Hard-negative S1A vs S8 subtilisins (IPR000209)
      - Curation-matched S1A vs TrEMBL+SwissProt background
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
)
from analysis.interpretability.path_b_multilayer_probing import (
    _kish_effective_clusters,
    audit_mixed_memmap_dataset,
    cluster_cv_l2_linear_probe,
    evaluate_token_layer_probes_gpu,
    extract_all_progen3_layers_gpu,
)
from analysis.interpretability.stage2_interpretability import build_s1a_residue_masks
from experiments.incremental_interpretability.run_stage1_curation_and_baselines import (
    _verify_gpu_before_extraction,
)


def _git_info() -> tuple[str, bool]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    clean = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() == ""
    return head, clean


def run_path_b_stage1(
    summary_dir: Path = Path("results/summaries/path_b_id_protease_sae"),
    stage1_ext_dir: Path = Path("results/20261222/trial_140_incremental_value/external_data"),
    elig_val_csv: Path = Path("results/20261222/trial_140_feature_discovery/sequence_feature_statistics/eligible_sequences.csv"),
    device: str = "cuda:0",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1A: MIXED MEMMAP DATASET AUDIT & ANTI-LEAKAGE CHECK
    # =========================================================================
    print("[Path B 1A] Auditing existing mixed S1A/background memmap dataset...", flush=True)
    memmap_audit = audit_mixed_memmap_dataset(stage1_ext_dir=stage1_ext_dir)
    (summary_dir / "mixed_memmap_audit.json").write_text(json.dumps(memmap_audit, indent=2), encoding="utf-8")
    print(
        f"  Memmap layer={memmap_audit['memmap_layer_index']} | "
        f"train={memmap_audit['splits']['train']['n_sequences']} seqs ({memmap_audit['splits']['train']['n_residue_tokens']:,} res tok, "
        f"{100*memmap_audit['splits']['train']['s1a_seq_fraction']:.1f}% S1A) | "
        f"train_vs_val_overlap_zero={memmap_audit['anti_leakage']['s1a70_train_vs_s1a70_val']['zero_overlap_with_reserved_368_guaranteed']} | "
        f"test_vs_val_overlap_zero={memmap_audit['anti_leakage']['s1a70_test_vs_s1a70_val']['zero_overlap_with_reserved_368_guaranteed']}",
        flush=True,
    )

    # =========================================================================
    # 1B: MULTI-LAYER PROGEN-3 112M PROBE & SINGLE-NEURON SCAN
    # =========================================================================
    gpu_info = _verify_gpu_before_extraction(device)
    cm_df = pd.read_csv(stage1_ext_dir / "curation_matched_cohort.csv")
    hn_df = pd.read_csv(stage1_ext_dir / "hard_negative_s8_cohort.csv")
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().reset_index(drop=True)
    elig_val_df = pd.read_csv(elig_val_csv)

    # Build authoritative residue masks & EC labels for S1A (from Stage 2 vetted UniProt TSV)
    uniprot_s1a_tsv = stage1_ext_dir / "uniprot_s1a_active_site_ec_merops.tsv"
    res_bundle = build_s1a_residue_masks(s1a_df, uniprot_s1a_tsv)
    has_any_act = res_bundle["targets"]["act_site_his_exact"]["seq_mask"] | res_bundle["targets"]["act_site_ser_exact"]["seq_mask"]
    act_site_acc_set = set(s1a_df.loc[has_any_act, "accession"].astype(str).tolist())

    # Unique sequences across curation_matched U hard_negative_s8 (all non-reserved!)
    comb_meta = (
        pd.concat([cm_df[["accession", "sequence"]], hn_df[["accession", "sequence"]]], ignore_index=True)
        .drop_duplicates(subset=["accession"])
        .sort_values("accession")
        .reset_index(drop=True)
    )
    uniq_accs = comb_meta["accession"].astype(str).tolist()
    uniq_seqs = comb_meta["sequence"].astype(str).tolist()
    acc_to_idx = {a: i for i, a in enumerate(uniq_accs)}

    print(
        f"[Path B 1B] Running single-pass all-layer ProGen-3 112M extraction for {len(uniq_accs)} sequences "
        f"({len(act_site_acc_set)} verified ACT_SITE S1A seqs) on {device}...",
        flush=True,
    )
    ext = extract_all_progen3_layers_gpu(
        uniq_accs=uniq_accs,
        uniq_seqs=uniq_seqs,
        act_site_acc_set=act_site_acc_set,
        val_elig_check_df=elig_val_df,
        device=device,
    )
    n_layers = int(ext["n_layers"])
    print(
        f"  Extracted all {n_layers} layers (0..{n_layers-1}) in {ext['extraction_wall_seconds']}s | "
        f"live_vs_cached layer-6 max_rel_l2={ext['live_vs_cached_max_rel_l2']:.6f}, min_cos={ext['live_vs_cached_min_cosine']:.6f}",
        flush=True,
    )

    # Align act-site residue masks directly to ext["act_site_accs"] order!
    s1a_act_df = s1a_df.set_index("accession").loc[ext["act_site_accs"]].reset_index()
    act_res_bundle = build_s1a_residue_masks(s1a_act_df, uniprot_s1a_tsv)
    act_clusters = s1a_act_df["cluster_id"].to_numpy()
    act_lengths = act_res_bundle["lengths"]
    act_tok_seq_idx = act_res_bundle["tok_seq_idx"]

    # Build sequence-level task definitions
    ec_arr = res_bundle["ec_labels"]
    is_tryp = np.array(["3.4.21.4" in e.split("; ") for e in ec_arr], dtype=bool)
    is_chym = np.array(["3.4.21.1" in e.split("; ") for e in ec_arr], dtype=bool)
    mask_tc = is_tryp ^ is_chym

    is_tk = np.array([any(c in e.split("; ") for c in ("3.4.21.4", "3.4.21.35")) for e in ec_arr], dtype=bool)
    is_ce = np.array([any(c in e.split("; ") for c in ("3.4.21.1", "3.4.21.36")) for e in ec_arr], dtype=bool)
    mask_tkce = is_tk ^ is_ce

    s1a_gidx = np.array([acc_to_idx[str(a)] for a in s1a_df["accession"]], dtype=np.int64)
    s1a_clu = s1a_df["cluster_id"].to_numpy()

    seq_tasks = [
        (
            "within_s1a_ec_trypsin_vs_chymotrypsin",
            "primary_s1_pocket",
            s1a_gidx[mask_tc],
            is_tryp[mask_tc].astype(np.int8),
            s1a_clu[mask_tc],
        ),
        (
            "within_s1a_ec_basic_vs_hydrophobic_s1",
            "primary_s1_pocket",
            s1a_gidx[mask_tkce],
            is_tk[mask_tkce].astype(np.int8),
            s1a_clu[mask_tkce],
        ),
        (
            "hard_negative_s8",
            "fold_separation",
            np.array([acc_to_idx[str(a)] for a in hn_df["accession"]], dtype=np.int64),
            hn_df["class_label"].to_numpy(dtype=np.int8),
            hn_df["cluster_id"].to_numpy(),
        ),
        (
            "curation_matched",
            "fold_separation",
            np.array([acc_to_idx[str(a)] for a in cm_df["accession"]], dtype=np.int64),
            cm_df["class_label"].to_numpy(dtype=np.int8),
            cm_df["cluster_id"].to_numpy(),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for layer_idx in range(n_layers):
        t_l = time.perf_counter()
        # 1) Sequence-level tasks (mean & max pooling; L2 linear probe & best single neuron)
        for task_name, task_group, g_idx, y_sub, clu_sub in seq_tasks:
            cw_sub = _sequence_and_cluster_weights(clu_sub)
            seq_ns = float(y_sub.mean())
            cw_ns = float(cw_sub[y_sub == 1].sum() / cw_sub.sum())
            n_pos = int(y_sub.sum())
            n_clu = int(len(np.unique(clu_sub)))
            n_pos_clu = int(len(np.unique(clu_sub[y_sub == 1])))
            kish_pos = round(_kish_effective_clusters(clu_sub[y_sub == 1]), 2)

            for pooling, mat_dict in [("mean", ext["seq_mean"]), ("max", ext["seq_max"])]:
                X_sub = mat_dict[layer_idx][g_idx]
                cv_probe = cluster_cv_l2_linear_probe(X_sub, y_sub, clu_sub, n_folds=5, seed=seed)
                cv_single = cluster_cv_single_best_equalized(X_sub, y_sub, clu_sub, n_folds=5, seed=seed, signed_directions=True)

                bm_probe = _paired_cluster_bootstrap_weighted(
                    y_sub, cv_probe["oof_scores"], cv_single["oof_scores"], clu_sub, n_boot=n_boot, seed=seed
                )
                bm_single = _paired_cluster_bootstrap_weighted(
                    y_sub, cv_single["oof_scores"], cv_single["oof_scores"], clu_sub, n_boot=n_boot, seed=seed
                )

                for method_name, cv_obj, bm in [
                    ("l2_linear_probe", cv_probe, bm_probe),
                    ("single_native_neuron", cv_single, bm_single),
                ]:
                    rows.append(
                        {
                            "layer_index": layer_idx,
                            "layer_label": "Embedding (L0)" if layer_idx == 0 else f"Layer {layer_idx}",
                            "task": task_name,
                            "task_group": task_group,
                            "granularity": "sequence",
                            "pooling": pooling,
                            "method": method_name,
                            "n_sequences": int(len(y_sub)),
                            "n_positive_sequences": n_pos,
                            "n_clusters": n_clu,
                            "n_positive_clusters": n_pos_clu,
                            "kish_pos_effective_clusters": kish_pos,
                            "n_tokens": np.nan,
                            "n_positive_tokens": np.nan,
                            "seq_or_tok_noskill_auprc": round(seq_ns, 6),
                            "cw_noskill_auprc": round(cw_ns, 6),
                            "seq_or_tok_oof_auroc": round(float(bm["seq_oof_auroc"]), 6),
                            "seq_or_tok_oof_auroc_ci_low": round(float(bm["seq_oof_auroc_ci_low"]), 6),
                            "seq_or_tok_oof_auroc_ci_high": round(float(bm["seq_oof_auroc_ci_high"]), 6),
                            "cw_oof_auroc": round(float(bm["cw_oof_auroc"]), 6),
                            "cw_oof_auroc_ci_low": round(float(bm["cw_oof_auroc_ci_low"]), 6),
                            "cw_oof_auroc_ci_high": round(float(bm["cw_oof_auroc_ci_high"]), 6),
                            "seq_or_tok_oof_auprc": round(float(bm["seq_oof_auprc"]), 6),
                            "seq_or_tok_oof_auprc_ci_low": round(float(bm["seq_oof_auprc_ci_low"]), 6),
                            "seq_or_tok_oof_auprc_ci_high": round(float(bm["seq_oof_auprc_ci_high"]), 6),
                            "cw_oof_auprc": round(float(bm["cw_oof_auprc"]), 6),
                            "cw_oof_auprc_ci_low": round(float(bm["cw_oof_auprc_ci_low"]), 6),
                            "cw_oof_auprc_ci_high": round(float(bm["cw_oof_auprc_ci_high"]), 6),
                            "cw_delta_auroc_probe_minus_single": round(float(bm["cw_delta_auroc_vs_ref"]), 6),
                            "cw_delta_auroc_ci_low": round(float(bm["cw_delta_auroc_ci_low"]), 6),
                            "cw_delta_auroc_ci_high": round(float(bm["cw_delta_auroc_ci_high"]), 6),
                            "cw_delta_auprc_probe_minus_single": round(float(bm["cw_delta_auprc_vs_ref"]), 6),
                            "cw_delta_auprc_ci_low": round(float(bm["cw_delta_auprc_ci_low"]), 6),
                            "cw_delta_auprc_ci_high": round(float(bm["cw_delta_auprc_ci_high"]), 6),
                            "seq_or_tok_opt_f1": np.nan,
                            "cw_opt_f1": np.nan,
                            "n_unique_cv_dirs": int(cv_obj.get("n_unique_selected_dirs", ext["d_in"])),
                        }
                    )

        # 2) Token-level exact 1-AA catalytic localization (His & Ser)
        for tname in ["act_site_his_exact", "act_site_ser_exact"]:
            tinfo = act_res_bundle["targets"][tname]
            tok_res = evaluate_token_layer_probes_gpu(
                X_tok_f16=ext["tok_act_site"][layer_idx],
                y_tok=tinfo["y_tok"],
                tok_seq_idx=act_tok_seq_idx,
                seq_clusters=act_clusters,
                seq_lengths=act_lengths,
                eval_seq_mask=tinfo["seq_mask"],
                device=device,
                n_folds=5,
                n_boot=n_boot,
                seed=seed,
            )
            for method_name, d_m in tok_res.items():
                rows.append(
                    {
                        "layer_index": layer_idx,
                        "layer_label": "Embedding (L0)" if layer_idx == 0 else f"Layer {layer_idx}",
                        "task": tname,
                        "task_group": "catalytic_1aa_localization",
                        "granularity": "token",
                        "pooling": "token",
                        "method": method_name,
                        "n_sequences": d_m["n_sequences"],
                        "n_positive_sequences": d_m["n_sequences"],
                        "n_clusters": d_m["n_clusters"],
                        "n_positive_clusters": d_m["n_positive_clusters"],
                        "kish_pos_effective_clusters": d_m["kish_pos_effective_clusters"],
                        "n_tokens": d_m["n_tokens"],
                        "n_positive_tokens": d_m["n_positive_tokens"],
                        "seq_or_tok_noskill_auprc": d_m["seq_or_tok_noskill_auprc"],
                        "cw_noskill_auprc": d_m["cw_noskill_auprc"],
                        "seq_or_tok_oof_auroc": np.nan,
                        "seq_or_tok_oof_auroc_ci_low": np.nan,
                        "seq_or_tok_oof_auroc_ci_high": np.nan,
                        "cw_oof_auroc": np.nan,
                        "cw_oof_auroc_ci_low": np.nan,
                        "cw_oof_auroc_ci_high": np.nan,
                        "seq_or_tok_oof_auprc": d_m["seq_or_tok_oof_auprc"],
                        "seq_or_tok_oof_auprc_ci_low": d_m["seq_or_tok_oof_auprc_ci_low"],
                        "seq_or_tok_oof_auprc_ci_high": d_m["seq_or_tok_oof_auprc_ci_high"],
                        "cw_oof_auprc": d_m["cw_oof_auprc"],
                        "cw_oof_auprc_ci_low": d_m["cw_oof_auprc_ci_low"],
                        "cw_oof_auprc_ci_high": d_m["cw_oof_auprc_ci_high"],
                        "cw_delta_auroc_probe_minus_single": np.nan,
                        "cw_delta_auroc_ci_low": np.nan,
                        "cw_delta_auroc_ci_high": np.nan,
                        "cw_delta_auprc_probe_minus_single": d_m["cw_delta_auprc_probe_minus_single"],
                        "cw_delta_auprc_ci_low": d_m["cw_delta_auprc_ci_low"],
                        "cw_delta_auprc_ci_high": d_m["cw_delta_auprc_ci_high"],
                        "seq_or_tok_opt_f1": d_m["seq_or_tok_opt_f1"],
                        "cw_opt_f1": d_m["cw_opt_f1"],
                        "n_unique_cv_dirs": d_m["n_unique_cv_dirs"],
                    }
                )
        # Compact layer progress log
        l_df = pd.DataFrame([r for r in rows if r["layer_index"] == layer_idx])
        tc_pr = float(l_df[(l_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (l_df["pooling"] == "mean") & (l_df["method"] == "l2_linear_probe")]["cw_oof_auroc"].iloc[0])
        bh_pr = float(l_df[(l_df["task"] == "within_s1a_ec_basic_vs_hydrophobic_s1") & (l_df["pooling"] == "mean") & (l_df["method"] == "l2_linear_probe")]["cw_oof_auroc"].iloc[0])
        his_pr = float(l_df[(l_df["task"] == "act_site_his_exact") & (l_df["method"] == "l2_linear_probe")]["cw_oof_auprc"].iloc[0])
        ser_pr = float(l_df[(l_df["task"] == "act_site_ser_exact") & (l_df["method"] == "l2_linear_probe")]["cw_oof_auprc"].iloc[0])
        s8_pr = float(l_df[(l_df["task"] == "hard_negative_s8") & (l_df["pooling"] == "mean") & (l_df["method"] == "l2_linear_probe")]["cw_oof_auroc"].iloc[0])
        print(
            f"  Layer {layer_idx:2d} done ({time.perf_counter()-t_l:.1f}s) | "
            f"Tryp/Chym CW-ROC={tc_pr:.3f}, Basic/Hyd CW-ROC={bh_pr:.3f}, "
            f"His1AA CW-PRC={his_pr:.3f}, Ser1AA CW-PRC={ser_pr:.3f}, S1A/S8 CW-ROC={s8_pr:.3f}",
            flush=True,
        )

    scan_df = pd.DataFrame(rows)
    scan_df.to_csv(summary_dir / "multilayer_probe_scan.csv", index=False)

    # Identify peak layer per key probe metric for objective decision table
    peak_summary: dict[str, Any] = {}
    for key, q_df, col in [
        ("trypsin_vs_chymotrypsin_probe_mean", scan_df[(scan_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (scan_df["pooling"] == "mean") & (scan_df["method"] == "l2_linear_probe")], "cw_oof_auroc"),
        ("basic_vs_hydrophobic_probe_mean", scan_df[(scan_df["task"] == "within_s1a_ec_basic_vs_hydrophobic_s1") & (scan_df["pooling"] == "mean") & (scan_df["method"] == "l2_linear_probe")], "cw_oof_auroc"),
        ("act_site_his_1aa_probe", scan_df[(scan_df["task"] == "act_site_his_exact") & (scan_df["method"] == "l2_linear_probe")], "cw_oof_auprc"),
        ("act_site_ser_1aa_probe", scan_df[(scan_df["task"] == "act_site_ser_exact") & (scan_df["method"] == "l2_linear_probe")], "cw_oof_auprc"),
        ("hard_negative_s8_probe_mean", scan_df[(scan_df["task"] == "hard_negative_s8") & (scan_df["pooling"] == "mean") & (scan_df["method"] == "l2_linear_probe")], "cw_oof_auroc"),
    ]:
        best_row = q_df.sort_values(col, ascending=False).iloc[0]
        l6_row = q_df[q_df["layer_index"] == 6].iloc[0]
        peak_summary[key] = {
            "best_layer": int(best_row["layer_index"]),
            "best_value": float(best_row[col]),
            "layer6_value": float(l6_row[col]),
            "gain_over_layer6": round(float(best_row[col] - l6_row[col]), 6),
        }

    git_head, working_clean = _git_info()
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    wall_secs = round(time.perf_counter() - t0, 2)

    manifest = {
        "experiment": "path_b_stage1_memmap_audit_and_multilayer_scan",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "working_tree_clean": working_clean,
        "model_name": "Profluent-Bio/progen3-112m",
        "backbone_revision": "006a4f9bde532c0813d7b7d52838b24f9f3adfb1",
        "backbone_fingerprint": ext["backbone_fingerprint"],
        "n_layers_scanned": n_layers,
        "hidden_size": ext["d_in"],
        "live_vs_cached_layer6_passed": ext["live_vs_cached_passed"],
        "live_vs_cached_layer6_max_rel_l2": ext["live_vs_cached_max_rel_l2"],
        "live_vs_cached_layer6_min_cosine": ext["live_vs_cached_min_cosine"],
        "seed": seed,
        "n_folds": 5,
        "n_bootstraps": n_boot,
        "peak_layer_summary": peak_summary,
        "gpu_verification": gpu_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "cli_invocation": "python -m experiments.path_b_id_protease_sae.run_stage1_multilayer_scan",
        "extraction_wall_seconds": ext["extraction_wall_seconds"],
        "total_wall_seconds": wall_secs,
        "peak_rss_mb": peak_rss_mb,
        "reserved_368_confirmation_untouched": True,
        "trial_140_frozen_untouched": True,
        "outputs": {
            "summary_dir": str(summary_dir),
            "files": [
                "mixed_memmap_audit.json",
                "multilayer_probe_scan.csv",
                "experiment_manifest_stage1.json",
            ],
        },
    }
    (summary_dir / "experiment_manifest_stage1.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Path B Stage 1 COMPLETE in {wall_secs}s (peak RSS {peak_rss_mb} MiB) -> {summary_dir}", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_path_b_stage1(summary_dir=args.summary_dir, device=args.device, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
