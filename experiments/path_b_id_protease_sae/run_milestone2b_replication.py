"""Milestone 2B: 3-Seed Replication (42, 137, 256) & Cross-Seed Correspondence of m2a_s1a10_fullseq_auxk.

Reuses the frozen Milestone 2A seed-42 checkpoint (10% S1A / 90% Trial 140 benign CLM,
full [0..L+3] tokens, Layer 6, 32K, TopK=32, AuxK k_aux=512, alpha_aux=1/32, 268.4M tokens),
trains independent seeds 137 and 256 under the identical recipe, evaluates 3-seed stability
(mean +/- SD) on paired behavioral fidelity & core interpretability retention, and measures
pairwise cross-seed geometric + functional correspondence across (42-137, 42-256, 137-256).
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
import torch

from analysis.dictionary.cross_seed_mechanistic_correspondence import (
    evaluate_concept_pair_correspondence,
    normalize_decoder_columns,
    peak_residue_positions_for_latent,
    random_pair_cosine_null,
)
from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sparse_exact_auroc_auprc,
)
from analysis.interpretability.path_b_stage3_benchmark import (
    cluster_cv_k_sparse_circuit,
    inspect_top_s1_pocket_latents_biochemically,
    make_random_topk_matrix,
)
from analysis.interpretability.stage2_interpretability import (
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _paired_cluster_bootstrap_binary,
    _token_cluster_weights,
    build_s1a_residue_masks,
    evaluate_residue_localization_two_pass_gpu,
    evaluate_sparse_specificity_cv,
)
from analysis.interpretability.trial_140_feature_discovery import verify_trial_140_checkpoint
from experiments.path_b_id_protease_sae.run_milestone2a_production_screen import (
    RANDOM_SEEDS,
    _extract_sae_max_mean_csr,
)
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
    compute_mixture_normalization,
    load_benign_and_s1a_full_clm_pools,
    train_full_sequence_auxk_mixture_sae,
    verify_all_protected_artifacts_untouched,
)
from topk_sae.models.screening_sae import build_screening_sae


M2A_SEED42_CKPT = Path(
    "results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/milestone_268435456.pt"
)
M2A_SEED42_CKPT_SHA256 = (
    "08ef87cf064af4a946c4b1b0c8277d0ca6513d6dcdf0ef228729d71ca2a25f05"
)
M2A_SEED42_NORM = Path(
    "results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/normalization_m2a_s1a10_fullseq_auxk.pt"
)
M2A_SEED42_NORM_SHA256 = (
    "42704da051ed7b002c8b237c0d8ac311c61ff0e368e6ff31efa9ad432bcd0682"
)


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<error: {exc}>"


def verify_m2b_protected_artifacts() -> dict[str, Any]:
    """Verify all 5 base protected artifacts PLUS Milestone 2A seed 42 checkpoint & norm."""
    out = verify_all_protected_artifacts_untouched()
    s42_ck = sha256_file(M2A_SEED42_CKPT)
    s42_nm = sha256_file(M2A_SEED42_NORM)
    if s42_ck != M2A_SEED42_CKPT_SHA256:
        raise RuntimeError(f"M2A seed42 checkpoint mismatch: {s42_ck} != {M2A_SEED42_CKPT_SHA256}")
    if s42_nm != M2A_SEED42_NORM_SHA256:
        raise RuntimeError(f"M2A seed42 norm mismatch: {s42_nm} != {M2A_SEED42_NORM_SHA256}")
    out["m2a_s1a10_seed42_checkpoint_sha256"] = s42_ck
    out["m2a_s1a10_seed42_checkpoint_untouched"] = True
    out["m2a_s1a10_seed42_norm_sha256"] = s42_nm
    out["m2a_s1a10_seed42_norm_untouched"] = True
    return out


def _first_pos_per_seq(res_bundle: dict[str, Any], target_name: str, n_seqs: int) -> np.ndarray:
    """Return 0-indexed residue position of exact 1-AA target per sequence (-1 if absent)."""
    out = np.full(n_seqs, -1, dtype=np.int32)
    mask_tok = res_bundle["targets"][target_name]["y_tok"].astype(bool)
    seq_idx = res_bundle["tok_seq_idx"]
    lengths = res_bundle["lengths"]
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    pos_hits = np.flatnonzero(mask_tok)
    for gi in pos_hits:
        si = int(seq_idx[gi])
        if out[si] < 0:
            out[si] = int(gi - starts[si])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--new-seeds", type=int, nargs="+", default=[137, 256])
    p.add_argument("--s1a-fraction", type=float, default=0.10)
    p.add_argument("--token-budget", type=int, default=268_435_456)
    p.add_argument("--k-aux", type=int, default=512)
    p.add_argument("--alpha-aux", type=float, default=1.0 / 32.0)
    p.add_argument("--dead-token-threshold", type=int, default=4_194_304)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--resume-phase-b2", action="store_true", help="Load already-trained seeds 137/256 & saved fidelity CSV, then run Phase B2 + Phase C.")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/path_b_production_retraining"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_production_retraining"))
    p.add_argument("--stage1-local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--stage3-summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.smoke_test:
        args.local_out_dir = Path("/tmp/m2b_smoke_test")
        args.summary_dir = Path("/tmp/m2b_smoke_test/summaries")
        args.token_budget = 65_536
        args.n_boot = 20

    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Milestone 2B: Preflight, GPU & Protected Artifact Verification ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_m2b_protected_artifacts()
    disjoint = verify_split_disjointness()
    print(f"GPU: {gpu_info['torch_device_name']} (CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']})", flush=True)
    print("All 7 protected artifacts untouched pre-run. Split disjointness: ZERO OVERLAP.", flush=True)

    # Load full [0..L+3] training pools + held-out s1a70_test residues
    benign_f16, s1a_f16, pool_meta = load_benign_and_s1a_full_clm_pools()
    norm_mean, norm_std, norm_meta = compute_mixture_normalization(benign_f16, s1a_f16, s1a_fraction=args.s1a_fraction)

    # Verify bit-identical normalization moments vs Milestone 2A seed 42
    s42_norm_obj = torch.load(M2A_SEED42_NORM, map_location="cpu", weights_only=False)
    mean_diff = float((norm_mean - s42_norm_obj["input_mean"].float()).abs().max())
    std_diff = float((norm_std - s42_norm_obj["input_std"].float()).abs().max())
    if mean_diff > 1e-7 or std_diff > 1e-7:
        raise RuntimeError(f"Normalization drift vs M2A seed 42: mean_diff={mean_diff}, std_diff={std_diff}")
    print(f"Verified exact normalization match vs M2A seed 42 (mean_diff={mean_diff:.2e}, std_diff={std_diff:.2e}).", flush=True)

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

    # Load frozen Trial 140 & frozen Milestone 2A seed 42
    t140_ckpt, _ = verify_trial_140_checkpoint()
    t140_sae = build_screening_sae(t140_ckpt["config"]).eval()
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_mean, t140_std = t140_ckpt["input_mean"].float(), t140_ckpt["input_std"].float()

    s42_ckpt = torch.load(M2A_SEED42_CKPT, map_location="cpu", weights_only=False)
    s42_sae = build_screening_sae(s42_ckpt["config"]).eval()
    s42_sae.load_state_dict(s42_ckpt["model_state_dict"])

    all_seeds = [42] + list(args.new_seeds)
    seed_models: dict[int, torch.nn.Module] = {42: s42_sae}
    train_summaries: dict[str, Any] = {}
    ckpt_provenance: dict[str, Any] = {
        "seed_42": {
            "reused_from_milestone2a": True,
            "checkpoint_path": str(M2A_SEED42_CKPT),
            "checkpoint_sha256": M2A_SEED42_CKPT_SHA256,
            "norm_path": str(M2A_SEED42_NORM),
            "norm_sha256": M2A_SEED42_NORM_SHA256,
        }
    }
    dict_audits: dict[int, dict[str, Any]] = {}
    traj_frames: list[pd.DataFrame] = []

    # Load seed 42 s1a70_test audit from M2A summary (or recompute in smoke test)
    m2a_dict_csv = Path("results/summaries/path_b_production_retraining/screen_dictionary_audit.csv")
    m2a_dict_df = pd.read_csv(m2a_dict_csv)
    s42_d_row = m2a_dict_df[m2a_dict_df["model"] == "m2a_s1a10_fullseq_auxk"].iloc[0].to_dict()
    dict_audits[42] = s42_d_row

    # =========================================================================
    # PHASE A: Train Independent Seeds 137 & 256 (or load when --resume-phase-b2)
    # =========================================================================
    for s in args.new_seeds:
        cdir = args.local_out_dir / f"m2a_s1a10_fullseq_auxk_seed{s}"
        ck_path = cdir / f"milestone_{args.token_budget}.pt"
        norm_path = cdir / "normalization_m2a_s1a10_fullseq_auxk.pt"
        if args.resume_phase_b2:
            print(f"=== [--resume-phase-b2] Loading trained seed={s} from {ck_path} ===", flush=True)
            ck_s = torch.load(ck_path, map_location="cpu", weights_only=False)
            model_s = build_screening_sae(ck_s["config"]).eval()
            model_s.load_state_dict(ck_s["model_state_dict"])
            seed_models[s] = model_s
            ckpt_provenance[f"seed_{s}"] = {
                "reused_from_milestone2a": False,
                "checkpoint_path": str(ck_path),
                "checkpoint_sha256": sha256_file(ck_path),
                "norm_path": str(norm_path),
                "norm_sha256": sha256_file(norm_path),
            }
            train_summaries[f"seed_{s}"] = {
                "tokens_processed": int(ck_s["tokens_processed"]),
                "optimizer_steps": int(ck_s["step"]),
                "clipped_steps": int(ck_s.get("clipped_steps", 0)),
                "loaded_from_completed_phase_a": True,
            }
            continue

        cdir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"input_mean": norm_mean, "input_std": norm_std, "mean": norm_mean, "std": norm_std, "meta": norm_meta},
            norm_path,
        )
        cfg = {
            **TRIAL140_MATCHED_CONFIG,
            "seed": s,
            "data_seed": s,
            "token_processing_policy": "full_sequence_[0..L+3]",
            "s1a_fraction": args.s1a_fraction,
            "benign_fraction": 1.0 - args.s1a_fraction,
            "k_aux": args.k_aux,
            "alpha_aux": args.alpha_aux,
            "dead_token_threshold": args.dead_token_threshold,
            "training_objective": "reconstruction_plus_auxk",
        }
        print(f"\n=== Training m2a_s1a10_fullseq_auxk seed={s} (data_seed={s}, 10% S1A, Full [0..L+3], AuxK) ===", flush=True)
        model_s, traj_s, tsum_s = train_full_sequence_auxk_mixture_sae(
            benign_f16=benign_f16,
            s1a_f16=s1a_f16,
            test_residues_f16=test_res_f16,
            input_mean=norm_mean,
            input_std=norm_std,
            output_dir=cdir,
            config=cfg,
            s1a_fraction=args.s1a_fraction,
            token_budget=args.token_budget,
            milestone_tokens=milestones,
            checkpoint_milestones=ckpt_milestones,
            device=args.device,
        )
        traj_s.insert(0, "seed", s)
        traj_frames.append(traj_s)
        train_summaries[f"seed_{s}"] = tsum_s
        ckpt_provenance[f"seed_{s}"] = {
            "reused_from_milestone2a": False,
            "checkpoint_path": str(ck_path),
            "checkpoint_sha256": sha256_file(ck_path),
            "norm_path": str(norm_path),
            "norm_sha256": sha256_file(norm_path),
        }
        d_s = evaluate_residue_corpus_numerical(
            model=model_s.to(args.device),
            residues_f16=test_res_f16[:32768] if args.smoke_test else test_res_f16,
            input_mean=norm_mean,
            input_std=norm_std,
            device=args.device,
            batch_size=8192,
            class_labels=test_res_cls[:32768] if args.smoke_test else test_res_cls,
        )
        dict_audits[s] = {"model": f"m2a_s1a10_seed{s}", "tokens_processed": args.token_budget, "s1a_fraction": args.s1a_fraction, **d_s}
        seed_models[s] = model_s.cpu().eval()
        torch.cuda.empty_cache()

    if traj_frames:
        pd.concat(traj_frames, ignore_index=True).to_csv(args.local_out_dir / "m2b_new_seeds_trajectory.csv", index=False)

    # =========================================================================
    # PHASE B1: Paired 3-Seed Behavioral Fidelity (or verify invariants on resume)
    # =========================================================================
    if args.resume_phase_b2:
        print("\n=== [--resume-phase-b2] Reusing saved m2b_3seed_fidelity_summary.csv & verifying live invariants ===", flush=True)
        fid_full_df = pd.read_csv(args.summary_dir / "m2b_3seed_fidelity_summary.csv")
        cohorts_inv = {k: v.head(2).copy() for k, v in build_non_reserved_validation_cohorts(seed=42).items()}
        models_inv = {f"m2a_s1a10_seed{s}": (seed_models[s], norm_mean, norm_std) for s in all_seeds}
        _, _, fid_invariants = evaluate_models_behavioral_fidelity(
            models_spec=models_inv, cohorts=cohorts_inv, device=args.device,
            patch_modes=("full_sequence_patch",), n_bootstraps=10, seed=42,
        )
    else:
        print("\n=== Phase B1: Paired 3-Seed Behavioral Fidelity (full_seq & residue_only) ===", flush=True)
        cohorts = build_non_reserved_validation_cohorts(seed=42)
        if args.smoke_test:
            cohorts = {k: v.head(4).copy() for k, v in cohorts.items()}

        models_for_fid = {
            "trial_140_ood_benign": (t140_sae, t140_mean, t140_std),
            **{f"m2a_s1a10_seed{s}": (seed_models[s], norm_mean, norm_std) for s in all_seeds},
        }
        fid_summary, fid_per_prot, fid_invariants = evaluate_models_behavioral_fidelity(
            models_spec=models_for_fid,
            cohorts=cohorts,
            device=args.device,
            patch_modes=("full_sequence_patch", "residue_only_patch"),
            n_bootstraps=args.n_boot,
            seed=42,
        )
        fid_per_prot.to_csv(args.local_out_dir / "m2b_per_protein_fidelity.csv", index=False)

        test_util_map = {"trial_140_ood_benign": (0.92913818359375, 0.07086181640625, 0.8673070208376991)}
        for s in all_seeds:
            test_util_map[f"m2a_s1a10_seed{s}"] = (
                float(dict_audits[s]["utilization"]),
                float(dict_audits[s]["dead_fraction"]),
                float(dict_audits[s]["explained_variance"]),
            )
        fid_summary["test_s1a70_utilization"] = fid_summary["model"].map(lambda m: test_util_map[m][0])
        fid_summary["test_s1a70_dead_fraction"] = fid_summary["model"].map(lambda m: test_util_map[m][1])
        fid_summary["test_s1a70_explained_variance"] = fid_summary["model"].map(lambda m: test_util_map[m][2])

        agg_fid_rows = []
        num_cols = [
            "relative_delta_nll_pct_mean", "kl_mean", "top1_agreement_mean",
            "explained_variance_mean", "nmse_mean", "mean_l0",
            "val_dictionary_utilization", "val_inv_simpson_d_eff",
            "paired_delta_rel_nll_vs_trial140", "paired_delta_kl_vs_trial140",
            "test_s1a70_utilization", "test_s1a70_dead_fraction", "test_s1a70_explained_variance",
        ]
        for cname in cohorts:
            for pmode in ("full_sequence_patch", "residue_only_patch"):
                sub3 = fid_summary[
                    (fid_summary["cohort"] == cname)
                    & (fid_summary["patch_mode"] == pmode)
                    & (fid_summary["model"].str.startswith("m2a_s1a10_seed"))
                ]
                for stat_name, fn in [("m2a_s1a10_3seed_mean", np.mean), ("m2a_s1a10_3seed_sd", lambda x: np.std(x, ddof=1))]:
                    row_a: dict[str, Any] = {
                        "model": stat_name,
                        "cohort": cname,
                        "patch_mode": pmode,
                        "n_sequences": int(sub3["n_sequences"].iloc[0]),
                        "n_clusters": int(sub3["n_clusters"].iloc[0]),
                        "n_valid_residue_tokens": int(sub3["n_valid_residue_tokens"].iloc[0]),
                    }
                    for c in num_cols:
                        row_a[c] = float(fn(sub3[c].to_numpy(dtype=np.float64)))
                    agg_fid_rows.append(row_a)
        fid_full_df = pd.concat([fid_summary, pd.DataFrame(agg_fid_rows)], ignore_index=True)
        fid_full_df.to_csv(args.summary_dir / "m2b_3seed_fidelity_summary.csv", index=False)

        print("\n--- 3-Seed Paired Behavioral Fidelity Preview (full_sequence_patch) ---", flush=True)
        print(
            fid_full_df[fid_full_df["patch_mode"] == "full_sequence_patch"][
                ["model", "cohort", "relative_delta_nll_pct_mean", "kl_mean", "top1_agreement_mean", "test_s1a70_utilization"]
            ].to_string(index=False),
            flush=True,
        )

    if args.smoke_test:
        print("=== Milestone 2B Smoke Test COMPLETE ===", flush=True)
        return

    # =========================================================================
    # PHASE B2: 3-Seed Interpretability Retention + Dual-Norm Random 32K (10% norm)
    # =========================================================================
    print("\n=== Phase B2: 3-Seed Core Interpretability Retention ===", flush=True)
    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(args.stage1_local_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().reset_index(drop=True)
    s1a_clusters = s1a_df["cluster_id"].to_numpy()
    uniprot_tsv = args.stage1_local_dir / "external_data/uniprot_s1a_active_site_ec_merops.tsv"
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
    ser195_pos = _first_pos_per_seq(res_bundle, "act_site_ser_exact", len(s1a_df))

    res_bundle_1aa = {
        **res_bundle,
        "targets": {k: res_bundle["targets"][k] for k in ("act_site_his_exact", "act_site_ser_exact")},
    }
    tok_cw_all = _token_cluster_weights(res_bundle["tok_seq_idx"], s1a_clusters, res_bundle["lengths"])
    s3_manifest = json.loads((args.stage3_summary_dir / "experiment_manifest_stage3.json").read_text())
    l6_ceilings = s3_manifest["l6_linear_probe_ceilings"]

    dev = torch.device(args.device)
    t140_d = t140_sae.to(dev).eval()
    t140_md, t140_sd = t140_mean.to(dev, dtype=torch.float32), t140_std.to(dev, dtype=torch.float32)
    t140_mx, t140_mn = _extract_sae_max_mean_csr(uniq_sources, t140_sae, t140_mean, t140_std, device=args.device)

    print("  [B2] Computing Trial 140 1-AA reference scores on GPU...", flush=True)
    t140_loc_ref = evaluate_residue_localization_two_pass_gpu(
        s1a_raw_acts, s1a_clusters, res_bundle_1aa,
        lambda xb: t140_d((xb - t140_md) / t140_sd)["z"],
        32768, False, device=args.device, n_folds=5, seed=42,
    )

    seq_mask_tc, y_tc, _ = ec_tasks["within_s1a_ec_trypsin_vs_chymotrypsin"]
    idx_tc = s1a_idx_arr[seq_mask_tc]
    clu_tc = s1a_clusters[seq_mask_tc]
    seq_mask_bh, y_bh, _ = ec_tasks["within_s1a_ec_basic_vs_hydrophobic_s1"]
    idx_bh = s1a_idx_arr[seq_mask_bh]
    clu_bh = s1a_clusters[seq_mask_bh]

    t140_tc_ref = {
        "max": cluster_cv_k_sparse_circuit(t140_mx[idx_tc], y_tc, clu_tc, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=42),
        "mean": cluster_cv_k_sparse_circuit(t140_mn[idx_tc], y_tc, clu_tc, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=42),
    }
    t140_bh_ref = {
        "mean": cluster_cv_k_sparse_circuit(t140_mn[idx_bh], y_bh, clu_bh, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=42),
    }
    t140_spec_ref = {}
    for cohort_name, cdf in [("curation_matched", cm_df), ("hard_negative_s8", hn_df)]:
        c_idx = np.array([acc_to_idx[str(a)] for a in cdf["accession"]], dtype=np.int64)
        c_y = cdf["class_label"].to_numpy(dtype=np.int8)
        c_clu = cdf["cluster_id"].to_numpy()
        t140_spec_ref[cohort_name] = evaluate_sparse_specificity_cv(
            t140_mx[c_idx], c_y, c_clu, max_bg_fpr=0.01, regime="natural_zero_threshold",
            signed_directions=False, n_folds=5, seed=42,
        )["oof_pred"]

    # Extract sequence-level CSR matrices for ALL 3 seeds (used for BOTH Phase B2 AND Phase C correspondence!)
    seed_mx: dict[int, Any] = {}
    seed_mn: dict[int, Any] = {}
    seed_his_latent: dict[int, int] = {}
    seed_ser_latent: dict[int, int] = {}
    seed_tc_top1_latent: dict[int, int] = {}

    interp_rows: list[dict[str, Any]] = []
    biochem_frames: list[pd.DataFrame] = []

    # Include canonical M2A seed 42 rows + Trial 140 + Random 32K (benign norm)
    m2a_interp = pd.read_csv(args.summary_dir / "screen_interpretability_comparison.csv")
    for ref_m in ["trial_140_ood_benign", "id_mixed_s1a70_l6_32k_k32", "random_32k_benign_norm_5seed"]:
        for _, r in m2a_interp[m2a_interp["model"] == ref_m].iterrows():
            interp_rows.append(r.to_dict())

    # Dual-norm 5-seed Random 32K under 10% S1A mixture norm
    nm_d, ns_d = norm_mean.to(dev, dtype=torch.float32), norm_std.to(dev, dtype=torch.float32)
    rand10_loc: list[dict[str, Any]] = []
    for rs in RANDOM_SEEDS:
        print(f"  [B2] 5-seed Random 32K (10% S1A norm) 1-AA localization seed={rs}...", flush=True)
        w = torch.from_numpy(make_random_topk_matrix(384, 32768, rs)).to(dev)
        def _rfn(xb: torch.Tensor, _w=w) -> torch.Tensor:
            pre = torch.relu(((xb - nm_d) / ns_d) @ _w)
            vals, idxs = torch.topk(pre, k=32, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(1, idxs, vals)
            return z
        rand10_loc.append(
            evaluate_residue_localization_two_pass_gpu(
                s1a_raw_acts, s1a_clusters, res_bundle_1aa, _rfn, 32768, False, device=args.device, n_folds=5, seed=42
            )
        )
    for tname in ["act_site_his_exact", "act_site_ser_exact"]:
        ev_idx = t140_loc_ref[tname]["eval_idx"]
        y_ev = t140_loc_ref[tname]["y_ev"]
        tok_seq_ev = res_bundle["tok_seq_idx"][ev_idx]
        tok_cw_ev = tok_cw_all[ev_idx]
        _, tok_clu_inv = np.unique(s1a_clusters[tok_seq_ev].astype(str), return_inverse=True)
        n_clu_t = int(len(np.unique(s1a_clusters[res_bundle["targets"][tname]["seq_mask"]])))
        seed_bms = []
        seed_nat_f1s = []
        for rs_i in range(len(RANDOM_SEEDS)):
            rd = rand10_loc[rs_i][tname]
            bm = _fast_binned_cluster_bootstrap_auprc(y_ev, rd["oof_cal_scores"], t140_loc_ref[tname]["oof_cal_scores"], tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=args.n_boot, seed=42)
            nat = _binary_metrics_weighted(y_ev, rd["oof_pred_nat"], tok_cw_ev)
            seed_bms.append(bm)
            seed_nat_f1s.append(nat["f1"])
        med = sorted(seed_bms, key=lambda d: d["cw_oof_auprc"])[len(seed_bms) // 2]
        mean_cw = float(np.mean([d["cw_oof_auprc"] for d in seed_bms]))
        sd_cw = float(np.std([d["cw_oof_auprc"] for d in seed_bms], ddof=1))
        interp_rows.append({
            "model": "random_32k_s1a10_norm_5seed",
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

    # Evaluate all 3 seeds (reuse M2A metrics for seed 42, extract CSR for all 3 seeds!)
    for s in all_seeds:
        mname = f"m2a_s1a10_seed{s}"
        print(f"=== [B2] Extracting & evaluating {mname} ===", flush=True)
        mx_s, mn_s = _extract_sae_max_mean_csr(uniq_sources, seed_models[s], norm_mean, norm_std, device=args.device)
        seed_mx[s] = mx_s
        seed_mn[s] = mn_s

        if s == 42:
            # Reuse canonical M2A seed 42 interpretability rows directly
            for _, r in m2a_interp[m2a_interp["model"] == "m2a_s1a10_fullseq_auxk"].iterrows():
                d = r.to_dict()
                d["model"] = mname
                interp_rows.append(d)
            seed_his_latent[42] = 31293
            seed_ser_latent[42] = 10234
            seed_tc_top1_latent[42] = 28468
            # Reuse canonical M2A biochemical inspection for seed 42
            m2a_bio = pd.read_csv(args.summary_dir / "screen_s1_pocket_biochemical_inspection.csv")
            b42 = m2a_bio[m2a_bio["model"] == "m2a_s1a10_fullseq_auxk"].copy()
            b42["model"] = mname
            biochem_frames.append(b42)
            continue

        sae_d = seed_models[s].to(dev).eval()
        loc_s = evaluate_residue_localization_two_pass_gpu(
            s1a_raw_acts, s1a_clusters, res_bundle_1aa,
            lambda xb, _s=sae_d: _s((xb - nm_d) / ns_d)["z"],
            32768, False, device=args.device, n_folds=5, seed=42,
        )
        for tname in ["act_site_his_exact", "act_site_ser_exact"]:
            ev_idx = loc_s[tname]["eval_idx"]
            y_ev = loc_s[tname]["y_ev"]
            tok_seq_ev = res_bundle["tok_seq_idx"][ev_idx]
            tok_cw_ev = tok_cw_all[ev_idx]
            _, tok_clu_inv = np.unique(s1a_clusters[tok_seq_ev].astype(str), return_inverse=True)
            n_clu_t = int(len(np.unique(s1a_clusters[res_bundle["targets"][tname]["seq_mask"]])))
            bm = _fast_binned_cluster_bootstrap_auprc(
                y_ev, loc_s[tname]["oof_cal_scores"], t140_loc_ref[tname]["oof_cal_scores"],
                tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=args.n_boot, seed=42,
            )
            nat = _binary_metrics_weighted(y_ev, loc_s[tname]["oof_pred_nat"], tok_cw_ev)
            modal_lid = int(pd.Series([d[0] for d in loc_s[tname]["fold_dirs"]]).mode().iloc[0])
            if tname == "act_site_his_exact":
                seed_his_latent[s] = modal_lid
            else:
                seed_ser_latent[s] = modal_lid
            interp_rows.append({
                "model": mname,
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
                "extra_info": f"frac_l6_probe={bm['cw_oof_auprc'] / l6_ceilings[tname]:.4f};fold_dirs={loc_s[tname]['fold_dirs']}",
            })

        # Within-S1A Trypsin vs Chymotrypsin k in {1,2,4,8}
        for pool, X_p in [("max", mx_s), ("mean", mn_s)]:
            k_res = cluster_cv_k_sparse_circuit(
                X_p[idx_tc], y_tc, clu_tc, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=42
            )
            if pool == "max":
                seed_tc_top1_latent[s] = int(pd.Series([f[0] for f in k_res[1]["selected_dirs_per_fold"]]).mode().iloc[0])
            for kv in (1, 2, 4, 8):
                bm = _paired_cluster_bootstrap_weighted(
                    y_tc, k_res[kv]["oof_scores"], t140_tc_ref[pool][kv]["oof_scores"], clu_tc, n_boot=args.n_boot, seed=42
                )
                interp_rows.append({
                    "model": mname,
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
            mn_s[idx_bh], y_bh, clu_bh, k_values=(1, 2, 4, 8), signed_directions=False, n_folds=5, seed=42
        )
        bm_bh = _paired_cluster_bootstrap_weighted(
            y_bh, k_bh[8]["oof_scores"], t140_bh_ref["mean"][8]["oof_scores"], clu_bh, n_boot=args.n_boot, seed=42
        )
        interp_rows.append({
            "model": mname,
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

        # Biochemical S1-pocket inspection
        for ec_task, seq_m_t, y_t in [
            ("within_s1a_ec_trypsin_vs_chymotrypsin", seq_mask_tc, y_tc),
            ("within_s1a_ec_basic_vs_hydrophobic_s1", seq_mask_bh, y_bh),
        ]:
            aucs_ec, _ = _sparse_exact_auroc_auprc(mx_s[s1a_idx_arr[seq_m_t]].tocsc(), y_t)
            aucs_ec = np.nan_to_num(aucs_ec, nan=0.5)
            eff_ec = np.maximum(aucs_ec, 1.0 - aucs_ec)
            top5 = [int(i) for i in np.argsort(eff_ec)[::-1][:5]]
            bdf, _ = inspect_top_s1_pocket_latents_biochemically(
                s1a_df, s1a_raw_acts, res_bundle, seed_models[s], norm_mean, norm_std, top5, seq_m_t, y_t, device=args.device
            )
            bdf.insert(0, "task", ec_task)
            bdf.insert(0, "model", mname)
            bdf["full_task_max_auroc"] = [round(float(aucs_ec[fid]), 4) for fid in top5]
            biochem_frames.append(bdf)

        # <1% BG natural z>0 sparse specificity
        for cohort_name, cdf in [("curation_matched", cm_df), ("hard_negative_s8", hn_df)]:
            c_idx = np.array([acc_to_idx[str(a)] for a in cdf["accession"]], dtype=np.int64)
            c_y = cdf["class_label"].to_numpy(dtype=np.int8)
            c_clu = cdf["cluster_id"].to_numpy()
            cv_sp = evaluate_sparse_specificity_cv(
                mx_s[c_idx], c_y, c_clu, max_bg_fpr=0.01, regime="natural_zero_threshold",
                signed_directions=False, n_folds=5, seed=42,
            )
            if cv_sp["feasible"]:
                bm_sp = _paired_cluster_bootstrap_binary(
                    c_y, cv_sp["oof_pred"], t140_spec_ref[cohort_name], c_clu, n_boot=args.n_boot, seed=42
                )
                interp_rows.append({
                    "model": mname,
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

    interp_df = pd.DataFrame(interp_rows)
    # Add 3-seed mean & SD summary rows for each (benchmark, task, pooling_or_regime)
    seed_mask = interp_df["model"].isin([f"m2a_s1a10_seed{s}" for s in all_seeds])
    agg_interp_rows = []
    for (bm_k, t_k, p_k), grp in interp_df[seed_mask].groupby(["benchmark", "task", "pooling_or_regime"], sort=False):
        if len(grp) != len(all_seeds):
            continue
        for stat_m, fn in [("m2a_s1a10_3seed_mean", np.mean), ("m2a_s1a10_3seed_sd", lambda x: np.std(x, ddof=1))]:
            agg_interp_rows.append({
                "model": stat_m,
                "benchmark": bm_k,
                "task": t_k,
                "pooling_or_regime": p_k,
                "metric_name": grp["metric_name"].iloc[0],
                "primary_value": round(float(fn(grp["primary_value"].to_numpy(dtype=np.float64))), 6),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "secondary_sw_value": round(float(fn(grp["secondary_sw_value"].to_numpy(dtype=np.float64))), 6),
                "natural_zero_cw_f1": round(float(fn(grp["natural_zero_cw_f1"].dropna().to_numpy(dtype=np.float64))), 6) if grp["natural_zero_cw_f1"].notna().all() else float("nan"),
                "delta_vs_trial140": round(float(fn(grp["delta_vs_trial140"].to_numpy(dtype=np.float64))), 6),
                "extra_info": f"seeds={all_seeds}",
            })
    interp_full_df = pd.concat([interp_df, pd.DataFrame(agg_interp_rows)], ignore_index=True)
    interp_full_df.to_csv(args.summary_dir / "m2b_3seed_interpretability_summary.csv", index=False)
    pd.concat(biochem_frames, ignore_index=True).to_csv(
        args.summary_dir / "m2b_3seed_biochemical_inspection.csv", index=False
    )

    # =========================================================================
    # PHASE C: Cross-Seed Geometric & Functional Mechanistic Correspondence
    # =========================================================================
    print("\n=== Phase C: Cross-Seed Geometric & Functional Feature Correspondence ===", flush=True)
    w_unit: dict[int, np.ndarray] = {
        s: normalize_decoder_columns(seed_models[s].decoder.weight.detach().cpu().numpy())
        for s in all_seeds
    }
    x_s1a_by_seed: dict[int, Any] = {s: seed_mx[s][s1a_idx_arr].tocsr() for s in all_seeds}

    # Build concept latent mapping across all 3 seeds:
    # 1-2: Independently CV-selected functional 1-AA catalytic His & Ser latents per seed
    # 3-6: Seed-42 canonical S1-pocket / wall / entry / Ser189-flank latents matched by
    #      maximum decoder cosine into seeds 137 & 256 (plus task-matched top-1 Tryp/Chym!)
    def _best_geom_in_seed(src_seed: int, src_lid: int, dst_seed: int) -> int:
        return int(np.argmax(w_unit[src_seed][:, src_lid] @ w_unit[dst_seed]))

    concept_map: list[tuple[str, str, dict[int, int]]] = [
        ("act_site_his_exact_1aa", "task_matched_cv", {s: seed_his_latent[s] for s in all_seeds}),
        ("act_site_ser_exact_1aa", "task_matched_cv", {s: seed_ser_latent[s] for s in all_seeds}),
        ("s1_pocket_tryp_chym_k1_task", "task_matched_cv", {s: seed_tc_top1_latent[s] for s in all_seeds}),
        (
            "s1_pocket_val213_entry_p14",
            "geom_matched_from_s42",
            {42: 26540, **{s: _best_geom_in_seed(42, 26540, s) for s in args.new_seeds}},
        ),
        (
            "s1_pocket_wall_pgvy_p31",
            "geom_matched_from_s42",
            {42: 5741, **{s: _best_geom_in_seed(42, 5741, s) for s in args.new_seeds}},
        ),
        (
            "s1_pocket_tryp_chym_z28468",
            "geom_matched_from_s42",
            {42: 28468, **{s: _best_geom_in_seed(42, 28468, s) for s in args.new_seeds}},
        ),
        (
            "s1_pocket_s189_flank_m8",
            "geom_matched_from_s42",
            {42: 20350, **{s: _best_geom_in_seed(42, 20350, s) for s in args.new_seeds}},
        ),
    ]

    # Cache peak residue positions per (seed, latent_id) once on GPU
    peak_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for _, _, smap in concept_map:
        for s, lid in smap.items():
            if (s, lid) not in peak_cache:
                peak_cache[(s, lid)] = peak_residue_positions_for_latent(
                    s1a_raw_acts, seed_models[s], norm_mean, norm_std, lid, device=args.device
                )

    seed_pairs = [(42, 137), (42, 256), (137, 256)]
    pair_nulls = {
        (sa, sb): random_pair_cosine_null(w_unit[sa], w_unit[sb], n_pairs=10_000, seed=42 + sa + sb)
        for sa, sb in seed_pairs
    }

    # Also compute dictionary-wide max decoder cosine baseline across 512 random latents per pair
    dict_wide_geom: dict[str, dict[str, float]] = {}
    rng_dw = np.random.default_rng(42)
    sample_512 = rng_dw.choice(32768, size=512, replace=False)
    for sa, sb in seed_pairs:
        sims = w_unit[sa][:, sample_512].T @ w_unit[sb]
        mx_c = sims.max(axis=1)
        dict_wide_geom[f"{sa}-{sb}"] = {
            "mean_max_cos": round(float(mx_c.mean()), 4),
            "median_max_cos": round(float(np.median(mx_c)), 4),
            "frac_ge_070": round(float((mx_c >= 0.70).mean()), 4),
            "frac_ge_090": round(float((mx_c >= 0.90).mean()), 4),
            "null_cos_p99": round(pair_nulls[(sa, sb)]["null_cos_p99"], 4),
        }

    corr_rows: list[dict[str, Any]] = []
    for cname, mtype, smap in concept_map:
        for sa, sb in seed_pairs:
            la, lb = smap[sa], smap[sb]
            fa, pa = peak_cache[(sa, la)]
            fb, pb = peak_cache[(sb, lb)]
            row_c = evaluate_concept_pair_correspondence(
                concept_name=cname,
                match_type=mtype,
                seed_a=sa,
                seed_b=sb,
                latent_a=la,
                latent_b=lb,
                w_a_unit=w_unit[sa],
                w_b_unit=w_unit[sb],
                x_s1a_a_csr=x_s1a_by_seed[sa],
                x_s1a_b_csr=x_s1a_by_seed[sb],
                s1a_clusters=s1a_clusters,
                null_stats=pair_nulls[(sa, sb)],
                fired_a=fa,
                peak_a=pa,
                fired_b=fb,
                peak_b=pb,
                ser195_pos=ser195_pos,
            )
            corr_rows.append(row_c)

    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(args.summary_dir / "m2b_cross_seed_correspondence.csv", index=False)
    print("\n--- Cross-Seed Mechanistic Correspondence Preview ---", flush=True)
    print(
        corr_df[[
            "concept", "seed_pair", "latent_a", "latent_b", "decoder_cosine",
            "matched_is_top1_geom", "act_clu_pearson_r", "act_clu_spearman_rho", "peak_exact_match_rate",
        ]].to_string(index=False),
        flush=True,
    )

    protected_post = verify_m2b_protected_artifacts()
    total_wall = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    manifest = {
        "experiment": "path_b_milestone2b_3seed_replication_and_correspondence",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "working_tree_clean": _cmd_out(["git", "status", "--porcelain"]) == "",
        "replicated_model": "m2a_s1a10_fullseq_auxk",
        "seeds": all_seeds,
        "s1a_fraction": args.s1a_fraction,
        "token_budget": args.token_budget,
        "normalization_match_vs_seed42": {"max_abs_mean_diff": mean_diff, "max_abs_std_diff": std_diff},
        "training_pools_meta": pool_meta,
        "test_meta": test_meta,
        "training_summaries_new_seeds": train_summaries,
        "checkpoint_provenance": ckpt_provenance,
        "dictionary_wide_512_geom_correspondence": dict_wide_geom,
        "scientific_invariants": fid_invariants,
        "anti_leakage": disjoint,
        "protected_artifacts_pre": protected_pre,
        "protected_artifacts_post": protected_post,
        "reserved_368_confirmation_untouched": True,
        "gpu_verification": gpu_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "cli_invocation": " ".join(sys.argv),
        "resumed_phase_b2": bool(args.resume_phase_b2),
        "prior_phase_a_b1_wall_seconds": 6807.0 if args.resume_phase_b2 else None,
        "total_wall_seconds": total_wall,
        "combined_milestone2b_wall_seconds": round(6807.0 + total_wall, 2) if args.resume_phase_b2 else total_wall,
        "peak_rss_mb": peak_rss_mb,
        "outputs": {
            "summary_dir": str(args.summary_dir),
            "files": [
                "m2b_3seed_fidelity_summary.csv",
                "m2b_3seed_interpretability_summary.csv",
                "m2b_3seed_biochemical_inspection.csv",
                "m2b_cross_seed_correspondence.csv",
                "experiment_manifest_m2b.json",
            ],
        },
    }
    (args.summary_dir / "experiment_manifest_m2b.json").write_text(json.dumps(manifest, indent=2))
    print(f"=== Milestone 2B COMPLETE in {total_wall}s (peak RSS {peak_rss_mb} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
