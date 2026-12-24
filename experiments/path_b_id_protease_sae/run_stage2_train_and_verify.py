"""Path B Stage 2 runner: Train In-Distribution (Mixed S1A/BG) Layer 6 SAE & Verify Fidelity.

Strictly enforces all Path B Stage 1 audit guardrails:
1. Residue-only [2:-2] token slicing using verified .pt sequence boundaries.
2. Dedicated new s1a70_train residue-only normalization tensor (frozen benign untouched).
3. Non-reserved validation cohorts from s1a70_test (zero overlap with s1a70_val / reserved 368).
4. Explicit evaluation of both residue_only_patch [2:-2] and full_sequence_patch [0..L+3]
   alongside exact identity and additive zero-delta steering invariants.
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

from topk_sae.models.in_distribution_training import (
    FROZEN_BENIGN_NORM_PATH,
    FROZEN_TRIAL140_CHECKPOINT,
    TRIAL140_MATCHED_CONFIG,
    build_non_reserved_validation_cohorts,
    compute_residue_normalization,
    evaluate_models_behavioral_fidelity,
    evaluate_residue_corpus_numerical,
    load_residue_activations_from_pt,
    sha256_file,
    train_in_distribution_sae,
    verify_frozen_artifacts_untouched,
    verify_split_disjointness,
)
from topk_sae.models.screening_sae import build_screening_sae


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def verify_gpu_environment(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "requested_device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=Path("results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42"),
    )
    p.add_argument(
        "--summary-dir",
        type=Path,
        default=Path("results/summaries/path_b_id_protease_sae"),
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--token-budget", type=int, default=268_435_456)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-bootstraps", type=int, default=2000)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Path B Stage 2: Preflight Guardrail & GPU Verification ===", flush=True)
    gpu_info = verify_gpu_environment(args.device)
    frozen_pre = verify_frozen_artifacts_untouched()
    disjoint = verify_split_disjointness()
    print(json.dumps({"gpu_device": gpu_info.get("torch_device_name"), "disjoint": disjoint}, indent=2), flush=True)

    print("=== Loading Strictly Residue-Only [2:-2] Activations from Layer 6 .pt ===", flush=True)
    train_res, train_meta = load_residue_activations_from_pt(
        Path("data/embeddings/s1a70_train_layer6_raw.pt"),
        Path("data/processed/s1a70/s1a70_train.csv"),
        expected_hidden_index=6,
    )
    test_res, test_meta = load_residue_activations_from_pt(
        Path("data/embeddings/s1a70_test_layer6_raw.pt"),
        Path("data/processed/s1a70/s1a70_test.csv"),
        expected_hidden_index=6,
    )
    test_df = pd.read_csv("data/processed/s1a70/s1a70_test.csv", usecols=["sequence", "class_label"])
    test_res_class = np.repeat(
        test_df["class_label"].to_numpy(dtype=np.int8),
        test_df["sequence"].str.len().to_numpy(dtype=np.int64),
    )
    print(f"Loaded s1a70_train residues: {train_res.shape} ({train_meta['n_special_tokens_excluded']:,} specials excluded)", flush=True)
    print(f"Loaded s1a70_test  residues: {test_res.shape} ({test_meta['n_special_tokens_excluded']:,} specials excluded)", flush=True)

    print("=== Computing Dedicated New Residue-Only Normalization Tensor on s1a70_train ===", flush=True)
    id_mean, id_std = compute_residue_normalization(train_res, variance_floor=1e-6)
    id_norm_path = args.run_dir / "normalization_s1a70_train_residues.pt"
    torch.save(
        {
            "input_mean": id_mean,
            "input_std": id_std,
            "n_tokens": int(len(train_res)),
            "fit_partition": "s1a70_train_residues_only",
            "token_slice": "[2:-2]",
            "hidden_index": 6,
            "variance_floor": 1e-6,
            "source_pt_path": "data/embeddings/s1a70_train_layer6_raw.pt",
            "source_csv_sha256": sha256_file(Path("data/processed/s1a70/s1a70_train.csv")),
        },
        id_norm_path,
    )
    id_norm_sha = sha256_file(id_norm_path)

    # Quantify normalization shift vs frozen benign-only CLM normalization
    benign_norm = torch.load(FROZEN_BENIGN_NORM_PATH, map_location="cpu", weights_only=False)
    b_mean, b_std = benign_norm["input_mean"].float(), benign_norm["input_std"].float()
    norm_mean_l2 = float((id_mean - b_mean).norm())
    norm_mean_cos = float(torch.nn.functional.cosine_similarity(id_mean[None], b_mean[None]).item())
    norm_std_rel_l2 = float((id_std - b_std).norm() / b_std.norm())
    norm_std_ratio_median = float((id_std / b_std).median())
    print(
        f"Normalization shift vs benign CLM norm: mean_L2={norm_mean_l2:.4f}, "
        f"mean_cos={norm_mean_cos:.6f}, std_rel_L2={norm_std_rel_l2:.4f}, "
        f"median_std_ratio={norm_std_ratio_median:.4f}",
        flush=True,
    )

    print("=== Training In-Distribution 32K TopK=32 SAE (Layer 6, Seed 42) ===", flush=True)
    cfg = dict(TRIAL140_MATCHED_CONFIG)
    cfg["seed"] = args.seed
    cfg["data_seed"] = args.seed

    if args.token_budget == 268_435_456:
        milestones = (33_554_432, 67_108_864, 134_217_728, 201_326_592, 268_435_456)
        ckpt_milestones = (67_108_864, 134_217_728, 201_326_592, 268_435_456)
    else:
        milestones = (max(cfg["batch_size"], args.token_budget // 2), args.token_budget)
        ckpt_milestones = (args.token_budget,)

    # Read frozen Trial 140 backbone fingerprint cleanly from checkpoint metadata
    t140_ckpt = torch.load(FROZEN_TRIAL140_CHECKPOINT, map_location="cpu", weights_only=False)
    expected_backbone_fp = str(t140_ckpt.get("backbone_fingerprint", ""))

    id_sae, traj_df, train_summary = train_in_distribution_sae(
        train_residues_f16=train_res,
        test_residues_f16=test_res,
        input_mean=id_mean,
        input_std=id_std,
        output_dir=args.run_dir,
        config=cfg,
        token_budget=args.token_budget,
        milestone_tokens=milestones,
        checkpoint_milestones=ckpt_milestones,
        device=args.device,
        backbone_hash=expected_backbone_fp,
    )
    final_ckpt_path = args.run_dir / f"milestone_{args.token_budget}.pt"
    final_ckpt_sha = sha256_file(final_ckpt_path)

    # Free train residues from host RAM before loading ProGen-3 for behavioral fidelity
    del train_res

    print("=== Evaluating Full s1a70_test (2.10M Residues) Numerical & Dictionary Diversity ===", flush=True)
    t140_sae = build_screening_sae(t140_ckpt["config"]).to(args.device)
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_sae.eval()
    t140_mean = t140_ckpt["input_mean"].float()
    t140_std = t140_ckpt["input_std"].float()

    id_test_num = evaluate_residue_corpus_numerical(
        id_sae, test_res, id_mean, id_std, device=args.device, class_labels=test_res_class
    )
    t140_test_num = evaluate_residue_corpus_numerical(
        t140_sae, test_res, t140_mean, t140_std, device=args.device, class_labels=test_res_class
    )
    dict_comp_df = pd.DataFrame(
        [
            {
                "model": "id_mixed_s1a70_l6_32k_k32",
                "training_distribution": "mixed_s1a70_train (35.5% S1A seqs / 18.2% S1A clu)",
                "unique_train_tokens": int(train_meta["n_residue_tokens"]),
                "epoch_equivalents": round(args.token_budget / train_meta["n_residue_tokens"], 2),
                "token_processing_policy": "residue_only_[2:-2]",
                "normalization_source": "s1a70_train_residues_only",
                "norm_mean_l2_diff_vs_benign": norm_mean_l2,
                "norm_mean_cosine_vs_benign": norm_mean_cos,
                "norm_std_rel_l2_diff_vs_benign": norm_std_rel_l2,
                "norm_std_median_ratio_vs_benign": norm_std_ratio_median,
                **id_test_num,
            },
            {
                "model": "trial_140_ood_benign",
                "training_distribution": "benign_only (0.0% S1A)",
                "unique_train_tokens": 1381750,
                "epoch_equivalents": round(268435456 / 1381750, 2),
                "token_processing_policy": "all_nonpadding_CLM_tokens_[0..L+3]",
                "normalization_source": "benign_only_CLM_tokens",
                "norm_mean_l2_diff_vs_benign": 0.0,
                "norm_mean_cosine_vs_benign": 1.0,
                "norm_std_rel_l2_diff_vs_benign": 0.0,
                "norm_std_median_ratio_vs_benign": 1.0,
                **t140_test_num,
            },
        ]
    )
    del test_res

    print("=== Running Paired Behavioral Fidelity Evaluation on Non-Reserved s1a70_test Cohorts ===", flush=True)
    cohorts = build_non_reserved_validation_cohorts(seed=args.seed)
    # Save exact s1a_val_256 cohort list locally for reproducibility
    cohorts["s1a_val_256"].to_csv(args.run_dir / "s1a_val_256_cohort.csv", index=False)

    models_spec = {
        "id_mixed_s1a70_l6_32k_k32": (id_sae, id_mean, id_std),
        "trial_140_ood_benign": (t140_sae, t140_mean, t140_std),
    }
    fidelity_summary_df, per_protein_df, invariants = evaluate_models_behavioral_fidelity(
        models_spec=models_spec,
        cohorts=cohorts,
        device=args.device,
        patch_modes=("residue_only_patch", "full_sequence_patch"),
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
    )

    # Save local detailed per-protein CSV and compact canonical summaries
    per_protein_df.to_csv(args.run_dir / "per_protein_fidelity_metrics.csv", index=False)
    traj_df.to_csv(args.summary_dir / "stage2_training_trajectory.csv", index=False)
    dict_comp_df.to_csv(args.summary_dir / "stage2_dictionary_and_normalization_comparison.csv", index=False)
    fidelity_summary_df.to_csv(args.summary_dir / "stage2_behavioral_fidelity_comparison.csv", index=False)

    # Re-verify frozen artifacts untouched after entire run
    frozen_post = verify_frozen_artifacts_untouched()
    total_wall = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    manifest = {
        "experiment": "path_b_stage2_id_protease_sae_training_and_fidelity",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "working_tree_clean": _cmd_out(["git", "status", "--porcelain"]) == "",
        "config": cfg,
        "token_budget": int(args.token_budget),
        "factor_comparison_matrix": {
            "training_distribution": {
                "id_mixed_s1a70_l6_32k_k32": "mixed s1a70_train (13,586 S1A / 24,732 BG seqs; 3,190 S1A / 14,326 BG clusters)",
                "trial_140_ood_benign": "benign-only housekeeping/functional families (0 S1A)",
            },
            "unique_training_tokens": {
                "id_mixed_s1a70_l6_32k_k32": int(train_meta["n_residue_tokens"]),
                "trial_140_ood_benign": 1381750,
            },
            "epoch_equivalents_at_268M": {
                "id_mixed_s1a70_l6_32k_k32": round(args.token_budget / train_meta["n_residue_tokens"], 2),
                "trial_140_ood_benign": round(268435456 / 1381750, 2),
            },
            "token_processing_policy": {
                "id_mixed_s1a70_l6_32k_k32": "residue_only_[2:-2] (153,272 special tokens excluded)",
                "trial_140_ood_benign": "all_nonpadding_CLM_tokens_[0..L+3] (special tokens included)",
            },
            "normalization": {
                "id_mixed_s1a70_l6_32k_k32": str(id_norm_path),
                "trial_140_ood_benign": str(FROZEN_BENIGN_NORM_PATH),
            },
            "attribution_caveat": (
                "ID SAE and Trial 140 differ simultaneously in training-distribution exposure, "
                "unique dataset size (7.32x), normalization statistics, and special-token policy; "
                "differences must not be attributed to a single factor without controlled ablations."
            ),
        },
        "train_data_provenance": train_meta,
        "test_data_provenance": test_meta,
        "anti_leakage": disjoint,
        "frozen_artifacts_pre": frozen_pre,
        "frozen_artifacts_post": frozen_post,
        "new_artifacts": {
            "run_dir": str(args.run_dir),
            "final_checkpoint_path": str(final_ckpt_path),
            "final_checkpoint_sha256": final_ckpt_sha,
            "new_normalization_path": str(id_norm_path),
            "new_normalization_sha256": id_norm_sha,
        },
        "training_summary": train_summary,
        "scientific_invariants": invariants,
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
                "stage2_training_trajectory.csv",
                "stage2_dictionary_and_normalization_comparison.csv",
                "stage2_behavioral_fidelity_comparison.csv",
                "experiment_manifest_stage2.json",
            ],
        },
    }
    (args.summary_dir / "experiment_manifest_stage2.json").write_text(json.dumps(manifest, indent=2))
    print("=== Path B Stage 2 COMPLETE ===", flush=True)
    print(fidelity_summary_df[
        ["model", "cohort", "patch_mode", "relative_delta_nll_pct_mean", "kl_mean", "top1_agreement_mean", "explained_variance_mean", "val_dictionary_utilization"]
    ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
