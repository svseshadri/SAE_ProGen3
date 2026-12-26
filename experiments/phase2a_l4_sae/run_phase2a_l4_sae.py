"""Phase 2A: ProGen-3 Layer 4 Activation Extraction & Matched seed-137 TopKSAE Training.

Trains a Layer 4 TopKSAE (`l4_s1a10_fullseq_auxk_seed137`, hidden_index=4, 32,768 latents,
TopK=32, AuxK k_aux=512, alpha_aux=1/32, seed=137, data_seed=137, 268,435,456 tokens)
matched identically to the canonical Layer 6 checkpoint (`m2a_s1a10_fullseq_auxk`, seed 137):
- Exact same 90% benign CLM (5,136 seqs, 1,381,750 full [0..L+3] tokens) + 10% S1A
  (13,586 seqs, 3,598,224 full [0..L+3] tokens) training pools.
- Strict B=1 ProGen-3 112M (bfloat16) forward pass extraction to guarantee zero
  cross-sequence padding contamination.
- Exact float64 mixture normalization computed strictly on training pools.
- Downstream behavioral & reconstruction fidelity audit on non-reserved validation
  cohorts (`benign_val_256` & `s1a_val_256`) including zero-ablation CE loss recovered,
  exact identity-patch & additive zero-delta invariants, and side-by-side comparison
  against canonical Layer 6 seed 137.
- Per-latent `sigma_active` calibration for all 32,768 Layer 4 latents.
- Fast M3B S1A & Tryp-vs-Chym (`D189` vs `S/G/M/A189`, Cutpoint 2 pos 184-195)
  feature screen on zero-overlap prospective M3B cohorts.

Guardrails:
- Never opens, loads, or evaluates on `final_cohort.csv` (368 reserved proteins).
- Never modifies frozen Layer 6 checkpoints, normalization tensors, or `screening_sae.py`.
- Raw activation binaries, checkpoints, and per-latent tensors live strictly in
  gitignored `results/20261226/phase2a_l4_sae/`.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio.Align import PairwiseAligner
from scipy import stats

from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.fidelity_metrics import behavior_metrics, representation_metrics
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.representation_validation import audit_boundaries, capture_boundaries
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import verify_gpu
from scripts.evaluate_reconstruction import (
    ProGen3BatchPreparer,
    ProGen3ForCausalLM,
    forward_with_replaced_hidden_index,
    get_hidden_state_by_index,
)
from topk_sae.models.in_distribution_training import (
    TRIAL140_MATCHED_CONFIG,
    apply_sae_reconstruction_patch,
    build_non_reserved_validation_cohorts,
    compute_additive_zero_delta_hidden,
    dictionary_diversity_from_counts,
    sha256_file,
    verify_split_disjointness,
)
from topk_sae.models.production_mix_training import (
    BENIGN_TRAIN_INDEX_CSV,
    compute_mixture_normalization,
    train_full_sequence_auxk_mixture_sae,
    verify_all_protected_artifacts_untouched,
)
from topk_sae.models.screening_sae import build_screening_sae


PROGEN3_MODEL_ID = "Profluent-Bio/progen3-112m"
PROGEN3_REVISION = "006a4f9bde532c0813d7b7d52838b24f9f3adfb1"
HIDDEN_INDEX_L4 = 4
D_IN = 384
D_SAE = 32768
SEED = 137

L6_SEED137_CKPT = Path(
    "results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed137/milestone_268435456.pt"
)
L6_FIDELITY_CSV = Path(
    "results/summaries/path_b_production_retraining/m2b_3seed_fidelity_summary.csv"
)
S1A70_TRAIN_CSV = Path("data/processed/s1a70/s1a70_train.csv")
S1A70_VAL_CSV = Path("data/processed/s1a70/s1a70_val.csv")
PROSPECTIVE_DIR = Path("results/20261224/independent_confirmation/prospective_cohorts")

# Bovine Trypsinogen (P00760) canonical sequence & chymotrypsinogen numbering anchors
# Active trypsin chain starts at IVGG... (1-indexed chymotrypsinogen pos 16)
P00760_REF_SEQ = (
    "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNT"
    "LNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWGNTKSSGTSYPDVLKCLKAPILSDSSCKSAYPGQITSNM"
    "FCAGYLEGGKDSCQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVYTKVCNYVSWIKQTIASN"
)
# 0-indexed positions in P00760_REF_SEQ for chymotrypsinogen anchors:
# LEGGKDSCQGDS = pos 184..195 -> L184=165, K188=169, D189=170, C191=172, G193=174, S195=176
P00760_POS184_IDX = 165
P00760_POS189_IDX = 170
P00760_POS195_IDX = 176


def build_l4_matched_config(
    *,
    seed: int = SEED,
    s1a_fraction: float = 0.10,
    k_aux: int = 512,
    alpha_aux: float = 1.0 / 32.0,
    dead_token_threshold: int = 4_194_304,
) -> dict[str, Any]:
    """Return Layer 4 TopKSAE config matched identically to Layer 6 seed 137."""
    cfg = dict(TRIAL140_MATCHED_CONFIG)
    cfg.update(
        {
            "hidden_index": HIDDEN_INDEX_L4,
            "seed": int(seed),
            "data_seed": int(seed),
            "training_objective": "reconstruction_plus_auxk",
            "token_processing_policy": "full_sequence_[0..L+3]",
            "s1a_fraction": float(s1a_fraction),
            "benign_fraction": float(1.0 - s1a_fraction),
            "k_aux": int(k_aux),
            "alpha_aux": float(alpha_aux),
            "dead_token_threshold": int(dead_token_threshold),
        }
    )
    return cfg


def load_progen3(device: str) -> tuple[Any, Any, str]:
    progen = (
        ProGen3ForCausalLM.from_pretrained(
            PROGEN3_MODEL_ID,
            revision=PROGEN3_REVISION,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    preparer = ProGen3BatchPreparer()
    fp = backbone_fingerprint(progen)
    return progen, preparer, fp


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<error: {exc}>"


@torch.inference_mode()
def extract_fullseq_l4_pool(
    progen: Any,
    preparer: Any,
    sequences: list[str],
    out_bin_path: Path,
    device: str,
    label: str,
    residue_only: bool = False,
) -> dict[str, Any]:
    """Extract strict B=1 Layer 4 (hidden_index=4) float16 activations to a flat binary."""
    t0 = time.perf_counter()
    if residue_only:
        total_tokens = sum(len(s) for s in sequences)
    else:
        total_tokens = sum(len(s) + 4 for s in sequences)

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_bin_path.with_suffix(out_bin_path.suffix + ".tmp")
    mm = np.memmap(tmp_path, dtype=np.float16, mode="w+", shape=(total_tokens, D_IN))

    pos = 0
    dev = torch.device(device)
    last_log = t0
    for i, seq in enumerate(sequences):
        batch = preparer.get_batch_kwargs([seq], device=dev, reverse=False)
        outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h4 = get_hidden_state_by_index(outputs, HIDDEN_INDEX_L4)[0]  # [L+4, 384]
        expected_len = len(seq) + 4
        if h4.shape[0] != expected_len or h4.shape[1] != D_IN:
            raise RuntimeError(f"Unexpected h4 shape {tuple(h4.shape)} for seq {i} (len={len(seq)})")
        if residue_only:
            arr = h4[2:-2].to(dtype=torch.float16).cpu().numpy()
        else:
            arr = h4.to(dtype=torch.float16).cpu().numpy()
        n = arr.shape[0]
        mm[pos : pos + n] = arr
        pos += n

        now = time.perf_counter()
        if (i + 1) == len(sequences) or (now - last_log >= 20.0):
            rate = pos / max(now - t0, 1e-6)
            print(
                f"[extract:{label}] {i+1:,}/{len(sequences):,} seqs | "
                f"{pos:,}/{total_tokens:,} tok ({rate:,.0f} tok/s) | wall={now - t0:.1f}s",
                flush=True,
            )
            last_log = now

    if pos != total_tokens:
        raise RuntimeError(f"Token count mismatch for {label}: wrote {pos}, expected {total_tokens}")
    mm.flush()
    del mm
    tmp_path.replace(out_bin_path)

    return {
        "path": str(out_bin_path),
        "n_sequences": int(len(sequences)),
        "n_tokens": int(total_tokens),
        "residue_only": bool(residue_only),
        "dtype": "float16",
        "d_in": D_IN,
        "hidden_index": HIDDEN_INDEX_L4,
        "size_bytes": int(out_bin_path.stat().st_size),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def stage_extract(
    local_dir: Path,
    device: str,
    s1a_fraction: float,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Stage 1: Extract exact Layer 4 training & validation pools and compute normalization."""
    print("=== Phase 2A Stage 1: Layer 4 Activation Extraction & Normalization ===", flush=True)
    progen, preparer, fp = load_progen3(device)

    # Verify live hidden_index=4 hook boundary equivalence
    test_batch = preparer.get_batch_kwargs([P00760_REF_SEQ], device=torch.device(device), reverse=False)
    with torch.inference_mode():
        with capture_boundaries(progen) as observed:
            test_out = progen(**test_batch, return_dict=True, output_hidden_states=True, use_cache=False)
    boundaries = audit_boundaries(progen, test_out, observed, HIDDEN_INDEX_L4)
    if not all(r["passed"] for r in boundaries):
        raise RuntimeError(f"Live hidden_index={HIDDEN_INDEX_L4} hook equivalence failed: {boundaries}")
    print(f"Verified live hidden_index={HIDDEN_INDEX_L4} hook boundary equivalence.", flush=True)

    # Load exact canonical training sequence manifests (same as Layer 6 m2a_s1a10_fullseq_auxk)
    b_idx = pd.read_csv(BENIGN_TRAIN_INDEX_CSV)
    if not (b_idx["source_split"] == "train").all() or not (b_idx["class_label"] == 0).all():
        raise RuntimeError("Benign train index contains non-train or non-background rows")
    tr_df = pd.read_csv(S1A70_TRAIN_CSV, usecols=["accession", "sequence", "class_label", "cluster_id"])
    s1a_df = tr_df[tr_df["class_label"] == 1].reset_index(drop=True)

    # Verify zero overlap between benign and S1A training pools
    if len(set(b_idx["accession"]) & set(s1a_df["accession"])) != 0:
        raise RuntimeError("Overlap detected between benign and S1A training pools")

    val_cohorts = build_non_reserved_validation_cohorts()
    val_seqs = (
        val_cohorts["benign_val_256"]["sequence"].tolist()
        + val_cohorts["s1a_val_256"]["sequence"].tolist()
    )

    benign_seqs = b_idx["sequence"].tolist()
    s1a_seqs = s1a_df["sequence"].tolist()
    if smoke_test:
        benign_seqs = benign_seqs[:32]
        s1a_seqs = s1a_seqs[:32]
        val_seqs = val_seqs[:16]

    pools_dir = local_dir / "pools"
    pools_dir.mkdir(parents=True, exist_ok=True)
    benign_bin = pools_dir / "l4_benign_train_fullseq.f16.bin"
    s1a_bin = pools_dir / "l4_s1a_train_fullseq.f16.bin"
    val_bin = pools_dir / "l4_val_monitor_residues.f16.bin"
    meta_path = pools_dir / "l4_extraction_manifest.json"
    norm_path = local_dir / "l4_s1a10_fullseq_auxk_seed137" / "l4_norm_stats.pt"

    if meta_path.exists() and benign_bin.exists() and s1a_bin.exists() and val_bin.exists() and norm_path.exists() and not smoke_test:
        print(f"Reusing already-extracted Layer 4 pools from {pools_dir}.", flush=True)
        return json.loads(meta_path.read_text())

    b_meta = extract_fullseq_l4_pool(progen, preparer, benign_seqs, benign_bin, device, "benign_train", residue_only=False)
    s_meta = extract_fullseq_l4_pool(progen, preparer, s1a_seqs, s1a_bin, device, "s1a_train", residue_only=False)
    v_meta = extract_fullseq_l4_pool(progen, preparer, val_seqs, val_bin, device, "val_monitor", residue_only=True)

    # Compute exact float64 mixture normalization strictly on training pools
    benign_f16 = np.memmap(benign_bin, dtype=np.float16, mode="r", shape=(b_meta["n_tokens"], D_IN))
    s1a_f16 = np.memmap(s1a_bin, dtype=np.float16, mode="r", shape=(s_meta["n_tokens"], D_IN))
    norm_mean, norm_std, norm_meta = compute_mixture_normalization(
        benign_f16, s1a_f16, s1a_fraction=s1a_fraction
    )
    norm_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_mean": norm_mean.cpu(),
            "input_std": norm_std.cpu(),
            "hidden_index": HIDDEN_INDEX_L4,
            "s1a_fraction": float(s1a_fraction),
            "norm_meta": norm_meta,
            "backbone_fingerprint": fp,
            "token_scope": "full_sequence_[0..L+3]_training_only",
        },
        norm_path,
    )

    manifest = {
        "backbone_fingerprint": fp,
        "hidden_index": HIDDEN_INDEX_L4,
        "hook_boundary_equivalence_passed": True,
        "benign_train": b_meta,
        "s1a_train": s_meta,
        "val_monitor": v_meta,
        "norm_path": str(norm_path),
        "norm_sha256": sha256_file(norm_path),
        "norm_meta": norm_meta,
        "total_extracted_tokens": int(b_meta["n_tokens"] + s_meta["n_tokens"] + v_meta["n_tokens"]),
        "total_disk_bytes": int(b_meta["size_bytes"] + s_meta["size_bytes"] + v_meta["size_bytes"]),
    }
    meta_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Stage 1 COMPLETE: {manifest['total_extracted_tokens']:,} tokens "
        f"({manifest['total_disk_bytes'] / (1024**3):.2f} GB) | norm saved to {norm_path}",
        flush=True,
    )
    del progen
    torch.cuda.empty_cache()
    return manifest


def stage_train(
    local_dir: Path,
    summary_dir: Path,
    extract_manifest: dict[str, Any],
    device: str,
    s1a_fraction: float,
    token_budget: int,
    smoke_test: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Stage 2: Train matched seed-137 Layer 4 TopKSAE (32K-D, TopK=32, AuxK)."""
    print("=== Phase 2A Stage 2: Layer 4 TopKSAE Training (seed=137) ===", flush=True)
    out_dir = local_dir / "l4_s1a10_fullseq_auxk_seed137"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"milestone_{token_budget}.pt"

    cfg = build_l4_matched_config(seed=SEED, s1a_fraction=s1a_fraction)
    norm_obj = torch.load(extract_manifest["norm_path"], map_location="cpu", weights_only=False)
    input_mean = norm_obj["input_mean"].float()
    input_std = norm_obj["input_std"].float()

    # Load contiguous float16 pools into RAM (total ~3.8 GB) for GPU-resident training
    b_meta = extract_manifest["benign_train"]
    s_meta = extract_manifest["s1a_train"]
    v_meta = extract_manifest["val_monitor"]
    benign_f16 = np.array(
        np.memmap(b_meta["path"], dtype=np.float16, mode="r", shape=(b_meta["n_tokens"], D_IN))
    )
    s1a_f16 = np.array(
        np.memmap(s_meta["path"], dtype=np.float16, mode="r", shape=(s_meta["n_tokens"], D_IN))
    )
    val_f16 = np.array(
        np.memmap(v_meta["path"], dtype=np.float16, mode="r", shape=(v_meta["n_tokens"], D_IN))
    )

    if smoke_test:
        milestones = (token_budget,)
        ckpt_milestones = (token_budget,)
    else:
        milestones = (
            16_777_216,
            33_554_432,
            67_108_864,
            100_663_296,
            134_217_728,
            167_772_160,
            201_326_592,
            234_881_024,
            token_budget,
        )
        ckpt_milestones = (67_108_864, 134_217_728, 201_326_592, token_budget)

    model, traj_df, train_summary = train_full_sequence_auxk_mixture_sae(
        benign_f16=benign_f16,
        s1a_f16=s1a_f16,
        test_residues_f16=val_f16,
        input_mean=input_mean,
        input_std=input_std,
        output_dir=out_dir,
        config=cfg,
        s1a_fraction=s1a_fraction,
        token_budget=token_budget,
        milestone_tokens=milestones,
        checkpoint_milestones=ckpt_milestones,
        device=device,
        backbone_hash=extract_manifest["backbone_fingerprint"],
    )

    # Combine dense training_history.csv with milestone validation evals into canonical CSV
    hist_df = pd.read_csv(out_dir / "training_history.csv")
    hist_df["dead_latent_fraction_auxk"] = hist_df["n_dead_latents_auxk"] / float(D_SAE)
    # Approximate batch FVU (normalized MSE / 1.0 since inputs are unit-variance normalized)
    hist_df["train_fvu_approx"] = hist_df["normalized_reconstruction_mse"]
    hist_df["train_r2_approx"] = 1.0 - hist_df["normalized_reconstruction_mse"]

    traj_merge_cols = [
        "tokens_processed",
        "test_sub_raw_nmse",
        "test_sub_norm_nmse",
        "test_sub_explained_variance",
        "test_sub_mean_l0",
        "test_sub_utilization",
        "test_sub_inv_simpson_d_eff",
    ]
    merged = hist_df.merge(traj_df[traj_merge_cols], on="tokens_processed", how="left")
    merged = merged.rename(
        columns={
            "test_sub_raw_nmse": "val_raw_nmse",
            "test_sub_norm_nmse": "val_fvu",
            "test_sub_explained_variance": "val_r2",
            "test_sub_mean_l0": "val_mean_l0",
            "test_sub_utilization": "val_utilization",
            "test_sub_inv_simpson_d_eff": "val_inv_simpson_d_eff",
        }
    )
    summary_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = summary_dir / "l4_sae_training_metrics.csv"
    merged.to_csv(metrics_csv, index=False)
    print(f"Saved training trajectory ({len(merged)} rows) to {metrics_csv}", flush=True)

    train_summary["checkpoint_path"] = str(ckpt_path)
    train_summary["checkpoint_sha256"] = sha256_file(ckpt_path)
    train_summary["config"] = cfg
    (out_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2))
    del model
    torch.cuda.empty_cache()
    return ckpt_path, train_summary


def _align_p00760_anchors(seq: str) -> dict[str, int] | None:
    """Pairwise-align an S1A sequence to P00760 to map chymotrypsinogen pos 184..195."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -6.0
    aligner.extend_gap_score = -0.5

    aln = aligner.align(P00760_REF_SEQ, seq)[0]
    ref_blocks, qry_blocks = aln.aligned
    ref_to_qry: dict[int, int] = {}
    for (rs, re), (qs, qe) in zip(ref_blocks, qry_blocks):
        for offset in range(re - rs):
            ref_to_qry[int(rs + offset)] = int(qs + offset)

    if P00760_POS189_IDX not in ref_to_qry or P00760_POS195_IDX not in ref_to_qry:
        return None
    q189 = ref_to_qry[P00760_POS189_IDX]
    q195 = ref_to_qry[P00760_POS195_IDX]
    q184 = ref_to_qry.get(P00760_POS184_IDX, max(0, q189 - 5))
    if q195 < q184 or (q195 - q184) > 25:
        return None
    return {
        "pos_184": int(q184),
        "pos_189": int(q189),
        "pos_195": int(q195),
        "aa_189": seq[q189],
        "aa_195": seq[q195],
    }


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values handling NaNs cleanly."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ranked = ranked * (m / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    out_v = np.empty(m, dtype=np.float64)
    out_v[order] = q_ranked
    q[valid] = out_v
    return q


def _fast_auroc_matrix(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact AUROC for every column of X [N, D] against binary y [N] using rank-sum."""
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.full(X.shape[1], np.nan, dtype=np.float64)
    # Vectorized column-wise ranking via scipy.stats.rankdata
    ranks = stats.rankdata(X, axis=0)
    sum_r1 = ranks[y].sum(axis=0)
    return (sum_r1 - n1 * (n1 + 1) / 2.0) / float(n1 * n0)


def _fast_point_biserial(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Pearson / point-biserial r and two-sided t-test p-value across columns."""
    y_f = np.asarray(y, dtype=np.float64)
    n = len(y_f)
    if n < 3:
        return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    yc = y_f - y_f.mean()
    yn = float(np.sqrt(np.sum(yc * yc)))
    if yn == 0.0:
        return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)

    Xf = X.astype(np.float64, copy=False)
    xm = Xf.mean(axis=0)
    xc = Xf - xm
    xn = np.sqrt(np.sum(xc * xc, axis=0))
    cov = yc @ xc
    r = np.zeros(X.shape[1], dtype=np.float64)
    nz = xn > 1e-12
    r[nz] = np.clip(cov[nz] / (yn * xn[nz]), -0.999999999, 0.999999999)
    df = n - 2
    t_stat = np.zeros_like(r)
    t_stat[nz] = r[nz] * np.sqrt(df / np.maximum(1.0 - r[nz] ** 2, 1e-15))
    p = np.ones_like(r)
    p[nz] = 2.0 * stats.t.sf(np.abs(t_stat[nz]), df=df)
    return r, p


@torch.inference_mode()
def stage_audit_and_screen(
    local_dir: Path,
    summary_dir: Path,
    ckpt_path: Path,
    device: str,
    smoke_test: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Stage 3: Downstream fidelity audit (with zero-ablation CE recovery), sigma_active, and M3B screen."""
    print("=== Phase 2A Stage 3: Fidelity Audit, sigma_active Calibration & M3B Screen ===", flush=True)
    progen, preparer, fp_start = load_progen3(device)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sae = build_screening_sae(ck["config"]).to(device).eval()
    sae.load_state_dict(ck["model_state_dict"])
    input_mean = ck["input_mean"].to(device=device, dtype=torch.float32)
    input_std = ck["input_std"].to(device=device, dtype=torch.float32)

    cohorts = build_non_reserved_validation_cohorts()
    if smoke_test:
        cohorts = {k: v.head(8).reset_index(drop=True) for k, v in cohorts.items()}

    # Running accumulators for per-latent sigma_active on all 512 validation proteins
    val_active_count = torch.zeros(D_SAE, device=device, dtype=torch.long)
    val_active_sum = torch.zeros(D_SAE, device=device, dtype=torch.float64)
    val_active_sq_sum = torch.zeros(D_SAE, device=device, dtype=torch.float64)
    val_total_tokens = 0

    s1a_active_count = torch.zeros(D_SAE, device=device, dtype=torch.long)
    s1a_active_sum = torch.zeros(D_SAE, device=device, dtype=torch.float64)
    s1a_active_sq_sum = torch.zeros(D_SAE, device=device, dtype=torch.float64)
    s1a_total_tokens = 0

    firing_by_cohort: dict[str, torch.Tensor] = {
        cname: torch.zeros(D_SAE, device=device, dtype=torch.long) for cname in cohorts
    }
    tokens_by_cohort: dict[str, int] = {cname: 0 for cname in cohorts}

    max_id_logit_diff = 0.0
    max_zero_delta_hidden_diff = 0.0
    max_zero_delta_logit_diff = 0.0
    hook_boundary_passed = False
    per_protein_rows: list[dict[str, Any]] = []
    patch_modes = ("full_sequence_patch", "residue_only_patch")

    dev = torch.device(device)
    for cname, cdf in cohorts.items():
        for row_idx, row in cdf.iterrows():
            seq = row["sequence"]
            batch = preparer.get_batch_kwargs([seq], device=dev, reverse=False)
            if not hook_boundary_passed:
                with capture_boundaries(progen) as observed:
                    outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
                boundaries = audit_boundaries(progen, outputs, observed, HIDDEN_INDEX_L4)
                if not all(r["passed"] for r in boundaries):
                    raise RuntimeError("Live hidden_index=4 hook equivalence failed")
                hook_boundary_passed = True
            else:
                outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)

            hidden = get_hidden_state_by_index(outputs, HIDDEN_INDEX_L4)
            mask = clm_residue_mask(torch.arange(hidden.shape[1], device=dev)[None], len(seq))

            # Exact identity-patch check on first 16 proteins per cohort
            if row_idx < 16:
                id_logits = forward_with_replaced_hidden_index(progen, batch, HIDDEN_INDEX_L4, hidden)
                id_diff = float((outputs.logits.float() - id_logits.float()).abs().max())
                max_id_logit_diff = max(max_id_logit_diff, id_diff)
                if id_diff > 1e-6:
                    raise RuntimeError(f"Identity patch failed on {row['accession']}: {id_diff}")

                h_zero_d, h_diff = compute_additive_zero_delta_hidden(hidden, sae, input_mean, input_std)
                zd_logits = forward_with_replaced_hidden_index(progen, batch, HIDDEN_INDEX_L4, h_zero_d)
                zd_diff = float((outputs.logits.float() - zd_logits.float()).abs().max())
                max_zero_delta_hidden_diff = max(max_zero_delta_hidden_diff, h_diff)
                max_zero_delta_logit_diff = max(max_zero_delta_logit_diff, zd_diff)
                if h_diff > 1e-7 or zd_diff > 1e-6:
                    raise RuntimeError(f"Zero-delta additive invariant failed: h={h_diff}, logit={zd_diff}")

            # Zero-ablation baseline for CE loss recovered
            zero_hidden = torch.zeros_like(hidden)
            zero_logits = forward_with_replaced_hidden_index(progen, batch, HIDDEN_INDEX_L4, zero_hidden)
            zero_beh, _ = behavior_metrics(outputs.logits, zero_logits, batch["labels"], mask)

            for pmode in patch_modes:
                h_patched, z_all = apply_sae_reconstruction_patch(
                    hidden, sae, input_mean, input_std, mask, patch_mode=pmode
                )
                patched_logits = forward_with_replaced_hidden_index(progen, batch, HIDDEN_INDEX_L4, h_patched)
                beh, _ = behavior_metrics(outputs.logits, patched_logits, batch["labels"], mask)
                rep, _ = representation_metrics(hidden, h_patched, mask)

                z_res = z_all[mask.reshape(-1)]
                active = z_res > 0
                if pmode == "full_sequence_patch":
                    firing_by_cohort[cname] += active.sum(dim=0)
                    tokens_by_cohort[cname] += int(len(z_res))

                    # Update sigma_active stats
                    z_f64 = z_res.double()
                    a_cnt = active.sum(dim=0)
                    a_sum = z_f64.sum(dim=0)
                    a_sq = (z_f64 * z_f64).sum(dim=0)
                    val_active_count += a_cnt
                    val_active_sum += a_sum
                    val_active_sq_sum += a_sq
                    val_total_tokens += int(len(z_res))
                    if cname == "s1a_val_256":
                        s1a_active_count += a_cnt
                        s1a_active_sum += a_sum
                        s1a_active_sq_sum += a_sq
                        s1a_total_tokens += int(len(z_res))

                ce_denom = zero_beh["patched_nll"] - beh["base_nll"]
                ce_rec = 1.0 - (beh["patched_nll"] - beh["base_nll"]) / ce_denom if ce_denom > 1e-8 else float("nan")
                per_protein_rows.append(
                    {
                        "cohort": cname,
                        "patch_mode": pmode,
                        "accession": row["accession"],
                        "cluster_id": row["cluster_id"],
                        "seq_len": int(len(seq)),
                        "mean_l0": float(active.sum(dim=-1).float().mean()),
                        "zero_ablation_nll": float(zero_beh["patched_nll"]),
                        "ce_loss_recovered": float(ce_rec),
                        **beh,
                        **rep,
                    }
                )

    fp_end = backbone_fingerprint(progen)
    if fp_end != fp_start:
        raise RuntimeError("Backbone fingerprint mutated during audit!")

    # Finalize per-latent sigma_active tensor and save compactly alongside checkpoint
    def _finalize_sigma(cnt: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, total_tok: int) -> dict[str, torch.Tensor]:
        cnt_f = cnt.double()
        active_rate = cnt_f / max(total_tok, 1)
        mean_act = torch.where(cnt > 0, s1 / cnt_f.clamp_min(1.0), torch.zeros_like(s1))
        var_act = torch.where(cnt > 1, (s2 / cnt_f.clamp_min(1.0)) - mean_act * mean_act, torch.zeros_like(s1))
        sigma_act = torch.sqrt(var_act.clamp_min(0.0))
        return {
            "active_count": cnt.cpu(),
            "active_rate": active_rate.float().cpu(),
            "mean_active": mean_act.float().cpu(),
            "sigma_active": sigma_act.float().cpu(),
            "total_tokens": int(total_tok),
        }

    sigma_all = _finalize_sigma(val_active_count, val_active_sum, val_active_sq_sum, val_total_tokens)
    sigma_s1a = _finalize_sigma(s1a_active_count, s1a_active_sum, s1a_active_sq_sum, s1a_total_tokens)
    sigma_path = ckpt_path.parent / "l4_latent_sigma_active.pt"
    torch.save(
        {
            "hidden_index": HIDDEN_INDEX_L4,
            "checkpoint_path": str(ckpt_path),
            "combined_val_512": sigma_all,
            "s1a_val_256": sigma_s1a,
        },
        sigma_path,
    )
    print(
        f"Saved Layer 4 sigma_active calibration to {sigma_path} | "
        f"val512 active latents={(sigma_all['active_count'] > 0).sum().item():,}/{D_SAE:,} "
        f"({float((sigma_all['active_count'] > 0).float().mean()):.4%})",
        flush=True,
    )

    # Aggregate fidelity scorecard + Layer 6 seed 137 comparison
    pp_df = pd.DataFrame(per_protein_rows)
    rng = np.random.default_rng(42)
    n_boot = 200 if smoke_test else 2000

    l6_df = pd.read_csv(L6_FIDELITY_CSV)
    l6_s137 = l6_df[l6_df["model"] == "m2a_s1a10_seed137"]

    cohort_summaries: dict[str, Any] = {}
    for cname in cohorts:
        cohort_summaries[cname] = {}
        counts = firing_by_cohort[cname].cpu().numpy()
        div = dictionary_diversity_from_counts(counts)
        for pmode in patch_modes:
            sub = pp_df[(pp_df["cohort"] == cname) & (pp_df["patch_mode"] == pmode)].sort_values("accession")
            rel = sub["relative_nll_degradation_pct"].to_numpy()
            kl = sub["kl_base_to_patched"].to_numpy()
            top1 = sub["top1_agreement"].to_numpy()
            bidx = rng.integers(len(sub), size=(n_boot, len(sub)))
            base_m = float(sub["base_nll"].mean())
            patch_m = float(sub["patched_nll"].mean())
            zero_m = float(sub["zero_ablation_nll"].mean())
            ce_rec_corpus = 1.0 - (patch_m - base_m) / max(zero_m - base_m, 1e-8)

            l6_match = l6_s137[(l6_s137["cohort"] == cname) & (l6_s137["patch_mode"] == pmode)]
            l6_ref = {}
            if len(l6_match) == 1:
                r6 = l6_match.iloc[0]
                l6_ref = {
                    "base_nll_mean": float(r6["base_nll_mean"]),
                    "patched_nll_mean": float(r6["patched_nll_mean"]),
                    "delta_nll_mean": float(r6["delta_nll_mean"]),
                    "relative_delta_nll_pct_mean": float(r6["relative_delta_nll_pct_mean"]),
                    "kl_mean": float(r6["kl_mean"]),
                    "top1_agreement_mean": float(r6["top1_agreement_mean"]),
                    "explained_variance_mean": float(r6["explained_variance_mean"]),
                    "reconstruction_cosine_mean": float(r6["reconstruction_cosine_mean"]),
                    "val_dictionary_utilization": float(r6["val_dictionary_utilization"]),
                    "test_s1a70_dead_fraction": float(r6["test_s1a70_dead_fraction"]),
                }

            cohort_summaries[cname][pmode] = {
                "n_sequences": int(len(sub)),
                "n_valid_residue_tokens": int(tokens_by_cohort[cname]),
                "base_nll_mean": base_m,
                "patched_nll_mean": patch_m,
                "zero_ablation_nll_mean": zero_m,
                "delta_nll_mean": float(sub["delta_nll"].mean()),
                "ce_loss_recovered_corpus": float(ce_rec_corpus),
                "ce_loss_recovered_protein_mean": float(sub["ce_loss_recovered"].mean()),
                "relative_delta_nll_pct_mean": float(rel.mean()),
                "relative_delta_nll_pct_ci_low": float(np.quantile(rel[bidx].mean(axis=1), 0.025)),
                "relative_delta_nll_pct_ci_high": float(np.quantile(rel[bidx].mean(axis=1), 0.975)),
                "kl_mean": float(kl.mean()),
                "kl_ci_low": float(np.quantile(kl[bidx].mean(axis=1), 0.025)),
                "kl_ci_high": float(np.quantile(kl[bidx].mean(axis=1), 0.975)),
                "top1_agreement_mean": float(top1.mean()),
                "explained_variance_mean": float(sub["explained_variance"].mean()),
                "nmse_mean": float(sub["nmse"].mean()),
                "reconstruction_cosine_mean": float(sub["reconstruction_cosine"].mean()),
                "mean_l0": float(sub["mean_l0"].mean()),
                "val_dictionary_utilization": float(div["utilization"]),
                "val_dead_fraction": float(1.0 - div["utilization"]),
                "val_inv_simpson_d_eff": float(div["inverse_simpson_effective_dict_size"]),
                "layer6_seed137_reference": l6_ref,
            }

    # =========================================================================
    # Fast M3B S1A & Tryp-vs-Chym Screen (Zero overlap with s1a70_val / reserved)
    # =========================================================================
    print("--- Running Fast M3B S1A & Tryp-vs-Chym (D189 vs S/G/M/A189) Screen ---", flush=True)
    df_s1a = pd.read_csv(PROSPECTIVE_DIR / "prospective_s1a.csv")
    df_s8 = pd.read_csv(PROSPECTIVE_DIR / "prospective_s8.csv")
    df_bg = pd.read_csv(PROSPECTIVE_DIR / "prospective_bg_matched.csv")

    # Explicitly assert 0 accession overlap against s1a70_val (which contains the untouched 368 reserved cohort)
    val_accs = set(pd.read_csv(S1A70_VAL_CSV, usecols=["accession"])["accession"])
    prosp_accs = set(df_s1a["accession"]) | set(df_s8["accession"]) | set(df_bg["accession"])
    if len(val_accs & prosp_accs) != 0:
        raise RuntimeError(f"M3B prospective cohorts overlap s1a70_val: {len(val_accs & prosp_accs)} accessions")

    if smoke_test:
        df_s1a = df_s1a.head(16).reset_index(drop=True)
        df_s8 = df_s8.head(12).reset_index(drop=True)
        df_bg = df_bg.head(12).reset_index(drop=True)

    all_m3b = pd.concat(
        [
            df_s1a.assign(m3b_group="S1A", is_s1a=1),
            df_s8.assign(m3b_group="S8", is_s1a=0),
            df_bg.assign(m3b_group="BG", is_s1a=0),
        ],
        ignore_index=True,
    )
    n_m3b = len(all_m3b)
    seq_max_mat = np.zeros((n_m3b, D_SAE), dtype=np.float32)

    # For S1A proteins with aligned Cutpoint 2 (184..195) and D189 vs S/G/M/A189 label
    tc_rows_meta: list[dict[str, Any]] = []
    tc_win_max_list: list[np.ndarray] = []
    tc_peak_offset_list: list[np.ndarray] = []

    for idx, row in all_m3b.iterrows():
        seq = row["sequence"]
        batch = preparer.get_batch_kwargs([seq], device=dev, reverse=False)
        outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h4 = get_hidden_state_by_index(outputs, HIDDEN_INDEX_L4)[0, 2:-2]  # [L, 384]
        x = (h4.float() - input_mean) / input_std
        z = sae(x)["z"]  # [L, 32768]
        seq_max_mat[idx] = z.max(dim=0).values.cpu().numpy()

        if row["m3b_group"] == "S1A":
            anc = _align_p00760_anchors(seq)
            if anc is not None and anc["aa_189"] in {"D", "S", "G", "M", "A"}:
                lo, hi = anc["pos_184"], anc["pos_195"]
                z_win = z[lo : hi + 1]  # [W, 32768]
                w_max, w_arg = z_win.max(dim=0)
                tc_win_max_list.append(w_max.cpu().numpy())
                # Relative offset from pos 184 (approx chymotrypsinogen 184 + offset)
                tc_peak_offset_list.append(w_arg.cpu().numpy().astype(np.int16))
                tc_rows_meta.append(
                    {
                        "accession": row["accession"],
                        "aa_189": anc["aa_189"],
                        "is_d189": int(anc["aa_189"] == "D"),
                        "win_len": int(hi - lo + 1),
                    }
                )

    y_s1a = all_m3b["is_s1a"].to_numpy(dtype=np.int8)
    s1a_auroc = _fast_auroc_matrix(seq_max_mat, y_s1a)
    s1a_r, s1a_p = _fast_point_biserial(seq_max_mat, y_s1a)
    s1a_q = _bh_fdr(s1a_p)
    mean_s1a = seq_max_mat[y_s1a == 1].mean(axis=0)
    mean_non_s1a = seq_max_mat[y_s1a == 0].mean(axis=0)

    tc_df = pd.DataFrame(tc_rows_meta)
    tc_mat = np.vstack(tc_win_max_list) if tc_win_max_list else np.zeros((0, D_SAE), dtype=np.float32)
    tc_offs = np.vstack(tc_peak_offset_list) if tc_peak_offset_list else np.zeros((0, D_SAE), dtype=np.int16)
    y_d189 = tc_df["is_d189"].to_numpy(dtype=np.int8) if len(tc_df) else np.array([], dtype=np.int8)
    n_d189 = int((y_d189 == 1).sum())
    n_sgma189 = int((y_d189 == 0).sum())

    if n_d189 >= 3 and n_sgma189 >= 3:
        d189_auroc = _fast_auroc_matrix(tc_mat, y_d189)
        d189_r, d189_p = _fast_point_biserial(tc_mat, y_d189)
        d189_q = _bh_fdr(d189_p)
        mean_d189 = tc_mat[y_d189 == 1].mean(axis=0)
        mean_sgma189 = tc_mat[y_d189 == 0].mean(axis=0)
    else:
        d189_auroc = np.full(D_SAE, np.nan)
        d189_r = np.full(D_SAE, np.nan)
        d189_p = np.full(D_SAE, np.nan)
        d189_q = np.full(D_SAE, np.nan)
        mean_d189 = np.full(D_SAE, np.nan)
        mean_sgma189 = np.full(D_SAE, np.nan)

    # Export compact screen summary stats for volcano plotting + top 50 candidates
    sigma_all_np = sigma_all["sigma_active"].numpy()
    active_rate_np = sigma_all["active_rate"].numpy()

    # Select top 25 S1A-selective (by AUROC then r) + top 25 D189-vs-S/G/M/A189 (by |r| then |AUROC-0.5|)
    s1a_order = np.lexsort((-s1a_r, -s1a_auroc))
    d189_abs_r = np.where(np.isfinite(d189_r), np.abs(d189_r), -1.0)
    d189_order = np.argsort(-d189_abs_r)

    chosen: list[tuple[int, str]] = []
    seen: set[int] = set()
    for fid in s1a_order:
        fid_i = int(fid)
        if fid_i not in seen:
            chosen.append((fid_i, "top_s1a_selective"))
            seen.add(fid_i)
        if len(chosen) >= 25:
            break
    for fid in d189_order:
        fid_i = int(fid)
        if fid_i not in seen:
            chosen.append((fid_i, "top_tryp_vs_chym_active_site"))
            seen.add(fid_i)
        if len(chosen) >= 50:
            break

    cand_rows: list[dict[str, Any]] = []
    for rank_i, (fid, cat) in enumerate(chosen, start=1):
        # Modal peak offset inside Cutpoint 2 (184..195) among active S1A proteins
        if len(tc_mat) > 0:
            act_mask = tc_mat[:, fid] > 0
            if act_mask.any():
                vals, cnts = np.unique(tc_offs[act_mask, fid], return_counts=True)
                modal_chym_pos = int(184 + vals[int(np.argmax(cnts))])
            else:
                modal_chym_pos = -1
        else:
            modal_chym_pos = -1

        cand_rows.append(
            {
                "rank": rank_i,
                "selection_category": cat,
                "latent_id": int(fid),
                "hidden_index": HIDDEN_INDEX_L4,
                "s1a_auroc": float(s1a_auroc[fid]),
                "s1a_point_biserial_r": float(s1a_r[fid]),
                "s1a_p_value": float(s1a_p[fid]),
                "s1a_q_value_bh": float(s1a_q[fid]),
                "s1a_mean_max_act": float(mean_s1a[fid]),
                "non_s1a_mean_max_act": float(mean_non_s1a[fid]),
                "d189_vs_sgma189_auroc": float(d189_auroc[fid]),
                "d189_vs_sgma189_r": float(d189_r[fid]),
                "d189_vs_sgma189_p": float(d189_p[fid]),
                "d189_vs_sgma189_q_bh": float(d189_q[fid]),
                "d189_direction": "D189_trypsin" if d189_r[fid] >= 0 else "SGMA189_chymotrypsin",
                "d189_mean_win_max": float(mean_d189[fid]),
                "sgma189_mean_win_max": float(mean_sgma189[fid]),
                "modal_peak_chym_pos_184_195": modal_chym_pos,
                "val512_active_rate": float(active_rate_np[fid]),
                "val512_sigma_active": float(sigma_all_np[fid]),
            }
        )

    cand_df = pd.DataFrame(cand_rows)
    cand_csv = summary_dir / "l4_m3b_s1a_top_candidates.csv"
    cand_df.to_csv(cand_csv, index=False)

    # Also save full screen arrays locally (gitignored) for volcano plotting
    np.savez_compressed(
        local_dir / "l4_m3b_screen_arrays.npz",
        s1a_auroc=s1a_auroc.astype(np.float32),
        s1a_r=s1a_r.astype(np.float32),
        s1a_q=s1a_q.astype(np.float32),
        d189_auroc=d189_auroc.astype(np.float32),
        d189_r=d189_r.astype(np.float32),
        d189_p=d189_p.astype(np.float32),
        d189_q=d189_q.astype(np.float32),
    )

    train_firing = ck.get("training_firing_counts")
    train_cum_util = float((train_firing > 0).float().mean()) if train_firing is not None else float("nan")
    train_dead_frac = 1.0 - train_cum_util if math.isfinite(train_cum_util) else float("nan")
    val512_util = float((sigma_all["active_count"] > 0).float().mean())

    scorecard = {
        "experiment": "phase2a_l4_sae_seed137",
        "date": datetime.date.today().isoformat(),
        "status": "SMOKE_TEST" if smoke_test else "COMPLETE",
        "reserved_cohort_opened": False,
        "hidden_index": HIDDEN_INDEX_L4,
        "model_name": PROGEN3_MODEL_ID,
        "model_revision": PROGEN3_REVISION,
        "backbone_fingerprint": fp_start,
        "config": ck["config"],
        "tokens_processed": int(ck["tokens_processed"]),
        "optimizer_steps": int(ck["step"]),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "sigma_active_path": str(sigma_path),
        "invariants": {
            "hook_boundary_equivalence_passed": hook_boundary_passed,
            "identity_patch_max_abs_logit_diff": max_id_logit_diff,
            "additive_zero_delta_max_abs_hidden_diff": max_zero_delta_hidden_diff,
            "additive_zero_delta_max_abs_logit_diff": max_zero_delta_logit_diff,
            "backbone_preserved": True,
        },
        "dictionary_health": {
            "d_sae": D_SAE,
            "train_cumulative_utilization": train_cum_util,
            "train_cumulative_dead_fraction": train_dead_frac,
            "val512_utilization": val512_util,
            "val512_dead_fraction": 1.0 - val512_util,
            "dead_latent_rate_below_1pct_target": bool(train_dead_frac < 0.01),
            "val512_sigma_active_median": float(np.median(sigma_all_np[sigma_all_np > 0])) if (sigma_all_np > 0).any() else 0.0,
            "val512_sigma_active_p95": float(np.quantile(sigma_all_np[sigma_all_np > 0], 0.95)) if (sigma_all_np > 0).any() else 0.0,
        },
        "cohorts": cohort_summaries,
        "m3b_screen": {
            "n_s1a": int(len(df_s1a)),
            "n_s8": int(len(df_s8)),
            "n_bg": int(len(df_bg)),
            "n_s1a_aligned_189_d_vs_sgma": int(len(tc_df)),
            "n_d189_trypsin": n_d189,
            "n_sgma189_chymotrypsin": n_sgma189,
            "n_s1a_significant_q01": int(np.sum(np.isfinite(s1a_q) & (s1a_q < 0.01) & (s1a_r > 0))),
            "n_s1a_auroc_ge_090": int(np.sum(np.isfinite(s1a_auroc) & (s1a_auroc >= 0.90))),
            "n_d189_significant_q05": int(np.sum(np.isfinite(d189_q) & (d189_q < 0.05))),
            "n_d189_significant_q01": int(np.sum(np.isfinite(d189_q) & (d189_q < 0.01))),
            "top_s1a_latent": int(s1a_order[0]),
            "top_s1a_auroc": float(s1a_auroc[s1a_order[0]]),
            "top_d189_latent": int(d189_order[0]),
            "top_d189_r": float(d189_r[d189_order[0]]),
            "top_d189_auroc": float(d189_auroc[d189_order[0]]),
            "top_d189_q_bh": float(d189_q[d189_order[0]]),
        },
    }

    scorecard_path = summary_dir / "l4_sae_fidelity_scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2))
    print(f"Saved fidelity scorecard to {scorecard_path}", flush=True)
    print(f"Saved top 50 M3B candidates to {cand_csv}", flush=True)
    return scorecard, cand_df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["extract", "train", "audit", "all"], default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--s1a-fraction", type=float, default=0.10)
    p.add_argument("--token-budget", type=int, default=268_435_456)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--local-dir", type=Path, default=Path("results/20261226/phase2a_l4_sae"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/phase2a_l4_sae"))
    args = p.parse_args()

    if args.smoke_test:
        args.local_dir = Path("/tmp/phase2a_l4_smoke")
        args.summary_dir = Path("/tmp/phase2a_l4_smoke/summaries")
        args.token_budget = 16_384

    args.local_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2A Preflight: GPU, Protected Artifacts & Split Disjointness ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_protected_artifacts_untouched()
    disjoint = verify_split_disjointness()
    print(
        f"Host={_cmd_out(['hostname'])} | GPU={gpu_info['torch_device_name']} "
        f"| CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']} "
        f"| reserved_368_files_opened={disjoint['reserved_368_files_opened']}",
        flush=True,
    )

    extract_manifest_path = args.local_dir / "pools" / "l4_extraction_manifest.json"
    ckpt_path = args.local_dir / "l4_s1a10_fullseq_auxk_seed137" / f"milestone_{args.token_budget}.pt"

    if args.stage in {"extract", "all"}:
        extract_manifest = stage_extract(args.local_dir, args.device, args.s1a_fraction, args.smoke_test)
    else:
        extract_manifest = json.loads(extract_manifest_path.read_text())

    if args.stage in {"train", "all"}:
        ckpt_path, _ = stage_train(
            args.local_dir, args.summary_dir, extract_manifest, args.device, args.s1a_fraction, args.token_budget, args.smoke_test
        )

    if args.stage in {"audit", "all"}:
        scorecard, _ = stage_audit_and_screen(
            args.local_dir, args.summary_dir, ckpt_path, args.device, args.smoke_test
        )
        # Re-verify protected artifacts post-run
        protected_post = verify_all_protected_artifacts_untouched()
        scorecard["protected_artifacts_untouched_pre"] = True
        scorecard["protected_artifacts_untouched_post"] = True
        scorecard["split_disjointness"] = disjoint
        scorecard["gpu_info"] = gpu_info
        (args.summary_dir / "l4_sae_fidelity_scorecard.json").write_text(json.dumps(scorecard, indent=2))
        print("All protected Layer 6 artifacts verified untouched post-run.", flush=True)


if __name__ == "__main__":
    main()
