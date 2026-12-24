"""Reusable in-distribution residue-only SAE training and behavioral fidelity evaluation.

Enforces Path B Stage 2 guardrails:
1. Strict residue-only [2:-2] token slicing using verified .pt sequence boundaries
   (excluding the 4 special tokens per sequence: [BOS, 1, ..., 2, EOS]).
2. Dedicated new residue-only normalization tensor computed solely on s1a70_train
   (never modifying the frozen benign-only normalization tensor).
3. Non-reserved validation cohorts drawn strictly from s1a70_test (0 overlap with
   s1a70_train, 0 overlap with s1a70_val, and guaranteed 0 overlap with the
   untouched 368-protein reserved confirmation cohort).
4. Explicit separation of residue-only reconstruction patching vs full-sequence
   reconstruction patching, plus exact identity and zero-delta additive steering
   invariant verification.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.fidelity_metrics import behavior_metrics, representation_metrics
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.representation_validation import audit_boundaries, capture_boundaries
from scripts.evaluate_reconstruction import (
    ProGen3BatchPreparer,
    ProGen3ForCausalLM,
    forward_with_replaced_hidden_index,
    get_hidden_state_by_index,
)
from topk_sae.dataset.indexed_cache import CoverageSampler
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.training import atomic_checkpoint


FROZEN_TRIAL140_CHECKPOINT = Path(
    "results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt"
)
FROZEN_TRIAL140_SHA256 = (
    "abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15"
)
FROZEN_BENIGN_NORM_PATH = Path("results/20261210/sprint4/data/normalization.pt")
FROZEN_BENIGN_NORM_SHA256 = (
    "6bf6d06cbb50db4d98c10e817ffb5ed2c7ff4870023abf690e64c1eccf078fc5"
)
CANONICAL_BENIGN_VAL_COHORT = Path("results/20261210/sprint4/data/validation_cohort.csv")

TRIAL140_MATCHED_CONFIG: dict[str, Any] = {
    "architecture": "topk",
    "d_in": 384,
    "d_sae": 32768,
    "k": 32,
    "lr": 0.0006428410581165242,
    "batch_size": 4096,
    "training_objective": "reconstruction",
    "seed": 42,
    "data_seed": 42,
    "learning_rate_schedule": "constant",
    "weight_decay": 1.0790824772585708e-05,
    "expansion_ratio": 32768 / 384,
    "hidden_index": 6,
    "token_processing_policy": "residue_only_[2:-2]",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_artifacts_untouched() -> dict[str, Any]:
    """Verify frozen Trial 140 checkpoint and benign normalization tensor hashes."""
    t140_sha = sha256_file(FROZEN_TRIAL140_CHECKPOINT)
    norm_sha = sha256_file(FROZEN_BENIGN_NORM_PATH)
    if t140_sha != FROZEN_TRIAL140_SHA256:
        raise RuntimeError(
            f"Frozen Trial 140 checksum mismatch: {t140_sha} != {FROZEN_TRIAL140_SHA256}"
        )
    if norm_sha != FROZEN_BENIGN_NORM_SHA256:
        raise RuntimeError(
            f"Frozen benign normalization checksum mismatch: {norm_sha} != {FROZEN_BENIGN_NORM_SHA256}"
        )
    return {
        "trial_140_checkpoint_sha256": t140_sha,
        "trial_140_untouched": True,
        "benign_normalization_sha256": norm_sha,
        "benign_normalization_untouched": True,
    }


def verify_split_disjointness(
    train_csv: Path = Path("data/processed/s1a70/s1a70_train.csv"),
    val_csv: Path = Path("data/processed/s1a70/s1a70_val.csv"),
    test_csv: Path = Path("data/processed/s1a70/s1a70_test.csv"),
) -> dict[str, Any]:
    """Programmatically verify zero accession/sequence/cluster overlap across splits.

    Because the 368-protein reserved confirmation cohort is a verified subset of
    s1a70_val, zero overlap of s1a70_train and s1a70_test with s1a70_val
    mathematically guarantees zero overlap with the reserved confirmation cohort
    without opening any reserved outcome file.
    """
    tr = pd.read_csv(train_csv, usecols=["accession", "sequence", "cluster_id", "class_label"])
    va = pd.read_csv(val_csv, usecols=["accession", "sequence", "cluster_id", "class_label"])
    te = pd.read_csv(test_csv, usecols=["accession", "sequence", "cluster_id", "class_label"])

    def _pair(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, int]:
        return {
            "accession_overlap": len(set(a["accession"]) & set(b["accession"])),
            "exact_sequence_overlap": len(set(a["sequence"]) & set(b["sequence"])),
            "cluster_id_overlap": len(set(a["cluster_id"]) & set(b["cluster_id"])),
        }

    tr_va = _pair(tr, va)
    te_va = _pair(te, va)
    tr_te = _pair(tr, te)
    for name, d in [("train_vs_val", tr_va), ("test_vs_val", te_va), ("train_vs_test", tr_te)]:
        if any(v != 0 for v in d.values()):
            raise RuntimeError(f"Non-zero split overlap detected in {name}: {d}")

    return {
        "reserved_368_files_opened": False,
        "train_vs_val": tr_va,
        "test_vs_val": te_va,
        "train_vs_test": tr_te,
        "zero_reserved_overlap_guaranteed": True,
    }


def extract_residue_only_mask(lengths: np.ndarray, expected_seq_lens: np.ndarray) -> np.ndarray:
    """Build exact boolean mask selecting strictly [2:-2] residue tokens per sequence.

    Verifies that every sequence has exactly expected_seq_len + 4 tokens in the
    raw .pt activation tensor ([BOS, 1, <residues>, 2, EOS]).
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    expected_seq_lens = np.asarray(expected_seq_lens, dtype=np.int64)
    if len(lengths) != len(expected_seq_lens):
        raise ValueError(f"Sequence count mismatch: {len(lengths)} vs {len(expected_seq_lens)}")
    if not np.array_equal(lengths, expected_seq_lens + 4):
        bad = np.where(lengths != expected_seq_lens + 4)[0][:5]
        raise ValueError(
            f"Special-token boundary mismatch at indices {bad.tolist()}: "
            f"raw_len={lengths[bad].tolist()} vs seq_len+4={(expected_seq_lens[bad] + 4).tolist()}"
        )
    total_tokens = int(lengths.sum())
    mask = np.ones(total_tokens, dtype=bool)
    stops = np.cumsum(lengths)
    starts = np.empty_like(stops)
    starts[0] = 0
    starts[1:] = stops[:-1]
    # Exclude [0, 1] and [L-2, L-1] for every sequence
    mask[starts] = False
    mask[starts + 1] = False
    mask[stops - 2] = False
    mask[stops - 1] = False
    n_expected_residues = int(expected_seq_lens.sum())
    if int(mask.sum()) != n_expected_residues:
        raise RuntimeError(f"Mask residue count {int(mask.sum())} != expected {n_expected_residues}")
    return mask


def load_residue_activations_from_pt(
    pt_path: Path,
    csv_path: Path,
    expected_hidden_index: int = 6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load strictly [2:-2] residue activations (float16) using verified .pt boundaries."""
    df = pd.read_csv(csv_path, usecols=["accession", "sequence", "class_label", "cluster_id"])
    expected_lens = df["sequence"].str.len().to_numpy(dtype=np.int64)

    raw = torch.load(pt_path, map_location="cpu", mmap=True, weights_only=False)
    if int(raw["hidden_index"]) != expected_hidden_index:
        raise ValueError(f"Expected hidden_index={expected_hidden_index}, got {raw['hidden_index']}")
    if raw.get("model_name") != "Profluent-Bio/progen3-112m":
        raise ValueError(f"Unexpected model_name: {raw.get('model_name')}")

    lengths = raw["lengths"].numpy().astype(np.int64)
    mask = extract_residue_only_mask(lengths, expected_lens)

    acts_raw = raw["activations"]  # float16 [N_total, 384]
    if acts_raw.shape[0] != len(mask) or acts_raw.shape[1] != 384:
        raise ValueError(f"Unexpected activations shape: {tuple(acts_raw.shape)}")

    # Verify token_positions match [0..L-1] on head and tail sequences
    seq_offsets = np.r_[0, np.cumsum(lengths)]
    for check_sid in [0, len(lengths) // 2, len(lengths) - 1]:
        a, b = int(seq_offsets[check_sid]), int(seq_offsets[check_sid + 1])
        pos = raw["token_positions"][a:b]
        if not torch.equal(pos, torch.arange(b - a, dtype=pos.dtype)):
            raise ValueError(f"token_positions mismatch at sequence {check_sid}")
        if not torch.all(raw["sequence_ids"][a:b] == check_sid):
            raise ValueError(f"sequence_ids mismatch at sequence {check_sid}")

    # Copy strictly residue rows into contiguous float16 numpy array in chunks to bound peak RAM
    n_res = int(mask.sum())
    residues = np.empty((n_res, 384), dtype=np.float16)
    chunk_size = 500_000
    write_pos = 0
    for start in range(0, len(mask), chunk_size):
        end = min(start + chunk_size, len(mask))
        sub_mask = mask[start:end]
        k = int(sub_mask.sum())
        if k > 0:
            chunk_np = acts_raw[start:end].numpy()
            residues[write_pos : write_pos + k] = chunk_np[sub_mask]
            write_pos += k
    if write_pos != n_res:
        raise RuntimeError(f"Wrote {write_pos} residue rows, expected {n_res}")

    # Build per-residue class label array (0=BG, 1=S1A) for diagnostics
    res_class = np.repeat(df["class_label"].to_numpy(dtype=np.int8), expected_lens)
    meta = {
        "pt_path": str(pt_path),
        "csv_path": str(csv_path),
        "hidden_index": int(raw["hidden_index"]),
        "n_sequences": int(len(df)),
        "n_clusters": int(df["cluster_id"].nunique()),
        "n_total_tokens_with_specials": int(len(mask)),
        "n_special_tokens_excluded": int(len(mask) - n_res),
        "n_residue_tokens": n_res,
        "s1a_residue_tokens": int((res_class == 1).sum()),
        "bg_residue_tokens": int((res_class == 0).sum()),
        "s1a_residue_fraction": float((res_class == 1).mean()),
        "token_slice": "[2:-2]",
    }
    return residues, meta


def compute_residue_normalization(
    residues_f16: np.ndarray,
    variance_floor: float = 1e-6,
    chunk_size: int = 500_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact float64 mean & std (with variance floor) over residue tokens only."""
    n = len(residues_f16)
    d = residues_f16.shape[1]
    sum_x = np.zeros(d, dtype=np.float64)
    sum_x2 = np.zeros(d, dtype=np.float64)
    for start in range(0, n, chunk_size):
        chunk = residues_f16[start : min(start + chunk_size, n)].astype(np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite activation detected in chunk [{start}:{start + len(chunk)}]")
        sum_x += chunk.sum(axis=0)
        sum_x2 += np.square(chunk).sum(axis=0)
    mean = sum_x / n
    var = np.maximum(sum_x2 / n - np.square(mean), 0.0)
    std = np.sqrt(np.maximum(var, variance_floor))
    return (
        torch.tensor(mean, dtype=torch.float32),
        torch.tensor(std, dtype=torch.float32),
    )


def dictionary_diversity_from_counts(counts: np.ndarray) -> dict[str, float]:
    """Compute utilization, dead/rare/high-freq fractions, Shannon entropy, and inverse-Simpson D_eff."""
    c = np.asarray(counts, dtype=np.float64)
    d_sae = len(c)
    total = float(c.sum())
    if total <= 0:
        return {
            "utilization": 0.0,
            "dead_fraction": 1.0,
            "rare_lt10_fraction": 1.0,
            "shannon_entropy_nats": 0.0,
            "shannon_effective_dict_size": 0.0,
            "inverse_simpson_effective_dict_size": 0.0,
            "effective_dict_fraction_of_active": 0.0,
            "top100_mass_share": 0.0,
        }
    p = c / total
    active_mask = c > 0
    n_active = int(active_mask.sum())
    p_pos = p[active_mask]
    entropy = float(-(p_pos * np.log(p_pos)).sum())
    shannon_eff = float(math.exp(entropy))
    inv_simpson = float(1.0 / float(np.square(p_pos).sum()))
    top100 = float(np.sort(p)[-min(100, d_sae) :].sum())
    return {
        "utilization": float(n_active / d_sae),
        "dead_fraction": float((c == 0).mean()),
        "rare_lt10_fraction": float((c < 10).mean()),
        "shannon_entropy_nats": entropy,
        "shannon_effective_dict_size": shannon_eff,
        "inverse_simpson_effective_dict_size": inv_simpson,
        "effective_dict_fraction_of_active": float(inv_simpson / max(n_active, 1)),
        "top100_mass_share": top100,
    }


@torch.no_grad()
def evaluate_residue_corpus_numerical(
    model: torch.nn.Module,
    residues_f16: np.ndarray,
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    device: str,
    batch_size: int = 8192,
    class_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stream exact numerical reconstruction & dictionary diversity over residue activations."""
    model.eval()
    mean_d = input_mean.to(device=device, dtype=torch.float32)
    std_d = input_std.to(device=device, dtype=torch.float32)
    d_sae = int(model.d_sae)

    firing_all = torch.zeros(d_sae, device=device, dtype=torch.long)
    firing_s1a = torch.zeros(d_sae, device=device, dtype=torch.long) if class_labels is not None else None
    firing_bg = torch.zeros(d_sae, device=device, dtype=torch.long) if class_labels is not None else None

    n = len(residues_f16)
    sse_raw = 0.0
    ss_raw = 0.0
    sse_norm = 0.0
    ss_norm = 0.0
    l0_sum = 0.0
    sum_orig = torch.zeros(384, device=device, dtype=torch.float64)
    sum_orig2 = torch.zeros(384, device=device, dtype=torch.float64)
    sum_err = torch.zeros(384, device=device, dtype=torch.float64)
    sum_err2 = torch.zeros(384, device=device, dtype=torch.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        raw_t = torch.from_numpy(np.array(residues_f16[start:end], copy=True)).to(
            device=device, dtype=torch.float32
        )
        x = (raw_t - mean_d) / std_d
        out = model(x)
        x_hat = out["x_hat"]
        raw_hat = x_hat * std_d + mean_d
        err_raw = raw_t - raw_hat
        err_norm = x - x_hat

        sse_raw += float(err_raw.square().sum())
        ss_raw += float(raw_t.square().sum())
        sse_norm += float(err_norm.square().sum())
        ss_norm += float(x.square().sum())

        sum_orig += raw_t.double().sum(dim=0)
        sum_orig2 += raw_t.double().square().sum(dim=0)
        sum_err += err_raw.double().sum(dim=0)
        sum_err2 += err_raw.double().square().sum(dim=0)

        active = out["z"] > 0
        firing_all += active.sum(dim=0)
        l0_sum += float(active.sum())
        if class_labels is not None:
            cls = torch.from_numpy(class_labels[start:end]).to(device=device)
            s1a_m = cls == 1
            bg_m = cls == 0
            if s1a_m.any():
                firing_s1a += active[s1a_m].sum(dim=0)
            if bg_m.any():
                firing_bg += active[bg_m].sum(dim=0)

    var_orig = (sum_orig2 / n - (sum_orig / n).square()).clamp_min(0.0).mean()
    var_err = (sum_err2 / n - (sum_err / n).square()).clamp_min(0.0).mean()
    ev = float(1.0 - var_err / var_orig.clamp_min(1e-12))

    counts_all = firing_all.cpu().numpy()
    div_all = dictionary_diversity_from_counts(counts_all)
    res: dict[str, Any] = {
        "n_residue_tokens": int(n),
        "raw_mse": float(sse_raw / (n * 384)),
        "raw_nmse": float(sse_raw / max(ss_raw, 1e-12)),
        "normalized_mse": float(sse_norm / (n * 384)),
        "normalized_nmse": float(sse_norm / max(ss_norm, 1e-12)),
        "explained_variance": ev,
        "mean_l0": float(l0_sum / n),
        "high_freq_ge10pct_fraction": float((counts_all / n >= 0.10).mean()),
        **div_all,
    }
    if firing_s1a is not None and firing_bg is not None:
        c_s1a = firing_s1a.cpu().numpy()
        c_bg = firing_bg.cpu().numpy()
        d_s1a = dictionary_diversity_from_counts(c_s1a)
        d_bg = dictionary_diversity_from_counts(c_bg)
        res["s1a_utilization"] = d_s1a["utilization"]
        res["s1a_inv_simpson_d_eff"] = d_s1a["inverse_simpson_effective_dict_size"]
        res["bg_utilization"] = d_bg["utilization"]
        res["bg_inv_simpson_d_eff"] = d_bg["inverse_simpson_effective_dict_size"]
        res["s1a_only_active_latents"] = int(((c_s1a > 0) & (c_bg == 0)).sum())
        res["bg_only_active_latents"] = int(((c_bg > 0) & (c_s1a == 0)).sum())
        res["shared_active_latents"] = int(((c_s1a > 0) & (c_bg > 0)).sum())

    # Sampled decoder nearest-neighbor cosine (matching EvaluationContext protocol)
    dec = torch.nn.functional.normalize(model.decoder.weight.float(), dim=0)
    chosen = torch.linspace(0, d_sae - 1, min(128, d_sae), device=device).long()
    sim = dec[:, chosen].T @ dec
    sim[torch.arange(len(chosen), device=device), chosen] = -float("inf")
    res["sampled_decoder_nearest_cosine_median"] = float(sim.max(-1).values.median())
    return res


def train_in_distribution_sae(
    train_residues_f16: np.ndarray,
    test_residues_f16: np.ndarray,
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    output_dir: Path,
    config: dict[str, Any],
    token_budget: int = 268_435_456,
    milestone_tokens: tuple[int, ...] = (33_554_432, 67_108_864, 134_217_728, 201_326_592, 268_435_456),
    checkpoint_milestones: tuple[int, ...] = (67_108_864, 134_217_728, 201_326_592, 268_435_456),
    device: str = "cuda:0",
    backbone_hash: str = "",
) -> tuple[torch.nn.Module, pd.DataFrame, dict[str, Any]]:
    """Train matched 32K TopK=32 SAE on residue-only s1a70_train activations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 42))
    data_seed = int(config.get("data_seed", 42))
    batch_size = int(config["batch_size"])

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    model = build_screening_sae(config).to(device)
    mean_d = input_mean.to(device=device, dtype=torch.float32)
    std_d = input_std.to(device=device, dtype=torch.float32)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )

    n_train = len(train_residues_f16)
    coverage = CoverageSampler(n_train, seed=data_seed)

    # Keep float16 training residues on GPU when VRAM permits (~7.24 GiB on 46 GiB L40S)
    resident_on_gpu = False
    if device.startswith("cuda"):
        x_train_tensor = torch.from_numpy(train_residues_f16).to(device=device, dtype=torch.float16)
        resident_on_gpu = True
    else:
        x_train_tensor = torch.from_numpy(train_residues_f16)

    # Fixed 16,384-token held-out test subset for fast trajectory monitoring
    rng_eval = np.random.default_rng(seed)
    test_eval_idx = rng_eval.choice(
        len(test_residues_f16), size=min(16384, len(test_residues_f16)), replace=False
    )
    test_eval_sub = test_residues_f16[test_eval_idx]

    firing = torch.zeros(model.d_sae, device=device, dtype=torch.long)
    milestone_set = set(milestone_tokens)
    ckpt_set = set(checkpoint_milestones)

    step = 0
    tokens = 0
    clipped_steps = 0
    started = time.perf_counter()
    last_print = started
    trajectory_rows: list[dict[str, Any]] = []

    hist_path = output_dir / "training_history.csv"
    hist_fields = [
        "optimizer_step",
        "tokens_processed",
        "learning_rate",
        "normalized_reconstruction_mse",
        "loss",
        "mean_l0",
        "gradient_norm",
        "unique_tokens_encountered",
        "coverage_epochs",
        "training_dictionary_utilization",
        "wall_seconds",
    ]

    model.train()
    with hist_path.open("w", newline="") as hf:
        writer = csv.DictWriter(hf, fieldnames=hist_fields)
        writer.writeheader()

        while tokens < token_budget:
            idx_np = coverage.next(batch_size)
            if resident_on_gpu:
                idx_t = torch.from_numpy(idx_np).to(device=device, non_blocking=True)
                x = x_train_tensor[idx_t].float()
            else:
                x = x_train_tensor[idx_np].to(device=device, dtype=torch.float32)
            x = (x - mean_d) / std_d

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            mse = (out["x_hat"] - x).square().mean()
            loss = mse + out["regularizer"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step + 1}: {float(loss)}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm at step {step + 1}")
            clipped_steps += int(float(grad_norm) > 1.0)
            optimizer.step()
            model.update_sparsity_controller(out["l0"])

            firing += (out["z"] > 0).sum(dim=0)
            step += 1
            tokens += batch_size

            now = time.perf_counter()
            if step == 1 or step % 512 == 0 or tokens in milestone_set or tokens >= token_budget:
                train_util = float((firing > 0).float().mean())
                rec = {
                    "optimizer_step": step,
                    "tokens_processed": tokens,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "normalized_reconstruction_mse": float(mse),
                    "loss": float(loss),
                    "mean_l0": float(out["l0"]),
                    "gradient_norm": float(grad_norm),
                    "unique_tokens_encountered": int(coverage.unique_tokens_encountered),
                    "coverage_epochs": int(coverage.epochs),
                    "training_dictionary_utilization": train_util,
                    "wall_seconds": round(now - started, 3),
                }
                writer.writerow(rec)
                if now - last_print >= 30.0 or step == 1 or tokens in milestone_set or tokens >= token_budget:
                    hf.flush()
                    print(
                        f"[Stage2 Train] step={step:,} tokens={tokens:,}/{token_budget:,} "
                        f"mse={rec['normalized_reconstruction_mse']:.5f} l0={rec['mean_l0']:.2f} "
                        f"util={train_util:.4f} epochs={coverage.epochs} wall={rec['wall_seconds']:.1f}s",
                        flush=True,
                    )
                    last_print = now

            if tokens in milestone_set or tokens >= token_budget:
                eval_m = evaluate_residue_corpus_numerical(
                    model=model,
                    residues_f16=test_eval_sub,
                    input_mean=input_mean,
                    input_std=input_std,
                    device=device,
                    batch_size=8192,
                )
                train_div = dictionary_diversity_from_counts(firing.cpu().numpy())
                trow = {
                    "optimizer_step": step,
                    "tokens_processed": tokens,
                    "epoch_equivalents": round(tokens / n_train, 4),
                    "unique_tokens_encountered": int(coverage.unique_tokens_encountered),
                    "train_batch_norm_mse": float(mse),
                    "train_batch_l0": float(out["l0"]),
                    "train_grad_norm": float(grad_norm),
                    "train_cumulative_utilization": train_div["utilization"],
                    "train_cumulative_inv_simpson_d_eff": train_div["inverse_simpson_effective_dict_size"],
                    "test_sub_raw_nmse": eval_m["raw_nmse"],
                    "test_sub_norm_nmse": eval_m["normalized_nmse"],
                    "test_sub_explained_variance": eval_m["explained_variance"],
                    "test_sub_mean_l0": eval_m["mean_l0"],
                    "test_sub_utilization": eval_m["utilization"],
                    "test_sub_inv_simpson_d_eff": eval_m["inverse_simpson_effective_dict_size"],
                    "wall_seconds": round(time.perf_counter() - started, 3),
                }
                trajectory_rows.append(trow)

                if tokens in ckpt_set or tokens >= token_budget:
                    payload = {
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": None,
                        "config": dict(config),
                        "input_mean": input_mean.detach().cpu(),
                        "input_std": input_std.detach().cpu(),
                        "step": step,
                        "tokens_processed": tokens,
                        "training_firing_counts": firing.detach().cpu(),
                        "backbone_fingerprint": backbone_hash,
                        "clipped_steps": clipped_steps,
                        "checkpoint_schema": "path_b_stage2_id_sae_v1",
                    }
                    atomic_checkpoint(output_dir / f"milestone_{tokens}.pt", payload)
                model.train()

    elapsed = time.perf_counter() - started
    # Release GPU training tensor promptly
    del x_train_tensor
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    train_summary = {
        "tokens_processed": int(tokens),
        "optimizer_steps": int(step),
        "unique_training_residue_tokens": int(n_train),
        "unique_tokens_encountered": int(coverage.unique_tokens_encountered),
        "epoch_equivalents": float(tokens / n_train),
        "clipped_steps": int(clipped_steps),
        "gradient_clipping_fraction": float(clipped_steps / max(step, 1)),
        "resident_on_gpu": resident_on_gpu,
        "training_wall_seconds": round(elapsed, 3),
        "training_tokens_per_second": round(tokens / max(elapsed, 1e-6), 2),
        "final_train_cumulative_utilization": float((firing > 0).float().mean()),
        "final_train_cumulative_dead_fraction": float((firing == 0).float().mean()),
    }
    return model, pd.DataFrame(trajectory_rows), train_summary


def build_non_reserved_validation_cohorts(
    benign_cohort_csv: Path = CANONICAL_BENIGN_VAL_COHORT,
    test_csv: Path = Path("data/processed/s1a70/s1a70_test.csv"),
    n_s1a_clusters: int = 256,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Construct two strictly non-reserved, zero-overlap validation cohorts from s1a70_test.

    1. benign_val_256: Exact canonical 256-protein benign behavioral fidelity cohort
       (1 sequence/cluster, all from s1a70_test; 0 overlap with s1a70_train and s1a70_val).
    2. s1a_val_256: Deterministic 256-protein S1A protease cohort (1 sequence/cluster
       sampled across 256 independent S1A clusters from s1a70_test; 0 overlap with
       s1a70_train, s1a70_val, and the 368-protein reserved confirmation cohort).
    """
    benign = pd.read_csv(benign_cohort_csv)
    if not (benign["source_split"] == "test").all():
        raise RuntimeError("Canonical benign validation cohort contains non-test rows")
    benign = benign[["accession", "cluster_id", "sequence", "source_sequence_id", "source_split"]].copy()
    benign["class_label"] = 0

    test_df = pd.read_csv(test_csv)
    test_df["source_sequence_id"] = np.arange(len(test_df), dtype=int)
    test_df["source_split"] = "test"
    s1a_pool = test_df[test_df["class_label"] == 1].copy()
    rng = np.random.default_rng(seed)

    # One representative per S1A cluster (sorted cluster_id for determinism), then sample 256 clusters
    reps = []
    for _, grp in s1a_pool.groupby("cluster_id", sort=True):
        reps.append(grp.iloc[int(rng.integers(len(grp)))])
    reps_df = pd.DataFrame(reps).reset_index(drop=True)
    if len(reps_df) < n_s1a_clusters:
        raise ValueError(f"Requested {n_s1a_clusters} S1A clusters, only {len(reps_df)} available")
    chosen_idx = rng.choice(len(reps_df), size=n_s1a_clusters, replace=False)
    s1a_val = reps_df.iloc[np.sort(chosen_idx)][
        ["accession", "cluster_id", "sequence", "source_sequence_id", "source_split", "class_label"]
    ].reset_index(drop=True)

    return {"benign_val_256": benign, "s1a_val_256": s1a_val}


def apply_sae_reconstruction_patch(
    hidden: torch.Tensor,
    sae: torch.nn.Module,
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    residue_mask: torch.Tensor,
    patch_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SAE-reconstructed hidden states under explicit token-patching policy.

    patch_mode:
      - 'residue_only_patch': replace ONLY residue positions [2:-2] with h_hat,
        preserving exact untouched hidden states at special tokens [0, 1, -2, -1].
      - 'full_sequence_patch': replace ALL positions [0..L+3] with h_hat
        (matching historical Trial 140 EvaluationContext.evaluate).
    Returns (h_patched, z_all) where z_all has shape [T, d_sae].
    """
    if patch_mode not in {"residue_only_patch", "full_sequence_patch"}:
        raise ValueError(f"Unknown patch_mode: {patch_mode}")
    x = (hidden.float() - input_mean) / input_std
    encoded = sae(x.reshape(-1, hidden.shape[-1]))
    h_hat = encoded["x_hat"].reshape_as(hidden) * input_std + input_mean
    if patch_mode == "full_sequence_patch":
        h_patched = h_hat.to(hidden.dtype)
    else:
        h_patched = hidden.clone()
        h_patched[residue_mask] = h_hat.to(hidden.dtype)[residue_mask]
    return h_patched, encoded["z"]


def compute_additive_zero_delta_hidden(
    hidden: torch.Tensor,
    sae: torch.nn.Module,
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Verify canonical additive steering invariant for zero latent displacement.

    delta_z = z_steered - z == 0
    delta_h = (delta_z @ W_dec.T) * input_std   (NO decoder bias, NO input_mean!)
    h_steered = hidden + delta_h
    """
    x = (hidden.float() - input_mean) / input_std
    encoded = sae(x.reshape(-1, hidden.shape[-1]))
    z = encoded["z"]
    z_steered = z.clone()
    delta_z = z_steered - z
    # Linear displacement decoding ONLY: never add decoder.bias or input_mean!
    delta_h = (delta_z @ sae.decoder.weight.float().T) * input_std
    delta_h = delta_h.reshape_as(hidden)
    h_steered = (hidden.float() + delta_h).to(hidden.dtype)
    max_abs_hidden_diff = float((h_steered.float() - hidden.float()).abs().max())
    return h_steered, max_abs_hidden_diff


@torch.inference_mode()
def evaluate_models_behavioral_fidelity(
    models_spec: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]],
    cohorts: dict[str, pd.DataFrame],
    device: str = "cuda:0",
    patch_modes: tuple[str, ...] = ("residue_only_patch", "full_sequence_patch"),
    n_bootstraps: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run paired behavioral fidelity evaluation of multiple SAEs on shared ProGen-3 baselines.

    Uses a single fresh unmodified ProGen-3 forward pass per protein so every SAE and
    patching mode is compared against the exact same baseline logits in the same process.
    """
    progen = (
        ProGen3ForCausalLM.from_pretrained(
            "Profluent-Bio/progen3-112m",
            revision="006a4f9bde532c0813d7b7d52838b24f9f3adfb1",
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    preparer = ProGen3BatchPreparer()
    fp_start = backbone_fingerprint(progen)

    # Move SAEs and normalization tensors to device
    prepared_models: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]] = {}
    for mname, (sae, mean, std) in models_spec.items():
        sae = sae.to(device).eval()
        prepared_models[mname] = (
            sae,
            mean.to(device=device, dtype=torch.float32),
            std.to(device=device, dtype=torch.float32),
        )

    per_protein_rows: list[dict[str, Any]] = []
    firing_accum: dict[tuple[str, str], torch.Tensor] = {}
    valid_tok_accum: dict[tuple[str, str], int] = {}
    for mname, (sae, _, _) in prepared_models.items():
        for cname in cohorts:
            firing_accum[(mname, cname)] = torch.zeros(sae.d_sae, device=device, dtype=torch.long)
            valid_tok_accum[(mname, cname)] = 0

    max_identity_logit_diff = 0.0
    max_zero_delta_hidden_diff = 0.0
    max_zero_delta_logit_diff = 0.0
    hook_boundary_passed = False

    for cname, cdf in cohorts.items():
        for row_idx, row in cdf.iterrows():
            batch = preparer.get_batch_kwargs([row["sequence"]], device=torch.device(device), reverse=False)
            if not hook_boundary_passed:
                with capture_boundaries(progen) as observed:
                    outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
                boundaries = audit_boundaries(progen, outputs, observed, 6)
                if not all(r["passed"] for r in boundaries):
                    raise RuntimeError("Live hidden-index 6 hook equivalence failed")
                hook_boundary_passed = True
            else:
                outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)

            hidden = get_hidden_state_by_index(outputs, 6)
            mask = clm_residue_mask(torch.arange(hidden.shape[1], device=device)[None], len(row["sequence"]))

            # Identity check on every protein (and additive zero-delta check on first 8 per cohort)
            id_logits = forward_with_replaced_hidden_index(progen, batch, 6, hidden)
            id_diff = float((outputs.logits.float() - id_logits.float()).abs().max())
            max_identity_logit_diff = max(max_identity_logit_diff, id_diff)
            if id_diff > 1e-6:
                raise RuntimeError(f"Exact identity patch failed on {row['accession']}: {id_diff}")

            for mname, (sae, mean_d, std_d) in prepared_models.items():
                if row_idx < 8:
                    h_zero, h_diff = compute_additive_zero_delta_hidden(hidden, sae, mean_d, std_d)
                    z_logits = forward_with_replaced_hidden_index(progen, batch, 6, h_zero)
                    z_ldiff = float((outputs.logits.float() - z_logits.float()).abs().max())
                    max_zero_delta_hidden_diff = max(max_zero_delta_hidden_diff, h_diff)
                    max_zero_delta_logit_diff = max(max_zero_delta_logit_diff, z_ldiff)
                    if h_diff > 1e-7 or z_ldiff > 1e-6:
                        raise RuntimeError(
                            f"Additive zero-delta invariant failed for {mname}: "
                            f"hidden_diff={h_diff}, logit_diff={z_ldiff}"
                        )

                for pmode in patch_modes:
                    h_patched, z_all = apply_sae_reconstruction_patch(
                        hidden, sae, mean_d, std_d, mask, patch_mode=pmode
                    )
                    if not torch.isfinite(h_patched).all():
                        raise RuntimeError(f"Non-finite h_patched for {mname}/{pmode} on {row['accession']}")
                    patched_logits = forward_with_replaced_hidden_index(progen, batch, 6, h_patched)
                    beh, _ = behavior_metrics(outputs.logits, patched_logits, batch["labels"], mask)
                    rep, _ = representation_metrics(hidden, h_patched, mask)
                    z_res = z_all[mask.reshape(-1)]
                    active = z_res > 0
                    if pmode == patch_modes[0]:
                        firing_accum[(mname, cname)] += active.sum(dim=0)
                        valid_tok_accum[(mname, cname)] += int(len(z_res))

                    per_protein_rows.append(
                        {
                            "model": mname,
                            "cohort": cname,
                            "patch_mode": pmode,
                            "accession": row["accession"],
                            "cluster_id": row["cluster_id"],
                            "source_sequence_id": int(row["source_sequence_id"]),
                            "seq_len": int(len(row["sequence"])),
                            "mean_l0": float(active.sum(dim=-1).float().mean()),
                            **beh,
                            **rep,
                        }
                    )

    fp_end = backbone_fingerprint(progen)
    if fp_end != fp_start:
        raise RuntimeError("Frozen ProGen-3 backbone fingerprint changed during evaluation")

    per_protein_df = pd.DataFrame(per_protein_rows)

    # Aggregate summary with cluster-level bootstrap (each protein is 1 independent cluster)
    rng = np.random.default_rng(seed)
    summary_rows: list[dict[str, Any]] = []

    model_names = list(models_spec.keys())
    for cname in cohorts:
        for pmode in patch_modes:
            # Shared cluster bootstrap indices for paired differences across models
            sub0 = per_protein_df[
                (per_protein_df["cohort"] == cname)
                & (per_protein_df["patch_mode"] == pmode)
                & (per_protein_df["model"] == model_names[0])
            ].sort_values("accession")
            n_clu = len(sub0)
            boot_idx = rng.integers(n_clu, size=(n_bootstraps, n_clu))

            by_model: dict[str, pd.DataFrame] = {}
            for mname in model_names:
                sub = per_protein_df[
                    (per_protein_df["cohort"] == cname)
                    & (per_protein_df["patch_mode"] == pmode)
                    & (per_protein_df["model"] == mname)
                ].sort_values("accession")
                by_model[mname] = sub

            for mname in model_names:
                sub = by_model[mname]
                rel = sub["relative_nll_degradation_pct"].to_numpy()
                kl = sub["kl_base_to_patched"].to_numpy()
                top1 = sub["top1_agreement"].to_numpy()
                ev = sub["explained_variance"].to_numpy()
                nmse = sub["nmse"].to_numpy()

                rel_b = rel[boot_idx].mean(axis=1)
                kl_b = kl[boot_idx].mean(axis=1)
                top1_b = top1[boot_idx].mean(axis=1)

                counts = firing_accum[(mname, cname)].cpu().numpy()
                div = dictionary_diversity_from_counts(counts)

                row_out: dict[str, Any] = {
                    "model": mname,
                    "cohort": cname,
                    "patch_mode": pmode,
                    "n_sequences": int(len(sub)),
                    "n_clusters": int(sub["cluster_id"].nunique()),
                    "n_valid_residue_tokens": int(valid_tok_accum[(mname, cname)]),
                    "base_nll_mean": float(sub["base_nll"].mean()),
                    "patched_nll_mean": float(sub["patched_nll"].mean()),
                    "delta_nll_mean": float(sub["delta_nll"].mean()),
                    "relative_delta_nll_pct_mean": float(rel.mean()),
                    "relative_delta_nll_pct_ci_low": float(np.quantile(rel_b, 0.025)),
                    "relative_delta_nll_pct_ci_high": float(np.quantile(rel_b, 0.975)),
                    "relative_delta_nll_pct_median": float(np.median(rel)),
                    "relative_delta_nll_pct_p95": float(np.quantile(rel, 0.95)),
                    "relative_delta_nll_pct_max": float(rel.max()),
                    "kl_mean": float(kl.mean()),
                    "kl_ci_low": float(np.quantile(kl_b, 0.025)),
                    "kl_ci_high": float(np.quantile(kl_b, 0.975)),
                    "kl_median": float(np.median(kl)),
                    "top1_agreement_mean": float(top1.mean()),
                    "top1_agreement_ci_low": float(np.quantile(top1_b, 0.025)),
                    "top1_agreement_ci_high": float(np.quantile(top1_b, 0.975)),
                    "explained_variance_mean": float(ev.mean()),
                    "nmse_mean": float(nmse.mean()),
                    "reconstruction_cosine_mean": float(sub["reconstruction_cosine"].mean()),
                    "mean_l0": float(sub["mean_l0"].mean()),
                    "val_dictionary_utilization": div["utilization"],
                    "val_inv_simpson_d_eff": div["inverse_simpson_effective_dict_size"],
                }

                # Add paired delta vs frozen Trial 140 if present
                if "trial_140_ood_benign" in by_model and mname != "trial_140_ood_benign":
                    ref = by_model["trial_140_ood_benign"]
                    d_rel = rel - ref["relative_nll_degradation_pct"].to_numpy()
                    d_kl = kl - ref["kl_base_to_patched"].to_numpy()
                    d_top1 = top1 - ref["top1_agreement"].to_numpy()
                    d_rel_b = d_rel[boot_idx].mean(axis=1)
                    d_kl_b = d_kl[boot_idx].mean(axis=1)
                    d_top1_b = d_top1[boot_idx].mean(axis=1)
                    row_out.update(
                        {
                            "paired_delta_rel_nll_vs_trial140": float(d_rel.mean()),
                            "paired_delta_rel_nll_ci_low": float(np.quantile(d_rel_b, 0.025)),
                            "paired_delta_rel_nll_ci_high": float(np.quantile(d_rel_b, 0.975)),
                            "paired_delta_kl_vs_trial140": float(d_kl.mean()),
                            "paired_delta_kl_ci_low": float(np.quantile(d_kl_b, 0.025)),
                            "paired_delta_kl_ci_high": float(np.quantile(d_kl_b, 0.975)),
                            "paired_delta_top1_vs_trial140": float(d_top1.mean()),
                            "paired_delta_top1_ci_low": float(np.quantile(d_top1_b, 0.025)),
                            "paired_delta_top1_ci_high": float(np.quantile(d_top1_b, 0.975)),
                            "frac_proteins_lower_nll_deg_than_trial140": float((d_rel < 0).mean()),
                            "frac_proteins_lower_kl_than_trial140": float((d_kl < 0).mean()),
                        }
                    )
                summary_rows.append(row_out)

    invariants = {
        "backbone_fingerprint": fp_start,
        "backbone_preserved": True,
        "hook_boundary_equivalence_passed": hook_boundary_passed,
        "identity_patch_max_abs_logit_diff": max_identity_logit_diff,
        "additive_zero_delta_max_abs_hidden_diff": max_zero_delta_hidden_diff,
        "additive_zero_delta_max_abs_logit_diff": max_zero_delta_logit_diff,
    }
    return pd.DataFrame(summary_rows), per_protein_df, invariants
