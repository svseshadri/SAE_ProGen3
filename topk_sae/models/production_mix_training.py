"""Controlled full-sequence [0..L+3] mixture SAE training with AuxK dead-latent revival.

Preserves all SHA-256-frozen files (including topk_sae/models/screening_sae.py)
completely untouched: AuxK is computed solely during training from ScreeningSAE's
returned `z_pre` against the detached main reconstruction residual, leaving
inference-time TopK-32 math and exact additive steering invariants unchanged.
"""
from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from topk_sae.dataset.indexed_cache import CoverageSampler
from topk_sae.models.in_distribution_training import (
    FROZEN_BENIGN_NORM_PATH,
    FROZEN_BENIGN_NORM_SHA256,
    FROZEN_TRIAL140_CHECKPOINT,
    FROZEN_TRIAL140_SHA256,
    dictionary_diversity_from_counts,
    evaluate_residue_corpus_numerical,
    sha256_file,
)
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.training import atomic_checkpoint


FROZEN_SCREENING_SAE_PATH = Path("topk_sae/models/screening_sae.py")
FROZEN_SCREENING_SAE_SHA256 = (
    "a654f0ba63f80336caa9507141e4ff0a83441a9b119321c68b6ff1ee82145eec"
)
STAGE2_ID_SAE_CHECKPOINT = Path(
    "results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42/milestone_268435456.pt"
)
STAGE2_ID_SAE_SHA256 = (
    "be97a1c74b9ad2c447e98bc63799ce34f23e87a2e2dd4b844034a88cb3108a43"
)
STAGE2_ID_NORM_PATH = Path(
    "results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42/normalization_s1a70_train_residues.pt"
)
STAGE2_ID_NORM_SHA256 = (
    "a3f17718cb29c4b290a692e21150d7fc0b70fdd96b59f12b5bcc7313d5a46995"
)
BENIGN_TRAIN_INDEX_CSV = Path("results/20261210/sprint4/data/train_index.csv")
S1A70_TRAIN_MEMMAP = Path("data/embeddings_memmap/layer6/s1a70_train_acts.f16.bin")
S1A70_TRAIN_PT = Path("data/embeddings/s1a70_train_layer6_raw.pt")
S1A70_TRAIN_CSV = Path("data/processed/s1a70/s1a70_train.csv")


def verify_all_protected_artifacts_untouched() -> dict[str, Any]:
    """Verify Trial 140, benign norm, ScreeningSAE, and Stage 2 ID SAE are untouched."""
    checks = [
        ("screening_sae_py", FROZEN_SCREENING_SAE_PATH, FROZEN_SCREENING_SAE_SHA256),
        ("trial_140_checkpoint", FROZEN_TRIAL140_CHECKPOINT, FROZEN_TRIAL140_SHA256),
        ("benign_normalization", FROZEN_BENIGN_NORM_PATH, FROZEN_BENIGN_NORM_SHA256),
        ("stage2_id_sae_checkpoint", STAGE2_ID_SAE_CHECKPOINT, STAGE2_ID_SAE_SHA256),
        ("stage2_id_normalization", STAGE2_ID_NORM_PATH, STAGE2_ID_NORM_SHA256),
    ]
    out: dict[str, Any] = {}
    for key, path, expected in checks:
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Protected artifact mismatch for {key} ({path}): {actual} != {expected}")
        out[f"{key}_sha256"] = actual
        out[f"{key}_untouched"] = True
    return out


def compute_pool_moments_f64(acts_f16: np.ndarray, chunk_size: int = 500_000) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact float64 mean and raw second moment E[x^2] over a float16 activation pool."""
    n = len(acts_f16)
    d = acts_f16.shape[1]
    sum_x = np.zeros(d, dtype=np.float64)
    sum_x2 = np.zeros(d, dtype=np.float64)
    for start in range(0, n, chunk_size):
        chunk = acts_f16[start : min(start + chunk_size, n)].astype(np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite activation in chunk [{start}:{start + len(chunk)}]")
        sum_x += chunk.sum(axis=0)
        sum_x2 += np.square(chunk).sum(axis=0)
    return sum_x / n, sum_x2 / n


def compute_mixture_normalization(
    benign_f16: np.ndarray,
    s1a_f16: np.ndarray,
    s1a_fraction: float,
    variance_floor: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute exact float64 mixture normalization moments for (1-p)*benign + p*s1a."""
    if not (0.0 <= s1a_fraction <= 1.0):
        raise ValueError(f"s1a_fraction must be in [0, 1], got {s1a_fraction}")
    p = float(s1a_fraction)
    mu_b, m2_b = compute_pool_moments_f64(benign_f16)
    mu_s, m2_s = compute_pool_moments_f64(s1a_f16)
    mu_mix = (1.0 - p) * mu_b + p * mu_s
    m2_mix = (1.0 - p) * m2_b + p * m2_s
    var_mix = np.maximum(m2_mix - np.square(mu_mix), 0.0)
    std_mix = np.sqrt(np.maximum(var_mix, variance_floor))
    meta = {
        "s1a_fraction": p,
        "benign_fraction": 1.0 - p,
        "benign_pool_tokens": int(len(benign_f16)),
        "s1a_pool_tokens": int(len(s1a_f16)),
        "variance_floor": float(variance_floor),
        "token_scope": "full_sequence_[0..L+3]_including_BOS_1_2_EOS",
        "mean_l2_norm": float(np.linalg.norm(mu_mix)),
        "std_median": float(np.median(std_mix)),
    }
    return (
        torch.tensor(mu_mix, dtype=torch.float32),
        torch.tensor(std_mix, dtype=torch.float32),
        meta,
    )


def load_benign_and_s1a_full_clm_pools(
    benign_index_csv: Path = BENIGN_TRAIN_INDEX_CSV,
    train_memmap_path: Path = S1A70_TRAIN_MEMMAP,
    train_pt_path: Path = S1A70_TRAIN_PT,
    train_csv_path: Path = S1A70_TRAIN_CSV,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load full [0..L+3] CLM activation pools for Trial 140 benign train and s1a70_train S1A.

    Both pools come strictly from s1a70_train (verified 0 overlap with s1a70_val,
    s1a70_test, and the untouched 368-protein reserved confirmation cohort).
    """
    b_idx = pd.read_csv(benign_index_csv)
    if not (b_idx["source_split"] == "train").all():
        raise RuntimeError("Benign train_index.csv contains non-train rows!")
    if not (b_idx["class_label"] == 0).all():
        raise RuntimeError("Benign train_index.csv contains non-background rows!")

    # Load full raw activations once from verified .pt (contains exact [0..L+3] sequence tokens)
    raw = torch.load(train_pt_path, map_location="cpu", mmap=True, weights_only=False)
    if int(raw["hidden_index"]) != 6:
        raise ValueError(f"Expected hidden_index=6, got {raw['hidden_index']}")
    if raw.get("model_name") != "Profluent-Bio/progen3-112m":
        raise ValueError(f"Unexpected model_name: {raw.get('model_name')}")

    tr_df = pd.read_csv(train_csv_path, usecols=["accession", "sequence", "class_label", "cluster_id"])
    lengths = raw["lengths"].numpy().astype(np.int64)
    seq_lens = tr_df["sequence"].str.len().to_numpy(dtype=np.int64)
    if not np.array_equal(lengths, seq_lens + 4):
        raise RuntimeError("s1a70_train .pt lengths do not match sequence_len + 4")

    offsets = np.r_[0, np.cumsum(lengths)]
    acts_raw = raw["activations"]  # [N_total, 384] float16

    # Verify benign index offsets match .pt boundaries (and memmap layout)
    b_sids = b_idx["source_sequence_id"].to_numpy(dtype=np.int64)
    b_lens = b_idx["valid_token_count"].to_numpy(dtype=np.int64)
    b_offs = b_idx["embedding_offset"].to_numpy(dtype=np.int64)
    if not np.array_equal(offsets[b_sids], b_offs):
        raise RuntimeError("Benign train_index embedding_offset mismatch vs s1a70_train .pt offsets")
    if not np.array_equal(lengths[b_sids], b_lens):
        raise RuntimeError("Benign train_index valid_token_count mismatch vs s1a70_train .pt lengths")

    # Sanity-check memmap alignment on 3 probes
    mm = np.memmap(train_memmap_path, dtype=np.float16, mode="r", shape=(int(offsets[-1]), 384))
    for probe_i in [0, len(b_sids) // 2, len(b_sids) - 1]:
        off_p = int(b_offs[probe_i])
        if not np.array_equal(mm[off_p : off_p + 4], acts_raw[off_p : off_p + 4].numpy()):
            raise RuntimeError(f"Memmap-vs-.pt mismatch at benign probe {probe_i} (offset {off_p})")

    # Materialize contiguous float16 benign CLM pool (1,381,750 x 384 ~= 1.06 GB)
    n_benign_tok = int(b_lens.sum())
    benign_f16 = np.empty((n_benign_tok, 384), dtype=np.float16)
    pos = 0
    for sid in b_sids:
        a, b = int(offsets[sid]), int(offsets[sid + 1])
        benign_f16[pos : pos + (b - a)] = acts_raw[a:b].numpy()
        pos += b - a
    assert pos == n_benign_tok

    # Materialize contiguous float16 S1A CLM pool (all class_label==1 sequences in s1a70_train, ~3.60M tokens ~= 2.76 GB)
    s1a_sids = np.flatnonzero(tr_df["class_label"].to_numpy(dtype=np.int8) == 1)
    n_s1a_tok = int(lengths[s1a_sids].sum())
    s1a_f16 = np.empty((n_s1a_tok, 384), dtype=np.float16)
    pos = 0
    for sid in s1a_sids:
        a, b = int(offsets[sid]), int(offsets[sid + 1])
        s1a_f16[pos : pos + (b - a)] = acts_raw[a:b].numpy()
        pos += b - a
    assert pos == n_s1a_tok

    # Ensure zero sequence overlap between benign pool and S1A pool
    if len(set(b_sids.tolist()) & set(s1a_sids.tolist())) != 0:
        raise RuntimeError("Overlap detected between benign and S1A training sequence IDs!")

    meta = {
        "benign_sequences": int(len(b_sids)),
        "benign_clusters": int(b_idx["cluster_id"].nunique()),
        "benign_full_clm_tokens": n_benign_tok,
        "benign_residue_tokens": int(b_idx["residue_count"].sum()),
        "s1a_sequences": int(len(s1a_sids)),
        "s1a_clusters": int(tr_df.iloc[s1a_sids]["cluster_id"].nunique()),
        "s1a_full_clm_tokens": n_s1a_tok,
        "s1a_residue_tokens": int(seq_lens[s1a_sids].sum()),
        "token_scope": "full_sequence_[0..L+3]_including_BOS_1_2_EOS",
    }
    return benign_f16, s1a_f16, meta


def compute_auxk_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    z_pre: torch.Tensor,
    decoder_weight: torch.Tensor,
    dead_mask: torch.Tensor,
    k_aux: int = 512,
) -> tuple[torch.Tensor, int]:
    """Compute Gao et al. (2024) AuxK dead-latent reconstruction loss on detached residual.

    Decodes dead-latent activations linearly (`z_aux @ W_dec.T`, NO decoder bias)
    against the detached main residual `e = (x - x_hat).detach()` so AuxK solely
    revives inactive latents without perturbing live Top-K gradients or inference math.
    """
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0 or k_aux <= 0:
        return x.new_zeros(()), 0

    k_eff = min(int(k_aux), n_dead)
    # Residual displacement target (detached from main path)
    residual = (x - x_hat).detach()
    dead_pre = z_pre.relu() * dead_mask.to(dtype=z_pre.dtype).unsqueeze(0)
    vals, idxs = torch.topk(dead_pre, k=k_eff, dim=-1)
    # Linear decode of sparse dead latents without decoder bias (single cuBLAS GEMM)
    z_aux = z_pre.new_zeros(z_pre.shape)
    z_aux.scatter_(1, idxs, vals)
    e_hat = z_aux @ decoder_weight.T  # [B, d_in]
    aux_mse = (e_hat - residual).square().mean()
    return aux_mse, n_dead


def train_full_sequence_auxk_mixture_sae(
    benign_f16: np.ndarray,
    s1a_f16: np.ndarray,
    test_residues_f16: np.ndarray,
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    output_dir: Path,
    config: dict[str, Any],
    s1a_fraction: float,
    token_budget: int = 268_435_456,
    milestone_tokens: tuple[int, ...] = (33_554_432, 67_108_864, 134_217_728, 201_326_592, 268_435_456),
    checkpoint_milestones: tuple[int, ...] = (67_108_864, 134_217_728, 201_326_592, 268_435_456),
    device: str = "cuda:0",
    backbone_hash: str = "",
    resume_from: Path | None = None,
) -> tuple[torch.nn.Module, pd.DataFrame, dict[str, Any]]:
    """Train (or resume) a full-sequence [0..L+3] mixture 32K TopK=32 SAE with AuxK revival."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 42))
    data_seed = int(config.get("data_seed", 42))
    batch_size = int(config["batch_size"])
    k_aux = int(config.get("k_aux", 512))
    alpha_aux = float(config.get("alpha_aux", 1.0 / 32.0))
    dead_token_threshold = int(config.get("dead_token_threshold", 4_194_304))

    n_s1a_batch = int(round(batch_size * float(s1a_fraction)))
    n_benign_batch = batch_size - n_s1a_batch
    if n_s1a_batch < 0 or n_benign_batch < 0:
        raise ValueError(f"Invalid batch split: s1a={n_s1a_batch}, benign={n_benign_batch}")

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

    cov_benign = CoverageSampler(len(benign_f16), seed=data_seed)
    cov_s1a = CoverageSampler(len(s1a_f16), seed=data_seed + 10_000)

    firing = torch.zeros(model.d_sae, device=device, dtype=torch.long)
    tokens_since_fired = torch.zeros(model.d_sae, device=device, dtype=torch.long)
    step = 0
    tokens = 0
    clipped_steps = 0

    if resume_from is not None:
        ck = torch.load(resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        step = int(ck["step"])
        tokens = int(ck["tokens_processed"])
        clipped_steps = int(ck.get("clipped_steps", 0))
        if "training_firing_counts" in ck:
            firing = ck["training_firing_counts"].to(device=device, dtype=torch.long)
        if "tokens_since_fired" in ck:
            tokens_since_fired = ck["tokens_since_fired"].to(device=device, dtype=torch.long)
        # Advance samplers deterministically to resume step
        cov_benign = CoverageSampler(len(benign_f16), seed=data_seed + step)
        cov_s1a = CoverageSampler(len(s1a_f16), seed=data_seed + 10_000 + step)

    resident_on_gpu = False
    if device.startswith("cuda"):
        x_benign_t = torch.from_numpy(benign_f16).to(device=device, dtype=torch.float16)
        x_s1a_t = torch.from_numpy(s1a_f16).to(device=device, dtype=torch.float16)
        resident_on_gpu = True
    else:
        x_benign_t = torch.from_numpy(benign_f16)
        x_s1a_t = torch.from_numpy(s1a_f16)

    rng_eval = np.random.default_rng(seed)
    test_eval_idx = rng_eval.choice(
        len(test_residues_f16), size=min(16384, len(test_residues_f16)), replace=False
    )
    test_eval_sub = test_residues_f16[test_eval_idx]

    milestone_set = set(milestone_tokens)
    ckpt_set = set(checkpoint_milestones)
    started = time.perf_counter()
    last_print = started
    trajectory_rows: list[dict[str, Any]] = []

    hist_path = output_dir / ("training_history_ext.csv" if resume_from is not None else "training_history.csv")
    hist_fields = [
        "optimizer_step",
        "tokens_processed",
        "learning_rate",
        "normalized_reconstruction_mse",
        "auxk_loss",
        "n_dead_latents_auxk",
        "loss",
        "mean_l0",
        "gradient_norm",
        "benign_epochs",
        "s1a_epochs",
        "training_dictionary_utilization",
        "wall_seconds",
    ]

    model.train()
    with hist_path.open("w", newline="") as hf:
        writer = csv.DictWriter(hf, fieldnames=hist_fields)
        writer.writeheader()

        while tokens < token_budget:
            parts = []
            if n_benign_batch > 0:
                idx_b = cov_benign.next(n_benign_batch)
                if resident_on_gpu:
                    parts.append(x_benign_t[torch.from_numpy(idx_b).to(device=device, non_blocking=True)].float())
                else:
                    parts.append(x_benign_t[idx_b].to(device=device, dtype=torch.float32))
            if n_s1a_batch > 0:
                idx_s = cov_s1a.next(n_s1a_batch)
                if resident_on_gpu:
                    parts.append(x_s1a_t[torch.from_numpy(idx_s).to(device=device, non_blocking=True)].float())
                else:
                    parts.append(x_s1a_t[idx_s].to(device=device, dtype=torch.float32))
            x_raw = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            x = (x_raw - mean_d) / std_d

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            mse = (out["x_hat"] - x).square().mean()

            # Update dead-latent tracker and compute AuxK loss on dead latents
            batch_fired = (out["z"] > 0).any(dim=0)
            tokens_since_fired.add_(batch_size)
            tokens_since_fired.masked_fill_(batch_fired, 0)
            dead_mask = tokens_since_fired >= dead_token_threshold

            if alpha_aux > 0.0 and k_aux > 0:
                aux_mse, n_dead = compute_auxk_loss(
                    x=x,
                    x_hat=out["x_hat"],
                    z_pre=out["z_pre"],
                    decoder_weight=model.decoder.weight,
                    dead_mask=dead_mask,
                    k_aux=k_aux,
                )
            else:
                aux_mse, n_dead = x.new_zeros(()), int(dead_mask.sum().item())

            loss = mse + out["regularizer"] + alpha_aux * aux_mse
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step + 1}: {float(loss)}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm at step {step + 1}")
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
                    "auxk_loss": float(aux_mse),
                    "n_dead_latents_auxk": n_dead,
                    "loss": float(loss),
                    "mean_l0": float(out["l0"]),
                    "gradient_norm": float(grad_norm),
                    "benign_epochs": int(cov_benign.epochs),
                    "s1a_epochs": int(cov_s1a.epochs),
                    "training_dictionary_utilization": train_util,
                    "wall_seconds": round(now - started, 3),
                }
                writer.writerow(rec)
                if now - last_print >= 30.0 or step == 1 or tokens in milestone_set or tokens >= token_budget:
                    hf.flush()
                    print(
                        f"[M2A p={s1a_fraction:.0%}] step={step:,} tok={tokens:,}/{token_budget:,} "
                        f"mse={rec['normalized_reconstruction_mse']:.5f} aux={rec['auxk_loss']:.5f} "
                        f"dead={n_dead} util={train_util:.4f} wall={rec['wall_seconds']:.1f}s",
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
                    "s1a_fraction": float(s1a_fraction),
                    "optimizer_step": step,
                    "tokens_processed": tokens,
                    "benign_epoch_equivalents": round((tokens * (1.0 - s1a_fraction)) / max(len(benign_f16), 1), 4),
                    "s1a_epoch_equivalents": round((tokens * s1a_fraction) / max(len(s1a_f16), 1), 4),
                    "train_batch_norm_mse": float(mse),
                    "train_batch_auxk_mse": float(aux_mse),
                    "n_dead_latents_auxk": n_dead,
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
                        "tokens_since_fired": tokens_since_fired.detach().cpu(),
                        "backbone_fingerprint": backbone_hash,
                        "clipped_steps": clipped_steps,
                        "checkpoint_schema": "path_b_m2a_fullseq_auxk_v1",
                    }
                    atomic_checkpoint(output_dir / f"milestone_{tokens}.pt", payload)
                model.train()

    elapsed = time.perf_counter() - started
    del x_benign_t, x_s1a_t
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    train_summary = {
        "s1a_fraction": float(s1a_fraction),
        "tokens_processed": int(tokens),
        "optimizer_steps": int(step),
        "clipped_steps": int(clipped_steps),
        "gradient_clipping_fraction": float(clipped_steps / max(step, 1)),
        "resident_on_gpu": resident_on_gpu,
        "training_wall_seconds": round(elapsed, 3),
        "training_tokens_per_second": round(tokens / max(elapsed, 1e-6), 2),
        "final_train_cumulative_utilization": float((firing > 0).float().mean()),
        "final_dead_latents_auxk": int((tokens_since_fired >= dead_token_threshold).sum().item()),
    }
    return model, pd.DataFrame(trajectory_rows), train_summary
