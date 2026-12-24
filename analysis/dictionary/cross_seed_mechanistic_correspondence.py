"""Cross-seed geometric and functional mechanistic feature correspondence analysis.

Measures pairwise cross-seed reproducibility across independently trained SAEs:
  1. Geometric correspondence: signed decoder cosine similarity cos(W_dec_A[i], W_dec_B[j])
     and full-dictionary best geometric match vs. empirical random-pair null.
  2. Functional correspondence: cluster-averaged S1A activation Pearson r and Spearman rho.
  3. Residue-level localization correspondence: exact peak-position agreement rate across
     co-activating S1A proteins and peak-offset consistency relative to catalytic Ser195.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
import torch


def normalize_decoder_columns(w_dec: np.ndarray) -> np.ndarray:
    """Return unit-L2-normalized decoder columns with shape [d_in, d_sae]."""
    w = np.asarray(w_dec, dtype=np.float64)
    norms = np.linalg.norm(w, axis=0, keepdims=True)
    return w / np.maximum(norms, 1e-12)


def random_pair_cosine_null(
    w_a_unit: np.ndarray,
    w_b_unit: np.ndarray,
    n_pairs: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute empirical null distribution of decoder cosine between random latent pairs."""
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, w_a_unit.shape[1], size=n_pairs)
    idx_b = rng.integers(0, w_b_unit.shape[1], size=n_pairs)
    cos_vals = np.einsum("ij,ij->j", w_a_unit[:, idx_a], w_b_unit[:, idx_b])
    return {
        "null_cos_mean": float(np.mean(cos_vals)),
        "null_cos_sd": float(np.std(cos_vals, ddof=1)),
        "null_cos_p95": float(np.quantile(cos_vals, 0.95)),
        "null_cos_p99": float(np.quantile(cos_vals, 0.99)),
        "null_abs_cos_p99": float(np.quantile(np.abs(cos_vals), 0.99)),
    }


def cluster_averaged_feature_vector(
    x_s1a_csr: sp.csr_matrix,
    feat_idx: int,
    clusters: np.ndarray,
) -> np.ndarray:
    """Aggregate per-sequence activations into one mean value per unique sequence cluster."""
    col = x_s1a_csr[:, int(feat_idx)].toarray().ravel().astype(np.float64)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    n_clu = int(inv.max()) + 1
    sums = np.bincount(inv, weights=col, minlength=n_clu)
    cnts = np.bincount(inv, minlength=n_clu)
    return sums / np.maximum(cnts, 1)


def safe_correlations(v_a: np.ndarray, v_b: np.ndarray) -> tuple[float, float]:
    """Compute (Pearson r, Spearman rho) safely, returning NaN on constant vectors."""
    a = np.asarray(v_a, dtype=np.float64)
    b = np.asarray(v_b, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan"), float("nan")
    pr = float(pearsonr(a, b).statistic)
    sr = float(spearmanr(a, b).statistic)
    return pr, sr


@torch.inference_mode()
def peak_residue_positions_for_latent(
    s1a_raw_acts: list[np.ndarray],
    sae: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    latent_id: int,
    device: str = "cuda:0",
    batch_seqs: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fired_mask [N], argmax_pos [N]) across S1A [2:-2] residue tensors for one latent."""
    dev = torch.device(device)
    sae_d = sae.to(dev).eval()
    m_d = mean.to(dev, dtype=torch.float32)
    s_d = std.to(dev, dtype=torch.float32)

    n = len(s1a_raw_acts)
    fired = np.zeros(n, dtype=bool)
    peak_pos = np.full(n, -1, dtype=np.int32)
    lid = int(latent_id)

    for start in range(0, n, batch_seqs):
        end = min(start + batch_seqs, n)
        lens = [len(s1a_raw_acts[i]) for i in range(start, end)]
        x_cat = torch.from_numpy(np.concatenate(s1a_raw_acts[start:end], axis=0)).to(dev, dtype=torch.float32)
        z_cat = sae_d((x_cat - m_d) / s_d)["z"][:, lid]
        off = 0
        for local_i, L in enumerate(lens):
            z_seq = z_cat[off : off + L]
            off += L
            mv = float(z_seq.max().item())
            if mv > 0.0:
                fired[start + local_i] = True
                peak_pos[start + local_i] = int(torch.argmax(z_seq).item())
    return fired, peak_pos


def residue_peak_overlap_metrics(
    fired_a: np.ndarray,
    peak_a: np.ndarray,
    fired_b: np.ndarray,
    peak_b: np.ndarray,
    ser195_pos: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantify sequence co-firing Jaccard, exact & ±1 AA peak-position agreement, and Ser195 offsets."""
    both = fired_a & fired_b
    union = fired_a | fired_b
    n_both = int(both.sum())
    jaccard = float(n_both / max(int(union.sum()), 1))
    if n_both > 0:
        diff = np.abs(peak_a[both] - peak_b[both])
        exact_match = float((diff == 0).mean())
        within_1aa = float((diff <= 1).mean())
        within_3aa = float((diff <= 3).mean())
    else:
        exact_match = float("nan")
        within_1aa = float("nan")
        within_3aa = float("nan")

    med_off_a = float("nan")
    med_off_b = float("nan")
    if ser195_pos is not None:
        valid_a = fired_a & (ser195_pos >= 0)
        valid_b = fired_b & (ser195_pos >= 0)
        if valid_a.any():
            med_off_a = float(np.median(peak_a[valid_a] - ser195_pos[valid_a]))
        if valid_b.any():
            med_off_b = float(np.median(peak_b[valid_b] - ser195_pos[valid_b]))

    return {
        "n_fired_a": int(fired_a.sum()),
        "n_fired_b": int(fired_b.sum()),
        "n_cofired_seqs": n_both,
        "cofiring_jaccard": round(jaccard, 4),
        "peak_exact_match_rate": round(exact_match, 4) if np.isfinite(exact_match) else float("nan"),
        "peak_within_1aa_rate": round(within_1aa, 4) if np.isfinite(within_1aa) else float("nan"),
        "peak_within_3aa_rate": round(within_3aa, 4) if np.isfinite(within_3aa) else float("nan"),
        "median_offset_vs_ser195_a": round(med_off_a, 1) if np.isfinite(med_off_a) else float("nan"),
        "median_offset_vs_ser195_b": round(med_off_b, 1) if np.isfinite(med_off_b) else float("nan"),
    }


def evaluate_concept_pair_correspondence(
    concept_name: str,
    match_type: str,
    seed_a: int,
    seed_b: int,
    latent_a: int,
    latent_b: int,
    w_a_unit: np.ndarray,
    w_b_unit: np.ndarray,
    x_s1a_a_csr: sp.csr_matrix,
    x_s1a_b_csr: sp.csr_matrix,
    s1a_clusters: np.ndarray,
    null_stats: dict[str, float],
    fired_a: np.ndarray,
    peak_a: np.ndarray,
    fired_b: np.ndarray,
    peak_b: np.ndarray,
    ser195_pos: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute complete geometric, activation-correlation, and residue-overlap correspondence row."""
    cos_pair = float(np.dot(w_a_unit[:, int(latent_a)], w_b_unit[:, int(latent_b)]))
    all_cos_b = w_a_unit[:, int(latent_a)] @ w_b_unit
    best_geom_b = int(np.argmax(all_cos_b))
    max_geom_cos = float(all_cos_b[best_geom_b])

    va = cluster_averaged_feature_vector(x_s1a_a_csr, latent_a, s1a_clusters)
    vb = cluster_averaged_feature_vector(x_s1a_b_csr, latent_b, s1a_clusters)
    pr, sr = safe_correlations(va, vb)

    ov = residue_peak_overlap_metrics(fired_a, peak_a, fired_b, peak_b, ser195_pos=ser195_pos)
    return {
        "concept": concept_name,
        "match_type": match_type,
        "seed_pair": f"{seed_a}-{seed_b}",
        "seed_a": int(seed_a),
        "seed_b": int(seed_b),
        "latent_a": int(latent_a),
        "latent_b": int(latent_b),
        "decoder_cosine": round(cos_pair, 4),
        "max_dict_decoder_cosine": round(max_geom_cos, 4),
        "best_geom_partner_in_b": best_geom_b,
        "matched_is_top1_geom": bool(best_geom_b == int(latent_b)),
        "null_cos_mean": round(null_stats["null_cos_mean"], 4),
        "null_cos_p99": round(null_stats["null_cos_p99"], 4),
        "act_clu_pearson_r": round(pr, 4) if np.isfinite(pr) else float("nan"),
        "act_clu_spearman_rho": round(sr, 4) if np.isfinite(sr) else float("nan"),
        **ov,
    }
