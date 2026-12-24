"""Path B Stage 3: Head-to-Head H2 Interpretability Benchmark library.

Evaluates the newly trained Layer 6 in-distribution SAE (id_mixed_s1a70_l6_32k_k32)
strictly on [2:-2] residue tokens against:
  - Frozen OOD Trial 140 SAE (benign norm)
  - 5-seed Random 32K TopK-32 under BOTH s1a70_train residue norm AND benign norm
  - Native ProGen-3 Layer 6 (384-D)
  - Corpus-Matched PCA-384 fit strictly on s1a70_train [2:-2] residues

Reuses the canonical Stage 1-3 cohorts, 5-fold cluster-stratified CV splits,
paired cluster bootstrap estimators, two-pass GPU localization engine, and
UPGMA/spectral redundancy engine. Reserved 368-protein cohort remains untouched.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    _sparse_exact_auroc_auprc,
)
from topk_sae.models.in_distribution_training import (
    extract_residue_only_mask,
    load_residue_activations_from_pt,
)
from topk_sae.models.screening_sae import build_screening_sae


RANDOM_SEEDS = (1001, 1002, 1003, 1004, 1005)

ID_SAE_DIR = Path("results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42")
ID_SAE_CKPT_PATH = ID_SAE_DIR / "milestone_268435456.pt"
ID_SAE_NORM_PATH = ID_SAE_DIR / "normalization_s1a70_train_residues.pt"
EXPECTED_ID_SAE_SHA256 = "be97a1c74b9ad2c447e98bc63799ce34f23e87a2e2dd4b844034a88cb3108a43"
EXPECTED_ID_NORM_SHA256 = "a3f17718cb29c4b290a692e21150d7fc0b70fdd96b59f12b5bcc7313d5a46995"


def kish_effective_clusters(cluster_ids: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Kish effective cluster count G_eff = (sum m_g)^2 / sum(m_g^2)."""
    clu = np.asarray(cluster_ids) if mask is None else np.asarray(cluster_ids)[np.asarray(mask, dtype=bool)]
    if len(clu) == 0:
        return 0.0
    _, counts = np.unique(clu.astype(str), return_counts=True)
    c = counts.astype(np.float64)
    return float((c.sum() ** 2) / np.square(c).sum())


def fit_s1a70_residue_pca(
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    pt_path: Path = Path("data/embeddings/s1a70_train_layer6_raw.pt"),
    csv_path: Path = Path("data/processed/s1a70/s1a70_train.csv"),
    chunk_size: int = 500_000,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit exact corpus-matched PCA-384 strictly on s1a70_train [2:-2] standardized residues."""
    residues_f16, meta = load_residue_activations_from_pt(pt_path, csv_path, expected_hidden_index=6)
    mean_np = input_mean.detach().cpu().numpy().astype(np.float64)
    std_np = input_std.detach().cpu().numpy().astype(np.float64)

    n = len(residues_f16)
    d = residues_f16.shape[1]
    xtx = np.zeros((d, d), dtype=np.float64)
    sum_z = np.zeros(d, dtype=np.float64)
    for st in range(0, n, chunk_size):
        en = min(n, st + chunk_size)
        z = (residues_f16[st:en].astype(np.float64) - mean_np) / std_np
        sum_z += z.sum(axis=0)
        xtx += z.T @ z
    del residues_f16

    center = sum_z / n
    cov = xtx / n - np.outer(center, center)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    components = eigvecs[:, order].T.astype(np.float32)  # [384, 384]
    # Deterministic sign convention: largest-magnitude entry per component is positive
    for i in range(d):
        j = int(np.argmax(np.abs(components[i])))
        if components[i, j] < 0:
            components[i] *= -1.0

    pca_meta = {
        **meta,
        "standardized_by": "s1a70_train_residues_only",
        "top1_var_explained": round(float(eigvals[0] / eigvals.sum()), 6),
        "top32_var_explained": round(float(eigvals[:32].sum() / eigvals.sum()), 6),
    }
    return center.astype(np.float32), components, pca_meta


def make_random_topk_matrix(d_in: int, d_sae: int, seed: int) -> np.ndarray:
    """Create unit-column-norm Gaussian random projection matching Stage 1-2 convention."""
    w = np.random.default_rng(seed).standard_normal((d_in, d_sae)).astype(np.float32)
    w /= np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
    return w


@torch.no_grad()
def extract_stage3_sequence_matrices(
    seq_sources: list[tuple[torch.Tensor, int, int]],
    id_sae: torch.nn.Module,
    id_mean: torch.Tensor,
    id_std: torch.Tensor,
    t140_sae: torch.nn.Module,
    t140_mean: torch.Tensor,
    t140_std: torch.Tensor,
    pca_s1a_center: np.ndarray,
    pca_s1a_components: np.ndarray,
    random_seeds: tuple[int, ...] = RANDOM_SEEDS,
    device: str = "cuda:0",
    token_batch_size: int = 8192,
) -> dict[str, Any]:
    """Stream verified [2:-2] residue activations once on GPU to produce max & mean sequence matrices.

    Computes:
      - id_mixed_s1a70_l6_32k_k32 (CSR 32,768)
      - trial_140_ood_benign (CSR 32,768)
      - random_32k_id_norm_seed{s} (5 seeds, CSR 32,768, using s1a70_train residue norm)
      - random_32k_benign_norm_seed{s} (5 seeds, CSR 32,768, using benign norm)
      - native_progen3_384 (dense 384)
      - pca_384_s1a70_residues (dense 384, standardized by s1a70_train residue norm)
    """
    dev = torch.device(device)
    id_sae = id_sae.to(dev).eval()
    t140_sae = t140_sae.to(dev).eval()
    id_m = id_mean.to(device=dev, dtype=torch.float32)
    id_s = id_std.to(device=dev, dtype=torch.float32)
    t140_m = t140_mean.to(device=dev, dtype=torch.float32)
    t140_s = t140_std.to(device=dev, dtype=torch.float32)
    pca_c = torch.from_numpy(pca_s1a_center).to(device=dev, dtype=torch.float32)
    pca_w = torch.from_numpy(pca_s1a_components).to(device=dev, dtype=torch.float32)

    d_sae = int(id_sae.d_sae)
    k = int(id_sae.k)

    rand_w: dict[int, torch.Tensor] = {
        rs: torch.from_numpy(make_random_topk_matrix(384, d_sae, rs)).to(dev)
        for rs in random_seeds
    }

    n_seq = len(seq_sources)
    native_max = np.zeros((n_seq, 384), dtype=np.float32)
    native_mean = np.zeros((n_seq, 384), dtype=np.float32)
    pca_max = np.zeros((n_seq, 384), dtype=np.float32)
    pca_mean = np.zeros((n_seq, 384), dtype=np.float32)

    sparse_keys = (
        ["id_mixed_s1a70_l6_32k_k32", "trial_140_ood_benign"]
        + [f"random_32k_id_norm_seed{rs}" for rs in random_seeds]
        + [f"random_32k_benign_norm_seed{rs}" for rs in random_seeds]
    )
    indptrs = {sk: np.zeros(n_seq + 1, dtype=np.int64) for sk in sparse_keys}
    idx_lists: dict[str, list[np.ndarray]] = {sk: [] for sk in sparse_keys}
    max_lists: dict[str, list[np.ndarray]] = {sk: [] for sk in sparse_keys}
    mean_lists: dict[str, list[np.ndarray]] = {sk: [] for sk in sparse_keys}

    def _accum_sparse(key: str, seq_i: int, L: int, vals_seq: np.ndarray, idxs_seq: np.ndarray) -> None:
        pm = vals_seq > 0.0
        if not pm.any():
            indptrs[key][seq_i + 1] = indptrs[key][seq_i]
            return
        ff = idxs_seq[pm]
        vv = vals_seq[pm]
        order = np.lexsort((-vv, ff))
        f_s = ff[order]
        v_s = vv[order]
        uniq_f, start_idx = np.unique(f_s, return_index=True)
        max_v = v_s[start_idx]
        mean_v = (np.add.reduceat(v_s.astype(np.float64), start_idx) / float(L)).astype(np.float32)
        idx_lists[key].append(uniq_f.astype(np.int32))
        max_lists[key].append(max_v.astype(np.float32))
        mean_lists[key].append(mean_v)
        indptrs[key][seq_i + 1] = indptrs[key][seq_i] + len(uniq_f)

    # Batch sequences up to token_batch_size residues
    i = 0
    while i < n_seq:
        batch_seqs: list[tuple[int, int]] = []
        chunks: list[torch.Tensor] = []
        tok_cnt = 0
        while i < n_seq and (tok_cnt == 0 or tok_cnt + seq_sources[i][2] <= token_batch_size):
            tensor_ref, start_pos, L = seq_sources[i]
            chunks.append(tensor_ref[start_pos : start_pos + L])
            batch_seqs.append((i, L))
            tok_cnt += L
            i += 1

        xb = torch.cat(chunks, dim=0).to(device=dev, dtype=torch.float32)
        x_id = (xb - id_m) / id_s
        x_bg = (xb - t140_m) / t140_s
        x_pca = (x_id - pca_c) @ pca_w.T

        # ID SAE Top-K
        pre_id = torch.relu(id_sae.encode_pre(x_id))
        id_vals, id_idxs = torch.topk(pre_id, k=k, dim=-1)
        id_vals_np = id_vals.cpu().numpy()
        id_idxs_np = id_idxs.cpu().numpy()
        del pre_id, id_vals, id_idxs

        # Frozen Trial 140 SAE Top-K
        pre_t140 = torch.relu(t140_sae.encode_pre(x_bg))
        t140_vals, t140_idxs = torch.topk(pre_t140, k=k, dim=-1)
        t140_vals_np = t140_vals.cpu().numpy()
        t140_idxs_np = t140_idxs.cpu().numpy()
        del pre_t140, t140_vals, t140_idxs

        # Dual-norm 5-seed Random 32K TopK-32
        rand_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for rs in random_seeds:
            w = rand_w[rs]
            for norm_tag, x_in in [("id_norm", x_id), ("benign_norm", x_bg)]:
                pre_r = torch.relu(x_in @ w)
                rv, ri = torch.topk(pre_r, k=k, dim=-1)
                rand_out[f"random_32k_{norm_tag}_seed{rs}"] = (rv.cpu().numpy(), ri.cpu().numpy())
                del pre_r, rv, ri

        xb_np = xb.cpu().numpy()
        xp_np = x_pca.cpu().numpy()

        off = 0
        for seq_i, L in batch_seqs:
            a, b = off, off + L
            native_max[seq_i] = xb_np[a:b].max(axis=0)
            native_mean[seq_i] = xb_np[a:b].mean(axis=0)
            pca_max[seq_i] = xp_np[a:b].max(axis=0)
            pca_mean[seq_i] = xp_np[a:b].mean(axis=0)

            _accum_sparse("id_mixed_s1a70_l6_32k_k32", seq_i, L, id_vals_np[a:b], id_idxs_np[a:b])
            _accum_sparse("trial_140_ood_benign", seq_i, L, t140_vals_np[a:b], t140_idxs_np[a:b])
            for rk, (rv_np, ri_np) in rand_out.items():
                _accum_sparse(rk, seq_i, L, rv_np[a:b], ri_np[a:b])
            off = b

    out: dict[str, Any] = {
        "native_progen3_384_max": native_max,
        "native_progen3_384_mean": native_mean,
        "pca_384_s1a70_residues_max": pca_max,
        "pca_384_s1a70_residues_mean": pca_mean,
    }
    for sk in sparse_keys:
        indices = np.concatenate(idx_lists[sk]) if idx_lists[sk] else np.empty(0, dtype=np.int32)
        d_max = np.concatenate(max_lists[sk]) if max_lists[sk] else np.empty(0, dtype=np.float32)
        d_mean = np.concatenate(mean_lists[sk]) if mean_lists[sk] else np.empty(0, dtype=np.float32)
        out[f"{sk}_max"] = sp.csr_matrix((d_max, indices, indptrs[sk]), shape=(n_seq, d_sae))
        out[f"{sk}_mean"] = sp.csr_matrix((d_mean, indices, indptrs[sk]), shape=(n_seq, d_sae))
    return out


def cluster_cv_k_sparse_circuit(
    X: np.ndarray | sp.csr_matrix,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    k_values: tuple[int, ...] = (1, 2, 4, 8),
    signed_directions: bool = False,
    n_folds: int = 5,
    seed: int = 42,
    screen_top_m: int = 64,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> dict[int, dict[str, Any]]:
    """5-fold cluster-stratified CV for k-sparse circuits (k in {1, 2, 4, 8}).

    Inside each outer training fold ONLY:
      1. Screens top `screen_top_m` directions by exact training AUROC (signed for dense,
         non-negative for sparse).
      2. Runs greedy forward selection up to max(k_values) using 3-fold inner cluster-CV
         maximizing cluster-weighted AUROC with an L2-regularized logistic head.
      3. Fits final inner-CV-selected C on the outer training fold and scores held-out clusters.
    """
    y = np.asarray(y, dtype=np.int8)
    n_seq, n_dim = X.shape
    is_sparse = sp.issparse(X)
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1)
    rng = np.random.default_rng(seed)

    # Identical 5-fold cluster-stratified split to cluster_cv_single_best_equalized
    clu_y = np.array([int(y[codes == g].mean() >= 0.5) for g in range(G)])
    pos_clu = rng.permutation(np.nonzero(clu_y == 1)[0])
    neg_clu = rng.permutation(np.nonzero(clu_y == 0)[0])
    fold_of_clu = np.zeros(G, dtype=np.int64)
    for idx_i, g in enumerate(pos_clu):
        fold_of_clu[g] = idx_i % n_folds
    for idx_i, g in enumerate(neg_clu):
        fold_of_clu[g] = idx_i % n_folds
    fold_of_seq = fold_of_clu[codes]

    k_max = max(k_values)
    oof_by_k = {kv: np.zeros(n_seq, dtype=np.float64) for kv in k_values}
    dirs_by_k: dict[int, list[list[int]]] = {kv: [] for kv in k_values}

    for f in range(n_folds):
        tr_idx = np.nonzero(fold_of_seq != f)[0]
        va_idx = np.nonzero(fold_of_seq == f)[0]
        y_tr = y[tr_idx]
        clu_tr = cluster_ids[tr_idx]
        cw_tr = _sequence_and_cluster_weights(clu_tr)

        # Step 1: Screen top candidate directions strictly on outer training fold
        if is_sparse:
            X_tr_csc = X[tr_idx].tocsc()
            aucs, _ = _sparse_exact_auroc_auprc(X_tr_csc, y_tr)
            aucs = np.nan_to_num(aucs, nan=0.5)
            # Include both positive-associated and negative-associated (chymotrypsin-preferring!)
            # sparse latents for balanced 2-class within-S1A discrimination!
            eff = np.maximum(aucs, 1.0 - aucs)
            m_take = min(screen_top_m, n_dim)
            cand_cols = np.argsort(eff)[::-1][:m_take]
            X_tr_c = X_tr_csc[:, cand_cols].toarray().astype(np.float64)
            X_va_c = X[va_idx][:, cand_cols].toarray().astype(np.float64)
        else:
            X_tr_d = np.asarray(X[tr_idx], dtype=np.float64)
            eff = np.full(n_dim, 0.5, dtype=np.float64)
            for j in range(n_dim):
                col = X_tr_d[:, j]
                if np.ptp(col) == 0.0:
                    continue
                a = float(roc_auc_score(y_tr, col))
                eff[j] = max(a, 1.0 - a) if signed_directions else a
            m_take = min(screen_top_m, n_dim)
            cand_cols = np.argsort(eff)[::-1][:m_take]
            X_tr_c = X_tr_d[:, cand_cols]
            X_va_c = np.asarray(X[va_idx], dtype=np.float64)[:, cand_cols]

        # Inner 3-fold cluster-stratified split on outer training fold
        in_codes, _ = pd.factorize(pd.Series(clu_tr).astype(str), sort=True)
        in_G = int(in_codes.max() + 1)
        in_rng = np.random.default_rng(seed + 100 + f)
        in_cy = np.array([int(y_tr[in_codes == g].mean() >= 0.5) for g in range(in_G)])
        in_pos = in_rng.permutation(np.nonzero(in_cy == 1)[0])
        in_neg = in_rng.permutation(np.nonzero(in_cy == 0)[0])
        in_fold_clu = np.zeros(in_G, dtype=np.int64)
        for ii, g in enumerate(in_pos):
            in_fold_clu[g] = ii % 3
        for ii, g in enumerate(in_neg):
            in_fold_clu[g] = ii % 3
        in_fold_seq = in_fold_clu[in_codes]

        scaler_full = StandardScaler()
        X_tr_std = scaler_full.fit_transform(X_tr_c)
        X_va_std = scaler_full.transform(X_va_c)

        # Step 2: Greedy forward selection up to k_max maximizing inner-CV cluster-weighted AUROC
        selected_local: list[int] = []
        remaining = list(range(len(cand_cols)))
        for step_k in range(1, min(k_max, len(cand_cols)) + 1):
            best_j = remaining[0]
            best_score = -1.0
            for j_cand in remaining:
                cols = selected_local + [j_cand]
                in_oof = np.zeros(len(y_tr), dtype=np.float64)
                for inf in range(3):
                    itr = in_fold_seq != inf
                    iva = in_fold_seq == inf
                    if len(np.unique(y_tr[itr])) < 2:
                        continue
                    clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs")
                    clf.fit(X_tr_std[itr][:, cols], y_tr[itr], sample_weight=cw_tr[itr])
                    in_oof[iva] = clf.decision_function(X_tr_std[iva][:, cols])
                sc = float(roc_auc_score(y_tr, in_oof, sample_weight=cw_tr))
                if sc > best_score:
                    best_score = sc
                    best_j = j_cand
            selected_local.append(best_j)
            remaining.remove(best_j)

            if step_k in k_values:
                # Select best C via inner 3-fold CV for this exact k-sparse feature set
                best_c = c_grid[0]
                best_c_sc = -1.0
                for c_val in c_grid:
                    in_oof = np.zeros(len(y_tr), dtype=np.float64)
                    for inf in range(3):
                        itr = in_fold_seq != inf
                        iva = in_fold_seq == inf
                        if len(np.unique(y_tr[itr])) < 2:
                            continue
                        clf = LogisticRegression(C=c_val, max_iter=400, solver="lbfgs")
                        clf.fit(X_tr_std[itr][:, selected_local], y_tr[itr], sample_weight=cw_tr[itr])
                        in_oof[iva] = clf.decision_function(X_tr_std[iva][:, selected_local])
                    sc = float(roc_auc_score(y_tr, in_oof, sample_weight=cw_tr))
                    if sc > best_c_sc:
                        best_c_sc = sc
                        best_c = c_val

                clf_final = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs")
                clf_final.fit(X_tr_std[:, selected_local], y_tr, sample_weight=cw_tr)
                tr_dec = clf_final.decision_function(X_tr_std[:, selected_local])
                va_dec = clf_final.decision_function(X_va_std[:, selected_local])
                oof_by_k[step_k][va_idx] = (va_dec - float(tr_dec.mean())) / max(float(tr_dec.std()), 1e-8)
                dirs_by_k[step_k].append([int(cand_cols[j]) for j in selected_local])

    return {
        kv: {
            "oof_scores": oof_by_k[kv],
            "selected_dirs_per_fold": dirs_by_k[kv],
            "n_unique_selected_dirs": len({d for sub in dirs_by_k[kv] for d in sub}),
        }
        for kv in k_values
    }


@torch.no_grad()
def inspect_top_s1_pocket_latents_biochemically(
    s1a_df: pd.DataFrame,
    s1a_raw_acts: list[np.ndarray],
    residue_bundle: dict[str, Any],
    id_sae: torch.nn.Module,
    id_mean: torch.Tensor,
    id_std: torch.Tensor,
    latent_ids: list[int],
    task_label_mask: np.ndarray,
    task_y: np.ndarray,
    device: str = "cuda:0",
    batch_tokens: int = 8192,
) -> tuple[pd.DataFrame, dict[int, list[int]]]:
    """Biochemically inspect where top S1-pocket latents fire relative to catalytic Ser195.

    In canonical S1A chymotrypsin-fold serine proteases:
      - Primary S1-pocket bottom determinant Asp189 (trypsin) / Ser189 (chymotrypsin) sits
        almost universally at offset (pos - pos_ser195) == -6 (checked within [-8, -4]).
      - S1-pocket wall residues Gly216..Gly226 sit roughly at offset +16..+34 from Ser195.
    Computes exact peak-offset fractions, amino-acid identity at peak residue, active-token
    breadth, normalized positional entropy, and representative 11-AA windows.
    """
    dev = torch.device(device)
    id_sae = id_sae.to(dev).eval()
    id_m = id_mean.to(device=dev, dtype=torch.float32)
    id_s = id_std.to(device=dev, dtype=torch.float32)

    offsets = residue_bundle["offsets"]
    lengths = residue_bundle["lengths"]
    y_ser = residue_bundle["targets"]["act_site_ser_exact"]["y_tok"]
    y_his = residue_bundle["targets"]["act_site_his_exact"]["y_tok"]
    y_134 = residue_bundle["targets"]["ps00134_span"]["y_tok"]
    y_135 = residue_bundle["targets"]["ps00135_span"]["y_tok"]

    X_raw_all = np.concatenate([a.astype(np.float16, copy=False) for a in s1a_raw_acts], axis=0)
    total_tokens = len(X_raw_all)
    lid_arr = np.array(latent_ids, dtype=np.int64)
    lid_t = torch.from_numpy(lid_arr).to(dev)

    Z = np.empty((total_tokens, len(lid_arr)), dtype=np.float32)
    for st in range(0, total_tokens, batch_tokens):
        en = min(total_tokens, st + batch_tokens)
        xb = torch.from_numpy(X_raw_all[st:en]).to(dev, dtype=torch.float32)
        x_in = (xb - id_m) / id_s
        out = id_sae(x_in)
        Z[st:en] = out["z"].index_select(1, lid_t).cpu().numpy()

    # Map each sequence with verified catalytic Ser195 to its 0-based position
    ser_pos_per_seq: dict[int, int] = {}
    for s_i in range(len(s1a_df)):
        s0, s1 = int(offsets[s_i]), int(offsets[s_i + 1])
        sp_idx = np.flatnonzero(y_ser[s0:s1] == 1)
        if len(sp_idx) == 1:
            ser_pos_per_seq[s_i] = int(sp_idx[0])

    # Restrict inspection to sequences in this EC task that also have verified Ser195
    task_seq_indices = np.flatnonzero(task_label_mask)
    y_by_seq = {int(s_i): int(task_y[k_i]) for k_i, s_i in enumerate(task_seq_indices)}

    rows = []
    offset_hist_by_latent: dict[int, list[int]] = {}
    for li, fid in enumerate(lid_arr):
        col = Z[:, li]
        peak_offsets: list[int] = []
        peak_aas: list[str] = []
        peak_in_s189 = 0
        peak_in_wall = 0
        peak_in_ps134 = 0
        peak_in_ps135 = 0
        active_counts: list[int] = []
        norm_ents: list[float] = []
        pos_fire = 0
        neg_fire = 0
        n_pos_eval = 0
        n_neg_eval = 0
        top_windows: list[tuple[float, str, int, int, str]] = []

        for s_i in task_seq_indices:
            cls_y = y_by_seq[int(s_i)]
            if cls_y == 1:
                n_pos_eval += 1
            else:
                n_neg_eval += 1

            s0, s1 = int(offsets[s_i]), int(offsets[s_i + 1])
            seg = col[s0:s1]
            nz = seg > 0
            k_nz = int(nz.sum())
            if k_nz == 0:
                continue
            if cls_y == 1:
                pos_fire += 1
            else:
                neg_fire += 1

            L = int(lengths[s_i])
            active_counts.append(k_nz)
            p_seg = seg[nz] / float(seg[nz].sum())
            h_val = -float(np.sum(p_seg * np.log(np.maximum(p_seg, 1e-12))))
            norm_ents.append(h_val / float(np.log(max(2, L))))

            p_max = int(np.argmax(seg))
            seq_str = str(s1a_df.iloc[s_i]["sequence"])
            peak_aas.append(seq_str[p_max])
            if y_134[s0 + p_max] == 1:
                peak_in_ps134 += 1
            if y_135[s0 + p_max] == 1:
                peak_in_ps135 += 1

            if int(s_i) in ser_pos_per_seq:
                rel_off = p_max - ser_pos_per_seq[int(s_i)]
                peak_offsets.append(rel_off)
                if -8 <= rel_off <= -4:
                    peak_in_s189 += 1
                if 16 <= rel_off <= 34:
                    peak_in_wall += 1

            w_lo, w_hi = max(0, p_max - 5), min(L, p_max + 6)
            win = seq_str[w_lo:w_hi]
            rel_s = p_max - ser_pos_per_seq[int(s_i)] if int(s_i) in ser_pos_per_seq else 9999
            top_windows.append((float(seg[p_max]), str(s1a_df.iloc[s_i]["accession"]), cls_y, rel_s, win))

        offset_hist_by_latent[int(fid)] = peak_offsets
        top_windows.sort(key=lambda t: t[0], reverse=True)
        n_off = max(1, len(peak_offsets))
        n_fire = max(1, len(peak_aas))
        aa_counts = pd.Series(peak_aas).value_counts().head(4).to_dict() if peak_aas else {}
        top_aa_str = ";".join(f"{aa}:{cnt}" for aa, cnt in aa_counts.items())
        ex_str = " | ".join(
            f"{acc}(y={yy},off={ro:+d}):{w}" if ro != 9999 else f"{acc}(y={yy}):{w}"
            for _, acc, yy, ro, w in top_windows[:3]
        )

        rows.append(
            {
                "latent_id": int(fid),
                "n_firing_task_seqs": len(peak_aas),
                "pos_firing_rate": round(pos_fire / max(1, n_pos_eval), 4),
                "neg_firing_rate": round(neg_fire / max(1, n_neg_eval), 4),
                "mean_active_tokens": round(float(np.mean(active_counts)) if active_counts else 0.0, 2),
                "mean_norm_pos_entropy": round(float(np.mean(norm_ents)) if norm_ents else 0.0, 4),
                "n_firing_with_ser195": len(peak_offsets),
                "median_peak_offset_vs_ser195": round(float(np.median(peak_offsets)), 1) if peak_offsets else float("nan"),
                "iqr_peak_offset_vs_ser195": round(float(np.percentile(peak_offsets, 75) - np.percentile(peak_offsets, 25)), 1) if peak_offsets else float("nan"),
                "frac_peak_near_s189_m8_m4": round(peak_in_s189 / n_off, 4) if peak_offsets else float("nan"),
                "frac_peak_near_s1_wall_p16_p34": round(peak_in_wall / n_off, 4) if peak_offsets else float("nan"),
                "frac_peak_in_ps00134": round(peak_in_ps134 / n_fire, 4),
                "frac_peak_in_ps00135": round(peak_in_ps135 / n_fire, 4),
                "top_peak_amino_acids": top_aa_str,
                "top3_peak_windows": ex_str,
            }
        )
    return pd.DataFrame(rows), offset_hist_by_latent
