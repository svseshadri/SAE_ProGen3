"""Stage 2 comparative mechanistic interpretability & specificity evaluation.

Neutrally evaluates frozen Trial 140 SAE (32,768 latents, TopK=32) against:
  - Native ProGen-3 Layer-6 activations (384-D, signed)
  - Corpus-Matched benign-only PCA-384 & PCA-32 (fit on Trial 140 train_index.csv, 0 S1A seqs)
  - 5-seed width-matched untrained Random 32K TopK-32 (seeds 1001..1005)
  - Segregated non-equivalent s1a70_train PCA-384 (explicitly flagged non-equivalent)

Modules:
  2.1 Sparse Specificity (<5% and <1% background firing ceilings on BOTH curation_matched
      and hard_negative_s8, comparing natural zero-threshold firing AND equalized OOF
      calibrated-threshold firing under 5-fold cluster-stratified CV).
  2.2 Residue-Level Motif Localization (PS00134 6-AA His motif, PS00135 12-AA Ser motif,
      and UniProtKB verified ft_act_site single-residue Catalytic His & Catalytic Ser,
      via exact two-pass GPU streaming 5-fold cluster-stratified CV) + Neutral Pooling
      Mechanism Test (max-selected vs mean-selected Trial 140 latents).
  2.3 Within-Family S1A Discrimination (PS00134, PS00135, authoritative EC trypsin vs
      chymotrypsin, and EC trypsin/kallikrein vs chymotrypsin/elastase).
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch

from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    _sparse_exact_auroc_auprc,
    cluster_cv_single_best_equalized,
)

# Official Expasy PROSITE patterns (verified 3,059/3,059 exact match vs UniProt xref_prosite
# and 10/10 exact 1-based coordinate match vs EBI InterPro PROSITE API).
PS00134_REGEX = re.compile(r"[LIVM][ST]A[STAG]HC")
PS00135_REGEX = re.compile(r"[DNSTAGC][GSTAPIMVQH]..G[DE]SG[GS][SAPHV][LIVMFYWH][LIVMFYSTANQH]")
ACT_SITE_REGEX = re.compile(r"ACT_SITE\s+(\d+)")


def _binary_metrics_weighted(
    y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
) -> dict[str, float]:
    """Weighted Precision, Recall, F1, positive firing rate, and negative firing rate."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_pred, dtype=np.int8)
    w = np.ones_like(y, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    tp = float(w[(y == 1) & (p == 1)].sum())
    fp = float(w[(y == 0) & (p == 1)].sum())
    fn = float(w[(y == 1) & (p == 0)].sum())
    tn = float(w[(y == 0) & (p == 0)].sum())
    pos_w = tp + fn
    neg_w = fp + tn

    prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    rec = tp / pos_w if pos_w > 0.0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    fpr = fp / neg_w if neg_w > 0.0 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pos_firing_rate": rec,
        "neg_firing_rate": fpr,
    }


def _noskill_binary_metrics(prevalence: float, firing_ceiling: float) -> dict[str, float]:
    """Expected no-skill Precision, Recall, and F1 for a random predictor firing at rate alpha."""
    prec = float(prevalence)
    rec = float(firing_ceiling)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"noskill_precision": prec, "noskill_recall": rec, "noskill_f1": f1}


def _strict_upper_threshold(neg_scores: np.ndarray, max_fpr: float) -> float:
    """Return threshold tau so that strictly (neg_scores > tau) has FPR <= max_fpr even with ties."""
    s_desc = np.sort(np.asarray(neg_scores, dtype=np.float64))[::-1]
    n_neg = len(s_desc)
    if n_neg == 0:
        return float("inf")
    k_max = int(np.floor(max_fpr * n_neg))
    if k_max <= 0:
        return float(s_desc[0])
    if k_max >= n_neg:
        return float(s_desc[-1]) - 1e-12
    return float(s_desc[k_max])


def _paired_cluster_bootstrap_binary(
    y: np.ndarray,
    pred_rep: np.ndarray,
    pred_ref: np.ndarray | None,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Exact O(G * B) paired cluster-level bootstrap for seq-weighted & cluster-weighted binary F1/Recall/Precision."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(pred_rep, dtype=np.int8)
    cw = _sequence_and_cluster_weights(clusters)

    seq_m = _binary_metrics_weighted(y, p, None)
    cw_m = _binary_metrics_weighted(y, p, cw)
    ref_seq_m = _binary_metrics_weighted(y, pred_ref, None) if pred_ref is not None else None
    ref_cw_m = _binary_metrics_weighted(y, pred_ref, cw) if pred_ref is not None else None

    # Pre-aggregate per-cluster sufficient stats (exact equivalence to resampling sequences by cluster!)
    uniq_clu, inv = np.unique(clusters, return_inverse=True)
    n_clu = len(uniq_clu)
    pos = (y == 1).astype(np.float64)
    neg = (y == 0).astype(np.float64)

    def _clu_sums(pred_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pr = (pred_arr == 1).astype(np.float64)
        tp_s = np.bincount(inv, weights=pos * pr, minlength=n_clu)
        fp_s = np.bincount(inv, weights=neg * pr, minlength=n_clu)
        fn_s = np.bincount(inv, weights=pos * (1.0 - pr), minlength=n_clu)
        tn_s = np.bincount(inv, weights=neg * (1.0 - pr), minlength=n_clu)
        tp_c = np.bincount(inv, weights=cw * pos * pr, minlength=n_clu)
        fp_c = np.bincount(inv, weights=cw * neg * pr, minlength=n_clu)
        fn_c = np.bincount(inv, weights=cw * pos * (1.0 - pr), minlength=n_clu)
        tn_c = np.bincount(inv, weights=cw * neg * (1.0 - pr), minlength=n_clu)
        return tp_s, fp_s, fn_s, tn_s, tp_c, fp_c, fn_c, tn_c

    r_stats = _clu_sums(p)
    ref_stats = _clu_sums(pred_ref) if pred_ref is not None else None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clu, size=(n_boot, n_clu))

    def _boot_f1_rec_fpr(st: tuple[np.ndarray, ...], use_cw: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        off = 4 if use_cw else 0
        tp = st[off][idx].sum(axis=1)
        fp = st[off + 1][idx].sum(axis=1)
        fn = st[off + 2][idx].sum(axis=1)
        tn = st[off + 3][idx].sum(axis=1)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        fpr = np.divide(fp, fp + tn, out=np.zeros_like(fp), where=(fp + tn) > 0)
        return f1, rec, fpr

    b_sf1, b_srec, b_sfpr = _boot_f1_rec_fpr(r_stats, False)
    b_cf1, b_crec, b_cfpr = _boot_f1_rec_fpr(r_stats, True)

    out: dict[str, float] = {
        "seq_precision": round(seq_m["precision"], 6),
        "seq_recall": round(seq_m["recall"], 6),
        "seq_recall_ci_low": round(float(np.percentile(b_srec, 2.5)), 6),
        "seq_recall_ci_high": round(float(np.percentile(b_srec, 97.5)), 6),
        "seq_f1": round(seq_m["f1"], 6),
        "seq_f1_ci_low": round(float(np.percentile(b_sf1, 2.5)), 6),
        "seq_f1_ci_high": round(float(np.percentile(b_sf1, 97.5)), 6),
        "seq_actual_bg_fpr": round(seq_m["neg_firing_rate"], 6),
        "seq_actual_bg_fpr_ci_high": round(float(np.percentile(b_sfpr, 97.5)), 6),
        "cw_precision": round(cw_m["precision"], 6),
        "cw_recall": round(cw_m["recall"], 6),
        "cw_recall_ci_low": round(float(np.percentile(b_crec, 2.5)), 6),
        "cw_recall_ci_high": round(float(np.percentile(b_crec, 97.5)), 6),
        "cw_f1": round(cw_m["f1"], 6),
        "cw_f1_ci_low": round(float(np.percentile(b_cf1, 2.5)), 6),
        "cw_f1_ci_high": round(float(np.percentile(b_cf1, 97.5)), 6),
        "cw_actual_bg_fpr": round(cw_m["neg_firing_rate"], 6),
    }

    if ref_stats is not None and ref_seq_m is not None and ref_cw_m is not None:
        r_sf1, r_srec, _ = _boot_f1_rec_fpr(ref_stats, False)
        r_cf1, r_crec, _ = _boot_f1_rec_fpr(ref_stats, True)
        d_sf1 = b_sf1 - r_sf1
        d_cf1 = b_cf1 - r_cf1
        d_crec = b_crec - r_crec
        out.update(
            {
                "seq_delta_f1_vs_ref": round(seq_m["f1"] - ref_seq_m["f1"], 6),
                "seq_delta_f1_ci_low": round(float(np.percentile(d_sf1, 2.5)), 6),
                "seq_delta_f1_ci_high": round(float(np.percentile(d_sf1, 97.5)), 6),
                "cw_delta_f1_vs_ref": round(cw_m["f1"] - ref_cw_m["f1"], 6),
                "cw_delta_f1_ci_low": round(float(np.percentile(d_cf1, 2.5)), 6),
                "cw_delta_f1_ci_high": round(float(np.percentile(d_cf1, 97.5)), 6),
                "cw_delta_recall_vs_ref": round(cw_m["recall"] - ref_cw_m["recall"], 6),
                "cw_delta_recall_ci_low": round(float(np.percentile(d_crec, 2.5)), 6),
                "cw_delta_recall_ci_high": round(float(np.percentile(d_crec, 97.5)), 6),
            }
        )
    else:
        for k in [
            "seq_delta_f1_vs_ref",
            "seq_delta_f1_ci_low",
            "seq_delta_f1_ci_high",
            "cw_delta_f1_vs_ref",
            "cw_delta_f1_ci_low",
            "cw_delta_f1_ci_high",
            "cw_delta_recall_vs_ref",
            "cw_delta_recall_ci_low",
            "cw_delta_recall_ci_high",
        ]:
            out[k] = float("nan")
    return out


def evaluate_sparse_specificity_cv(
    X: np.ndarray | sp.csr_matrix,
    y: np.ndarray,
    clusters: np.ndarray,
    max_bg_fpr: float,
    regime: str,
    signed_directions: bool,
    n_folds: int = 5,
    seed: int = 42,
    top_k_screen: int = 256,
) -> dict[str, Any]:
    """5-fold cluster-stratified CV evaluation under hard background firing-rate ceiling.

    Regimes:
      - 'natural_zero_threshold': threshold-free binary firing (score > 0), selecting best
        direction among candidates with training-fold negative firing rate < max_bg_fpr.
      - 'oof_calibrated_threshold': 1-parameter threshold tau calibrated strictly on training-fold
        negatives so training-fold FPR <= max_bg_fpr, selecting best (dir, sign, tau) by train F1.
    """
    y = np.asarray(y, dtype=np.int8)
    n = len(y)
    is_sparse = sp.issparse(X)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    # Full-cohort descriptive count of natural sparse features meeting ceiling
    neg_all = y == 0
    if is_sparse:
        csc_all = X.tocsc()
        neg_nnz_all = np.asarray((csc_all[neg_all] > 0).sum(axis=0)).ravel()
        n_natural_full = int((neg_nnz_all / max(1, int(neg_all.sum())) < max_bg_fpr).sum())
    else:
        neg_nnz_all = (X[neg_all] > 0).sum(axis=0)
        n_natural_full = int((neg_nnz_all / max(1, int(neg_all.sum())) < max_bg_fpr).sum())

    oof_pred = np.zeros(n, dtype=np.int8)
    fold_dirs: list[tuple[int, int]] = []
    fold_taus: list[float] = []
    feasible_folds = 0

    for tr_idx, te_idx in sgkf.split(np.zeros(n), y, clusters):
        y_tr = y[tr_idx]
        pos_tr = y_tr == 1
        neg_tr = y_tr == 0
        n_pos_tr = int(pos_tr.sum())
        n_neg_tr = int(neg_tr.sum())

        if regime == "natural_zero_threshold":
            if is_sparse:
                csc_tr = X[tr_idx].tocsc()
                pos_hits = np.asarray((csc_tr[pos_tr] > 0).sum(axis=0)).ravel().astype(np.float64)
                neg_hits = np.asarray((csc_tr[neg_tr] > 0).sum(axis=0)).ravel().astype(np.float64)
                fprs = neg_hits / max(1, n_neg_tr)
                elig = np.where((fprs < max_bg_fpr) & (pos_hits > 0))[0]
                if len(elig) == 0:
                    continue
                tp = pos_hits[elig]
                fp = neg_hits[elig]
                prec = tp / np.maximum(tp + fp, 1e-12)
                rec = tp / max(1, n_pos_tr)
                f1s = np.where((prec + rec) > 0, 2.0 * prec * rec / (prec + rec), 0.0)
                best_j = int(elig[int(np.argmax(f1s))])
                best_sgn = 1
                best_tau = 0.0
                te_col = X[te_idx, best_j].toarray().ravel()
            else:
                X_tr = np.asarray(X[tr_idx], dtype=np.float32)
                best_f1 = -1.0
                best_j, best_sgn, best_tau = -1, 1, 0.0
                signs = (1, -1) if signed_directions else (1,)
                for sgn in signs:
                    fired = (sgn * X_tr) > 0.0
                    pos_hits = fired[pos_tr].sum(axis=0).astype(np.float64)
                    neg_hits = fired[neg_tr].sum(axis=0).astype(np.float64)
                    fprs = neg_hits / max(1, n_neg_tr)
                    elig = np.where((fprs < max_bg_fpr) & (pos_hits > 0))[0]
                    if len(elig) == 0:
                        continue
                    tp = pos_hits[elig]
                    fp = neg_hits[elig]
                    prec = tp / np.maximum(tp + fp, 1e-12)
                    rec = tp / max(1, n_pos_tr)
                    f1s = np.where((prec + rec) > 0, 2.0 * prec * rec / (prec + rec), 0.0)
                    k_b = int(np.argmax(f1s))
                    if float(f1s[k_b]) > best_f1:
                        best_f1 = float(f1s[k_b])
                        best_j = int(elig[k_b])
                        best_sgn = sgn
                if best_j < 0:
                    continue
                te_col = best_sgn * np.asarray(X[te_idx, best_j], dtype=np.float32).ravel()

            feasible_folds += 1
            fold_dirs.append((best_j, best_sgn))
            fold_taus.append(best_tau)
            oof_pred[te_idx] = (te_col > best_tau).astype(np.int8)

        elif regime == "oof_calibrated_threshold":
            if is_sparse:
                csc_tr = X[tr_idx].tocsc()
                # Union of top_k_screen by exact training AUROC and top_k_screen natural-sparse F1
                aucs, _ = _sparse_exact_auroc_auprc(csc_tr, y_tr)
                aucs = np.nan_to_num(aucs, nan=0.5)
                top_auc = np.argsort(aucs)[::-1][:top_k_screen]
                pos_hits = np.asarray((csc_tr[pos_tr] > 0).sum(axis=0)).ravel().astype(np.float64)
                neg_hits = np.asarray((csc_tr[neg_tr] > 0).sum(axis=0)).ravel().astype(np.float64)
                nat_mask = (neg_hits / max(1, n_neg_tr)) < max_bg_fpr
                nat_f1 = np.where(nat_mask & (pos_hits > 0), 2 * pos_hits / np.maximum(pos_hits + neg_hits + n_pos_tr, 1e-12), -1.0)
                top_nat = np.argsort(nat_f1)[::-1][:top_k_screen]
                cand_cols = np.unique(np.concatenate([top_auc, top_nat]))
                X_tr_cand = csc_tr[:, cand_cols].toarray().astype(np.float64)
                signs = (1,)
            else:
                X_tr_cand = np.asarray(X[tr_idx], dtype=np.float64)
                cand_cols = np.arange(X_tr_cand.shape[1])
                signs = (1, -1) if signed_directions else (1,)

            best_f1 = -1.0
            best_j, best_sgn, best_tau = int(cand_cols[0]), 1, float("inf")
            for ci, j in enumerate(cand_cols):
                col = X_tr_cand[:, ci]
                for sgn in signs:
                    sc = col if sgn == 1 else -col
                    tau = _strict_upper_threshold(sc[neg_tr], max_bg_fpr)
                    tp = float((sc[pos_tr] > tau).sum())
                    fp = float((sc[neg_tr] > tau).sum())
                    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    rec = tp / max(1, n_pos_tr)
                    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    if f1 > best_f1:
                        best_f1 = f1
                        best_j = int(j)
                        best_sgn = sgn
                        best_tau = tau

            feasible_folds += 1
            fold_dirs.append((best_j, best_sgn))
            fold_taus.append(best_tau)
            if is_sparse:
                te_col = X[te_idx, best_j].toarray().ravel().astype(np.float64)
            else:
                te_col = np.asarray(X[te_idx, best_j], dtype=np.float64).ravel()
            if best_sgn == -1:
                te_col = -te_col
            oof_pred[te_idx] = (te_col > best_tau).astype(np.int8)
        else:
            raise ValueError(f"Unknown regime: {regime}")

    return {
        "feasible": feasible_folds == n_folds,
        "feasible_folds": feasible_folds,
        "n_natural_full_meeting_ceiling": n_natural_full,
        "n_unique_cv_dirs": len(set(fold_dirs)),
        "fold_dirs": fold_dirs,
        "fold_taus": [round(float(t), 6) for t in fold_taus],
        "oof_pred": oof_pred,
    }


def build_s1a_residue_masks(
    s1a_df: pd.DataFrame,
    uniprot_tsv_path: Path,
) -> dict[str, Any]:
    """Construct exact residue-level ground-truth masks aligned to s1a_df sequences.

    Targets:
      - ps00134_span: 6-AA official PROSITE PS00134 span across all 3,059 S1A sequences.
      - ps00135_span: 12-AA official PROSITE PS00135 span across all 3,059 S1A sequences.
      - act_site_his_exact: UniProtKB verified ft_act_site catalytic His (1-AA) across
        sequences with exact UniProt sequence match & verified ACT_SITE His.
      - act_site_ser_exact: UniProtKB verified ft_act_site catalytic Ser (1-AA) across
        sequences with exact UniProt sequence match & verified ACT_SITE Ser.
    Also extracts authoritative UniProt EC labels for within-S1A S1 pocket specificity.
    """
    u_df = pd.read_csv(uniprot_tsv_path, sep="\t", dtype=str).fillna("").drop_duplicates(subset=["Entry"])
    u_map = u_df.set_index("Entry").to_dict(orient="index")

    n_seq = len(s1a_df)
    lengths = s1a_df["sequence"].str.len().to_numpy(dtype=np.int64)
    offsets = np.zeros(n_seq + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total_tokens = int(offsets[-1])

    y_134 = np.zeros(total_tokens, dtype=np.int8)
    y_135 = np.zeros(total_tokens, dtype=np.int8)
    y_his = np.zeros(total_tokens, dtype=np.int8)
    y_ser = np.zeros(total_tokens, dtype=np.int8)
    eval_his = np.zeros(total_tokens, dtype=np.bool_)
    eval_ser = np.zeros(total_tokens, dtype=np.bool_)
    tok_seq_idx = np.empty(total_tokens, dtype=np.int32)

    ec_labels: list[str] = []
    merops_labels: list[str] = []
    has_verified_act_his = np.zeros(n_seq, dtype=np.bool_)
    has_verified_act_ser = np.zeros(n_seq, dtype=np.bool_)
    has_ps134 = np.zeros(n_seq, dtype=np.int8)
    has_ps135 = np.zeros(n_seq, dtype=np.int8)

    for i, row in enumerate(s1a_df.itertuples(index=False)):
        seq = str(row.sequence)
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        tok_seq_idx[s0:s1] = i

        m134 = list(PS00134_REGEX.finditer(seq))
        if m134:
            has_ps134[i] = 1
            for mm in m134:
                y_134[s0 + mm.start() : s0 + mm.end()] = 1

        m135 = list(PS00135_REGEX.finditer(seq))
        if m135:
            has_ps135[i] = 1
            for mm in m135:
                y_135[s0 + mm.start() : s0 + mm.end()] = 1

        u_rec = u_map.get(str(row.accession))
        if u_rec is not None:
            ec_labels.append(str(u_rec.get("EC number", "")).strip())
            merops_labels.append(str(u_rec.get("MEROPS", "")).strip())
            if str(u_rec.get("Sequence", "")) == seq:
                pos_list = [int(x) for x in ACT_SITE_REGEX.findall(str(u_rec.get("Active site", "")))]
                his_p = [p for p in pos_list if 1 <= p <= len(seq) and seq[p - 1] == "H"]
                ser_p = [p for p in pos_list if 1 <= p <= len(seq) and seq[p - 1] == "S"]
                if his_p:
                    has_verified_act_his[i] = True
                    eval_his[s0:s1] = True
                    for p in his_p:
                        y_his[s0 + p - 1] = 1
                if ser_p:
                    has_verified_act_ser[i] = True
                    eval_ser[s0:s1] = True
                    for p in ser_p:
                        y_ser[s0 + p - 1] = 1
        else:
            ec_labels.append("")
            merops_labels.append("")

    return {
        "offsets": offsets,
        "lengths": lengths,
        "total_tokens": total_tokens,
        "tok_seq_idx": tok_seq_idx,
        "targets": {
            "ps00134_span": {"y_tok": y_134, "eval_mask": np.ones(total_tokens, dtype=np.bool_), "seq_mask": np.ones(n_seq, dtype=np.bool_)},
            "ps00135_span": {"y_tok": y_135, "eval_mask": np.ones(total_tokens, dtype=np.bool_), "seq_mask": np.ones(n_seq, dtype=np.bool_)},
            "act_site_his_exact": {"y_tok": y_his, "eval_mask": eval_his, "seq_mask": has_verified_act_his},
            "act_site_ser_exact": {"y_tok": y_ser, "eval_mask": eval_ser, "seq_mask": has_verified_act_ser},
        },
        "has_ps134": has_ps134,
        "has_ps135": has_ps135,
        "ec_labels": np.array(ec_labels, dtype=object),
        "merops_labels": np.array(merops_labels, dtype=object),
    }


def _token_cluster_weights(tok_seq_idx: np.ndarray, clusters_per_seq: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Assign each token weight 1 / (cluster_size * seq_len) so every independent cluster sums to 1.0."""
    seq_cw = _sequence_and_cluster_weights(clusters_per_seq)
    seq_tok_w = seq_cw / np.maximum(lengths.astype(np.float64), 1.0)
    return seq_tok_w[tok_seq_idx]


def _fast_binned_cluster_bootstrap_auprc(
    y_tok: np.ndarray,
    scores_rep: np.ndarray,
    scores_ref: np.ndarray | None,
    tok_clu_inv: np.ndarray,
    n_clu: int,
    tok_cw: np.ndarray,
    n_boot: int = 1000,
    n_bins: int = 2048,
    seed: int = 42,
) -> dict[str, float]:
    """Exact unbinned OOF AUPRC point estimates + fine-grid (2048-bin) paired cluster bootstrap CIs."""
    y = np.asarray(y_tok, dtype=np.int8)
    s = np.asarray(scores_rep, dtype=np.float64)
    tw_auprc = float(average_precision_score(y, s))
    cw_auprc = float(average_precision_score(y, s, sample_weight=tok_cw))

    def _build_clu_hist(sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Quantile bin edges focusing resolution on nonzero/upper range while preserving exact 0 bin
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(sc, qs))
        if len(edges) < 2:
            edges = np.array([sc.min() - 1.0, sc.max() + 1.0])
        # Reverse bin index so bin 0 = highest score!
        b = np.searchsorted(edges[1:-1], sc, side="right")
        nb = len(edges) - 1
        b_rev = (nb - 1) - b
        # Per-cluster [n_clu, nb] histograms for pos/tot under token-weight and cluster-weight
        flat_idx = tok_clu_inv * nb + b_rev
        pos_f = (y == 1).astype(np.float64)
        pos_tw = np.bincount(flat_idx, weights=pos_f, minlength=n_clu * nb).reshape(n_clu, nb)
        tot_tw = np.bincount(flat_idx, minlength=n_clu * nb).astype(np.float64).reshape(n_clu, nb)
        pos_cw = np.bincount(flat_idx, weights=pos_f * tok_cw, minlength=n_clu * nb).reshape(n_clu, nb)
        tot_cw = np.bincount(flat_idx, weights=tok_cw, minlength=n_clu * nb).reshape(n_clu, nb)
        return pos_tw, tot_tw, pos_cw, tot_cw

    def _ap_from_hist(pos_h: np.ndarray, tot_h: np.ndarray) -> np.ndarray:
        # pos_h, tot_h: [B, nb] ordered highest-score -> lowest-score
        cum_tp = np.cumsum(pos_h, axis=1)
        cum_tot = np.cumsum(tot_h, axis=1)
        total_pos = np.maximum(cum_tp[:, -1:], 1e-12)
        prec = np.divide(cum_tp, cum_tot, out=np.zeros_like(cum_tp), where=cum_tot > 0)
        drec = pos_h / total_pos
        return (prec * drec).sum(axis=1)

    h_rep = _build_clu_hist(s)
    h_ref = _build_clu_hist(np.asarray(scores_ref, dtype=np.float64)) if scores_ref is not None else None

    rng = np.random.default_rng(seed)
    # Process bootstrap draws in chunks of 100 to keep memory tiny
    b_tw = np.empty(n_boot, dtype=np.float64)
    b_cw = np.empty(n_boot, dtype=np.float64)
    b_dtw = np.empty(n_boot, dtype=np.float64) if h_ref is not None else None
    b_dcw = np.empty(n_boot, dtype=np.float64) if h_ref is not None else None

    chunk = 100
    for st in range(0, n_boot, chunk):
        en = min(n_boot, st + chunk)
        cnts = np.zeros((en - st, n_clu), dtype=np.float64)
        draws = rng.integers(0, n_clu, size=(en - st, n_clu))
        for r_i in range(en - st):
            cnts[r_i] = np.bincount(draws[r_i], minlength=n_clu)
        ap_tw = _ap_from_hist(cnts @ h_rep[0], cnts @ h_rep[1])
        ap_cw = _ap_from_hist(cnts @ h_rep[2], cnts @ h_rep[3])
        b_tw[st:en] = ap_tw
        b_cw[st:en] = ap_cw
        if h_ref is not None and b_dtw is not None and b_dcw is not None:
            ref_tw = _ap_from_hist(cnts @ h_ref[0], cnts @ h_ref[1])
            ref_cw = _ap_from_hist(cnts @ h_ref[2], cnts @ h_ref[3])
            b_dtw[st:en] = ap_tw - ref_tw
            b_dcw[st:en] = ap_cw - ref_cw

    out = {
        "tok_oof_auprc": round(tw_auprc, 6),
        "tok_oof_auprc_ci_low": round(float(np.percentile(b_tw, 2.5)), 6),
        "tok_oof_auprc_ci_high": round(float(np.percentile(b_tw, 97.5)), 6),
        "cw_oof_auprc": round(cw_auprc, 6),
        "cw_oof_auprc_ci_low": round(float(np.percentile(b_cw, 2.5)), 6),
        "cw_oof_auprc_ci_high": round(float(np.percentile(b_cw, 97.5)), 6),
    }
    if scores_ref is not None and b_dtw is not None and b_dcw is not None:
        ref_tw_pt = float(average_precision_score(y, scores_ref))
        ref_cw_pt = float(average_precision_score(y, scores_ref, sample_weight=tok_cw))
        out.update(
            {
                "tok_delta_auprc_vs_ref": round(tw_auprc - ref_tw_pt, 6),
                "tok_delta_auprc_ci_low": round(float(np.percentile(b_dtw, 2.5)), 6),
                "tok_delta_auprc_ci_high": round(float(np.percentile(b_dtw, 97.5)), 6),
                "cw_delta_auprc_vs_ref": round(cw_auprc - ref_cw_pt, 6),
                "cw_delta_auprc_ci_low": round(float(np.percentile(b_dcw, 2.5)), 6),
                "cw_delta_auprc_ci_high": round(float(np.percentile(b_dcw, 97.5)), 6),
            }
        )
    else:
        for k in [
            "tok_delta_auprc_vs_ref",
            "tok_delta_auprc_ci_low",
            "tok_delta_auprc_ci_high",
            "cw_delta_auprc_vs_ref",
            "cw_delta_auprc_ci_low",
            "cw_delta_auprc_ci_high",
        ]:
            out[k] = float("nan")
    return out


def _optimal_f1_threshold(y_tr: np.ndarray, sc_tr: np.ndarray) -> tuple[float, float]:
    """Find threshold maximizing binary F1 on training tokens using 512 quantile grid + 0.0."""
    y = np.asarray(y_tr, dtype=np.int8)
    s = np.asarray(sc_tr, dtype=np.float64)
    pos_s = s[y == 1]
    if len(pos_s) == 0:
        return float("inf"), 0.0
    cands = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                np.quantile(pos_s, np.linspace(0.01, 0.99, 128)),
                np.quantile(s, np.linspace(0.90, 0.9995, 128)),
            ]
        )
    )
    # Sort tokens descending once for O(T log T + C) exact evaluation
    order = np.argsort(s)[::-1]
    s_sorted = s[order]
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted, dtype=np.float64)
    tot_pos = float(y_sorted.sum())
    # For each candidate tau, strictly s > tau corresponds to index count = searchsorted(-s_sorted, -tau, side='left')
    neg_s = -s_sorted
    counts = np.searchsorted(neg_s, -cands, side="left")
    valid = counts > 0
    best_f1 = -1.0
    best_tau = 0.0
    for idx_c in np.where(valid)[0]:
        c = int(counts[idx_c])
        tp = float(cum_tp[c - 1])
        f1 = (2.0 * tp) / (c + tot_pos) if (c + tot_pos) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(cands[idx_c])
    return best_tau, max(0.0, best_f1)


@torch.no_grad()
def evaluate_residue_localization_two_pass_gpu(
    s1a_raw_acts: list[np.ndarray],
    s1a_clusters: np.ndarray,
    residue_bundle: dict[str, Any],
    encoder_fn: Any,
    d_rep: int,
    signed_directions: bool,
    device: str = "cuda:0",
    n_folds: int = 5,
    seed: int = 42,
    top_k_screen: int = 32,
    batch_tokens: int = 8192,
) -> dict[str, dict[str, Any]]:
    """Exact two-pass GPU streaming 5-fold cluster-stratified CV for residue-level localization.

    Pass 1: Streams all ~800K S1A residue tokens on GPU to accumulate exact per-fold sufficient
            statistics across ALL d_rep directions (up to 32,768) for every residue target,
            shortlisting union of top-K directions by |point-biserial r| and natural-firing F1.
    Pass 2: Streams once more to extract exact [T, K_union] token activations ONLY for shortlisted
            directions, then performs exact training-fold AUPRC selection + F1 threshold calibration
            and returns held-out OOF token scores & binary predictions per target.
    """
    n_seq = len(s1a_raw_acts)
    offsets = residue_bundle["offsets"]
    total_tokens = int(residue_bundle["total_tokens"])
    tok_seq_idx = residue_bundle["tok_seq_idx"]
    target_names = list(residue_bundle["targets"].keys())

    # Assign every S1A sequence to a cluster-stratified fold (stratify by PS00135 presence)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    seq_fold = np.zeros(n_seq, dtype=np.int64)
    strat_y = residue_bundle["has_ps135"]
    for f_i, (_, te_idx) in enumerate(sgkf.split(np.zeros(n_seq), strat_y, s1a_clusters)):
        seq_fold[te_idx] = f_i
    tok_fold = seq_fold[tok_seq_idx]

    # Concatenate all S1A raw activations [T, 384] float16 (~614 MB) for fast sequential GPU batching
    X_raw_all = np.concatenate([a.astype(np.float16, copy=False) for a in s1a_raw_acts], axis=0)
    assert X_raw_all.shape[0] == total_tokens

    # ---- PASS 1: Exact per-fold sufficient statistics across ALL d_rep directions ----
    dev = torch.device(device)
    n_t = len(target_names)
    sum_pos = torch.zeros((n_t, n_folds, d_rep), dtype=torch.float64, device=dev)
    nnz_pos = torch.zeros((n_t, n_folds, d_rep), dtype=torch.float64, device=dev)
    sum_tot = torch.zeros((n_t, n_folds, d_rep), dtype=torch.float64, device=dev)
    sum2_tot = torch.zeros((n_t, n_folds, d_rep), dtype=torch.float64, device=dev)
    nnz_tot = torch.zeros((n_t, n_folds, d_rep), dtype=torch.float64, device=dev)
    cnt_pos = np.zeros((n_t, n_folds), dtype=np.float64)
    cnt_tot = np.zeros((n_t, n_folds), dtype=np.float64)

    y_tok_list = [residue_bundle["targets"][t]["y_tok"] for t in target_names]
    m_tok_list = [residue_bundle["targets"][t]["eval_mask"] for t in target_names]

    for st in range(0, total_tokens, batch_tokens):
        en = min(total_tokens, st + batch_tokens)
        xb = torch.from_numpy(X_raw_all[st:en]).to(dev, dtype=torch.float32)
        zb = encoder_fn(xb)  # [B, d_rep] float32 on dev
        zb_pos_mask = (zb > 0).to(torch.float32)
        zb2 = zb * zb
        fb = tok_fold[st:en]

        for ti in range(n_t):
            mt = m_tok_list[ti][st:en]
            if not mt.any():
                continue
            yt = y_tok_list[ti][st:en]
            for f_i in range(n_folds):
                fm = mt & (fb == f_i)
                if not fm.any():
                    continue
                cnt_tot[ti, f_i] += float(fm.sum())
                idx_tot = torch.from_numpy(np.flatnonzero(fm)).to(dev)
                zt = zb.index_select(0, idx_tot)
                sum_tot[ti, f_i] += zt.sum(dim=0, dtype=torch.float64)
                sum2_tot[ti, f_i] += zb2.index_select(0, idx_tot).sum(dim=0, dtype=torch.float64)
                nnz_tot[ti, f_i] += zb_pos_mask.index_select(0, idx_tot).sum(dim=0, dtype=torch.float64)

                pm = fm & (yt == 1)
                if pm.any():
                    cnt_pos[ti, f_i] += float(pm.sum())
                    idx_pos = torch.from_numpy(np.flatnonzero(pm)).to(dev)
                    sum_pos[ti, f_i] += zb.index_select(0, idx_pos).sum(dim=0, dtype=torch.float64)
                    nnz_pos[ti, f_i] += zb_pos_mask.index_select(0, idx_pos).sum(dim=0, dtype=torch.float64)

    # Pull sufficient stats to CPU and shortlist candidate directions per (target, fold)
    sp_np = sum_pos.cpu().numpy()
    np_np = nnz_pos.cpu().numpy()
    st_np = sum_tot.cpu().numpy()
    s2_np = sum2_tot.cpu().numpy()
    nt_np = nnz_tot.cpu().numpy()
    del sum_pos, nnz_pos, sum_tot, sum2_tot, nnz_tot
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    shortlist_per_tf: dict[tuple[int, int], np.ndarray] = {}
    union_dirs: set[int] = set()
    for ti in range(n_t):
        for f_i in range(n_folds):
            # Training folds = sum over all folds != f_i
            tr_mask = np.arange(n_folds) != f_i
            N_tr = float(cnt_tot[ti, tr_mask].sum())
            N_pos = float(cnt_pos[ti, tr_mask].sum())
            if N_tr <= 1 or N_pos <= 0:
                shortlist_per_tf[(ti, f_i)] = np.arange(min(top_k_screen, d_rep))
                continue
            sx = st_np[ti, tr_mask].sum(axis=0)
            sx2 = s2_np[ti, tr_mask].sum(axis=0)
            sxp = sp_np[ti, tr_mask].sum(axis=0)
            var_x = np.maximum(sx2 / N_tr - (sx / N_tr) ** 2, 0.0)
            std_x = np.sqrt(var_x)
            cov = (sxp - (N_pos / N_tr) * sx) / N_tr
            p_prev = N_pos / N_tr
            denom = std_x * np.sqrt(max(p_prev * (1.0 - p_prev), 1e-12))
            r = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-12)

            score_r = np.abs(r) if signed_directions else r
            top_r = np.argsort(score_r)[::-1][:top_k_screen]

            # Also shortlist by natural zero-threshold firing F1 (crucial for ultra-sparse SAE latents!)
            tp_z = np_np[ti, tr_mask].sum(axis=0)
            pred_z = nt_np[ti, tr_mask].sum(axis=0)
            f1_z = np.divide(2.0 * tp_z, pred_z + N_pos, out=np.zeros_like(tp_z), where=(pred_z + N_pos) > 0)
            top_f1 = np.argsort(f1_z)[::-1][:top_k_screen]

            cands = np.unique(np.concatenate([top_r, top_f1]))
            if d_rep <= 384:
                # For dense 384-D / 32-D representations, screen top_k_screen*2 (or all 32)
                cands = np.unique(np.concatenate([np.argsort(score_r)[::-1][: min(d_rep, 64)], top_f1]))
            shortlist_per_tf[(ti, f_i)] = cands
            union_dirs.update(int(c) for c in cands)

    union_arr = np.array(sorted(union_dirs), dtype=np.int64)
    dir_to_local = {int(d): i for i, d in enumerate(union_arr)}
    union_idx_t = torch.from_numpy(union_arr).to(dev)

    # ---- PASS 2: Extract exact token matrix [T, len(union_arr)] float32 ----
    Z_sub = np.empty((total_tokens, len(union_arr)), dtype=np.float32)
    for st in range(0, total_tokens, batch_tokens):
        en = min(total_tokens, st + batch_tokens)
        xb = torch.from_numpy(X_raw_all[st:en]).to(dev, dtype=torch.float32)
        zb = encoder_fn(xb)
        Z_sub[st:en] = zb.index_select(1, union_idx_t).cpu().numpy()

    # ---- Exact training-fold AUPRC selection & held-out OOF evaluation per target ----
    results: dict[str, dict[str, Any]] = {}
    for ti, tname in enumerate(target_names):
        y_tok = y_tok_list[ti]
        eval_mask = m_tok_list[ti]
        eval_idx = np.flatnonzero(eval_mask)
        y_ev = y_tok[eval_idx]
        f_ev = tok_fold[eval_idx]
        Z_ev = Z_sub[eval_idx]

        oof_cal_scores = np.zeros(len(eval_idx), dtype=np.float64)
        oof_pred_opt = np.zeros(len(eval_idx), dtype=np.int8)
        oof_pred_nat = np.zeros(len(eval_idx), dtype=np.int8)
        fold_dirs: list[tuple[int, int]] = []
        fold_auprcs: list[float] = []

        for f_i in range(n_folds):
            tr_m = f_ev != f_i
            te_m = f_ev == f_i
            y_tr = y_ev[tr_m]
            y_te = y_ev[te_m]
            cands = shortlist_per_tf[(ti, f_i)]

            best_ap = -1.0
            best_local = 0
            best_dir = int(cands[0])
            best_sgn = 1
            for d_orig in cands:
                loc = dir_to_local[int(d_orig)]
                col_tr = Z_ev[tr_m, loc]
                for sgn in ((1, -1) if signed_directions else (1,)):
                    sc = col_tr if sgn == 1 else -col_tr
                    if np.std(sc) < 1e-12:
                        continue
                    ap = float(average_precision_score(y_tr, sc))
                    if ap > best_ap:
                        best_ap = ap
                        best_local = loc
                        best_dir = int(d_orig)
                        best_sgn = sgn

            col_tr_best = Z_ev[tr_m, best_local].astype(np.float64) * best_sgn
            col_te_best = Z_ev[te_m, best_local].astype(np.float64) * best_sgn

            # Fold z-score calibration for pooled OOF AUPRC
            mu = float(col_tr_best.mean())
            sd = float(col_tr_best.std())
            if sd < 1e-12:
                sd = 1.0
            oof_cal_scores[te_m] = (col_te_best - mu) / sd
            fold_auprcs.append(float(average_precision_score(y_te, col_te_best)) if y_te.sum() > 0 else 0.0)

            tau_opt, _ = _optimal_f1_threshold(y_tr, col_tr_best)
            oof_pred_opt[te_m] = (col_te_best > tau_opt).astype(np.int8)
            oof_pred_nat[te_m] = (col_te_best > 0.0).astype(np.int8)
            fold_dirs.append((best_dir, best_sgn))

        results[tname] = {
            "eval_idx": eval_idx,
            "y_ev": y_ev,
            "oof_cal_scores": oof_cal_scores,
            "oof_pred_opt": oof_pred_opt,
            "oof_pred_nat": oof_pred_nat,
            "fold_dirs": fold_dirs,
            "n_unique_cv_dirs": len(set(fold_dirs)),
            "fold_mean_auprc": float(np.mean(fold_auprcs)),
        }
    return results


@torch.no_grad()
def run_pooling_mechanism_test_gpu(
    s1a_raw_acts: list[np.ndarray],
    residue_bundle: dict[str, Any],
    trial140_encoder: Any,
    t140_cm_max: sp.csr_matrix,
    t140_cm_mean: sp.csr_matrix,
    y_cm: np.ndarray,
    t140_hn_max: sp.csr_matrix,
    y_hn: np.ndarray,
    top_n: int = 50,
    device: str = "cuda:0",
    batch_tokens: int = 8192,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Neutral empirical test of whether max-pooled vs mean-pooled Trial 140 latents separate
    on residue-level motif localization vs sequence-level span/coverage.

    Does NOT assume max=local motif or mean=global fold; evaluates exact per-residue statistics
    for the union of top-N max-pooled and top-N mean-pooled S1A-associated latents.
    """
    auc_max, _ = _sparse_exact_auroc_auprc(t140_cm_max.tocsc(), y_cm)
    auc_mean, _ = _sparse_exact_auroc_auprc(t140_cm_mean.tocsc(), y_cm)
    auc_max = np.nan_to_num(auc_max, nan=0.5)
    auc_mean = np.nan_to_num(auc_mean, nan=0.5)

    top_max_ids = np.argsort(auc_max)[::-1][:top_n]
    top_mean_ids = np.argsort(auc_mean)[::-1][:top_n]
    max_set = set(int(i) for i in top_max_ids)
    mean_set = set(int(i) for i in top_mean_ids)
    union_ids = np.array(sorted(max_set | mean_set), dtype=np.int64)

    # Background firing rates on curation_matched and hard_negative_s8
    cm_csc = t140_cm_max.tocsc()
    hn_csc = t140_hn_max.tocsc()
    cm_pos_fire = np.asarray((cm_csc[y_cm == 1, :][:, union_ids] > 0).mean(axis=0)).ravel()
    cm_bg_fire = np.asarray((cm_csc[y_cm == 0, :][:, union_ids] > 0).mean(axis=0)).ravel()
    hn_s8_fire = np.asarray((hn_csc[y_hn == 0, :][:, union_ids] > 0).mean(axis=0)).ravel()

    # Stream S1A tokens once on GPU to extract exact [T, len(union_ids)] activations
    offsets = residue_bundle["offsets"]
    lengths = residue_bundle["lengths"]
    total_tokens = int(residue_bundle["total_tokens"])
    X_raw_all = np.concatenate([a.astype(np.float16, copy=False) for a in s1a_raw_acts], axis=0)
    dev = torch.device(device)
    uid_t = torch.from_numpy(union_ids).to(dev)
    Z = np.empty((total_tokens, len(union_ids)), dtype=np.float32)
    for st in range(0, total_tokens, batch_tokens):
        en = min(total_tokens, st + batch_tokens)
        xb = torch.from_numpy(X_raw_all[st:en]).to(dev, dtype=torch.float32)
        Z[st:en] = trial140_encoder(xb).index_select(1, uid_t).cpu().numpy()

    y_134 = residue_bundle["targets"]["ps00134_span"]["y_tok"]
    y_135 = residue_bundle["targets"]["ps00135_span"]["y_tok"]
    y_any_motif = ((y_134 == 1) | (y_135 == 1)).astype(np.int8)
    n_seq = len(lengths)

    rows = []
    for li, fid in enumerate(union_ids):
        col = Z[:, li]
        ap_134 = float(average_precision_score(y_134, col)) if col.max() > 0 else 0.0
        ap_135 = float(average_precision_score(y_135, col)) if col.max() > 0 else 0.0
        ap_any = float(average_precision_score(y_any_motif, col)) if col.max() > 0 else 0.0
        tot_mass = float(col.sum())
        mass_in_motif = float(col[y_any_motif == 1].sum()) / tot_mass if tot_mass > 0 else 0.0

        # Per-sequence firing breadth & normalized positional entropy among firing S1A sequences
        active_tok_counts = []
        active_tok_fracs = []
        norm_entropies = []
        for s_i in range(n_seq):
            seg = col[int(offsets[s_i]) : int(offsets[s_i + 1])]
            nz = seg > 0
            k_nz = int(nz.sum())
            if k_nz > 0:
                active_tok_counts.append(k_nz)
                active_tok_fracs.append(k_nz / float(lengths[s_i]))
                p_seg = seg[nz] / float(seg[nz].sum())
                h_val = -float(np.sum(p_seg * np.log(np.maximum(p_seg, 1e-12))))
                norm_entropies.append(h_val / float(np.log(max(2, int(lengths[s_i])))))

        in_max = int(fid) in max_set
        in_mean = int(fid) in mean_set
        if in_max and in_mean:
            grp = "both_top50"
        elif in_max:
            grp = "max_only_top50"
        else:
            grp = "mean_only_top50"

        rows.append(
            {
                "latent_id": int(fid),
                "selection_group": grp,
                "in_top50_max": in_max,
                "in_top50_mean": in_mean,
                "curation_matched_max_auroc": round(float(auc_max[fid]), 6),
                "curation_matched_mean_auroc": round(float(auc_mean[fid]), 6),
                "auroc_diff_max_minus_mean": round(float(auc_max[fid] - auc_mean[fid]), 6),
                "s1a_seq_firing_rate": round(float(cm_pos_fire[li]), 6),
                "curation_matched_bg_firing_rate": round(float(cm_bg_fire[li]), 6),
                "hard_neg_s8_firing_rate": round(float(hn_s8_fire[li]), 6),
                "mean_active_tokens_per_firing_s1a": round(float(np.mean(active_tok_counts)) if active_tok_counts else 0.0, 4),
                "median_active_tokens_per_firing_s1a": round(float(np.median(active_tok_counts)) if active_tok_counts else 0.0, 4),
                "mean_active_token_frac_in_firing_s1a": round(float(np.mean(active_tok_fracs)) if active_tok_fracs else 0.0, 6),
                "mean_normalized_positional_entropy": round(float(np.mean(norm_entropies)) if norm_entropies else 0.0, 6),
                "ps00134_token_auprc": round(ap_134, 6),
                "ps00135_token_auprc": round(ap_135, 6),
                "any_prosite_motif_token_auprc": round(ap_any, 6),
                "best_prosite_motif_token_auprc": round(max(ap_134, ap_135), 6),
                "frac_activation_mass_in_prosite_motifs": round(mass_in_motif, 6),
            }
        )

    out_df = pd.DataFrame(rows)
    # Formal group comparison (max_only vs mean_only) + Spearman across all union latents
    g_max = out_df[out_df["selection_group"] == "max_only_top50"]
    g_mean = out_df[out_df["selection_group"] == "mean_only_top50"]
    summary_stats: dict[str, Any] = {
        "n_top50_max": len(max_set),
        "n_top50_mean": len(mean_set),
        "n_overlap_both": len(max_set & mean_set),
        "n_max_only": len(g_max),
        "n_mean_only": len(g_mean),
    }
    for col_name in [
        "mean_active_tokens_per_firing_s1a",
        "mean_active_token_frac_in_firing_s1a",
        "mean_normalized_positional_entropy",
        "best_prosite_motif_token_auprc",
        "frac_activation_mass_in_prosite_motifs",
        "curation_matched_bg_firing_rate",
    ]:
        rho, p_rho = stats.spearmanr(out_df["auroc_diff_max_minus_mean"], out_df[col_name])
        rec_s: dict[str, Any] = {
            "max_only_median": round(float(g_max[col_name].median()), 6) if len(g_max) > 0 else float("nan"),
            "mean_only_median": round(float(g_mean[col_name].median()), 6) if len(g_mean) > 0 else float("nan"),
            "spearman_rho_vs_max_minus_mean": round(float(rho), 6) if np.isfinite(rho) else float("nan"),
            "spearman_p": float(p_rho) if np.isfinite(p_rho) else float("nan"),
        }
        if len(g_max) >= 2 and len(g_mean) >= 2:
            u_stat, p_mw = stats.mannwhitneyu(g_max[col_name], g_mean[col_name], alternative="two-sided")
            rec_s["mannwhitney_u"] = float(u_stat)
            rec_s["mannwhitney_p"] = float(p_mw)
        summary_stats[col_name] = rec_s
    return out_df, summary_stats
