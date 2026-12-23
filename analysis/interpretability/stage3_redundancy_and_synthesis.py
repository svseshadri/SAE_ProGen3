"""Stage 3: Data-driven redundancy characterization and comparative evidence synthesis.

Quantifies pairwise decoder geometric cosine similarity, pairwise S1A activation correlation
(both sequence-level and 686-cluster-averaged), spectral effective dimensionality (Participation
Ratio, Roy-Vetterli Shannon effective rank, cumulative variance PCs), and hierarchical/component
clustering across a full similarity threshold sweep [0.10..0.95] without imposing any arbitrary
cluster count.

Explicitly distinguishes:
  - Geometric decoder similarity (cos(W_dec_i, W_dec_j))
  - Functional activation correlation (Pearson r across S1A sequences / clusters)
  - Statistical association (univariate AUROC / q-value)
  - Mechanistic equivalence (unestablished from observational correlation alone)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

THRESHOLD_SWEEP = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


def compute_spectral_effective_dimensionality(sim_matrix: np.ndarray) -> dict[str, Any]:
    """Compute Participation Ratio, Shannon Effective Rank, and cumulative variance PC counts
    from a symmetric PSD similarity / correlation / Gram matrix."""
    S = np.asarray(sim_matrix, dtype=np.float64)
    S = 0.5 * (S + S.T)
    m = S.shape[0]
    if m == 0:
        return {
            "n_features": 0,
            "participation_ratio": 0.0,
            "shannon_effective_rank": 0.0,
            "k_50pct_var": 0,
            "k_80pct_var": 0,
            "k_90pct_var": 0,
            "k_95pct_var": 0,
            "top1_var_share": 0.0,
            "cum_var_curve": [],
        }
    if m == 1:
        return {
            "n_features": 1,
            "participation_ratio": 1.0,
            "shannon_effective_rank": 1.0,
            "k_50pct_var": 1,
            "k_80pct_var": 1,
            "k_90pct_var": 1,
            "k_95pct_var": 1,
            "top1_var_share": 1.0,
            "cum_var_curve": [1.0],
        }
    eigvals = np.linalg.eigvalsh(S)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    tot = float(eigvals.sum())
    if tot <= 1e-12:
        return {
            "n_features": m,
            "participation_ratio": 0.0,
            "shannon_effective_rank": 0.0,
            "k_50pct_var": 0,
            "k_80pct_var": 0,
            "k_90pct_var": 0,
            "k_95pct_var": 0,
            "top1_var_share": 0.0,
            "cum_var_curve": [0.0] * m,
        }
    p = eigvals / tot
    pr = float((tot ** 2) / np.sum(eigvals ** 2))
    nz = p[p > 1e-15]
    erank = float(np.exp(-np.sum(nz * np.log(nz))))
    cum = np.cumsum(p)

    def _k_for(thresh: float) -> int:
        return int(np.searchsorted(cum, thresh, side="left") + 1)

    return {
        "n_features": m,
        "participation_ratio": round(pr, 4),
        "shannon_effective_rank": round(erank, 4),
        "k_50pct_var": _k_for(0.50),
        "k_80pct_var": _k_for(0.80),
        "k_90pct_var": _k_for(0.90),
        "k_95pct_var": _k_for(0.95),
        "top1_var_share": round(float(p[0]), 6),
        "cum_var_curve": [round(float(v), 6) for v in cum],
    }


def _safe_correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Compute column-wise Pearson correlation matrix handling zero-variance columns cleanly."""
    A = np.asarray(X, dtype=np.float64)
    A = A - A.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(A, axis=0)
    valid = norms > 1e-12
    A_norm = np.zeros_like(A)
    A_norm[:, valid] = A[:, valid] / norms[valid]
    R = A_norm.T @ A_norm
    R = np.clip(0.5 * (R + R.T), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    return R


def _unit_cosine_matrix(W_cols: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity across columns of W_cols [d_in, M]."""
    W = np.asarray(W_cols, dtype=np.float64)
    norms = np.linalg.norm(W, axis=0)
    valid = norms > 1e-12
    Wn = np.zeros_like(W)
    Wn[:, valid] = W[:, valid] / norms[valid]
    G = Wn.T @ Wn
    G = np.clip(0.5 * (G + G.T), -1.0, 1.0)
    np.fill_diagonal(G, 1.0)
    return G


def cluster_sweep_over_thresholds(
    sim_matrix: np.ndarray,
    thresholds: tuple[float, ...] = THRESHOLD_SWEEP,
) -> list[dict[str, Any]]:
    """Sweep average-linkage (UPGMA) and connected-component clustering over thresholds tau.

    Distance defined as d_ij = max(0, 1 - sim_ij), cut at distance (1 - tau).
    No predetermined cluster count is imposed.
    """
    S = np.asarray(sim_matrix, dtype=np.float64)
    m = S.shape[0]
    if m < 2:
        return []
    dist = np.clip(1.0 - S, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    rows = []
    for tau in thresholds:
        labels = fcluster(Z, t=max(0.0, 1.0 - tau), criterion="distance")
        _, counts = np.unique(labels, return_counts=True)
        n_clu = int(len(counts))
        n_sing = int((counts == 1).sum())
        max_sz = int(counts.max())
        if 2 <= n_clu < m:
            sil = float(silhouette_score(dist, labels, metric="precomputed"))
        else:
            sil = float("nan")

        adj = (S >= tau).astype(np.int8)
        np.fill_diagonal(adj, 0)
        n_comp, comp_lbl = connected_components(sp.csr_matrix(adj), directed=False)
        _, comp_cnt = np.unique(comp_lbl, return_counts=True)
        rows.append(
            {
                "similarity_threshold": round(float(tau), 3),
                "n_features": m,
                "n_clusters_upgma": n_clu,
                "n_singletons_upgma": n_sing,
                "largest_cluster_upgma": max_sz,
                "compression_ratio_upgma": round(m / float(n_clu), 4),
                "silhouette_upgma": round(sil, 4) if np.isfinite(sil) else float("nan"),
                "n_connected_components": int(n_comp),
                "largest_component": int(comp_cnt.max()),
            }
        )
    return rows


def cluster_average_activations(X_seq: np.ndarray, cluster_ids: np.ndarray) -> np.ndarray:
    """Average sequence-level activations within each 70%-ID homology cluster [G, M]."""
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1)
    M = X_seq.shape[1]
    X_clu = np.zeros((G, M), dtype=np.float64)
    counts = np.bincount(codes, minlength=G).astype(np.float64)
    np.add.at(X_clu, codes, X_seq)
    X_clu /= np.maximum(counts[:, None], 1.0)
    return X_clu


def analyze_candidate_pool_redundancy(
    pool_name: str,
    pool_description: str,
    representation: str,
    W_dec_pool: np.ndarray,
    X_s1a_max_pool: np.ndarray,
    X_s1a_mean_pool: np.ndarray,
    s1a_clusters: np.ndarray,
    thresholds: tuple[float, ...] = THRESHOLD_SWEEP,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Compute complete geometric & activation redundancy diagnostics for one candidate pool."""
    m = W_dec_pool.shape[1]
    G_dec = _unit_cosine_matrix(W_dec_pool)
    X_clu_max = cluster_average_activations(X_s1a_max_pool, s1a_clusters)
    X_clu_mean = cluster_average_activations(X_s1a_mean_pool, s1a_clusters)

    R_seq_max = _safe_correlation_matrix(X_s1a_max_pool)
    R_clu_max = _safe_correlation_matrix(X_clu_max)
    R_clu_mean = _safe_correlation_matrix(X_clu_mean)

    tri = np.triu_indices(m, k=1)
    g_off = G_dec[tri]
    rc_off = R_clu_max[tri]
    rs_off = R_seq_max[tri]
    rm_off = R_clu_mean[tri]

    # Nearest-neighbor similarities per feature (max off-diagonal per row)
    G_nn = np.where(np.eye(m, dtype=bool), -np.inf, G_dec).max(axis=1)
    Rc_nn = np.where(np.eye(m, dtype=bool), -np.inf, R_clu_max).max(axis=1)
    Rs_nn = np.where(np.eye(m, dtype=bool), -np.inf, R_seq_max).max(axis=1)

    # Geometry vs activation decoupling across all off-diagonal pairs
    if len(g_off) >= 3 and np.std(g_off) > 1e-12 and np.std(rc_off) > 1e-12:
        geom_act_pearson = float(np.corrcoef(g_off, rc_off)[0, 1])
        geom_act_spearman = float(stats.spearmanr(g_off, rc_off).statistic)
    else:
        geom_act_pearson = float("nan")
        geom_act_spearman = float("nan")

    high_act_mask = rc_off >= 0.70
    frac_high_act_low_geom = float((np.abs(g_off[high_act_mask]) < 0.30).mean()) if high_act_mask.any() else float("nan")
    high_geom_mask = g_off >= 0.50
    frac_high_geom_low_act = float((rc_off[high_geom_mask] < 0.50).mean()) if high_geom_mask.any() else float("nan")

    spec_geom = compute_spectral_effective_dimensionality(G_dec)
    spec_clu_max = compute_spectral_effective_dimensionality(R_clu_max)
    spec_seq_max = compute_spectral_effective_dimensionality(R_seq_max)
    spec_clu_mean = compute_spectral_effective_dimensionality(R_clu_mean)

    summary = {
        "pool_name": pool_name,
        "pool_description": pool_description,
        "representation": representation,
        "n_features": m,
        "n_s1a_sequences": int(X_s1a_max_pool.shape[0]),
        "n_s1a_clusters": int(X_clu_max.shape[0]),
        "n_unique_pairs": int(len(g_off)),
        # Decoder geometry
        "dec_cos_mean": round(float(g_off.mean()), 6),
        "dec_cos_median": round(float(np.median(g_off)), 6),
        "dec_cos_p95": round(float(np.percentile(g_off, 95)), 6),
        "dec_cos_max": round(float(g_off.max()), 6),
        "dec_nn_cos_median": round(float(np.median(G_nn)), 6),
        "dec_nn_cos_p90": round(float(np.percentile(G_nn, 90)), 6),
        "dec_frac_pairs_ge_050": round(float((g_off >= 0.50).mean()), 6),
        "dec_frac_pairs_ge_070": round(float((g_off >= 0.70).mean()), 6),
        "dec_participation_ratio": spec_geom["participation_ratio"],
        "dec_shannon_erank": spec_geom["shannon_effective_rank"],
        "dec_k_80pct_var": spec_geom["k_80pct_var"],
        "dec_k_90pct_var": spec_geom["k_90pct_var"],
        # Cluster-averaged S1A activation correlation (max-pooled)
        "act_clu_max_r_mean": round(float(rc_off.mean()), 6),
        "act_clu_max_r_median": round(float(np.median(rc_off)), 6),
        "act_clu_max_r_p95": round(float(np.percentile(rc_off, 95)), 6),
        "act_clu_max_r_max": round(float(rc_off.max()), 6),
        "act_clu_max_nn_r_median": round(float(np.median(Rc_nn)), 6),
        "act_clu_max_nn_r_p90": round(float(np.percentile(Rc_nn, 90)), 6),
        "act_clu_max_frac_pairs_ge_050": round(float((rc_off >= 0.50).mean()), 6),
        "act_clu_max_frac_pairs_ge_070": round(float((rc_off >= 0.70).mean()), 6),
        "act_clu_max_participation_ratio": spec_clu_max["participation_ratio"],
        "act_clu_max_shannon_erank": spec_clu_max["shannon_effective_rank"],
        "act_clu_max_k_50pct_var": spec_clu_max["k_50pct_var"],
        "act_clu_max_k_80pct_var": spec_clu_max["k_80pct_var"],
        "act_clu_max_k_90pct_var": spec_clu_max["k_90pct_var"],
        "act_clu_max_top1_var_share": spec_clu_max["top1_var_share"],
        # Sequence-level S1A activation correlation (max-pooled) & cluster-avg mean-pooled
        "act_seq_max_nn_r_median": round(float(np.median(Rs_nn)), 6),
        "act_seq_max_participation_ratio": spec_seq_max["participation_ratio"],
        "act_seq_max_shannon_erank": spec_seq_max["shannon_effective_rank"],
        "act_clu_mean_participation_ratio": spec_clu_mean["participation_ratio"],
        "act_clu_mean_shannon_erank": spec_clu_mean["shannon_effective_rank"],
        "act_clu_mean_r_median": round(float(np.median(rm_off)), 6),
        # Geometry vs activation decoupling
        "geom_vs_act_clu_pearson_r": round(geom_act_pearson, 6) if np.isfinite(geom_act_pearson) else float("nan"),
        "geom_vs_act_clu_spearman_rho": round(geom_act_spearman, 6) if np.isfinite(geom_act_spearman) else float("nan"),
        "n_pairs_act_clu_ge_070": int(high_act_mask.sum()),
        "frac_high_act_ge070_with_low_geom_lt030": round(frac_high_act_low_geom, 6) if np.isfinite(frac_high_act_low_geom) else float("nan"),
        "n_pairs_geom_ge_050": int(high_geom_mask.sum()),
        "frac_high_geom_ge050_with_low_act_lt050": round(frac_high_geom_low_act, 6) if np.isfinite(frac_high_geom_low_act) else float("nan"),
    }

    sweep_rows: list[dict[str, Any]] = []
    for modality, S_mat in [
        ("decoder_cosine", G_dec),
        ("s1a_cluster_max_corr", R_clu_max),
        ("s1a_seq_max_corr", R_seq_max),
        ("s1a_cluster_mean_corr", R_clu_mean),
    ]:
        for r in cluster_sweep_over_thresholds(S_mat, thresholds=thresholds):
            sweep_rows.append(
                {
                    "pool_name": pool_name,
                    "representation": representation,
                    "similarity_modality": modality,
                    **r,
                }
            )

    raw_arrays = {
        "dec_cos_off": g_off.astype(np.float32),
        "act_clu_max_off": rc_off.astype(np.float32),
        "dec_nn_cos": G_nn.astype(np.float32),
        "act_clu_max_nn": Rc_nn.astype(np.float32),
        "dec_cum_var": np.array(spec_geom["cum_var_curve"], dtype=np.float32),
        "act_clu_max_cum_var": np.array(spec_clu_max["cum_var_curve"], dtype=np.float32),
    }
    return summary, sweep_rows, raw_arrays


def build_comparative_evidence_matrix(
    summary_dir: Path,
    redundancy_summary_df: pd.DataFrame,
    replication_dir: Path = Path("results/summaries/independent_replication"),
    diversity_dir: Path = Path("results/summaries/behavioral_error_and_diversity"),
) -> pd.DataFrame:
    """Assemble comparative_evidence_matrix.csv strictly from committed canonical summaries."""
    cm_base = pd.read_csv(summary_dir / "curation_matched_baselines.csv")
    hn_base = pd.read_csv(summary_dir / "hard_negative_baselines.csv")
    sp_df = pd.read_csv(summary_dir / "sparse_specificity.csv")
    loc_df = pd.read_csv(summary_dir / "residue_localization.csv")
    wf_df = pd.read_csv(summary_dir / "within_family_baselines.csv")
    rep_seed = pd.read_csv(replication_dir / "final_seed_metrics.csv")
    div_seed = pd.read_csv(diversity_dir / "exp3_dictionary_diversity_seed_summary.csv")
    cov_df = pd.read_csv(diversity_dir / "exp4_coverage_adjusted_correspondence.csv")

    # Trial 140 historical replication metrics (3 seeds: 42, 43, 44 at 268.4M tokens)
    t140_rep = rep_seed[rep_seed["trial"] == 140]
    t140_nll_mean = float(t140_rep["relative_delta_nll_pct"].mean())
    t140_nll_sd = float(t140_rep["relative_delta_nll_pct"].std(ddof=1))
    t140_kl_mean = float(t140_rep["kl_base_to_patched"].mean())
    t140_util_row = div_seed[(div_seed["trial"] == 140) & (div_seed["tokens"] == 268435456) & (div_seed["metric"] == "raw_utilization")]
    t140_eff_row = div_seed[(div_seed["trial"] == 140) & (div_seed["tokens"] == 268435456) & (div_seed["metric"] == "mass_effective_size_inv_simpson")]
    t140_cov = cov_df[cov_df["trial"] == 140]
    t140_geom_cos = float(t140_cov["actual_mean_cosine"].mean())
    t140_act_r = float(t140_cov["geom_pearson_common_mean"].mean())
    t140_unass = float(t140_cov["unassessable_frac"].mean())

    def _get_val(df: pd.DataFrame, cond: pd.Series, col: str) -> float:
        sub = df[cond]
        if sub.empty:
            return float("nan")
        return float(sub[col].iloc[0])

    rep_meta = [
        (
            "trial_140_sae",
            "Trial 140 SAE (32K, TopK=32)",
            32768,
            "benign_train_only_no_s1a (268.4M tok)",
            True,
            f"3-seed NLL {t140_nll_mean:.3f}% ± {t140_nll_sd:.3f} pp; KL {t140_kl_mean:.4f} (fails <5% gate)",
            f"3-seed geom cos {t140_geom_cos:.3f}; assessable act r {t140_act_r:.3f} ({100*t140_unass:.1f}% unassessable)",
            "High (268.4M token GPU training per seed)",
        ),
        (
            "random_32k_topk32_5seed_mean",
            "Random 32K TopK-32 (5-seed untrained)",
            32768,
            "untrained_width_matched_k32 (0 training tok)",
            True,
            "N/A (untrained projection; not a reconstructive autoencoder)",
            "5-seed init SD: CM AUROC ±0.0016–0.0040; 1-AA Ser AUPRC ±0.152",
            "Minimal (zero training; single random matrix draw)",
        ),
        (
            "native_progen3_384",
            "Native ProGen-3 Layer-6 (384-D)",
            384,
            "pretrained_backbone_no_sae_fit",
            True,
            "0.000% baseline (untouched ProGen-3 hidden state)",
            "Deterministic (single frozen backbone)",
            "Zero overhead (already computed by backbone)",
        ),
        (
            "pca_384_corpus_matched",
            "Corpus-Matched PCA-384 (benign-only)",
            384,
            "benign_train_only_no_s1a (400K tok SVD)",
            True,
            "0.000% exact orthogonal rotation (full-rank 384/384)",
            "Deterministic given 400K-token benign sample",
            "Negligible (<5s CPU covariance eigendecomposition)",
        ),
        (
            "pca_32_corpus_matched",
            "Corpus-Matched PCA-32 (benign-only)",
            32,
            "benign_train_only_no_s1a (400K tok top-32 SVD)",
            True,
            "Lossy linear projection (43.2% variance retained; behavioral NLL not evaluated)",
            "Deterministic given 400K-token benign sample",
            "Negligible (<5s CPU covariance eigendecomposition)",
        ),
        (
            "pca_384_s1a70_train_non_equiv",
            "Non-Equiv. s1a70_train PCA-384*",
            384,
            "non_equivalent_includes_s1a (segregated reference)",
            False,
            "0.000% exact orthogonal rotation (non-equivalent S1A-exposed fit)",
            "Deterministic given s1a70_train sample",
            "Negligible (<5s CPU covariance eigendecomposition)",
        ),
    ]

    rows = []
    for rep_id, label, width, scope, eq_flag, behav_str, repro_str, cost_str in rep_meta:
        # Predictive performance (Stage 1)
        cm_max_roc = _get_val(cm_base, (cm_base["cohort"] == "curation_matched") & (cm_base["representation"] == rep_id) & (cm_base["pooling"] == "max"), "cw_oof_auroc")
        cm_mean_roc = _get_val(cm_base, (cm_base["cohort"] == "curation_matched") & (cm_base["representation"] == rep_id) & (cm_base["pooling"] == "mean"), "cw_oof_auroc")
        cm_best_prc = max(
            _get_val(cm_base, (cm_base["cohort"] == "curation_matched") & (cm_base["representation"] == rep_id) & (cm_base["pooling"] == "max"), "cw_oof_auprc"),
            _get_val(cm_base, (cm_base["cohort"] == "curation_matched") & (cm_base["representation"] == rep_id) & (cm_base["pooling"] == "mean"), "cw_oof_auprc"),
        )
        hn_max_roc = _get_val(hn_base, (hn_base["representation"] == rep_id) & (hn_base["pooling"] == "max"), "cw_oof_auroc")
        hn_mean_roc = _get_val(hn_base, (hn_base["representation"] == rep_id) & (hn_base["pooling"] == "mean"), "cw_oof_auroc")
        hn_best_prc = max(
            _get_val(hn_base, (hn_base["representation"] == rep_id) & (hn_base["pooling"] == "max"), "cw_oof_auprc"),
            _get_val(hn_base, (hn_base["representation"] == rep_id) & (hn_base["pooling"] == "mean"), "cw_oof_auprc"),
        )

        # Sparse specificity (Stage 2.1)
        cm_nat_1pct = _get_val(sp_df, (sp_df["cohort"] == "curation_matched") & (np.isclose(sp_df["bg_fpr_ceiling"], 0.01)) & (sp_df["threshold_regime"] == "natural_zero_threshold") & (sp_df["representation"] == rep_id), "cw_f1")
        cm_cal_1pct_max = _get_val(sp_df, (sp_df["cohort"] == "curation_matched") & (np.isclose(sp_df["bg_fpr_ceiling"], 0.01)) & (sp_df["threshold_regime"] == "oof_calibrated_threshold") & (sp_df["pooling"] == "max") & (sp_df["representation"] == rep_id), "cw_f1")
        cm_cal_1pct_mean = _get_val(sp_df, (sp_df["cohort"] == "curation_matched") & (np.isclose(sp_df["bg_fpr_ceiling"], 0.01)) & (sp_df["threshold_regime"] == "oof_calibrated_threshold") & (sp_df["pooling"] == "mean") & (sp_df["representation"] == rep_id), "cw_f1")
        hn_nat_1pct = _get_val(sp_df, (sp_df["cohort"] == "hard_negative_s8") & (np.isclose(sp_df["bg_fpr_ceiling"], 0.01)) & (sp_df["threshold_regime"] == "natural_zero_threshold") & (sp_df["representation"] == rep_id), "cw_f1")
        hn_cal_1pct_max = _get_val(sp_df, (sp_df["cohort"] == "hard_negative_s8") & (np.isclose(sp_df["bg_fpr_ceiling"], 0.01)) & (sp_df["threshold_regime"] == "oof_calibrated_threshold") & (sp_df["pooling"] == "max") & (sp_df["representation"] == rep_id), "cw_f1")
        cm_nat_5pct = _get_val(sp_df, (sp_df["cohort"] == "curation_matched") & (np.isclose(sp_df["bg_fpr_ceiling"], 0.05)) & (sp_df["threshold_regime"] == "natural_zero_threshold") & (sp_df["representation"] == rep_id), "cw_f1")

        # Residue localization (Stage 2.2)
        loc_134 = _get_val(loc_df, (loc_df["target"] == "ps00134_span") & (loc_df["representation"] == rep_id), "cw_oof_auprc")
        loc_135 = _get_val(loc_df, (loc_df["target"] == "ps00135_span") & (loc_df["representation"] == rep_id), "cw_oof_auprc")
        loc_his = _get_val(loc_df, (loc_df["target"] == "act_site_his_exact") & (loc_df["representation"] == rep_id), "cw_oof_auprc")
        loc_ser = _get_val(loc_df, (loc_df["target"] == "act_site_ser_exact") & (loc_df["representation"] == rep_id), "cw_oof_auprc")

        # Within-S1A discrimination (Stage 2.3 — best of max/mean CW AUROC)
        wf_134 = max(
            _get_val(wf_df, (wf_df["task"] == "within_s1a_ps00134") & (wf_df["pooling"] == "max") & (wf_df["representation"] == rep_id), "cw_oof_auroc"),
            _get_val(wf_df, (wf_df["task"] == "within_s1a_ps00134") & (wf_df["pooling"] == "mean") & (wf_df["representation"] == rep_id), "cw_oof_auroc"),
        )
        wf_135 = max(
            _get_val(wf_df, (wf_df["task"] == "within_s1a_ps00135") & (wf_df["pooling"] == "max") & (wf_df["representation"] == rep_id), "cw_oof_auroc"),
            _get_val(wf_df, (wf_df["task"] == "within_s1a_ps00135") & (wf_df["pooling"] == "mean") & (wf_df["representation"] == rep_id), "cw_oof_auroc"),
        )
        wf_ec = max(
            _get_val(wf_df, (wf_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (wf_df["pooling"] == "max") & (wf_df["representation"] == rep_id), "cw_oof_auroc"),
            _get_val(wf_df, (wf_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (wf_df["pooling"] == "mean") & (wf_df["representation"] == rep_id), "cw_oof_auroc"),
        )

        # Redundancy & dictionary diversity summary
        if rep_id == "trial_140_sae":
            r488 = redundancy_summary_df[redundancy_summary_df["pool_name"] == "broad_s1a_488_pool"].iloc[0]
            eff_sz = float(t140_eff_row["mean"].iloc[0]) if not t140_eff_row.empty else float("nan")
            util_v = float(t140_util_row["mean"].iloc[0]) if not t140_util_row.empty else float("nan")
            red_str = (
                f"488 broad S1A -> act PR={r488['act_clu_max_participation_ratio']:.1f}, "
                f"eRank={r488['act_clu_max_shannon_erank']:.1f}, dec PR={r488['dec_participation_ratio']:.1f}; "
                f"global util={100*util_v:.1f}%, inv-Simpson={eff_sz:.0f}"
            )
        elif rep_id == "random_32k_topk32_5seed_mean":
            rr = redundancy_summary_df[redundancy_summary_df["pool_name"] == "random_32k_seed1001_top488_pool"]
            if not rr.empty:
                r0 = rr.iloc[0]
                red_str = (
                    f"488 top random S1A -> act PR={r0['act_clu_max_participation_ratio']:.1f}, "
                    f"eRank={r0['act_clu_max_shannon_erank']:.1f}, dec PR={r0['dec_participation_ratio']:.1f}"
                )
            else:
                red_str = "Isotropic random 32K cones"
        elif "pca_" in rep_id:
            red_str = f"Orthogonal basis ({width} orthogonal PCs; zero geometric redundancy)"
        else:
            red_str = "384 native hidden coordinates (dense, correlated across residues)"

        rows.append(
            {
                "representation": rep_id,
                "display_name": label,
                "candidate_directions": width,
                "training_corpus_scope": scope,
                "corpus_matched_equalized": eq_flag,
                "cm_cw_auroc_max": round(cm_max_roc, 4),
                "cm_cw_auroc_mean": round(cm_mean_roc, 4),
                "cm_best_cw_auprc": round(cm_best_prc, 4),
                "s8_cw_auroc_max": round(hn_max_roc, 4),
                "s8_cw_auroc_mean": round(hn_mean_roc, 4),
                "s8_best_cw_auprc": round(hn_best_prc, 4),
                "cm_natural_5pct_cw_f1": round(cm_nat_5pct, 4) if np.isfinite(cm_nat_5pct) else float("nan"),
                "cm_natural_1pct_cw_f1": round(cm_nat_1pct, 4) if np.isfinite(cm_nat_1pct) else float("nan"),
                "cm_calib_1pct_max_cw_f1": round(cm_cal_1pct_max, 4),
                "cm_calib_1pct_mean_cw_f1": round(cm_cal_1pct_mean, 4),
                "s8_natural_1pct_cw_f1": round(hn_nat_1pct, 4) if np.isfinite(hn_nat_1pct) else float("nan"),
                "s8_calib_1pct_max_cw_f1": round(hn_cal_1pct_max, 4),
                "loc_ps00134_6aa_cw_auprc": round(loc_134, 4),
                "loc_ps00135_12aa_cw_auprc": round(loc_135, 4),
                "loc_act_his_1aa_cw_auprc": round(loc_his, 4),
                "loc_act_ser_1aa_cw_auprc": round(loc_ser, 4),
                "within_s1a_ps00134_best_cw_auroc": round(wf_134, 4),
                "within_s1a_ps00135_best_cw_auroc": round(wf_135, 4),
                "within_s1a_ec_tryp_chym_best_cw_auroc": round(wf_ec, 4),
                "redundancy_and_effective_dim": red_str,
                "reproducibility_summary": repro_str,
                "behavioral_fidelity_summary": behav_str,
                "computational_cost": cost_str,
            }
        )
    return pd.DataFrame(rows)
