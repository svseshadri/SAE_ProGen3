"""Publication-quality PNG-only (300 DPI) synthesis figures for Stage 3.

Reads directly from compact canonical summaries in
results/summaries/trial_140_incremental_value/ and local pairwise arrays in
results/20261222/trial_140_incremental_value/stage3_redundancy/, exporting PNG only under
figures/trial_140_incremental_value/ per AGENTS.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.visualization.incremental_value_stage1_figures import (
    _configure_style,
    _save_png,
)


def make_figure_7_redundancy_structure(
    red_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    npz_path: Path,
    fig_dir: Path,
) -> Path:
    """Figure 7: Data-driven redundancy across thresholds, spectral dimensionality, and geometry-vs-activation decoupling."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5))
    fig.subplots_adjust(wspace=0.26, hspace=0.35)

    # Panel A: Data-driven UPGMA cluster-count curve (% of nominal features remaining as clusters) vs similarity threshold
    ax = axes[0, 0]
    curve_specs = [
        ("broad_s1a_488_pool", "s1a_cluster_max_corr", "#003087", "-", "o", "Trial 140 Broad 488 — S1A Act. Corr."),
        ("broad_s1a_488_pool", "decoder_cosine", "#003087", "--", "s", "Trial 140 Broad 488 — Decoder Cosine"),
        ("stage2_top66_pooling_pool", "s1a_cluster_max_corr", "#009E73", "-", "D", "Trial 140 Top-66 — S1A Act. Corr."),
        ("within_s1a_motif_top100_pool", "s1a_cluster_max_corr", "#E69F00", "-", "^", "Trial 140 Within-S1A Motif (96) — Act. Corr."),
        ("random_32k_seed1001_top488_pool", "s1a_cluster_max_corr", "#7A7A7A", ":", "x", "Random 32K Top-488 — S1A Act. Corr."),
    ]
    for pname, mod, col, ls, mk, lbl in curve_specs:
        sub = sweep_df[(sweep_df["pool_name"] == pname) & (sweep_df["similarity_modality"] == mod)].sort_values("similarity_threshold")
        if sub.empty:
            continue
        pct_clu = 100.0 * sub["n_clusters_upgma"] / sub["n_features"]
        ax.plot(sub["similarity_threshold"], pct_clu, color=col, ls=ls, marker=mk, ms=4.8, lw=1.6, label=lbl)
    ax.set_xlabel("UPGMA Similarity Cut Threshold ($\\tau$)")
    ax.set_ylabel("Distinct Clusters (% of Nominal Pool Size)")
    ax.set_title("A. Data-Driven Cluster Sweep Across Thresholds (No Preset K)", loc="left", fontsize=9.2)
    ax.set_xlim(0.08, 0.97)
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Nominal Pool Size vs Decoder PR vs S1A Cluster-Averaged Activation PR & eRank
    ax = axes[0, 1]
    pools_b = [
        ("stage2_top66_pooling_pool", "T140\nTop-66"),
        ("within_s1a_motif_top100_pool", "T140\nMotif (96)"),
        ("broad_s1a_488_pool", "T140\nBroad 488"),
        ("random_32k_seed1001_top488_pool", "Rand32K\nTop-488"),
        ("high_specificity_bg_lt1pct_pool", "T140\n<1% BG (7)"),
    ]
    sub_b = red_df.set_index("pool_name")
    valid_b = [(p, lbl) for p, lbl in pools_b if p in sub_b.index]
    x = np.arange(len(valid_b))
    w = 0.21
    vals_nom = [float(sub_b.loc[p, "n_features"]) for p, _ in valid_b]
    vals_dec = [float(sub_b.loc[p, "dec_participation_ratio"]) for p, _ in valid_b]
    vals_er = [float(sub_b.loc[p, "act_clu_max_shannon_erank"]) for p, _ in valid_b]
    vals_pr = [float(sub_b.loc[p, "act_clu_max_participation_ratio"]) for p, _ in valid_b]

    b1 = ax.bar(x - 1.5 * w, vals_nom, width=w, color="#CBD5E1", edgecolor="#475569", lw=0.6, label="Nominal Feature Count ($M$)")
    b2 = ax.bar(x - 0.5 * w, vals_dec, width=w, color="#56B4E9", label="Decoder Geometry PR ($W_{\\mathrm{dec}}$)")
    b3 = ax.bar(x + 0.5 * w, vals_er, width=w, color="#009E73", label="S1A Act. Shannon eRank")
    b4 = ax.bar(x + 1.5 * w, vals_pr, width=w, color="#003087", label="S1A Act. Participation Ratio (PR)")
    ax.set_yscale("log")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.1f}" if h < 20 else f"{int(round(h))}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, txt, ha="center", va="bottom", fontsize=6.7, rotation=30)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in valid_b], fontsize=8.0)
    ax.set_ylim(1.0, 6500)
    ax.set_ylabel("Effective Dimensionality (log scale)")
    ax.set_title("B. Nominal Count vs Geometric & Functional Effective Rank", loc="left", fontsize=9.2)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel C: Geometry vs Activation Decoupling Scatter (Broad 488 Pool, hexbin/subsampled scatter)
    ax = axes[1, 0]
    if npz_path.is_file():
        arrays = np.load(npz_path)
        g_off = arrays["broad_s1a_488_pool__dec_cos_off"]
        r_off = arrays["broad_s1a_488_pool__act_clu_max_off"]
        hb = ax.hexbin(g_off, r_off, gridsize=45, bins="log", cmap="cividis", mincnt=1)
        cb = fig.colorbar(hb, ax=ax, pad=0.02)
        cb.set_label("log10(Feature Pairs)", fontsize=7.8)
        r488 = sub_b.loc["broad_s1a_488_pool"]
        ax.axhline(0.70, color="#D55E00", ls="--", lw=0.9, alpha=0.8)
        ax.axvline(0.30, color="#D55E00", ls=":", lw=0.9, alpha=0.8)
        ax.text(
            0.03, 0.96,
            f"Broad 488 Pool ({int(r488['n_unique_pairs']):,} pairs)\n"
            f"Spearman $\\rho$ = {float(r488['geom_vs_act_clu_spearman_rho']):.3f}\n"
            f"High act ($r\\geq 0.7$) with $|\\cos|<0.3$: {100*float(r488['frac_high_act_ge070_with_low_geom_lt030']):.1f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
    ax.set_xlabel("Pairwise Decoder Geometric Cosine ($\\cos(w_i, w_j)$)")
    ax.set_ylabel("Pairwise S1A Cluster-Avg Activation Corr. ($r$)")
    ax.set_title("C. Geometric Similarity vs Activation Correlation Decoupling", loc="left", fontsize=9.2)
    ax.grid(alpha=0.25, ls=":")

    # Panel D: Cumulative S1A Cluster-Averaged Variance Curve (Decoder Geometry vs S1A Activations)
    ax = axes[1, 1]
    if npz_path.is_file():
        arrays = np.load(npz_path)
        var_specs = [
            ("broad_s1a_488_pool__act_clu_max_cum_var", "#003087", "-", "Trial 140 Broad 488 — S1A Activations"),
            ("broad_s1a_488_pool__dec_cum_var", "#003087", "--", "Trial 140 Broad 488 — Decoder Geometry"),
            ("stage2_top66_pooling_pool__act_clu_max_cum_var", "#009E73", "-", "Trial 140 Top-66 — S1A Activations"),
            ("within_s1a_motif_top100_pool__act_clu_max_cum_var", "#E69F00", "-", "Trial 140 Motif-96 — S1A Activations"),
            ("random_32k_seed1001_top488_pool__act_clu_max_cum_var", "#7A7A7A", ":", "Random 32K Top-488 — S1A Activations"),
        ]
        for key, col, ls, lbl in var_specs:
            if key in arrays:
                cv = arrays[key]
                k_grid = np.arange(1, len(cv) + 1)
                ax.plot(k_grid, 100.0 * cv, color=col, ls=ls, lw=1.7, label=lbl)
    ax.axhline(80.0, color="#64748B", ls=":", lw=0.8)
    ax.axhline(90.0, color="#64748B", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Principal Components (log scale)")
    ax.set_ylabel("Cumulative Variance Explained (%)")
    ax.set_title("D. Spectral Compression of S1A Candidate Pools", loc="left", fontsize=9.2)
    ax.set_ylim(0, 103)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle(
        "Stage 3 Data-Driven Redundancy Structure: Geometric Orthogonality Does Not Imply Functional Independence",
        fontsize=11.3, fontweight="bold", y=0.99,
    )
    return _save_png(fig, fig_dir / "07_redundancy_and_effective_dimensionality.png")


def make_figure_8_comparative_evidence_matrix(
    mat_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 8: Publication synthesis heatmap comparing equalized representations across Stages 1–3."""
    core_reps = [
        "trial_140_sae",
        "random_32k_topk32_5seed_mean",
        "native_progen3_384",
        "pca_384_corpus_matched",
        "pca_32_corpus_matched",
    ]
    sub = mat_df.set_index("representation").reindex(core_reps)

    metric_specs = [
        ("cm_cw_auroc_max", "CM AUROC\n(Max)"),
        ("cm_cw_auroc_mean", "CM AUROC\n(Mean)"),
        ("s8_cw_auroc_max", "S8 AUROC\n(Max)"),
        ("s8_cw_auroc_mean", "S8 AUROC\n(Mean)"),
        ("cm_natural_1pct_cw_f1", "CM <1% BG\nNatural F1"),
        ("cm_calib_1pct_mean_cw_f1", "CM <1% BG\nCalib. Mean F1"),
        ("s8_calib_1pct_max_cw_f1", "S8 <1% BG\nCalib. Max F1"),
        ("loc_ps00134_6aa_cw_auprc", "Loc. PS00134\n6-AA AUPRC"),
        ("loc_ps00135_12aa_cw_auprc", "Loc. PS00135\n12-AA AUPRC"),
        ("loc_act_his_1aa_cw_auprc", "Loc. His\n1-AA AUPRC"),
        ("loc_act_ser_1aa_cw_auprc", "Loc. Ser\n1-AA AUPRC"),
        ("within_s1a_ps00134_best_cw_auroc", "Within-S1A\nPS00134 ROC"),
        ("within_s1a_ps00135_best_cw_auroc", "Within-S1A\nPS00135 ROC"),
        ("within_s1a_ec_tryp_chym_best_cw_auroc", "Within-S1A\nEC Tryp/Chym"),
    ]

    raw_mat = np.zeros((len(core_reps), len(metric_specs)), dtype=np.float64)
    norm_mat = np.zeros_like(raw_mat)
    for j, (col, _) in enumerate(metric_specs):
        vals = sub[col].to_numpy(dtype=np.float64)
        raw_mat[:, j] = vals
        valid = np.isfinite(vals)
        if valid.any():
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
            if vmax - vmin > 1e-9:
                norm_mat[:, j] = np.where(valid, (vals - vmin) / (vmax - vmin), np.nan)
            else:
                norm_mat[:, j] = np.where(valid, 0.5, np.nan)
        else:
            norm_mat[:, j] = np.nan

    fig, ax = plt.subplots(figsize=(15.4, 5.4))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#E2E8F0")
    im = ax.imshow(np.ma.masked_invalid(norm_mat), cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)

    # Annotate exact metric values + highlight column winner in bold
    for j in range(len(metric_specs)):
        col_vals = raw_mat[:, j]
        max_v = float(np.nanmax(col_vals)) if np.isfinite(col_vals).any() else np.nan
        for i in range(len(core_reps)):
            v = raw_mat[i, j]
            if not np.isfinite(v):
                txt, fg, fw = "N/A", "#64748B", "normal"
            else:
                txt = f"{v:.3f}"
                fg = "white" if norm_mat[i, j] > 0.62 else "#0F172A"
                fw = "bold" if np.isclose(v, max_v, atol=1e-4) else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=fg, fontsize=7.6, fontweight=fw)

    # Group separator lines between domains
    for sep in [3.5, 6.5, 10.5]:
        ax.axvline(sep, color="white", lw=2.4)

    ax.set_xticks(np.arange(len(metric_specs)))
    ax.set_xticklabels([lbl for _, lbl in metric_specs], fontsize=7.8, rotation=22, ha="right")
    ax.set_yticks(np.arange(len(core_reps)))
    ax.set_yticklabels([str(sub.loc[r, "display_name"]) for r in core_reps], fontsize=8.8)

    # Domain headers above columns
    for x_mid, d_lbl in [
        (1.5, "Stage 1: Predictive Parity (CW AUROC)"),
        (5.0, "Stage 2.1: Specificity (<1% BG)"),
        (8.5, "Stage 2.2: Residue Localization"),
        (12.0, "Stage 2.3: Within-S1A"),
    ]:
        ax.text(x_mid, -0.72, d_lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")

    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cb.set_label("Column-Normalized Rank (0 = lowest, 1 = highest)", fontsize=8.0)
    ax.set_title(
        "Stage 3 Comparative Evidence Synthesis Matrix Across Corpus-Matched Equalized Representations",
        fontsize=11.2, fontweight="bold", pad=26, loc="left",
    )
    fig.text(
        0.01, -0.04,
        "Bold values denote column maximum across equalized representations. All metrics are cluster-weighted 5-fold cluster-CV out-of-fold estimates; N/A indicates threshold-free zero-firing infeasibility for dense representations.",
        fontsize=7.7, color="#475569",
    )
    return _save_png(fig, fig_dir / "08_comparative_evidence_synthesis_matrix.png")


def generate_stage3_figures(
    summary_dir: Path = Path("results/summaries/trial_140_incremental_value"),
    fig_dir: Path = Path("figures/trial_140_incremental_value"),
    local_dir: Path = Path("results/20261222/trial_140_incremental_value"),
) -> dict[str, Any]:
    _configure_style()
    red_df = pd.read_csv(summary_dir / "redundancy_structure.csv")
    sweep_df = pd.read_csv(summary_dir / "redundancy_threshold_sweep.csv")
    mat_df = pd.read_csv(summary_dir / "comparative_evidence_matrix.csv")
    npz_path = local_dir / "stage3_redundancy/redundancy_pairwise_arrays.npz"

    p7 = make_figure_7_redundancy_structure(red_df, sweep_df, npz_path, fig_dir)
    p8 = make_figure_8_comparative_evidence_matrix(mat_df, fig_dir)
    return {"figures": [str(p7), str(p8)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/trial_140_incremental_value"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/trial_140_incremental_value"))
    p.add_argument("--local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    args = p.parse_args()
    out = generate_stage3_figures(args.summary_dir, args.fig_dir, args.local_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
