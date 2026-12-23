"""Publication-quality PNG-only (300 DPI) figures for Stage 2 incremental interpretability.

Reads directly from compact canonical summaries in
results/summaries/trial_140_incremental_value/ and exports PNG only under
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
    REP_COLORS,
    REP_LABELS,
    _configure_style,
    _save_png,
)

REP_ORDER = [
    "trial_140_sae",
    "random_32k_topk32_5seed_mean",
    "native_progen3_384",
    "pca_384_corpus_matched",
    "pca_32_corpus_matched",
    "pca_384_s1a70_train_non_equiv",
]


def make_figure_4_sparse_specificity(
    spec_df: pd.DataFrame, rand_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 4: Sparse Specificity (<5% & <1% BG ceilings) on BOTH curation_matched & hard_negative_s8."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), sharey=True)

    panel_specs = [
        (0, 0, "curation_matched", 0.05, "A. Curation-Matched — <5% BG Ceiling"),
        (0, 1, "curation_matched", 0.01, "B. Curation-Matched — <1% BG Ceiling"),
        (1, 0, "hard_negative_s8", 0.05, "C. Hard-Negative S8 — <5% BG Ceiling"),
        (1, 1, "hard_negative_s8", 0.01, "D. Hard-Negative S8 — <1% BG Ceiling"),
    ]

    for r_i, c_i, cohort, ceil, title in panel_specs:
        ax = axes[r_i, c_i]
        sub_cal_max = spec_df[
            (spec_df["cohort"] == cohort)
            & (np.isclose(spec_df["bg_fpr_ceiling"], ceil))
            & (spec_df["threshold_regime"] == "oof_calibrated_threshold")
            & (spec_df["pooling"] == "max")
        ].set_index("representation")
        sub_cal_mean = spec_df[
            (spec_df["cohort"] == cohort)
            & (np.isclose(spec_df["bg_fpr_ceiling"], ceil))
            & (spec_df["threshold_regime"] == "oof_calibrated_threshold")
            & (spec_df["pooling"] == "mean")
        ].set_index("representation")
        sub_nat = spec_df[
            (spec_df["cohort"] == cohort)
            & (np.isclose(spec_df["bg_fpr_ceiling"], ceil))
            & (spec_df["threshold_regime"] == "natural_zero_threshold")
            & (spec_df["pooling"] == "max")
        ].set_index("representation")
        rsub_cal = rand_df[
            (rand_df["cohort"] == cohort)
            & (np.isclose(rand_df["bg_fpr_ceiling"], ceil))
            & (rand_df["threshold_regime"] == "oof_calibrated_threshold")
            & (rand_df["pooling"] == "max")
        ]

        t140_cal = float(sub_cal_max.loc["trial_140_sae", "cw_f1"])
        ax.axvline(t140_cal, color="#003087", ls="--", lw=0.9, alpha=0.55)
        ns_cw = float(sub_cal_max["cw_noskill_f1"].iloc[0])
        ax.axvline(ns_cw, color="#CC79A7", ls=":", lw=1.0, label="No-Skill CW F1" if (r_i == 0 and c_i == 0) else None)

        y_pos = np.arange(len(REP_ORDER))
        for idx, rep in enumerate(REP_ORDER):
            col = REP_COLORS[rep]
            # 1) OOF Calibrated Max CW-F1 (filled circle)
            if rep in sub_cal_max.index and bool(sub_cal_max.loc[rep, "feasible_all_5_folds"]):
                row = sub_cal_max.loc[rep]
                v = float(row["cw_f1"])
                lo = max(0.0, v - float(row["cw_f1_ci_low"]))
                hi = max(0.0, float(row["cw_f1_ci_high"]) - v)
                ax.errorbar(
                    v, idx - 0.18, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
                    markersize=5.8, capsize=2.3, lw=1.2,
                    label="OOF Calibrated Max CW-F1 (95% CI)" if (idx == 0 and r_i == 0 and c_i == 0) else None,
                )
            # 2) OOF Calibrated Mean CW-F1 (open diamond)
            if rep in sub_cal_mean.index and bool(sub_cal_mean.loc[rep, "feasible_all_5_folds"]):
                row = sub_cal_mean.loc[rep]
                v = float(row["cw_f1"])
                lo = max(0.0, v - float(row["cw_f1_ci_low"]))
                hi = max(0.0, float(row["cw_f1_ci_high"]) - v)
                ax.errorbar(
                    v, idx + 0.0, xerr=[[lo], [hi]], fmt="D", mfc="white", mec=col, ecolor=col,
                    markersize=5.0, capsize=2.3, lw=1.0, alpha=0.9,
                    label="OOF Calibrated Mean CW-F1 (95% CI)" if (idx == 0 and r_i == 0 and c_i == 0) else None,
                )
            # 3) Natural Zero-Threshold (z > 0) CW-F1 (filled triangle) — sparse only!
            nat_txt = "nat: N/A"
            if rep in sub_nat.index and bool(sub_nat.loc[rep, "feasible_all_5_folds"]):
                row_n = sub_nat.loc[rep]
                vn = float(row_n["cw_f1"])
                if rep == "random_32k_topk32_5seed_mean" and pd.notna(row_n["init_cw_f1_sd"]):
                    sd_n = float(row_n["init_cw_f1_sd"])
                    lon, hin = min(vn, sd_n), min(1.0 - vn, sd_n)
                else:
                    lon = max(0.0, vn - float(row_n["cw_f1_ci_low"]))
                    hin = max(0.0, float(row_n["cw_f1_ci_high"]) - vn)
                ax.errorbar(
                    vn, idx + 0.19, xerr=[[lon], [hin]], fmt="^", color=col, ecolor=col,
                    markersize=5.6, capsize=2.3, lw=1.1, alpha=0.85,
                    label="Natural Zero-Threshold (z>0) CW-F1" if (idx == 0 and r_i == 0 and c_i == 0) else None,
                )
                nat_txt = f"nat {vn:.3f}"

            if rep == "random_32k_topk32_5seed_mean" and not rsub_cal.empty:
                ax.scatter(
                    rsub_cal["cw_f1"],
                    np.full(len(rsub_cal), idx - 0.18) + np.linspace(-0.04, 0.04, len(rsub_cal)),
                    s=14, color="#1F2933", alpha=0.75, zorder=6,
                    label="Random 32K Individual Seeds (n=5)" if (r_i == 0 and c_i == 0) else None,
                )

            v_mx = float(sub_cal_max.loc[rep, "cw_f1"]) if rep in sub_cal_max.index else np.nan
            v_mn = float(sub_cal_mean.loc[rep, "cw_f1"]) if rep in sub_cal_mean.index else np.nan
            ax.text(
                1.015, idx, f"mx {v_mx:.3f} | mn {v_mn:.3f} | {nat_txt}",
                va="center", ha="left", fontsize=7.0, color="#1F2933",
            )

        ax.set_yticks(y_pos)
        if c_i == 0:
            ax.set_yticklabels([REP_LABELS[r] for r in REP_ORDER], fontsize=8.3)
        if r_i == 0 and c_i == 0:
            ax.invert_yaxis()
        ax.set_xlim(0.0, 1.48)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("5-Fold Cluster-CV Cluster-Weighted F1 (95% Cluster Bootstrap CI)")
        ax.set_title(f"{title} (No-skill CW F1={ns_cw:.3f})", fontsize=9.1, loc="left")
        ax.grid(axis="x", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.955), ncol=5, frameon=True, framealpha=0.95, fontsize=7.5)
    fig.subplots_adjust(top=0.87, wspace=0.14, hspace=0.34)
    fig.suptitle(
        "Stage 2 Sparse Specificity: S1A Detection Under <5% and <1% Background Firing Ceilings",
        fontsize=11.4, fontweight="bold", y=0.995,
    )
    fig.text(
        0.01, -0.015,
        "Natural zero-threshold (z>0) firing is feasible only for sparse Top-K representations (Trial 140 & Random 32K); dense baselines (Native/PCA) require 1-parameter OOF threshold calibration.",
        fontsize=7.7, color="#555555",
    )
    return _save_png(fig, fig_dir / "04_sparse_specificity_curation_and_hard_negatives.png")


def make_figure_5_residue_localization_and_pooling(
    loc_df: pd.DataFrame, loc_rand_df: pd.DataFrame, pool_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 5: Residue-level motif localization (PS00134/PS00135 & ACT_SITE) + max-vs-mean pooling test."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4))

    # Top row: Panel A (His: PS00134 span + ACT_SITE His), Panel B (Ser: PS00135 span + ACT_SITE Ser)
    top_specs = [
        (0, "ps00134_span", "act_site_his_exact", "A. Histidine Active-Site Localization (PS00134 6-AA & ACT_SITE 1-AA)"),
        (1, "ps00135_span", "act_site_ser_exact", "B. Serine Active-Site Localization (PS00135 12-AA & ACT_SITE 1-AA)"),
    ]
    for c_i, t_span, t_exact, title in top_specs:
        ax = axes[0, c_i]
        s_sp = loc_df[loc_df["target"] == t_span].set_index("representation")
        s_ex = loc_df[loc_df["target"] == t_exact].set_index("representation")
        r_sp = loc_rand_df[loc_rand_df["target"] == t_span]

        t140_sp = float(s_sp.loc["trial_140_sae", "cw_oof_auprc"])
        ns_sp = float(s_sp["cw_noskill_auprc"].iloc[0])
        ns_ex = float(s_ex["cw_noskill_auprc"].iloc[0])
        ax.axvline(t140_sp, color="#003087", ls="--", lw=0.9, alpha=0.55)
        ax.axvline(ns_sp, color="#CC79A7", ls=":", lw=1.0, label="No-Skill Motif AUPRC" if c_i == 0 else None)

        y_pos = np.arange(len(REP_ORDER))
        for idx, rep in enumerate(REP_ORDER):
            col = REP_COLORS[rep]
            r1 = s_sp.loc[rep]
            v1 = float(r1["cw_oof_auprc"])
            lo1 = max(0.0, v1 - float(r1["cw_oof_auprc_ci_low"]))
            hi1 = max(0.0, float(r1["cw_oof_auprc_ci_high"]) - v1)
            ax.errorbar(
                v1, idx - 0.14, xerr=[[lo1], [hi1]], fmt="o", color=col, ecolor=col,
                markersize=6.0, capsize=2.4, lw=1.25,
                label="PROSITE Motif Span CW-AUPRC (95% CI)" if (c_i == 0 and idx == 0) else None,
            )
            r2 = s_ex.loc[rep]
            v2 = float(r2["cw_oof_auprc"])
            lo2 = max(0.0, v2 - float(r2["cw_oof_auprc_ci_low"]))
            hi2 = max(0.0, float(r2["cw_oof_auprc_ci_high"]) - v2)
            ax.errorbar(
                v2, idx + 0.14, xerr=[[lo2], [hi2]], fmt="s", mfc="white", mec=col, ecolor=col,
                markersize=5.4, capsize=2.4, lw=1.1, alpha=0.9,
                label="UniProt ACT_SITE 1-AA CW-AUPRC (95% CI)" if (c_i == 0 and idx == 0) else None,
            )
            if rep == "random_32k_topk32_5seed_mean" and not r_sp.empty:
                ax.scatter(
                    r_sp["cw_oof_auprc"],
                    np.full(len(r_sp), idx - 0.14) + np.linspace(-0.04, 0.04, len(r_sp)),
                    s=14, color="#1F2933", alpha=0.75, zorder=6,
                    label="Random 32K Seeds (n=5, span)" if c_i == 0 else None,
                )
            ax.text(
                1.015, idx, f"span {v1:.3f} (F1 {float(r1['cw_opt_f1']):.2f}) | 1-AA {v2:.3f}",
                va="center", ha="left", fontsize=7.0, color="#1F2933",
            )

        ax.set_yticks(y_pos)
        if c_i == 0:
            ax.set_yticklabels([REP_LABELS[r] for r in REP_ORDER], fontsize=8.2)
            ax.invert_yaxis()
        else:
            ax.set_yticklabels([])
            ax.invert_yaxis()
        ax.set_xlim(0.0, 1.46)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("5-Fold Cluster-CV Token-Level Cluster-Weighted AUPRC")
        ax.set_title(f"{title}\nNo-skill CW-AUPRC: span={ns_sp:.4f}, 1-AA={ns_ex:.4f}", fontsize=8.8, loc="left")
        ax.grid(axis="x", alpha=0.25, ls=":")

    # Bottom-left: Panel C — Neutral Pooling Mechanism Scatter (Active Token Fraction vs Best Motif Token AUPRC)
    ax_c = axes[1, 0]
    grp_styles = {
        "max_only_top50": ("#003087", "o", "Top-50 Max-Only"),
        "both_top50": ("#009E73", "D", "Both Top-50"),
        "mean_only_top50": ("#E69F00", "^", "Top-50 Mean-Only"),
    }
    for grp, (col, mk, lbl) in grp_styles.items():
        g = pool_df[pool_df["selection_group"] == grp]
        if g.empty:
            continue
        ax_c.scatter(
            100.0 * g["mean_active_token_frac_in_firing_s1a"],
            g["best_prosite_motif_token_auprc"],
            c=col, marker=mk, s=42, alpha=0.82, edgecolors="white", linewidths=0.4,
            label=f"{lbl} (n={len(g)})",
        )
    ax_c.set_xlabel("Mean Active Token Fraction per Firing S1A Sequence (%)")
    ax_c.set_ylabel("Best PROSITE Motif Token AUPRC (PS00134 / PS00135)")
    ax_c.set_title("C. Trial 140 Neutral Pooling Test: Firing Breadth vs Motif Localization", fontsize=9.0, loc="left")
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax_c.grid(alpha=0.25, ls=":")

    # Bottom-right: Panel D — Group Comparison (Max-Only vs Both vs Mean-Only) on Firing Breadth & Positional Entropy
    ax_d = axes[1, 1]
    order_g = ["max_only_top50", "both_top50", "mean_only_top50"]
    labels_g = ["Max-Only\nTop-50", "Overlap\n(Both)", "Mean-Only\nTop-50"]
    x_g = np.arange(len(order_g))
    w = 0.26
    med_frac = [float(pool_df.loc[pool_df["selection_group"] == g, "mean_active_token_frac_in_firing_s1a"].median()) for g in order_g]
    med_ent = [float(pool_df.loc[pool_df["selection_group"] == g, "mean_normalized_positional_entropy"].median()) for g in order_g]
    med_ap = [float(pool_df.loc[pool_df["selection_group"] == g, "best_prosite_motif_token_auprc"].median()) for g in order_g]

    b1 = ax_d.bar(x_g - w, med_frac, width=w, color="#56B4E9", label="Median Active Token Fraction")
    b2 = ax_d.bar(x_g, med_ent, width=w, color="#009E73", label="Median Normalized Positional Entropy")
    b3 = ax_d.bar(x_g + w, med_ap, width=w, color="#003087", label="Median Best Motif Token AUPRC")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3)
    ax_d.set_xticks(x_g)
    ax_d.set_xticklabels(labels_g)
    ax_d.set_ylim(0.0, 0.62)
    ax_d.set_ylabel("Median Metric Value (0–1 scale)")
    ax_d.set_title("D. Max-Selected vs Mean-Selected Latent Property Medians", fontsize=9.0, loc="left")
    ax_d.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)
    ax_d.grid(axis="y", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.96), ncol=4, frameon=True, framealpha=0.95, fontsize=7.6)
    fig.subplots_adjust(top=0.88, wspace=0.22, hspace=0.35)
    fig.suptitle(
        "Stage 2 Residue-Level Active-Site Localization and Neutral Max-vs-Mean Pooling Test",
        fontsize=11.4, fontweight="bold", y=0.995,
    )
    return _save_png(fig, fig_dir / "05_residue_level_motif_localization_and_pooling.png")


def make_figure_6_within_family_discrimination(
    wf_df: pd.DataFrame, wf_rand_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 6: Head-to-head within-S1A discrimination across PS00134, PS00135, and EC S1 pocket tasks."""
    tasks = list(wf_df["task"].drop_duplicates())
    n_t = len(tasks)
    ncols = 2
    nrows = (n_t + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 4.6 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    task_titles = {
        "within_s1a_ps00134": "A. Within-S1A: PS00134 His Motif Present vs Absent",
        "within_s1a_ps00135": "B. Within-S1A: PS00135 Ser Motif Present vs Absent",
        "within_s1a_ec_trypsin_vs_chymotrypsin": "C. Within-S1A: EC 3.4.21.4 Trypsin vs EC 3.4.21.1 Chymotrypsin*",
        "within_s1a_ec_basic_vs_hydrophobic_s1": "D. Within-S1A: Basic (3.4.21.4/35) vs Hydrophobic (3.4.21.1/36) S1*",
    }

    for t_i, tname in enumerate(tasks):
        ax = axes_flat[t_i]
        sub_mx = wf_df[(wf_df["task"] == tname) & (wf_df["pooling"] == "max")].set_index("representation")
        sub_mn = wf_df[(wf_df["task"] == tname) & (wf_df["pooling"] == "mean")].set_index("representation")
        rsub_mx = wf_rand_df[(wf_rand_df["task"] == tname) & (wf_rand_df["pooling"] == "max")]

        t140_mx = float(sub_mx.loc["trial_140_sae", "cw_oof_auroc"])
        ax.axvline(t140_mx, color="#003087", ls="--", lw=0.9, alpha=0.55)
        n_s = int(sub_mx["n_sequences"].iloc[0])
        n_c = int(sub_mx["n_clusters"].iloc[0])
        ns_cw = float(sub_mx["cw_noskill_auprc"].iloc[0])

        y_pos = np.arange(len(REP_ORDER))
        for idx, rep in enumerate(REP_ORDER):
            col = REP_COLORS[rep]
            r1 = sub_mx.loc[rep]
            v1 = float(r1["cw_oof_auroc"])
            lo1 = max(0.0, v1 - float(r1["cw_oof_auroc_ci_low"]))
            hi1 = max(0.0, float(r1["cw_oof_auroc_ci_high"]) - v1)
            ax.errorbar(
                v1, idx - 0.14, xerr=[[lo1], [hi1]], fmt="o", color=col, ecolor=col,
                markersize=5.8, capsize=2.4, lw=1.25,
                label="Max-Pooled CW-AUROC (95% CI)" if (t_i == 0 and idx == 0) else None,
            )
            r2 = sub_mn.loc[rep]
            v2 = float(r2["cw_oof_auroc"])
            lo2 = max(0.0, v2 - float(r2["cw_oof_auroc_ci_low"]))
            hi2 = max(0.0, float(r2["cw_oof_auroc_ci_high"]) - v2)
            ax.errorbar(
                v2, idx + 0.14, xerr=[[lo2], [hi2]], fmt="D", mfc="white", mec=col, ecolor=col,
                markersize=5.0, capsize=2.4, lw=1.05, alpha=0.9,
                label="Mean-Pooled CW-AUROC (95% CI)" if (t_i == 0 and idx == 0) else None,
            )
            if rep == "random_32k_topk32_5seed_mean" and not rsub_mx.empty:
                ax.scatter(
                    rsub_mx["cw_oof_auroc"],
                    np.full(len(rsub_mx), idx - 0.14) + np.linspace(-0.04, 0.04, len(rsub_mx)),
                    s=14, color="#1F2933", alpha=0.75, zorder=6,
                    label="Random 32K Individual Seeds (n=5, max)" if t_i == 0 else None,
                )
            ax.text(
                1.012, idx, f"mx {v1:.3f} (PRC {float(r1['cw_oof_auprc']):.2f}) | mn {v2:.3f}",
                va="center", ha="left", fontsize=7.0, color="#1F2933",
            )

        ax.set_yticks(y_pos)
        if t_i % ncols == 0:
            ax.set_yticklabels([REP_LABELS[r] for r in REP_ORDER], fontsize=8.2)
        if t_i == 0:
            ax.invert_yaxis()
        lo_x = min(0.55, float(min(sub_mx["cw_oof_auroc_ci_low"].min(), sub_mn["cw_oof_auroc_ci_low"].min())) - 0.04)
        ax.set_xlim(max(0.45, lo_x), 1.24)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("5-Fold Cluster-CV Cluster-Weighted OOF AUROC")
        ax.set_title(
            f"{task_titles.get(tname, tname)}\nN={n_s:,} seqs, G={n_c:,} clu | No-skill CW-AUPRC={ns_cw:.3f}",
            fontsize=8.8, loc="left",
        )
        ax.grid(axis="x", alpha=0.25, ls=":")

    for extra_i in range(n_t, len(axes_flat)):
        axes_flat[extra_i].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.955), ncol=3, frameon=True, framealpha=0.95, fontsize=7.8)
    fig.subplots_adjust(top=0.87, wspace=0.14, hspace=0.38)
    fig.suptitle(
        "Stage 2 Within-Family S1A Discrimination: Catalytic Motifs and Authoritative EC S1 Pocket Specificity",
        fontsize=11.4, fontweight="bold", y=0.995,
    )
    fig.text(
        0.01, -0.015,
        "*EC tasks evaluate only UniProt EC-annotated S1A entries (1,266 unannotated entries excluded as UNKNOWN; TrEMBL EC labels are partially rule-propagated).",
        fontsize=7.7, color="#555555",
    )
    return _save_png(fig, fig_dir / "06_within_family_s1a_discrimination.png")


def generate_stage2_figures(
    summary_dir: Path = Path("results/summaries/trial_140_incremental_value"),
    fig_dir: Path = Path("figures/trial_140_incremental_value"),
) -> dict[str, Any]:
    _configure_style()
    spec_df = pd.read_csv(summary_dir / "sparse_specificity.csv")
    spec_rand_df = pd.read_csv(summary_dir / "sparse_specificity_random_seeds.csv")
    loc_df = pd.read_csv(summary_dir / "residue_localization.csv")
    loc_rand_df = pd.read_csv(summary_dir / "residue_localization_random_seeds.csv")
    pool_df = pd.read_csv(summary_dir / "pooling_mechanism_test.csv")
    wf_df = pd.read_csv(summary_dir / "within_family_baselines.csv")
    wf_rand_df = pd.read_csv(summary_dir / "within_family_random_seeds.csv")

    p4 = make_figure_4_sparse_specificity(spec_df, spec_rand_df, fig_dir)
    p5 = make_figure_5_residue_localization_and_pooling(loc_df, loc_rand_df, pool_df, fig_dir)
    p6 = make_figure_6_within_family_discrimination(wf_df, wf_rand_df, fig_dir)
    return {"figures": [str(p4), str(p5), str(p6)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/trial_140_incremental_value"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/trial_140_incremental_value"))
    args = p.parse_args()
    out = generate_stage2_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
