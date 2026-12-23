"""Publication-quality PNG-only (300 DPI) figures for Stage 1 incremental interpretability.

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

# Consistent colorblind-accessible representation palette across all Stage 1 figures
REP_COLORS = {
    "trial_140_sae": "#003087",                  # Duke Blue
    "random_32k_topk32_5seed_mean": "#7A7A7A",   # Neutral Gray
    "native_progen3_384": "#009E73",             # Teal
    "pca_384_corpus_matched": "#E69F00",         # Amber / Orange
    "pca_32_corpus_matched": "#56B4E9",          # Sky Blue
    "pca_384_s1a70_train_non_equiv": "#D55E00",  # Vermilion (flagged non-equivalent)
}

REP_LABELS = {
    "trial_140_sae": "Trial 140 SAE (32K, benign-only)",
    "random_32k_topk32_5seed_mean": "Random 32K TopK-32 (5-seed mean)",
    "native_progen3_384": "Native ProGen-3 Layer 6 (384)",
    "pca_384_corpus_matched": "Corpus-Matched PCA-384 (benign-only)",
    "pca_32_corpus_matched": "Corpus-Matched PCA-32 (benign-only)",
    "pca_384_s1a70_train_non_equiv": "Non-Equiv. s1a70_train PCA-384*",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "savefig.bbox": "tight",
        }
    )


def _save_png(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, format="png")
    plt.close(fig)
    return path


def make_figure_1_cohort_ascertainment(
    comp_df: pd.DataFrame, ess_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 1: Ascertainment imbalance, nominal vs effective sample size, and prevalence shifts."""
    cohorts = ["original_eligible", "reviewed_only_original", "curation_matched", "hard_negative_s8"]
    c_labels = ["Original\nEligible", "Reviewed-Only\nControl", "Curation-\nMatched", "Hard-Neg.\n(S8 Subtilisin)"]
    comp = comp_df.set_index("cohort").reindex(cohorts)
    ess_pos = ess_df[ess_df["subgroup"] == "positive_s1a"].set_index("cohort").reindex(cohorts)
    ess_neg = ess_df[ess_df["subgroup"] == "negative_comp"].set_index("cohort").reindex(cohorts)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    fig.subplots_adjust(wspace=0.30)
    x = np.arange(len(cohorts))
    w = 0.36

    # Panel A: Reviewed Swiss-Prot proportion (S1A vs Comparator)
    ax = axes[0]
    b1 = ax.bar(x - w / 2, 100 * comp["pos_reviewed_seq_frac"], width=w, color="#003087", label="S1A Positive")
    b2 = ax.bar(x + w / 2, 100 * comp["neg_reviewed_seq_frac"], width=w, color="#E69F00", label="Negative / Comparator")
    for b_idx, bars in enumerate((b1, b2)):
        for bar in bars:
            h = bar.get_height()
            x_off = -0.02 if b_idx == 0 else 0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2 + x_off,
                h + 2.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Reviewed Swiss-Prot Share (%)")
    ax.set_title("A. Review-Status Ascertainment Imbalance", loc="left")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Positive S1A Nominal Sequences vs Clusters vs Kish Effective Clusters
    ax = axes[1]
    w3 = 0.26
    s1 = ax.bar(x - w3, ess_pos["n_sequences"], width=w3, color="#56B4E9", label="Nominal Sequences (N)")
    s2 = ax.bar(x, ess_pos["n_clusters"], width=w3, color="#009E73", label="70%-ID Clusters (G)")
    s3 = ax.bar(x + w3, ess_pos["kish_effective_clusters"], width=w3, color="#003087", label="Kish Effective Clusters ($G_{\\mathrm{eff}}$)")
    ax.set_yscale("log")
    for bars in (s1, s2, s3):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}" if h < 10 else f"{int(round(h)):,}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.15, lbl, ha="center", va="bottom", fontsize=7.1, rotation=20)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylim(1.0, 45000)
    ax.set_ylabel("Positive-Class Observational Units (log scale)")
    ax.set_title("B. Nominal vs Effective S1A Sample Size", loc="left")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel C: No-Skill AUPRC Baseline (Sequence-Weighted vs Cluster-Weighted)
    ax = axes[2]
    p1 = ax.bar(x - w / 2, comp["seq_weighted_prevalence_noskill_auprc"], width=w, color="#003087", label="Seq-Weighted No-Skill AUPRC")
    p2 = ax.bar(x + w / 2, comp["cluster_weighted_prevalence_noskill_auprc"], width=w, color="#CC79A7", label="Cluster-Weighted No-Skill AUPRC")
    for bars in (p1, p2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Positive Prevalence (= No-Skill AUPRC)")
    ax.set_title("C. No-Skill AUPRC Reference Across Cohorts", loc="left")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.suptitle(
        "Stage 1 Cohort Composition, Ascertainment Imbalance, and Effective Cluster Sample Size",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    return _save_png(fig, fig_dir / "01_cohort_ascertainment_and_effective_sample_size.png")


def make_figure_2_equalized_baselines(
    cm_df: pd.DataFrame, rand_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 2: Equalized max & mean baselines on Original Eligible vs Curation-Matched cohorts."""
    rep_order = [
        "trial_140_sae",
        "random_32k_topk32_5seed_mean",
        "native_progen3_384",
        "pca_384_corpus_matched",
        "pca_32_corpus_matched",
        "pca_384_s1a70_train_non_equiv",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), sharey=True)
    fig.subplots_adjust(wspace=0.14, hspace=0.34)

    panel_specs = [
        (0, 0, "original_eligible", "max", "A. Original Eligible — Max Pooling (N=7,628; G=3,432)"),
        (0, 1, "curation_matched", "max", "B. Curation-Matched — Max Pooling (Matched 4.6% Reviewed)"),
        (1, 0, "original_eligible", "mean", "C. Original Eligible — Mean Pooling (N=7,628; G=3,432)"),
        (1, 1, "curation_matched", "mean", "D. Curation-Matched — Mean Pooling (Matched 4.6% Reviewed)"),
    ]

    for r_i, c_i, cohort, pooling, title in panel_specs:
        ax = axes[r_i, c_i]
        sub = cm_df[(cm_df["cohort"] == cohort) & (cm_df["pooling"] == pooling)].set_index("representation")
        rsub = rand_df[(rand_df["cohort"] == cohort) & (rand_df["pooling"] == pooling)]
        if sub.empty:
            continue
        t140_seq_auc = float(sub.loc["trial_140_sae", "seq_oof_auroc"])
        ax.axvline(t140_seq_auc, color="#003087", ls="--", lw=0.9, alpha=0.6)

        y_pos = np.arange(len(rep_order))
        for idx, rep in enumerate(rep_order):
            if rep not in sub.index:
                continue
            row = sub.loc[rep]
            col = REP_COLORS[rep]

            # Sequence-weighted AUROC (filled circle) and Cluster-weighted AUROC (open square)
            s_auc = float(row["seq_oof_auroc"])
            s_lo = max(0.0, s_auc - float(row["seq_oof_auroc_ci_low"]))
            s_hi = max(0.0, float(row["seq_oof_auroc_ci_high"]) - s_auc)
            cw_auc = float(row["cw_oof_auroc"])
            cw_lo = max(0.0, cw_auc - float(row["cw_oof_auroc_ci_low"]))
            cw_hi = max(0.0, float(row["cw_oof_auroc_ci_high"]) - cw_auc)

            ax.errorbar(
                s_auc,
                idx - 0.14,
                xerr=[[s_lo], [s_hi]],
                fmt="o",
                color=col,
                ecolor=col,
                markersize=6.0,
                capsize=2.5,
                lw=1.3,
                label="Seq-Weighted 5-Fold CV AUROC (95% CI)" if (idx == 0 and r_i == 0 and c_i == 0) else None,
            )
            ax.errorbar(
                cw_auc,
                idx + 0.14,
                xerr=[[cw_lo], [cw_hi]],
                fmt="s",
                mfc="white",
                mec=col,
                ecolor=col,
                markersize=5.4,
                capsize=2.5,
                lw=1.1,
                alpha=0.85,
                label="Cluster-Weighted 5-Fold CV AUROC (95% CI)" if (idx == 0 and r_i == 0 and c_i == 0) else None,
            )
            # Overlay all 5 individual random seeds as small jittered dots!
            if rep == "random_32k_topk32_5seed_mean" and not rsub.empty:
                ax.scatter(
                    rsub["seq_oof_auroc"],
                    np.full(len(rsub), idx - 0.14) + np.linspace(-0.04, 0.04, len(rsub)),
                    s=16,
                    color="#1F2933",
                    alpha=0.75,
                    zorder=6,
                    label="Individual Random 32K Seeds (n=5)" if (r_i == 0 and c_i == 0) else None,
                )

            # Label with Seq AUROC / Seq AUPRC
            s_prc = float(row["seq_oof_auprc"])
            x_txt = max(s_auc + s_hi, cw_auc + cw_hi) + 0.003
            ax.text(
                min(x_txt, 1.003),
                idx,
                f"{s_auc:.3f} (CW {cw_auc:.3f}) | PRC {s_prc:.3f}",
                va="center",
                ha="left",
                fontsize=7.3,
                color="#1F2933",
            )

        ax.set_yticks(y_pos)
        if c_i == 0:
            ax.set_yticklabels([REP_LABELS[r] for r in rep_order], fontsize=8.3)
        if r_i == 0 and c_i == 0:
            ax.invert_yaxis()
        noskill_s = float(sub["seq_noskill_auprc"].iloc[0])
        noskill_c = float(sub["cw_noskill_auprc"].iloc[0])
        ax.set_title(f"{title}\nNo-skill AUPRC: seq={noskill_s:.3f}, cluster={noskill_c:.3f}", fontsize=9.1, loc="left")
        ax.set_xlabel("5-Fold Cluster-CV OOF AUROC (95% Conditional Cluster Bootstrap CI)")
        lo_x = min(0.87, float(sub["seq_oof_auroc_ci_low"].min()) - 0.02)
        ax.set_xlim(max(0.45, lo_x), 1.088)
        ax.set_xticks([0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
        ax.grid(axis="x", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.955), ncol=3, frameon=True, framealpha=0.95, fontsize=8.0)
    fig.subplots_adjust(top=0.87, wspace=0.14, hspace=0.36)
    fig.suptitle(
        "Equalized Single-Direction Baselines: Original vs Curation-Matched Cohorts (Max & Mean Pooling)",
        fontsize=11.4,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.01,
        -0.015,
        "*Segregated non-equivalent reference: s1a70_train PCA was fit on a corpus containing S1A proteases; all other learned methods (Trial 140 SAE & Corpus-Matched PCA) saw 0 S1A training sequences.",
        fontsize=7.8,
        color="#555555",
    )
    return _save_png(fig, fig_dir / "02_equalized_baselines_original_vs_curation_matched.png")


def make_figure_3_hard_negatives(
    hn_df: pd.DataFrame, rand_df: pd.DataFrame, fig_dir: Path
) -> Path:
    """Figure 3: Hard-negative S1A vs S8 subtilisin convergent-triad comparison (AUROC & AUPRC)."""
    rep_order = [
        "trial_140_sae",
        "random_32k_topk32_5seed_mean",
        "native_progen3_384",
        "pca_384_corpus_matched",
        "pca_32_corpus_matched",
        "pca_384_s1a70_train_non_equiv",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.3), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    for ax_i, (pooling, ptitle) in enumerate(
        [("max", "A. Hard-Negative S1A vs S8 Subtilisin — Max Pooling"), ("mean", "B. Hard-Negative S1A vs S8 Subtilisin — Mean Pooling")]
    ):
        ax = axes[ax_i]
        sub = hn_df[hn_df["pooling"] == pooling].set_index("representation")
        rsub = rand_df[(rand_df["cohort"] == "hard_negative_s8") & (rand_df["pooling"] == pooling)]
        t140_auc = float(sub.loc["trial_140_sae", "seq_oof_auroc"])
        t140_cw = float(sub.loc["trial_140_sae", "cw_oof_auroc"])
        noskill_s = float(sub["seq_noskill_auprc"].iloc[0])
        noskill_c = float(sub["cw_noskill_auprc"].iloc[0])
        ax.axvline(t140_auc, color="#003087", ls="--", lw=0.9, alpha=0.65, label="Trial 140 Seq AUROC" if ax_i == 0 else None)
        ax.axvline(t140_cw, color="#003087", ls=":", lw=0.9, alpha=0.5, label="Trial 140 CW AUROC" if ax_i == 0 else None)

        y_pos = np.arange(len(rep_order))
        for idx, rep in enumerate(rep_order):
            if rep not in sub.index:
                continue
            row = sub.loc[rep]
            col = REP_COLORS[rep]
            s_auc = float(row["seq_oof_auroc"])
            s_lo = max(0.0, s_auc - float(row["seq_oof_auroc_ci_low"]))
            s_hi = max(0.0, float(row["seq_oof_auroc_ci_high"]) - s_auc)
            cw_auc = float(row["cw_oof_auroc"])
            cw_lo = max(0.0, cw_auc - float(row["cw_oof_auroc_ci_low"]))
            cw_hi = max(0.0, float(row["cw_oof_auroc_ci_high"]) - cw_auc)
            s_prc = float(row["seq_oof_auprc"])
            cw_prc = float(row["cw_oof_auprc"])

            ax.errorbar(
                s_auc, idx - 0.14, xerr=[[s_lo], [s_hi]], fmt="o", color=col, ecolor=col,
                markersize=6.0, capsize=2.5, lw=1.3,
                label="Seq-Weighted AUROC (95% CI)" if (ax_i == 0 and idx == 0) else None,
            )
            ax.errorbar(
                cw_auc, idx + 0.14, xerr=[[cw_lo], [cw_hi]], fmt="s", mfc="white", mec=col, ecolor=col,
                markersize=5.4, capsize=2.5, lw=1.1, alpha=0.9,
                label="Cluster-Weighted AUROC (95% CI)" if (ax_i == 0 and idx == 0) else None,
            )
            if rep == "random_32k_topk32_5seed_mean" and not rsub.empty:
                ax.scatter(
                    rsub["seq_oof_auroc"],
                    np.full(len(rsub), idx - 0.14) + np.linspace(-0.04, 0.04, len(rsub)),
                    s=16, color="#1F2933", alpha=0.75, zorder=6,
                    label="Individual Random 32K Seeds (n=5)" if ax_i == 0 else None,
                )
            ax.text(
                1.003,
                idx,
                f"ROC {s_auc:.3f} (CW {cw_auc:.3f}) | CW-PRC {cw_prc:.3f}",
                va="center",
                ha="left",
                fontsize=7.3,
                color="#1F2933",
            )

        ax.set_yticks(y_pos)
        if ax_i == 0:
            ax.set_yticklabels([REP_LABELS[r] for r in rep_order], fontsize=8.3)
            ax.invert_yaxis()
        n_s = int(sub["n_sequences"].iloc[0])
        n_c = int(sub["n_clusters"].iloc[0])
        ax.set_title(f"{ptitle}\nN={n_s:,} seqs, G={n_c:,} clu | No-skill AUPRC: seq={noskill_s:.3f}, clu={noskill_c:.3f}", fontsize=8.9, loc="left")
        ax.set_xlabel("5-Fold Cluster-CV OOF AUROC (95% Conditional Cluster Bootstrap CI)")
        lo_x = min(0.94, float(sub["cw_oof_auroc_ci_low"].min()) - 0.008)
        ax.set_xlim(max(0.88, lo_x), 1.072)
        ax.set_xticks([0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00])
        ax.grid(axis="x", alpha=0.25, ls=":")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.945), ncol=5, frameon=True, framealpha=0.95, fontsize=7.6)
    fig.subplots_adjust(top=0.81, wspace=0.12)
    fig.suptitle(
        "Convergent-Triad Hard-Negative Comparison: S1A Serine Proteases vs S8 Subtilisins (IPR000209)",
        fontsize=11.2,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.01,
        -0.02,
        "*Segregated non-equivalent reference: s1a70_train PCA was fit on a corpus containing S1A proteases; all other learned methods saw 0 S1A training sequences. Seq-weighted AUPRC ranges 0.987–0.999 across methods.",
        fontsize=7.7,
        color="#555555",
    )
    return _save_png(fig, fig_dir / "03_hard_negative_s8_subtilisin_comparison.png")


def generate_stage1_figures(
    summary_dir: Path = Path("results/summaries/trial_140_incremental_value"),
    fig_dir: Path = Path("figures/trial_140_incremental_value"),
) -> dict[str, Any]:
    _configure_style()
    comp_df = pd.read_csv(summary_dir / "population_composition.csv")
    ess_df = pd.read_csv(summary_dir / "effective_sample_size.csv")
    cm_df = pd.read_csv(summary_dir / "curation_matched_baselines.csv")
    hn_df = pd.read_csv(summary_dir / "hard_negative_baselines.csv")
    rand_df = pd.read_csv(summary_dir / "multi_seed_random_variance.csv")

    p1 = make_figure_1_cohort_ascertainment(comp_df, ess_df, fig_dir)
    p2 = make_figure_2_equalized_baselines(cm_df, rand_df, fig_dir)
    p3 = make_figure_3_hard_negatives(hn_df, rand_df, fig_dir)
    return {"figures": [str(p1), str(p2), str(p3)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/trial_140_incremental_value"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/trial_140_incremental_value"))
    args = p.parse_args()
    out = generate_stage1_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
