"""Publication-quality PNG-only (300 DPI) figures for Milestone 2A production retraining screen.

Reads directly from compact canonical summaries in
results/summaries/path_b_production_retraining/ and exports PNG only under
figures/path_b_production_retraining/.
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


MODEL_LABELS = {
    "trial_140_ood_benign": "Frozen OOD\nTrial 140",
    "id_mixed_s1a70_l6_32k_k32": "Stage 2 ID\n(35%, [2:-2])",
    "m2a_s1a05_fullseq_auxk": "M2A 5% S1A\n(Full+AuxK)",
    "m2a_s1a10_fullseq_auxk": "M2A 10% S1A\n(Full+AuxK)",
    "m2a_s1a05_fullseq_auxk_536m": "M2A 5% S1A\n(536M Ext)",
    "m2a_s1a10_fullseq_auxk_536m": "M2A 10% S1A\n(536M Ext)",
    "random_32k_benign_norm_5seed": "Random 32K\n(BG norm, 5s)",
}

MODEL_COLORS = {
    "trial_140_ood_benign": "#E69F00",
    "id_mixed_s1a70_l6_32k_k32": "#CC79A7",
    "m2a_s1a05_fullseq_auxk": "#003087",
    "m2a_s1a10_fullseq_auxk": "#009E73",
    "m2a_s1a05_fullseq_auxk_536m": "#1D4ED8",
    "m2a_s1a10_fullseq_auxk_536m": "#059669",
    "random_32k_benign_norm_5seed": "#56B4E9",
}


def _short_label(m: str) -> str:
    if m in MODEL_LABELS:
        return MODEL_LABELS[m]
    if m.startswith("random_32k_"):
        return "Random 32K\n(Mix norm, 5s)"
    return m


def _color_for(m: str) -> str:
    if m in MODEL_COLORS:
        return MODEL_COLORS[m]
    if m.startswith("random_32k_"):
        return "#64748B"
    return "#334155"


def make_figure_1_fidelity_and_special_tokens(fid_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Figure 1: Paired benign & S1A behavioral fidelity comparing full-seq [0..L+3] vs residue-only [2:-2]."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0))
    fig.subplots_adjust(wspace=0.23, hspace=0.45, top=0.86, bottom=0.10)

    preferred_order = [
        "trial_140_ood_benign",
        "id_mixed_s1a70_l6_32k_k32",
        "m2a_s1a05_fullseq_auxk",
        "m2a_s1a10_fullseq_auxk",
        "m2a_s1a05_fullseq_auxk_536m",
        "m2a_s1a10_fullseq_auxk_536m",
    ]
    models = [m for m in preferred_order if m in set(fid_df["model"])]
    x = np.arange(len(models))
    w = 0.36
    lbls = [_short_label(m) for m in models]

    panels = [
        (0, 0, "benign_val_256", "relative_delta_nll_pct_mean", "relative_delta_nll_pct_ci_low", "relative_delta_nll_pct_ci_high",
         "A. Canonical Benign Validation (N=256): Relative ΔNLL (%)\nTarget: <5.0% (Full-Sequence [0..L+3] Native Safety)", "Relative ΔNLL (%)", 5.0, "<5% Target"),
        (0, 1, "s1a_val_256", "relative_delta_nll_pct_mean", "relative_delta_nll_pct_ci_low", "relative_delta_nll_pct_ci_high",
         "B. Held-Out S1A Protease Validation (N=256): Relative ΔNLL (%)\nTarget: <2.0% (Full-Sequence [0..L+3] Native Safety)", "Relative ΔNLL (%)", 2.0, "<2% Target"),
        (1, 0, "benign_val_256", "kl_mean", "kl_ci_low", "kl_ci_high",
         "C. Canonical Benign Validation (N=256): Predictive KL (nats/res)\nReference: Frozen Trial 140 KL = 0.1335", "KL Divergence (nats/res)", 0.1335, "Trial 140: 0.1335"),
        (1, 1, "s1a_val_256", "kl_mean", "kl_ci_low", "kl_ci_high",
         "D. Held-Out S1A Protease Validation (N=256): Predictive KL (nats/res)\nTarget: ≤0.050 nats/res", "KL Divergence (nats/res)", 0.050, "≤0.05 Target"),
    ]

    for r_i, c_i, cohort, mcol, lcol, hcol, title, ylab, thresh, tlbl in panels:
        ax = axes[r_i, c_i]
        sub_full = fid_df[(fid_df["cohort"] == cohort) & (fid_df["patch_mode"] == "full_sequence_patch")].set_index("model")
        sub_res = fid_df[(fid_df["cohort"] == cohort) & (fid_df["patch_mode"] == "residue_only_patch")].set_index("model")

        v_full = [float(sub_full.loc[m, mcol]) for m in models]
        lo_full = [max(0.0, float(sub_full.loc[m, mcol]) - float(sub_full.loc[m, lcol])) for m in models]
        hi_full = [max(0.0, float(sub_full.loc[m, hcol]) - float(sub_full.loc[m, mcol])) for m in models]

        v_res = [float(sub_res.loc[m, mcol]) for m in models]
        lo_res = [max(0.0, float(sub_res.loc[m, mcol]) - float(sub_res.loc[m, lcol])) for m in models]
        hi_res = [max(0.0, float(sub_res.loc[m, hcol]) - float(sub_res.loc[m, mcol])) for m in models]

        b1 = ax.bar(x - w / 2, v_full, width=w, color="#003087", yerr=[lo_full, hi_full], capsize=2.5,
                    error_kw=dict(lw=0.9, ecolor="#1F2933"), label="Full-Sequence Patch [0..L+3]" if (r_i == 0 and c_i == 0) else None)
        b2 = ax.bar(x + w / 2, v_res, width=w, color="#E69F00", yerr=[lo_res, hi_res], capsize=2.5,
                    error_kw=dict(lw=0.9, ecolor="#1F2933"), label="Residue-Only Patch [2:-2]" if (r_i == 0 and c_i == 0) else None)

        ax.axhline(thresh, color="#B91C1C", ls="--", lw=1.1, label="Exit Gate / Reference" if (r_i == 0 and c_i == 0) else None)
        ymax = max(max(v + h for v, h in zip(v_full + v_res, hi_full + hi_res)), thresh)
        min_v = min(v - l for v, l in zip(v_full + v_res, lo_full + lo_res))
        ymin = (min_v - 1.4) if ("pct" in mcol and min_v < 0.0) else 0.0
        fmt = "{:.2f}%" if "pct" in mcol else "{:.3f}"
        for bars, vals, his in [(b1, v_full, hi_full), (b2, v_res, hi_res)]:
            for bar, v, h in zip(bars, vals, his):
                y_txt = (v + h + 0.025 * max(ymax, 0.1)) if v >= 0 else (v - 0.03 * max(ymax, 1.0))
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_txt,
                    fmt.format(v),
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=6.7,
                    fontweight="bold",
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4),
                )

        ax.set_xlim(-0.55, len(models) - 0.05)
        ax.text(
            len(models) - 0.08,
            thresh,
            tlbl,
            ha="right",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#B91C1C",
            bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.6)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=8.8, loc="left")
        ax.set_ylim(ymin, ymax * 1.24)
        ax.axhline(0.0, color="#94A3B8", lw=0.7)
        ax.grid(axis="y", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.945), ncol=3, frameon=True, framealpha=0.95, fontsize=8.0)
    fig.suptitle(
        "Milestone 2A: Controlled Layer 6 Production Retraining — Paired Behavioral Fidelity & Special-Token Safety",
        fontsize=10.8, fontweight="bold", y=0.99,
    )
    return _save_png(fig, fig_dir / "01_m2a_fidelity_and_special_token_safety.png")


def make_figure_2_interpretability_and_utilization(
    fid_df: pd.DataFrame,
    interp_df: pd.DataFrame,
    manifest: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 2: 1-AA catalytic retention, k=8 S1-pocket circuit retention, <1% BG specificity, and utilization."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2))
    fig.subplots_adjust(wspace=0.24, hspace=0.46, top=0.87, bottom=0.10)

    cand_models = [
        m for m in [
            "trial_140_ood_benign",
            "id_mixed_s1a70_l6_32k_k32",
            "m2a_s1a05_fullseq_auxk",
            "m2a_s1a10_fullseq_auxk",
            "m2a_s1a05_fullseq_auxk_536m",
            "m2a_s1a10_fullseq_auxk_536m",
        ]
        if m in set(interp_df["model"])
    ]
    rand_models = [m for m in interp_df["model"].unique() if m.startswith("random_32k_")]
    loc_models = cand_models + rand_models

    # Panel A: Exact 1-AA Catalytic His & Ser CW-AUPRC
    ax = axes[0, 0]
    x = np.arange(len(loc_models))
    w = 0.36
    sub_his = interp_df[(interp_df["benchmark"] == "localization_1aa") & (interp_df["task"] == "act_site_his_exact")].set_index("model")
    sub_ser = interp_df[(interp_df["benchmark"] == "localization_1aa") & (interp_df["task"] == "act_site_ser_exact")].set_index("model")
    v_his = [float(sub_his.loc[m, "primary_value"]) for m in loc_models]
    v_ser = [float(sub_ser.loc[m, "primary_value"]) for m in loc_models]
    b1 = ax.bar(x - w / 2, v_his, width=w, color="#003087", label="1-AA Catalytic His (Gate ≥0.90)")
    b2 = ax.bar(x + w / 2, v_ser, width=w, color="#009E73", label="1-AA Catalytic Ser (Gate ≥0.80)")
    ax.axhline(0.90, color="#003087", ls="--", lw=0.9, alpha=0.7)
    ax.axhline(0.80, color="#009E73", ls=":", lw=1.0, alpha=0.8)
    for bars, vals in [(b1, v_his), (b2, v_ser)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(m) for m in loc_models], fontsize=6.8)
    ax.set_ylabel("5-Fold Cluster-CV Token CW-AUPRC")
    ax.set_title("A. Exact 1-AA Catalytic Active-Site Retention\n(vs OOD Trial 140, Stage 2 ID & Dual-Norm Random 32K)", fontsize=8.8, loc="left")
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Within-S1A k=8 Trypsin vs Chymotrypsin Circuit (max & mean pooling)
    ax = axes[0, 1]
    x2 = np.arange(len(cand_models))
    sub_tc_mx = interp_df[(interp_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (interp_df["pooling_or_regime"] == "max_k8")].set_index("model")
    sub_tc_mn = interp_df[(interp_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (interp_df["pooling_or_regime"] == "mean_k8")].set_index("model")
    v_mx = [float(sub_tc_mx.loc[m, "primary_value"]) for m in cand_models]
    v_mn = [float(sub_tc_mn.loc[m, "primary_value"]) for m in cand_models]
    b1 = ax.bar(x2 - w / 2, v_mx, width=w, color="#003087", label="k=8 Circuit (Max Pool)")
    b2 = ax.bar(x2 + w / 2, v_mn, width=w, color="#E69F00", label="k=8 Circuit (Mean Pool)")
    ax.axhline(0.78, color="#B91C1C", ls="--", lw=1.0, label="Exit Gate: ≥0.78 CW-AUROC")
    ax.axhline(0.7685, color="#475569", ls=":", lw=1.0, label="L6 384-D Linear Probe (0.769)")
    for bars, vals in [(b1, v_mx), (b2, v_mn)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([_short_label(m) for m in cand_models], fontsize=7.4)
    ax.set_ylabel("5-Fold Cluster-CV CW-AUROC")
    ax.set_title("B. Within-S1A Trypsin vs Chymotrypsin (k=8 Circuit)\n(N=1,088 seqs, G=207 clu, Kish G_eff=8.8)", fontsize=8.8, loc="left")
    ax.set_ylim(0.50, 0.96)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel C: <1% BG Natural z>0 Sparse Specificity (curation_matched & hard_negative_s8)
    ax = axes[1, 0]
    sub_cm = interp_df[(interp_df["benchmark"] == "sparse_specificity_lt1pct") & (interp_df["task"] == "curation_matched")].set_index("model")
    sub_s8 = interp_df[(interp_df["benchmark"] == "sparse_specificity_lt1pct") & (interp_df["task"] == "hard_negative_s8")].set_index("model")
    v_cm = [float(sub_cm.loc[m, "primary_value"]) for m in cand_models]
    v_s8 = [float(sub_s8.loc[m, "primary_value"]) for m in cand_models]
    b1 = ax.bar(x2 - w / 2, v_cm, width=w, color="#003087", label="Curation-Matched (<1% BG, z > 0)")
    b2 = ax.bar(x2 + w / 2, v_s8, width=w, color="#009E73", label="Hard-Negative S8 (<1% BG, z > 0)")
    for bars, vals in [(b1, v_cm), (b2, v_s8)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([_short_label(m) for m in cand_models], fontsize=7.4)
    ax.set_ylabel("5-Fold Cluster-CV Natural z>0 CW-F1")
    ax.set_title("C. Threshold-Free (<1% BG) Sparse Specificity\n(Natural Zero-Threshold Firing on Both Cohorts)", fontsize=8.8, loc="left")
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel D: Held-Out s1a70_test Dictionary Utilization & Dead-Latent Fraction (AuxK impact)
    ax = axes[1, 1]
    sub_fid = fid_df[(fid_df["cohort"] == "benign_val_256") & (fid_df["patch_mode"] == "full_sequence_patch")].set_index("model")
    u_test = [100.0 * float(sub_fid.loc[m, "test_s1a70_utilization"]) for m in cand_models]
    u_val = [100.0 * float(sub_fid.loc[m, "val_dictionary_utilization"]) for m in cand_models]
    b1 = ax.bar(x2 - w / 2, u_test, width=w, color="#003087", label="Full s1a70_test Utilization (2.10M res)")
    b2 = ax.bar(x2 + w / 2, u_val, width=w, color="#E69F00", label="benign_val_256 Utilization (67.8K res)")
    ax.axhline(90.0, color="#B91C1C", ls="--", lw=1.0, label="Exit Gate: ≥90% Held-Out Util.")
    for bars, vals in [(b1, u_test), (b2, u_val)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([_short_label(m) for m in cand_models], fontsize=7.4)
    ax.set_ylabel("Active Dictionary Slots (%)")
    ax.set_title("D. Held-Out Dictionary Utilization (AuxK Impact)\n(Higher = Fewer Dead Latents)", fontsize=8.8, loc="left")
    ax.set_ylim(0.0, 114.0)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.suptitle(
        "Milestone 2A: Mechanistic Interpretability Retention & AuxK Dictionary Utilization",
        fontsize=10.8, fontweight="bold", y=0.985,
    )
    return _save_png(fig, fig_dir / "02_m2a_interpretability_and_utilization_tradeoff.png")


def generate_milestone2a_figures(
    summary_dir: Path = Path("results/summaries/path_b_production_retraining"),
    fig_dir: Path = Path("figures/path_b_production_retraining"),
) -> dict[str, Any]:
    _configure_style()
    fid_df = pd.read_csv(summary_dir / "screen_fidelity_comparison.csv")
    interp_df = pd.read_csv(summary_dir / "screen_interpretability_comparison.csv")
    manifest = json.loads((summary_dir / "experiment_manifest_m2a.json").read_text())
    p1 = make_figure_1_fidelity_and_special_tokens(fid_df, fig_dir)
    p2 = make_figure_2_interpretability_and_utilization(fid_df, interp_df, manifest, fig_dir)
    return {"figures": [str(p1), str(p2)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_production_retraining"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/path_b_production_retraining"))
    args = p.parse_args()
    out = generate_milestone2a_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
