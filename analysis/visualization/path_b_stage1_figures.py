"""Publication-quality PNG-only (300 DPI) figures for Path B Stage 1 multi-layer probing.

Reads directly from compact canonical summaries in
results/summaries/path_b_id_protease_sae/ and exports PNG only under
figures/path_b_id_protease_sae/ per AGENTS.md.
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


def make_figure_1_s1_pocket_and_fold_emergence(scan_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Figure 1: Layer-by-layer emergence of S1-pocket specificity and S1A-vs-S8/BG fold separation."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.8), sharex=True)
    fig.subplots_adjust(wspace=0.22, hspace=0.30)

    panels = [
        (0, 0, "within_s1a_ec_trypsin_vs_chymotrypsin", "A. S1-Pocket: EC 3.4.21.4 Trypsin vs EC 3.4.21.1 Chymotrypsin"),
        (0, 1, "within_s1a_ec_basic_vs_hydrophobic_s1", "B. S1-Pocket: Basic (3.4.21.4/35) vs Hydrophobic (3.4.21.1/36)"),
        (1, 0, "hard_negative_s8", "C. Convergent-Triad Fold: S1A vs S8 Subtilisins (IPR000209)"),
        (1, 1, "curation_matched", "D. Family Detection: S1A vs Curation-Matched Background"),
    ]

    series_specs = [
        ("l2_linear_probe", "mean", "#003087", "-", "o", "L2 Linear Probe — Mean Pool"),
        ("l2_linear_probe", "max", "#009E73", "-", "s", "L2 Linear Probe — Max Pool"),
        ("single_native_neuron", "mean", "#E69F00", "--", "^", "Best Single Neuron — Mean Pool"),
        ("single_native_neuron", "max", "#D55E00", ":", "D", "Best Single Neuron — Max Pool"),
    ]

    layers = sorted(scan_df["layer_index"].unique())

    for r_i, c_i, task, title in panels:
        ax = axes[r_i, c_i]
        tsub = scan_df[scan_df["task"] == task]
        ax.axvline(6, color="#64748B", ls="--", lw=1.0, alpha=0.75, label="Existing Memmap & Trial 140 (Layer 6)" if (r_i == 0 and c_i == 0) else None)

        for method, pool, col, ls, mk, lbl in series_specs:
            sub = tsub[(tsub["method"] == method) & (tsub["pooling"] == pool)].sort_values("layer_index")
            if sub.empty:
                continue
            x = sub["layer_index"].to_numpy()
            y = sub["cw_oof_auroc"].to_numpy()
            lo = sub["cw_oof_auroc_ci_low"].to_numpy()
            hi = sub["cw_oof_auroc_ci_high"].to_numpy()
            ax.plot(x, y, color=col, ls=ls, marker=mk, ms=5.0, lw=1.7, label=lbl if (r_i == 0 and c_i == 0) else None)
            if method == "l2_linear_probe" and pool == "mean":
                ax.fill_between(x, lo, hi, color=col, alpha=0.12)
                p_idx = int(np.argmax(y))
                if y[p_idx] < 0.94:
                    txt_xy = (max(0.6, x[p_idx] - 2.4), min(0.99, y[p_idx] + 0.045))
                else:
                    txt_xy = (max(0.6, x[p_idx] - 2.3), y[p_idx] - 0.145)
                ax.annotate(
                    f"Mean peak L{int(x[p_idx])}: {y[p_idx]:.3f}",
                    xy=(x[p_idx], y[p_idx]),
                    xytext=txt_xy,
                    fontsize=7.3, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
                )
            elif method == "l2_linear_probe" and pool == "max" and task.startswith("within_s1a"):
                p_idx = int(np.argmax(y))
                ax.annotate(
                    f"Max peak L{int(x[p_idx])}: {y[p_idx]:.3f}",
                    xy=(x[p_idx], y[p_idx]),
                    xytext=(min(9.6, max(5.2, x[p_idx] - 1.5)), min(0.99, y[p_idx] + 0.085)),
                    fontsize=7.1, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.85),
                )

        n_s = int(tsub["n_sequences"].iloc[0])
        n_c = int(tsub["n_clusters"].iloc[0])
        ns_cw = float(tsub["cw_noskill_auprc"].iloc[0])
        ax.set_title(f"{title}\nN={n_s:,} seqs, G={n_c:,} clu (No-skill CW-AUPRC={ns_cw:.3f})", fontsize=8.9, loc="left")
        ax.set_ylabel("5-Fold Cluster-CV Cluster-Weighted AUROC")
        ax.set_xticks(layers)
        ax.set_xticklabels(["L0\n(Emb)" if l == 0 else f"L{l}" for l in layers], fontsize=7.9)
        ax.set_ylim(0.45, 1.03)
        ax.axhline(0.50, color="#94A3B8", ls=":", lw=0.8)
        if r_i == 1:
            ax.set_xlabel("ProGen-3 112M Hidden-State Tuple Index (Layer Depth)")
        ax.grid(alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.955), ncol=5, frameon=True, framealpha=0.95, fontsize=7.6)
    fig.subplots_adjust(top=0.87)
    fig.suptitle(
        "Path B Stage 1: Multi-Layer ProGen-3 112M Emergence of S1-Pocket Specificity and Protease Fold Separation",
        fontsize=11.3, fontweight="bold", y=0.995,
    )
    return _save_png(fig, fig_dir / "01_multilayer_s1_pocket_and_fold_emergence.png")


def make_figure_2_catalytic_localization_and_gap(scan_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Figure 2: Layer-by-layer 1-AA catalytic His/Ser localization & linear-probe vs single-neuron gap."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), sharex=True)
    fig.subplots_adjust(wspace=0.22, top=0.83)
    layers = sorted(scan_df["layer_index"].unique())

    # Panel A: 1-AA Catalytic His & Ser Token-Level CW-AUPRC across all layers
    ax = axes[0]
    ax.axvline(6, color="#64748B", ls="--", lw=1.0, alpha=0.75, label="Existing Memmap & Trial 140 (L6)")
    loc_specs = [
        ("act_site_his_exact", "l2_linear_probe", "#003087", "-", "o", "His (1-AA) — L2 Probe"),
        ("act_site_his_exact", "single_native_neuron", "#56B4E9", "--", "^", "His (1-AA) — Best Single Neuron"),
        ("act_site_ser_exact", "l2_linear_probe", "#D55E00", "-", "s", "Ser (1-AA) — L2 Probe"),
        ("act_site_ser_exact", "single_native_neuron", "#E69F00", "--", "D", "Ser (1-AA) — Best Single Neuron"),
    ]
    for task, method, col, ls, mk, lbl in loc_specs:
        sub = scan_df[(scan_df["task"] == task) & (scan_df["method"] == method)].sort_values("layer_index")
        if sub.empty:
            continue
        x = sub["layer_index"].to_numpy()
        y = sub["cw_oof_auprc"].to_numpy()
        lo = sub["cw_oof_auprc_ci_low"].to_numpy()
        hi = sub["cw_oof_auprc_ci_high"].to_numpy()
        ax.plot(x, y, color=col, ls=ls, marker=mk, ms=5.2, lw=1.7, label=lbl)
        if method == "l2_linear_probe":
            ax.fill_between(x, lo, hi, color=col, alpha=0.11)
            p_idx = int(np.argmax(y))
            tag = "His" if "his" in task else "Ser"
            ax.annotate(
                f"{tag} peak L{int(x[p_idx])}: {y[p_idx]:.3f}",
                xy=(x[p_idx], y[p_idx]),
                xytext=(x[p_idx], 1.045),
                ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=0.85),
            )

    ax.set_title("A. Exact 1-AA Catalytic Active-Site Localization Across Layers\nNo-skill CW-AUPRC = 0.0038 (UniProtKB ACT_SITE)", fontsize=9.0, loc="left")
    ax.set_xlabel("ProGen-3 112M Hidden-State Tuple Index (Layer Depth)")
    ax.set_ylabel("5-Fold Cluster-CV Token-Level CW-AUPRC")
    ax.set_xticks(layers)
    ax.set_xticklabels(["L0\n(Emb)" if l == 0 else f"L{l}" for l in layers], fontsize=7.9)
    ax.set_ylim(0.0, 1.13)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=7.1, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Linear-Probe vs Best-Single-Neuron Gap (Superposition Headroom for SAE!) across layers
    ax = axes[1]
    ax.axvline(6, color="#64748B", ls="--", lw=1.0, alpha=0.75)
    gap_specs = [
        ("within_s1a_ec_trypsin_vs_chymotrypsin", "mean", "cw_delta_auroc_probe_minus_single", "cw_delta_auroc_ci_low", "cw_delta_auroc_ci_high", "#003087", "o", "Trypsin vs Chymotrypsin (ΔCW-AUROC, mean)"),
        ("within_s1a_ec_basic_vs_hydrophobic_s1", "mean", "cw_delta_auroc_probe_minus_single", "cw_delta_auroc_ci_low", "cw_delta_auroc_ci_high", "#009E73", "s", "Basic vs Hydrophobic S1 (ΔCW-AUROC, mean)"),
        ("act_site_his_exact", "token", "cw_delta_auprc_probe_minus_single", "cw_delta_auprc_ci_low", "cw_delta_auprc_ci_high", "#56B4E9", "^", "Catalytic His 1-AA (ΔCW-AUPRC)"),
        ("act_site_ser_exact", "token", "cw_delta_auprc_probe_minus_single", "cw_delta_auprc_ci_low", "cw_delta_auprc_ci_high", "#D55E00", "D", "Catalytic Ser 1-AA (ΔCW-AUPRC)"),
    ]
    for task, pool, col_d, col_lo, col_hi, col, mk, lbl in gap_specs:
        sub = scan_df[
            (scan_df["task"] == task) & (scan_df["pooling"] == pool) & (scan_df["method"] == "l2_linear_probe")
        ].sort_values("layer_index")
        if sub.empty:
            continue
        x = sub["layer_index"].to_numpy()
        y = sub[col_d].to_numpy()
        lo = sub[col_lo].to_numpy()
        hi = sub[col_hi].to_numpy()
        ax.plot(x, y, color=col, marker=mk, ms=5.2, lw=1.7, label=lbl)
        ax.fill_between(x, lo, hi, color=col, alpha=0.10)
    ax.axhline(0.0, color="#1F2933", ls=":", lw=0.9)
    ax.set_title("B. Distributed Representation Gap (Linear Probe − Best Single Neuron)\nPositive values + 95% cluster CI indicate superposed signal accessible to an SAE", fontsize=9.0, loc="left")
    ax.set_xlabel("ProGen-3 112M Hidden-State Tuple Index (Layer Depth)")
    ax.set_ylabel("Paired Δ (Multi-Feature Linear Probe − Best Single Neuron)")
    ax.set_xticks(layers)
    ax.set_xticklabels(["L0\n(Emb)" if l == 0 else f"L{l}" for l in layers], fontsize=7.9)
    ax.set_ylim(-0.05, 1.18)
    ax.legend(loc="upper center", ncol=2, fontsize=6.7, frameon=True, framealpha=0.95)
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle(
        "Path B Stage 1: Catalytic Active-Site Emergence and Polysemantic Headroom Across ProGen-3 Layers",
        fontsize=11.2, fontweight="bold", y=0.96,
    )
    return _save_png(fig, fig_dir / "02_catalytic_localization_and_superposition_gap.png")


def generate_path_b_stage1_figures(
    summary_dir: Path = Path("results/summaries/path_b_id_protease_sae"),
    fig_dir: Path = Path("figures/path_b_id_protease_sae"),
) -> dict[str, Any]:
    _configure_style()
    scan_df = pd.read_csv(summary_dir / "multilayer_probe_scan.csv")
    p1 = make_figure_1_s1_pocket_and_fold_emergence(scan_df, fig_dir)
    p2 = make_figure_2_catalytic_localization_and_gap(scan_df, fig_dir)
    return {"figures": [str(p1), str(p2)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/path_b_id_protease_sae"))
    args = p.parse_args()
    out = generate_path_b_stage1_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
