"""Publication-quality PNG-only (300 DPI) figures for Milestone 2B 3-seed replication & correspondence.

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


CONCEPT_LABELS = {
    "act_site_his_exact_1aa": "1-AA Catalytic His\n(Task CV Match)",
    "act_site_ser_exact_1aa": "1-AA Catalytic Ser\n(Task CV Match)",
    "s1_pocket_tryp_chym_k1_task": "Tryp/Chym Top-1\n(Task CV Match)",
    "s1_pocket_val213_entry_p14": "Val213 Entry (+14)\n(Geom Match)",
    "s1_pocket_wall_pgvy_p31": "PGVY Wall (+31)\n(Geom Match)",
    "s1_pocket_tryp_chym_z28468": "Chymo z[28468]\n(Geom Match)",
    "s1_pocket_s189_flank_m8": "Ser189 Flank (-8)\n(Geom Match)",
}


def make_figure_3_three_seed_stability(
    fid_df: pd.DataFrame,
    interp_df: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    """Figure 3: 3-seed fidelity & interpretability stability vs Trial 140 / Stage 2 / Random 32K."""
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2))
    fig.subplots_adjust(wspace=0.24, hspace=0.46, top=0.88, bottom=0.10)

    seeds = ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
    seed_lbls = ["Seed 42", "Seed 137", "Seed 256"]
    seed_cols = ["#003087", "#009E73", "#56B4E9"]

    # Panel A: Benign & S1A full_sequence_patch Relative ΔNLL (%) across 3 seeds vs Trial 140
    ax = axes[0, 0]
    sub_b = fid_df[(fid_df["cohort"] == "benign_val_256") & (fid_df["patch_mode"] == "full_sequence_patch")].set_index("model")
    sub_s = fid_df[(fid_df["cohort"] == "s1a_val_256") & (fid_df["patch_mode"] == "full_sequence_patch")].set_index("model")
    models_a = ["trial_140_ood_benign"] + seeds + ["m2a_s1a10_3seed_mean"]
    lbls_a = ["Frozen\nTrial 140", "10% S1A\nSeed 42", "10% S1A\nSeed 137", "10% S1A\nSeed 256", "10% S1A\n3-Seed Mean"]
    x = np.arange(len(models_a))
    w = 0.36
    vb = [float(sub_b.loc[m, "relative_delta_nll_pct_mean"]) for m in models_a]
    vs = [float(sub_s.loc[m, "relative_delta_nll_pct_mean"]) for m in models_a]
    sb_sd = float(sub_b.loc["m2a_s1a10_3seed_sd", "relative_delta_nll_pct_mean"])
    ss_sd = float(sub_s.loc["m2a_s1a10_3seed_sd", "relative_delta_nll_pct_mean"])
    eb = [0.0, 0.0, 0.0, 0.0, sb_sd]
    es = [0.0, 0.0, 0.0, 0.0, ss_sd]

    b1 = ax.bar(x - w / 2, vb, width=w, color="#003087", yerr=eb, capsize=3, label="Benign Val 256 (Full [0..L+3])")
    b2 = ax.bar(x + w / 2, vs, width=w, color="#E69F00", yerr=es, capsize=3, label="S1A Val 256 (Full [0..L+3])")
    ax.axhline(5.0, color="#B91C1C", ls="--", lw=0.95, alpha=0.8, label="Benign <5% Ref.")
    ax.axhline(0.0, color="#64748B", lw=0.7)
    for bars, vals, errs in [(b1, vb, eb), (b2, vs, es)]:
        for bar, v, e in zip(bars, vals, errs):
            yt = (v + e + 0.45) if v >= 0 else (v - e - 0.35)
            ax.text(bar.get_x() + bar.get_width() / 2, yt, f"{v:.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_a, fontsize=7.3)
    ax.set_ylabel("Full-Sequence [0..L+3] Rel. ΔNLL (%)")
    ax.set_title(
        f"A. 3-Seed Paired Behavioral Fidelity (Full [0..L+3])\nBenign: {vb[-1]:.2f}% ± {sb_sd:.2f} pp | S1A: {vs[-1]:.2f}% ± {ss_sd:.2f} pp",
        fontsize=8.6, loc="left",
    )
    ax.set_ylim(-2.2, max(max(vb), max(vs)) * 1.20)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: 3-Seed Exact 1-AA Catalytic His & Ser CW-AUPRC vs Baselines
    ax = axes[0, 1]
    models_b = ["trial_140_ood_benign", "random_32k_s1a10_norm_5seed", "id_mixed_s1a70_l6_32k_k32"] + seeds + ["m2a_s1a10_3seed_mean"]
    lbls_b = ["Frozen\nTrial 140", "Random 32K\n(10% norm)", "Stage 2 ID\n(35%)", "Seed 42", "Seed 137", "Seed 256", "3-Seed\nMean±SD"]
    sub_h = interp_df[(interp_df["benchmark"] == "localization_1aa") & (interp_df["task"] == "act_site_his_exact")].set_index("model")
    sub_se = interp_df[(interp_df["benchmark"] == "localization_1aa") & (interp_df["task"] == "act_site_ser_exact")].set_index("model")
    xb = np.arange(len(models_b))
    vh = [float(sub_h.loc[m, "primary_value"]) for m in models_b]
    vse = [float(sub_se.loc[m, "primary_value"]) for m in models_b]
    sd_h = float(sub_h.loc["m2a_s1a10_3seed_sd", "primary_value"])
    sd_se = float(sub_se.loc["m2a_s1a10_3seed_sd", "primary_value"])
    eh = [0.0] * (len(models_b) - 1) + [sd_h]
    ese = [0.0] * (len(models_b) - 1) + [sd_se]

    b1 = ax.bar(xb - w / 2, vh, width=w, color="#003087", yerr=eh, capsize=2.5, label="1-AA Catalytic His (Gate ≥0.90)")
    b2 = ax.bar(xb + w / 2, vse, width=w, color="#009E73", yerr=ese, capsize=2.5, label="1-AA Catalytic Ser (Gate ≥0.80)")
    ax.axhline(0.993, color="#1F2933", ls="--", lw=0.9, label="L6 384-D Probe Ceiling (0.993)")
    for bars, vals, errs in [(b1, vh, eh), (b2, vse, ese)]:
        for bar, v, e in zip(bars, vals, errs):
            cx = bar.get_x() + bar.get_width() / 2
            if v >= 0.90:
                ax.text(
                    cx, v - 0.035, f"{v:.3f}",
                    ha="center", va="top", fontsize=6.3, fontweight="bold",
                    color="white", rotation=90,
                )
            else:
                ax.text(
                    cx, v + e + 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                    color="#0F172A",
                )
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=6.8)
    ax.set_ylabel("5-Fold Cluster-CV Token CW-AUPRC")
    ax.set_title(
        f"B. 3-Seed Exact 1-AA Catalytic Localization\nHis: {vh[-1]:.3f} ± {sd_h:.3f} | Ser: {vse[-1]:.3f} ± {sd_se:.3f}",
        fontsize=8.6, loc="left",
    )
    ax.set_ylim(0.0, 1.13)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel C: 3-Seed Within-S1A Trypsin vs Chymotrypsin k=8 Circuit (Max & Mean)
    ax = axes[1, 0]
    models_c = ["trial_140_ood_benign", "id_mixed_s1a70_l6_32k_k32"] + seeds + ["m2a_s1a10_3seed_mean"]
    lbls_c = ["Frozen\nTrial 140", "Stage 2 ID\n(35%)", "Seed 42", "Seed 137", "Seed 256", "3-Seed\nMean±SD"]
    sub_tc_mx = interp_df[(interp_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (interp_df["pooling_or_regime"] == "max_k8")].set_index("model")
    sub_tc_mn = interp_df[(interp_df["task"] == "within_s1a_ec_trypsin_vs_chymotrypsin") & (interp_df["pooling_or_regime"] == "mean_k8")].set_index("model")
    xc = np.arange(len(models_c))
    vmx = [float(sub_tc_mx.loc[m, "primary_value"]) for m in models_c]
    vmn = [float(sub_tc_mn.loc[m, "primary_value"]) for m in models_c]
    sd_mx = float(sub_tc_mx.loc["m2a_s1a10_3seed_sd", "primary_value"])
    sd_mn = float(sub_tc_mn.loc["m2a_s1a10_3seed_sd", "primary_value"])
    emx = [0.0] * (len(models_c) - 1) + [sd_mx]
    emn = [0.0] * (len(models_c) - 1) + [sd_mn]

    b1 = ax.bar(xc - w / 2, vmx, width=w, color="#003087", yerr=emx, capsize=2.5, label="k=8 Circuit (Max Pool)")
    b2 = ax.bar(xc + w / 2, vmn, width=w, color="#E69F00", yerr=emn, capsize=2.5, label="k=8 Circuit (Mean Pool)")
    ax.axhline(0.78, color="#B91C1C", ls="--", lw=0.95, label="Gate ≥0.78 CW-AUROC")
    ax.axhline(0.7685, color="#475569", ls=":", lw=0.95, label="L6 Linear Probe (0.769)")
    for bars, vals, errs in [(b1, vmx, emx), (b2, vmn, emn)]:
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls_c, fontsize=7.2)
    ax.set_ylabel("5-Fold Cluster-CV CW-AUROC")
    ax.set_title(
        f"C. 3-Seed S1-Pocket Tryp/Chym Circuit (k=8)\nMean-Pool: {vmn[-1]:.3f} ± {sd_mn:.3f} | Max-Pool: {vmx[-1]:.3f} ± {sd_mx:.3f}",
        fontsize=8.6, loc="left",
    )
    ax.set_ylim(0.50, 0.96)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel D: 3-Seed <1% BG Natural z>0 Sparse Specificity (curation_matched & hard_negative_s8)
    ax = axes[1, 1]
    sub_cm = interp_df[(interp_df["benchmark"] == "sparse_specificity_lt1pct") & (interp_df["task"] == "curation_matched")].set_index("model")
    sub_s8 = interp_df[(interp_df["benchmark"] == "sparse_specificity_lt1pct") & (interp_df["task"] == "hard_negative_s8")].set_index("model")
    vcm = [float(sub_cm.loc[m, "primary_value"]) for m in models_c]
    vs8 = [float(sub_s8.loc[m, "primary_value"]) for m in models_c]
    sd_cm = float(sub_cm.loc["m2a_s1a10_3seed_sd", "primary_value"])
    sd_s8 = float(sub_s8.loc["m2a_s1a10_3seed_sd", "primary_value"])
    ecm = [0.0] * (len(models_c) - 1) + [sd_cm]
    es8 = [0.0] * (len(models_c) - 1) + [sd_s8]

    b1 = ax.bar(xc - w / 2, vcm, width=w, color="#003087", yerr=ecm, capsize=2.5, label="Curation-Matched (<1% BG, z > 0)")
    b2 = ax.bar(xc + w / 2, vs8, width=w, color="#009E73", yerr=es8, capsize=2.5, label="Hard-Negative S8 (<1% BG, z > 0)")
    for bars, vals, errs in [(b1, vcm, ecm), (b2, vs8, es8)]:
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls_c, fontsize=7.2)
    ax.set_ylabel("5-Fold Cluster-CV Natural z>0 CW-F1")
    ax.set_title(
        f"D. 3-Seed Threshold-Free (<1% BG) Sparse Specificity\nCM: {vcm[-1]:.3f} ± {sd_cm:.3f} | S8: {vs8[-1]:.3f} ± {sd_s8:.3f}",
        fontsize=8.6, loc="left",
    )
    ax.set_ylim(0.0, 1.13)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.suptitle(
        "Milestone 2B: 3-Seed Replication (Seeds 42, 137, 256) of m2a_s1a10_fullseq_auxk — Fidelity & Interpretability Stability",
        fontsize=10.6, fontweight="bold", y=0.985,
    )
    return _save_png(fig, fig_dir / "03_m2b_3seed_stability_fidelity_and_interpretability.png")


def make_figure_4_cross_seed_correspondence(
    corr_df: pd.DataFrame,
    manifest: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 4: Pairwise cross-seed geometric cosine, activation Spearman rho, and exact peak-residue agreement."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6))
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.14)

    concepts = [c for c in CONCEPT_LABELS if c in set(corr_df["concept"])]
    pairs = ["42-137", "42-256", "137-256"]
    ylbls = [CONCEPT_LABELS[c] for c in concepts]

    panels = [
        (0, "decoder_cosine", "A. Geometric Decoder Cosine\n(Random-Pair 99th %ile Null ≈ 0.14)", "Cosine Similarity", 0.0, 1.0),
        (1, "act_clu_spearman_rho", "B. Functional Activation Correlation\n(Cluster-Averaged S1A Spearman ρ)", "Spearman ρ", 0.0, 1.0),
        (2, "peak_exact_match_rate", "C. Exact Residue Peak-Position Agreement\n(Share of Co-Firing S1A Seqs at Same AA)", "Exact Peak Match", 0.0, 1.0),
    ]

    for ax_i, col, title, cbar_lbl, vmin, vmax in panels:
        ax = axes[ax_i]
        mat = np.full((len(concepts), len(pairs)), np.nan, dtype=np.float64)
        for r_i, c in enumerate(concepts):
            for c_i, p in enumerate(pairs):
                sub = corr_df[(corr_df["concept"] == c) & (corr_df["seed_pair"] == p)]
                if not sub.empty:
                    mat[r_i, c_i] = float(sub[col].iloc[0])

        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        for r_i in range(len(concepts)):
            for c_i in range(len(pairs)):
                v = mat[r_i, c_i]
                txt = "N/A" if not np.isfinite(v) else f"{v:.2f}"
                tcol = "white" if (np.isfinite(v) and v >= 0.58) else "#0F172A"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.4, fontweight="bold", color=tcol)

        ax.set_xticks(np.arange(len(pairs)))
        ax.set_xticklabels([f"Seeds\n{p}" for p in pairs], fontsize=8.2)
        ax.set_yticks(np.arange(len(concepts)))
        ax.set_yticklabels(ylbls if ax_i == 0 else ["" for _ in concepts], fontsize=7.6)
        ax.set_title(title, fontsize=8.8, loc="left")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.2)
        cbar.set_label(cbar_lbl, fontsize=7.5)

    dw = manifest.get("dictionary_wide_512_geom_correspondence", {})
    dw_note = " | ".join(f"{k}: mean max cos={v['mean_max_cos']:.3f} (null p99={v['null_cos_p99']:.3f})" for k, v in dw.items())
    fig.suptitle(
        "Milestone 2B: Cross-Seed Geometric, Functional & Residue-Localization Correspondence (Seeds 42, 137, 256)\n"
        f"Dictionary-Wide 512-Latent Baseline — {dw_note}",
        fontsize=9.8, fontweight="bold", y=0.97,
    )
    return _save_png(fig, fig_dir / "04_m2b_cross_seed_mechanistic_correspondence.png")


def generate_milestone2b_figures(
    summary_dir: Path = Path("results/summaries/path_b_production_retraining"),
    fig_dir: Path = Path("figures/path_b_production_retraining"),
) -> dict[str, Any]:
    _configure_style()
    fid_df = pd.read_csv(summary_dir / "m2b_3seed_fidelity_summary.csv")
    interp_df = pd.read_csv(summary_dir / "m2b_3seed_interpretability_summary.csv")
    corr_df = pd.read_csv(summary_dir / "m2b_cross_seed_correspondence.csv")
    manifest = json.loads((summary_dir / "experiment_manifest_m2b.json").read_text())
    p3 = make_figure_3_three_seed_stability(fid_df, interp_df, fig_dir)
    p4 = make_figure_4_cross_seed_correspondence(corr_df, manifest, fig_dir)
    return {"figures": [str(p3), str(p4)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_production_retraining"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/path_b_production_retraining"))
    args = p.parse_args()
    out = generate_milestone2b_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
