"""Publication-quality PNG-only (300 DPI) figures for Path B Stage 3 H2 benchmark.

Reads directly from compact canonical summaries in
results/summaries/path_b_id_protease_sae/ and exports PNG only under
figures/path_b_id_protease_sae/.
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


REP_STYLE = {
    "id_mixed_s1a70_l6_32k_k32": ("ID Mixed SAE (L6)", "#003087", "o", "-"),
    "trial_140_ood_benign": ("OOD Trial 140 (L6)", "#E69F00", "s", "-"),
    "random_32k_id_norm_5seed": ("Random 32K (ID norm, 5-seed)", "#009E73", "^", "--"),
    "random_32k_benign_norm_5seed": ("Random 32K (BG norm, 5-seed)", "#56B4E9", "v", ":"),
    "native_progen3_384": ("Native ProGen-3 (384)", "#D55E00", "D", "-."),
    "pca_384_s1a70_residues": ("Mixed PCA-384 (s1a70)", "#CC79A7", "P", "--"),
}

SHORT_BAR_LABELS = {
    "id_mixed_s1a70_l6_32k_k32": "ID Mixed\nSAE (L6)",
    "trial_140_ood_benign": "OOD Trial\n140 (L6)",
    "random_32k_id_norm_5seed": "Random 32K\n(ID norm, 5s)",
    "random_32k_benign_norm_5seed": "Random 32K\n(BG norm, 5s)",
    "pca_384_s1a70_residues": "Mixed PCA\n(s1a70)",
    "native_progen3_384": "Native\nProGen-3",
}


def make_figure_5_catalytic_localization(loc_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Figure 5: 1-AA catalytic His/Ser & PROSITE 6-AA/12-AA span localization."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.8))
    fig.subplots_adjust(wspace=0.22, hspace=0.38, top=0.88)

    targets = [
        (0, 0, "act_site_his_exact", "A. Exact 1-AA Catalytic His (UniProtKB ACT_SITE)\nN=2,498 seqs, G=543 clu (No-skill CW-AUPRC=0.0038)"),
        (0, 1, "act_site_ser_exact", "B. Exact 1-AA Catalytic Ser (UniProtKB ACT_SITE)\nN=2,438 seqs, G=520 clu (No-skill CW-AUPRC=0.0038)"),
        (1, 0, "ps00134_span", "C. PROSITE PS00134 His Motif (6-AA Span)\nN=3,059 seqs, G=686 clu (No-skill CW-AUPRC=0.0175)"),
        (1, 1, "ps00135_span", "D. PROSITE PS00135 Ser Motif (12-AA Span)\nN=3,059 seqs, G=686 clu (No-skill CW-AUPRC=0.0291)"),
    ]
    rep_order = [
        "id_mixed_s1a70_l6_32k_k32",
        "trial_140_ood_benign",
        "random_32k_id_norm_5seed",
        "random_32k_benign_norm_5seed",
        "pca_384_s1a70_residues",
        "native_progen3_384",
    ]

    for r_i, c_i, tname, title in targets:
        ax = axes[r_i, c_i]
        sub = loc_df[loc_df["target"] == tname].set_index("representation")
        x = np.arange(len(rep_order))
        vals = [float(sub.loc[r, "cw_oof_auprc"]) for r in rep_order]
        lo = [max(0.0, float(sub.loc[r, "cw_oof_auprc"]) - float(sub.loc[r, "cw_oof_auprc_ci_low"])) for r in rep_order]
        hi = [max(0.0, float(sub.loc[r, "cw_oof_auprc_ci_high"]) - float(sub.loc[r, "cw_oof_auprc"])) for r in rep_order]
        cols = [REP_STYLE[r][1] for r in rep_order]
        lbls = [SHORT_BAR_LABELS[r] for r in rep_order]

        bars = ax.bar(x, vals, width=0.60, color=cols, yerr=[lo, hi], capsize=3, error_kw=dict(lw=1.0, ecolor="#1F2933"))
        ceil_val = float(sub["l6_linear_probe_ceiling_cw_auprc"].iloc[0])
        if np.isfinite(ceil_val):
            ax.axhline(ceil_val, color="#1F2933", ls="--", lw=1.1, label="Layer 6 Linear-Probe Ceiling" if (r_i == 0 and c_i == 0) else None)
            ax.text(len(rep_order) - 0.55, ceil_val + 0.02, f"L6 Probe: {ceil_val:.3f}", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color="#1F2933")

        ymax = max(max(v + h for v, h in zip(vals, hi)), ceil_val if np.isfinite(ceil_val) else 0.0)
        for idx_b, bar in enumerate(bars):
            v = vals[idx_b]
            if np.isfinite(ceil_val) and (v + hi[idx_b] > ceil_val - 0.06):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v - lo[idx_b] - 0.045,
                    f"{v:.3f}",
                    ha="center",
                    va="top",
                    fontsize=7.4,
                    fontweight="bold",
                    color="white",
                )
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, v + hi[idx_b] + 0.018 * max(ymax, 0.2), f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.4)
        ax.set_ylabel("5-Fold Cluster-CV Token CW-AUPRC [95% CI]")
        ax.set_title(title, fontsize=8.8, loc="left")
        ax.set_ylim(0.0, min(1.13, ymax * 1.18))
        ax.grid(axis="y", alpha=0.25, ls=":")

    fig.suptitle(
        "Path B Stage 3 (H2): Exact 1-AA Catalytic Active-Site & PROSITE Motif Localization\n"
        "(In-Distribution Mixed SAE vs Frozen OOD Trial 140 & Dual-Normalization 5-Seed Random 32K)",
        fontsize=10.8, fontweight="bold", y=0.98,
    )
    return _save_png(fig, fig_dir / "05_stage3_catalytic_localization_id_vs_ood.png")


def make_figure_6_s1_pocket_and_specificity(
    s1_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    l6_ceilings: dict[str, float],
    fig_dir: Path,
) -> Path:
    """Figure 6: k-sparse S1-pocket circuit scaling & natural vs calibrated sparse specificity."""
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.4))
    fig.subplots_adjust(wspace=0.23, hspace=0.47, top=0.87, bottom=0.08)

    # Panels A & B: k-sparse circuit scaling (k in {1, 2, 4, 8}, mean pooling)
    k_reps = [
        "id_mixed_s1a70_l6_32k_k32",
        "trial_140_ood_benign",
        "random_32k_id_norm_5seed",
        "pca_384_s1a70_residues",
        "native_progen3_384",
    ]
    k_panels = [
        (0, 0, "within_s1a_ec_trypsin_vs_chymotrypsin", "within_s1a_ec_trypsin_vs_chymotrypsin_mean",
         "A. S1-Pocket: Trypsin vs Chymotrypsin (k-Sparse Circuits, Mean Pool)\nN=1,088 seqs, G=207 clu (Kish G_eff=8.8)"),
        (0, 1, "within_s1a_ec_basic_vs_hydrophobic_s1", "within_s1a_ec_basic_vs_hydrophobic_s1_mean",
         "B. S1-Pocket: Basic vs Hydrophobic S1 (k-Sparse Circuits, Mean Pool)\nN=1,465 seqs, G=223 clu (Kish G_eff=9.9)"),
    ]
    for r_i, c_i, tname, ckey, title in k_panels:
        ax = axes[r_i, c_i]
        sub = s1_df[(s1_df["task"] == tname) & (s1_df["method_type"] == "k_sparse_circuit") & (s1_df["pooling"] == "mean")]
        ceil_v = l6_ceilings.get(ckey, float("nan"))
        if np.isfinite(ceil_v):
            ax.axhline(ceil_v, color="#1F2933", ls="--", lw=1.1, label="Layer 6 384-D Linear Probe" if c_i == 0 else None)
            ax.text(8.1, ceil_v + 0.008, f"L6 384-D Probe: {ceil_v:.3f}", ha="right", va="bottom", fontsize=7.2, fontweight="bold")
        for rep in k_reps:
            rsub = sub[sub["representation"] == rep].sort_values("k_features")
            if rsub.empty:
                continue
            lbl, col, mk, ls = REP_STYLE[rep]
            ax.plot(rsub["k_features"], rsub["cw_oof_auroc"], color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=lbl if c_i == 0 else None)
            if rep == "id_mixed_s1a70_l6_32k_k32":
                ax.fill_between(rsub["k_features"], rsub["cw_oof_auroc_ci_low"], rsub["cw_oof_auroc_ci_high"], color=col, alpha=0.12)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("Number of Active Features in Circuit (k)")
        ax.set_ylabel("5-Fold Cluster-CV CW-AUROC")
        ax.set_title(title, fontsize=8.8, loc="left")
        ax.set_ylim(0.42, 0.96)
        ax.axhline(0.50, color="#94A3B8", ls=":", lw=0.8)
        ax.grid(alpha=0.25, ls=":")

    # Panels C & D: Sparse Specificity (<1% BG ceiling, natural z>0 vs OOF calibrated)
    sp_reps = [
        "id_mixed_s1a70_l6_32k_k32",
        "trial_140_ood_benign",
        "random_32k_id_norm_5seed",
        "random_32k_benign_norm_5seed",
        "pca_384_s1a70_residues",
        "native_progen3_384",
    ]
    sp_panels = [
        (1, 0, "curation_matched", "C. Sparse Specificity (<1% BG Ceiling) — Curation-Matched\nN=6,170 seqs, G=3,003 clu (No-skill CW-F1=0.019)"),
        (1, 1, "hard_negative_s8", "D. Sparse Specificity (<1% BG Ceiling) — Hard-Negative S8 Subtilisins\nN=5,021 seqs, G=2,357 clu (No-skill CW-F1=0.019)"),
    ]
    x = np.arange(len(sp_reps))
    w = 0.36
    for r_i, c_i, cname, title in sp_panels:
        ax = axes[r_i, c_i]
        sub_nat = spec_df[(spec_df["cohort"] == cname) & (spec_df["bg_fpr_ceiling"] == 0.01) & (spec_df["threshold_regime"] == "natural_zero_threshold") & (spec_df["pooling"] == "max")].set_index("representation")
        sub_cal = spec_df[(spec_df["cohort"] == cname) & (spec_df["bg_fpr_ceiling"] == 0.01) & (spec_df["threshold_regime"] == "oof_calibrated_threshold") & (spec_df["pooling"] == "max")].set_index("representation")

        nat_v = [float(sub_nat.loc[r, "cw_f1"]) if (r in sub_nat.index and np.isfinite(sub_nat.loc[r, "cw_f1"])) else 0.0 for r in sp_reps]
        cal_v = [float(sub_cal.loc[r, "cw_f1"]) if (r in sub_cal.index and np.isfinite(sub_cal.loc[r, "cw_f1"])) else 0.0 for r in sp_reps]
        b1 = ax.bar(x - w / 2, nat_v, width=w, color="#003087", label="Natural Zero-Threshold (z > 0)" if c_i == 0 else None)
        b2 = ax.bar(x + w / 2, cal_v, width=w, color="#E69F00", label="OOF Calibrated Threshold (score > τ)" if c_i == 0 else None)
        for idx_b, bar in enumerate(b1):
            v = nat_v[idx_b]
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, "N/A" if v == 0.0 else f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        for idx_b, bar in enumerate(b2):
            v = cal_v[idx_b]
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

        lbls = [SHORT_BAR_LABELS[r] for r in sp_reps]
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.2)
        ax.set_ylabel("5-Fold Cluster-CV Cluster-Weighted F1")
        ax.set_title(title, fontsize=8.7, loc="left")
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", alpha=0.25, ls=":")

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.51, 0.945), ncol=6, frameon=True, framealpha=0.95, fontsize=7.2)
    handles_bot, labels_bot = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles_bot, labels_bot, loc="center", bbox_to_anchor=(0.51, 0.455), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)
    fig.suptitle(
        "Path B Stage 3 (H2): Within-S1A S1-Pocket Compositional Circuits & <1% Background Sparse Specificity",
        fontsize=10.8, fontweight="bold", y=0.992,
    )
    return _save_png(fig, fig_dir / "06_stage3_s1_pocket_circuits_and_sparse_specificity.png")


def make_figure_7_redundancy_and_pocket_biochemistry(
    red_df: pd.DataFrame,
    biochem_df: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    """Figure 7: Functional redundancy / effective dimensionality & biochemical S1-pocket offset check."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5))
    fig.subplots_adjust(wspace=0.31, top=0.81, bottom=0.14)

    # Panel A: Spectral effective dimensionality (Shannon eRank; PR annotated) across Top-66 S1A & High-Spec (<1% BG)
    ax = axes[0]
    p66 = red_df[red_df["pool_name"].str.endswith("__top66_s1a")].set_index("representation")
    phs = red_df[red_df["pool_name"].str.endswith("__high_spec_bg_lt1pct")].set_index("representation")
    reps = ["id_mixed_s1a70_l6_32k_k32", "trial_140_ood_benign", "random_32k_id_norm_seed1001"]
    rlbls = ["ID Mixed\nSAE", "OOD Trial\n140 SAE", "Random 32K\n(ID norm)"]
    x = np.arange(len(reps))
    w = 0.36
    er66 = [float(p66.loc[r, "act_clu_max_shannon_erank"]) for r in reps]
    pr66 = [float(p66.loc[r, "act_clu_max_participation_ratio"]) for r in reps]
    erhs = [float(phs.loc[r, "act_clu_max_shannon_erank"]) for r in reps]
    nhs = [int(phs.loc[r, "n_features"]) for r in reps]
    b1 = ax.bar(x - w / 2, er66, width=w, color="#003087", label="Top-66 S1A Pool (matched n=66)")
    b2 = ax.bar(x + w / 2, erhs, width=w, color="#009E73", label="High-Spec Pool (<1% BG, ≥15% S1A)")
    for idx_b, bar in enumerate(b1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}\n(PR={pr66[idx_b]:.1f})", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#003087")
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}\n(n={nhs[idx_b]})", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#009E73")
    ax.set_xticks(x)
    ax.set_xticklabels(rlbls, fontsize=8.2)
    ax.set_ylabel("Activation Shannon eRank (Effective Dim.)")
    ax.set_title("A. Functional Dimensionality: Matched Top-66\nvs High-Specificity (<1% BG) Pools", fontsize=8.8, loc="left")
    ax.set_ylim(0, max(erhs) * 1.25)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: UPGMA cluster counts at r >= 0.30, 0.50, 0.70 on Top-66 S1A pool
    ax = axes[1]
    taus = [0.30, 0.50, 0.70]
    label_offsets = {
        "id_mixed_s1a70_l6_32k_k32": [(-0.025, -4.5), (-0.015, 2.2), (0.0, 2.0)],
        "trial_140_ood_benign": [(0.0, 2.5), (0.0, 2.2), (0.0, 2.0)],
        "random_32k_id_norm_seed1001": [(0.025, 0.5), (0.015, -5.2), (0.0, 2.0)],
    }
    for rep, lbl, col, mk, ls in [
        ("id_mixed_s1a70_l6_32k_k32", "ID Mixed SAE (Top-66 S1A)", "#003087", "o", "-"),
        ("trial_140_ood_benign", "OOD Trial 140 (Top-66 S1A)", "#E69F00", "s", "-"),
        ("random_32k_id_norm_seed1001", "Random 32K (Top-66 S1A)", "#009E73", "^", "--"),
    ]:
        row = p66.loc[rep]
        ys = [float(row["upgma_clu_r030"]), float(row["upgma_clu_r050"]), float(row["upgma_clu_r070"])]
        ax.plot(taus, ys, color=col, marker=mk, ls=ls, lw=1.9, ms=6.0, label=lbl)
        for (tx, ty), (dx, dy) in zip(zip(taus, ys), label_offsets[rep]):
            ax.text(tx + dx, max(1.0, ty + dy), f"{int(round(ty))}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
    ax.set_xticks(taus)
    ax.set_xticklabels(["r ≥ 0.30", "r ≥ 0.50", "r ≥ 0.70"], fontsize=8.2)
    ax.set_xlim(0.24, 0.76)
    ax.set_ylabel("Distinct UPGMA Functional Clusters (out of 66)")
    ax.set_title("B. Data-Driven UPGMA Cluster Sweep\n(Top-66 S1A; Higher = less redundancy)", fontsize=8.8, loc="left")
    ax.set_ylim(0, 74)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25, ls=":")

    # Panel C: Biochemical peak-residue localization of representative top ID SAE S1-pocket latents (both EC tasks)
    ax = axes[2]
    pick_pairs = [
        ("within_s1a_ec_basic_vs_hydrophobic_s1", 14657, "SWG216 wall"),
        ("within_s1a_ec_trypsin_vs_chymotrypsin", 2024, "PGVY228 wall"),
        ("within_s1a_ec_basic_vs_hydrophobic_s1", 22407, "Val213 entry"),
        ("within_s1a_ec_trypsin_vs_chymotrypsin", 30942, "Val213 entry"),
        ("within_s1a_ec_trypsin_vs_chymotrypsin", 13679, "Gly211 entry"),
        ("within_s1a_ec_basic_vs_hydrophobic_s1", 9809, "His57-flank"),
    ]
    picked_rows = []
    picked_tags = []
    for tname, lid, tag in pick_pairs:
        m = biochem_df[(biochem_df["task"] == tname) & (biochem_df["latent_id"] == lid)]
        if not m.empty:
            picked_rows.append(m.iloc[0])
            picked_tags.append(tag)
    bsub = pd.DataFrame(picked_rows)
    y_pos = np.arange(len(bsub))
    f_s189 = 100.0 * bsub["frac_peak_near_s189_m8_m4"].fillna(0.0).to_numpy()
    f_wall = 100.0 * bsub["frac_peak_near_s1_wall_p16_p34"].fillna(0.0).to_numpy()
    f_134 = 100.0 * bsub["frac_peak_in_ps00134"].fillna(0.0).to_numpy()
    f_135 = 100.0 * bsub["frac_peak_in_ps00135"].fillna(0.0).to_numpy()
    f_other = np.maximum(0.0, 100.0 - (f_s189 + f_wall + f_134 + f_135))

    ax.barh(y_pos, f_s189, color="#003087", label="S1 Bottom (S195 − 8..−4; Asp/Ser189)")
    ax.barh(y_pos, f_wall, left=f_s189, color="#009E73", label="S1 Wall (S195 + 16..+34; 216/226)")
    ax.barh(y_pos, f_134 + f_135, left=f_s189 + f_wall, color="#E69F00", label="Catalytic Motifs (PS00134/135)")
    ax.barh(y_pos, f_other, left=f_s189 + f_wall + f_134 + f_135, color="#CBD5E1", label="Other (S1 Entry +12/+14 & Fold/Clade)")
    ylbls = [
        f"z[{int(r.latent_id)}] ({tag})\nAUC={max(r.full_task_max_auroc, 1.0 - r.full_task_max_auroc):.2f}, off={r.median_peak_offset_vs_ser195:+.0f}"
        for r, tag in zip(bsub.itertuples(index=False), picked_tags)
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylbls, fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Peak-Activating Residues (%)")
    ax.set_title("C. Biochemical Localization of Top ID SAE\nS1-Pocket Latents (vs Catalytic Ser195)", fontsize=8.8, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.3, frameon=True, framealpha=0.95)
    ax.grid(axis="x", alpha=0.25, ls=":")

    fig.suptitle(
        "Path B Stage 3 (H2): Functional Redundancy Structure and S1-Pocket Biochemical Residue Localization",
        fontsize=10.8, fontweight="bold", y=0.97,
    )
    return _save_png(fig, fig_dir / "07_stage3_redundancy_and_pocket_localization.png")


def generate_path_b_stage3_figures(
    summary_dir: Path = Path("results/summaries/path_b_id_protease_sae"),
    fig_dir: Path = Path("figures/path_b_id_protease_sae"),
) -> dict[str, Any]:
    _configure_style()
    loc_df = pd.read_csv(summary_dir / "id_vs_ood_localization.csv")
    s1_df = pd.read_csv(summary_dir / "id_vs_ood_s1_pocket.csv")
    spec_df = pd.read_csv(summary_dir / "id_vs_ood_specificity.csv")
    red_df = pd.read_csv(summary_dir / "id_vs_ood_redundancy.csv")
    biochem_df = pd.read_csv(summary_dir / "id_sae_s1_pocket_biochemical_inspection.csv")
    manifest = json.loads((summary_dir / "experiment_manifest_stage3.json").read_text())

    p5 = make_figure_5_catalytic_localization(loc_df, fig_dir)
    p6 = make_figure_6_s1_pocket_and_specificity(s1_df, spec_df, manifest["l6_linear_probe_ceilings"], fig_dir)
    p7 = make_figure_7_redundancy_and_pocket_biochemistry(red_df, biochem_df, fig_dir)
    return {"figures": [str(p5), str(p6), str(p7)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/path_b_id_protease_sae"))
    args = p.parse_args()
    out = generate_path_b_stage3_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
