"""Publication figure generator for Phase 2B-AF3: L4 + L6 (+4σ, +4σ) Structural Verification.

Generates PNG-only (>=300 DPI) multi-panel figure:
  figures/phase2b_l4_l6_af3/01_l4_l6_s1_pocket_af3_validation.png

Panels:
  A. Global pTM & Scaffold C-alpha RMSD (excluding 40-AA window) across conditions
  B. Local 40-AA pLDDT & GDSGG[PA] (193-198) Backbone C-alpha RMSD
  C. Catalytic Triad (His57 NE2 - Ser195 OG; Asp102 OD - His57 ND1) & Oxyanion Hole (193 N - 195 N)
  D. S1-Pocket Width (pos 189 CA - Gly216 CA) & Cys191 SG - Cys220 SG Disulfide Geometry
     (highlighting D189 -> S/G/M/A189 switched folds under L4 + L6 (+4σ, +4σ))
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/phase2b_l4_l6_af3")
FIG_OUT = Path("figures/phase2b_l4_l6_af3/01_l4_l6_s1_pocket_af3_validation.png")


def _strip_box(
    ax: plt.Axes,
    df: pd.DataFrame,
    col: str,
    cond_order: list[tuple[str, str, str]],
    highlight_switch: bool = True,
) -> None:
    rng = np.random.default_rng(42)
    positions = np.arange(len(cond_order))
    box_data = []
    for cond, _, _ in cond_order:
        vals = df[df["condition"] == cond][col].dropna().to_numpy(dtype=np.float64)
        box_data.append(vals if len(vals) else np.array([np.nan]))

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#0F172A", lw=1.6),
        whiskerprops=dict(color="#475569", lw=1.0),
        capprops=dict(color="#475569", lw=1.0),
    )
    for patch, (_, _, color) in zip(bp["boxes"], cond_order):
        patch.set_facecolor(color)
        patch.set_alpha(0.28)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.2)

    for idx, (cond, _, color) in enumerate(cond_order):
        sub = df[df["condition"] == cond].dropna(subset=[col])
        if len(sub) == 0:
            continue
        jitter = rng.uniform(-0.14, 0.14, size=len(sub))
        if highlight_switch and cond == "l4_l6_pos4":
            sw = sub["is_d189_to_chym189_switch"].astype(bool).to_numpy()
            ax.scatter(
                idx + jitter[~sw],
                sub.loc[~sw, col],
                color=color,
                s=26,
                alpha=0.80,
                edgecolors="#1E293B",
                linewidths=0.4,
                zorder=3,
            )
            ax.scatter(
                idx + jitter[sw],
                sub.loc[sw, col],
                color="#F59E0B",
                marker="*",
                s=78,
                edgecolors="#78350F",
                linewidths=0.5,
                zorder=4,
                label="Chym189-switched (L4+L6)" if col == "ptm" else None,
            )
        else:
            ax.scatter(
                idx + jitter,
                sub[col],
                color=color,
                s=24,
                alpha=0.78,
                edgecolors="#1E293B",
                linewidths=0.4,
                zorder=3,
            )

    ax.set_xticks(positions)
    ax.set_xticklabels([lbl for _, lbl, _ in cond_order], fontsize=8.4)
    ax.grid(True, axis="y", alpha=0.25, ls="--")


def generate_phase2b_af3_figure(
    summary_dir: Path = SUMMARY_DIR,
    out_path: Path = FIG_OUT,
) -> Path:
    df = pd.read_csv(summary_dir / "phase2b_af3_structural_metrics.csv")
    sc = json.loads((summary_dir / "phase2b_af3_scorecard.json").read_text())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    cond_order = [
        ("wt_ref", "WT Ref\n(n=4)", "#475569"),
        ("baseline", "Baseline\n(0,0)", "#2563EB"),
        ("l4_l6_pos4", "L4 + L6\n(+4,+4)", "#DC2626"),
        ("orth_l4_l6_pos4", "Orth L4+L6\n(+4,+4)", "#0D9488"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.89, bottom=0.08, left=0.07, right=0.97)

    # Panel A: Global pTM (left) with scaffold RMSD inset note
    ax = axes[0, 0]
    _strip_box(ax, df, "ptm", cond_order, highlight_switch=True)
    ax.set_ylabel("AlphaFold 3 Global pTM")
    ax.set_ylim(0.45, 1.04)
    p_ptm_o = sc["paired_comparisons"]["l4_l6_pos4_vs_orth_l4_l6_pos4"]["ptm"]["paired_perm_p"]
    p_scaf_o = sc["paired_comparisons"]["l4_l6_pos4_vs_orth_l4_l6_pos4"]["scaffold_ca_rmsd_wt_a"]["paired_perm_p"]
    scaf_med = sc["condition_summaries"]["l4_l6_pos4"]["scaffold_ca_rmsd_wt_a"]["median"]
    scaf_orth = sc["condition_summaries"]["orth_l4_l6_pos4"]["scaffold_ca_rmsd_wt_a"]["median"]
    ax.set_title("A. Global Fold Confidence (pTM) & Scaffold Stability")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax.text(
        0.98,
        0.04,
        (
            f"L4+L6 vs Orth pTM perm p = {p_ptm_o:.3f}\n"
            f"Scaffold RMSD med: L4+L6={scaf_med:.2f} Å vs Orth={scaf_orth:.2f} Å (p={p_scaf_o:.3f})"
        ),
        transform=ax.transAxes,
        fontsize=7.6,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # Panel B: Local 40-AA pLDDT
    ax = axes[0, 1]
    _strip_box(ax, df, "local_40aa_plddt", cond_order, highlight_switch=True)
    ax.set_ylabel("Local 40-AA Window pLDDT")
    ax.set_ylim(40, 102)
    p_loc_o = sc["paired_comparisons"]["l4_l6_pos4_vs_orth_l4_l6_pos4"]["local_40aa_plddt"]["paired_perm_p"]
    gds_med = sc["condition_summaries"]["l4_l6_pos4"]["gdsggp_193_198_ca_rmsd_wt_a"]["median"]
    gds_orth = sc["condition_summaries"]["orth_l4_l6_pos4"]["gdsggp_193_198_ca_rmsd_wt_a"]["median"]
    ax.set_title("B. Steered 40-AA Active-Site Window Confidence (pLDDT)")
    ax.text(
        0.98,
        0.04,
        (
            f"L4+L6 vs Orth local pLDDT perm p = {p_loc_o:.3f}\n"
            f"GDSGG[PA] (193–198) RMSD med: L4+L6={gds_med:.2f} Å vs Orth={gds_orth:.2f} Å"
        ),
        transform=ax.transAxes,
        fontsize=7.6,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # Panel C: Oxyanion Hole (193 N - 195 N) & Catalytic Triad Distances
    ax = axes[1, 0]
    _strip_box(ax, df, "oxyanion_n193_n195_dist_a", cond_order, highlight_switch=True)
    ax.axhspan(4.0, 4.6, color="#10B981", alpha=0.14, label="Canonical oxyanion (4.0–4.6 Å)")
    ax.set_ylabel("Oxyanion Hole 193 N – 195 N (Å)")
    p_oxy_o = sc["paired_comparisons"]["l4_l6_pos4_vs_orth_l4_l6_pos4"]["oxyanion_n193_n195_dist_a"]["paired_perm_p"]
    sw = sc["switched_d189_to_chym189_subset"]
    ax.set_title("C. Oxyanion Hole & Catalytic Triad Preservation")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax.text(
        0.02,
        0.04,
        (
            f"L4+L6 vs Orth oxyanion perm p = {p_oxy_o:.3f}\n"
            f"Switched Chym189 subset (n={sw['n_switched_structures']}): "
            f"His57–Ser195={sw['his57_ne2_ser195_og_dist_a_median']:.2f} Å, "
            f"Asp102–His57={sw['asp102_od_his57_nd1_dist_a_median']:.2f} Å"
        ),
        transform=ax.transAxes,
        fontsize=7.5,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # Panel D: S1-Pocket Width (189 CA - Gly216 CA) + Cys191-Cys220 Disulfide Summary
    ax = axes[1, 1]
    _strip_box(ax, df, "s1_width_189ca_216ca_a", cond_order, highlight_switch=True)
    ax.set_ylabel("S1-Pocket Width: pos 189 Cα – Gly216 Cα (Å)")
    p_s1_o = sc["paired_comparisons"]["l4_l6_pos4_vs_orth_l4_l6_pos4"]["s1_width_189ca_216ca_a"]["paired_perm_p"]
    cys_med = sc["condition_summaries"]["l4_l6_pos4"]["disulfide_c191_c220_sg_a"]["median"]
    cys_rate = 100.0 * sc["condition_summaries"]["l4_l6_pos4"]["cys191_c220_intact_rate"]
    sw_cys = sw["cys191_c220_intact_count"]
    ax.set_title("D. S1-Pocket Width (189–216) & Cys191–Cys220 Disulfide")
    ax.text(
        0.02,
        0.04,
        (
            f"L4+L6 vs Orth S1 width perm p = {p_s1_o:.3f}\n"
            f"Cys191–Cys220 Sγ med: {cys_med:.2f} Å | Intact: {cys_rate:.0f}% "
            f"(Switched: {sw_cys}/{sw['n_switched_structures']})"
        ),
        transform=ax.transAxes,
        fontsize=7.6,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    fig.suptitle(
        "Phase 2B-AF3: Structural Geometry Verification of L4 + L6 (+4σ, +4σ) D189-Switched S1 Pockets (52 AF3 Folds)",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_phase2b_af3_figure()
    print(f"Saved figure to {p}")
