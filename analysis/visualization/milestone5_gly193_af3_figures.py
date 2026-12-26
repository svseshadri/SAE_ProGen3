"""Publication-quality 300-DPI PNG figure for Milestone 5 Gly193 AF3 structural validation.

Reads directly from canonical summaries:
  - results/summaries/milestone5_gly193_af3/gly193_af3_structural_metrics.csv
  - results/summaries/milestone5_gly193_af3/gly193_af3_scorecard.json

Outputs:
  - figures/milestone5_gly193_af3/01_gly193_af3_bipolar_structural_validation.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/milestone5_gly193_af3")
FIG_PATH = Path("figures/milestone5_gly193_af3/01_gly193_af3_bipolar_structural_validation.png")

COND_ORDER = ["alpha_0", "target_minus8s", "orth_minus8s", "target_plus8s", "orth_plus8s"]
COND_LABELS = {
    "alpha_0": "Baseline\n(α = 0)",
    "target_minus8s": "Target\n-8σ",
    "orth_minus8s": "Orthogonal\n-8σ",
    "target_plus8s": "Target\n+8σ",
    "orth_plus8s": "Orthogonal\n+8σ",
}
COND_COLORS = {
    "alpha_0": "#555555",
    "target_minus8s": "#C0392B",
    "orth_minus8s": "#E6A29A",
    "target_plus8s": "#1F618D",
    "orth_plus8s": "#85B8D8",
}


def _find_p(stats_list: list[dict], metric: str, ca: str, cb: str) -> tuple[float, float]:
    for row in stats_list:
        if row["metric"] == metric and row["cond_a"] == ca and row["cond_b"] == cb:
            return float(row["paired_perm_p"]), float(row["mwu_p"])
    return float("nan"), float("nan")


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return f"p={p:.1e}"
    return f"p={p:.3f}"


def _plot_strip_box(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    stats_list: list[dict],
    ref_line: tuple[float, str] | None = None,
) -> None:
    positions = np.arange(len(COND_ORDER))
    rng = np.random.default_rng(137)

    for idx, cond in enumerate(COND_ORDER):
        vals = df.loc[df["condition"] == cond, metric].dropna().to_numpy(dtype=float)
        color = COND_COLORS[cond]
        if len(vals) > 0:
            bp = ax.boxplot(
                [vals],
                positions=[idx],
                widths=0.48,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111111", "linewidth": 1.6},
                whiskerprops={"color": color, "linewidth": 1.1},
                capprops={"color": color, "linewidth": 1.1},
                boxprops={"facecolor": color, "alpha": 0.28, "edgecolor": color, "linewidth": 1.2},
            )
            _ = bp
            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                s=28,
                alpha=0.88,
                zorder=3,
            )

    if ref_line is not None and np.isfinite(ref_line[0]):
        ax.axhline(ref_line[0], color="#2E7D32", linestyle="--", linewidth=1.1, alpha=0.85, label=ref_line[1])
        ax.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)

    p_m8_orth, _ = _find_p(stats_list, metric, "target_minus8s", "orth_minus8s")
    p_p8_orth, _ = _find_p(stats_list, metric, "target_plus8s", "orth_plus8s")
    p_bip, _ = _find_p(stats_list, metric, "target_minus8s", "target_plus8s")
    annot = (
        f"Paired perm: T-8 vs O-8 ({_fmt_p(p_m8_orth)}) | "
        f"T+8 vs O+8 ({_fmt_p(p_p8_orth)}) | "
        f"T-8 vs T+8 ({_fmt_p(p_bip)})"
    )
    ax.text(
        0.5,
        1.01,
        annot,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#333333",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels([COND_LABELS[c] for c in COND_ORDER], fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=16)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_milestone5_figure() -> Path:
    """Build and save the 4-panel 300-DPI Milestone 5 AF3 structural validation figure."""
    metrics_df = pd.read_csv(SUMMARY_DIR / "gly193_af3_structural_metrics.csv")
    scorecard = json.loads((SUMMARY_DIR / "gly193_af3_scorecard.json").read_text())
    stats_list = scorecard["statistical_comparisons"]

    steered = metrics_df[metrics_df["condition"] != "wt_ref"].copy()
    wt_df = metrics_df[metrics_df["condition"] == "wt_ref"].copy()
    pdb_refs = scorecard.get("experimental_pdb_references", {})

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=300)
    fig.subplots_adjust(hspace=0.40, wspace=0.26, top=0.89, bottom=0.07, left=0.07, right=0.97)

    # Panel A: Scaffold vs Local Window C-alpha RMSD (fold preservation vs local loop disruption)
    _plot_strip_box(
        axes[0, 0],
        steered,
        "local_window_ca_rmsd_vs_wt",
        "35-AA Window Cα RMSD vs. WT (Å)",
        "A. Local 35-AA Oxyanion-Loop Cα RMSD",
        stats_list,
    )

    # Panel B: Scaffold C-alpha RMSD (excluding 35-AA window) & Local pLDDT inset summary
    _plot_strip_box(
        axes[0, 1],
        steered,
        "scaffold_ca_rmsd_vs_wt",
        "Scaffold Cα RMSD vs. WT (Å, excl. 35-AA)",
        "B. Global S1A Scaffold Fold Preservation",
        stats_list,
    )

    # Panel C: Oxyanion Hole Backbone Amide Distance (193 N - 195 N)
    wt_oxy_med = float(wt_df["oxyanion_n193_n195_dist_a"].median()) if len(wt_df) else float("nan")
    pdb_1s0q_oxy = pdb_refs.get("1S0Q", {}).get("oxyanion_n193_n195_dist_a", float("nan"))
    ref_label = f"AF3 WT median ({wt_oxy_med:.2f} Å)"
    if np.isfinite(pdb_1s0q_oxy):
        ref_label += f" | 1S0Q ({pdb_1s0q_oxy:.2f} Å)"
    _plot_strip_box(
        axes[1, 0],
        steered,
        "oxyanion_n193_n195_dist_a",
        "Oxyanion Amide Distance 193 N – 195 N (Å)",
        "C. Oxyanion-Hole Backbone Geometry (193 N – 195 N)",
        stats_list,
        ref_line=(wt_oxy_med, ref_label),
    )

    # Panel D: Residue-193 Ramachandran (phi, psi) scatter by condition + WT & PDB 1S0Q/4CHA references
    ax_ram = axes[1, 1]
    for cond in COND_ORDER:
        sub = steered[steered["condition"] == cond].dropna(subset=["res193_phi_deg", "res193_psi_deg"])
        ax_ram.scatter(
            sub["res193_phi_deg"],
            sub["res193_psi_deg"],
            color=COND_COLORS[cond],
            label=f"{COND_LABELS[cond].replace(chr(10), ' ')} (n={len(sub)})",
            s=36,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )
    wt_ram = wt_df.dropna(subset=["res193_phi_deg", "res193_psi_deg"])
    if len(wt_ram):
        ax_ram.scatter(
            wt_ram["res193_phi_deg"],
            wt_ram["res193_psi_deg"],
            color="#2E7D32",
            marker="*",
            s=140,
            edgecolor="black",
            linewidth=0.6,
            label=f"AF3 WT refs (n={len(wt_ram)})",
            zorder=5,
        )
    for pdb_id, marker in [("1S0Q", "D"), ("4CHA", "s")]:
        ref = pdb_refs.get(pdb_id, {})
        phi_r = ref.get("res193_phi_deg", float("nan"))
        psi_r = ref.get("res193_psi_deg", float("nan"))
        if np.isfinite(phi_r) and np.isfinite(psi_r):
            ax_ram.scatter(
                [phi_r],
                [psi_r],
                color="#000000",
                marker=marker,
                s=64,
                facecolor="none",
                linewidth=1.5,
                label=f"PDB {pdb_id} Gly193",
                zorder=6,
            )

    ax_ram.set_xlim(-180, 180)
    ax_ram.set_ylim(-180, 180)
    ax_ram.axhline(0, color="#CCCCCC", linewidth=0.8, linestyle=":")
    ax_ram.axvline(0, color="#CCCCCC", linewidth=0.8, linestyle=":")
    ax_ram.set_xlabel("Aligned Residue-193 φ (deg)", fontsize=9.5, fontweight="bold")
    ax_ram.set_ylabel("Aligned Residue-193 ψ (deg)", fontsize=9.5, fontweight="bold")
    ax_ram.set_title("D. Aligned Residue-193 Backbone Torsion (φ, ψ)", fontsize=10.5, fontweight="bold", pad=16)
    ax_ram.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True, framealpha=0.9)
    ax_ram.grid(linestyle=":", alpha=0.35)
    ax_ram.spines["top"].set_visible(False)
    ax_ram.spines["right"].set_visible(False)

    n_gen = int(len(steered))
    n_wt = int(len(wt_df))
    fig.suptitle(
        f"Milestone 5: AlphaFold 3 Structural Geometry Validation of Gly193 z[22583] Bipolar Steering\n"
        f"(n = {n_gen} steered/baseline + {n_wt} WT structures across P00760, P00766, O19045, P25155; identical MSA-only AF3)",
        fontsize=12.0,
        fontweight="bold",
        y=0.97,
    )

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI figure -> {FIG_PATH} ({FIG_PATH.stat().st_size} bytes)")
    return FIG_PATH


if __name__ == "__main__":
    generate_milestone5_figure()
