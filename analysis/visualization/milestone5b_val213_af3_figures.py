"""Publication-quality 300-DPI PNG figure for Milestone 5B (Val213 z[6413] Frontier + AF3).

Reads directly from canonical summaries:
  - results/summaries/milestone5b_val213_af3/val213_frontier_dose_sweep.csv
  - results/summaries/milestone5b_val213_af3/val213_frontier_scorecard.json
  - (if Stage 2 ran) val213_af3_structural_metrics.csv & val213_af3_scorecard.json

Outputs:
  - figures/milestone5b_val213_af3/01_val213_frontier_and_af3_validation.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/milestone5b_val213_af3")
FIG_PATH = Path("figures/milestone5b_val213_af3/01_val213_frontier_and_af3_validation.png")


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return f"p={p:.1e}"
    return f"p={p:.3f}"


def _find_p(stats_list: list[dict], metric: str, ca: str, cb: str) -> float:
    for r in stats_list:
        if r["metric"] == metric and r["cond_a"] == ca and r["cond_b"] == cb:
            return float(r["paired_perm_p"])
    return float("nan")


def _strip_box(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric: str,
    cond_order: list[str],
    cond_labels: dict[str, str],
    cond_colors: dict[str, str],
    ylabel: str,
    title: str,
    stats_list: list[dict],
    tm: str,
    om: str,
    tp: str,
    op: str,
) -> None:
    rng = np.random.default_rng(6413)
    for idx, cond in enumerate(cond_order):
        vals = df.loc[df["condition"] == cond, metric].dropna().to_numpy(dtype=float)
        color = cond_colors[cond]
        if len(vals) > 0:
            ax.boxplot(
                [vals],
                positions=[idx],
                widths=0.46,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111111", "linewidth": 1.6},
                whiskerprops={"color": color, "linewidth": 1.1},
                capprops={"color": color, "linewidth": 1.1},
                boxprops={"facecolor": color, "alpha": 0.28, "edgecolor": color, "linewidth": 1.2},
            )
            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                s=26,
                alpha=0.88,
                zorder=3,
            )

    p_m_o = _find_p(stats_list, metric, tm, om)
    p_p_o = _find_p(stats_list, metric, tp, op)
    p_bip = _find_p(stats_list, metric, tm, tp)
    ax.text(
        0.5,
        1.01,
        f"Perm p: T− vs O− ({_fmt_p(p_m_o)}) | T+ vs O+ ({_fmt_p(p_p_o)}) | T− vs T+ ({_fmt_p(p_bip)})",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#333333",
    )
    ax.set_xticks(np.arange(len(cond_order)))
    ax.set_xticklabels([cond_labels[c] for c in cond_order], fontsize=8.3)
    ax.set_ylabel(ylabel, fontsize=9.3, fontweight="bold")
    ax.set_title(title, fontsize=10.3, fontweight="bold", pad=16)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_milestone5b_figure() -> Path:
    """Build and save the 300-DPI Milestone 5B figure (Stage 1 Frontier + Stage 2 AF3)."""
    sweep_df = pd.read_csv(SUMMARY_DIR / "val213_frontier_dose_sweep.csv")
    sc1 = json.loads((SUMMARY_DIR / "val213_frontier_scorecard.json").read_text())

    af3_csv = SUMMARY_DIR / "val213_af3_structural_metrics.csv"
    af3_sc_path = SUMMARY_DIR / "val213_af3_scorecard.json"
    has_stage2 = af3_csv.exists() and af3_sc_path.exists()

    base_row = sweep_df[sweep_df["condition_type"] == "baseline"].iloc[0]
    t_df = sweep_df[sweep_df["condition_type"] == "target"].sort_values("dose_sigma")
    o_df = sweep_df[sweep_df["condition_type"] == "matched_orthogonal"].sort_values("dose_sigma")

    doses_all = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0]
    t_swg = []
    o_swg = []
    t_suf = []
    o_suf = []
    for d in doses_all:
        if d == 0.0:
            t_swg.append(float(base_row["swg_rate"]) * 100.0)
            o_swg.append(float(base_row["swg_rate"]) * 100.0)
            t_suf.append(0.0)
            o_suf.append(0.0)
        else:
            tr = t_df[np.isclose(t_df["dose_sigma"], d)].iloc[0]
            orr = o_df[np.isclose(o_df["dose_sigma"], d)].iloc[0]
            t_swg.append(float(tr["swg_rate"]) * 100.0)
            o_swg.append(float(orr["swg_rate"]) * 100.0)
            t_suf.append(float(tr["delta_suffix_nll"]))
            o_suf.append(float(orr["delta_suffix_nll"]))

    if has_stage2:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0), dpi=300)
        fig.subplots_adjust(hspace=0.42, wspace=0.28, top=0.88, bottom=0.08, left=0.06, right=0.98)
        ax_a, ax_b, ax_c = axes[0, 0], axes[0, 1], axes[0, 2]
        ax_d, ax_e, ax_f = axes[1, 0], axes[1, 1], axes[1, 2]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
        fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.14, left=0.07, right=0.97)
        ax_a, ax_b = axes[0], axes[1]

    # Panel A: Stage 1 SWG Motif Frontier (-12s..+12s)
    ax_a.plot(doses_all, t_swg, "-o", color="#1F618D", linewidth=2.3, markersize=6.5, label="Val213 z[6413] Target")
    ax_a.plot(doses_all, o_swg, "--s", color="#94A3B8", linewidth=1.9, markersize=5.5, label="Matched Orthogonal")
    ax_a.axhline(float(base_row["swg_rate"]) * 100.0, color="#475569", linestyle=":", linewidth=1.1, label="Baseline (α = 0)")
    ax_a.set_xticks(doses_all)
    ax_a.set_xticklabels([f"{int(d):+d}σ" if d != 0 else "0σ" for d in doses_all], fontsize=8.5)
    ax_a.set_ylim(15, 92)
    ax_a.set_ylabel("Aligned [S/T]WG Retention (%)", fontsize=9.3, fontweight="bold")
    ax_a.set_xlabel("Steering Dose (α × σ_active)", fontsize=9.0)
    ax_a.set_title("A. Stage 1: Val213 z[6413] SWG Frontier (n=192/cond)", fontsize=10.3, fontweight="bold", pad=12)
    ax_a.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)
    ax_a.grid(linestyle=":", alpha=0.45)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: Stage 1 Local 25-AA Suffix Fluency Cost (Delta NLL_suffix)
    ax_b.plot(doses_all, t_suf, "-o", color="#1F618D", linewidth=2.3, markersize=6.5, label="Val213 z[6413] Target")
    ax_b.plot(doses_all, o_suf, "--s", color="#94A3B8", linewidth=1.9, markersize=5.5, label="Matched Orthogonal")
    ax_b.axhline(0.25, color="#DC2626", linestyle="--", linewidth=1.1, label="Local fluency cap (+0.25)")
    ax_b.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax_b.set_xticks(doses_all)
    ax_b.set_xticklabels([f"{int(d):+d}σ" if d != 0 else "0σ" for d in doses_all], fontsize=8.5)
    ax_b.set_ylabel("Local 25-AA ΔNLL_suffix (nats)", fontsize=9.3, fontweight="bold")
    ax_b.set_xlabel("Steering Dose (α × σ_active)", fontsize=9.0)
    ax_b.set_title("B. Stage 1: Local 25-AA Fluency Cost (±8σ < 0.25)", fontsize=10.3, fontweight="bold", pad=12)
    ax_b.legend(loc="upper center", fontsize=8.0, frameon=True, framealpha=0.92)
    ax_b.grid(linestyle=":", alpha=0.45)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    if has_stage2:
        met_df = pd.read_csv(af3_csv)
        sc2 = json.loads(af3_sc_path.read_text())
        alpha_tag = int(round(float(sc2["selected_pareto_alpha"])))
        tm = f"target_minus{alpha_tag}s"
        om = f"orth_minus{alpha_tag}s"
        tp = f"target_plus{alpha_tag}s"
        op = f"orth_plus{alpha_tag}s"
        cond_order = ["alpha_0", tm, om, tp, op]
        cond_labels = {
            "alpha_0": "Baseline\n(α=0)",
            tm: f"Target\n−{alpha_tag}σ",
            om: f"Orth\n−{alpha_tag}σ",
            tp: f"Target\n+{alpha_tag}σ",
            op: f"Orth\n+{alpha_tag}σ",
        }
        cond_colors = {
            "alpha_0": "#555555",
            tm: "#1F618D",
            om: "#85B8D8",
            tp: "#C0392B",
            op: "#E6A29A",
        }
        steered = met_df[met_df["condition"] != "wt_ref"].copy()
        stats_list = sc2["statistical_comparisons"]

        _strip_box(
            ax_c, steered, "swg213_217_ca_rmsd_vs_wt", cond_order, cond_labels, cond_colors,
            "SWG216 Strand (213–217) Cα RMSD (Å)", "C. Stage 2: SWG216 β-Strand Cα RMSD", stats_list, tm, om, tp, op
        )
        _strip_box(
            ax_d, steered, "local_window_plddt", cond_order, cond_labels, cond_colors,
            "Local 25-AA Window pLDDT", "D. Stage 2: Local 25-AA Window pLDDT", stats_list, tm, om, tp, op
        )
        _strip_box(
            ax_e, steered, "scaffold_ca_rmsd_vs_wt", cond_order, cond_labels, cond_colors,
            "Scaffold Cα RMSD vs. WT (Å, excl. 25-AA)", "E. Stage 2: Global S1A Scaffold Preservation", stats_list, tm, om, tp, op
        )
        _strip_box(
            ax_f, steered, "cys191_sg_cys220_sg_dist_a", cond_order, cond_labels, cond_colors,
            "Cys191 Sγ – Cys220 Sγ Distance (Å)", "F. Stage 2: Downstream Cys191–Cys220 Disulfide", stats_list, tm, om, tp, op
        )
        ax_f.axhline(2.05, color="#2E7D32", linestyle="--", linewidth=1.1, alpha=0.85, label="Canonical S–S (2.05 Å)")
        ax_f.legend(loc="best", fontsize=7.5, frameon=True, framealpha=0.9)

        fig.suptitle(
            f"Milestone 5B: Val213 z[6413] Bipolar SWG216 Frontier & AlphaFold 3 Structural Geometry Validation\n"
            f"(Stage 1: 12 S1A × 16 = 192/cond, inverted bipolar polarity | Stage 2: n = 80 steered + 4 WT AF3 folds at ±{alpha_tag}σ)",
            fontsize=12.0,
            fontweight="bold",
            y=0.97,
        )
    else:
        fig.suptitle(
            f"Milestone 5B: Val213 z[6413] Strict B = 1 Prefix-Completion Frontier (Stage 1 Gate: {sc1['automatic_stage1_gate']['verdict']})",
            fontsize=11.5,
            fontweight="bold",
            y=0.96,
        )

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI figure -> {FIG_PATH} ({FIG_PATH.stat().st_size} bytes)")
    return FIG_PATH


if __name__ == "__main__":
    generate_milestone5b_figure()
