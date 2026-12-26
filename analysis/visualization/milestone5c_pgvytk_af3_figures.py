"""Publication-quality 300-DPI PNG figure for Milestone 5C (PGVYTK z[24707] Frontier).

Reads directly from canonical summaries:
  - results/summaries/milestone5c_pgvytk_af3/pgvytk_frontier_dose_sweep.csv
  - results/summaries/milestone5c_pgvytk_af3/pgvytk_frontier_scorecard.json

Outputs:
  - figures/milestone5c_pgvytk_af3/01_pgvytk_frontier_and_af3_validation.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/milestone5c_pgvytk_af3")
FIG_PATH = Path("figures/milestone5c_pgvytk_af3/01_pgvytk_frontier_and_af3_validation.png")


def generate_milestone5c_figure() -> Path:
    """Build and save the 300-DPI Milestone 5C Stage 1 frontier figure (Stage 2 gated)."""
    sweep_df = pd.read_csv(SUMMARY_DIR / "pgvytk_frontier_dose_sweep.csv")
    sc1 = json.loads((SUMMARY_DIR / "pgvytk_frontier_scorecard.json").read_text())

    base_row = sweep_df[sweep_df["condition_type"] == "baseline"].iloc[0]
    t_df = sweep_df[sweep_df["condition_type"] == "target"].sort_values("dose_sigma")
    o_df = sweep_df[sweep_df["condition_type"] == "matched_orthogonal"].sort_values("dose_sigma")

    doses = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0]
    t_rate, o_rate, t_eos, o_eos, t_suf, o_suf = [], [], [], [], [], []
    for d in doses:
        if d == 0.0:
            t_rate.append(float(base_row["pgvytk_rate"]) * 100.0)
            o_rate.append(float(base_row["pgvytk_rate"]) * 100.0)
            t_eos.append(float(base_row["eos_rate"]) * 100.0)
            o_eos.append(float(base_row["eos_rate"]) * 100.0)
            t_suf.append(0.0)
            o_suf.append(0.0)
        else:
            tr = t_df[np.isclose(t_df["dose_sigma"], d)].iloc[0]
            orr = o_df[np.isclose(o_df["dose_sigma"], d)].iloc[0]
            t_rate.append(float(tr["pgvytk_rate"]) * 100.0)
            o_rate.append(float(orr["pgvytk_rate"]) * 100.0)
            t_eos.append(float(tr["eos_rate"]) * 100.0)
            o_eos.append(float(orr["eos_rate"]) * 100.0)
            t_suf.append(float(tr["delta_suffix_nll"]))
            o_suf.append(float(orr["delta_suffix_nll"]))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.14, left=0.055, right=0.98)
    xlabels = [f"{int(d):+d}σ" if d != 0 else "0σ" for d in doses]

    # Panel A: PGVYTK Motif Retention Frontier
    ax = axes[0]
    ax.plot(doses, t_rate, "-o", color="#4F46E5", linewidth=2.3, markersize=6.5, label="PGVYTK z[24707] Target")
    ax.plot(doses, o_rate, "--s", color="#94A3B8", linewidth=1.9, markersize=5.5, label="Matched Orthogonal")
    ax.axhline(float(base_row["pgvytk_rate"]) * 100.0, color="#475569", linestyle=":", linewidth=1.1, label="Baseline (α = 0)")
    ax.annotate(
        "+12σ: 57.8% vs 68.8%\n(p_base=8.0e-4, p_orth=0.034 > 0.01)",
        xy=(12.0, t_rate[-1]),
        xytext=(0.5, 42.0),
        fontsize=7.6,
        color="#B91C1C",
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.0},
    )
    ax.annotate(
        "−8σ: 74.0% vs 50.5% orth\n(protective vs orth, p_base=1.00)",
        xy=(-8.0, t_rate[1]),
        xytext=(-12.3, 82.0),
        fontsize=7.4,
        color="#3730A3",
        arrowprops={"arrowstyle": "->", "color": "#3730A3", "lw": 1.0},
    )
    ax.set_xticks(doses)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(28, 92)
    ax.set_ylabel("Aligned PGVYTK Consensus Retention (%)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Steering Dose (α × σ_active)", fontsize=9.0)
    ax.set_title("A. Stage 1: PGVYTK Consensus Frontier (n=192/cond)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Local 25-AA Suffix Fluency Cost
    ax = axes[1]
    ax.plot(doses, t_suf, "-o", color="#4F46E5", linewidth=2.3, markersize=6.5, label="PGVYTK z[24707] Target")
    ax.plot(doses, o_suf, "--s", color="#94A3B8", linewidth=1.9, markersize=5.5, label="Matched Orthogonal")
    ax.axhline(0.25, color="#DC2626", linestyle="--", linewidth=1.1, label="Local fluency cap (+0.25)")
    ax.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax.set_xticks(doses)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Local 25-AA ΔNLL_suffix (nats)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Steering Dose (α × σ_active)", fontsize=9.0)
    ax.set_title("B. Local C-Terminal Fluency Cost (ΔNLL_suffix)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="upper center", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Natural C-Terminal <EOS> Termination Rate
    ax = axes[2]
    ax.plot(doses, t_eos, "-o", color="#0F766E", linewidth=2.3, markersize=6.5, label="PGVYTK z[24707] Target")
    ax.plot(doses, o_eos, "--s", color="#94A3B8", linewidth=1.9, markersize=5.5, label="Matched Orthogonal")
    ax.axhline(float(base_row["eos_rate"]) * 100.0, color="#475569", linestyle=":", linewidth=1.1, label="Baseline (α = 0)")
    ax.set_xticks(doses)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(10, 65)
    ax.set_ylabel("Natural C-Terminal <EOS> Rate (%)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Steering Dose (α × σ_active)", fontsize=9.0)
    ax.set_title("C. Natural C-Terminal <EOS> Termination", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    verdict = sc1["automatic_stage1_gate"]["verdict"]
    fig.suptitle(
        f"Milestone 5C: PGVYTK z[24707] Strict B = 1 C-Terminal Frontier — Automatic Gate: {verdict}\n"
        f"(12 zero-overlap S1A × 16 = 192/cond; 0% degeneracy at all target doses; Stage 2 AF3 NOT RUN per preregistered gate)",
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
    generate_milestone5c_figure()
