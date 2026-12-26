"""Publication-quality 300-DPI PNG figure for Milestone 5D S1-Pocket Multi-Latent Diagnostic.

Reads directly from canonical summaries:
  - results/summaries/milestone5d_s1_multilatent/s1_multilatent_dose_schedule_sweep.csv
  - results/summaries/milestone5d_s1_multilatent/s1_multilatent_scorecard.json

Outputs:
  - figures/milestone5d_s1_multilatent/01_s1_multilatent_decay_vs_constant.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/milestone5d_s1_multilatent")
FIG_PATH = Path("figures/milestone5d_s1_multilatent/01_s1_multilatent_decay_vs_constant.png")


def generate_milestone5d_figure() -> Path:
    """Build and save the 300-DPI Milestone 5D decay vs. constant comparison figure."""
    df = pd.read_csv(SUMMARY_DIR / "s1_multilatent_dose_schedule_sweep.csv")
    sc = json.loads((SUMMARY_DIR / "s1_multilatent_scorecard.json").read_text())

    base = df[df["condition_type"] == "baseline"].iloc[0]
    dec_t = df[(df["schedule"] == "decay_tau8") & (df["condition_type"] == "target")].sort_values("dose_sigma")
    dec_o = df[(df["schedule"] == "decay_tau8") & (df["condition_type"] == "matched_orthogonal")].sort_values("dose_sigma")
    con_t = df[(df["schedule"] == "constant") & (df["condition_type"] == "target")].sort_values("dose_sigma")
    con_o = df[(df["schedule"] == "constant") & (df["condition_type"] == "matched_orthogonal")].sort_values("dose_sigma")

    doses = [-8.0, -6.0, -4.0, 0.0, 4.0, 6.0, 8.0]

    def _series(sub: pd.DataFrame, col: str, scale: float = 100.0) -> list[float]:
        out = []
        for d in doses:
            if d == 0.0:
                out.append(float(base[col]) * scale)
            else:
                out.append(float(sub[np.isclose(sub["dose_sigma"], d)].iloc[0][col]) * scale)
        return out

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.14, left=0.055, right=0.98)
    xlabels = [f"{int(d):+d}σ" if d != 0 else "0σ" for d in doses]

    # Panel A: Aligned D189 (Trypsin) & S/G/M/A189 (Chymotrypsin)
    ax = axes[0]
    ax.plot(doses, _series(dec_t, "d189_rate"), "-o", color="#4F46E5", lw=2.2, ms=6, label="Decay (τ=8) Target D189")
    ax.plot(doses, _series(dec_o, "d189_rate"), "--s", color="#94A3B8", lw=1.7, ms=5, label="Decay (τ=8) Orth D189")
    ax.plot(doses, _series(dec_t, "chym189_rate"), "-^", color="#059669", lw=2.0, ms=6, label="Decay (τ=8) Target Chym189")
    ax.plot(doses, _series(dec_o, "chym189_rate"), ":v", color="#6EE7B7", lw=1.6, ms=5, label="Decay (τ=8) Orth Chym189")
    ax.scatter(
        con_t["dose_sigma"], con_t["d189_rate"] * 100.0,
        marker="D", s=58, color="#DC2626", zorder=5, label="Constant (τ=∞) Target D189",
    )
    ax.scatter(
        con_o["dose_sigma"], con_o["d189_rate"] * 100.0,
        marker="D", s=46, facecolor="none", edgecolor="#DC2626", lw=1.4, zorder=5, label="Constant (τ=∞) Orth D189",
    )
    ax.set_xticks(doses)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Aligned Residue-189 Rate (%)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Initial Norm Budget (α₀ × σ_ref)", fontsize=9.0)
    ax.set_title("A. S1-Pocket D189 vs. S/G/M/A189 (n=192/cond)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="best", fontsize=7.0, ncol=1, frameon=True, framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Downstream GDSGG[PA] Preservation (Decay vs Constant)
    ax = axes[1]
    ax.plot(doses, _series(dec_t, "gdsggp_rate"), "-o", color="#4F46E5", lw=2.2, ms=6, label="Decay (τ=8) Target")
    ax.plot(doses, _series(dec_o, "gdsggp_rate"), "--s", color="#94A3B8", lw=1.8, ms=5, label="Decay (τ=8) Orth")
    ax.scatter(
        con_t["dose_sigma"], con_t["gdsggp_rate"] * 100.0,
        marker="D", s=64, color="#DC2626", zorder=5, label="Constant (τ=∞) Target",
    )
    ax.scatter(
        con_o["dose_sigma"], con_o["gdsggp_rate"] * 100.0,
        marker="D", s=50, facecolor="none", edgecolor="#DC2626", lw=1.5, zorder=5, label="Constant (τ=∞) Orth",
    )
    ax.set_xticks(doses)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Downstream GDSGG[PA] Preservation (%)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Initial Norm Budget (α₀ × σ_ref)", fontsize=9.0)
    ax.set_title("B. Downstream Catalytic Motif Preservation", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="lower center", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Local 40-AA Suffix Fluency Cost (Decay vs Constant)
    ax = axes[2]
    ax.plot(doses, _series(dec_t, "delta_suffix_nll", 1.0), "-o", color="#4F46E5", lw=2.2, ms=6, label="Decay (τ=8) Target")
    ax.plot(doses, _series(dec_o, "delta_suffix_nll", 1.0), "--s", color="#94A3B8", lw=1.8, ms=5, label="Decay (τ=8) Orth")
    ax.scatter(
        con_t["dose_sigma"], con_t["delta_suffix_nll"],
        marker="D", s=64, color="#DC2626", zorder=5, label="Constant (τ=∞) Target",
    )
    ax.scatter(
        con_o["dose_sigma"], con_o["delta_suffix_nll"],
        marker="D", s=50, facecolor="none", edgecolor="#DC2626", lw=1.5, zorder=5, label="Constant (τ=∞) Orth",
    )
    ax.axhline(0.40, color="#DC2626", linestyle="--", lw=1.1, label="Gate cap (+0.40 nats)")
    ax.axhline(0.0, color="#475569", linestyle=":", lw=1.0)
    ax.set_xticks(doses)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Local 40-AA ΔNLL_suffix (nats)", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Initial Norm Budget (α₀ × σ_ref)", fontsize=9.0)
    ax.set_title("C. Local 40-AA Fluency Cost (Decay vs. Constant)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="upper center", fontsize=7.4, frameon=True, framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    verdict = sc["preconfirmation_gate"]["verdict"]
    fig.suptitle(
        f"Milestone 5D: Norm-Budgeted Decaying Multi-Latent Layer 6 S1-Pocket Diagnostic — Gate: {verdict}\n"
        f"(Cluster: Asp189 z[4021] + K188 z[13078] + Leu184 z[21821] + Tryp/Chym z[17315]; Cutpoint 2, +40 AA, strict B=1)",
        fontsize=11.3,
        fontweight="bold",
        y=0.96,
    )

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI figure -> {FIG_PATH} ({FIG_PATH.stat().st_size} bytes)")
    return FIG_PATH


if __name__ == "__main__":
    generate_milestone5d_figure()
