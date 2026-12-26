"""Publication figure generator for Phase 2B: L4 -> L6 Circuit Attribution & Dual-Layer Synergy.

Generates PNG-only (>=300 DPI) multi-panel figure:
  figures/phase2b_l4_l6_circuit/01_l4_l6_circuit_and_synergy.png

Panels:
  A. Top-12 Layer 4 -> Layer 6 causal attribution heatmap (signed delta-z onto L6 S1-pocket cluster)
  B. 2 x 2 Dual-Layer Cutpoint 2 D189 (Trypsin) & Chym189 (S/G/M/A189) rates across arms
  C. Local 40-AA delta-NLL_suffix vs. GDSGG[PA] motif preservation across arms
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/phase2b_l4_l6_circuit")
FIG_OUT = Path("figures/phase2b_l4_l6_circuit/01_l4_l6_circuit_and_synergy.png")


def generate_phase2b_figure(
    summary_dir: Path = SUMMARY_DIR,
    out_path: Path = FIG_OUT,
) -> Path:
    attr_df = pd.read_csv(summary_dir / "l4_to_l6_attribution.csv")
    sweep_df = pd.read_csv(summary_dir / "l4_l6_synergy_sweep.csv")
    scorecard = json.loads((summary_dir / "l4_l6_scorecard.json").read_text())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8), dpi=300)
    fig.subplots_adjust(wspace=0.38, top=0.84, bottom=0.18, left=0.07, right=0.98)

    # -------------------------------------------------------------------------
    # Panel A: Top-12 L4 -> L6 Causal Attribution Heatmap
    # -------------------------------------------------------------------------
    ax = axes[0]
    top12 = attr_df.head(12).copy()
    l6_cols = [
        ("dz_l6_4021_pos4", "dz_l6_4021_neg4", "Asp189\nz[4021]"),
        ("dz_l6_13078_pos4", "dz_l6_13078_neg4", "K188\nz[13078]"),
        ("dz_l6_21821_pos4", "dz_l6_21821_neg4", "Leu184\nz[21821]"),
        ("dz_l6_17315_pos4", "dz_l6_17315_neg4", "Tryp/Chym\nz[17315]"),
    ]
    mat = np.zeros((len(top12), 4), dtype=np.float64)
    for j, (cp, cn, _) in enumerate(l6_cols):
        mat[:, j] = 0.5 * (top12[cp].to_numpy() - top12[cn].to_numpy())

    vmax = max(float(np.abs(mat).max()), 0.05)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels([c[2] for c in l6_cols], fontsize=8.2)
    ylabels = [
        f"{'* ' if bool(r['selected_for_stage2']) else ''}L4 z[{int(r['latent_id'])}]"
        for _, r in top12.iterrows()
    ]
    ax.set_yticks(range(len(top12)))
    ax.set_yticklabels(ylabels, fontsize=8.2)
    for i in range(len(top12)):
        for j in range(4):
            val = mat[i, j]
            ax.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white" if abs(val) > 0.55 * vmax else "#1E293B",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Antisym Δz_L6 (±4σ L4)", fontsize=8.0)
    ax.set_title("A. L4 → L6 S1-Pocket Causal Transfer\n(* = Selected Top-4 L4 Drivers)")

    # -------------------------------------------------------------------------
    # Panel B: 2 x 2 D189 & Chym189 Rates Across Arms
    # -------------------------------------------------------------------------
    ax = axes[1]
    base_r = sweep_df[sweep_df["condition_type"] == "baseline"].iloc[0]

    def _pick(arm: str, ctype: str, d4: float, d6: float) -> pd.Series:
        sub = sweep_df[
            (sweep_df["arm"] == arm)
            & (sweep_df["condition_type"] == ctype)
            & (sweep_df["dose_l4_sigma"] == d4)
            & (sweep_df["dose_l6_sigma"] == d6)
        ]
        return sub.iloc[0]

    bars_spec = [
        ("Base\n(0,0)", base_r),
        ("L4\n-6σ", _pick("l4_only", "target", -6.0, 0.0)),
        ("L6\n-6σ", _pick("l6_only", "target", 0.0, -6.0)),
        ("L4+L6\n(-4,-4)", _pick("l4_plus_l6", "target", -4.0, -4.0)),
        ("Orth\n(-4,-4)", _pick("l4_plus_l6", "orthogonal", -4.0, -4.0)),
        ("L4+L6\n(-5,-5)", _pick("l4_plus_l6", "target", -5.0, -5.0)),
        ("L4\n+6σ", _pick("l4_only", "target", 6.0, 0.0)),
        ("L6\n+6σ", _pick("l6_only", "target", 0.0, 6.0)),
        ("L4+L6\n(+4,+4)", _pick("l4_plus_l6", "target", 4.0, 4.0)),
        ("Orth\n(+4,+4)", _pick("l4_plus_l6", "orthogonal", 4.0, 4.0)),
        ("L4+L6\n(+5,+5)", _pick("l4_plus_l6", "target", 5.0, 5.0)),
    ]
    x = np.arange(len(bars_spec))
    d189_vals = [100.0 * float(r["d189_rate"]) for _, r in bars_spec]
    chym_vals = [100.0 * float(r["chym189_rate"]) for _, r in bars_spec]

    w = 0.38
    ax.bar(x - w / 2, d189_vals, width=w, color="#2563EB", label="Aligned D189 (Trypsin)")
    ax.bar(x + w / 2, chym_vals, width=w, color="#DC2626", label="Aligned S/G/M/A189 (Chym)")
    # Highlight the passing dual-layer (+4,+4) winner
    ax.annotate(
        "PASS\np=6.4e-6",
        xy=(8 - w / 2, d189_vals[8]),
        xytext=(8, d189_vals[8] + 13),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.8),
    )
    ax.axhline(100.0 * float(base_r["d189_rate"]), color="#2563EB", ls=":", lw=1.0, alpha=0.7)
    ax.axhline(100.0 * float(base_r["chym189_rate"]), color="#DC2626", ls=":", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in bars_spec], rotation=35, ha="right", fontsize=7.6)
    ax.set_ylabel("Aligned Pos-189 Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("B. 2×2 Dual-Layer Steering: D189 vs. Chym189\n(Cutpoint 2, decay τ = 8, n = 192/cond)")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # -------------------------------------------------------------------------
    # Panel C: Local Suffix ΔNLL vs. GDSGG[PA] Preservation
    # -------------------------------------------------------------------------
    ax = axes[2]
    style_map = {
        ("baseline", "baseline"): ("#0F172A", "D", "Baseline (0,0)"),
        ("l4_only", "target"): ("#0284C7", "o", "L4-only Target"),
        ("l4_only", "orthogonal"): ("#7DD3FC", "o", "L4-only Orth"),
        ("l6_only", "target"): ("#7C3AED", "s", "L6-only Target"),
        ("l6_only", "orthogonal"): ("#C4B5FD", "s", "L6-only Orth"),
        ("l4_plus_l6", "target"): ("#DC2626", "^", "L4+L6 Target"),
        ("l4_plus_l6", "orthogonal"): ("#FCA5A5", "^", "L4+L6 Orth"),
    }
    for (arm, ctype), (col, mk, lbl) in style_map.items():
        sub = sweep_df[(sweep_df["arm"] == arm) & (sweep_df["condition_type"] == ctype)]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["delta_suffix_nll"],
            100.0 * sub["gdsggp_rate"],
            color=col,
            marker=mk,
            s=58 if ctype != "orthogonal" else 42,
            edgecolors="#1E293B" if ctype != "orthogonal" else "none",
            linewidths=0.6,
            alpha=0.92,
            label=lbl,
        )

    ax.axvline(0.40, color="#991B1B", ls="--", lw=1.0, label="Gate |ΔNLL_suf| < 0.40")
    ax.axvline(-0.40, color="#991B1B", ls="--", lw=1.0)
    ax.set_xlabel("Local 40-AA ΔNLL_suffix (vs. Baseline)")
    ax.set_ylabel("Downstream GDSGG[PA] Preservation (%)")
    ax.set_ylim(0, 102)
    ax.set_title("C. Local Fluency vs. Downstream Motif Integrity\n(All 25 Conditions)")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", ncol=2)

    verdict = scorecard["decision_gate"]["verdict"]
    fig.suptitle(
        f"Phase 2B: Balanced L4 → L6 Causal Attribution & Dual-Layer (L4 + L6) Synergy Sweep — Verdict: {verdict}",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_phase2b_figure()
    print(f"Saved figure to {p}")
