"""Publication-quality PNG-only (300 DPI) figures for Path B Stage 2.

Reads directly from compact canonical summaries in
results/summaries/path_b_id_protease_sae/ (plus local per-protein CSV when available)
and exports PNG only under figures/path_b_id_protease_sae/.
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


def make_figure_3_training_convergence(
    traj_df: pd.DataFrame,
    dict_df: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    """Figure 3: Stage 2 ID SAE training convergence, reconstruction fidelity, and dictionary diversity."""
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))
    fig.subplots_adjust(wspace=0.48, top=0.82)

    x_m = traj_df["tokens_processed"].to_numpy() / 1e6

    # Panel A: Held-out s1a70_test residue NMSE & Explained Variance
    ax = axes[0]
    ax2 = ax.twinx()
    l1 = ax.plot(x_m, traj_df["test_sub_raw_nmse"], color="#003087", marker="o", lw=1.9, ms=5.5, label="Held-out Raw NMSE (left)")
    l2 = ax2.plot(x_m, traj_df["test_sub_explained_variance"], color="#009E73", marker="s", lw=1.9, ms=5.5, label="Held-out EV (right)")
    ax.set_xlabel("Training Residue Tokens Processed (Millions)")
    ax.set_ylabel("Held-Out Raw NMSE", color="#003087")
    ax2.set_ylabel("Held-Out Explained Variance", color="#009E73")
    ax.set_title("A. Held-Out s1a70_test Residue Fidelity\n(16,384 held-out residue tokens)", fontsize=9.0, loc="left")
    ax.grid(alpha=0.25, ls=":")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel B: Training & Held-out Dictionary Utilization + Inverse-Simpson D_eff
    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(x_m, 100.0 * traj_df["train_cumulative_utilization"], color="#003087", marker="o", lw=1.8, ms=5.2, label="Train Cumulative Util % (left)")
    l2 = ax.plot(x_m, 100.0 * traj_df["test_sub_utilization"], color="#56B4E9", marker="^", ls="--", lw=1.7, ms=5.2, label="Test Subset Util % (left)")
    l3 = ax2.plot(x_m, traj_df["train_cumulative_inv_simpson_d_eff"], color="#D55E00", marker="D", lw=1.8, ms=5.2, label="Train Inv-Simpson D_eff (right)")
    ax.set_xlabel("Training Residue Tokens Processed (Millions)")
    ax.set_ylabel("Dictionary Utilization (% of 32,768)", color="#003087")
    ax2.set_ylabel("Inverse-Simpson Effective Dict Size (D_eff)", color="#D55E00")
    ax.set_title("B. Dictionary Utilization vs Effective Diversity\n(32,768 latents, TopK=32, Seed 42)", fontsize=9.0, loc="left")
    ax.grid(alpha=0.25, ls=":")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="center left", bbox_to_anchor=(0.02, 0.28), fontsize=6.9, frameon=True, framealpha=0.94)

    # Panel C: Full s1a70_test (2.10M Residues) Dictionary Health — ID SAE vs Frozen OOD Trial 140
    ax = axes[2]
    id_row = dict_df[dict_df["model"] == "id_mixed_s1a70_l6_32k_k32"].iloc[0]
    ood_row = dict_df[dict_df["model"] == "trial_140_ood_benign"].iloc[0]
    metrics = [
        ("All Util %", 100.0 * id_row["utilization"], 100.0 * ood_row["utilization"]),
        ("S1A Util %", 100.0 * id_row["s1a_utilization"], 100.0 * ood_row["s1a_utilization"]),
        ("BG Util %", 100.0 * id_row["bg_utilization"], 100.0 * ood_row["bg_utilization"]),
        ("EV %", 100.0 * id_row["explained_variance"], 100.0 * ood_row["explained_variance"]),
    ]
    labels = [m[0] for m in metrics]
    id_vals = [m[1] for m in metrics]
    ood_vals = [m[2] for m in metrics]
    x_pos = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x_pos - w / 2, id_vals, width=w, color="#003087", label="ID Mixed-Corpus SAE (L6)")
    b2 = ax.bar(x_pos + w / 2, ood_vals, width=w, color="#E69F00", label="Frozen OOD Trial 140 (L6)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"C. Full s1a70_test (2.10M Residues) Comparison\nD_eff: ID={id_row['inverse_simpson_effective_dict_size']:.0f} vs OOD={ood_row['inverse_simpson_effective_dict_size']:.0f}",
        fontsize=9.0, loc="left",
    )
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.suptitle(
        "Path B Stage 2: In-Distribution (Mixed S1A/BG) Layer 6 SAE Convergence and Full-Test Dictionary Health",
        fontsize=11.0, fontweight="bold", y=0.97,
    )
    return _save_png(fig, fig_dir / "03_stage2_id_sae_training_convergence.png")


def make_figure_4_behavioral_fidelity_id_vs_ood(
    fid_df: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    """Figure 4: Paired behavioral fidelity — ID Mixed SAE vs Frozen OOD Trial 140 across cohorts & patch policies."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.6))
    fig.subplots_adjust(wspace=0.24, hspace=0.34, top=0.87)

    cohorts = [("benign_val_256", "Benign Val (256)"), ("s1a_val_256", "S1A Val (256)")]
    modes = [("residue_only_patch", "Residue [2:-2]"), ("full_sequence_patch", "Full [0..L+3]")]
    combos = [(c, cl, m, ml) for c, cl in cohorts for m, ml in modes]
    x_pos = np.arange(len(combos))
    x_labels = [f"{cl}\n{ml}" for _, cl, _, ml in combos]

    def _vals(model_name: str, col: str, ci_lo: str | None = None, ci_hi: str | None = None):
        vals, los, his = [], [], []
        for c, _, m, _ in combos:
            sub = fid_df[(fid_df["model"] == model_name) & (fid_df["cohort"] == c) & (fid_df["patch_mode"] == m)]
            v = float(sub[col].iloc[0])
            vals.append(v)
            if ci_lo and ci_hi:
                los.append(v - float(sub[ci_lo].iloc[0]))
                his.append(float(sub[ci_hi].iloc[0]) - v)
        return np.array(vals), (np.array(los), np.array(his)) if ci_lo else None

    panels = [
        (0, 0, "relative_delta_nll_pct_mean", "relative_delta_nll_pct_ci_low", "relative_delta_nll_pct_ci_high",
         "A. Relative NLL Degradation (%) — Lower is Better", "Mean Relative ΔNLL (%) [95% CI]", 5.0, "5% target"),
        (0, 1, "kl_mean", "kl_ci_low", "kl_ci_high",
         "B. Next-Token KL(base || patched) — Lower is Better", "Mean KL Divergence [95% CI]", 0.05, "0.05 target"),
        (1, 0, "top1_agreement_mean", "top1_agreement_ci_low", "top1_agreement_ci_high",
         "C. Next-Token Top-1 Agreement — Higher is Better", "Mean Top-1 Agreement [95% CI]", 0.85, "0.85 target"),
        (1, 1, "explained_variance_mean", None, None,
         "D. Residue Activation Explained Variance — Higher is Better", "Mean Explained Variance (R²)", None, None),
    ]

    w = 0.36
    for r_i, c_i, col, clo, chi, title, ylabel, ref_y, ref_lbl in panels:
        ax = axes[r_i, c_i]
        id_v, id_e = _vals("id_mixed_s1a70_l6_32k_k32", col, clo, chi)
        ood_v, ood_e = _vals("trial_140_ood_benign", col, clo, chi)

        b1 = ax.bar(x_pos - w / 2, id_v, width=w, yerr=id_e, capsize=3, color="#003087",
                    error_kw=dict(lw=1.1, ecolor="#1F2933"),
                    label="ID Mixed-Corpus SAE (L6, residue-trained)" if (r_i == 0 and c_i == 0) else None)
        b2 = ax.bar(x_pos + w / 2, ood_v, width=w, yerr=ood_e, capsize=3, color="#E69F00",
                    error_kw=dict(lw=1.1, ecolor="#1F2933"),
                    label="Frozen OOD Trial 140 (L6, benign CLM-trained)" if (r_i == 0 and c_i == 0) else None)

        if ref_y is not None:
            ax.axhline(ref_y, color="#D55E00", ls="--", lw=1.1, alpha=0.85,
                       label=f"Production reference threshold" if (r_i == 0 and c_i == 0) else None)

        ymax = max(float(np.max(id_v)), float(np.max(ood_v)))
        if id_e is not None and ood_e is not None:
            ymax = max(float(np.max(id_v + id_e[1])), float(np.max(ood_v + ood_e[1])))
        if ref_y is not None:
            ymax = max(ymax, ref_y)

        for bars, errs in [(b1, id_e), (b2, ood_e)]:
            for idx_b, bar in enumerate(bars):
                h = bar.get_height()
                err_top = errs[1][idx_b] if errs is not None else 0.0
                fmt = f"{h:.2f}%" if "pct" in col else f"{h:.3f}"
                if h >= 0:
                    y_txt = h + err_top + 0.018 * max(ymax, 0.1)
                    va = "bottom"
                else:
                    y_txt = max(0.8, 0.02 * ymax)
                    va = "bottom"
                ax.text(bar.get_x() + bar.get_width() / 2, y_txt,
                        fmt, ha="center", va=va, fontsize=6.9, fontweight="bold")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=7.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.1, loc="left")
        if "pct" in col:
            ax.axhline(0.0, color="#1F2933", lw=0.8)
            ax.set_ylim(-3.5, ymax * 1.18)
        elif col == "explained_variance_mean":
            ax.set_ylim(0, min(1.09, ymax * 1.13))
        elif col == "top1_agreement_mean":
            ax.set_ylim(0, 1.03)
        else:
            ax.set_ylim(0, ymax * 1.18)
        ax.grid(axis="y", alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.95), ncol=3, frameon=True, framealpha=0.95, fontsize=8.0)
    fig.suptitle(
        "Path B Stage 2: Paired Behavioral Fidelity on Non-Reserved s1a70_test Cohorts\n"
        "(Distinguishing Residue-Only [2:-2] vs Full-Sequence [0..L+3] Patching Policies)",
        fontsize=10.8, fontweight="bold", y=0.995,
    )
    return _save_png(fig, fig_dir / "04_stage2_behavioral_fidelity_id_vs_ood.png")


def generate_path_b_stage2_figures(
    summary_dir: Path = Path("results/summaries/path_b_id_protease_sae"),
    fig_dir: Path = Path("figures/path_b_id_protease_sae"),
) -> dict[str, Any]:
    _configure_style()
    traj_df = pd.read_csv(summary_dir / "stage2_training_trajectory.csv")
    dict_df = pd.read_csv(summary_dir / "stage2_dictionary_and_normalization_comparison.csv")
    fid_df = pd.read_csv(summary_dir / "stage2_behavioral_fidelity_comparison.csv")
    p3 = make_figure_3_training_convergence(traj_df, dict_df, fig_dir)
    p4 = make_figure_4_behavioral_fidelity_id_vs_ood(fid_df, fig_dir)
    return {"figures": [str(p3), str(p4)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/path_b_id_protease_sae"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/path_b_id_protease_sae"))
    args = p.parse_args()
    out = generate_path_b_stage2_figures(args.summary_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
