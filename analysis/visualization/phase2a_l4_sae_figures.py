"""Publication figure generator for Phase 2A: Layer 4 TopKSAE Training & M3B Screen.

Generates PNG-only (>=300 DPI) multi-panel figure:
  figures/phase2a_l4_sae/01_l4_sae_training_and_m3b_screen.png

Panels:
  A. Training & validation FVU / Explained Variance (R^2) trajectory (0..268.4M tokens)
  B. Dead-latent fraction & cumulative dictionary utilization trajectory (AuxK revival)
  C. Downstream behavioral & reconstruction fidelity: Layer 4 vs. Layer 6 (seed 137)
  D. Fast M3B Tryp-vs-Chym (D189 vs S/G/M/A189, Cutpoint 2 pos 184-195) volcano & top S1A screen
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/phase2a_l4_sae")
LOCAL_DIR = Path("results/20261226/phase2a_l4_sae")
FIG_OUT = Path("figures/phase2a_l4_sae/01_l4_sae_training_and_m3b_screen.png")


def generate_phase2a_figure(
    summary_dir: Path = SUMMARY_DIR,
    local_dir: Path = LOCAL_DIR,
    out_path: Path = FIG_OUT,
) -> Path:
    metrics_df = pd.read_csv(summary_dir / "l4_sae_training_metrics.csv")
    scorecard = json.loads((summary_dir / "l4_sae_fidelity_scorecard.json").read_text())
    cands_df = pd.read_csv(summary_dir / "l4_m3b_s1a_top_candidates.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.90, bottom=0.08, left=0.07, right=0.97)

    tok_m = metrics_df["tokens_processed"].to_numpy() / 1e6

    # -------------------------------------------------------------------------
    # Panel A: Training & Validation FVU / R^2
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    ax.plot(
        tok_m,
        metrics_df["train_fvu_approx"],
        color="#2563EB",
        lw=1.8,
        alpha=0.85,
        label="Train Batch Norm MSE (~FVU)",
    )
    val_mask = metrics_df["val_fvu"].notna()
    if val_mask.any():
        ax.plot(
            tok_m[val_mask],
            metrics_df.loc[val_mask, "val_fvu"],
            "o-",
            color="#DC2626",
            lw=1.8,
            ms=5,
            label="Val Monitor FVU",
        )
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel("Fraction Variance Unexplained (FVU)")
    ax.set_title("A. Layer 4 TopKSAE Reconstruction Convergence")
    ax.grid(True, alpha=0.25, ls="--")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    if val_mask.any():
        ax2.plot(
            tok_m[val_mask],
            metrics_df.loc[val_mask, "val_r2"],
            "s--",
            color="#059669",
            lw=1.6,
            ms=4.5,
            label="Val Explained Variance (R²)",
        )
    ax2.set_ylabel("Explained Variance (R²)", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    ax2.set_ylim(0.5, 1.01)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel B: Dead-Latent Rate & Utilization (AuxK Revival)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    dead_pct = 100.0 * metrics_df["dead_latent_fraction_auxk"].to_numpy()
    util_pct = 100.0 * metrics_df["training_dictionary_utilization"].to_numpy()
    ax.plot(tok_m, dead_pct, color="#D97706", lw=1.8, label="AuxK Dead Latents (%)")
    ax.axhline(1.0, color="#991B1B", ls=":", lw=1.2, label="1.0% Dead Target")
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel("Dead Latents (% of 32,768)", color="#B45309")
    ax.tick_params(axis="y", labelcolor="#B45309")
    ax.set_title("B. Dictionary Utilization & AuxK Dead-Latent Revival")
    ax.grid(True, alpha=0.25, ls="--")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(tok_m, util_pct, color="#4F46E5", lw=1.8, alpha=0.9, label="Cumulative Utilization (%)")
    ax2.set_ylabel("Cumulative Utilization (%)", color="#4F46E5")
    ax2.tick_params(axis="y", labelcolor="#4F46E5")
    ax2.set_ylim(75, 101.5)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel C: Layer 4 vs Layer 6 (seed 137) Downstream Fidelity
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    s1a_l4 = scorecard["cohorts"]["s1a_val_256"]["full_sequence_patch"]
    ben_l4 = scorecard["cohorts"]["benign_val_256"]["full_sequence_patch"]
    s1a_l6 = s1a_l4["layer6_seed137_reference"]
    ben_l6 = ben_l4["layer6_seed137_reference"]

    metric_labels = [
        "S1A R²",
        "S1A Cosine",
        "S1A Top-1",
        "Benign R²",
        "Benign Cosine",
        "Benign Top-1",
    ]
    l4_vals = [
        s1a_l4["explained_variance_mean"],
        s1a_l4["reconstruction_cosine_mean"],
        s1a_l4["top1_agreement_mean"],
        ben_l4["explained_variance_mean"],
        ben_l4["reconstruction_cosine_mean"],
        ben_l4["top1_agreement_mean"],
    ]
    l6_vals = [
        s1a_l6.get("explained_variance_mean", np.nan),
        s1a_l6.get("reconstruction_cosine_mean", np.nan),
        s1a_l6.get("top1_agreement_mean", np.nan),
        ben_l6.get("explained_variance_mean", np.nan),
        ben_l6.get("reconstruction_cosine_mean", np.nan),
        ben_l6.get("top1_agreement_mean", np.nan),
    ]
    x = np.arange(len(metric_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, l4_vals, width=w, color="#0284C7", label="Layer 4 (seed 137)")
    b2 = ax.bar(x + w / 2, l6_vals, width=w, color="#64748B", label="Layer 6 (seed 137 ref)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.008,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0.60, 1.11)
    ax.set_ylabel("Score (Higher = Better)")
    ax.set_title("C. Downstream Fidelity: Layer 4 vs. Layer 6 (Full-Seq Patch)")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True, facecolor="white")

    ce_note = (
        f"L4 CE Recovered: S1A={100*s1a_l4['ce_loss_recovered_corpus']:.1f}%, "
        f"Benign={100*ben_l4['ce_loss_recovered_corpus']:.1f}%\n"
        f"L4 ΔNLL: S1A={s1a_l4['delta_nll_mean']:+.4f} (L6: {s1a_l6.get('delta_nll_mean', float('nan')):+.4f}), "
        f"Benign={ben_l4['delta_nll_mean']:+.4f} (L6: {ben_l6.get('delta_nll_mean', float('nan')):+.4f})"
    )
    ax.text(
        0.02,
        0.03,
        ce_note,
        transform=ax.transAxes,
        fontsize=7.6,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # -------------------------------------------------------------------------
    # Panel D: M3B Tryp-vs-Chym Volcano (D189 vs S/G/M/A189 at Cutpoint 2)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    npz_path = local_dir / "l4_m3b_screen_arrays.npz"
    if npz_path.exists():
        arr = np.load(npz_path)
        r_all = arr["d189_r"]
        q_all = arr["d189_q"]
        valid = np.isfinite(r_all) & np.isfinite(q_all) & (q_all > 0)
        y_neglog = -np.log10(np.clip(q_all[valid], 1e-300, 1.0))
        r_v = r_all[valid]
        sig = q_all[valid] < 0.05
        ax.scatter(r_v[~sig], y_neglog[~sig], s=6, alpha=0.25, color="#94A3B8", edgecolors="none", label="q >= 0.05")
        ax.scatter(
            r_v[sig & (r_v > 0)],
            y_neglog[sig & (r_v > 0)],
            s=14,
            alpha=0.80,
            color="#2563EB",
            edgecolors="none",
            label="D189 Trypsin-enriched (q < 0.05)",
        )
        ax.scatter(
            r_v[sig & (r_v < 0)],
            y_neglog[sig & (r_v < 0)],
            s=14,
            alpha=0.80,
            color="#DC2626",
            edgecolors="none",
            label="S/G/M/A189 Chym-enriched (q < 0.05)",
        )
    else:
        r_v = cands_df["d189_vs_sgma189_r"].to_numpy()
        q_v = cands_df["d189_vs_sgma189_q_bh"].to_numpy()
        ax.scatter(r_v, -np.log10(np.clip(q_v, 1e-300, 1.0)), s=24, color="#2563EB")

    ax.axhline(-np.log10(0.05), color="#475569", ls="--", lw=1.0)
    # Annotate top 5 Tryp-vs-Chym candidates with non-overlapping right-side callouts
    top_tc = cands_df[cands_df["selection_category"] == "top_tryp_vs_chym_active_site"].head(5)
    y_targets = [10.8, 9.5, 8.3, 7.1, 5.9]
    for idx_i, (_, row) in enumerate(top_tc.iterrows()):
        rv = float(row["d189_vs_sgma189_r"])
        qv = max(float(row["d189_vs_sgma189_q_bh"]), 1e-300)
        yv = -np.log10(qv)
        ax.annotate(
            f"z[{int(row['latent_id'])}] (pos {int(row['modal_peak_chym_pos_184_195'])})",
            xy=(rv, yv),
            xytext=(rv + 0.14, y_targets[idx_i]),
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7),
        )

    m3b_meta = scorecard["m3b_screen"]
    ax.set_xlim(-0.72, 0.56)
    ax.set_ylim(-0.4, 11.8)
    ax.set_xlabel("Point-Biserial r (D189 Trypsin vs. S/G/M/A189 Chymotrypsin)")
    ax.set_ylabel("-log10(BH-FDR q-value)")
    ax.set_title("D. M3B Layer 4 Active-Site Screen (Cutpoint 2, pos 184–195)")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax.text(
        0.98,
        0.04,
        (
            f"M3B S1A: n={m3b_meta['n_s1a']} (D189={m3b_meta['n_d189_trypsin']}, "
            f"S/G/M/A189={m3b_meta['n_sgma189_chymotrypsin']})\n"
            f"S1A AUROC>=0.90: {m3b_meta['n_s1a_auroc_ge_090']} latents | "
            f"D189 q<0.05: {m3b_meta['n_d189_significant_q05']} latents"
        ),
        transform=ax.transAxes,
        fontsize=7.5,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    fig.suptitle(
        "Phase 2A: ProGen-3 Layer 4 TopKSAE (seed 137, 32K-D, TopK=32, AuxK) — Training, Fidelity & M3B Screen",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_phase2a_figure()
    print(f"Saved figure to {p}")
