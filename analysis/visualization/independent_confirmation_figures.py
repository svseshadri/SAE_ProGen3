"""Publication-quality PNG-only (300 DPI) figures for Milestones 3A (Gate W) & 3B (Prospective Bio Confirmation).

Reads directly from compact canonical summaries in
results/summaries/independent_confirmation/ and exports PNG only under
figures/independent_confirmation/.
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


def make_figure_1_gate_w_behavioral_confirmation(
    gw_df: pd.DataFrame,
    manifest: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 1: Pre-registered one-shot Gate W independent behavioral confirmation on 368 reserved clusters."""
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.2))
    fig.subplots_adjust(wspace=0.25, hspace=0.45, top=0.88, bottom=0.10)

    seeds = ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
    models_a = ["trial_140_ood_benign"] + seeds + ["m2a_s1a10_3seed_mean"]
    lbls_a = ["Frozen\nTrial 140", "10% S1A\nSeed 42", "10% S1A\nSeed 137", "10% S1A\nSeed 256", "3-Seed\nMean±SD"]

    # Panel A: Full-sequence [0..L+3] CW Relative ΔNLL (%) on reserved_final_cohort_368 & reserved_clusters_726
    ax = axes[0, 0]
    s368 = gw_df[(gw_df["cohort"] == "reserved_final_cohort_368") & (gw_df["patch_mode"] == "full_sequence_patch")].set_index("model")
    s726 = gw_df[(gw_df["cohort"] == "reserved_clusters_726") & (gw_df["patch_mode"] == "full_sequence_patch")].set_index("model")
    x = np.arange(len(models_a))
    w = 0.36
    v368 = [float(s368.loc[m, "rel_delta_nll_pct_cw_mean"]) for m in models_a]
    v726 = [float(s726.loc[m, "rel_delta_nll_pct_cw_mean"]) for m in models_a]
    sd368 = float(s368.loc["m2a_s1a10_3seed_sd", "rel_delta_nll_pct_cw_mean"])
    sd726 = float(s726.loc["m2a_s1a10_3seed_sd", "rel_delta_nll_pct_cw_mean"])
    e368 = [0.0, 0.0, 0.0, 0.0, sd368]
    e726 = [0.0, 0.0, 0.0, 0.0, sd726]

    b1 = ax.bar(x - w / 2, v368, width=w, color="#003087", yerr=e368, capsize=3, label="final_cohort.csv (368 reps, 368 clu)")
    b2 = ax.bar(x + w / 2, v726, width=w, color="#009E73", yerr=e726, capsize=3, label="Full Cluster Expansion (726 seqs, 368 clu, CW)")
    ax.axhline(5.0, color="#B91C1C", ls="--", lw=1.0, label="Strict Gate Q Ref. (<5.0%, Unmet)")
    for bars, vals, errs in [(b1, v368, e368), (b2, v726, e726)]:
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.14, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_a, fontsize=7.3)
    ax.set_ylabel("Cluster-Weighted Rel. ΔNLL (%) [0..L+3]")
    ax.set_title(
        f"A. One-Shot Gate W Behavioral Fidelity (Full [0..L+3])\n368-Rep Mean: {v368[-1]:.2f}% ± {sd368:.2f} pp vs Trial 140 {v368[0]:.2f}%",
        fontsize=8.6, loc="left",
    )
    ax.set_ylim(0.0, max(max(v368), max(v726)) * 1.24)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Paired ID - OOD Cluster-Bootstrap 95% CIs (B=2,000 over 368 clusters) on Rel ΔNLL (pp)
    ax = axes[0, 1]
    y_pos = np.arange(len(seeds))
    dy = 0.15
    for idx_c, (sub_df, lbl, col, off) in enumerate([
        (s368, "final_cohort.csv (368 reps)", "#003087", +dy),
        (s726, "Expanded 726 seqs (368 clu, CW)", "#009E73", -dy),
    ]):
        pts = [float(sub_df.loc[m, "paired_delta_rel_nll_cw"]) for m in seeds]
        los = [pts[i] - float(sub_df.loc[seeds[i], "paired_delta_rel_nll_cw_ci_low"]) for i in range(len(seeds))]
        his = [float(sub_df.loc[seeds[i], "paired_delta_rel_nll_cw_ci_high"]) - pts[i] for i in range(len(seeds))]
        ax.errorbar(pts, y_pos + off, xerr=[los, his], fmt="o", color=col, capsize=4, lw=1.6, ms=6.2, label=lbl)
        for i, p in enumerate(pts):
            ax.text(p, y_pos[i] + off + 0.06, f"{p:+.2f} pp", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)
    ax.axvline(0.0, color="#1F2933", ls="--", lw=1.0, label="Superiority Boundary (0.0 pp)")
    ax.axvline(0.50, color="#B91C1C", ls=":", lw=1.1, label="Pre-Registered Non-Inferiority (+0.50 pp)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["Seed 42\nvs Trial 140", "Seed 137\nvs Trial 140", "Seed 256\nvs Trial 140"], fontsize=7.6)
    ax.set_xlabel("Paired Δ Rel. NLL Degradation (ID − Trial 140, pp; lower is better)")
    ax.set_title(
        "B. Paired Cluster-Bootstrap 95% CIs (B=2,000, 368 Clusters)\n3/3 Non-Inferior | 3/3 Point-Beat | 2/3 Strict CI Superiority",
        fontsize=8.6, loc="left",
    )
    ax.set_xlim(-0.88, 0.65)
    ax.set_ylim(-0.65, 2.65)
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.95)
    ax.grid(axis="x", alpha=0.25, ls=":")

    # Panel C: Special-Token Invariance (Full [0..L+3] vs Residue [2:-2]) & KL / Top-1 on reserved_final_cohort_368
    ax = axes[1, 0]
    r368 = gw_df[(gw_df["cohort"] == "reserved_final_cohort_368") & (gw_df["patch_mode"] == "residue_only_patch")].set_index("model")
    drifts = [
        abs(float(s368.loc[m, "rel_delta_nll_pct_cw_mean"]) - float(r368.loc[m, "rel_delta_nll_pct_cw_mean"]))
        for m in ["trial_140_ood_benign"] + seeds
    ]
    kls = [float(s368.loc[m, "kl_cw_mean"]) for m in ["trial_140_ood_benign"] + seeds]
    xc = np.arange(4)
    lbls_c = ["Frozen\nTrial 140", "10% S1A\nSeed 42", "10% S1A\nSeed 137", "10% S1A\nSeed 256"]
    b_kl = ax.bar(xc - w / 2, kls, width=w, color="#003087", label="Reserved Benign KL (Full [0..L+3])")
    b_dr = ax.bar(xc + w / 2, drifts, width=w, color="#E69F00", label="|Full − Residue| Drift (pp; Gate ≤0.10)")
    ax.axhline(0.10, color="#B91C1C", ls="--", lw=0.95, label="Special-Token Invariance Gate (0.10 pp)")
    ax.axhline(0.05, color="#475569", ls=":", lw=0.95, label="Strict Gate Q KL Target (0.05, Unmet)")
    for bar, v in zip(b_kl, kls):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    for bar, v in zip(b_dr, drifts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls_c, fontsize=7.5)
    ax.set_ylabel("KL Divergence (nats) / Special-Token Drift (pp)")
    ax.set_title(
        f"C. Reserved KL & Special-Token Invariance (368 Reps)\nMax Drift = {max(drifts[1:]):.4f} pp (PASS ≤0.10) | KL = {np.mean(kls[1:]):.4f} vs {kls[0]:.4f}",
        fontsize=8.6, loc="left",
    )
    ax.set_ylim(0.0, 0.195)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel D: Held-Out Reserved Dictionary Utilization (%) & Effective Diversity (D_eff)
    ax = axes[1, 1]
    u368 = [100.0 * float(s368.loc[m, "heldout_utilization"]) for m in models_a]
    u726 = [100.0 * float(s726.loc[m, "heldout_utilization"]) for m in models_a]
    deff = [float(s368.loc[m, "heldout_inv_simpson_d_eff"]) for m in models_a]
    b1 = ax.bar(x - w / 2, u368, width=w, color="#003087", label="Utilization % (368 Reps, 97k tok)")
    b2 = ax.bar(x + w / 2, u726, width=w, color="#009E73", label="Utilization % (726 Seqs, 194k tok)")
    for bars, vals in [(b1, u368), (b2, u726)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v - 1.5, f"{v:.2f}%", ha="center", va="top", fontsize=6.3, fontweight="bold", color="white", rotation=90)
    ax2 = ax.twinx()
    ax2.plot(x, deff, color="#D55E00", marker="D", lw=1.8, ms=5.5, label="Inv-Simpson D_eff (368 Reps)")
    for i, d_v in enumerate(deff):
        ax2.text(
            x[i], d_v - 48, f"{d_v:.0f}", ha="center", va="top", fontsize=6.4, fontweight="bold",
            color="#B44D00", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#D55E00", alpha=0.94, lw=0.6),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_a, fontsize=7.3)
    ax.set_ylabel("Held-Out Reserved Dictionary Utilization (%)")
    ax2.set_ylabel("Inverse-Simpson Effective Dict. Size (D_eff)", color="#D55E00")
    ax.set_ylim(80.0, 104.5)
    ax2.set_ylim(1250, 2200)
    ax.set_title(
        f"D. Reserved Cohort Dictionary Health\n3-Seed Util: {u368[-1]:.3f}% (vs Trial 140 {u368[0]:.2f}%) | D_eff: {deff[-1]:.0f} vs {deff[0]:.0f}",
        fontsize=8.6, loc="left",
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.6, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    inv = manifest["scientific_invariants"]
    fig.suptitle(
        "Milestone 3A: Pre-Registered One-Shot Gate W Independent Behavioral Confirmation (368 Reserved Clusters / 726 Sequences)\n"
        f"Invariants: Identity Δ={inv['identity_patch_max_abs_logit_diff']:.1f} | Additive Zero-Delta Δ={inv['additive_zero_delta_max_abs_logit_diff']:.1f} | "
        "Zero Train/Test Overlap | All 9 Protected Artifacts SHA-256 Verified",
        fontsize=9.8, fontweight="bold", y=0.98,
    )
    return _save_png(fig, fig_dir / "01_gate_w_behavioral_confirmation.png")


def make_figure_2_prospective_bio_confirmation(
    bio_df: pd.DataFrame,
    audit: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 2: Prospective independent Swiss-Prot biological confirmation using frozen Milestone 2B latents."""
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.4))
    fig.subplots_adjust(wspace=0.24, hspace=0.47, top=0.88, bottom=0.10)

    seeds = ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
    w = 0.36

    # Panel A: Tier-1 Frozen 1-AA Catalytic His & Ser Localization (CW-AUPRC)
    ax = axes[0, 0]
    models_a = ["trial_140_ood_benign", "random_32k_s1a10_norm_5seed"] + seeds + ["m2a_s1a10_3seed_mean"]
    lbls_a = ["Frozen\nTrial 140", "Random 32K\n(10% norm)", "Seed 42\n(Frozen)", "Seed 137\n(Frozen)", "Seed 256\n(Frozen)", "3-Seed\nMean±SD"]
    sh = bio_df[(bio_df["benchmark"] == "tier1_catalytic_1aa_frozen") & (bio_df["task"] == "act_site_his_exact")].set_index("model")
    ss = bio_df[(bio_df["benchmark"] == "tier1_catalytic_1aa_frozen") & (bio_df["task"] == "act_site_ser_exact")].set_index("model")
    xa = np.arange(len(models_a))
    vh = [float(sh.loc[m, "primary_value"]) for m in models_a]
    vs = [float(ss.loc[m, "primary_value"]) for m in models_a]
    sdh = float(sh.loc["m2a_s1a10_3seed_sd", "primary_value"])
    sds = float(ss.loc["m2a_s1a10_3seed_sd", "primary_value"])
    eh = [0.0] * (len(models_a) - 1) + [sdh]
    es = [0.0] * (len(models_a) - 1) + [sds]

    b1 = ax.bar(xa - w / 2, vh, width=w, color="#003087", yerr=eh, capsize=2.5, label="Frozen 1-AA Catalytic His")
    b2 = ax.bar(xa + w / 2, vs, width=w, color="#009E73", yerr=es, capsize=2.5, label="Frozen 1-AA Catalytic Ser")
    for bars, vals, errs in [(b1, vh, eh), (b2, vs, es)]:
        for bar, v, e in zip(bars, vals, errs):
            cx = bar.get_x() + bar.get_width() / 2
            if v >= 0.85:
                ax.text(cx, v - 0.04, f"{v:.3f}", ha="center", va="top", fontsize=6.4, fontweight="bold", color="white", rotation=90)
            else:
                ax.text(cx, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0F172A")
    ax.set_xticks(xa)
    ax.set_xticklabels(lbls_a, fontsize=7.0)
    ax.set_ylabel("Prospective Out-of-Sample Token CW-AUPRC")
    n_hc = int(sh.loc["m2a_s1a10_seed42", "n_clusters"])
    n_sc = int(ss.loc["m2a_s1a10_seed42", "n_clusters"])
    ax.set_title(
        f"A. Tier-1 Frozen 1-AA Catalytic Localization (0% Prior Overlap)\nHis ({n_hc} clu): {vh[-1]:.3f} ± {sdh:.3f} | Ser ({n_sc} clu): {vs[-1]:.3f} ± {sds:.3f}",
        fontsize=8.5, loc="left",
    )
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Tier-1/2 Structural S1-Pocket Anchors — S1A vs S8/BG Firing & Loop-Shifted Offset Diagnostic
    ax = axes[0, 1]
    st_df = bio_df[bio_df["benchmark"] == "tier1_2_s1_pocket_structural_anchor_frozen"]
    sv = st_df[st_df["task"] == "s1_pocket_val213_entry_p14"].set_index("model")
    spg = st_df[st_df["task"] == "s1_pocket_wall_pgvy_p31"].set_index("model")

    def _parse_kv(s: str) -> dict[str, float]:
        out_d = {}
        for part in str(s).split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                try:
                    out_d[k] = float(v)
                except ValueError:
                    pass
        return out_d

    models_b = seeds
    lbls_b = ["Seed 42\n(z[26540]/z[5741])", "Seed 137\n(z[6413]/z[24707])", "Seed 256\n(z[11279]/z[31048])"]
    xb = np.arange(len(models_b))
    val_s1a = [_parse_kv(sv.loc[m, "extra_info"])["s1a_fire"] for m in models_b]
    val_s8 = [_parse_kv(sv.loc[m, "extra_info"])["s8_fire"] for m in models_b]
    val_bg = [_parse_kv(sv.loc[m, "extra_info"])["bg_fire"] for m in models_b]
    val_w1 = [float(sv.loc[m, "secondary_sw_value"]) for m in models_b]  # within ±1 AA of +14 (med=+15!)
    pg_s1a = [_parse_kv(spg.loc[m, "extra_info"])["s1a_fire"] for m in models_b]

    w4 = 0.19
    b1 = ax.bar(xb - 1.5 * w4, val_s1a, width=w4, color="#003087", label="Val213 S1A Firing (med off=+15)")
    b2 = ax.bar(xb - 0.5 * w4, val_w1, width=w4, color="#56B4E9", label="Val213 Within ±1 AA of +14")
    b3 = ax.bar(xb + 0.5 * w4, val_s8, width=w4, color="#B91C1C", label="Val213 S8 Firing (Off-Target)")
    b4 = ax.bar(xb + 1.5 * w4, pg_s1a, width=w4, color="#009E73", label="PGVY S1A Firing (med off=+35)")
    for bars, vals in [(b1, val_s1a), (b2, val_w1), (b3, val_s8), (b4, pg_s1a)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=7.0)
    ax.set_ylabel("Firing Rate / ±1 AA Offset Accuracy")
    ax.set_title(
        "B. Frozen Pocket Anchors: High S1A Selectivity, Loop-Shifted Offsets\n"
        "Longer Swiss-Prot S1A (396 AA) shift median +14→+15 & +31→+35 (exact=2.3%)",
        fontsize=8.3, loc="left",
    )
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.94, ncol=2)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel C: Frozen k=8 EC S1-Pocket Circuits Out-of-Sample CW-AUROC
    ax = axes[1, 0]
    ec_df = bio_df[bio_df["benchmark"] == "frozen_k8_s1_pocket_circuit"]
    ec_tasks = list(ec_df["task"].unique())
    if ec_tasks:
        xc = np.arange(len(models_a))
        task_colors = ["#003087", "#E69F00"]
        task_nice = {
            "within_s1a_ec_trypsin_vs_chymotrypsin": "Tryp vs Chym (3.4.21.4 vs .1)",
            "within_s1a_ec_basic_vs_hydrophobic_s1": "Basic vs Hyd S1 (.4/.35 vs .1/.36)",
        }
        bw = 0.36 if len(ec_tasks) == 2 else 0.52
        offsets = [-bw / 2, +bw / 2] if len(ec_tasks) == 2 else [0.0]
        title_parts = []
        for t_i, tname in enumerate(ec_tasks):
            sub_t = ec_df[ec_df["task"] == tname].set_index("model")
            vals = [float(sub_t.loc[m, "primary_value"]) for m in models_a]
            sd_t = float(sub_t.loc["m2a_s1a10_3seed_sd", "primary_value"])
            errs = [0.0] * (len(models_a) - 1) + [sd_t]
            geff = float(sub_t.loc["m2a_s1a10_seed42", "kish_g_eff"])
            n_clu_ec = int(sub_t.loc["m2a_s1a10_seed42", "n_clusters"])
            bars = ax.bar(xc + offsets[t_i], vals, width=bw, color=task_colors[t_i], yerr=errs, capsize=2.5,
                          label=f"{task_nice.get(tname, tname)} ({n_clu_ec} clu, G_eff={geff:.1f})")
            for bar, v, e in zip(bars, vals, errs):
                ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
            short_t = "Tryp vs Chym" if "trypsin" in tname else "Basic vs Hyd S1"
            title_parts.append(f"{short_t}: {vals[-1]:.3f}±{sd_t:.3f}")
        ax.axhline(0.50, color="#64748B", ls="--", lw=0.9, label="Chance (0.50)")
        ax.set_xticks(xc)
        ax.set_xticklabels(lbls_a, fontsize=7.0)
        ax.set_ylabel("Frozen Out-of-Sample CW-AUROC")
        ax.set_ylim(0.30, 1.12)
        ax.set_title("C. Frozen Discovery k=8 EC Circuits Out-of-Sample\n" + " | ".join(title_parts), fontsize=8.3, loc="left")
        ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.94)
        ax.grid(axis="y", alpha=0.25, ls=":")
    else:
        ax.text(0.5, 0.5, "Insufficient prospective Swiss-Prot EC support\nafter strict 70%-ID anti-leakage filtering", ha="center", va="center", fontsize=9.0)
        ax.set_title("C. Frozen Discovery k=8 EC Circuits Out-of-Sample", fontsize=8.5, loc="left")

    # Panel D: Frozen <1% BG Natural z>0 Sparse Specificity (S1A vs Reviewed BG & S1A vs S8 Subtilisin)
    ax = axes[1, 1]
    sp_df = bio_df[bio_df["benchmark"] == "frozen_lt1pct_bg_sparse_specificity"]
    s_bg = sp_df[sp_df["task"] == "prospective_s1a_vs_reviewed_bg"].set_index("model")
    s_s8 = sp_df[sp_df["task"] == "prospective_s1a_vs_s8_subtilisin"].set_index("model")
    xd = np.arange(len(models_a))
    vbg = [float(s_bg.loc[m, "primary_value"]) for m in models_a]
    vs8 = [float(s_s8.loc[m, "primary_value"]) for m in models_a]
    sdbg = float(s_bg.loc["m2a_s1a10_3seed_sd", "primary_value"])
    sds8 = float(s_s8.loc["m2a_s1a10_3seed_sd", "primary_value"])
    ebg = [0.0] * (len(models_a) - 1) + [sdbg]
    es8 = [0.0] * (len(models_a) - 1) + [sds8]

    b1 = ax.bar(xd - w / 2, vbg, width=w, color="#003087", yerr=ebg, capsize=2.5, label="Prospective S1A vs Reviewed BG (z > 0)")
    b2 = ax.bar(xd + w / 2, vs8, width=w, color="#009E73", yerr=es8, capsize=2.5, label="Prospective S1A vs S8 Subtilisin (z > 0)")
    for bars, vals, errs in [(b1, vbg, ebg), (b2, vs8, es8)]:
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(lbls_a, fontsize=7.0)
    ax.set_ylabel("Out-of-Sample Natural z>0 CW-F1 (Frozen Latents)")
    ax.set_title(
        f"D. Frozen <1% BG Sparse Specificity (Zero Re-Selection)\nvs Rev. BG: {vbg[-1]:.3f} ± {sdbg:.3f} | vs S8: {vs8[-1]:.3f} ± {sds8:.3f}",
        fontsize=8.5, loc="left",
    )
    ax.set_ylim(0.0, 1.14)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    s1a_aud = audit["s1a_annotation_support"]
    bg_aud = audit["anti_leakage_audit"]["bg_length_matched"]
    s8_aud = audit["anti_leakage_audit"]["s8_swissprot"]
    fig.suptitle(
        "Milestone 3B: Prospective Independent Biological Confirmation on Zero-Overlap UniProtKB/Swiss-Prot Proteases\n"
        f"S1A: {s1a_aud['n_s1a_sequences']} seqs ({s1a_aud['n_s1a_clusters_70id']} clu, G_eff={s1a_aud['s1a_kish_g_eff']:.1f}) | "
        f"S8: {s8_aud['n_surviving_sequences']} seqs ({s8_aud['n_surviving_clusters_70id']} clu) | "
        f"Matched BG: {bg_aud['n_sequences']} seqs (|SMD_len|={abs(bg_aud['smd_length_s1a_vs_bg']):.3f}) | 0% 70%-ID Prior Overlap",
        fontsize=9.5, fontweight="bold", y=0.98,
    )
    return _save_png(fig, fig_dir / "02_prospective_bio_confirmation_frozen_latents.png")


def generate_independent_confirmation_figures(
    summary_dir: Path = Path("results/summaries/independent_confirmation"),
    fig_dir: Path = Path("figures/independent_confirmation"),
) -> dict[str, Any]:
    _configure_style()
    gw_df = pd.read_csv(summary_dir / "gate_w_behavioral_confirmation.csv")
    gw_manifest = json.loads((summary_dir / "experiment_manifest_gate_w.json").read_text())
    bio_df = pd.read_csv(summary_dir / "prospective_bio_confirmation.csv")
    bio_audit = json.loads((summary_dir / "prospective_cohort_audit.json").read_text())
    p1 = make_figure_1_gate_w_behavioral_confirmation(gw_df, gw_manifest, fig_dir)
    p2 = make_figure_2_prospective_bio_confirmation(bio_df, bio_audit, fig_dir)
    return {"figures": [str(p1), str(p2)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/independent_confirmation"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/independent_confirmation"))
    args = p.parse_args()
    print(json.dumps(generate_independent_confirmation_figures(args.summary_dir, args.fig_dir), indent=2))


if __name__ == "__main__":
    main()
