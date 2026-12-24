"""Publication-quality PNG-only (300 DPI) figures for Pre-Milestone 4 Protease Feature Atlas (Stage 1).

Reads directly from compact canonical summaries in
results/summaries/protease_feature_atlas/ and exports PNG only under
figures/protease_feature_atlas/.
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


def make_figure_1_atlas_and_control_discovery(
    atlas_df: pd.DataFrame,
    ctrl_df: pd.DataFrame,
    audit: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 1: 32K spatial scope, anti-triviality funnel, and Learned vs Control unique concept discovery."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.4))
    fig.subplots_adjust(wspace=0.25, hspace=0.45, top=0.88, bottom=0.10)

    # Panel A: Spatial scope breakdown (non-trivial vs trivial) across all 32,768 latents
    ax = axes[0, 0]
    scopes = ["local_1aa", "local_motif", "domain_span", "global_sequence", "dead"]
    scope_lbls = ["Local 1-AA\n(≤2 tok)", "Local Motif\n(3–15 tok)", "Domain Span\n(16–80 tok)", "Global Seq\n(>80 tok)", "Dead\n(0 fire)"]
    nt_cnts = [int(((atlas_df["spatial_scope"] == s) & (~atlas_df["is_trivial_aa_or_pos"])).sum()) for s in scopes]
    tr_cnts = [int(((atlas_df["spatial_scope"] == s) & (atlas_df["is_trivial_aa_or_pos"])).sum()) for s in scopes]
    x = np.arange(len(scopes))
    ax.bar(x, nt_cnts, width=0.58, color="#003087", label="Non-Trivial Latents")
    ax.bar(x, tr_cnts, width=0.58, bottom=nt_cnts, color="#D55E00", label="Flagged Trivial (AA / Terminal)")
    for i, (nt, tr) in enumerate(zip(nt_cnts, tr_cnts)):
        tot = nt + tr
        ax.text(i, tot + 350, f"{tot:,}\n({tr} triv)", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(scope_lbls, fontsize=7.4)
    ax.set_ylabel("Number of Latents (Total = 32,768)")
    ax.set_title(
        f"A. Spatial Scope & Anti-Triviality Breakdown (seed 137)\n"
        f"Active: {audit['atlas_overview']['n_active_on_discovery']:,} | Trivial Flagged: {audit['atlas_overview']['n_trivial_aa_or_pos']:,} | Universal (≥0.50): {audit['atlas_overview']['n_seed_universal_ge_050']:,}",
        fontsize=8.4, loc="left",
    )
    ax.set_ylim(0, max(nt + tr for nt, tr in zip(nt_cnts, tr_cnts)) * 1.24)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Learned vs Matched Control Unique Non-Trivial Biological Concept Discovery
    ax = axes[0, 1]
    cdc = audit["control_discovery_comparison"]
    models_b = ["m2a_s1a10_seed137", "trial_140_ood_benign", "random_32k_s1a10_norm_seed1001"]
    lbls_b = ["m2a_s1a10\nSeed 137\n(Learned ID)", "Frozen Trial 140\nSeed 42\n(OOD Benign)", "Random 32K\n(10% Norm\nControl)"]
    res_rec = [int(cdc[m]["unique_residue_concepts_recovered"]) for m in models_b]
    prot_rec = [int(cdc[m]["unique_protein_function_concepts_recovered"]) for m in models_b]
    tot_bio = [int(cdc[m]["unique_nonclade_bio_concepts_recovered"]) for m in models_b]
    xb = np.arange(len(models_b))
    w = 0.48
    ax.bar(xb, res_rec, width=w, color="#003087", label="Residue / Landmark Concepts (CW-F1 ≥ 0.30, q < 0.01)")
    ax.bar(xb, prot_rec, width=w, bottom=res_rec, color="#009E73", label="Protein-Function Concepts (Non-Clade)")
    for i, (r, p, t) in enumerate(zip(res_rec, prot_rec, tot_bio)):
        ax.text(i, t + 0.5, f"{t} total\n({r} res + {p} prot)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=7.6)
    ax.set_ylabel("Unique Non-Trivial Bio Concepts Recovered")
    ratio = cdc["learned_vs_random_bio_concept_ratio"]
    ax.set_title(
        f"B. Learned vs. Control Unique Concept Discovery\n"
        f"Seed 137 ({tot_bio[0]}) vs Random 32K ({tot_bio[2]}): {ratio:.2f}× Ratio | Shuffled Null FDR = {cdc['m2a_s1a10_seed137']['shuffled_null_fdr']:.4f}",
        fontsize=8.4, loc="left",
    )
    ax.set_ylim(0, max(max(tot_bio), 1) * 1.32 + 2)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel C: Per-Concept Best Non-Trivial CW-F1 Comparison (Key Residue Landmarks & UniProt ft_*)
    ax = axes[1, 0]
    key_concepts = [
        ("s1a_catalytic_his57", "S1A His57"),
        ("s1a_catalytic_asp102", "S1A Asp102"),
        ("s1a_catalytic_ser195", "S1A Ser195"),
        ("s1a_oxyanion_hole_g193_d194", "Oxyanion G193"),
        ("s1a_pocket_val213", "Val213 (+14)"),
        ("s1a_pocket_swg216", "SWG216"),
        ("s1a_pocket_pgvy228", "PGVY228"),
        ("s1a_disulfide_c42_c58", "Cys42–58"),
        ("s1a_disulfide_c191_c220", "Cys191–220"),
        ("s8_catalytic_triad_any", "S8 Triad"),
        ("ft_act_site", "UniProt ACT_SITE"),
        ("ft_disulfid", "UniProt DISULFID"),
    ]
    avail_c = set(ctrl_df["concept"])
    key_concepts = [(c, lbl) for c, lbl in key_concepts if c in avail_c]
    xc = np.arange(len(key_concepts))
    wc = 0.27
    m_styles = [
        ("m2a_s1a10_seed137", "Seed 137 (ID)", "#003087", -wc),
        ("trial_140_ood_benign", "Trial 140 (OOD)", "#E69F00", 0.0),
        ("random_32k_s1a10_norm_seed1001", "Random 32K (10% norm)", "#94A3B8", +wc),
    ]
    for mkey, mlbl, mcol, xoff in m_styles:
        sub = ctrl_df[ctrl_df["model"] == mkey].set_index("concept")
        vals = [float(sub.loc[c, "best_cw_f1"]) if c in sub.index else 0.0 for c, _ in key_concepts]
        ax.bar(xc + xoff, vals, width=wc, color=mcol, label=mlbl)
    ax.axhline(0.30, color="#B91C1C", ls="--", lw=0.95, label="Discovery Threshold (CW-F1 ≥ 0.30)")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in key_concepts], rotation=32, ha="right", fontsize=7.0)
    ax.set_ylabel("Best Non-Trivial Latent CW-F1")
    ax.set_title("C. Per-Concept Best Non-Trivial CW-F1 Across Dictionaries", fontsize=8.5, loc="left")
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.94, ncol=2)
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel D: Stage 1 -> Stage 2 Anti-Triviality Funnel & Provisional Milestone 4 Steering Tiers
    ax = axes[1, 1]
    ov = audit["atlas_overview"]
    s2_q = ov["stage2_queue_counts"]
    n_tA = int(s2_q.get("stage2_tierA_verified_landmark", 0))
    n_tB = int(s2_q.get("stage2_tierB_unexplained_local_protease", 0))
    n_s2 = n_tA + n_tB
    m4_c = ov["provisional_milestone4_tier_counts"]
    n_m4_t1 = int(m4_c.get("Tier1_prime_steering_candidate", 0))
    n_m4_t2 = int(m4_c.get("Tier2_secondary_or_circuit", 0))

    stages = [
        "All Latents\n(32,768)",
        "Non-Trivial &\nNon-Clade",
        "Statistically\nSupported\n(q<0.01, F1≥0.3)",
        "Stage 2 LLM\nQueue\n(Bounded 200–500)",
        "Provisional M4\nTier 1+2\nSteering Pool",
    ]
    n_nt_nc = int(((~atlas_df["is_trivial_aa_or_pos"]) & (~atlas_df["is_clade_confounded"])).sum())
    vals_d = [32768, n_nt_nc, int(ov["n_statistically_supported_q_lt_001_f1_ge_030"]), n_s2, n_m4_t1 + n_m4_t2]
    cols_d = ["#64748B", "#003087", "#009E73", "#E69F00", "#D55E00"]
    xd = np.arange(len(stages))
    bars = ax.bar(xd, vals_d, width=0.56, color=cols_d)
    ax.set_yscale("log")
    for bar, v in zip(bars, vals_d):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.20, f"{v:,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(stages, fontsize=6.9)
    ax.set_ylabel("Latent Count (Log Scale)")
    ax.set_ylim(10, 120000)
    ax.set_title(
        f"D. Anti-Triviality Funnel & Stage 2 Queue Discipline\n"
        f"Stage 2 Queue: {n_s2} ({n_tA} Verified + {n_tB} Unexplained Local; 0 Trivial) | Prov. M4 Tier1={n_m4_t1}, Tier2={n_m4_t2}",
        fontsize=8.2, loc="left",
    )
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.suptitle(
        "Pre-Milestone 4 Feature Atlas (Stage 1): 32,768-Latent Statistical Characterization & Control Benchmark (m2a_s1a10_seed137)\n"
        "Zero Reserved Overlap | 0% 70%-ID Overlap vs Milestone 3B Held-Out Split | Cluster-Weighted BH-FDR (q < 0.01)",
        fontsize=9.8, fontweight="bold", y=0.98,
    )
    return _save_png(fig, fig_dir / "01_seed137_32k_atlas_and_control_discovery.png")


def make_figure_2_s1a_and_s8_landmark_map(
    atlas_df: pd.DataFrame,
    ctrl_df: pd.DataFrame,
    audit: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 2: S1A structural coordinate landmark map vs cross-seed universality & S1A/S8 triad separation."""
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.4))
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.13)

    # Panel A: S1A Structural Offset Map (median peak offset vs Ser195 vs min_cross_seed_cos)
    ax = axes[0]
    s1a_loc = atlas_df[
        (~atlas_df["is_trivial_aa_or_pos"])
        & (atlas_df["seq_fire_rate_s1a"] >= 0.05)
        & (atlas_df["seq_fire_rate_bg"] <= 0.10)
        & atlas_df["s1a_median_offset_ser195"].notna()
        & (atlas_df["s1a_median_offset_ser195"].between(-185, 65))
    ].copy()

    bg_pts = s1a_loc[~s1a_loc["is_statistically_supported"]]
    sig_pts = s1a_loc[s1a_loc["is_statistically_supported"]]
    ax.scatter(
        bg_pts["s1a_median_offset_ser195"], bg_pts["min_cross_seed_cos"],
        s=14 + 40 * bg_pts["seq_fire_rate_s1a"], c="#94A3B8", alpha=0.45, edgecolors="none",
        label=f"Unexplained S1A-Selective Latents (n={len(bg_pts)})",
    )
    sc = ax.scatter(
        sig_pts["s1a_median_offset_ser195"], sig_pts["min_cross_seed_cos"],
        s=22 + 55 * sig_pts["seq_fire_rate_s1a"], c=sig_pts["top_concept_cw_f1"],
        cmap="viridis", vmin=0.30, vmax=1.0, alpha=0.88, edgecolors="#0F172A", lw=0.35,
        label=f"Statistically Supported (q<0.01, F1≥0.30; n={len(sig_pts)})",
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("Top Concept CW-F1", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.0)

    ax.axhline(0.50, color="#B91C1C", ls="--", lw=1.0, label="Cross-Seed Universality Threshold (min cos ≥ 0.50)")
    ax.axvline(0.0, color="#0F172A", ls=":", lw=0.9, alpha=0.65)
    ax.axvline(-140.0, color="#0F172A", ls=":", lw=0.9, alpha=0.65)

    # Annotate key confirmed S1A biochemical landmarks from ctrl_df (seed 137 best latent per landmark)
    s137_c = ctrl_df[ctrl_df["model"] == "m2a_s1a10_seed137"].set_index("concept")
    callout_specs = [
        ("s1a_catalytic_his57", "His57", (-15, 16)),
        ("s1a_catalytic_asp102", "Asp102", (-35, 18)),
        ("s1a_catalytic_ser195", "Ser195", (-72, 12)),
        ("s1a_pocket_val213", "Val213 (+14)", (4, 16)),
        ("s1a_pocket_pgvy228", "PGVYTKV (+26–32)", (-108, -28)),
        ("s1a_oxyanion_hole_g193_d194", "Oxyanion G193", (-112, -22)),
        ("s1a_disulfide_c42_c58", "Cys42–58", (-10, -28)),
        ("s1a_disulfide_c191_c220", "Cys191–220", (-112, 8)),
    ]
    used_lids = set()
    for cname, clbl, (dx, dy) in callout_specs:
        if cname not in s137_c.index:
            continue
        lid = int(s137_c.loc[cname, "best_nontrivial_latent"])
        f1v = float(s137_c.loc[cname, "best_cw_f1"])
        if f1v < 0.25 or lid in used_lids:
            continue
        used_lids.add(lid)
        row_l = atlas_df.loc[lid]
        ox = float(row_l["s1a_median_offset_ser195"])
        oy = float(row_l["min_cross_seed_cos"])
        if not np.isfinite(ox):
            continue
        ax.scatter([ox], [oy], s=95, facecolors="none", edgecolors="#DC2626", lw=1.6, zorder=6)
        ax.annotate(
            f"{clbl}\nz[{lid}] (F1={f1v:.2f})",
            xy=(ox, oy), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#DC2626", alpha=0.92, lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.8),
            zorder=7,
        )

    ax.set_xlabel("Median Peak Residue Offset Relative to Catalytic Ser195 (AA)")
    ax.set_ylabel("Min Cross-Seed Decoder Cosine (vs Seeds 42 & 256)")
    ax.set_title(
        "A. S1A Structural Coordinate Map vs. Cross-Seed Universality\n"
        "Red rings: Top non-trivial m2a_s1a10_seed137 biochemical landmarks",
        fontsize=8.8, loc="left",
    )
    ax.set_xlim(-185, 68)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower left", fontsize=6.7, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Convergent Catalytic Triad Separation — S1A (Chymotrypsin-fold) vs S8 (Subtilisin-fold)
    ax = axes[1]
    s1a_s8_pts = atlas_df[
        (~atlas_df["is_trivial_aa_or_pos"])
        & (atlas_df["seq_fire_rate_bg"] <= 0.05)
        & ((atlas_df["seq_fire_rate_s1a"] >= 0.05) | (atlas_df["seq_fire_rate_s8"] >= 0.05))
    ].copy()
    is_s1a_dom = s1a_s8_pts["seq_fire_rate_s1a"] >= s1a_s8_pts["seq_fire_rate_s8"]
    ax.scatter(
        s1a_s8_pts.loc[is_s1a_dom, "seq_fire_rate_s1a"],
        s1a_s8_pts.loc[is_s1a_dom, "seq_fire_rate_s8"],
        s=16, c="#003087", alpha=0.50, edgecolors="none",
        label=f"S1A-Dominant (<5% BG; n={int(is_s1a_dom.sum())})",
    )
    ax.scatter(
        s1a_s8_pts.loc[~is_s1a_dom, "seq_fire_rate_s1a"],
        s1a_s8_pts.loc[~is_s1a_dom, "seq_fire_rate_s8"],
        s=22, c="#009E73", alpha=0.70, edgecolors="none",
        label=f"S8-Dominant (<5% BG; n={int((~is_s1a_dom).sum())})",
    )

    # Highlight S1A triad & S8 triad best latents!
    triad_specs = [
        ("s1a_catalytic_his57", "S1A His57", "#1D4ED8", (-68, 22)),
        ("s1a_catalytic_asp102", "S1A Asp102", "#1D4ED8", (-78, 44)),
        ("s1a_catalytic_ser195", "S1A Ser195", "#1D4ED8", (-68, 66)),
        ("s8_catalytic_asp32", "S8 Asp32", "#047857", (14, -18)),
        ("s8_catalytic_his64", "S8 His64", "#047857", (14, 14)),
        ("s8_catalytic_ser221", "S8 Ser221", "#047857", (14, -42)),
    ]
    for cname, clbl, col, (dx, dy) in triad_specs:
        if cname not in s137_c.index:
            continue
        lid = int(s137_c.loc[cname, "best_nontrivial_latent"])
        f1v = float(s137_c.loc[cname, "best_cw_f1"])
        row_l = atlas_df.loc[lid]
        px, py = float(row_l["seq_fire_rate_s1a"]), float(row_l["seq_fire_rate_s8"])
        ax.scatter([px], [py], s=95, c=col, edgecolors="white", lw=1.2, zorder=6)
        ax.annotate(
            f"{clbl} z[{lid}]\n(F1={f1v:.2f})",
            xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, alpha=0.94, lw=0.7),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.8),
            zorder=7,
        )

    ax.plot([0, 1], [0, 1], color="#64748B", ls="--", lw=0.9, alpha=0.6, label="Equal S1A / S8 Firing")
    ax.set_xlabel("S1A Serine Protease Sequence Firing Rate (z > 0)")
    ax.set_ylabel("S8 Subtilisin Sequence Firing Rate (z > 0)")
    ax.set_title(
        "B. Orthogonal Separation of Convergent Catalytic Triads\n"
        "S1A Chymotrypsin-Fold (His57/Asp102/Ser195) vs S8 Subtilisin (Asp32/His64/Ser221)",
        fontsize=8.8, loc="left",
    )
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle(
        "Pre-Milestone 4 Feature Atlas (Stage 1): S1A & S8 Biochemical Landmark Architecture (m2a_s1a10_seed137)",
        fontsize=10.2, fontweight="bold", y=0.97,
    )
    return _save_png(fig, fig_dir / "02_s1a_and_s8_biochemical_landmark_map.png")


def generate_stage1_atlas_figures(
    summary_dir: Path = Path("results/summaries/protease_feature_atlas"),
    fig_dir: Path = Path("figures/protease_feature_atlas"),
) -> dict[str, Any]:
    _configure_style()
    atlas_df = pd.read_csv(summary_dir / "seed137_32k_statistical_atlas.csv")
    ctrl_df = pd.read_csv(summary_dir / "stage1_learned_vs_random_concept_count.csv")
    audit = json.loads((summary_dir / "stage1_gate_audit.json").read_text())
    p1 = make_figure_1_atlas_and_control_discovery(atlas_df, ctrl_df, audit, fig_dir)
    p2 = make_figure_2_s1a_and_s8_landmark_map(atlas_df, ctrl_df, audit, fig_dir)
    return {"figures": [str(p1), str(p2)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/protease_feature_atlas"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/protease_feature_atlas"))
    args = p.parse_args()
    print(json.dumps(generate_stage1_atlas_figures(args.summary_dir, args.fig_dir), indent=2))


if __name__ == "__main__":
    main()
