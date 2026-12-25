"""Publication-quality 300-DPI PNG figures for Milestone 4 (Gate F).

Reads strictly from canonical summaries under
`results/summaries/milestone4_gate_f/` and outputs PNG-only figures under
`figures/milestone4_gate_f/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUMMARY_DIR = Path("results/summaries/milestone4_gate_f")
FIG_DIR = Path("figures/milestone4_gate_f")

SHORT_LABELS = {
    22583: "Gly193* z[22583]",
    26019: "Cys191-220 z[26019]",
    17315: "Tryp/Chym z[17315]",
    23839: "His57 z[23839]",
    31870: "Asp194* z[31870]",
    23728: "Asp102 z[23728]",
    29608: "Tryp/Chym z[29608]",
    24707: "PGVY228 z[24707]",
    4021: "Asp189 z[4021]",
    13078: "K188 z[13078]",
    6413: "Val213* z[6413]",
    26068: "His57-sel z[26068]",
    21821: "Leu184* z[21821]",
    14459: "Ser195 z[14459]",
    28803: "SWG216 z[28803]",
    6761: "Cys42-58 z[6761]",
}

PALETTE = {
    "target": "#2563EB",
    "target_dark": "#1E3A8A",
    "random": "#94A3B8",
    "orth": "#D97706",
    "s1a": "#2563EB",
    "s8": "#DC2626",
    "bg": "#64748B",
    "pass": "#059669",
    "warn": "#D97706",
    "fail": "#DC2626",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def generate_figure_1(tf_df: pd.DataFrame, spec_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Localized knockout specificity, bidirectional dose-response, and off-target cohort KL."""
    _apply_style()
    fig = plt.figure(figsize=(16.5, 6.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.15, 1.0], wspace=0.34)

    # ---- Panel A: Localized Knockout Across All 16 Curated Targets ----
    ax_a = fig.add_subplot(gs[0, 0])
    ko = spec_df[(spec_df["spatial_mode"] == "localized") & (spec_df["dose_label"] == "knockout")].copy()
    ko = ko.sort_values("target_signed_dlogit", ascending=True).reset_index(drop=True)
    y = np.arange(len(ko))
    h = 0.34

    ax_a.barh(
        y + h / 2,
        ko["target_signed_dlogit"],
        height=h,
        color=[PALETTE["target"] if ok else "#93C5FD" for ok in ko["beats_both_controls_ci95"]],
        edgecolor="none",
    )
    ax_a.barh([], [], color=PALETTE["target"], label="Target knockout (z_j → 0)")
    ax_a.barh(
        y - h / 2,
        ko["orth_signed_dlogit"],
        height=h,
        color=PALETTE["orth"],
        alpha=0.80,
        edgecolor="none",
        label="Matched orthogonal ctrl",
    )
    ax_a.scatter(
        ko["random_signed_dlogit"],
        y - h / 2,
        color="#334155",
        s=16,
        zorder=5,
        marker="d",
        label="Matched random ctrl (~0)",
    )
    ax_a.axvline(0.0, color="#334155", lw=0.8)

    # Mark statistically significant hits (95% CI > 0 vs both controls)
    for idx, row in ko.iterrows():
        val = float(row["target_signed_dlogit"])
        if row["beats_both_controls_ci95"]:
            x_txt = max(val, float(row["orth_signed_dlogit"])) + 0.018
            ax_a.text(x_txt, idx + 0.05, "★", color=PALETTE["pass"], fontsize=9, va="center", fontweight="bold")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABELS.get(int(lid), f"z[{int(lid)}]") for lid in ko["latent_id"]])
    ax_a.set_xlabel("Signed motif suppression (−Δlogit at t+1..t+3)")
    ax_a.set_title("A. Localized Feature Knockout (n = 34 S1A clusters)\n★ = 95% CI > 0 vs. both controls (* = upstream initiator)")
    ax_a.set_xlim(-0.28, 0.76)
    ax_a.grid(axis="x", linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1")

    # ---- Panel B: Bidirectional Calibrated Dose-Response (Localized) ----
    ax_b = fig.add_subplot(gs[0, 1])
    dose_order = ["-4.0", "-2.0", "-1.0", "0.0", "1.0", "2.0", "4.0", "6.0"]
    dose_x = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0])
    highlights = [
        (22583, "Gly193 z[22583] (upstream initiator)", "#2563EB", "o"),
        (17315, "Tryp/Chym z[17315] (bidirectional)", "#059669", "s"),
        (26068, "His57-sel z[26068] (catalytic)", "#7C3AED", "^"),
        (14459, "Ser195 z[14459] (saturated anchor)", "#DC2626", "v"),
    ]
    sub_loc = tf_df[(tf_df["cohort"] == "s1a") & (tf_df["spatial_mode"] == "localized")].copy()
    for lid, label, col, mk in highlights:
        t_rows = sub_loc[(sub_loc["latent_id"] == lid) & (sub_loc["condition"] == "target")].set_index("dose_label")
        o_rows = sub_loc[(sub_loc["latent_id"] == lid) & (sub_loc["condition"] == "matched_orthogonal")].set_index("dose_label")
        ys_t = [float(t_rows.loc[d, "mean_on_target_dlogit_mean3"]) for d in dose_order]
        ys_o = [float(o_rows.loc[d, "mean_on_target_dlogit_mean3"]) for d in dose_order]
        ax_b.plot(dose_x, ys_t, color=col, marker=mk, lw=2.0, ms=5.2, label=label)
        if lid in (22583, 17315):
            ax_b.plot(dose_x, ys_o, color=col, lw=1.1, ls="--", alpha=0.55)

    # Dummy legend handle for orthogonal dashed line
    ax_b.plot([], [], color="#475569", lw=1.2, ls="--", label="Matched orthogonal ctrl (dashed)")
    ax_b.axhline(0.0, color="#334155", lw=0.8)
    ax_b.axvline(0.0, color="#334155", lw=0.8, ls=":")
    ax_b.scatter([0.0], [0.0], color="#0F172A", s=40, zorder=6)
    ax_b.annotate("Exact 0.0\nno-op", xy=(0.0, 0.0), xytext=(0.65, -0.52),
                  fontsize=8, color="#0F172A", arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))
    ax_b.set_xlabel("Calibrated dose α (× σ_active, localized [t−2..t+2])")
    ax_b.set_ylabel("Mean downstream Δlogit (t+1..t+3)")
    ax_b.set_title("B. Bidirectional Calibrated Dose-Response\n(Solid = Target SAE, Dashed = Matched Orthogonal)")
    ax_b.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_b.set_ylim(-1.40, 0.72)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=7.8)

    # ---- Panel C: Off-Target Cohort Selectivity (S1A vs S8 vs BG KL at Knockout) ----
    ax_c = fig.add_subplot(gs[0, 2])
    top_lids = [22583, 26019, 17315, 23839, 31870, 23728, 29608, 24707, 13078, 26068]
    ko_top = ko.set_index("latent_id").loc[top_lids].reset_index()
    ko_top = ko_top.iloc[::-1].reset_index(drop=True)
    y_c = np.arange(len(ko_top))
    eps = 1e-6

    ax_c.scatter(
        np.maximum(ko_top["s1a_kl_global"], eps),
        y_c + 0.16,
        color=PALETTE["s1a"],
        s=46,
        marker="o",
        label="S1A target (n = 34 clu)",
        zorder=5,
    )
    ax_c.scatter(
        np.maximum(ko_top["s8_kl_global"], eps),
        y_c,
        color=PALETTE["s8"],
        s=38,
        marker="^",
        label="S8 subtilisin (n = 17 clu)",
        zorder=4,
    )
    ax_c.scatter(
        np.maximum(ko_top["bg_kl_global"], eps),
        y_c - 0.16,
        color=PALETTE["bg"],
        s=36,
        marker="s",
        label="Benign BG (n = 16 clu)",
        zorder=4,
    )
    for idx, row in ko_top.iterrows():
        x_lo = max(min(float(row["s1a_kl_global"]), float(row["bg_kl_global"])), eps)
        x_hi = max(float(row["s1a_kl_global"]), float(row["s8_kl_global"]), eps)
        ax_c.plot([x_lo, x_hi], [idx, idx], color="#CBD5E1", lw=1.0, zorder=1)
        if not row["s8_and_bg_kl_below_s1a"]:
            ax_c.text(x_hi * 1.18, idx, "S8 > S1A", fontsize=7.5, color=PALETTE["fail"], va="center", fontweight="bold")

    ax_c.set_xscale("log")
    ax_c.set_xlim(7e-7, 1.8e-3)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([SHORT_LABELS.get(int(lid), f"z[{int(lid)}]") for lid in ko_top["latent_id"]])
    ax_c.set_xlabel("Global sequence KL divergence (log scale, floor 1e−6)")
    ax_c.set_title("C. Cohort Selectivity at Localized Knockout\n(S8 & BG KL < S1A KL on 9/10 top targets)")
    ax_c.grid(axis="x", which="both", linestyle=":", alpha=0.45)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=7.8)

    fig.suptitle(
        "Milestone 4 (Gate F) — Teacher-Forced Additive Causal Interventions (m2a_s1a10_fullseq_auxk, Seed 137, Layer 6)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.84, bottom=0.13, left=0.11, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_figure_2(scorecard: dict, out_path: Path) -> None:
    """Figure 2: Autoregressive prefix-completion motif & S1-pocket steering + fluency envelope."""
    _apply_style()
    ar_sum = pd.DataFrame(scorecard["autoregressive_condition_summaries"])

    fig = plt.figure(figsize=(16.5, 6.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 0.95], wspace=0.33)

    # ---- Panel A: Cutpoint 1 (Catalytic/Oxyanion before Gly193, +25 AA) ----
    ax_a = fig.add_subplot(gs[0, 0])
    c1 = ar_sum[ar_sum["cutpoint"] == "catalytic_before_gly193"].set_index("condition_label")
    c1_order = [
        ("unsteered_baseline", "Unsteered baseline"),
        ("Gly193_z22583_knockout", "Gly193 knockout"),
        ("Gly193_z22583_minus4s", "Gly193 −4σ (p=0.017†)"),
        ("Gly193_z22583_orth_minus4s", "Gly193 orth −4σ"),
        ("Gly193_z22583_plus2s", "Gly193 +2σ"),
        ("Gly193_z22583_plus4s", "Gly193 +4σ"),
        ("Asp194_z31870_minus4s", "Asp194 −4σ"),
        ("Asp194_z31870_plus4s", "Asp194 +4σ"),
        ("Ser195_z14459_minus4s", "Ser195 −4σ"),
        ("Ser195_z14459_plus4s", "Ser195 +4σ"),
        ("Ser195_z14459_orth_plus4s", "Ser195 orth +4σ"),
    ][::-1]

    y_a = np.arange(len(c1_order))
    h = 0.36
    gds_vals = [float(c1.loc[k, "gdsggp_rate"]) * 100.0 for k, _ in c1_order]
    swg_vals = [float(c1.loc[k, "swg_rate"]) * 100.0 for k, _ in c1_order]
    base_gds = float(c1.loc["unsteered_baseline", "gdsggp_rate"]) * 100.0
    base_swg = float(c1.loc["unsteered_baseline", "swg_rate"]) * 100.0

    ax_a.barh(y_a + h / 2, gds_vals, height=h, color=PALETTE["target"], alpha=0.88, label="GDSGG[PA] motif (%)")
    ax_a.barh(y_a - h / 2, swg_vals, height=h, color="#0D9488", alpha=0.82, label="Downstream SWG (%)")
    ax_a.axvline(base_gds, color=PALETTE["target_dark"], ls="--", lw=1.0, alpha=0.75)
    ax_a.axvline(base_swg, color="#115E59", ls=":", lw=1.0, alpha=0.75)

    for idx, (k, _) in enumerate(c1_order):
        ax_a.text(gds_vals[idx] + 1.0, idx + h / 2, f"{gds_vals[idx]:.1f}%", va="center", fontsize=7.4, color="#1E293B")
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl in c1_order])
    ax_a.set_xlim(0, 102)
    ax_a.set_xlabel("Generated motif rate (% of n = 192 completions)")
    ax_a.set_title("A. Cutpoint 1: Catalytic/Oxyanion (+25 AA)\n(† Sub-threshold vs. base; p=0.111 vs. orth → FAIL)")
    ax_a.grid(axis="x", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    # ---- Panel B: Cutpoint 2 (S1-Pocket before pos 184, +40 AA) ----
    ax_b = fig.add_subplot(gs[0, 1])
    c2 = ar_sum[ar_sum["cutpoint"] == "s1_pocket_before_184"].set_index("condition_label")
    c2_order = [
        ("unsteered_baseline", "Unsteered baseline"),
        ("Asp189_z4021_knockout", "Asp189 knockout"),
        ("Asp189_z4021_minus4s", "Asp189 −4σ"),
        ("Asp189_z4021_plus4s", "Asp189 +4σ"),
        ("Asp189_z4021_orth_plus4s", "Asp189 orth +4σ"),
        ("K188_z13078_minus4s", "K188 −4σ"),
        ("K188_z13078_plus4s", "K188 +4σ"),
        ("Leu184_z21821_minus4s", "Leu184 −4σ"),
        ("Leu184_z21821_plus4s", "Leu184 +4σ"),
        ("TrypChym_circuit_minus4s_chym", "Circuit −4σ (Chym dir)"),
        ("TrypChym_circuit_plus4s_tryp", "Circuit +4σ (Tryp dir)"),
        ("TrypChym_circuit_orth_plus4s", "Circuit orth +4σ"),
    ][::-1]

    y_b = np.arange(len(c2_order))
    d189_vals = [float(c2.loc[k, "d189_rate"]) * 100.0 for k, _ in c2_order]
    c189_vals = [float(c2.loc[k, "chym189_rate"]) * 100.0 for k, _ in c2_order]
    base_d189 = float(c2.loc["unsteered_baseline", "d189_rate"]) * 100.0
    base_c189 = float(c2.loc["unsteered_baseline", "chym189_rate"]) * 100.0

    ax_b.barh(y_b + h / 2, d189_vals, height=h, color="#7C3AED", alpha=0.88, label="Trypsin-like D189 (%)")
    ax_b.barh(y_b - h / 2, c189_vals, height=h, color="#EA580C", alpha=0.85, label="Chym-like S/G/M/A189 (%)")
    ax_b.axvline(base_d189, color="#4C1D95", ls="--", lw=1.0, alpha=0.75)
    ax_b.axvline(base_c189, color="#9A3412", ls=":", lw=1.0, alpha=0.75)

    for idx in range(len(c2_order)):
        ax_b.text(d189_vals[idx] + 1.0, idx + h / 2, f"{d189_vals[idx]:.1f}%", va="center", fontsize=7.3, color="#1E293B")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in c2_order])
    ax_b.set_xlim(0, 82)
    ax_b.set_xlabel("Generated pos-189 amino-acid rate (% of n = 192)")
    ax_b.set_title("B. Cutpoint 2: S1-Pocket Before Pos 184 (+40 AA)\n(All p > 0.10 vs. base; N-terminal prefix dominates)")
    ax_b.grid(axis="x", linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    # ---- Panel C: Fluency & Degeneracy Safety Envelope (All 40 AR Conditions) ----
    ax_c = fig.add_subplot(gs[0, 2])
    colors_c = {
        "unsteered": "#0F172A",
        "target": PALETTE["target"],
        "target_circuit": "#7C3AED",
        "matched_orthogonal": PALETTE["orth"],
    }
    labels_c = {
        "unsteered": "Unsteered baseline",
        "target": "Single-latent SAE target",
        "target_circuit": "Tryp/Chym circuit",
        "matched_orthogonal": "Matched orthogonal ctrl",
    }
    rng = np.random.default_rng(42)
    for ctype in ["unsteered", "target", "target_circuit", "matched_orthogonal"]:
        sub = ar_sum[ar_sum["condition_type"] == ctype]
        jitter = rng.uniform(-0.08, 0.08, size=len(sub))
        ax_c.scatter(
            sub["delta_fluency_nll"],
            sub["degenerate_rate"] * 100.0 + jitter,
            color=colors_c[ctype],
            s=42 if ctype != "unsteered" else 70,
            marker="D" if ctype == "unsteered" else "o",
            alpha=0.85,
            edgecolors="white",
            linewidth=0.5,
            label=labels_c[ctype],
            zorder=5 if ctype == "unsteered" else 4,
        )

    ax_c.axvspan(-0.25, 0.25, color="#ECFDF5", alpha=0.45, zorder=0)
    ax_c.axvline(0.0, color="#334155", lw=0.8, ls=":")
    ax_c.axvline(-0.05, color="#94A3B8", lw=0.7, ls="--", alpha=0.6)
    ax_c.axvline(0.05, color="#94A3B8", lw=0.7, ls="--", alpha=0.6)
    ax_c.set_xlim(-0.06, 0.06)
    ax_c.set_ylim(-0.30, 2.15)
    ax_c.set_xlabel("ΔFluency NLL vs. unsteered (Gate F cap: ±0.25)")
    ax_c.set_ylabel("Repeat / degeneracy rate (%)")
    ax_c.set_title("C. Safety Envelope (All 40 AR Conditions)\n(Max |ΔFlu| = 0.022; max degen = 1.04%)")
    ax_c.text(
        0.0,
        1.75,
        "All 40 conditions stay inside ±0.022 NLL\n(<< ±0.25 cap): safe/fluent, but ±4σ at Layer 6\nis under-dosed to rewrite ~180-AA prefix priors",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8),
    )
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.6)

    fig.suptitle(
        "Milestone 4 (Gate F) — Autoregressive KV-Cache Prefix-Completion Steering (Criterion 3: 0/40 Passing Hits → FAIL)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.84, bottom=0.22, left=0.11, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_figure_3(
    dose_df: pd.DataFrame,
    prefix_df: pd.DataFrame,
    off_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Autoregressive controllability frontier (±4σ..±16σ), dual-scale fluency, and prefix ablation."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    doses_all = [-16.0, -12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0]

    def _series(df: pd.DataFrame, tk: str, ctype: str, col: str) -> tuple[list[float], list[float]]:
        sub = df[(df["target_key"] == tk) & (df["condition_type"].isin([ctype, "baseline"]))]
        sub_c = sub[(sub["condition_type"] == ctype) | (sub["dose_sigma"] == 0.0)].sort_values("dose_sigma")
        xs = [float(x) for x in sub_c["dose_sigma"]]
        ys = [float(y) * 100.0 for y in sub_c[col]]
        return xs, ys

    # ---- Panel A: Gly193 z[22583] Bipolar Directional Frontier ----
    xs_t, ys_t = _series(dose_df, "Gly193_z22583", "target", "gdsggp_rate")
    xs_o, ys_o = _series(dose_df, "Gly193_z22583", "matched_orthogonal", "gdsggp_rate")
    rand_g = dose_df[(dose_df["target_key"] == "Gly193_z22583") & (dose_df["condition_type"] == "matched_random")]

    ax_a.plot(xs_t, ys_t, color=PALETTE["target"], marker="o", lw=2.3, ms=6.2, label="Gly193 z[22583] target (GDSGG[PA])")
    ax_a.plot(xs_o, ys_o, color=PALETTE["orth"], marker="s", lw=1.8, ls="--", ms=5.0, label="Matched orthogonal ctrl")
    ax_a.scatter(
        rand_g["dose_sigma"],
        rand_g["gdsggp_rate"] * 100.0,
        color="#475569",
        marker="D",
        s=46,
        zorder=6,
        label="Matched-BG random (±12σ)",
    )
    ax_a.fill_between(
        [-12, -8],
        [0, 38.02],
        [9.38, 57.81],
        color="#DBEAFE",
        alpha=0.55,
        label="Directional suppression gap",
    )
    ax_a.fill_between(
        [8, 12, 16],
        [53.65, 30.21, 1.56],
        [70.83, 56.25, 31.77],
        color="#D1FAE5",
        alpha=0.55,
        label="Protective preservation gap",
    )
    ax_a.axvline(0.0, color="#334155", lw=0.8, ls=":")
    ax_a.annotate(
        "−8σ PASS:\n38.0% vs 57.8% orth\n(p=1.5e−4)",
        xy=(-8.0, 38.02),
        xytext=(-15.5, 58.0),
        fontsize=7.8,
        fontweight="bold",
        color="#1E3A8A",
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.7),
    )
    ax_a.annotate(
        "+12σ protect:\n56.2% vs 30.2% orth\n(p=3.8e−7)",
        xy=(12.0, 56.25),
        xytext=(5.2, 86.0),
        fontsize=7.8,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.7),
    )
    ax_a.set_xticks(doses_all)
    ax_a.set_ylim(-5, 104)
    ax_a.set_xlabel("Steering dose α (× σ_active, strict B = 1)")
    ax_a.set_ylabel("Generated GDSGG[PA] motif rate (%)")
    ax_a.set_title("A. Gly193 z[22583]: Bipolar Directional Autoregressive Control\n(Strict directional PASS at −8σ & −12σ; protective at +8σ..+16σ)")
    ax_a.grid(True, linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.6)

    # ---- Panel B: Cys191-220 z[26019] & Tryp/Chym z[17315] (Honest Negative Controls) ----
    xc_t, yc_t = _series(dose_df, "Cys191_220_z26019", "target", "disulfide_pair_rate")
    xc_o, yc_o = _series(dose_df, "Cys191_220_z26019", "matched_orthogonal", "disulfide_pair_rate")
    xd_t, yd_t = _series(dose_df, "TrypChym_z17315", "target", "d189_rate")
    xd_o, yd_o = _series(dose_df, "TrypChym_z17315", "matched_orthogonal", "d189_rate")

    ax_b.plot(xc_t, yc_t, color="#0D9488", marker="o", lw=2.1, ms=5.5, label="Cys191–220 z[26019] target (disulfide pair)")
    ax_b.plot(xc_o, yc_o, color="#0D9488", marker="s", lw=1.4, ls="--", ms=4.5, alpha=0.65, label="Cys191–220 matched orth")
    ax_b.plot(xd_t, yd_t, color="#7C3AED", marker="^", lw=2.1, ms=5.8, label="Tryp/Chym z[17315] target (D189 rate)")
    ax_b.plot(xd_o, yd_o, color="#7C3AED", marker="v", lw=1.4, ls="--", ms=4.5, alpha=0.65, label="Tryp/Chym matched orth")
    ax_b.axvline(0.0, color="#334155", lw=0.8, ls=":")
    ax_b.annotate(
        "Orth suppresses MORE\nthan Cys191 target\n(10.9% vs 57.3% at −8σ)\n→ NOT directional pass",
        xy=(-8.0, 10.94),
        xytext=(-15.8, 36.0),
        fontsize=7.6,
        color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7),
    )
    ax_b.annotate(
        "Tryp/Chym D189 tracks\north across ±16σ\n(all p_orth > 0.14 → FAIL)",
        xy=(16.0, 39.06),
        xytext=(3.2, 85.0),
        fontsize=7.6,
        color="#5B21B6",
        arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.7),
    )
    ax_b.set_xticks(doses_all)
    ax_b.set_ylim(-5, 104)
    ax_b.set_xlabel("Steering dose α (× σ_active, strict B = 1)")
    ax_b.set_ylabel("Primary biochemical readout rate (%)")
    ax_b.set_title("B. Cys191–220 & Tryp/Chym z[17315]: Directional Control Failures\n(Orthogonal over-destruction on Cys191; null specificity on D189)")
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.6)

    # ---- Panel C: Dual-Scale Fluency Boundary & Off-Target Cohort Fluency ----
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    t_styles = [
        ("Gly193_z22583", "Gly193 z[22583]", PALETTE["target"], "o"),
        ("Cys191_220_z26019", "Cys191–220 z[26019]", "#0D9488", "s"),
        ("TrypChym_z17315", "Tryp/Chym z[17315]", "#7C3AED", "^"),
    ]
    for tk, lbl, col, mk in t_styles:
        sub = dose_df[(dose_df["target_key"] == tk) & (dose_df["condition_type"].isin(["target", "baseline"]))].sort_values("dose_sigma")
        sub_b1 = sub[sub["source"] == "frontier_b1_sweep"]
        ax_c.plot(sub["dose_sigma"], sub["delta_fluency_nll"], color=col, marker=mk, lw=2.0, ms=5.0, label=f"{lbl} full-seq ΔFlu")
        ax_c2.plot(sub_b1["dose_sigma"], sub_b1["delta_suffix_nll"], color=col, lw=1.2, ls=":", alpha=0.75)

    ax_c.axhline(0.25, color=PALETTE["fail"], lw=1.2, ls="--", label="Gate F full-seq cap (+0.25)")
    ax_c2.plot([], [], color="#475569", lw=1.3, ls=":", label="35–40 AA suffix ΔNLL (right axis)")
    ax_c.axvline(0.0, color="#334155", lw=0.8, ls=":")

    # Off-target summary box from Experiment C
    g_s8 = float(off_df[(off_df["target_key"] == "Gly193_z22583") & (off_df["cohort"] == "s8") & (off_df["condition_type"] == "target")]["delta_fluency_nll"].iloc[0])
    g_bg = float(off_df[(off_df["target_key"] == "Gly193_z22583") & (off_df["cohort"] == "bg") & (off_df["condition_type"] == "target")]["delta_fluency_nll"].iloc[0])
    c_s8 = float(off_df[(off_df["target_key"] == "Cys191_220_z26019") & (off_df["cohort"] == "s8") & (off_df["condition_type"] == "target")]["delta_fluency_nll"].iloc[0])
    c_bg = float(off_df[(off_df["target_key"] == "Cys191_220_z26019") & (off_df["cohort"] == "bg") & (off_df["condition_type"] == "target")]["delta_fluency_nll"].iloc[0])
    ax_c.text(
        0.0,
        0.205,
        f"Exp C Off-Target Full-Seq ΔFlu (n=32/cohort):\n"
        f"Gly193 (−12σ): S1A +0.150 > S8 +{g_s8:.3f} > BG +{g_bg:.3f} (3.6× BG)\n"
        f"Cys191 (−16σ): S1A +0.178 < S8 +{c_s8:.3f}, BG +{c_bg:.3f} (2.9× BG)",
        ha="center",
        va="center",
        fontsize=7.4,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax_c.set_xticks(doses_all)
    ax_c.set_ylim(-0.02, 0.28)
    ax_c2.set_ylim(-0.15, 2.10)
    ax_c.set_xlabel("Steering dose α (× σ_active)")
    ax_c.set_ylabel("Full-sequence ΔFluency NLL (left, solid)")
    ax_c2.set_ylabel("Local 35–40 AA suffix ΔNLL (right, dotted)", color="#475569")
    ax_c.set_title("C. Dual-Scale Fluency Boundary & Off-Target Check\n(Full-seq < 0.25 everywhere, but suffix ΔNLL > 0.25 at |α| ≥ 8σ)")
    ax_c.grid(True, linestyle=":", alpha=0.45)
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.5)

    # ---- Panel D: Experiment B Shorter-Prefix Ablation (Full vs 64 AA vs 24 AA) ----
    regimes = ["full_homologous", "medium_64aa", "short_24aa"]
    reg_labels = ["Full N-term\n(~310 AA)", "Medium\n(64 AA)", "Short\n(24 AA)"]
    x_d = np.arange(len(regimes))
    w = 0.24

    def _pref_vals(tk: str, col: str, ctype: str, dose: float) -> list[float]:
        out = []
        for reg in regimes:
            sub = prefix_df[
                (prefix_df["target_key"] == tk)
                & (prefix_df["prefix_regime"] == reg)
                & (prefix_df["condition_type"] == ctype)
                & (prefix_df["dose_sigma"] == dose)
            ]
            out.append(float(sub[col].iloc[0]) * 100.0 if len(sub) else 0.0)
        return out

    g_base = _pref_vals("Gly193_z22583", "gdsggp_rate", "baseline", 0.0)
    g_p8 = _pref_vals("Gly193_z22583", "gdsggp_rate", "target", 8.0)
    g_m8 = _pref_vals("Gly193_z22583", "gdsggp_rate", "target", -8.0)
    d_base = _pref_vals("TrypChym_z17315", "d189_rate", "baseline", 0.0)
    d_p16 = _pref_vals("TrypChym_z17315", "d189_rate", "target", 16.0)

    b1 = ax_d.bar(x_d - w, g_base, width=w, color="#1E3A8A", alpha=0.88, label="Gly193 baseline (GDSGG[PA])")
    b2 = ax_d.bar(x_d, g_m8, width=w, color="#3B82F6", alpha=0.88, label="Gly193 −8σ target")
    b3 = ax_d.bar(x_d + w, d_base, width=w, color="#7C3AED", alpha=0.82, label="Tryp/Chym baseline (D189)")
    ax_d.scatter(x_d, g_p8, color="#059669", s=46, marker="D", zorder=6, label="Gly193 +8σ target")
    ax_d.scatter(x_d + w, d_p16, color="#EA580C", s=46, marker="^", zorder=6, label="Tryp/Chym +16σ target")

    for bi, bars in enumerate((b1, b2, b3)):
        for ri, bar in enumerate(bars):
            hval = bar.get_height()
            # Avoid colliding with the 2.1% diamond on Medium 64 AA or 5.2% triangle on Short/Med
            if bi == 1 and ri == 1:
                continue
            y_off = 5.5 if (bi == 2 and ri >= 1) else 1.5
            ax_d.text(bar.get_x() + bar.get_width() / 2.0, hval + y_off, f"{hval:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#1E293B")

    ax_d.annotate(
        "Truncating N-terminus collapses\nProGen-3's S1A fold prior\n(0.0% GDSGG[PA], 3.6% D189);\nGly193 +8σ @64 AA sparks 2.1%\nGDSGGP / 4.2% SWG (p=0.007 vs base)",
        xy=(1.0, 2.1),
        xytext=(0.78, 45.0),
        fontsize=7.6,
        color="#1E293B",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8),
    )

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(reg_labels)
    ax_d.set_ylim(0, 102)
    ax_d.set_ylabel("Generated motif / D189 rate (% of n = 192)")
    ax_d.set_title("D. Experiment B: Shorter-Prefix / Weakened-Prior Ablation\n(Full N-terminal domain is required to anchor S1A fold generation)")
    ax_d.grid(axis="y", linestyle=":", alpha=0.45)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.5)

    fig.suptitle(
        "Milestone 4 (Gate F) Follow-Up — Strict B = 1 Autoregressive Controllability Frontier (Seed 137, Layer 6)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.91, bottom=0.14, left=0.06, right=0.94, hspace=0.52, wspace=0.26)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    tf_df = pd.read_csv(SUMMARY_DIR / "gate_f_teacher_forced_dose_response.csv")
    spec_df = pd.read_csv(SUMMARY_DIR / "gate_f_matched_kl_specificity.csv")
    scorecard = json.loads((SUMMARY_DIR / "gate_f_scorecard.json").read_text())

    f1 = FIG_DIR / "01_gate_f_dose_response_and_matched_kl_specificity.png"
    f2 = FIG_DIR / "02_gate_f_autoregressive_motif_and_pocket_steering.png"
    generate_figure_1(tf_df, spec_df, f1)
    generate_figure_2(scorecard, f2)
    outputs = [f1, f2]

    dose_path = SUMMARY_DIR / "gate_f_frontier_dose_sweep.csv"
    pref_path = SUMMARY_DIR / "gate_f_frontier_prefix_ablation.csv"
    off_path = SUMMARY_DIR / "gate_f_frontier_offtarget_fluency.csv"
    if dose_path.exists() and pref_path.exists() and off_path.exists():
        f3 = FIG_DIR / "03_gate_f_autoregressive_controllability_frontier.png"
        generate_figure_3(pd.read_csv(dose_path), pd.read_csv(pref_path), pd.read_csv(off_path), f3)
        outputs.append(f3)

    print("Generated:\n  " + "\n  ".join(str(p) for p in outputs))


if __name__ == "__main__":
    main()
