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


def main() -> None:
    tf_df = pd.read_csv(SUMMARY_DIR / "gate_f_teacher_forced_dose_response.csv")
    spec_df = pd.read_csv(SUMMARY_DIR / "gate_f_matched_kl_specificity.csv")
    scorecard = json.loads((SUMMARY_DIR / "gate_f_scorecard.json").read_text())

    f1 = FIG_DIR / "01_gate_f_dose_response_and_matched_kl_specificity.png"
    f2 = FIG_DIR / "02_gate_f_autoregressive_motif_and_pocket_steering.png"
    generate_figure_1(tf_df, spec_df, f1)
    generate_figure_2(scorecard, f2)
    print(f"Generated:\n  {f1}\n  {f2}")


if __name__ == "__main__":
    main()
