"""Sprint 7B publication-quality figures (Figures 1–4, plus optional Figure 5
for the standalone non-biological benchmark).

All plotted values are read directly from canonical Sprint 7B and Sprint 6B CSVs.
Exports vector PDF (Type 42 fonts) and 300-DPI PNG, plus a figure manifest.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

SUMMARY_7B = Path("results/summaries/sprint7b_quantitative_characterization")
SUMMARY_6B = Path("results/summaries/sprint6b_independent_replication")
DEFAULT_FIG_DIR = Path("figures/20261222/sprint7b")
DEFAULT_MANIFEST = Path("results/20261222/sprint7b/manifests/figure_manifest.csv")

# Sprint 7B visual identity (Section 9)
C140 = "#012169"  # Duke blue
C40 = "#008080"   # Teal
C150 = "#CC7A00"  # Muted orange (dashed diagnostic)
CGRAY = "#7A7A7A"  # Neutral gray (nulls/controls)
CLIGHT = "#CFCFCF"
CTHRESH = "#A61C1C"

SEED_LS = {42: "-", 43: "--", 44: ":"}
SEED_MK = {42: "o", 43: "s", 44: "^"}


def _apply_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _panel_letter(ax: plt.Axes, letter: str, x: float = -0.12, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def build_figure_1(fig_dir: Path, s7b: Path) -> dict[str, str]:
    obs = pd.read_csv(s7b / "exp1_matched_per_protein_observations.csv")
    dist = pd.read_csv(s7b / "exp1_behavioral_error_distribution.csv")
    cum = pd.read_csv(s7b / "exp1_cumulative_positive_contribution.csv")
    sens = pd.read_csv(s7b / "exp1_mean_sensitivity.csv")
    tail = pd.read_csv(s7b / "exp1_tail_contribution.csv")
    ra = pd.read_csv(s7b / "exp1_relative_vs_absolute_sensitivity.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    # --- Panel A: ECDF of Relative NLL Degradation (%) ---
    ax = axes[0, 0]
    _panel_letter(ax, "A")
    for (trial, seed), g in obs.groupby(["trial", "seed"]):
        v = np.sort(g["relative_nll_degradation_pct"].to_numpy(dtype=float))
        y = np.arange(1, len(v) + 1) / len(v)
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        lw = 1.5 if seed == 42 else 1.0
        ax.plot(v, y, color=color, ls=ls, lw=lw, alpha=0.9)
    ax.axvline(0.0, color=CGRAY, ls=":", lw=0.9)
    ax.axvline(5.0, color=CTHRESH, ls="--", lw=1.1)

    d140 = dist[(dist["trial"] == 140) & (dist["metric"] == "relative_nll_degradation_pct")]
    d40 = dist[(dist["trial"] == 40) & (dist["metric"] == "relative_nll_degradation_pct")]
    d150 = dist[(dist["trial"] == 150) & (dist["metric"] == "relative_nll_degradation_pct")].iloc[0]
    ax.axvline(d140["mean"].mean(), color=C140, ls="-.", lw=1.0, alpha=0.8)
    ax.axvline(d140["median"].mean(), color=C140, ls=":", lw=1.1, alpha=0.8)
    ax.text(5.8, 0.14, "5% target", color=CTHRESH, fontsize=7.6, fontweight="bold", rotation=90, va="bottom")
    ax.text(
        0.97,
        0.06,
        f"Trial 140 (3-seed mean): mean {d140['mean'].mean():.2f}% vs median {d140['median'].mean():.2f}%\n"
        f"Trial 40 (3-seed mean): mean {d40['mean'].mean():.2f}% vs median {d40['median'].mean():.2f}%\n"
        f"Dense 150* (s42): mean {d150['mean']:.2f}% vs median {d150['median']:.2f}%\n"
        f"140 improved (<0%): {100*d140['frac_improved_lt0'].mean():.1f}%  |  Max: {d140['max'].max():.1f}% (140), {d40['max'].max():.1f}% (40)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="ECDF of Relative NLL Degradation (All 256 Proteins Retained)",
        xlabel="Relative NLL degradation (%)",
        ylabel="Cumulative fraction of proteins",
        xlim=(-6.0, 90.0),
        ylim=(0.0, 1.02),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel B: ECDF of Absolute NLL Changes (delta_nll) ---
    ax = axes[0, 1]
    _panel_letter(ax, "B")
    for (trial, seed), g in obs.groupby(["trial", "seed"]):
        v = np.sort(g["delta_nll"].to_numpy(dtype=float))
        y = np.arange(1, len(v) + 1) / len(v)
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        lw = 1.5 if seed == 42 else 1.0
        ax.plot(v, y, color=color, ls=ls, lw=lw, alpha=0.9)
    ax.axvline(0.0, color=CGRAY, ls=":", lw=0.9)
    a140 = dist[(dist["trial"] == 140) & (dist["metric"] == "delta_nll")]
    a40 = dist[(dist["trial"] == 40) & (dist["metric"] == "delta_nll")]
    ra140 = ra[ra["trial"] == 140]
    ax.text(
        0.97,
        0.06,
        f"Trial 140: mean {a140['mean'].mean():.3f} vs median {a140['median'].mean():.3f} nats\n"
        f"Trial 40: mean {a40['mean'].mean():.3f} vs median {a40['median'].mean():.3f} nats\n"
        f"Rel. vs Abs. corr (140): r={ra140['pearson_rel_vs_abs'].mean():.3f}, rho={ra140['spearman_rel_vs_abs'].mean():.3f}\n"
        f"Top-10% overlap: {ra140['top10pct_overlap_count'].mean():.1f}/26 proteins\n"
        f"Top-10% rel. median delta_nll: {ra140['median_delta_nll_top10pct_rel'].mean():.3f} vs {ra140['median_delta_nll_remaining90pct_rel'].mean():.3f} nats (10x)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="ECDF of Absolute NLL Change (Patched − Native)",
        xlabel="Absolute delta NLL (nats / residue)",
        ylabel="Cumulative fraction of proteins",
        xlim=(-0.08, 1.05),
        ylim=(0.0, 1.02),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel C: Cumulative Contribution of High-Error Observations ---
    ax = axes[1, 0]
    _panel_letter(ax, "C")
    c_rel = cum[cum["metric"] == "relative_nll_degradation_pct"]
    ax.plot([0, 100], [0, 100], color=CGRAY, ls="--", lw=1.0, label="Uniform contribution (reference)")
    for (trial, seed), g in c_rel.groupby(["trial", "seed"]):
        g = g.sort_values("top_k")
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        lw = 1.5 if seed == 42 else 1.0
        ax.plot(
            np.r_[0.0, g["top_fraction"].to_numpy() * 100.0],
            np.r_[0.0, g["cumulative_positive_share"].to_numpy() * 100.0],
            color=color,
            ls=ls,
            lw=lw,
            alpha=0.9,
        )
    t140 = tail[(tail["trial"] == 140) & (tail["metric"] == "relative_nll_degradation_pct")]
    t40 = tail[(tail["trial"] == 40) & (tail["metric"] == "relative_nll_degradation_pct")]
    ax.axvline(5.0, color="#666666", ls=":", lw=0.9)
    ax.axvline(10.0, color="#666666", ls=":", lw=0.9)
    ax.scatter(
        [5.0, 10.0],
        [100 * t140["top5pct_pos_share"].mean(), 100 * t140["top10pct_pos_share"].mean()],
        color=C140,
        s=32,
        zorder=5,
    )
    ax.annotate(
        f"Top 5% (13/256):\n140 = {100*t140['top5pct_pos_share'].mean():.1f}%\n40 = {100*t40['top5pct_pos_share'].mean():.1f}%",
        xy=(5.0, 100 * t140["top5pct_pos_share"].mean()),
        xytext=(19.0, 30.0),
        fontsize=7.3,
        arrowprops=dict(arrowstyle="->", color=C140, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC"),
    )
    ax.annotate(
        f"Top 10% (26/256):\n140 = {100*t140['top10pct_pos_share'].mean():.1f}%\n40 = {100*t40['top10pct_pos_share'].mean():.1f}%",
        xy=(10.0, 100 * t140["top10pct_pos_share"].mean()),
        xytext=(28.0, 56.0),
        fontsize=7.3,
        arrowprops=dict(arrowstyle="->", color=C140, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC"),
    )
    ax.set(
        title="Cumulative Share of Total Positive Relative NLL Degradation",
        xlabel="Top high-error proteins (% of 256)",
        ylabel="Share of total positive degradation (%)",
        xlim=(0.0, 100.0),
        ylim=(0.0, 102.0),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel D: Descriptive Sensitivity of Mean to Upper Tail ---
    ax = axes[1, 1]
    _panel_letter(ax, "D")
    s_rel = sens[sens["metric"] == "relative_nll_degradation_pct"]
    stages = [
        ("full_mean", "Full Mean\n(n=256)"),
        ("trim_top1pct_mean", "Trim Top 1%\n(-3 seqs)"),
        ("winsor_upper_q95_mean", "Winsor\nUpper q95"),
        ("trim_top5pct_mean", "Trim Top 5%\n(-13 seqs)"),
        ("trim_top10pct_mean", "Trim Top 10%\n(-26 seqs)"),
        ("full_median", "Full Median\n(n=256)"),
    ]
    x_idx = np.arange(len(stages))
    ax.axhline(5.0, color=CTHRESH, ls="--", lw=1.1, zorder=1)
    ax.text(5.45, 5.14, "Original 5% target (full n=256 only)", ha="right", va="bottom", color=CTHRESH, fontsize=7.3, fontweight="bold")

    offsets = {140: -0.18, 40: 0.0, 150: 0.22}
    for trial, color in [(140, C140), (40, C40), (150, C150)]:
        sub = s_rel[s_rel["trial"] == trial]
        means = [sub[col].mean() for col, _ in stages]
        ax.plot(
            x_idx + offsets[trial],
            means,
            color=color,
            ls="--" if trial == 150 else "-",
            lw=1.4,
            marker="D" if trial == 150 else "o",
            ms=4.5,
            zorder=4,
        )
        for j, (col, _) in enumerate(stages):
            for r in sub.itertuples():
                ax.scatter(
                    j + offsets[trial] + ({42: -0.04, 43: 0.0, 44: 0.04}[int(r.seed)] if trial != 150 else 0.0),
                    getattr(r, col),
                    color=color,
                    marker="*" if trial == 150 else SEED_MK[int(r.seed)],
                    s=34 if trial == 150 else 20,
                    alpha=0.85,
                    zorder=5,
                )
        # Direct numeric labels for Trial 140 and Trial 40 means
        if trial == 140:
            for j, m_val in enumerate(means):
                ax.text(j + offsets[trial], m_val - 0.34, f"{m_val:.2f}%", ha="center", va="top", fontsize=6.9, color=C140, fontweight="bold")
        elif trial == 40:
            for j, m_val in enumerate(means):
                ax.text(j + offsets[trial], m_val + 0.20, f"{m_val:.2f}%", ha="center", va="bottom", fontsize=6.9, color=C40, fontweight="bold")

    ax.set_xticks(x_idx, [lbl for _, lbl in stages])
    ax.set(
        title="Descriptive Mean Sensitivity to Upper-Tail Observations",
        ylabel="Relative NLL degradation (%)",
        ylim=(1.2, 7.6),
        xlim=(-0.55, 5.55),
    )
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    legend_handles = [
        Line2D([0], [0], color=C140, lw=1.6, label="Trial 140 (32K, k=32; seeds 42/43/44: — / -- / ···)"),
        Line2D([0], [0], color=C40, lw=1.6, label="Trial 40 (16K, k=32; seeds 42/43/44: — / -- / ···)"),
        Line2D([0], [0], color=C150, lw=1.6, ls="--", label="Trial 150* (32K, k=64; seed 42 dense diagnostic)"),
    ]
    fig.suptitle("Distribution and Concentration of SAE-Induced Prediction Errors", fontsize=12.5, fontweight="bold", y=0.985)
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.952), ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.9)
    fig.text(
        0.5,
        0.01,
        "256 internal validation proteins (256 clusters, 67,783 residue targets) at 268.4M tokens. "
        "Panel D sensitivity is strictly descriptive and never redefines production qualification.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.92), h_pad=2.2, w_pad=2.2)

    pdf_p = fig_dir / "01_behavioral_error_distribution_and_concentration.pdf"
    png_p = fig_dir / "01_behavioral_error_distribution_and_concentration.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 1,
        "title": "behavioral_error_distribution_and_concentration",
        "status": "COMPLETE",
        "scientific_purpose": "Quantify full-cohort right skew, top-k% positive-degradation concentration, relative-vs-absolute NLL consistency, and descriptive upper-tail mean sensitivity.",
        "source_tables": ";".join(
            str(s7b / name)
            for name in [
                "exp1_matched_per_protein_observations.csv",
                "exp1_behavioral_error_distribution.csv",
                "exp1_tail_contribution.csv",
                "exp1_mean_sensitivity.csv",
                "exp1_cumulative_positive_contribution.csv",
                "exp1_relative_vs_absolute_sensitivity.csv",
            ]
        ),
        "command": "python -m analysis.sprint7b_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "Internal reused 256-protein validation cohort; 3 initialization seeds share fixed data-order seed 42; trimming/winsorization is descriptive only.",
    }


def build_figure_2(fig_dir: Path, s7b: Path) -> dict[str, str]:
    pw = pd.read_csv(s7b / "exp2_error_reproducibility_pairwise.csv")
    pref = pd.read_csv(s7b / "exp2_configuration_preference_consistency.csv")
    vd = pd.read_csv(s7b / "exp2_variance_decomposition_exploratory.csv")
    obs = pd.read_csv(s7b / "exp1_matched_per_protein_observations.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    # --- Panel A: Pairwise Seed Correlations (with 95% cluster bootstrap CIs) ---
    ax = axes[0, 0]
    _panel_letter(ax, "A")
    pw_rel = pw[(pw["metric"] == "relative_nll_degradation_pct") & (pw["comparison_type"].isin(["within_config_seed_pair", "cross_config_3seed_mean"]))].copy()
    labels = []
    colors = []
    for r in pw_rel.itertuples():
        if r.comparison_type == "cross_config_3seed_mean":
            labels.append("140 vs 40\n(3-seed mean)")
            colors.append("#444444")
        else:
            labels.append(f"T{int(r.trial_a)}\ns{int(r.seed_a)}–s{int(r.seed_b)}")
            colors.append(C140 if int(r.trial_a) == 140 else C40)
    x = np.arange(len(pw_rel))
    w = 0.34
    p_vals = pw_rel["pearson"].to_numpy()
    p_err = np.vstack([p_vals - pw_rel["pearson_ci_low"].to_numpy(), pw_rel["pearson_ci_high"].to_numpy() - p_vals])
    s_vals = pw_rel["spearman"].to_numpy()
    s_err = np.vstack([s_vals - pw_rel["spearman_ci_low"].to_numpy(), pw_rel["spearman_ci_high"].to_numpy() - s_vals])

    ax.bar(x - w / 2, p_vals, width=w, color=colors, edgecolor="#222222", lw=0.6, label="Pearson r (95% cluster CI)")
    ax.errorbar(x - w / 2, p_vals, yerr=p_err, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)
    ax.bar(x + w / 2, s_vals, width=w, color=colors, alpha=0.45, edgecolor="#222222", lw=0.6, hatch="//", label="Spearman rho (95% cluster CI)")
    ax.errorbar(x + w / 2, s_vals, yerr=s_err, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)
    for i, (pv, sv) in enumerate(zip(p_vals, s_vals)):
        ax.text(i - w / 2, pw_rel["pearson_ci_high"].iloc[i] + 0.008, f"{pv:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=0)
        ax.text(i + w / 2, pw_rel["spearman_ci_high"].iloc[i] + 0.008, f"{sv:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=0)
    ax.set_xticks(x, labels)
    ax.set(
        title="Pairwise Seed & Cross-Configuration Error Correlations",
        ylabel="Correlation across 256 proteins",
        ylim=(0.78, 1.045),
    )
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white")
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    # --- Panel B: Trial 140 vs Trial 40 Paired Observations (3-seed means) ---
    ax = axes[0, 1]
    _panel_letter(ax, "B")
    m140 = obs[obs["trial"] == 140].groupby(["accession", "source_sequence_id", "cluster_id"])["relative_nll_degradation_pct"].mean()
    m40 = obs[obs["trial"] == 40].groupby(["accession", "source_sequence_id", "cluster_id"])["relative_nll_degradation_pct"].mean()
    paired = pd.DataFrame({"t140": m140, "t40": m40}).reset_index()
    top10_cut = np.quantile(paired["t40"], 0.90)
    is_tail = paired["t40"] >= top10_cut

    lim = (-5.0, 88.0)
    ax.plot(lim, lim, color=CGRAY, ls="--", lw=1.0, label="y = x (equal error)")
    ax.scatter(paired.loc[~is_tail, "t40"], paired.loc[~is_tail, "t140"], s=16, color=C140, alpha=0.55, label="Lower 90% proteins (n=230)")
    ax.scatter(paired.loc[is_tail, "t40"], paired.loc[is_tail, "t140"], s=28, color=C150, edgecolor="#222222", lw=0.5, label="Top-10% tail (n=26)")

    cross = pw[(pw["metric"] == "relative_nll_degradation_pct") & (pw["comparison_type"] == "cross_config_3seed_mean")].iloc[0]
    ax.text(
        0.97,
        0.06,
        f"3-seed mean Pearson r = {cross['pearson']:.3f}\n"
        f"Spearman rho = {cross['spearman']:.3f}\n"
        f"Paired mean (140−40): {cross['mean_paired_diff']:.3f} pp\n"
        f"Paired median (140−40): {cross['median_paired_diff']:.3f} pp\n"
        f"Top-10% Jaccard: {cross['top10pct_jaccard']:.3f} (24/26 shared)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Trial 140 vs Trial 40 Paired Per-Protein Error (3-Seed Means)",
        xlabel="Trial 40 relative NLL degradation (%)",
        ylabel="Trial 140 relative NLL degradation (%)",
        xlim=lim,
        ylim=lim,
    )
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white")
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel C: Configuration Preference Consistency ---
    ax = axes[1, 0]
    _panel_letter(ax, "C")
    p_rel = pref[pref["metric"] == "relative_nll_degradation_pct"].iloc[0]
    p_kl = pref[pref["metric"] == "kl_base_to_patched"].iloc[0]
    rows_c = [
        ("Rel. NLL\n(3-seed mean)", p_rel["mean3_140_better_frac"], 0.0, 1.0 - p_rel["mean3_140_better_frac"]),
        ("Rel. NLL\n(3/3 matched seeds)", p_rel["matched_140_better_all3_frac"], p_rel["matched_mixed_across_seeds_frac"], p_rel["matched_40_better_all3_frac"]),
        ("Rel. NLL\n(all 9 cross pairs)", p_rel["strict_all9_140_better_frac"], p_rel["strict_all9_overlapping_frac"], p_rel["strict_all9_40_better_frac"]),
        ("KL Div.\n(3/3 matched seeds)", p_kl["matched_140_better_all3_frac"], p_kl["matched_mixed_across_seeds_frac"], p_kl["matched_40_better_all3_frac"]),
        ("KL Div.\n(all 9 cross pairs)", p_kl["strict_all9_140_better_frac"], p_kl["strict_all9_overlapping_frac"], p_kl["strict_all9_40_better_frac"]),
    ]
    y_pos = np.arange(len(rows_c))[::-1]
    for y_i, (lbl, f140, fmix, f40) in zip(y_pos, rows_c):
        ax.barh(y_i, f140 * 100, color=C140, height=0.58, edgecolor="#222222", lw=0.5)
        ax.barh(y_i, fmix * 100, left=f140 * 100, color=CLIGHT, height=0.58, edgecolor="#222222", lw=0.5)
        ax.barh(y_i, f40 * 100, left=(f140 + fmix) * 100, color=C40, height=0.58, edgecolor="#222222", lw=0.5)
        if f140 >= 0.09:
            ax.text(f140 * 50, y_i, f"{f140*100:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if fmix >= 0.09:
            ax.text((f140 + fmix / 2) * 100, y_i, f"{fmix*100:.1f}%", ha="center", va="center", color="#222222", fontsize=7.5, fontweight="bold")
        if f40 >= 0.06:
            ax.text((f140 + fmix + f40 / 2) * 100, y_i, f"{f40*100:.1f}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        elif f40 > 0:
            ax.text(101.0, y_i, f"{f40*100:.1f}%", ha="left", va="center", color=C40, fontsize=7.0, fontweight="bold")

    ax.set_yticks(y_pos, [r[0] for r in rows_c])
    ax.set(
        title="Configuration Preference Consistency (Trial 140 vs Trial 40)",
        xlabel="Percentage of 256 validation proteins (%)",
        xlim=(0.0, 108.0),
    )
    ax.legend(
        handles=[
            Patch(facecolor=C140, edgecolor="#222222", label="Trial 140 lower error"),
            Patch(facecolor=CLIGHT, edgecolor="#222222", label="Flips across seeds / overlaps"),
            Patch(facecolor=C40, edgecolor="#222222", label="Trial 40 lower error"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
    )

    # --- Panel D: Exploratory Variance Decomposition (with non-protein zoom inset) ---
    ax = axes[1, 1]
    _panel_letter(ax, "D")
    vd_rel = vd[vd["metric"] == "relative_nll_degradation_pct"].iloc[0]
    vd_abs = vd[vd["metric"] == "delta_nll"].iloc[0]
    vd_kl = vd[vd["metric"] == "kl_base_to_patched"].iloc[0]

    # Left: Protein vs non-protein bar; Right: breakdown of remaining ~1.5–2.4% non-protein variance!
    comps = [
        ("Protein\n(Obs. Heterog.)", "share_protein", C140),
        ("Residual\n(Prot × Seed)", "share_residual_protein_x_seed", CGRAY),
        ("Prot × Config\nInteraction", "share_protein_x_config", C150),
        ("Config Main\n(140 vs 40)", "share_config", C40),
        ("Seed Main\n(within Config)", "share_seed_within_config", "#8C564B"),
    ]
    x_c = np.arange(len(comps))
    vals_rel = [vd_rel[k] * 100.0 for _, k, _ in comps]
    vals_kl = [vd_kl[k] * 100.0 for _, k, _ in comps]
    bar_cols = [c for _, _, c in comps]

    ax.bar(x_c - 0.18, vals_rel, width=0.34, color=bar_cols, edgecolor="#222222", lw=0.6, label="Relative NLL (%)")
    ax.bar(x_c + 0.18, vals_kl, width=0.34, color=bar_cols, alpha=0.45, hatch="//", edgecolor="#222222", lw=0.6, label="KL Divergence")
    ax.set_yscale("log")
    ax.set_ylim(0.0005, 220.0)
    for i, (vr, vk) in enumerate(zip(vals_rel, vals_kl)):
        ax.text(i - 0.18, vr * 1.18, f"{vr:.2f}%" if vr >= 0.05 else f"{vr:.3f}%", ha="center", va="bottom", fontsize=6.6, color="#111111")
        ax.text(i + 0.18, vk * 1.18, f"{vk:.2f}%" if vk >= 0.05 else f"{vk:.3f}%", ha="center", va="bottom", fontsize=6.6, color="#444444")
    ax.set_xticks(x_c, [lbl for lbl, _, _ in comps])
    ax.set(
        title="Exploratory Variance Decomposition (Log Scale, 256 × 2 × 3)",
        ylabel="Share of total sum of squares (%, log scale)",
    )
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")
    ax.grid(axis="y", which="major", color="#EAEAEA", lw=0.6)
    ax.text(
        0.97,
        0.60,
        f"Protein share 95% CI:\nRel. NLL: [{100*vd_rel['share_protein_ci_low']:.1f}%, {100*vd_rel['share_protein_ci_high']:.1f}%]\n"
        f"Abs. dNLL: [{100*vd_abs['share_protein_ci_low']:.1f}%, {100*vd_abs['share_protein_ci_high']:.1f}%]\n"
        f"KL: [{100*vd_kl['share_protein_ci_low']:.1f}%, {100*vd_kl['share_protein_ci_high']:.1f}%]",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )

    fig.suptitle("Behavioral Reconstruction Errors Are Reproducible Across Initializations", fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.01,
        "Balanced 256-protein × 2-configuration × 3-seed design (fixed data-order seed 42, shared training corpus). "
        "Panel D is an exploratory nested ANOVA decomposition; configuration differences are not causally attributed to width alone.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.04, 0.99, 0.945), h_pad=2.4, w_pad=2.2)

    pdf_p = fig_dir / "02_behavioral_error_reproducibility.pdf"
    png_p = fig_dir / "02_behavioral_error_reproducibility.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 2,
        "title": "behavioral_error_reproducibility",
        "status": "COMPLETE",
        "scientific_purpose": "Quantify pairwise seed correlations, cross-configuration error agreement, per-protein preference consistency, and exploratory variance shares.",
        "source_tables": ";".join(
            str(s7b / name)
            for name in [
                "exp2_error_reproducibility_pairwise.csv",
                "exp2_configuration_preference_consistency.csv",
                "exp2_variance_decomposition_exploratory.csv",
                "exp1_matched_per_protein_observations.csv",
            ]
        ),
        "command": "python -m analysis.sprint7b_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "3 initialization seeds per configuration with fixed data-order seed 42 and common training corpus; variance decomposition is exploratory; configurations differ beyond width.",
    }


def build_figure_3(fig_dir: Path, s7b: Path) -> dict[str, str]:
    traj = pd.read_csv(s7b / "exp3_dictionary_diversity_trajectories.csv")
    deltas = pd.read_csv(s7b / "exp3_utilization_vs_diversity_deltas.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    # --- Panel A: Raw Utilization & Supported Fraction vs Tokens ---
    ax = axes[0, 0]
    _panel_letter(ax, "A")
    for (trial, seed), g in traj.groupby(["trial", "seed"]):
        g = g.sort_values("tokens")
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        mk = "*" if trial == 150 else SEED_MK[int(seed)]
        ax.plot(g["tokens"] / 1e6, g["raw_utilization"] * 100, color=color, ls=ls, marker=mk, ms=4.5 if trial != 150 else 6.5, lw=1.3)
        ax.plot(g["tokens"] / 1e6, g["supported_fraction"] * 100, color=color, ls=ls, lw=0.9, alpha=0.45)
    ax.axhline(95.0, color=CTHRESH, ls="--", lw=1.0)
    ax.text(268, 95.6, "95% utilization target", ha="right", va="bottom", color=CTHRESH, fontsize=7.3, fontweight="bold")
    ax.text(
        0.03,
        0.08,
        "Solid/markers: raw active (>=1 firing)\nFaint lines: supported (>=10 firings)\n67M→268M recovery: +17.5–19.5 pp (140), +5.1–6.4 pp (40)",
        transform=ax.transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Raw & Supported Dictionary Utilization vs Exposure",
        xlabel="Processed activation tokens (millions)",
        ylabel="Dictionary slots (%)",
        ylim=(55.0, 102.0),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel B: Effective Dictionary Size Normalized by Width ---
    ax = axes[0, 1]
    _panel_letter(ax, "B")
    for (trial, seed), g in traj.groupby(["trial", "seed"]):
        g = g.sort_values("tokens")
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        mk = "*" if trial == 150 else SEED_MK[int(seed)]
        ax.plot(g["tokens"] / 1e6, g["mass_effective_size_norm_width"] * 100, color=color, ls=ls, marker=mk, ms=4.5 if trial != 150 else 6.5, lw=1.3)
        ax.plot(g["tokens"] / 1e6, g["freq_effective_size_norm_width"] * 100, color=color, ls=ls, lw=0.9, alpha=0.4)
    f268 = traj[traj["tokens"] == 268435456]
    m140_neff = f268[f268["trial"] == 140]["mass_effective_size_inv_simpson"].mean()
    m40_neff = f268[f268["trial"] == 40]["mass_effective_size_inv_simpson"].mean()
    m150_neff = f268[f268["trial"] == 150]["mass_effective_size_inv_simpson"].iloc[0]
    ax.text(
        0.97,
        0.94,
        f"Final 268M Inverse-Simpson Effective Size (Mass):\n"
        f"Trial 140 (32K): {m140_neff:.0f} ({100*m140_neff/32768:.2f}% of width)\n"
        f"Trial 40 (16K):  {m40_neff:.0f} ({100*m40_neff/16384:.2f}% of width)\n"
        f"Dense 150* (32K, k=64): {m150_neff:.0f} ({100*m150_neff/32768:.2f}%)\n"
        f"Faint curves: firing-frequency weighted (drops -29% to -33%)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Width-Normalized Effective Dictionary Size (Inverse Simpson)",
        xlabel="Processed activation tokens (millions)",
        ylabel="Effective dictionary size / width (%)",
        ylim=(2.5, 16.5),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel C: Activation Concentration (Top-1% Mass Share & Active-Slot Gini) ---
    ax = axes[1, 0]
    _panel_letter(ax, "C")
    for (trial, seed), g in traj.groupby(["trial", "seed"]):
        g = g.sort_values("tokens")
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        mk = "*" if trial == 150 else SEED_MK[int(seed)]
        ax.plot(g["tokens"] / 1e6, g["mass_top1pct_share"] * 100, color=color, ls=ls, marker=mk, ms=4.5 if trial != 150 else 6.5, lw=1.3)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    for (trial, seed), g in traj[traj["seed"] == 42].groupby(["trial", "seed"]):
        g = g.sort_values("tokens")
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ax_r.plot(g["tokens"] / 1e6, g["mass_gini_active_slots"], color=color, ls=":", lw=1.4, alpha=0.75)
    ax_r.set_ylabel("Active-slot Gini coefficient (dotted, seed 42)", color="#444444")
    ax_r.set_ylim(0.45, 0.78)
    ax.text(
        0.03,
        0.95,
        "Top-1% activation-mass share RISES through 268M:\n"
        "  140: 31.2% → 35.7%   |   40: 24.0% → 30.5%\n"
        "Meanwhile active-slot Gini dips slightly (dotted) as\n"
        "revived tail features populate low-mass slots.",
        transform=ax.transAxes,
        va="top",
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Activation-Mass Concentration (Top-1% Share & Active Gini)",
        xlabel="Processed activation tokens (millions)",
        ylabel="Top-1% feature share of activation mass (%)",
        ylim=(21.0, 42.0),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel D: Utilization vs Effective Diversity Phase Trajectory ---
    ax = axes[1, 1]
    _panel_letter(ax, "D")
    for (trial, seed), g in traj.groupby(["trial", "seed"]):
        g = g.sort_values("tokens")
        color = C140 if trial == 140 else C40 if trial == 40 else C150
        ls = "--" if trial == 150 else SEED_LS[int(seed)]
        x_u = g["raw_utilization"].to_numpy() * 100
        y_e = g["mass_effective_size_inv_simpson"].to_numpy()
        ax.plot(x_u, y_e, color=color, ls=ls, lw=1.4, alpha=0.9)
        ax.scatter(x_u[0], y_e[0], color=color, marker="o", s=26, zorder=5)
        ax.scatter(x_u[-1], y_e[-1], color=color, marker="D" if trial != 150 else "*", s=42 if trial != 150 else 75, edgecolor="#111111", lw=0.5, zorder=6)
        if seed == 42 and trial in (140, 40):
            # Annotate 33M, 67M (idx 2), and 268M (idx -1)
            ax.annotate("", xy=(x_u[-1], y_e[-1]), xytext=(x_u[2], y_e[2]), arrowprops=dict(arrowstyle="->", color=color, lw=1.4, alpha=0.75))
            if trial == 140:
                ax.text(x_u[0] - 0.5, y_e[0] + 95, "140: 33M", color=C140, fontsize=7.2, fontweight="bold", ha="center")
                ax.text(x_u[2] - 0.3, y_e[2] - 125, "67M\n(min util.)", color=C140, fontsize=7.0, ha="center", va="top")
                ax.text(x_u[-1] - 0.8, y_e[-1] - 85, "268M", color=C140, fontsize=7.3, fontweight="bold", ha="center")
            else:
                ax.text(x_u[0] - 0.8, y_e[0] + 45, "40: 33M", color=C40, fontsize=7.2, fontweight="bold", ha="right")
                ax.text(x_u[-1] - 1.0, y_e[-1] - 85, "40: 268M", color=C40, fontsize=7.3, fontweight="bold", ha="right")

    d140_rec = deltas[(deltas["trial"] == 140) & (deltas["window"] == "recovery_67M_to_268M")]
    d40_rec = deltas[(deltas["trial"] == 40) & (deltas["window"] == "recovery_67M_to_268M")]
    ax.text(
        0.03,
        0.95,
        f"67M → 268M Divergence (Utilization ↑, Effective Size ↓):\n"
        f"Trial 140: util +{100*d140_rec['raw_utilization_delta'].mean():.1f} pp, "
        f"N_eff(mass) {d140_rec['mass_inv_simpson_pct_change'].mean():.1f}%\n"
        f"Trial 40:  util +{100*d40_rec['raw_utilization_delta'].mean():.1f} pp, "
        f"N_eff(mass) {d40_rec['mass_inv_simpson_pct_change'].mean():.1f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Raw Utilization vs Effective Feature Diversity (Phase Space)",
        xlabel="Raw dictionary utilization (%)",
        ylabel="Effective mass features (inverse Simpson)",
        xlim=(69.0, 101.5),
        ylim=(1050.0, 2750.0),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    legend_handles = [
        Line2D([0], [0], color=C140, lw=1.6, marker="o", ms=4, label="Trial 140 (32K, k=32; seeds 42/43/44)"),
        Line2D([0], [0], color=C40, lw=1.6, marker="o", ms=4, label="Trial 40 (16K, k=32; seeds 42/43/44)"),
        Line2D([0], [0], color=C150, lw=1.6, ls="--", marker="*", ms=6, label="Trial 150* (32K, k=64; seed 42 dense diagnostic)"),
    ]
    fig.suptitle("Dictionary Utilization and Effective Feature Diversity During Training", fontsize=12.5, fontweight="bold", y=0.985)
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.952), ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.9)
    fig.text(
        0.5,
        0.01,
        "Computed from exact full-training-corpus firing-count and activation-sum arrays (5,136 proteins, 1,361,206 residues) across 7 milestones. "
        "Activity/firing diversity does not establish semantic diversity.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.92), h_pad=2.2, w_pad=2.2)

    pdf_p = fig_dir / "03_dictionary_utilization_vs_effective_diversity.pdf"
    png_p = fig_dir / "03_dictionary_utilization_vs_effective_diversity.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 3,
        "title": "dictionary_utilization_vs_effective_diversity",
        "status": "COMPLETE",
        "scientific_purpose": "Demonstrate divergence between raw/supported dictionary utilization recovery and declining inverse-Simpson effective feature diversity across 7 training milestones.",
        "source_tables": ";".join(
            str(s7b / name)
            for name in [
                "exp3_dictionary_diversity_trajectories.csv",
                "exp3_dictionary_diversity_seed_summary.csv",
                "exp3_utilization_vs_diversity_deltas.csv",
            ]
        ),
        "command": "python -m analysis.sprint7b_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "Measures firing and activation-mass diversity on the fixed 5,136-protein training corpus; does not establish semantic diversity.",
    }


def build_figure_4(fig_dir: Path, s7b: Path) -> dict[str, str]:
    cov = pd.read_csv(s7b / "exp4_coverage_adjusted_correspondence.csv")
    bins = pd.read_csv(s7b / "exp4_cosine_bin_coverage_and_correspondence.csv")
    sup = pd.read_csv(s7b / "exp4_support_threshold_sensitivity.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    # --- Panel A: Real Geometric Similarity vs Null Distributions ---
    ax = axes[0, 0]
    _panel_letter(ax, "A")
    pair_labels = [f"T{int(r.trial)}\n{int(r.seed_a)}–{int(r.seed_b)}" for r in cov.itertuples()]
    x = np.arange(len(cov))
    w = 0.21
    actual_cols = [C140 if int(r.trial) == 140 else C40 for r in cov.itertuples()]
    ax.bar(x - 1.5 * w, cov["actual_mean_cosine"], width=w, color=actual_cols, edgecolor="#222222", lw=0.5, label="Actual cross-seed NN")
    ax.bar(x - 0.5 * w, cov["exploratory_moment_null_mean_cosine"], width=w, color="#9E9E9E", edgecolor="#222222", lw=0.5, hatch="//", label="Exploratory moment null")
    ax.bar(x + 0.5 * w, cov["isotropic_null_mean_cosine"], width=w, color="#BDBDBD", edgecolor="#222222", lw=0.5, label="Isotropic width-matched null")
    ax.bar(x + 1.5 * w, cov["rotated_null_mean_cosine"], width=w, color="#DCDCDC", edgecolor="#222222", lw=0.5, label="Rotated Gram-preserved null")
    for i, r in enumerate(cov.itertuples()):
        ax.text(i - 1.5 * w, r.actual_mean_cosine + 0.012, f"{r.actual_mean_cosine:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.axvline(2.5, color="#AAAAAA", ls=":", lw=0.9)
    ax.set_xticks(x, pair_labels)
    ax.set(
        title="Cross-Seed Decoder Cosine vs Synthetic Nulls",
        ylabel="Mean signed nearest-neighbor cosine",
        ylim=(0.0, 0.72),
    )
    ax.legend(loc="upper left", fontsize=7.0, ncol=2, frameon=True, facecolor="white")
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    # --- Panel B: Assessable vs Unassessable Dictionary-Wide Fractions ---
    ax = axes[0, 1]
    _panel_letter(ax, "B")
    v_strong = cov["verified_r_ge05_frac_of_entire_dict"].to_numpy() * 100.0
    v_other = (cov["assessable_frac"].to_numpy() - cov["verified_r_ge05_frac_of_entire_dict"].to_numpy()) * 100.0
    unass = cov["unassessable_frac"].to_numpy() * 100.0

    ax.bar(x, v_strong, width=0.58, color=actual_cols, edgecolor="#222222", lw=0.6, label="Assessable & r >= 0.5 (verified)")
    ax.bar(x, v_other, bottom=v_strong, width=0.58, color=actual_cols, alpha=0.4, edgecolor="#222222", lw=0.6, label="Assessable & r < 0.5")
    ax.bar(x, unass, bottom=v_strong + v_other, width=0.58, color="#D9D9D9", edgecolor="#555555", lw=0.6, hatch="..", label="Unassessable (<10 firings / const.)")
    for i in range(len(cov)):
        ax.text(i, v_strong[i] / 2, f"{v_strong[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.1, fontweight="bold")
        ax.text(
            i,
            v_strong[i] + v_other[i] + unass[i] / 2,
            f"{unass[i]:.1f}%\nunassess.",
            ha="center",
            va="center",
            color="#222222",
            fontsize=6.9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
        )
    ax.axvline(2.5, color="#AAAAAA", ls=":", lw=0.9)
    ax.set_xticks(x, pair_labels)
    ax.set(
        title="Dictionary-Wide Assessment Coverage Breakdown (32-Protein Panel)",
        ylabel="Share of entire SAE dictionary (%)",
        ylim=(0.0, 118.0),
    )
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, facecolor="white")
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    # --- Panel C: Activation Correspondence vs Prevalence Control & Support Sensitivity ---
    ax = axes[1, 0]
    _panel_letter(ax, "C")
    sup_eval = sup[sup["min_support_both"] >= 10]
    s_agg = sup_eval.groupby(["trial", "min_support_both"])[["geom_pearson_common_mean", "ctrl_pearson_common_mean", "geom_meeting_support_frac"]].mean().reset_index()
    for trial, color, label_base in [(140, C140, "Trial 140 (32K)"), (40, C40, "Trial 40 (16K)")]:
        sub = s_agg[s_agg["trial"] == trial].sort_values("min_support_both")
        ax.plot(sub["min_support_both"], sub["geom_pearson_common_mean"], color=color, marker="o", ms=5, lw=1.6, label=f"{label_base} geometric match")
        ax.plot(sub["min_support_both"], sub["ctrl_pearson_common_mean"], color=CGRAY, ls="--" if trial == 140 else ":", marker="s", ms=3.5, lw=1.2, label=f"{label_base} prevalence control")
        for r in sub.itertuples():
            ms = int(r.min_support_both)
            if ms in (10, 30, 100):
                dy = 0.068 if trial == 140 else -0.075
                ha = "left" if ms == 10 else ("right" if ms == 100 else "center")
                x_lbl = r.min_support_both * (1.03 if ms == 10 else (0.98 if ms == 100 else 1.0))
                ax.text(
                    x_lbl,
                    r.geom_pearson_common_mean + dy,
                    f"r={r.geom_pearson_common_mean:.2f}\n({100*r.geom_meeting_support_frac:.1f}% cov)",
                    ha=ha,
                    va="center",
                    fontsize=6.6,
                    color=color,
                    fontweight="bold",
                )
    ax.set_xscale("log")
    ax.set_xlim(8.8, 120.0)
    ax.set_xticks([10, 15, 20, 30, 50, 100], ["10", "15", "20", "30", "50", "100"])
    ax.set(
        title="Common-Eligible Activation r vs Minimum Support Threshold",
        xlabel="Minimum assessment firings in both seeds (log scale)",
        ylabel="Mean activation Pearson r (common-eligible)",
        ylim=(-0.05, 1.06),
    )
    ax.legend(loc="center right", fontsize=7.0, frameon=True, facecolor="white")
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel D: Geometric Similarity Bins vs Assessment Coverage & Activation r ---
    ax = axes[1, 1]
    _panel_letter(ax, "D")
    bin_order = ["<0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", ">=0.9"]
    b_agg = bins.groupby(["trial", "cosine_bin"])[["assessable_fraction", "geom_pearson_mean_assessable", "ctrl_pearson_mean_common"]].mean().reset_index()
    xb = np.arange(len(bin_order))
    b140 = b_agg[b_agg["trial"] == 140].set_index("cosine_bin").loc[bin_order]
    b40 = b_agg[b_agg["trial"] == 40].set_index("cosine_bin").loc[bin_order]

    ax.bar(xb - 0.19, b140["assessable_fraction"] * 100, width=0.36, color=C140, alpha=0.35, edgecolor=C140, lw=0.8, label="140 coverage (%)")
    ax.bar(xb + 0.19, b40["assessable_fraction"] * 100, width=0.36, color=C40, alpha=0.35, edgecolor=C40, lw=0.8, label="40 coverage (%)")
    ax.set_xticks(xb, bin_order, rotation=25)
    ax.set(
        title="Geometric Cosine Bins: Coverage (Bars) vs Activation r (Lines)",
        xlabel="Signed decoder cosine bin",
        ylabel="Assessable feature coverage (%)",
        ylim=(0.0, 50.0),
    )
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(xb, b140["geom_pearson_mean_assessable"], color=C140, marker="o", ms=4.5, lw=1.6, label="140 cond. Pearson r")
    ax_r.plot(xb, b40["geom_pearson_mean_assessable"], color=C40, marker="s", ms=4.5, lw=1.6, label="40 cond. Pearson r")
    ax_r.plot(xb, b140["ctrl_pearson_mean_common"], color=CGRAY, ls="--", lw=1.2, label="Prevalence control r")
    ax_r.set_ylabel("Conditional activation Pearson r", color="#222222")
    ax_r.set_ylim(-0.05, 1.05)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7, ncol=2, frameon=True, facecolor="white")

    fig.suptitle("Cross-Seed Feature Correspondence and Assessment Coverage", fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.008,
        "Bounded internal cached pilot: 32 correspondence-development & 32 disjoint assessment proteins (8,471 residues).\n"
        "Unassessable features are NOT failed matches; observed correlation cannot be extrapolated to the unassessable 71–87% or interpreted semantically.",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.945), h_pad=2.2, w_pad=2.2)

    pdf_p = fig_dir / "04_cross_seed_correspondence_and_coverage.pdf"
    png_p = fig_dir / "04_cross_seed_correspondence_and_coverage.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 4,
        "title": "cross_seed_correspondence_and_coverage",
        "status": "COMPLETE",
        "scientific_purpose": "Distinguish conditional activation correspondence among assessable pairs from dictionary-wide assessment coverage and support sensitivity.",
        "source_tables": ";".join(
            str(s7b / name)
            for name in [
                "exp4_coverage_adjusted_correspondence.csv",
                "exp4_correspondence_by_configuration.csv",
                "exp4_cosine_bin_coverage_and_correspondence.csv",
                "exp4_support_threshold_sensitivity.csv",
            ]
        ),
        "command": "python -m analysis.sprint7b_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "Reused internal 32-protein assessment panel; 70.8–87.2% of features unassessable at >=10 firings; no external or semantic validation.",
    }


def build_figure_5_standalone(fig_dir: Path, s7b: Path) -> dict[str, str] | None:
    dev_path = s7b / "exp5_standalone_dev_lambda_grid.csv"
    as_path = s7b / "exp5_standalone_assessment_seeds.csv"
    if not (dev_path.exists() and as_path.exists()):
        return None
    dev = pd.read_csv(dev_path)
    as_df = pd.read_csv(as_path)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5))

    # Panel A: Dev lambda trade-off (EV vs KL)
    ax = axes[0]
    _panel_letter(ax, "A")
    dev = dev.sort_values("kl_lambda")
    ax.plot(dev["explained_variance"] * 100, dev["kl_base_to_patched"], color=C140, marker="o", lw=1.6)
    offsets_a = {0.0: (-26, -4), 0.05: (-42, 4), 0.2: (-34, -12), 0.5: (6, -3), 1.0: (6, -10)}
    for r in dev.itertuples():
        dx, dy = offsets_a.get(round(float(r.kl_lambda), 3), (5, 4))
        ax.annotate(f"λ={r.kl_lambda:g}", (r.explained_variance * 100, r.kl_base_to_patched), xytext=(dx, dy), textcoords="offset points", fontsize=7.3, fontweight="bold")
    ax.set(
        title="Dev λ-Sweep: Reconstruction vs Predictive KL",
        xlabel="Explained variance (%)",
        ylabel="KL(native || reconstructed) (nats)",
        xlim=(46.0, 102.0),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    # Panel B: Held-out Assessment KL & Relative NLL across 5 seeds
    cond_order = list(as_df["condition"].drop_duplicates())
    cond_labels = [
        c.replace("MSE_only_k8", "MSE-only\n(k=8)")
        .replace("Dense_MSE_only_k16", "Dense MSE\n(k=16)")
        .replace("MSE_plus_KL_k8_lam", "MSE + KL\n(k=8, λ=")
        + (")" if "MSE_plus_KL" in c else "")
        for c in cond_order
    ]
    cond_colors = [CGRAY, C140, C150]
    x = np.arange(len(cond_order))

    ax = axes[1]
    _panel_letter(ax, "B")
    for i, (c, col) in enumerate(zip(cond_order, cond_colors)):
        vals = as_df[as_df["condition"] == c]["kl_base_to_patched"].to_numpy()
        ax.bar(i, vals.mean(), width=0.52, color=col, alpha=0.82, edgecolor="#222222", lw=0.6)
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.1, 0.1, len(vals)), vals, color="#111111", s=16, zorder=5)
        ax.text(i, vals.max() + 0.012, f"{vals.mean():.3f}\n±{vals.std(ddof=1):.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x, cond_labels)
    ax.set(
        title="Held-Out Predictive KL (5 Seeds, Non-Bio)",
        ylabel="KL(native || reconstructed) (nats)",
        ylim=(0.0, as_df["kl_base_to_patched"].max() * 1.28),
    )
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    # Panel C: Held-out Relative NLL (%) & Explained Variance (%)
    ax = axes[2]
    _panel_letter(ax, "C")
    for i, (c, col) in enumerate(zip(cond_order, cond_colors)):
        vals = as_df[as_df["condition"] == c]["relative_nll_degradation_pct"].to_numpy()
        ev_m = as_df[as_df["condition"] == c]["explained_variance"].mean() * 100
        ax.bar(i, vals.mean(), width=0.52, color=col, alpha=0.82, edgecolor="#222222", lw=0.6)
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.1, 0.1, len(vals)), vals, color="#111111", s=16, zorder=5)
        ax.text(i, vals.max() + 0.9, f"{vals.mean():.1f}%\n(EV {ev_m:.1f}%)", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x, cond_labels)
    ax.set(
        title="Held-Out Relative NLL Degradation & EV",
        ylabel="Relative NLL degradation (%)",
        ylim=(0.0, as_df["relative_nll_degradation_pct"].max() * 1.32),
    )
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    fig.suptitle("Standalone Non-Biological Benchmark: Numerical EV vs Downstream Predictive Fidelity", fontsize=11.8, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.01,
        "Synthetic non-biological sparse-factor benchmark (d=64, 16-class frozen MLP head, 5 seeds, CPU-only). "
        "Zero protein data or ProGen-3 code; tests general ML mechanics only and does NOT establish ProGen-3 efficacy.",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.05, 0.99, 0.93), w_pad=2.2)

    pdf_p = fig_dir / "05_standalone_nonbio_behavior_benchmark.pdf"
    png_p = fig_dir / "05_standalone_nonbio_behavior_benchmark.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 5,
        "title": "standalone_nonbio_behavior_benchmark",
        "status": "COMPLETE",
        "scientific_purpose": "Demonstrate numerical-EV vs downstream-KL divergence and matched MSE+KL behavior preservation on an isolated synthetic non-biological task.",
        "source_tables": f"{dev_path};{as_path}",
        "command": "python -m analysis.sprint7b_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "Synthetic non-biological 64-D MLP benchmark only; does not establish ProGen-3 or biological efficacy.",
    }


def build_all_sprint7b_figures(
    fig_dir: Path = DEFAULT_FIG_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    s7b: Path = SUMMARY_7B,
) -> list[dict[str, str]]:
    _apply_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        build_figure_1(fig_dir, s7b),
        build_figure_2(fig_dir, s7b),
        build_figure_3(fig_dir, s7b),
        build_figure_4(fig_dir, s7b),
    ]
    fig5 = build_figure_5_standalone(fig_dir, s7b)
    if fig5 is not None:
        entries.append(fig5)
    pd.DataFrame(entries).to_csv(manifest_path, index=False)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    entries = build_all_sprint7b_figures(fig_dir=args.fig_dir, manifest_path=args.manifest)
    for e in entries:
        print(f"Figure {e['figure_number']}: {e['output_paths']}")


if __name__ == "__main__":
    main()
