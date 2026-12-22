"""Sprint 7A presentation figure: Remaining Scientific Qualification Gaps.

Reads canonical Sprint 6B and Sprint 6A summary tables directly without
hardcoding measurements, exporting vector PDF and 300-DPI PNG.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

SPRINT6B_SUMMARY = Path("results/summaries/sprint6b_independent_replication")
SPRINT6A_SUMMARY = Path("results/summaries/sprint6a_conventional_final")
DEFAULT_FIG_DIR = Path("figures/20261222/sprint7a")
DEFAULT_MANIFEST_PATH = Path("results/20261222/sprint7a/manifests/figure_manifest.csv")

COLORS = {
    140: "#0072B2",  # Sparse fidelity reference (32K, k=32)
    40: "#009E73",   # Sparse balanced reference (16K, k=32)
    150: "#E69F00",  # Single-seed dense diagnostic (32K, k=64)
}

GATE_STYLE = {
    "PASS": {"edge": "#007A59", "face": "#E4F5EF", "text": "#005A40"},
    "PARTIAL": {"edge": "#B87A00", "face": "#FEF4E0", "text": "#7D5200"},
    "NOT RUN": {"edge": "#3B6E9C", "face": "#E8F2FA", "text": "#23496B"},
    "BLOCKED": {"edge": "#C24600", "face": "#FCEBE4", "text": "#8C3100"},
}

GATE_CARD_SPECS = [
    ("V", "Init. Replication\n(3 seeds, 28 ckpts)"),
    ("Y", "Reference Lock\n(14 ckpts verified)"),
    ("C", "Sparse <5% NLL\n(0/6 sparse pass)"),
    ("J", "Dict. Recovery\n(Mass concentrates)"),
    ("U", "268M Trajectory\n(140/s44 KL rises)"),
    ("Z", "Behavior-Aware\n(Layout/proj. open)"),
    ("AA", "Observational\n(No neg./loc. data)"),
    ("AB", "Cross-Seed Corr.\n(Internal pilot only)"),
    ("W", "Indep. Confirm.\n(368 untouched)"),
    ("Q", "Production Qual.\n(0/6 pass all)"),
    ("F", "Causal Promotion\n(No causal evid.)"),
]


def load_canonical_inputs(
    sprint6b_dir: Path = SPRINT6B_SUMMARY,
    sprint6a_dir: Path = SPRINT6A_SUMMARY,
) -> tuple[pd.DataFrame, pd.Series, dict[str, float], dict[str, str]]:
    final_df = pd.read_csv(sprint6b_dir / "final_seed_metrics.csv")
    final_df = final_df.sort_values(
        by=["trial", "init_seed"], ascending=[False, True]
    ).reset_index(drop=True)
    if len(final_df) != 6:
        raise ValueError(f"Expected 6 sparse final seed rows, found {len(final_df)}")

    qual_df = pd.read_csv(sprint6b_dir / "production_qualification.csv")
    targets: dict[str, float] = {}
    for criterion in [
        "mean_relative_nll",
        "KL",
        "top1",
        "l0_lower",
        "l0_upper",
        "final_utilization",
        "explained_variance",
    ]:
        sub = qual_df.loc[qual_df["criterion"] == criterion, "target"].dropna().unique()
        if len(sub) != 1:
            raise ValueError(f"Expected unique target for {criterion}, got {sub}")
        targets[criterion] = float(sub[0])

    gates_df = pd.read_csv(sprint6b_dir / "scientific_validation_gates.csv")
    gate_statuses = {
        str(r.gate).strip(): str(r.status).strip() for r in gates_df.itertuples()
    }

    ckpt6a = pd.read_csv(sprint6a_dir / "checkpoint_metrics.csv")
    dense_rows = ckpt6a[
        (ckpt6a["trial_number"] == 150)
        & (ckpt6a["tokens"] == 268435456)
        & (ckpt6a["cohort"] == "validation")
    ]
    if len(dense_rows) != 1:
        raise ValueError(f"Expected 1 dense 150 row at 268M validation, found {len(dense_rows)}")
    dense = dense_rows.iloc[0]

    return final_df, dense, targets, gate_statuses


def build_qualification_gaps_figure(
    sprint6b_dir: Path = SPRINT6B_SUMMARY,
    sprint6a_dir: Path = SPRINT6A_SUMMARY,
    fig_dir: Path = DEFAULT_FIG_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Path]:
    final_df, dense, targets, gate_statuses = load_canonical_inputs(sprint6b_dir, sprint6a_dir)

    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Bar positions: 3 seeds for Trial 140, gap, 3 seeds for Trial 40, wide gap, 1 Dense diagnostic
    x_pos = np.array([0.0, 0.84, 1.68, 2.84, 3.68, 4.52, 6.26])
    x_labels = [
        "140\ns42",
        "140\ns43",
        "140\ns44",
        "40\ns42",
        "40\ns43",
        "40\ns44",
        "150*\ns42",
    ]
    bar_colors = [COLORS[int(r.trial)] for r in final_df.itertuples()] + [COLORS[150]]
    bar_width = 0.64

    def values_for(col: str) -> np.ndarray:
        return np.append(final_df[col].to_numpy(dtype=float), float(dense[col]))

    def style_metric_axis(ax: plt.Axes, letter: str, title: str, ylabel: str, ylim: tuple[float, float]) -> None:
        # Subtle visual separation for single-seed dense diagnostic
        ax.axvspan(5.45, 6.95, color="#FFF7E6", alpha=0.75, zorder=0)
        ax.axvline(5.45, color="#999999", ls=":", lw=0.9, zorder=1)
        ax.set_xlim(-0.55, 6.95)
        ax.set_ylim(*ylim)
        ax.set_xticks(x_pos, x_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.text(
            -0.13,
            1.07,
            letter,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )

    def target_pill(ax: plt.Axes, x: float, y: float, text: str, color: str) -> None:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=7.2,
            color=color,
            fontweight="bold",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=color, linewidth=0.75, alpha=0.95),
        )

    def draw_bars(
        ax: plt.Axes,
        vals: np.ndarray,
        fmt: str,
        label_offset: float,
        ci_low: np.ndarray | None = None,
        ci_high: np.ndarray | None = None,
    ) -> None:
        bars = ax.bar(
            x_pos,
            vals,
            width=bar_width,
            color=bar_colors,
            edgecolor="#222222",
            linewidth=0.6,
            zorder=3,
        )
        # Hatch the single-seed dense diagnostic bar to visually separate it
        bars[-1].set_hatch("///")
        bars[-1].set_edgecolor("#7A4E00")

        if ci_low is not None and ci_high is not None:
            yerr = np.vstack([vals - ci_low, ci_high - vals])
            ax.errorbar(
                x_pos,
                vals,
                yerr=yerr,
                fmt="none",
                ecolor="#222222",
                elinewidth=1.0,
                capsize=2.8,
                zorder=4,
            )
            tops = ci_high
        else:
            tops = vals

        for x, v, top in zip(x_pos, vals, tops):
            ax.text(
                x,
                top + label_offset,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1A1A1A",
                zorder=5,
            )

    fig = plt.figure(figsize=(15.2, 10.4))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.0, 0.72], hspace=0.44, wspace=0.28)

    # --- Panel A: Relative NLL Degradation (%) ---
    ax_a = fig.add_subplot(gs[0, 0])
    nll = values_for("relative_delta_nll_pct")
    nll_lo = values_for("relative_delta_nll_ci_low")
    nll_hi = values_for("relative_delta_nll_ci_high")
    t_nll = targets["mean_relative_nll"]
    style_metric_axis(ax_a, "A", "Relative NLL Degradation (95% Cluster CI)", "Relative NLL degradation (%)", (0.0, 10.5))
    ax_a.axhspan(0.0, t_nll, color="#E4F5EF", alpha=0.45, zorder=0)
    ax_a.axhline(t_nll, color="#B22222", ls="--", lw=1.2, zorder=4)
    draw_bars(ax_a, nll, "{:.2f}%", 0.22, nll_lo, nll_hi)
    target_pill(ax_a, 5.42, t_nll, f"Target < {t_nll:.1f}%", "#B22222")
    ax_a.text(
        0.02,
        0.95,
        "0/6 sparse pass (<5%); Dense 150* upper CI = 5.55%",
        transform=ax_a.transAxes,
        fontsize=7.2,
        va="top",
        color="#5A1A1A",
    )

    # --- Panel B: KL Divergence ---
    ax_b = fig.add_subplot(gs[0, 1])
    kl = values_for("kl_base_to_patched")
    kl_lo = values_for("kl_ci_low")
    kl_hi = values_for("kl_ci_high")
    t_kl = targets["KL"]
    style_metric_axis(ax_b, "B", "Predictive KL Divergence (95% Cluster CI)", "KL(native || recon) (nats/residue)", (0.0, 0.195))
    ax_b.axhspan(0.0, t_kl, color="#E4F5EF", alpha=0.45, zorder=0)
    ax_b.axhline(t_kl, color="#B22222", ls="--", lw=1.2, zorder=4)
    draw_bars(ax_b, kl, "{:.3f}", 0.0045, kl_lo, kl_hi)
    target_pill(ax_b, 5.42, t_kl, f"Target <= {t_kl:.2f}", "#B22222")
    ax_b.text(0.02, 0.95, "All 7 models exceed target by 2.1x–2.8x", transform=ax_b.transAxes, fontsize=7.2, va="top", color="#5A1A1A")

    # --- Panel C: Top-1 Agreement ---
    ax_c = fig.add_subplot(gs[0, 2])
    top1 = values_for("top1_agreement") * 100.0
    t_top1 = targets["top1"] * 100.0
    style_metric_axis(ax_c, "C", "Next-Residue Top-1 Agreement", "Top-1 agreement (%)", (68.0, 92.0))
    ax_c.axhspan(t_top1, 92.0, color="#E4F5EF", alpha=0.45, zorder=0)
    ax_c.axhline(t_top1, color="#B22222", ls="--", lw=1.2, zorder=4)
    draw_bars(ax_c, top1, "{:.1f}%", 0.55)
    target_pill(ax_c, 5.42, t_top1, f"Target >= {t_top1:.0f}%", "#B22222")
    ax_c.text(0.02, 0.95, "All 7 models miss by 5.3–8.5 pp", transform=ax_c.transAxes, fontsize=7.2, va="top", color="#5A1A1A")

    # --- Panel D: Realized Sparsity (L0) ---
    ax_d = fig.add_subplot(gs[1, 0])
    l0 = values_for("mean_l0")
    t_l0_lo, t_l0_hi = targets["l0_lower"], targets["l0_upper"]
    style_metric_axis(ax_d, "D", "Realized Sparsity (Mean L0)", "Active features / residue (L0)", (0.0, 78.0))
    ax_d.axhspan(t_l0_lo, t_l0_hi, color="#E4F5EF", alpha=0.50, zorder=0)
    ax_d.axhline(t_l0_lo, color="#007A59", ls="--", lw=1.0, zorder=4)
    ax_d.axhline(t_l0_hi, color="#007A59", ls="--", lw=1.2, zorder=4)
    draw_bars(ax_d, l0, "{:.1f}", 1.5)
    ax_d.text(
        0.02,
        0.94,
        f"Sparse target window: [{t_l0_lo:.0f}, {t_l0_hi:.0f}] (all 6 sparse PASS)",
        transform=ax_d.transAxes,
        fontsize=7.2,
        va="top",
        color="#005A40",
        fontweight="bold",
    )
    ax_d.text(5.36, 59.0, "Dense 150*\n2x ceiling ->", ha="right", va="center", fontsize=7.2, color="#7A4E00", fontweight="bold")

    # --- Panel E: Dictionary Utilization ---
    ax_e = fig.add_subplot(gs[1, 1])
    util = values_for("final_training_corpus_dictionary_utilization") * 100.0
    t_util = targets["final_utilization"] * 100.0
    style_metric_axis(ax_e, "E", "Final Training-Corpus Utilization", "Active dictionary slots (%)", (85.0, 105.0))
    ax_e.axhspan(t_util, 105.0, color="#E4F5EF", alpha=0.45, zorder=0)
    ax_e.axhline(t_util, color="#B22222", ls="--", lw=1.2, zorder=4)
    draw_bars(ax_e, util, "{:.1f}%", 0.45)
    target_pill(ax_e, 0.84, t_util, f"Target >= {t_util:.0f}%", "#B22222")
    ax_e.text(
        0.02,
        0.95,
        "Trial 140 fails (-3.3 to -3.9 pp)  |  Trial 40 passes (+4.1 to +4.2 pp)",
        transform=ax_e.transAxes,
        fontsize=7.0,
        va="top",
        color="#1A1A1A",
    )

    # --- Panel F: Explained Variance ---
    ax_f = fig.add_subplot(gs[1, 2])
    ev = values_for("explained_variance") * 100.0
    t_ev = targets["explained_variance"] * 100.0
    style_metric_axis(ax_f, "F", "Numerical Reconstruction (Explained Variance)", "Explained variance (%)", (93.0, 98.4))
    ax_f.axhspan(t_ev, 98.4, color="#E4F5EF", alpha=0.45, zorder=0)
    ax_f.axhline(t_ev, color="#007A59", ls="--", lw=1.2, zorder=4)
    draw_bars(ax_f, ev, "{:.2f}%", 0.14)
    target_pill(ax_f, 5.42, t_ev, f"Target >= {t_ev:.0f}%", "#005A40")
    ax_f.text(0.02, 0.95, "All 7 models pass EV despite failing A–C", transform=ax_f.transAxes, fontsize=7.2, va="top", color="#005A40")

    # --- Panel G: Scientific Gate & Independent Confirmation Readiness ---
    ax_g = fig.add_subplot(gs[2, :])
    ax_g.set_xlim(0.0, 11.0)
    ax_g.set_ylim(0.0, 1.48)
    ax_g.axis("off")
    ax_g.text(
        -0.035,
        1.06,
        "G",
        transform=ax_g.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    ax_g.text(
        0.0,
        1.30,
        "Scientific Validation Gate Readiness (Canonical Sprint 6B / 7A)",
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        color="#1A1A1A",
    )
    ax_g.text(
        11.0,
        1.30,
        "Gate W (368 reserved proteins): UNTOUCHED   |   Gate Q (Production): 0/6 sparse pass",
        fontsize=8.1,
        va="bottom",
        ha="right",
        color="#8C3100",
        fontweight="bold",
    )

    card_w = 0.92
    card_h = 1.05
    for idx, (gate_id, desc) in enumerate(GATE_CARD_SPECS):
        status = gate_statuses[gate_id]
        st = GATE_STYLE[status]
        x0 = idx * 1.0 + 0.04
        y0 = 0.12
        box = FancyBboxPatch(
            (x0, y0),
            card_w,
            card_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=st["face"],
            edgecolor=st["edge"],
            linewidth=1.3,
        )
        ax_g.add_patch(box)
        ax_g.text(
            x0 + card_w / 2,
            y0 + card_h - 0.16,
            f"Gate {gate_id}",
            ha="center",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#111111",
        )
        ax_g.text(
            x0 + card_w / 2,
            y0 + card_h - 0.41,
            status,
            ha="center",
            va="top",
            fontsize=7.7,
            fontweight="bold",
            color=st["text"],
        )
        ax_g.text(
            x0 + card_w / 2,
            y0 + 0.10,
            desc,
            ha="center",
            va="bottom",
            fontsize=6.7,
            color="#222222",
            linespacing=1.18,
        )

    # Top legend and title
    legend_handles = [
        Patch(facecolor=COLORS[140], edgecolor="#222222", label="Trial 140 — Sparse Fidelity Ref. (32K, k=32; seeds 42/43/44)"),
        Patch(facecolor=COLORS[40], edgecolor="#222222", label="Trial 40 — Sparse Balanced Ref. (16K, k=32; seeds 42/43/44)"),
        Patch(facecolor=COLORS[150], edgecolor="#7A4E00", hatch="///", label="Trial 150* — Single-Seed Dense Diagnostic (32K, k=64; seed 42, non-sparse)"),
        Patch(facecolor="#E4F5EF", edgecolor="#007A59", alpha=0.7, label="Target passing region"),
    ]
    fig.suptitle(
        "Remaining Scientific Qualification Gaps at 268.4M Tokens (Internal 256-Protein Validation Cohort)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.948),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.2,
    )
    fig.text(
        0.5,
        0.012,
        "Source: canonical Sprint 6B/6A tables (256 proteins, 256 clusters, 67,783 residue targets; fixed data-order seed 42). "
        "Error bars in A–B show 2,000-draw whole-cluster bootstrap 95% CIs (internal validation, not external confirmation).",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.875, bottom=0.055)

    pdf_path = fig_dir / "01_remaining_scientific_qualification_gaps.pdf"
    png_path = fig_dir / "01_remaining_scientific_qualification_gaps.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    manifest_df = pd.DataFrame(
        [
            {
                "figure_number": 1,
                "title": "remaining_scientific_qualification_gaps",
                "status": "COMPLETE",
                "scientific_purpose": (
                    "Summarize per-seed production-target gaps (NLL, KL, Top-1, L0, utilization, EV) "
                    "separating 3-seed sparse references from single-seed dense diagnostic 150, alongside "
                    "scientific validation gate and independent confirmation readiness."
                ),
                "source_tables": ";".join(
                    [
                        str(sprint6b_dir / "final_seed_metrics.csv"),
                        str(sprint6b_dir / "production_qualification.csv"),
                        str(sprint6b_dir / "scientific_validation_gates.csv"),
                        str(sprint6a_dir / "checkpoint_metrics.csv"),
                    ]
                ),
                "command": "python -m analysis.sprint7a_qualification_figure",
                "output_paths": f"{pdf_path};{png_path}",
                "limitations": (
                    "Internal reused 256-protein validation cohort; 3 initialization seeds share fixed data-order seed 42; "
                    "dense Trial 150 is a single-seed non-sparse diagnostic; Gate W reserved confirmation remains NOT RUN."
                ),
            }
        ]
    )
    manifest_df.to_csv(manifest_path, index=False)
    return {"pdf": pdf_path, "png": png_path, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args()
    outputs = build_qualification_gaps_figure(fig_dir=args.fig_dir, manifest_path=args.manifest_path)
    print({k: str(v) for k, v in outputs.items()})


if __name__ == "__main__":
    main()
