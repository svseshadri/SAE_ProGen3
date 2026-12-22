"""Sprint 7C publication-quality figures (Figures 1–3) built directly from
newly executed Sprint 7C standalone experimental outputs.

Exports vector PDF (Type 42 fonts) and 300-DPI PNG, plus figure_manifest.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

SUMMARY_7C = Path("results/summaries/sprint7c_standalone_experiments")
DEFAULT_FIG_DIR = Path("figures/20261222/sprint7c")
DEFAULT_MANIFEST = Path("results/20261222/sprint7c/manifests/figure_manifest.csv")

C_KL = "#012169"     # Duke blue — sparse behavior-aware (MSE + KL)
C_MSE = "#6E6E6E"    # Neutral gray — sparse conventional (MSE-only)
C_DENSE = "#CC7A00"  # Muted orange — dense diagnostic
C_PUB = "#008080"    # Teal — public digits benchmark
C_FAIL = "#A61C1C"   # Crimson — negative/defect highlight
C_PASS = "#007A59"   # Green — pass highlight


def _apply_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _letter(ax: plt.Axes, ch: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def build_figure_1(fig_dir: Path, s7c: Path) -> dict[str, str]:
    runs = pd.read_csv(s7c / "exp1_synthetic_replication_runs.csv")
    paired = pd.read_csv(s7c / "exp1_synthetic_dataset_paired_summary.csv").sort_values("dataset_seed")
    agg = pd.read_csv(s7c / "exp1_synthetic_aggregate_summary.csv").set_index("metric")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))
    ds_seeds = paired["dataset_seed"].to_list()
    x = np.arange(len(ds_seeds))
    x_lbls = [f"DS\n{s}" for s in ds_seeds]

    # --- Panel A: Per-Dataset Held-Out Predictive KL (all 72 runs visible) ---
    ax = axes[0]
    _letter(ax, "A")
    conds = [
        ("MSE_only_k8", C_MSE, -0.25, "MSE-only (k=8)"),
        ("MSE_plus_KL_k8_lam0.05", C_KL, 0.0, "MSE + 0.05·KL (k=8)"),
        ("Dense_MSE_only_k16", C_DENSE, 0.25, "Dense MSE (k=16)"),
    ]
    for cname, col, dx, lbl in conds:
        sub = runs[runs["condition"] == cname]
        means = [sub[sub["dataset_seed"] == ds]["kl_base_to_patched"].mean() for ds in ds_seeds]
        ax.bar(x + dx, means, width=0.23, color=col, alpha=0.82, edgecolor="#222222", lw=0.5, label=lbl)
        for i, ds in enumerate(ds_seeds):
            pts = sub[sub["dataset_seed"] == ds]["kl_base_to_patched"].to_numpy()
            ax.scatter(np.full(len(pts), i + dx) + np.linspace(-0.04, 0.04, len(pts)), pts, color="#111111", s=10, zorder=5)
    ax.set_xticks(x, x_lbls)
    ax.set(
        title="Held-Out Predictive KL Across 8 Independent Datasets",
        ylabel="KL(native || reconstructed) (nats)",
        ylim=(0.0, 0.98),
    )
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white")
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    # --- Panel B: Within-Dataset Paired KL Difference + Aggregate 95% CI ---
    ax = axes[1]
    _letter(ax, "B")
    p_kl = agg.loc["primary_paired_kl_diff_nats"]
    y_pos = np.arange(len(ds_seeds) + 1)[::-1]
    ax.axvline(0.0, color="#222222", ls="--", lw=1.0)
    ax.axvspan(p_kl["t_ci95_low"], p_kl["t_ci95_high"], color=C_KL, alpha=0.10, zorder=0)

    for idx, r in enumerate(paired.itertuples()):
        y_i = y_pos[idx]
        ax.errorbar(
            r.paired_kl_diff_mean,
            y_i,
            xerr=r.paired_kl_diff_sd_across_inits,
            fmt="o",
            color=C_KL,
            ecolor=C_KL,
            capsize=3,
            ms=5.5,
            lw=1.2,
            zorder=4,
        )
        ax.text(
            r.paired_kl_diff_mean - r.paired_kl_diff_sd_across_inits - 0.012,
            y_i,
            f"{r.paired_kl_diff_mean:.3f} (−{r.paired_kl_rel_reduction_pct:.1f}%)",
            ha="right",
            va="center",
            fontsize=7.0,
            color="#1A1A1A",
        )

    # Aggregate row (bottom)
    ax.axhline(0.5, color="#BBBBBB", ls=":", lw=0.9)
    ax.errorbar(
        p_kl["mean"],
        0,
        xerr=[[p_kl["mean"] - p_kl["t_ci95_low"]], [p_kl["t_ci95_high"] - p_kl["mean"]]],
        fmt="D",
        color=C_FAIL,
        ecolor=C_FAIL,
        capsize=4,
        ms=6.5,
        lw=1.8,
        zorder=5,
    )
    ax.text(
        p_kl["t_ci95_high"] + 0.012,
        0,
        f"Mean {p_kl['mean']:.3f}\n95% t-CI [{p_kl['t_ci95_low']:.3f}, {p_kl['t_ci95_high']:.3f}]",
        ha="left",
        va="center",
        fontsize=6.9,
        color=C_FAIL,
        fontweight="bold",
    )
    ax.set_yticks(y_pos, [f"Dataset {s}" for s in ds_seeds] + ["Across-DS\nMean (n=8)"])
    ax.set(
        title="Paired KL Change (MSE+KL − MSE-only; 8/8 Improved)",
        xlabel="Paired KL difference (nats; negative = improvement)",
        xlim=(-0.56, 0.09),
        ylim=(-0.85, len(ds_seeds) + 0.65),
    )
    ax.grid(axis="x", color="#EAEAEA", lw=0.6)

    # --- Panel C: KL Reduction vs EV Trade-off & Top-1 Gain ---
    ax = axes[2]
    _letter(ax, "C")
    ev_d = paired["paired_ev_diff_pp_mean"].to_numpy()
    kl_r = paired["paired_kl_rel_reduction_pct"].to_numpy()
    top1_d = paired["paired_top1_diff_pp_mean"].to_numpy()

    sc = ax.scatter(ev_d, kl_r, c=top1_d, cmap="viridis", s=65, edgecolor="#111111", lw=0.7, zorder=4)
    for r in paired.itertuples():
        dx_t = 0.04 if r.dataset_seed not in (3003, 3002) else 0.04
        dy_t = 0.9 if r.dataset_seed != 3006 else -1.9
        ax.text(r.paired_ev_diff_pp_mean + dx_t, r.paired_kl_rel_reduction_pct + dy_t, f"{int(r.dataset_seed)}", fontsize=7.0, color="#222222")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cbar.set_label("Top-1 agreement gain (pp)", fontsize=7.6)
    ax.axhline(agg.loc["primary_kl_relative_reduction_pct", "mean"], color=C_KL, ls="--", lw=1.0)
    ax.axvline(agg.loc["paired_ev_diff_pp", "mean"], color=C_MSE, ls=":", lw=1.0)
    ax.text(
        0.04,
        0.95,
        f"Mean KL reduction: {agg.loc['primary_kl_relative_reduction_pct','mean']:.1f}% ± {agg.loc['primary_kl_relative_reduction_pct','sd']:.1f}%\n"
        f"Mean EV change: {agg.loc['paired_ev_diff_pp','mean']:.2f} ± {agg.loc['paired_ev_diff_pp','sd']:.2f} pp\n"
        f"Mean rel. NLL change: {agg.loc['paired_rel_nll_diff_pp','mean']:.1f} pp (8/8)\n"
        f"Wilcoxon p = {p_kl['wilcoxon_pvalue']:.4f}, t-test p = {p_kl['t_pvalue']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Behavioral Gain vs Numerical EV Trade-Off (n=8 Datasets)",
        xlabel="Paired explained variance change (pp)",
        ylabel="Relative KL reduction (%)",
        xlim=(-2.05, -0.50),
        ylim=(10.0, 45.0),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    fig.suptitle("Independent Replication of Behavioral Fidelity Improvements (8 Synthetic Datasets, 72 New SAEs)", fontsize=12.0, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.01,
        "Each dataset uses a distinct dataset seed (3001–3008), head seed, and data-order seed with 3 matched init seeds (101–103) and locked λ=0.05 (zero retuning). "
        "Isolated non-biological synthetic benchmark; does NOT establish ProGen-3 production qualification.",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.94), w_pad=2.0)

    pdf_p = fig_dir / "01_independent_replication_behavioral_fidelity.pdf"
    png_p = fig_dir / "01_independent_replication_behavioral_fidelity.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 1,
        "title": "independent_replication_behavioral_fidelity",
        "status": "COMPLETE",
        "scientific_purpose": "Report independent replication of Sprint 7B standalone behavior-aware KL reduction across 8 newly generated synthetic datasets (3 init seeds each).",
        "source_tables": ";".join(
            str(s7c / fn)
            for fn in [
                "exp1_synthetic_replication_runs.csv",
                "exp1_synthetic_dataset_paired_summary.csv",
                "exp1_synthetic_aggregate_summary.csv",
            ]
        ),
        "command": "python -m analysis.sprint7c_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "Synthetic 64-D non-biological sparse-factor datasets only; does not establish generalization to public datasets or ProGen-3.",
    }


def build_figure_2(fig_dir: Path, s7c: Path) -> dict[str, str]:
    syn_runs = pd.read_csv(s7c / "exp1_synthetic_replication_runs.csv")
    syn_agg = pd.read_csv(s7c / "exp1_synthetic_aggregate_summary.csv").set_index("metric")
    dig_dev = pd.read_csv(s7c / "exp2_digits_dev_lambda_grid.csv").sort_values("kl_lambda")
    dig_runs = pd.read_csv(s7c / "exp2_digits_assessment_runs.csv")
    dig_sp = pd.read_csv(s7c / "exp2_digits_split_paired_summary.csv")
    dig_agg = pd.read_csv(s7c / "exp2_digits_aggregate_summary.csv").set_index("metric")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))

    # --- Panel A: Synthetic Benchmark EV vs KL ---
    ax = axes[0, 0]
    _letter(ax, "A")
    for cname, col, mk, lbl in [
        ("MSE_only_k8", C_MSE, "o", "MSE-only (k=8, n=24)"),
        ("MSE_plus_KL_k8_lam0.05", C_KL, "s", "MSE + 0.05·KL (k=8, n=24)"),
        ("Dense_MSE_only_k16", C_DENSE, "^", "Dense MSE (k=16, n=24)"),
    ]:
        sub = syn_runs[syn_runs["condition"] == cname]
        ax.scatter(sub["explained_variance"] * 100, sub["kl_base_to_patched"], color=col, marker=mk, s=28, alpha=0.80, edgecolor="#222222", lw=0.4, label=lbl)
    ax.set(
        title="Synthetic Replication (8 Datasets): High EV with Wide KL Divergence",
        xlabel="Explained variance (%)",
        ylabel="Held-out KL(native || recon) (nats)",
        xlim=(93.0, 98.2),
        ylim=(0.20, 0.92),
    )
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel B: Public Digits Benchmark EV vs KL (log y) ---
    ax = axes[0, 1]
    _letter(ax, "B")
    kl_cond = [c for c in dig_runs["condition"].unique() if "MSE_plus_KL" in c][0]
    for cname, col, mk, lbl in [
        ("Sparse_MSE_only_k6", C_MSE, "o", "Sparse MSE-only (k=6, n=15)"),
        (kl_cond, C_PUB, "s", f"Sparse MSE+KL ({kl_cond.split('_')[-1]}, n=15)"),
        ("Dense_MSE_only_k16", C_DENSE, "^", "Dense MSE (k=16, n=15)"),
    ]:
        sub = dig_runs[dig_runs["condition"] == cname]
        ax.scatter(sub["explained_variance"] * 100, sub["kl_base_to_patched"], color=col, marker=mk, s=30, alpha=0.82, edgecolor="#222222", lw=0.4, label=lbl)
    ax.set_yscale("log")
    ax.text(
        0.03,
        0.08,
        f"Native digit classifier acc: {100*dig_sp['native_accuracy'].mean():.2f}%\n"
        f"Sparse MSE-only acc: {100*dig_sp['mse_only_accuracy'].mean():.2f}%  |  KL: {dig_sp['mse_only_kl'].mean():.3f}\n"
        f"Sparse MSE+KL acc: {100*dig_sp['mse_plus_kl_accuracy'].mean():.2f}%  |  KL: {dig_sp['mse_plus_kl_kl'].mean():.3f}\n"
        f"Dense k=16 acc: {100*dig_sp['dense_accuracy'].mean():.2f}%  |  KL: {dig_sp['dense_kl'].mean():.3f}",
        transform=ax.transAxes,
        va="bottom",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.set(
        title="Public sklearn Digits (5 Splits): EV vs KL (Log Scale)",
        xlabel="Explained variance (%)",
        ylabel="Held-out KL(native || recon) (nats, log scale)",
        xlim=(35.0, 100.0),
        ylim=(0.005, 3.0),
    )
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white")
    ax.grid(color="#EAEAEA", lw=0.6)

    # --- Panel C: Digits Dev Lambda Sweep & Gradient-Norm Imbalance ---
    ax = axes[1, 0]
    _letter(ax, "C")
    x_l = np.arange(len(dig_dev))
    lam_labels = [f"{v:g}" for v in dig_dev["kl_lambda"]]
    grad_ratio = dig_dev["mean_scaled_kl_grad_norm"] / dig_dev["mean_mse_grad_norm"]

    ax.plot(x_l, dig_dev["kl_base_to_patched"], color=C_PUB, marker="o", lw=1.7, ms=5.5, label="Dev KL (split 501)")
    ax.set_xticks(x_l, lam_labels)
    ax.set(
        title="Public Digits Dev λ-Sweep: Unconstrained Selection Picks 8.1× Grad Ratio",
        xlabel="KL weight λ (dev split 501, utilization 23%–29% < 85% gate)",
        ylabel="Development KL (nats)",
        ylim=(0.0, 0.033),
    )
    ax.grid(color="#EAEAEA", lw=0.6)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.bar(x_l, grad_ratio, width=0.42, color=C_FAIL, alpha=0.28, edgecolor=C_FAIL, lw=0.7, label="||g_KL|| / ||g_MSE|| ratio")
    ax_r.set_ylabel("Gradient norm ratio ||λ·g_KL|| / ||g_MSE||", color=C_FAIL)
    ax_r.set_ylim(0.0, 10.0)
    for i, gr in enumerate(grad_ratio):
        if gr > 0:
            ax_r.text(i, gr + 0.25, f"{gr:.1f}×", ha="center", va="bottom", fontsize=6.9, color=C_FAIL, fontweight="bold")
    ax.annotate(
        "Fallback selected λ=1.0\n(lowest dev KL, 8.1× ratio)",
        xy=(len(x_l) - 1, dig_dev["kl_base_to_patched"].iloc[-1]),
        xytext=(3.2, 0.004),
        fontsize=7.0,
        color=C_FAIL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_FAIL),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, frameon=True, facecolor="white")

    # --- Panel D: Cross-Task Paired Comparison (Positive Replication vs Negative Generalization) ---
    ax = axes[1, 1]
    _letter(ax, "D")
    syn_p = syn_agg.loc["primary_paired_kl_diff_nats"]
    dig_p = dig_agg.loc["paired_kl_diff_nats"]
    ax.axhline(0.0, color="#222222", ls="--", lw=1.0)

    # Plot individual dataset/split paired diffs + 95% t-CI
    syn_vals = pd.read_csv(s7c / "exp1_synthetic_dataset_paired_summary.csv")["paired_kl_diff_mean"].to_numpy()
    dig_vals = dig_sp["paired_kl_diff"].to_numpy()

    ax.scatter(np.zeros(len(syn_vals)) + np.linspace(-0.12, 0.12, len(syn_vals)), syn_vals, color=C_KL, s=36, alpha=0.85, zorder=4)
    ax.errorbar(
        0,
        syn_p["mean"],
        yerr=[[syn_p["mean"] - syn_p["t_ci95_low"]], [syn_p["t_ci95_high"] - syn_p["mean"]]],
        fmt="D",
        color="#111111",
        ecolor="#111111",
        capsize=5,
        ms=6.5,
        lw=1.8,
        zorder=5,
    )
    ax.scatter(np.ones(len(dig_vals)) + np.linspace(-0.10, 0.10, len(dig_vals)), dig_vals, color=C_PUB, s=36, alpha=0.85, zorder=4)
    ax.errorbar(
        1,
        dig_p["mean"],
        yerr=[[dig_p["mean"] - dig_p["t_ci95_low"]], [dig_p["t_ci95_high"] - dig_p["mean"]]],
        fmt="D",
        color=C_FAIL,
        ecolor=C_FAIL,
        capsize=5,
        ms=6.5,
        lw=1.8,
        zorder=5,
    )
    ax.text(
        0,
        -0.335,
        f"REPRODUCED (8/8)\nMean {syn_p['mean']:.3f} nats\n(−28.8%, p=0.0003)",
        ha="center",
        va="top",
        fontsize=7.3,
        color=C_KL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF3FA", ec=C_KL),
    )
    ax.text(
        1,
        dig_p["t_ci95_high"] + 0.03,
        f"NOT GENERALIZED (2/5)\nMean {dig_p['mean']:+.4f} nats\n(95% CI spans 0, p=0.99)",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color=C_FAIL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FCEBE4", ec=C_FAIL),
    )
    ax.set_xticks([0, 1], ["Synthetic Replication\n(8 Datasets, λ=0.05,\ngrad ratio ~1.4×)", "Public sklearn Digits\n(5 Splits, λ=1.0 fallback,\ngrad ratio 8.1×)"])
    ax.set(
        title="Paired Held-Out KL Change Across Tasks (Mean & 95% t-CI)",
        ylabel="Paired KL change: MSE+KL − MSE-only (nats)",
        xlim=(-0.55, 1.55),
        ylim=(-0.50, 0.36),
    )
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    fig.suptitle("Reconstruction Accuracy Versus Predictive Fidelity Across Independent Non-Biological Benchmarks", fontsize=12.0, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.008,
        "Both tasks are strictly isolated non-biological CPU benchmarks (zero ProGen-3 or protein data).\n"
        "Behavior-aware KL training reproduces under gradient-balanced λ=0.05 on synthetic tasks (8/8) but does NOT generalize under imbalanced λ=1.0 fallback on sklearn digits (2/5).",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.048, 0.99, 0.945), h_pad=2.3, w_pad=2.2)

    pdf_p = fig_dir / "02_reconstruction_vs_predictive_fidelity_across_tasks.pdf"
    png_p = fig_dir / "02_reconstruction_vs_predictive_fidelity_across_tasks.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 2,
        "title": "reconstruction_vs_predictive_fidelity_across_tasks",
        "status": "COMPLETE",
        "scientific_purpose": "Contrast reconstruction-vs-predictive behavior across the 8 synthetic replications and the independent public sklearn digits benchmark, preserving the negative generalization outcome.",
        "source_tables": ";".join(
            str(s7c / fn)
            for fn in [
                "exp1_synthetic_replication_runs.csv",
                "exp1_synthetic_aggregate_summary.csv",
                "exp2_digits_dev_lambda_grid.csv",
                "exp2_digits_assessment_runs.csv",
                "exp2_digits_split_paired_summary.csv",
                "exp2_digits_aggregate_summary.csv",
            ]
        ),
        "command": "python -m analysis.sprint7c_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "Standalone non-biological benchmarks only; digits dev fallback triggered by low utilization (<85%) on 256-slot overparameterized SAE.",
    }


def build_figure_3(fig_dir: Path, s7c: Path) -> dict[str, str]:
    rec = pd.read_csv(s7c / "exp3_checkpoint_recovery.csv")
    inf = pd.read_csv(s7c / "exp3_inference_consistency.csv")
    perf = pd.read_csv(s7c / "exp3_operational_performance.csv")
    fail = pd.read_csv(s7c / "exp3_failure_handling_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4))

    # --- Panel A: Inference Consistency (Log Scale Numerical Deviations) ---
    ax = axes[0]
    _letter(ax, "A")
    cond_labels = {
        "repeat_5x_fp32_bs4096": "5× Repeat\n(fp32, bs=4096)",
        "layout_fp32_bs256": "Batch=256\n(fp32)",
        "layout_fp32_bs16": "Batch=16\n(fp32)",
        "layout_fp32_serial_bs1": "Serial bs=1\n(fp32)",
        "precision_fp64_bs4096": "FP64 Ref\n(bs=4096)",
        "precision_bf16_bs4096": "BF16\n(bs=4096)",
        "precision_bf16_serial_bs1": "BF16 Serial\n(bs=1)",
    }
    floor = 1e-9
    y_i = np.arange(len(inf))[::-1]
    logit_d = np.maximum(inf["patched_logits_max_abs_diff_vs_ref"].to_numpy(), floor)
    xhat_d = np.maximum(inf["xhat_max_abs_diff_vs_ref"].to_numpy(), floor)
    kl_d = np.maximum(inf["kl_abs_diff_vs_ref"].to_numpy(), floor)

    h = 0.25
    ax.barh(y_i + h, logit_d, height=h, color=C_FAIL, alpha=0.85, edgecolor="#222222", lw=0.4, label="Max |Δ patched logits|")
    ax.barh(y_i, xhat_d, height=h, color=C_KL, alpha=0.85, edgecolor="#222222", lw=0.4, label="Max |Δ x_hat|")
    ax.barh(y_i - h, kl_d, height=h, color=C_PUB, alpha=0.85, edgecolor="#222222", lw=0.4, label="|Δ KL| (nats)")
    ax.set_xscale("log")
    ax.set_xlim(5e-10, 40.0)
    ax.axvline(floor, color="#888888", ls=":", lw=0.8)
    for row_idx, r in enumerate(inf.itertuples()):
        yi = y_i[row_idx]
        if r.patched_logits_max_abs_diff_vs_ref == 0.0:
            ax.text(2e-9, yi, "Exact 0.0", va="center", ha="left", fontsize=6.9, color=C_PASS, fontweight="bold")
        else:
            ax.text(
                r.patched_logits_max_abs_diff_vs_ref * 1.35,
                yi + h,
                f"{r.patched_logits_max_abs_diff_vs_ref:.2e}" if r.patched_logits_max_abs_diff_vs_ref < 0.01 else f"{r.patched_logits_max_abs_diff_vs_ref:.2f}",
                va="center",
                ha="left",
                fontsize=6.7,
                color="#222222",
            )
    ax.set_yticks(y_i, [cond_labels.get(c, c) for c in inf["condition"]])
    ax.set(
        title="Inference Deviation vs FP32 Full-Batch Ref.",
        xlabel="Max absolute difference (log scale; 1e-9 = exact 0.0)",
    )
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white")
    ax.grid(axis="x", color="#EAEAEA", lw=0.6)

    # --- Panel B: CPU Throughput & Checkpoint I/O Profile ---
    ax = axes[1]
    _letter(ax, "B")
    tp_items = [
        ("Train MSE-only\n(bs=256)", perf.loc[perf["benchmark"] == "train_mse_only_k8_200steps", "samples_per_sec"].iloc[0], C_MSE),
        ("Train MSE+KL\n(bs=256)", perf.loc[perf["benchmark"] == "train_mse_plus_kl_k8_200steps", "samples_per_sec"].iloc[0], C_KL),
        ("Eval fp32\n(bs=1)", inf.loc[inf["condition"] == "layout_fp32_serial_bs1", "throughput_samples_per_sec"].iloc[0], C_PUB),
        ("Eval fp32\n(bs=256)", inf.loc[inf["condition"] == "layout_fp32_bs256", "throughput_samples_per_sec"].iloc[0], C_PUB),
        ("Eval fp32\n(bs=4096)", inf.loc[inf["condition"] == "repeat_5x_fp32_bs4096", "throughput_samples_per_sec"].iloc[0], C_PUB),
        ("Eval bf16\n(bs=4096)", inf.loc[inf["condition"] == "precision_bf16_bs4096", "throughput_samples_per_sec"].iloc[0], C_DENSE),
    ]
    xb = np.arange(len(tp_items))
    vals_tp = [t[1] for t in tp_items]
    cols_tp = [t[2] for t in tp_items]
    ax.bar(xb, vals_tp, width=0.58, color=cols_tp, alpha=0.85, edgecolor="#222222", lw=0.6)
    ax.set_yscale("log")
    ax.set_ylim(1e3, 1.5e6)
    for i, v in enumerate(vals_tp):
        ax.text(i, v * 1.18, f"{v/1e3:.1f}k/s", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xb, [t[0] for t in tp_items], rotation=18)
    ax.set(
        title="Measured CPU Throughput (4 Threads, d=64, d_sae=256)",
        ylabel="Throughput (samples / sec, log scale)",
    )
    p256 = perf.loc[perf["benchmark"] == "train_mse_only_k8_200steps"].iloc[0]
    p4k = perf.loc[perf["benchmark"] == "checkpoint_io_scaled_d4096_k32"].iloc[0]
    ax.text(
        0.03,
        0.96,
        f"Checkpoint I/O & Memory:\n"
        f"  d_sae=256: {p256['checkpoint_bytes']/1024:.0f} KB (save {p256['checkpoint_save_ms']:.1f}ms, load {p256['checkpoint_load_ms']:.1f}ms)\n"
        f"  d_sae=4096: {p4k['checkpoint_bytes']/(1024**2):.2f} MB (save {p4k['checkpoint_save_ms']:.1f}ms, load {p4k['checkpoint_load_ms']:.1f}ms)\n"
        f"  Process max RSS: {p256['process_max_rss_mib']:.0f} MiB",
        transform=ax.transAxes,
        va="top",
        fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.95),
    )
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)

    # --- Panel C: Recovery & Failure-Handling Scorecard ---
    ax = axes[2]
    _letter(ax, "C")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    ax.set_title("Recovery & Failure-Handling Audit Matrix", fontweight="bold", pad=8)

    proto_def = int(((fail["implementation"] == "sprint7b_prototype") & (fail["status"] == "FAIL_DEFECT")).sum())
    proto_tot = int((fail["implementation"] == "sprint7b_prototype").sum())
    hard_pass = int(((fail["implementation"] == "sprint7c_hardened") & (fail["status"] == "PASS")).sum())
    hard_tot = int((fail["implementation"] == "sprint7c_hardened").sum())
    rec_pass = int((rec["status"] == "PASS").sum())

    cards = [
        (
            "6.1 Checkpoint Recovery (In-Proc, Fresh Subprocess, Round-Trip)",
            f"{rec_pass}/{len(rec)} EXACT ZERO (0.0)",
            "Model, AdamW state, Python/NumPy/Torch RNGs,\n120 batch hashes & KL/EV/NLL = 0.0 diff",
            "#E4F5EF",
            C_PASS,
        ),
        (
            "6.4 Sprint 7B Prototype Failure Audit (Before Hardening)",
            f"{proto_def}/{proto_tot} DEFECTS FOUND",
            "Silently accepted NaN input, k=0,\nand k>d_sae at initialization",
            "#FCEBE4",
            C_FAIL,
        ),
        (
            "6.4 Sprint 7C Hardened Failure & Atomic-Write Audit",
            f"{hard_pass}/{hard_tot} PASS (FAIL-CLOSED)",
            "Explicit ValueError on NaN/Inf, k=0, k>d_sae,\nbad dims/norm/schema; crash-safe atomic write",
            "#E4F5EF",
            C_PASS,
        ),
        (
            "Out-of-Scope Untested Condition (Preserved Explicit)",
            "UNTESTED (CPU SESSION)",
            "GPU CUDA & ProGen-3 bf16 cross-process recovery\nnot run without GPU authorization",
            "#EEF3FA",
            C_KL,
        ),
    ]
    y_top = 9.5
    for title_c, badge, desc, fc, ec in cards:
        box = FancyBboxPatch((0.15, y_top - 2.15), 9.7, 2.05, boxstyle="round,pad=0.05,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(box)
        ax.text(0.4, y_top - 0.28, title_c, fontsize=7.2, fontweight="bold", color="#111111", va="top")
        ax.text(0.4, y_top - 0.82, badge, fontsize=7.6, fontweight="bold", color=ec, va="top")
        ax.text(0.4, y_top - 1.32, desc, fontsize=6.5, color="#222222", va="top", linespacing=1.22)
        y_top -= 2.38

    fig.suptitle("Operational Reliability, Numerical Repeatability, and Failure-Handling Audit (CPU Standalone)", fontsize=12.0, fontweight="bold", y=0.99)
    fig.text(
        0.5,
        0.01,
        "Measured on coltrane.egr.duke.edu (Python 3.10.20, PyTorch 2.5.1+cu124, 4 CPU threads, deterministic algorithms on). "
        "Note Panel A: CPU bfloat16 amplifies Top-K patched-logit drift to 3.72 (vs 0.13 native), mirroring ProGen-3 bf16 sensitivity.",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#444444",
    )
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.94), w_pad=1.9)

    pdf_p = fig_dir / "03_operational_reliability_and_repeatability.pdf"
    png_p = fig_dir / "03_operational_reliability_and_repeatability.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return {
        "figure_number": 3,
        "title": "operational_reliability_and_repeatability",
        "status": "COMPLETE",
        "scientific_purpose": "Report exact checkpoint/subprocess recovery parity, inference numerical consistency across layouts/precisions, CPU operational throughput, and prototype-vs-hardened failure handling.",
        "source_tables": ";".join(
            str(s7c / fn)
            for fn in [
                "exp3_checkpoint_recovery.csv",
                "exp3_inference_consistency.csv",
                "exp3_operational_performance.csv",
                "exp3_failure_handling_audit.csv",
            ]
        ),
        "command": "python -m analysis.sprint7c_figures",
        "output_paths": f"{pdf_p};{png_p}",
        "limitations": "CPU-only standalone benchmark; GPU/CUDA and ProGen-3 bf16 cross-process recovery remain untested.",
    }


def build_all_sprint7c_figures(
    fig_dir: Path = DEFAULT_FIG_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    s7c: Path = SUMMARY_7C,
) -> list[dict[str, str]]:
    _apply_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        build_figure_1(fig_dir, s7c),
        build_figure_2(fig_dir, s7c),
        build_figure_3(fig_dir, s7c),
    ]
    pd.DataFrame(entries).to_csv(manifest_path, index=False)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    entries = build_all_sprint7c_figures(fig_dir=args.fig_dir, manifest_path=args.manifest)
    for e in entries:
        print(f"Figure {e['figure_number']}: {e['output_paths']}")


if __name__ == "__main__":
    main()
