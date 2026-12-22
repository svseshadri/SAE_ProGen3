"""Sprint 7B Experiment 1: Behavioral error distribution, tail concentration, and
relative-vs-absolute NLL sensitivity across locked 268.4M validation evaluations.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.independent_replication.replication_analysis import TOKENS, load_sequences

SUMMARY_DIR = Path("results/summaries/behavioral_error_and_diversity")
MANIFEST_DIR = Path("results/20261222/sprint7b/manifests")
FINAL_TOKENS = TOKENS[-1]  # 268,435,456
RUN_SPECS = [
    (140, 42, "sparse_fidelity"),
    (140, 43, "sparse_fidelity"),
    (140, 44, "sparse_fidelity"),
    (40, 42, "sparse_balanced"),
    (40, 43, "sparse_balanced"),
    (40, 44, "sparse_balanced"),
    (150, 42, "dense_diagnostic"),
]


def load_aligned_validation_tables() -> dict[tuple[int, int], pd.DataFrame]:
    """Load and verify exact protein-key alignment across all 7 validation tables."""
    tables: dict[tuple[int, int], pd.DataFrame] = {}
    ref_keys: pd.DataFrame | None = None
    for trial, seed, _ in RUN_SPECS:
        df = load_sequences(trial, seed, FINAL_TOKENS)
        df = df.sort_values(["accession", "source_sequence_id", "cluster_id"]).reset_index(drop=True)
        keys = df[["accession", "source_sequence_id", "cluster_id", "n_target_residues"]]
        if ref_keys is None:
            ref_keys = keys
        elif not keys.equals(ref_keys):
            raise ValueError(f"Protein/cluster key mismatch for trial {trial} seed {seed}")
        tables[(trial, seed)] = df
    return tables


def cluster_bootstrap_stat(
    values: np.ndarray,
    stat_fn,
    n_draws: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Whole-protein (=whole-cluster, 1 seq/cluster) bootstrap estimate and 95% CI."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError("Bootstrap input must be a non-empty finite 1D array")
    point = float(stat_fn(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_draws, len(arr)))
    draws = np.array([float(stat_fn(arr[row])) for row in idx], dtype=float)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return point, float(lo), float(hi)


def compute_positive_tail_shares(values: np.ndarray, fractions=(0.01, 0.05, 0.10, 0.20)) -> dict[str, float]:
    """Compute share of total positive degradation contributed by highest-error observations."""
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values in tail share calculation")
    pos = np.maximum(arr, 0.0)
    pos_sorted = np.sort(pos)[::-1]
    net_sorted = np.sort(arr)[::-1]
    total_pos = float(pos_sorted.sum())
    total_net = float(arr.sum())
    n = len(arr)
    out: dict[str, float] = {
        "total_positive_sum": total_pos,
        "total_net_sum": total_net,
        "n_positive": int((arr > 0).sum()),
    }
    for frac in fractions:
        k = max(1, int(np.ceil(frac * n)))
        tag = f"top{int(round(frac * 100))}pct"
        out[f"{tag}_k"] = k
        out[f"{tag}_pos_share"] = float(pos_sorted[:k].sum() / total_pos) if total_pos > 0 else float("nan")
        out[f"{tag}_net_share"] = float(net_sorted[:k].sum() / total_net) if total_net != 0 else float("nan")
    return out


def compute_sensitivity_means(values: np.ndarray) -> dict[str, float]:
    """Descriptive mean sensitivity to upper-tail trimming and winsorization."""
    arr = np.asarray(values, dtype=float)
    s = np.sort(arr)
    n = len(s)
    k1 = max(1, int(np.ceil(0.01 * n)))
    k5 = max(1, int(np.ceil(0.05 * n)))
    k10 = max(1, int(np.ceil(0.10 * n)))
    q99, q95, q90 = np.quantile(s, [0.99, 0.95, 0.90])
    q01, q05 = np.quantile(s, [0.01, 0.05])
    return {
        "full_mean": float(s.mean()),
        "full_median": float(np.median(s)),
        "trim_top1pct_mean": float(s[:-k1].mean()),
        "trim_top5pct_mean": float(s[:-k5].mean()),
        "trim_top10pct_mean": float(s[:-k10].mean()),
        "winsor_upper_q99_mean": float(np.minimum(s, q99).mean()),
        "winsor_upper_q95_mean": float(np.minimum(s, q95).mean()),
        "winsor_upper_q90_mean": float(np.minimum(s, q90).mean()),
        "winsor_two_sided_q01_q99_mean": float(np.clip(s, q01, q99).mean()),
        "winsor_two_sided_q05_q95_mean": float(np.clip(s, q05, q95).mean()),
        "k_top1pct": k1,
        "k_top5pct": k5,
        "k_top10pct": k10,
    }


def distribution_row(
    trial: int,
    seed: int,
    role: str,
    metric: str,
    values: np.ndarray,
    n_boot: int = 2000,
) -> dict[str, float | int | str]:
    arr = np.asarray(values, dtype=float)
    q = np.quantile(arr, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    mean_pt, mean_lo, mean_hi = cluster_bootstrap_stat(arr, np.mean, n_draws=n_boot, seed=42)
    med_pt, med_lo, med_hi = cluster_bootstrap_stat(arr, np.median, n_draws=n_boot, seed=42)
    row: dict[str, float | int | str] = {
        "trial": trial,
        "seed": seed,
        "role": role,
        "metric": metric,
        "n_proteins": int(len(arr)),
        "mean": mean_pt,
        "mean_ci_low": mean_lo,
        "mean_ci_high": mean_hi,
        "median": med_pt,
        "median_ci_low": med_lo,
        "median_ci_high": med_hi,
        "mean_minus_median": float(mean_pt - med_pt),
        "sd": float(arr.std(ddof=1)),
        "iqr": float(q[4] - q[2]),
        "min": float(arr.min()),
        "q05": float(q[0]),
        "q10": float(q[1]),
        "q25": float(q[2]),
        "q50": float(q[3]),
        "q75": float(q[4]),
        "q90": float(q[5]),
        "q95": float(q[6]),
        "q99": float(q[7]),
        "max": float(arr.max()),
        "frac_improved_lt0": float((arr < 0.0).mean()),
        "n_improved_lt0": int((arr < 0.0).sum()),
    }
    if metric == "relative_nll_degradation_pct":
        for thresh in [5.0, 10.0, 20.0, 50.0]:
            tag = int(thresh)
            row[f"frac_gt_{tag}pct"] = float((arr > thresh).mean())
            row[f"n_gt_{tag}pct"] = int((arr > thresh).sum())
    return row


def run_experiment_1(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
    n_boot: int = 2000,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    tables = load_aligned_validation_tables()
    dist_rows = []
    tail_rows = []
    sens_rows = []
    cum_rows = []
    rel_abs_rows = []

    for trial, seed, role in RUN_SPECS:
        df = tables[(trial, seed)]
        for metric in ["relative_nll_degradation_pct", "delta_nll", "kl_base_to_patched"]:
            vals = df[metric].to_numpy(dtype=float)
            dist_rows.append(distribution_row(trial, seed, role, metric, vals, n_boot=n_boot))

            if metric in ("relative_nll_degradation_pct", "delta_nll"):
                tail = compute_positive_tail_shares(vals)
                # Bootstrap CIs on top-5% and top-10% positive-share concentration
                _, t5_lo, t5_hi = cluster_bootstrap_stat(
                    vals,
                    lambda x: compute_positive_tail_shares(x, fractions=(0.05,))["top5pct_pos_share"],
                    n_draws=n_boot,
                    seed=42,
                )
                _, t10_lo, t10_hi = cluster_bootstrap_stat(
                    vals,
                    lambda x: compute_positive_tail_shares(x, fractions=(0.10,))["top10pct_pos_share"],
                    n_draws=n_boot,
                    seed=42,
                )
                tail_rows.append(
                    {
                        "trial": trial,
                        "seed": seed,
                        "role": role,
                        "metric": metric,
                        **tail,
                        "top5pct_pos_share_ci_low": t5_lo,
                        "top5pct_pos_share_ci_high": t5_hi,
                        "top10pct_pos_share_ci_low": t10_lo,
                        "top10pct_pos_share_ci_high": t10_hi,
                    }
                )

                sens = compute_sensitivity_means(vals)
                # Bootstrap CIs on trimmed and winsorized means
                for key, fn in [
                    ("trim_top1pct_mean", lambda x: compute_sensitivity_means(x)["trim_top1pct_mean"]),
                    ("trim_top5pct_mean", lambda x: compute_sensitivity_means(x)["trim_top5pct_mean"]),
                    ("trim_top10pct_mean", lambda x: compute_sensitivity_means(x)["trim_top10pct_mean"]),
                    ("winsor_upper_q95_mean", lambda x: compute_sensitivity_means(x)["winsor_upper_q95_mean"]),
                    ("winsor_upper_q90_mean", lambda x: compute_sensitivity_means(x)["winsor_upper_q90_mean"]),
                ]:
                    _, lo, hi = cluster_bootstrap_stat(vals, fn, n_draws=n_boot, seed=42)
                    sens[f"{key}_ci_low"] = lo
                    sens[f"{key}_ci_high"] = hi
                sens_rows.append(
                    {
                        "trial": trial,
                        "seed": seed,
                        "role": role,
                        "metric": metric,
                        "scope": "descriptive_sensitivity_only_original_qualification_unchanged",
                        **sens,
                    }
                )

                pos = np.sort(np.maximum(vals, 0.0))[::-1]
                pos_sum = float(pos.sum())
                cum = np.cumsum(pos) / pos_sum if pos_sum > 0 else np.full_like(pos, np.nan)
                for rank_idx, share in enumerate(cum, start=1):
                    cum_rows.append(
                        {
                            "trial": trial,
                            "seed": seed,
                            "role": role,
                            "metric": metric,
                            "top_k": rank_idx,
                            "top_fraction": rank_idx / len(pos),
                            "cumulative_positive_share": float(share),
                        }
                    )

        # Relative vs absolute NLL denominator sensitivity
        rel = df["relative_nll_degradation_pct"].to_numpy(dtype=float)
        ab = df["delta_nll"].to_numpy(dtype=float)
        base = df["base_nll"].to_numpy(dtype=float)
        inv_base = 1.0 / base
        k13 = 13  # ~5%
        k26 = 26  # ~10%
        top13_rel = set(np.argsort(rel)[-k13:])
        top13_abs = set(np.argsort(ab)[-k13:])
        top26_rel = set(np.argsort(rel)[-k26:])
        top26_abs = set(np.argsort(ab)[-k26:])

        s_rel = pd.Series(rel)
        s_abs = pd.Series(ab)
        s_base = pd.Series(base)
        s_inv = pd.Series(inv_base)
        top26_mask = np.zeros(len(rel), dtype=bool)
        top26_mask[list(top26_rel)] = True

        rel_abs_rows.append(
            {
                "trial": trial,
                "seed": seed,
                "role": role,
                "pearson_rel_vs_abs": float(s_rel.corr(s_abs)),
                "spearman_rel_vs_abs": float(s_rel.corr(s_abs, method="spearman")),
                "pearson_rel_vs_base_nll": float(s_rel.corr(s_base)),
                "spearman_rel_vs_base_nll": float(s_rel.corr(s_base, method="spearman")),
                "pearson_rel_vs_inv_base_nll": float(s_rel.corr(s_inv)),
                "pearson_abs_vs_base_nll": float(s_abs.corr(s_base)),
                "spearman_abs_vs_base_nll": float(s_abs.corr(s_base, method="spearman")),
                "top5pct_overlap_count": len(top13_rel & top13_abs),
                "top5pct_jaccard": len(top13_rel & top13_abs) / len(top13_rel | top13_abs),
                "top10pct_overlap_count": len(top26_rel & top26_abs),
                "top10pct_jaccard": len(top26_rel & top26_abs) / len(top26_rel | top26_abs),
                "median_base_nll_top10pct_rel": float(np.median(base[top26_mask])),
                "median_base_nll_remaining90pct_rel": float(np.median(base[~top26_mask])),
                "mean_base_nll_top10pct_rel": float(np.mean(base[top26_mask])),
                "mean_base_nll_remaining90pct_rel": float(np.mean(base[~top26_mask])),
                "median_delta_nll_top10pct_rel": float(np.median(ab[top26_mask])),
                "median_delta_nll_remaining90pct_rel": float(np.median(ab[~top26_mask])),
                "min_base_nll_top10pct_rel": float(np.min(base[top26_mask])),
                "min_base_nll_cohort": float(np.min(base)),
                "max_base_nll_cohort": float(np.max(base)),
            }
        )

    # Also build per-protein compact table for plotting Panel A/B directly without raw paths
    per_protein_rows = []
    for trial, seed, role in RUN_SPECS:
        df = tables[(trial, seed)]
        for r in df.itertuples():
            per_protein_rows.append(
                {
                    "trial": trial,
                    "seed": seed,
                    "role": role,
                    "accession": r.accession,
                    "source_sequence_id": int(r.source_sequence_id),
                    "cluster_id": r.cluster_id,
                    "n_target_residues": int(r.n_target_residues),
                    "base_nll": float(r.base_nll),
                    "patched_nll": float(r.patched_nll),
                    "delta_nll": float(r.delta_nll),
                    "relative_nll_degradation_pct": float(r.relative_nll_degradation_pct),
                    "kl_base_to_patched": float(r.kl_base_to_patched),
                    "top1_agreement": float(r.top1_agreement),
                    "nmse": float(r.nmse),
                }
            )

    paths = {
        "distribution": summary_dir / "exp1_behavioral_error_distribution.csv",
        "tail_contribution": summary_dir / "exp1_tail_contribution.csv",
        "mean_sensitivity": summary_dir / "exp1_mean_sensitivity.csv",
        "cumulative_curve": summary_dir / "exp1_cumulative_positive_contribution.csv",
        "rel_vs_abs": summary_dir / "exp1_relative_vs_absolute_sensitivity.csv",
        "matched_observations": summary_dir / "exp1_matched_per_protein_observations.csv",
        "manifest": manifest_dir / "exp1_manifest.json",
    }
    pd.DataFrame(dist_rows).to_csv(paths["distribution"], index=False)
    pd.DataFrame(tail_rows).to_csv(paths["tail_contribution"], index=False)
    pd.DataFrame(sens_rows).to_csv(paths["mean_sensitivity"], index=False)
    pd.DataFrame(cum_rows).to_csv(paths["cumulative_curve"], index=False)
    pd.DataFrame(rel_abs_rows).to_csv(paths["rel_vs_abs"], index=False)
    pd.DataFrame(per_protein_rows).to_csv(paths["matched_observations"], index=False)

    # Reconcile full means against canonical final_seed_metrics.csv
    canonical_final = pd.read_csv("results/summaries/independent_replication/final_seed_metrics.csv")
    dist_df = pd.DataFrame(dist_rows)
    reconcile_diffs = []
    for r in canonical_final.itertuples():
        sub = dist_df[
            (dist_df["trial"] == r.trial)
            & (dist_df["seed"] == r.init_seed)
            & (dist_df["metric"] == "relative_nll_degradation_pct")
        ].iloc[0]
        reconcile_diffs.append(abs(float(sub["mean"]) - float(r.relative_delta_nll_pct)))

    manifest = {
        "experiment": "Sprint 7B Experiment 1 — Behavioral Error Distribution and Tail Concentration",
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "tokens": FINAL_TOKENS,
        "n_proteins": 256,
        "n_clusters": 256,
        "n_valid_residue_tokens": 67783,
        "bootstrap_draws": n_boot,
        "bootstrap_seed": 42,
        "canonical_mean_reconciliation_max_abs_diff": float(max(reconcile_diffs)),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_experiment_1()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
