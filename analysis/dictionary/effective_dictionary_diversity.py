"""Sprint 7B Experiment 3: Dictionary utilization versus effective representation
diversity across all 7 training milestones, explicitly separating raw activity,
supported activity, frequency-weighted diversity, and activation-mass diversity.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.independent_replication.replication_analysis import TOKENS, dictionary_file
from analysis.fidelity.behavioral_error_distribution import MANIFEST_DIR, SUMMARY_DIR


def gini_coefficient(values: np.ndarray) -> float:
    """Exact Gini coefficient for non-negative 1D array (0 = uniform, ->1 = concentrated)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("Expected non-empty 1D array")
    if (arr < 0).any() or not np.isfinite(arr).all():
        raise ValueError("Gini requires finite non-negative values")
    total = float(arr.sum())
    if total == 0.0:
        return float("nan")
    s = np.sort(arr)
    n = len(s)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * s)) / (n * total) - (n + 1.0) / n)


def weighted_diversity_metrics(weights: np.ndarray) -> dict[str, float]:
    """Compute inverse-Simpson, Shannon entropy, top-k% share, and Gini from non-negative weights."""
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or (arr < 0).any() or not np.isfinite(arr).all():
        raise ValueError("Expected finite non-negative 1D weight vector")
    width = len(arr)
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Total weight must be positive")
    p = arr / total
    inv_simpson = float(1.0 / np.sum(p * p))
    pos = p[p > 0.0]
    entropy = float(-np.sum(pos * np.log(pos)))
    perplexity = float(np.exp(entropy))
    s_desc = np.sort(p)[::-1]
    k1 = max(1, int(np.ceil(0.01 * width)))
    k5 = max(1, int(np.ceil(0.05 * width)))
    k10 = max(1, int(np.ceil(0.10 * width)))
    active_vals = arr[arr > 0.0]
    return {
        "effective_size_inv_simpson": inv_simpson,
        "effective_size_norm_width": inv_simpson / width,
        "shannon_entropy_nats": entropy,
        "shannon_entropy_norm": entropy / float(np.log(width)),
        "shannon_perplexity": perplexity,
        "shannon_perplexity_norm_width": perplexity / width,
        "top1pct_share": float(s_desc[:k1].sum()),
        "top5pct_share": float(s_desc[:k5].sum()),
        "top10pct_share": float(s_desc[:k10].sum()),
        "gini_all_slots": gini_coefficient(arr),
        "gini_active_slots": gini_coefficient(active_vals) if len(active_vals) > 0 else float("nan"),
    }


def run_experiment_3(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    run_specs = [
        (140, 42, "sparse_fidelity"),
        (140, 43, "sparse_fidelity"),
        (140, 44, "sparse_fidelity"),
        (40, 42, "sparse_balanced"),
        (40, 43, "sparse_balanced"),
        (40, 44, "sparse_balanced"),
        (150, 42, "dense_diagnostic"),
    ]

    traj_rows = []
    for trial, seed, role in run_specs:
        for tokens in TOKENS:
            npz_path = dictionary_file(trial, seed, tokens)
            if not npz_path.exists():
                continue
            z = np.load(npz_path)
            counts = z["final_training_feature_firing_counts"].astype(np.float64)
            act_sum = z["final_training_feature_activation_sum"].astype(np.float64)
            width = len(counts)
            raw_util = float((counts > 0).mean())
            inactive = float((counts == 0).mean())
            rare = float(((counts >= 1) & (counts < 10)).mean())
            supported = float((counts >= 10).mean())

            freq_div = weighted_diversity_metrics(counts)
            mass_div = weighted_diversity_metrics(act_sum)

            row = {
                "trial": trial,
                "seed": seed,
                "role": role,
                "tokens": int(tokens),
                "width": width,
                "raw_utilization": raw_util,
                "inactive_fraction": inactive,
                "rare_fraction": rare,
                "supported_fraction": supported,
                "total_firings": float(counts.sum()),
                "total_activation_mass": float(act_sum.sum()),
            }
            for k, v in freq_div.items():
                row[f"freq_{k}"] = v
            for k, v in mass_div.items():
                row[f"mass_{k}"] = v
            traj_rows.append(row)

    traj_df = pd.DataFrame(traj_rows).sort_values(["trial", "seed", "tokens"]).reset_index(drop=True)

    # Reconcile mass_effective_size_inv_simpson and mass_top1pct_share against Sprint 6B canonical summary
    s6b_dict = pd.read_csv("results/summaries/independent_replication/dictionary_utilization_summary.csv")
    merged = s6b_dict.merge(traj_df, on=["trial", "seed", "tokens"], validate="one_to_one")
    max_eff_diff = float(np.max(np.abs(merged["effective_mass_features"] - merged["mass_effective_size_inv_simpson"])))
    max_util_diff = float(np.max(np.abs(merged["utilization"] - merged["raw_utilization"])))
    max_top1_diff = float(np.max(np.abs(merged["top1pct_mass_share"] - merged["mass_top1pct_share"])))

    # Across-seed summary by (trial, tokens) for Trials 140 and 40
    metric_cols = [
        "raw_utilization",
        "supported_fraction",
        "mass_effective_size_inv_simpson",
        "mass_effective_size_norm_width",
        "mass_shannon_entropy_nats",
        "mass_shannon_entropy_norm",
        "mass_shannon_perplexity",
        "mass_shannon_perplexity_norm_width",
        "mass_top1pct_share",
        "mass_top5pct_share",
        "mass_gini_all_slots",
        "mass_gini_active_slots",
        "freq_effective_size_inv_simpson",
        "freq_effective_size_norm_width",
        "freq_shannon_entropy_norm",
        "freq_top1pct_share",
        "freq_gini_all_slots",
        "freq_gini_active_slots",
    ]
    seed_summary_rows = []
    for (trial, tokens), g in traj_df[traj_df["trial"].isin([140, 40])].groupby(["trial", "tokens"]):
        for col in metric_cols:
            vals = g[col].to_numpy(dtype=float)
            seed_summary_rows.append(
                {
                    "trial": int(trial),
                    "tokens": int(tokens),
                    "metric": col,
                    "n_seeds": int(len(vals)),
                    "mean": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                }
            )

    # Milestone-to-milestone divergence table (67M -> 268M recovery window AND 33M -> 268M full trajectory)
    delta_rows = []
    for (trial, seed, role), g in traj_df.groupby(["trial", "seed", "role"]):
        by_t = g.set_index("tokens")
        for label, t_start, t_end in [
            ("recovery_67M_to_268M", 67108864, 268435456),
            ("full_33M_to_268M", 33554432, 268435456),
        ]:
            if t_start not in by_t.index or t_end not in by_t.index:
                continue
            a, b = by_t.loc[t_start], by_t.loc[t_end]
            delta_rows.append(
                {
                    "trial": int(trial),
                    "seed": int(seed),
                    "role": role,
                    "window": label,
                    "from_tokens": t_start,
                    "to_tokens": t_end,
                    "raw_utilization_delta": float(b["raw_utilization"] - a["raw_utilization"]),
                    "supported_fraction_delta": float(b["supported_fraction"] - a["supported_fraction"]),
                    "mass_inv_simpson_start": float(a["mass_effective_size_inv_simpson"]),
                    "mass_inv_simpson_end": float(b["mass_effective_size_inv_simpson"]),
                    "mass_inv_simpson_pct_change": float(
                        100.0 * (b["mass_effective_size_inv_simpson"] - a["mass_effective_size_inv_simpson"])
                        / a["mass_effective_size_inv_simpson"]
                    ),
                    "freq_inv_simpson_start": float(a["freq_effective_size_inv_simpson"]),
                    "freq_inv_simpson_end": float(b["freq_effective_size_inv_simpson"]),
                    "freq_inv_simpson_pct_change": float(
                        100.0 * (b["freq_effective_size_inv_simpson"] - a["freq_effective_size_inv_simpson"])
                        / a["freq_effective_size_inv_simpson"]
                    ),
                    "mass_shannon_perplexity_pct_change": float(
                        100.0 * (b["mass_shannon_perplexity"] - a["mass_shannon_perplexity"])
                        / a["mass_shannon_perplexity"]
                    ),
                    "mass_top1pct_share_delta_pp": float(100.0 * (b["mass_top1pct_share"] - a["mass_top1pct_share"])),
                    "mass_gini_all_delta": float(b["mass_gini_all_slots"] - a["mass_gini_all_slots"]),
                    "mass_gini_active_delta": float(b["mass_gini_active_slots"] - a["mass_gini_active_slots"]),
                    "freq_gini_active_delta": float(b["freq_gini_active_slots"] - a["freq_gini_active_slots"]),
                }
            )

    paths = {
        "trajectory": summary_dir / "exp3_dictionary_diversity_trajectories.csv",
        "seed_summary": summary_dir / "exp3_dictionary_diversity_seed_summary.csv",
        "window_deltas": summary_dir / "exp3_utilization_vs_diversity_deltas.csv",
        "manifest": manifest_dir / "exp3_manifest.json",
    }
    traj_df.to_csv(paths["trajectory"], index=False)
    pd.DataFrame(seed_summary_rows).to_csv(paths["seed_summary"], index=False)
    pd.DataFrame(delta_rows).to_csv(paths["window_deltas"], index=False)

    manifest = {
        "experiment": "Sprint 7B Experiment 3 — Dictionary Utilization vs Effective Feature Diversity",
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "reconciliation_vs_sprint6b": {
            "max_abs_diff_effective_mass_features": max_eff_diff,
            "max_abs_diff_raw_utilization": max_util_diff,
            "max_abs_diff_top1pct_mass_share": max_top1_diff,
        },
        "n_trajectory_rows": int(len(traj_df)),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_experiment_3()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
