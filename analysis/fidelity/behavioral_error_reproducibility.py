"""Sprint 7B Experiment 2: Reproducibility of behavioral errors across
independent initialization seeds and SAE configurations, including exploratory
balanced-design variance decomposition.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.fidelity.behavioral_error_distribution import (
    MANIFEST_DIR,
    SUMMARY_DIR,
    load_aligned_validation_tables,
)


def paired_cluster_bootstrap_metrics(
    x: np.ndarray,
    y: np.ndarray,
    n_draws: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired whole-cluster bootstrap CIs for correlation and paired differences (x - y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 3:
        raise ValueError("Expected matching 1D arrays of length >= 3")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite values in paired arrays")

    diff = x - y
    sx, sy = pd.Series(x), pd.Series(y)
    r_pt = float(sx.corr(sy))
    rho_pt = float(sx.corr(sy, method="spearman"))
    mean_diff_pt = float(diff.mean())
    med_diff_pt = float(np.median(diff))

    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_draws, n))
    r_draws = np.empty(n_draws, dtype=float)
    rho_draws = np.empty(n_draws, dtype=float)
    md_draws = np.empty(n_draws, dtype=float)
    med_draws = np.empty(n_draws, dtype=float)
    for b in range(n_draws):
        rows = idx[b]
        xb, yb = x[rows], y[rows]
        r_draws[b] = np.corrcoef(xb, yb)[0, 1]
        # Fast rank correlation via argsort of ranks (handles ties via pandas)
        rho_draws[b] = pd.Series(xb).corr(pd.Series(yb), method="spearman")
        db = xb - yb
        md_draws[b] = db.mean()
        med_draws[b] = np.median(db)

    return {
        "pearson": r_pt,
        "pearson_ci_low": float(np.quantile(r_draws, 0.025)),
        "pearson_ci_high": float(np.quantile(r_draws, 0.975)),
        "spearman": rho_pt,
        "spearman_ci_low": float(np.quantile(rho_draws, 0.025)),
        "spearman_ci_high": float(np.quantile(rho_draws, 0.975)),
        "mean_paired_diff": mean_diff_pt,
        "mean_paired_diff_ci_low": float(np.quantile(md_draws, 0.025)),
        "mean_paired_diff_ci_high": float(np.quantile(md_draws, 0.975)),
        "median_paired_diff": med_diff_pt,
        "median_paired_diff_ci_low": float(np.quantile(med_draws, 0.025)),
        "median_paired_diff_ci_high": float(np.quantile(med_draws, 0.975)),
        "sd_paired_diff": float(diff.std(ddof=1)),
    }


def upper_tail_jaccard(x: np.ndarray, y: np.ndarray, top_k: int) -> tuple[int, float]:
    sx = set(np.argsort(x)[-top_k:])
    sy = set(np.argsort(y)[-top_k:])
    inter = len(sx & sy)
    union = len(sx | sy)
    return inter, float(inter / union) if union > 0 else float("nan")


def balanced_nested_variance_decomposition(y: np.ndarray) -> dict[str, float]:
    """Exact orthogonal ANOVA sum-of-squares decomposition for balanced
    (n_proteins, n_configs, n_seeds) array where initialization seeds are nested
    within each configuration.

    Model: y_{p,c,s} = mu + alpha_p + beta_c + (alpha*beta)_{p,c} + gamma_{s(c)} + eps_{p,c,s}
    """
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 3:
        raise ValueError("Expected 3D array (n_proteins, n_configs, n_seeds)")
    n_p, n_c, n_s = arr.shape
    grand = arr.mean()
    mean_p = arr.mean(axis=(1, 2), keepdims=True)
    mean_c = arr.mean(axis=(0, 2), keepdims=True)
    mean_pc = arr.mean(axis=2, keepdims=True)
    mean_cs = arr.mean(axis=0, keepdims=True)

    ss_total = float(np.sum((arr - grand) ** 2))
    ss_protein = float(n_c * n_s * np.sum((mean_p - grand) ** 2))
    ss_config = float(n_p * n_s * np.sum((mean_c - grand) ** 2))
    ss_protein_x_config = float(n_s * np.sum((mean_pc - mean_p - mean_c + grand) ** 2))
    ss_seed_within_config = float(n_p * np.sum((mean_cs - mean_c) ** 2))
    ss_residual = float(np.sum((arr - mean_pc - mean_cs + mean_c) ** 2))

    # Algebraic conservation check
    recon = ss_protein + ss_config + ss_protein_x_config + ss_seed_within_config + ss_residual
    if abs(recon - ss_total) > 1e-6 * max(1.0, ss_total):
        raise AssertionError(f"SS partition mismatch: {recon} vs {ss_total}")

    return {
        "n_proteins": n_p,
        "n_configs": n_c,
        "n_seeds": n_s,
        "ss_total": ss_total,
        "ss_protein": ss_protein,
        "ss_config": ss_config,
        "ss_protein_x_config": ss_protein_x_config,
        "ss_seed_within_config": ss_seed_within_config,
        "ss_residual_protein_x_seed": ss_residual,
        "share_protein": ss_protein / ss_total,
        "share_config": ss_config / ss_total,
        "share_protein_x_config": ss_protein_x_config / ss_total,
        "share_seed_within_config": ss_seed_within_config / ss_total,
        "share_residual_protein_x_seed": ss_residual / ss_total,
        "df_protein": n_p - 1,
        "df_config": n_c - 1,
        "df_protein_x_config": (n_p - 1) * (n_c - 1),
        "df_seed_within_config": n_c * (n_s - 1),
        "df_residual": n_c * (n_p - 1) * (n_s - 1),
    }


def within_config_variance_decomposition(y: np.ndarray) -> dict[str, float]:
    """Balanced two-way ANOVA decomposition (n_proteins, n_seeds) within one config."""
    arr = np.asarray(y, dtype=float)
    n_p, n_s = arr.shape
    grand = arr.mean()
    mean_p = arr.mean(axis=1, keepdims=True)
    mean_s = arr.mean(axis=0, keepdims=True)
    ss_total = float(np.sum((arr - grand) ** 2))
    ss_protein = float(n_s * np.sum((mean_p - grand) ** 2))
    ss_seed = float(n_p * np.sum((mean_s - grand) ** 2))
    ss_resid = float(np.sum((arr - mean_p - mean_s + grand) ** 2))
    ms_p = ss_protein / (n_p - 1)
    ms_e = ss_resid / ((n_p - 1) * (n_s - 1))
    # Consistency ICC(C,1) for single seed measurement
    icc_single = float((ms_p - ms_e) / (ms_p + (n_s - 1) * ms_e))
    return {
        "share_protein": ss_protein / ss_total,
        "share_seed": ss_seed / ss_total,
        "share_residual": ss_resid / ss_total,
        "icc_single_seed": icc_single,
        "within_protein_sd_mean": float(arr.std(axis=1, ddof=1).mean()),
        "within_protein_sd_median": float(np.median(arr.std(axis=1, ddof=1))),
        "between_protein_sd_of_means": float(arr.mean(axis=1).std(ddof=1)),
    }


def run_experiment_2(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
    n_boot: int = 2000,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    tables = load_aligned_validation_tables()
    metrics = ["relative_nll_degradation_pct", "delta_nll", "kl_base_to_patched"]
    seeds = [42, 43, 44]

    pairwise_rows = []
    pref_rows = []
    var_rows = []
    within_var_rows = []
    tail_membership_rows = []

    for metric in metrics:
        # 1. Within-configuration pairwise seed reproducibility
        for trial in [140, 40]:
            for sa, sb in itertools.combinations(seeds, 2):
                xa = tables[(trial, sa)][metric].to_numpy(dtype=float)
                xb = tables[(trial, sb)][metric].to_numpy(dtype=float)
                stats = paired_cluster_bootstrap_metrics(xa, xb, n_draws=n_boot, seed=42)
                c5, j5 = upper_tail_jaccard(xa, xb, 13)
                c10, j10 = upper_tail_jaccard(xa, xb, 26)
                pairwise_rows.append(
                    {
                        "comparison_type": "within_config_seed_pair",
                        "metric": metric,
                        "trial_a": trial,
                        "seed_a": sa,
                        "trial_b": trial,
                        "seed_b": sb,
                        **stats,
                        "top5pct_overlap_n": c5,
                        "top5pct_jaccard": j5,
                        "top10pct_overlap_n": c10,
                        "top10pct_jaccard": j10,
                    }
                )

            # All-3-seed upper-tail intersection
            mat = np.stack([tables[(trial, s)][metric].to_numpy(dtype=float) for s in seeds], axis=1)
            for frac, k in [(0.05, 13), (0.10, 26), (0.20, 51)]:
                sets = [set(np.argsort(mat[:, j])[-k:]) for j in range(3)]
                in_all3 = len(sets[0] & sets[1] & sets[2])
                in_any = len(sets[0] | sets[1] | sets[2])
                in_atleast2 = len((sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2]))
                tail_membership_rows.append(
                    {
                        "scope": f"trial_{trial}_across_3_seeds",
                        "metric": metric,
                        "tail_label": f"top_{int(frac*100)}pct",
                        "k_per_seed": k,
                        "in_all_3_seeds": in_all3,
                        "in_at_least_2_seeds": in_atleast2,
                        "in_any_seed": in_any,
                        "all3_over_k_fraction": in_all3 / k,
                        "all3_over_union_jaccard3": in_all3 / in_any,
                    }
                )

            wv = within_config_variance_decomposition(mat)
            within_var_rows.append({"trial": trial, "metric": metric, **wv})

        # 2. Cross-configuration comparisons (140 minus 40, per seed and 3-seed mean)
        m140 = np.stack([tables[(140, s)][metric].to_numpy(dtype=float) for s in seeds], axis=1)
        m40 = np.stack([tables[(40, s)][metric].to_numpy(dtype=float) for s in seeds], axis=1)
        mean140 = m140.mean(axis=1)
        mean40 = m40.mean(axis=1)

        for idx_s, s in enumerate(seeds):
            stats = paired_cluster_bootstrap_metrics(m140[:, idx_s], m40[:, idx_s], n_draws=n_boot, seed=42)
            c5, j5 = upper_tail_jaccard(m140[:, idx_s], m40[:, idx_s], 13)
            c10, j10 = upper_tail_jaccard(m140[:, idx_s], m40[:, idx_s], 26)
            pairwise_rows.append(
                {
                    "comparison_type": "cross_config_same_seed_label",
                    "metric": metric,
                    "trial_a": 140,
                    "seed_a": s,
                    "trial_b": 40,
                    "seed_b": s,
                    **stats,
                    "top5pct_overlap_n": c5,
                    "top5pct_jaccard": j5,
                    "top10pct_overlap_n": c10,
                    "top10pct_jaccard": j10,
                }
            )

        mean_stats = paired_cluster_bootstrap_metrics(mean140, mean40, n_draws=n_boot, seed=42)
        c5, j5 = upper_tail_jaccard(mean140, mean40, 13)
        c10, j10 = upper_tail_jaccard(mean140, mean40, 26)
        pairwise_rows.append(
            {
                "comparison_type": "cross_config_3seed_mean",
                "metric": metric,
                "trial_a": 140,
                "seed_a": 0,
                "trial_b": 40,
                "seed_b": 0,
                **mean_stats,
                "top5pct_overlap_n": c5,
                "top5pct_jaccard": j5,
                "top10pct_overlap_n": c10,
                "top10pct_jaccard": j10,
            }
        )

        # 3. Configuration preference consistency across all 3×3=9 cross-config seed pairs AND matched-index 3 seeds
        # Note: since seeds 42/43/44 are independent initializations per config, check BOTH:
        # (a) matched seed-index pairs (42v42, 43v43, 44v44) AND
        # (b) strict all-9-pair dominance (max_s(140) < min_s(40) vs max_s(40) < min_s(140))!
        wins_140_matched = (m140 < m40).sum(axis=1)  # 0..3
        strict_140_all9 = (m140.max(axis=1) < m40.min(axis=1))
        strict_40_all9 = (m40.max(axis=1) < m140.min(axis=1))
        pref_rows.append(
            {
                "metric": metric,
                "n_proteins": 256,
                "matched_140_better_all3_n": int((wins_140_matched == 3).sum()),
                "matched_140_better_all3_frac": float((wins_140_matched == 3).mean()),
                "matched_40_better_all3_n": int((wins_140_matched == 0).sum()),
                "matched_40_better_all3_frac": float((wins_140_matched == 0).mean()),
                "matched_mixed_across_seeds_n": int(((wins_140_matched == 1) | (wins_140_matched == 2)).sum()),
                "matched_mixed_across_seeds_frac": float(((wins_140_matched == 1) | (wins_140_matched == 2)).mean()),
                "strict_all9_140_better_n": int(strict_140_all9.sum()),
                "strict_all9_140_better_frac": float(strict_140_all9.mean()),
                "strict_all9_40_better_n": int(strict_40_all9.sum()),
                "strict_all9_40_better_frac": float(strict_40_all9.mean()),
                "strict_all9_overlapping_n": int((~(strict_140_all9 | strict_40_all9)).sum()),
                "strict_all9_overlapping_frac": float((~(strict_140_all9 | strict_40_all9)).mean()),
                "mean3_140_better_n": int((mean140 < mean40).sum()),
                "mean3_140_better_frac": float((mean140 < mean40).mean()),
            }
        )

        # 4. Exploratory balanced nested variance decomposition with whole-protein bootstrap CIs
        y3d = np.stack([m140, m40], axis=1)  # (256, 2, 3)
        vd = balanced_nested_variance_decomposition(y3d)
        rng = np.random.default_rng(42)
        boot_shares = {k: [] for k in [
            "share_protein",
            "share_config",
            "share_protein_x_config",
            "share_seed_within_config",
            "share_residual_protein_x_seed",
        ]}
        for _ in range(n_boot):
            idx_p = rng.integers(0, y3d.shape[0], size=y3d.shape[0])
            b_vd = balanced_nested_variance_decomposition(y3d[idx_p])
            for k in boot_shares:
                boot_shares[k].append(b_vd[k])
        for k, vals in boot_shares.items():
            vd[f"{k}_ci_low"] = float(np.quantile(vals, 0.025))
            vd[f"{k}_ci_high"] = float(np.quantile(vals, 0.975))
        var_rows.append({"metric": metric, "scope": "EXPLORATORY_balanced_nested_ANOVA_3seeds_fixed_data_order", **vd})

    paths = {
        "pairwise": summary_dir / "exp2_error_reproducibility_pairwise.csv",
        "preference": summary_dir / "exp2_configuration_preference_consistency.csv",
        "variance_decomp": summary_dir / "exp2_variance_decomposition_exploratory.csv",
        "within_variance": summary_dir / "exp2_within_config_variance_summary.csv",
        "tail_membership": summary_dir / "exp2_upper_tail_membership_consistency.csv",
        "manifest": manifest_dir / "exp2_manifest.json",
    }
    pd.DataFrame(pairwise_rows).to_csv(paths["pairwise"], index=False)
    pd.DataFrame(pref_rows).to_csv(paths["preference"], index=False)
    pd.DataFrame(var_rows).to_csv(paths["variance_decomp"], index=False)
    pd.DataFrame(within_var_rows).to_csv(paths["within_variance"], index=False)
    pd.DataFrame(tail_membership_rows).to_csv(paths["tail_membership"], index=False)

    manifest = {
        "experiment": "Sprint 7B Experiment 2 — Behavioral Error Reproducibility and Variance Decomposition",
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "n_proteins": 256,
        "n_configs": 2,
        "n_seeds_per_config": 3,
        "bootstrap_draws": n_boot,
        "bootstrap_seed": 42,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_experiment_2()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
