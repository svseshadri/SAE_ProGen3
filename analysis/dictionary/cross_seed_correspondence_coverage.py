"""Sprint 7B Experiment 4: Cross-seed correspondence coverage, cosine-stratified
assessment coverage, and support-threshold sensitivity from existing Sprint 6B
geometry and activation correspondence artifacts.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from analysis.fidelity.behavioral_error_distribution import MANIFEST_DIR, SUMMARY_DIR

S6B_SUMMARY = Path("results/summaries/independent_replication")
S6B_ACT_RAW = Path("results/20261213/sprint6b/activation_correspondence")

COSINE_BINS = [(-1.01, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
COSINE_LABELS = ["<0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", ">=0.9"]
SUPPORT_THRESHOLDS = [1, 3, 5, 10, 15, 20, 30, 50, 100]


def run_experiment_4(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    geo_df = pd.read_csv(S6B_SUMMARY / "cross_seed_geometry_summary.csv")
    act_df = pd.read_csv(S6B_SUMMARY / "activation_correspondence_summary.csv")
    cat_df = pd.read_csv(S6B_SUMMARY / "correspondence_categories.csv")

    coverage_rows = []
    bin_rows = []
    support_rows = []
    reconcile_diffs = []

    for trial in [140, 40]:
        for sa, sb in itertools.combinations([42, 43, 44], 2):
            geom_raw = pd.read_csv(S6B_ACT_RAW / f"trial{trial}_{sa}_{sb}_geometric_match_per_feature.csv")
            ctrl_raw = pd.read_csv(S6B_ACT_RAW / f"trial{trial}_{sa}_{sb}_development_prevalence_control_per_feature.csv")
            if len(geom_raw) != len(ctrl_raw):
                raise ValueError(f"Row mismatch for trial {trial} ({sa},{sb})")

            n_total = len(geom_raw)
            g_elig = geom_raw["eligible"].to_numpy(dtype=bool)
            c_elig = ctrl_raw["eligible"].to_numpy(dtype=bool)
            common = g_elig & c_elig

            # Reconcile against canonical Sprint 6B summary
            s_geom = act_df[
                (act_df["trial"] == trial)
                & (act_df["seed_a"] == sa)
                & (act_df["seed_b"] == sb)
                & (act_df["kind"] == "geometric_match")
            ].iloc[0]
            s_ctrl = act_df[
                (act_df["trial"] == trial)
                & (act_df["seed_a"] == sa)
                & (act_df["seed_b"] == sb)
                & (act_df["kind"] == "development_prevalence_control")
            ].iloc[0]
            reconcile_diffs.append(abs(int(g_elig.sum()) - int(s_geom["eligible_matches"])))
            reconcile_diffs.append(abs(int(common.sum()) - int(s_geom["common_eligible_n"])))
            reconcile_diffs.append(
                abs(float(geom_raw.loc[common, "pearson"].mean()) - float(s_geom["pearson_common_mean"]))
            )

            g_fwd = geo_df[
                (geo_df["trial"] == trial)
                & (geo_df["seed_a"] == sa)
                & (geo_df["seed_b"] == sb)
                & (geo_df["direction"] == "forward")
            ].set_index("kind")
            cat_row = cat_df[
                (cat_df["trial"] == trial) & (cat_df["seed_a"] == sa) & (cat_df["seed_b"] == sb)
            ].iloc[0]

            g_pearson_all = geom_raw.loc[g_elig, "pearson"].to_numpy(dtype=float)
            strong_act_ge05 = int((g_pearson_all >= 0.5).sum())
            strong_act_ge07 = int((g_pearson_all >= 0.7).sum())
            strong_geom_mask = geom_raw["geometric_cosine"].to_numpy(dtype=float) >= 0.8
            strong_geom_assess_mask = strong_geom_mask & g_elig
            strong_geom_pearson_ge05 = int((geom_raw.loc[strong_geom_assess_mask, "pearson"] >= 0.5).sum())

            coverage_rows.append(
                {
                    "trial": trial,
                    "seed_a": sa,
                    "seed_b": sb,
                    "total_matches": n_total,
                    "actual_mean_cosine": float(g_fwd.loc["actual", "mean_cosine"]),
                    "actual_median_cosine": float(g_fwd.loc["actual", "median_cosine"]),
                    "actual_reciprocal_fraction": float(g_fwd.loc["actual", "reciprocal_fraction"]),
                    "isotropic_null_mean_cosine": float(g_fwd.loc["isotropic_width_matched", "mean_cosine"]),
                    "rotated_null_mean_cosine": float(g_fwd.loc["rotated_target_Gram_preserved", "mean_cosine"]),
                    "exploratory_moment_null_mean_cosine": float(
                        g_fwd.loc["EXPLORATORY_coordinate_moment_matched", "mean_cosine"]
                    ),
                    "strong_geometry_ge08_n": int(cat_row["strong_geometry_ge08"]),
                    "strong_geometry_ge08_frac": float(cat_row["strong_geometry_ge08"] / n_total),
                    "strong_geometry_assessable_n": int(cat_row["strong_geometry_assessable"]),
                    "strong_geometry_assessable_frac_of_strong": float(
                        cat_row["strong_geometry_assessable"] / cat_row["strong_geometry_ge08"]
                    ),
                    "assessable_n": int(g_elig.sum()),
                    "assessable_frac": float(g_elig.mean()),
                    "unassessable_n": int((~g_elig).sum()),
                    "unassessable_frac": float((~g_elig).mean()),
                    "common_eligible_n": int(common.sum()),
                    "common_eligible_frac_of_dict": float(common.mean()),
                    "geom_pearson_mean_all_assessable": float(s_geom["pearson_mean"]),
                    "geom_pearson_common_mean": float(s_geom["pearson_common_mean"]),
                    "ctrl_pearson_common_mean": float(s_ctrl["pearson_common_mean"]),
                    "geom_jaccard_common_mean": float(s_geom["jaccard_common_mean"]),
                    "ctrl_jaccard_common_mean": float(s_ctrl["jaccard_common_mean"]),
                    "geom_act_corr_spearman": float(s_geom["geometric_activation_spearman"]),
                    "verified_r_ge05_n": strong_act_ge05,
                    "verified_r_ge05_frac_of_assessable": float(strong_act_ge05 / g_elig.sum()),
                    "verified_r_ge05_frac_of_entire_dict": float(strong_act_ge05 / n_total),
                    "verified_r_ge07_n": strong_act_ge07,
                    "verified_r_ge07_frac_of_entire_dict": float(strong_act_ge07 / n_total),
                    "strong_geom_and_r_ge05_n": strong_geom_pearson_ge05,
                    "strong_geom_and_r_ge05_frac_of_entire_dict": float(strong_geom_pearson_ge05 / n_total),
                }
            )

            # Cosine-stratified assessment coverage and conditional correspondence
            cos = geom_raw["geometric_cosine"].to_numpy(dtype=float)
            sx = geom_raw["support_x"].to_numpy(dtype=float)
            sy = geom_raw["support_y"].to_numpy(dtype=float)
            for (lo, hi), label in zip(COSINE_BINS, COSINE_LABELS):
                in_bin = (cos >= lo) & (cos < hi)
                n_bin = int(in_bin.sum())
                in_assess = in_bin & g_elig
                in_common = in_bin & common
                bin_rows.append(
                    {
                        "trial": trial,
                        "seed_a": sa,
                        "seed_b": sb,
                        "cosine_bin": label,
                        "bin_low": lo,
                        "bin_high": hi,
                        "n_features": n_bin,
                        "n_assessable": int(in_assess.sum()),
                        "assessable_fraction": float(in_assess.sum() / n_bin) if n_bin > 0 else float("nan"),
                        "unassessable_fraction": float((n_bin - in_assess.sum()) / n_bin) if n_bin > 0 else float("nan"),
                        "n_common_eligible": int(in_common.sum()),
                        "geom_pearson_mean_assessable": float(geom_raw.loc[in_assess, "pearson"].mean())
                        if in_assess.any()
                        else float("nan"),
                        "geom_pearson_median_assessable": float(geom_raw.loc[in_assess, "pearson"].median())
                        if in_assess.any()
                        else float("nan"),
                        "geom_pearson_mean_common": float(geom_raw.loc[in_common, "pearson"].mean())
                        if in_common.any()
                        else float("nan"),
                        "ctrl_pearson_mean_common": float(ctrl_raw.loc[in_common, "pearson"].mean())
                        if in_common.any()
                        else float("nan"),
                        "median_min_support_xy": float(np.median(np.minimum(sx[in_bin], sy[in_bin])))
                        if n_bin > 0
                        else float("nan"),
                    }
                )

            # Support-threshold sensitivity
            csx = ctrl_raw["support_x"].to_numpy(dtype=float)
            csy = ctrl_raw["support_y"].to_numpy(dtype=float)
            for min_sup in SUPPORT_THRESHOLDS:
                g_sup = (sx >= min_sup) & (sy >= min_sup)
                c_sup = (csx >= min_sup) & (csy >= min_sup)
                # Saved correlations are defined for eligible rows (historical support >= 10 + nonzero var)
                g_eval = g_sup & g_elig
                common_eval = g_eval & c_sup & c_elig
                support_rows.append(
                    {
                        "trial": trial,
                        "seed_a": sa,
                        "seed_b": sb,
                        "min_support_both": min_sup,
                        "geom_meeting_support_n": int(g_sup.sum()),
                        "geom_meeting_support_frac": float(g_sup.mean()),
                        "unassessable_below_support_frac": float((~g_sup).mean()),
                        "geom_evaluable_n": int(g_eval.sum()),
                        "common_evaluable_n": int(common_eval.sum()),
                        "geom_pearson_mean": float(geom_raw.loc[g_eval, "pearson"].mean())
                        if (min_sup >= 10 and g_eval.any())
                        else float("nan"),
                        "geom_pearson_common_mean": float(geom_raw.loc[common_eval, "pearson"].mean())
                        if (min_sup >= 10 and common_eval.any())
                        else float("nan"),
                        "ctrl_pearson_common_mean": float(ctrl_raw.loc[common_eval, "pearson"].mean())
                        if (min_sup >= 10 and common_eval.any())
                        else float("nan"),
                        "correlation_scope": (
                            "exact_from_saved_per_feature_correlations"
                            if min_sup >= 10
                            else "coverage_only_correlations_uncomputed_below_historical_min10_threshold"
                        ),
                    }
                )

    cov_df = pd.DataFrame(coverage_rows)
    # Configuration-level aggregation across the 3 seed pairs
    agg_cols = [
        "actual_mean_cosine",
        "actual_reciprocal_fraction",
        "strong_geometry_ge08_frac",
        "strong_geometry_assessable_frac_of_strong",
        "assessable_frac",
        "unassessable_frac",
        "common_eligible_frac_of_dict",
        "geom_pearson_common_mean",
        "ctrl_pearson_common_mean",
        "verified_r_ge05_frac_of_assessable",
        "verified_r_ge05_frac_of_entire_dict",
        "verified_r_ge07_frac_of_entire_dict",
    ]
    config_agg_rows = []
    for trial, g in cov_df.groupby("trial"):
        row = {"trial": int(trial), "n_seed_pairs": int(len(g))}
        for col in agg_cols:
            vals = g[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_min"] = float(vals.min())
            row[f"{col}_max"] = float(vals.max())
        config_agg_rows.append(row)

    paths = {
        "coverage_summary": summary_dir / "exp4_coverage_adjusted_correspondence.csv",
        "config_summary": summary_dir / "exp4_correspondence_by_configuration.csv",
        "cosine_bins": summary_dir / "exp4_cosine_bin_coverage_and_correspondence.csv",
        "support_sensitivity": summary_dir / "exp4_support_threshold_sensitivity.csv",
        "manifest": manifest_dir / "exp4_manifest.json",
    }
    cov_df.to_csv(paths["coverage_summary"], index=False)
    pd.DataFrame(config_agg_rows).to_csv(paths["config_summary"], index=False)
    pd.DataFrame(bin_rows).to_csv(paths["cosine_bins"], index=False)
    pd.DataFrame(support_rows).to_csv(paths["support_sensitivity"], index=False)

    manifest = {
        "experiment": "Sprint 7B Experiment 4 — Cross-Seed Correspondence and Assessment Coverage",
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "reconciliation_max_abs_diff": float(max(reconcile_diffs)),
        "assessment_panel_proteins": 32,
        "assessment_panel_residues": 8471,
        "development_panel_proteins": 32,
        "development_panel_residues": 8502,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_experiment_4()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
