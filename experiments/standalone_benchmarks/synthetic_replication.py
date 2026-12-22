"""Sprint 7C Experiment 1: Independent replication of the standalone non-biological
behavior-preservation benchmark across 8 newly generated synthetic datasets
(3 initialization seeds per dataset; 72 new SAE models + 8 new frozen heads).

Strictly isolated from ProGen-3 and biological/protein workflows.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import torch

from experiments.standalone_benchmarks.synthetic_behavior_benchmark import (
    _model_fingerprint,
    evaluate_sae_on_head,
    fit_frozen_head,
    generate_synthetic_nonbio_dataset,
    train_standalone_sae,
)

SUMMARY_DIR = Path("results/summaries/standalone_benchmarks")
MANIFEST_DIR = Path("results/20261222/sprint7c/manifests")

DATASET_SEEDS = (3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008)
INIT_SEEDS = (101, 102, 103)
LOCKED_KL_LAMBDA = 0.05  # Locked from Sprint 7B dev selection; zero retuning here
CONDITIONS = (
    ("MSE_only_k8", 8, 0.0),
    ("MSE_plus_KL_k8_lam0.05", 8, LOCKED_KL_LAMBDA),
    ("Dense_MSE_only_k16", 16, 0.0),
)


def summarize_across_datasets(values: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    """Summarize n independent dataset-level paired differences with t-CI and bootstrap CI."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    med = float(np.median(arr))
    sd = float(arr.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
    t_lo = mean - t_crit * se
    t_hi = mean + t_crit * se

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    b_lo, b_hi = np.quantile(boot_means, [0.025, 0.975])

    # Two-sided paired t-test and Wilcoxon signed-rank test on dataset-level paired diffs
    t_stat, t_p = stats.ttest_1samp(arr, 0.0) if n > 1 else (float("nan"), float("nan"))
    try:
        w_stat, w_p = stats.wilcoxon(arr)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")

    return {
        "n_datasets": n,
        "mean": mean,
        "median": med,
        "sd": sd,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "t_ci95_low": float(t_lo),
        "t_ci95_high": float(t_hi),
        "boot_ci95_low": float(b_lo),
        "boot_ci95_high": float(b_hi),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(w_p),
        "n_improved_lt0": int((arr < 0.0).sum()),
        "frac_improved_lt0": float((arr < 0.0).mean()),
    }


def run_experiment_1_replication(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
    dataset_seeds: tuple[int, ...] = DATASET_SEEDS,
    init_seeds: tuple[int, ...] = INIT_SEEDS,
    steps: int = 600,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "experiment": "Sprint 7C Experiment 1 — Independent Synthetic Dataset Replication",
        "domain_isolation": "100% synthetic non-biological sparse-factor MLP classification; zero ProGen-3 or protein data",
        "hypothesis": (
            "The Sprint 7B finding that gradient-balanced MSE + 0.05*KL reduces held-out predictive KL "
            "relative to matched MSE-only at k=8 reproduces across independently generated synthetic datasets "
            "(independent feature subspaces, readout weights, frozen heads, and data orders) without retuning lambda."
        ),
        "dataset_seeds": list(dataset_seeds),
        "init_seeds": list(init_seeds),
        "data_order_seed_rule": "dataset_seed + 500 (distinct per dataset, matched across conditions within dataset)",
        "head_seed_rule": "dataset_seed + 1000",
        "locked_kl_lambda": LOCKED_KL_LAMBDA,
        "conditions": [{"name": c[0], "k": c[1], "kl_lambda": c[2]} for c in CONDITIONS],
        "steps_per_sae": steps,
        "batch_size": 256,
        "primary_outcome": "Within-dataset paired change in held-out predictive KL (MSE_plus_KL_k8_lam0.05 minus MSE_only_k8), aggregated across independent datasets",
        "decision_criteria": {
            "REPRODUCED": ">=7/8 datasets improve (KL diff < 0), across-dataset 95% t-CI strictly < 0, mean relative KL reduction >= 10%, zero numerical failures",
            "MIXED": "4/8–6/8 datasets improve OR 95% CI includes 0 despite negative mean diff",
            "UNSUPPORTED": "<=3/8 datasets improve OR mean paired KL diff >= 0",
        },
        "transfer_limitation": "Replication across synthetic datasets does NOT establish ProGen-3 production qualification.",
    }
    protocol_path = manifest_dir / "exp1_replication_protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")

    run_rows = []
    dataset_meta_rows = []

    for ds_seed in dataset_seeds:
        head_seed = ds_seed + 1000
        data_order_seed = ds_seed + 500
        ds_t0 = time.perf_counter()

        data = generate_synthetic_nonbio_dataset(seed=ds_seed)
        head = fit_frozen_head(data["x_train"], data["y_train"], seed=head_seed)
        fp_before = _model_fingerprint(head)

        mean = data["x_train"].mean(dim=0)
        std = data["x_train"].var(dim=0, unbiased=False).clamp_min(1e-6).sqrt()

        # Evaluate native frozen classifier accuracy & NLL on untouched assessment split
        with torch.no_grad():
            nat_logits = head(data["x_assess"])
            nat_acc = float((nat_logits.argmax(dim=-1) == data["y_assess"]).float().mean())
            nat_nll = float(torch.nn.functional.cross_entropy(nat_logits, data["y_assess"]).item())

        dataset_meta_rows.append(
            {
                "dataset_seed": ds_seed,
                "head_seed": head_seed,
                "data_order_seed": data_order_seed,
                "nuisance_var_fraction": data["nuisance_var_fraction"],
                "predictive_var_fraction": data["predictive_var_fraction"],
                "native_assess_accuracy": nat_acc,
                "native_assess_nll": nat_nll,
                "head_fingerprint": fp_before,
            }
        )

        for cond_name, k_val, lam in CONDITIONS:
            for init_seed in init_seeds:
                r_t0 = time.perf_counter()
                num_fail = False
                err_msg = ""
                try:
                    sae, tr_stats, _ = train_standalone_sae(
                        head=head,
                        x_train_raw=data["x_train"],
                        mean=mean,
                        std=std,
                        d_sae=256,
                        k=k_val,
                        kl_lambda=lam,
                        init_seed=init_seed,
                        data_seed=data_order_seed,
                        steps=steps,
                    )
                    ev = evaluate_sae_on_head(sae, head, data["x_assess"], data["y_assess"], mean, std)
                    fp_now = _model_fingerprint(head)
                    head_ok = fp_now == fp_before
                    id_ok = ev["identity_max_abs_logit_diff"] == 0.0
                    finite_ok = all(np.isfinite(v) for v in ev.values())
                    if not (head_ok and id_ok and finite_ok):
                        num_fail = True
                        err_msg = f"head_ok={head_ok}, id_ok={id_ok}, finite_ok={finite_ok}"
                except Exception as exc:
                    num_fail = True
                    err_msg = repr(exc)
                    ev = {
                        k: float("nan")
                        for k in [
                            "identity_max_abs_logit_diff",
                            "mse_norm",
                            "nmse",
                            "explained_variance",
                            "base_nll",
                            "patched_nll",
                            "delta_nll",
                            "relative_nll_degradation_pct",
                            "kl_base_to_patched",
                            "top1_agreement",
                            "mean_l0",
                            "dictionary_utilization",
                            "effective_mass_features",
                        ]
                    }
                    tr_stats = {
                        "mean_mse_grad_norm": float("nan"),
                        "mean_scaled_kl_grad_norm": float("nan"),
                        "mean_total_grad_norm": float("nan"),
                        "clip_fraction": float("nan"),
                        "decoder_max_unit_norm_err": float("nan"),
                    }

                run_rows.append(
                    {
                        "dataset_seed": ds_seed,
                        "head_seed": head_seed,
                        "data_order_seed": data_order_seed,
                        "init_seed": init_seed,
                        "condition": cond_name,
                        "k": k_val,
                        "kl_lambda": lam,
                        "train_eval_seconds": round(time.perf_counter() - r_t0, 4),
                        "numerical_failure": num_fail,
                        "failure_detail": err_msg,
                        **ev,
                        **tr_stats,
                    }
                )
        print(f"Dataset seed {ds_seed} completed in {time.perf_counter() - ds_t0:.2f}s", flush=True)

    runs_df = pd.DataFrame(run_rows)

    # Compute within-dataset paired comparisons (averaging 3 seeds within each independent dataset)
    ds_paired_rows = []
    for ds_seed, g in runs_df.groupby("dataset_seed", sort=True):
        mse_g = g[g["condition"] == "MSE_only_k8"].sort_values("init_seed").reset_index(drop=True)
        kl_g = g[g["condition"] == "MSE_plus_KL_k8_lam0.05"].sort_values("init_seed").reset_index(drop=True)
        den_g = g[g["condition"] == "Dense_MSE_only_k16"].sort_values("init_seed").reset_index(drop=True)

        kl_diff_seeds = kl_g["kl_base_to_patched"].to_numpy() - mse_g["kl_base_to_patched"].to_numpy()
        nll_diff_seeds = kl_g["relative_nll_degradation_pct"].to_numpy() - mse_g["relative_nll_degradation_pct"].to_numpy()
        top1_diff_seeds = 100.0 * (kl_g["top1_agreement"].to_numpy() - mse_g["top1_agreement"].to_numpy())
        ev_diff_seeds = 100.0 * (kl_g["explained_variance"].to_numpy() - mse_g["explained_variance"].to_numpy())
        eff_diff_seeds = kl_g["effective_mass_features"].to_numpy() - mse_g["effective_mass_features"].to_numpy()

        mse_kl_mean = float(mse_g["kl_base_to_patched"].mean())
        kl_kl_mean = float(kl_g["kl_base_to_patched"].mean())

        ds_paired_rows.append(
            {
                "dataset_seed": int(ds_seed),
                "n_init_seeds": len(init_seeds),
                "mse_only_kl_mean": mse_kl_mean,
                "mse_only_kl_sd": float(mse_g["kl_base_to_patched"].std(ddof=1)),
                "mse_plus_kl_kl_mean": kl_kl_mean,
                "mse_plus_kl_kl_sd": float(kl_g["kl_base_to_patched"].std(ddof=1)),
                "dense_kl_mean": float(den_g["kl_base_to_patched"].mean()),
                "paired_kl_diff_mean": float(kl_diff_seeds.mean()),
                "paired_kl_diff_sd_across_inits": float(kl_diff_seeds.std(ddof=1)),
                "paired_kl_rel_reduction_pct": float(100.0 * (mse_kl_mean - kl_kl_mean) / mse_kl_mean),
                "seeds_kl_improved_n": int((kl_diff_seeds < 0.0).sum()),
                "mse_only_rel_nll_mean": float(mse_g["relative_nll_degradation_pct"].mean()),
                "mse_plus_kl_rel_nll_mean": float(kl_g["relative_nll_degradation_pct"].mean()),
                "dense_rel_nll_mean": float(den_g["relative_nll_degradation_pct"].mean()),
                "paired_rel_nll_diff_pp_mean": float(nll_diff_seeds.mean()),
                "mse_only_ev_mean": float(mse_g["explained_variance"].mean()),
                "mse_plus_kl_ev_mean": float(kl_g["explained_variance"].mean()),
                "dense_ev_mean": float(den_g["explained_variance"].mean()),
                "paired_ev_diff_pp_mean": float(ev_diff_seeds.mean()),
                "mse_only_top1_mean": float(mse_g["top1_agreement"].mean()),
                "mse_plus_kl_top1_mean": float(kl_g["top1_agreement"].mean()),
                "paired_top1_diff_pp_mean": float(top1_diff_seeds.mean()),
                "mse_only_util_mean": float(mse_g["dictionary_utilization"].mean()),
                "mse_plus_kl_util_mean": float(kl_g["dictionary_utilization"].mean()),
                "mse_only_eff_mass_mean": float(mse_g["effective_mass_features"].mean()),
                "mse_plus_kl_eff_mass_mean": float(kl_g["effective_mass_features"].mean()),
                "paired_eff_mass_diff_mean": float(eff_diff_seeds.mean()),
                "any_numerical_failure": bool(g["numerical_failure"].any()),
            }
        )

    paired_df = pd.DataFrame(ds_paired_rows)

    # Aggregate across the N independent datasets (NOT pooling init seeds!)
    agg_rows = []
    for col, label in [
        ("paired_kl_diff_mean", "primary_paired_kl_diff_nats"),
        ("paired_kl_rel_reduction_pct", "primary_kl_relative_reduction_pct"),
        ("paired_rel_nll_diff_pp_mean", "paired_rel_nll_diff_pp"),
        ("paired_top1_diff_pp_mean", "paired_top1_diff_pp"),
        ("paired_ev_diff_pp_mean", "paired_ev_diff_pp"),
        ("paired_eff_mass_diff_mean", "paired_effective_mass_diff"),
    ]:
        s = summarize_across_datasets(paired_df[col].to_numpy(dtype=float))
        agg_rows.append({"metric": label, **s})
    agg_df = pd.DataFrame(agg_rows)

    # Evaluate prespecified replication decision
    prim = agg_df[agg_df["metric"] == "primary_paired_kl_diff_nats"].iloc[0]
    rel_red = agg_df[agg_df["metric"] == "primary_kl_relative_reduction_pct"].iloc[0]
    total_failures = int(runs_df["numerical_failure"].sum())
    n_ds = len(paired_df)
    if (
        prim["n_improved_lt0"] >= int(np.ceil(0.85 * n_ds))
        and prim["t_ci95_high"] < 0.0
        and rel_red["mean"] >= 10.0
        and total_failures == 0
    ):
        decision = "REPRODUCED_ACROSS_INDEPENDENT_SYNTHETIC_DATASETS"
    elif prim["n_improved_lt0"] >= n_ds // 2 and prim["mean"] < 0.0:
        decision = "MIXED_ACROSS_DATASETS"
    else:
        decision = "UNSUPPORTED"

    paths = {
        "protocol": protocol_path,
        "dataset_metadata": summary_dir / "exp1_synthetic_dataset_metadata.csv",
        "individual_runs": summary_dir / "exp1_synthetic_replication_runs.csv",
        "dataset_paired": summary_dir / "exp1_synthetic_dataset_paired_summary.csv",
        "aggregate_summary": summary_dir / "exp1_synthetic_aggregate_summary.csv",
        "manifest": manifest_dir / "exp1_replication_manifest.json",
    }
    pd.DataFrame(dataset_meta_rows).to_csv(paths["dataset_metadata"], index=False)
    runs_df.to_csv(paths["individual_runs"], index=False)
    paired_df.to_csv(paths["dataset_paired"], index=False)
    agg_df.to_csv(paths["aggregate_summary"], index=False)

    manifest = {
        "experiment": protocol["experiment"],
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "decision": decision,
        "n_independent_datasets": n_ds,
        "n_init_seeds_per_dataset": len(init_seeds),
        "new_sae_models_trained": int(len(runs_df)),
        "new_frozen_heads_trained": int(len(dataset_seeds)),
        "total_numerical_failures": total_failures,
        "primary_paired_kl_diff_nats": {
            "mean": float(prim["mean"]),
            "median": float(prim["median"]),
            "sd": float(prim["sd"]),
            "t_ci95": [float(prim["t_ci95_low"]), float(prim["t_ci95_high"])],
            "boot_ci95": [float(prim["boot_ci95_low"]), float(prim["boot_ci95_high"])],
            "datasets_improved": f"{int(prim['n_improved_lt0'])}/{n_ds}",
            "mean_rel_kl_reduction_pct": float(rel_red["mean"]),
        },
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_experiment_1_replication()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
