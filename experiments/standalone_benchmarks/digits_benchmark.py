"""Sprint 7C Experiment 2: Independent public non-biological benchmark
using scikit-learn's handwritten digits dataset (1,797 samples, 64-D pixels,
10 classes) across 5 independent stratified train/dev/assess splits and
3 initialization seeds per split.

Strictly isolated from ProGen-3 and biological/protein workflows.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.standalone_benchmarks.synthetic_behavior_benchmark import (
    StandaloneTopKSAE,
    _model_fingerprint,
    train_standalone_sae,
)
from experiments.standalone_benchmarks.synthetic_replication import (
    MANIFEST_DIR,
    SUMMARY_DIR,
    summarize_across_datasets,
)

SPLIT_SEEDS = (501, 502, 503, 504, 505)
INIT_SEEDS = (201, 202, 203)
DEV_LAMBDA_GRID = (0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)


class DigitsMLP(nn.Module):
    """Standalone MLP classifier with an explicit 64-D hidden representation layer
    and a separate nonlinear readout head (mimicking post-layer LM blocks)."""

    def __init__(self, d_in: int = 64, d_rep: int = 64, n_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(d_in, 128),
            nn.GELU(),
            nn.Linear(128, d_rep),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_rep, 64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stem(x))


def fit_frozen_digits_classifier(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    steps: int = 450,
    batch_size: int = 128,
    seed: int = 1000,
) -> DigitsMLP:
    torch.manual_seed(seed)
    clf = DigitsMLP(d_in=x_train.shape[1], d_rep=64, n_classes=10)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = len(x_train)
    clf.train()
    for _ in range(steps):
        idx = rng.integers(0, n, size=batch_size)
        loss = F.cross_entropy(clf(x_train[idx]), y_train[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    clf.eval().requires_grad_(False)
    return clf


def evaluate_digits_sae(
    sae: StandaloneTopKSAE,
    head: nn.Module,
    h_raw: torch.Tensor,
    y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict[str, float]:
    sae.eval()
    with torch.no_grad():
        native_logits = head(h_raw)
        identity_diff = float((head(h_raw.clone()) - native_logits).abs().max())
        h_norm = (h_raw - mean) / std
        h_hat_norm, z = sae(h_norm)
        h_hat_raw = h_hat_norm * std + mean
        patched_logits = head(h_hat_raw)

        mse_norm = float((h_hat_norm - h_norm).square().mean())
        nmse = float(mse_norm / float(h_norm.square().mean().clamp_min(1e-8)))
        var_x = float(h_norm.var(dim=0, unbiased=False).mean())
        var_res = float((h_norm - h_hat_norm).var(dim=0, unbiased=False).mean())
        ev = float(1.0 - var_res / (var_x + 1e-8))

        base_nll = float(F.cross_entropy(native_logits, y, reduction="mean"))
        patched_nll = float(F.cross_entropy(patched_logits, y, reduction="mean"))
        rel_nll_pct = float(100.0 * (patched_nll - base_nll) / base_nll)

        lp = F.log_softmax(native_logits, dim=-1)
        lq = F.log_softmax(patched_logits, dim=-1)
        kl = float((lp.exp() * (lp - lq)).sum(dim=-1).mean())

        native_pred = native_logits.argmax(dim=-1)
        patched_pred = patched_logits.argmax(dim=-1)
        native_acc = float((native_pred == y).float().mean())
        patched_acc = float((patched_pred == y).float().mean())
        top1_agree = float((native_pred == patched_pred).float().mean())

        l0 = float((z > 0).float().sum(dim=-1).mean())
        util = float(((z > 0).sum(dim=0) > 0).float().mean())
        act_mass = z.sum(dim=0).double()
        p = act_mass / act_mass.sum().clamp_min(1e-12)
        eff_mass = float(1.0 / (p * p).sum().item())

    return {
        "identity_max_abs_logit_diff": identity_diff,
        "mse_norm": mse_norm,
        "nmse": nmse,
        "explained_variance": ev,
        "native_accuracy": native_acc,
        "patched_accuracy": patched_acc,
        "accuracy_delta_pp": 100.0 * (patched_acc - native_acc),
        "top1_agreement": top1_agree,
        "base_nll": base_nll,
        "patched_nll": patched_nll,
        "delta_nll": patched_nll - base_nll,
        "relative_nll_degradation_pct": rel_nll_pct,
        "kl_base_to_patched": kl,
        "mean_l0": l0,
        "dictionary_utilization": util,
        "effective_mass_features": eff_mass,
    }


def make_stratified_split(x_all: np.ndarray, y_all: np.ndarray, split_seed: int) -> dict[str, torch.Tensor]:
    """Stratified 60/20/20 train/dev/assess split with train-only pixel scaling."""
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=split_seed)
    tr_idx, tmp_idx = next(s1.split(x_all, y_all))
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=split_seed + 100)
    dv_rel, as_rel = next(s2.split(x_all[tmp_idx], y_all[tmp_idx]))
    dv_idx = tmp_idx[dv_rel]
    as_idx = tmp_idx[as_rel]
    assert len(set(tr_idx) & set(dv_idx)) == 0
    assert len(set(tr_idx) & set(as_idx)) == 0
    assert len(set(dv_idx) & set(as_idx)) == 0

    # Train-only input pixel standardization
    mu = x_all[tr_idx].mean(axis=0, keepdims=True)
    sd = np.sqrt(np.maximum(x_all[tr_idx].var(axis=0, keepdims=True), 1e-6))

    def to_t(idx):
        return (
            torch.tensor((x_all[idx] - mu) / sd, dtype=torch.float32),
            torch.tensor(y_all[idx], dtype=torch.long),
        )

    x_tr, y_tr = to_t(tr_idx)
    x_dv, y_dv = to_t(dv_idx)
    x_as, y_as = to_t(as_idx)
    return {"x_train": x_tr, "y_train": y_tr, "x_dev": x_dv, "y_dev": y_dv, "x_assess": x_as, "y_assess": y_as}


def run_experiment_2_public_digits(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
    split_seeds: tuple[int, ...] = SPLIT_SEEDS,
    init_seeds: tuple[int, ...] = INIT_SEEDS,
    steps: int = 500,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    digits = load_digits()
    x_all = digits.data.astype(np.float32)
    y_all = digits.target.astype(np.int64)

    protocol = {
        "experiment": "Sprint 7C Experiment 2 — Public Non-Biological Benchmark (sklearn load_digits)",
        "dataset": "scikit-learn load_digits (1,797 handwritten digit images, 64 pixels, 10 classes)",
        "domain_isolation": "100% public non-biological vision/tabular classification; zero ProGen-3 or protein data",
        "hypothesis": (
            "On an independent real public dataset (without synthetic nuisance-factor engineering), "
            "sparse TopK SAE reconstruction of an intermediate MLP layer (d=64 -> d_sae=256, k=6) still "
            "exhibits measurable predictive KL/loss degradation relative to dense k=16, and dev-selected "
            "behavior-aware MSE + lambda*KL reduces held-out KL and preserves classification accuracy at k=6."
        ),
        "split_seeds": list(split_seeds),
        "split_ratios": "60% train (1078) / 20% dev (359) / 20% untouched assessment (360), stratified",
        "init_seeds": list(init_seeds),
        "sae_architecture": "StandaloneTopKSAE d_in=64, d_sae=256, sparse k=6 vs dense diagnostic k=16",
        "dev_lambda_selection_split": split_seeds[0],
        "dev_lambda_grid": list(DEV_LAMBDA_GRID),
        "selection_rule": "Minimize dev KL on split 501 (seed 201) subject to dev EV >= 0.80 and dev utilization >= 0.85; freeze lambda before touching any assessment split.",
        "transfer_limitation": "Standalone digits benchmark evaluates general ML mechanics only and is NOT evidence for ProGen-3.",
    }
    protocol_path = manifest_dir / "exp2_public_benchmark_protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")

    # Step 1: Development-only lambda selection on split_seeds[0]
    first_split = make_stratified_split(x_all, y_all, split_seeds[0])
    first_clf = fit_frozen_digits_classifier(first_split["x_train"], first_split["y_train"], seed=split_seeds[0] + 1000)
    with torch.no_grad():
        h_tr0 = first_clf.hidden(first_split["x_train"])
        h_dv0 = first_clf.hidden(first_split["x_dev"])
    mu0 = h_tr0.mean(dim=0)
    sd0 = h_tr0.var(dim=0, unbiased=False).clamp_min(1e-6).sqrt()

    dev_rows = []
    for lam in DEV_LAMBDA_GRID:
        sae, tr_stats, _ = train_standalone_sae(
            head=first_clf.head,
            x_train_raw=h_tr0,
            mean=mu0,
            std=sd0,
            d_sae=256,
            k=6,
            kl_lambda=lam,
            init_seed=init_seeds[0],
            data_seed=split_seeds[0] + 500,
            steps=steps,
            batch_size=128,
        )
        ev_dv = evaluate_digits_sae(sae, first_clf.head, h_dv0, first_split["y_dev"], mu0, sd0)
        dev_rows.append(
            {
                "split_seed": split_seeds[0],
                "init_seed": init_seeds[0],
                "k": 6,
                "kl_lambda": lam,
                **ev_dv,
                **tr_stats,
            }
        )
    dev_df = pd.DataFrame(dev_rows)
    feasible = dev_df[(dev_df["explained_variance"] >= 0.80) & (dev_df["dictionary_utilization"] >= 0.85)]
    if len(feasible) > 0:
        selected_lambda = float(feasible.sort_values("kl_base_to_patched").iloc[0]["kl_lambda"])
    else:
        selected_lambda = float(dev_df.sort_values("kl_base_to_patched").iloc[0]["kl_lambda"])

    # Step 2: Evaluate all 5 splits × 3 init seeds × 3 conditions on untouched assessment splits
    conditions = (
        ("Sparse_MSE_only_k6", 6, 0.0),
        (f"Sparse_MSE_plus_KL_k6_lam{selected_lambda}", 6, selected_lambda),
        ("Dense_MSE_only_k16", 16, 0.0),
    )

    run_rows = []
    clf_rows = []
    for sp_seed in split_seeds:
        sp = first_split if sp_seed == split_seeds[0] else make_stratified_split(x_all, y_all, sp_seed)
        clf = first_clf if sp_seed == split_seeds[0] else fit_frozen_digits_classifier(sp["x_train"], sp["y_train"], seed=sp_seed + 1000)
        fp_before = _model_fingerprint(clf)

        with torch.no_grad():
            h_tr = clf.hidden(sp["x_train"])
            h_as = clf.hidden(sp["x_assess"])
            nat_logits = clf.head(h_as)
            nat_acc = float((nat_logits.argmax(dim=-1) == sp["y_assess"]).float().mean())
            nat_nll = float(F.cross_entropy(nat_logits, sp["y_assess"]).item())

        mu = h_tr.mean(dim=0)
        sd = h_tr.var(dim=0, unbiased=False).clamp_min(1e-6).sqrt()
        clf_rows.append(
            {
                "split_seed": sp_seed,
                "n_train": len(sp["x_train"]),
                "n_dev": len(sp["x_dev"]),
                "n_assess": len(sp["x_assess"]),
                "native_assess_accuracy": nat_acc,
                "native_assess_nll": nat_nll,
                "classifier_fingerprint": fp_before,
            }
        )

        data_order_seed = sp_seed + 500
        for cond_name, k_val, lam in conditions:
            for init_seed in init_seeds:
                r_t0 = time.perf_counter()
                sae, tr_stats, _ = train_standalone_sae(
                    head=clf.head,
                    x_train_raw=h_tr,
                    mean=mu,
                    std=sd,
                    d_sae=256,
                    k=k_val,
                    kl_lambda=lam,
                    init_seed=init_seed,
                    data_seed=data_order_seed,
                    steps=steps,
                    batch_size=128,
                )
                ev_as = evaluate_digits_sae(sae, clf.head, h_as, sp["y_assess"], mu, sd)
                assert _model_fingerprint(clf) == fp_before
                assert ev_as["identity_max_abs_logit_diff"] == 0.0
                run_rows.append(
                    {
                        "split_seed": sp_seed,
                        "data_order_seed": data_order_seed,
                        "init_seed": init_seed,
                        "condition": cond_name,
                        "k": k_val,
                        "kl_lambda": lam,
                        "train_eval_seconds": round(time.perf_counter() - r_t0, 4),
                        **ev_as,
                        **tr_stats,
                    }
                )

    runs_df = pd.DataFrame(run_rows)
    kl_cond_name = f"Sparse_MSE_plus_KL_k6_lam{selected_lambda}"

    # Within-split paired summary (n=5 splits)
    split_paired_rows = []
    for sp_seed, g in runs_df.groupby("split_seed", sort=True):
        mse_g = g[g["condition"] == "Sparse_MSE_only_k6"].sort_values("init_seed").reset_index(drop=True)
        kl_g = g[g["condition"] == kl_cond_name].sort_values("init_seed").reset_index(drop=True)
        den_g = g[g["condition"] == "Dense_MSE_only_k16"].sort_values("init_seed").reset_index(drop=True)

        mse_kl = float(mse_g["kl_base_to_patched"].mean())
        kl_kl = float(kl_g["kl_base_to_patched"].mean())
        split_paired_rows.append(
            {
                "split_seed": int(sp_seed),
                "native_accuracy": float(mse_g["native_accuracy"].iloc[0]),
                "mse_only_accuracy": float(mse_g["patched_accuracy"].mean()),
                "mse_plus_kl_accuracy": float(kl_g["patched_accuracy"].mean()),
                "dense_accuracy": float(den_g["patched_accuracy"].mean()),
                "paired_accuracy_diff_pp": float(100.0 * (kl_g["patched_accuracy"].mean() - mse_g["patched_accuracy"].mean())),
                "mse_only_kl": mse_kl,
                "mse_plus_kl_kl": kl_kl,
                "dense_kl": float(den_g["kl_base_to_patched"].mean()),
                "paired_kl_diff": kl_kl - mse_kl,
                "paired_kl_rel_reduction_pct": float(100.0 * (mse_kl - kl_kl) / mse_kl) if mse_kl > 0 else float("nan"),
                "mse_only_nll": float(mse_g["patched_nll"].mean()),
                "mse_plus_kl_nll": float(kl_g["patched_nll"].mean()),
                "dense_nll": float(den_g["patched_nll"].mean()),
                "paired_delta_nll_diff": float(kl_g["delta_nll"].mean() - mse_g["delta_nll"].mean()),
                "mse_only_ev": float(mse_g["explained_variance"].mean()),
                "mse_plus_kl_ev": float(kl_g["explained_variance"].mean()),
                "dense_ev": float(den_g["explained_variance"].mean()),
                "paired_ev_diff_pp": float(100.0 * (kl_g["explained_variance"].mean() - mse_g["explained_variance"].mean())),
                "mse_only_util": float(mse_g["dictionary_utilization"].mean()),
                "mse_plus_kl_util": float(kl_g["dictionary_utilization"].mean()),
                "mse_only_top1": float(mse_g["top1_agreement"].mean()),
                "mse_plus_kl_top1": float(kl_g["top1_agreement"].mean()),
            }
        )

    split_df = pd.DataFrame(split_paired_rows)
    agg_rows = []
    for col, label in [
        ("paired_kl_diff", "paired_kl_diff_nats"),
        ("paired_kl_rel_reduction_pct", "paired_kl_rel_reduction_pct"),
        ("paired_delta_nll_diff", "paired_delta_nll_diff"),
        ("paired_accuracy_diff_pp", "paired_accuracy_diff_pp"),
        ("paired_ev_diff_pp", "paired_ev_diff_pp"),
    ]:
        agg_rows.append({"metric": label, **summarize_across_datasets(split_df[col].to_numpy(dtype=float))})
    agg_df = pd.DataFrame(agg_rows)

    paths = {
        "protocol": protocol_path,
        "dev_grid": summary_dir / "exp2_digits_dev_lambda_grid.csv",
        "classifiers": summary_dir / "exp2_digits_classifiers.csv",
        "individual_runs": summary_dir / "exp2_digits_assessment_runs.csv",
        "split_paired": summary_dir / "exp2_digits_split_paired_summary.csv",
        "aggregate_summary": summary_dir / "exp2_digits_aggregate_summary.csv",
        "manifest": manifest_dir / "exp2_public_benchmark_manifest.json",
    }
    dev_df.to_csv(paths["dev_grid"], index=False)
    pd.DataFrame(clf_rows).to_csv(paths["classifiers"], index=False)
    runs_df.to_csv(paths["individual_runs"], index=False)
    split_df.to_csv(paths["split_paired"], index=False)
    agg_df.to_csv(paths["aggregate_summary"], index=False)

    manifest = {
        "experiment": protocol["experiment"],
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "selected_lambda_from_dev": selected_lambda,
        "n_splits": len(split_seeds),
        "n_init_seeds_per_split": len(init_seeds),
        "new_classifiers_trained": len(split_seeds),
        "new_sae_models_trained": len(dev_df) + len(runs_df),
        "native_accuracy_mean": float(pd.DataFrame(clf_rows)["native_assess_accuracy"].mean()),
        "mse_only_k6_summary": {
            "accuracy_mean": float(split_df["mse_only_accuracy"].mean()),
            "kl_mean": float(split_df["mse_only_kl"].mean()),
            "ev_mean": float(split_df["mse_only_ev"].mean()),
        },
        "mse_plus_kl_k6_summary": {
            "accuracy_mean": float(split_df["mse_plus_kl_accuracy"].mean()),
            "kl_mean": float(split_df["mse_plus_kl_kl"].mean()),
            "ev_mean": float(split_df["mse_plus_kl_ev"].mean()),
            "kl_rel_reduction_pct_mean": float(split_df["paired_kl_rel_reduction_pct"].mean()),
            "splits_kl_improved": f"{int((split_df['paired_kl_diff'] < 0).sum())}/{len(split_df)}",
        },
        "dense_k16_summary": {
            "accuracy_mean": float(split_df["dense_accuracy"].mean()),
            "kl_mean": float(split_df["dense_kl"].mean()),
            "ev_mean": float(split_df["dense_ev"].mean()),
        },
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_experiment_2_public_digits()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
