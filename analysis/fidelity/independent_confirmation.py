"""Reusable analytical library for Gate W independent behavioral confirmation.

Implements:
- True cluster-level paired bootstrap inference (resampling unique 70%-ID cluster_ids
  with replacement, retaining all member sequences per resampled cluster) reporting
  both cluster-weighted (CW) and sequence-weighted (SW) means, 95% CIs, and paired
  ID - OOD deltas vs frozen Trial 140.
- Pre/post SHA-256 verification of all 9 protected model & normalization artifacts
  (ScreeningSAE, Trial 140, benign norm, Stage 2 ID SAE & norm, and all 3 replicated
  m2a_s1a10_fullseq_auxk seeds 42/137/256 + shared mixture norm).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from topk_sae.models.in_distribution_training import sha256_file
from topk_sae.models.production_mix_training import verify_all_protected_artifacts_untouched


M2B_LOCKED_ARTIFACTS: dict[str, tuple[Path, str]] = {
    "m2a_s1a10_seed42_checkpoint": (
        Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/milestone_268435456.pt"),
        "08ef87cf064af4a946c4b1b0c8277d0ca6513d6dcdf0ef228729d71ca2a25f05",
    ),
    "m2a_s1a10_seed137_checkpoint": (
        Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed137/milestone_268435456.pt"),
        "0fb1535d3accf2827c942607554b140dc884f7bd297582d64946c19b9b15f72f",
    ),
    "m2a_s1a10_seed256_checkpoint": (
        Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed256/milestone_268435456.pt"),
        "5aaef789b6ccf3bad41f3b6d781fc643785145664f6feb14862922ea279e0d70",
    ),
    "m2a_s1a10_shared_norm": (
        Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/normalization_m2a_s1a10_fullseq_auxk.pt"),
        "42704da051ed7b002c8b237c0d8ac311c61ff0e368e6ff31efa9ad432bcd0682",
    ),
}


def verify_all_gate_w_protected_artifacts() -> dict[str, Any]:
    """Verify all 5 base protected files PLUS all 3 replicated Milestone 2B checkpoints & norm."""
    out = verify_all_protected_artifacts_untouched()
    for name, (path, expected_sha) in M2B_LOCKED_ARTIFACTS.items():
        actual = sha256_file(path)
        if actual != expected_sha:
            raise RuntimeError(f"Protected artifact {name} ({path}) mismatch: {actual} != {expected_sha}")
        out[f"{name}_sha256"] = actual
        out[f"{name}_untouched"] = True
    return out


def kish_effective_cluster_count(cluster_ids: np.ndarray | pd.Series) -> float:
    """Compute Kish effective cluster sample size G_eff = (sum m_g)^2 / sum(m_g^2)."""
    clu = np.asarray(cluster_ids, dtype=str)
    if len(clu) == 0:
        return 0.0
    _, counts = np.unique(clu, return_counts=True)
    c = counts.astype(np.float64)
    return float((c.sum() ** 2) / np.square(c).sum())


def cluster_paired_bootstrap_fidelity(
    per_protein_df: pd.DataFrame,
    cohort_label: str,
    patch_mode: str,
    model_order: list[str],
    ref_model: str = "trial_140_ood_benign",
    n_bootstraps: int = 2000,
    seed: int = 42,
    dict_stats_by_model: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Summarize per-protein fidelity using true cluster-level paired resampling.

    Resamples unique cluster_id values with replacement B times. For each bootstrap draw:
      - Cluster-weighted (CW) mean averages cluster means equally across the G resampled clusters.
      - Sequence-weighted (SW) mean computes sum(m_g * bar_y_g) / sum(m_g) across resampled clusters
        (exact equivalent of retaining every sequence belonging to each resampled cluster).
    Paired ID - OOD differences reuse the exact same cluster bootstrap draws across models.
    """
    sub_all = per_protein_df[per_protein_df["patch_mode"] == patch_mode].copy()
    if sub_all.empty:
        raise ValueError(f"No rows for patch_mode={patch_mode}")

    by_model: dict[str, pd.DataFrame] = {}
    for m in model_order:
        sm = sub_all[sub_all["model"] == m].sort_values("accession").reset_index(drop=True)
        if sm.empty:
            raise ValueError(f"Missing model {m} for patch_mode={patch_mode}")
        by_model[m] = sm

    # Verify exact accession and cluster alignment across all models
    ref_accs = by_model[model_order[0]]["accession"].astype(str).to_numpy()
    ref_clus = by_model[model_order[0]]["cluster_id"].astype(str).to_numpy()
    for m in model_order[1:]:
        if not np.array_equal(by_model[m]["accession"].astype(str).to_numpy(), ref_accs):
            raise ValueError(f"Accession alignment mismatch for model {m}")
        if not np.array_equal(by_model[m]["cluster_id"].astype(str).to_numpy(), ref_clus):
            raise ValueError(f"Cluster alignment mismatch for model {m}")

    uniq_clus, clu_inv, clu_sizes = np.unique(ref_clus, return_inverse=True, return_counts=True)
    n_seq = len(ref_accs)
    n_clu = len(uniq_clus)
    g_eff = kish_effective_cluster_count(ref_clus)
    clu_sizes_f = clu_sizes.astype(np.float64)

    rng = np.random.default_rng(seed)
    boot_clu = rng.integers(n_clu, size=(n_bootstraps, n_clu))
    boot_size_sum = clu_sizes_f[boot_clu].sum(axis=1)  # [B]

    def _cluster_sums(vals: np.ndarray) -> np.ndarray:
        return np.bincount(clu_inv, weights=vals.astype(np.float64), minlength=n_clu)

    def _boot_cw_sw(vals: np.ndarray) -> dict[str, float]:
        csum = _cluster_sums(vals)
        cmean = csum / clu_sizes_f
        cw_pt = float(cmean.mean())
        sw_pt = float(vals.mean())
        cw_b = cmean[boot_clu].mean(axis=1)
        sw_b = csum[boot_clu].sum(axis=1) / boot_size_sum
        return {
            "cw_mean": cw_pt,
            "cw_ci_low": float(np.quantile(cw_b, 0.025)),
            "cw_ci_high": float(np.quantile(cw_b, 0.975)),
            "sw_mean": sw_pt,
            "sw_ci_low": float(np.quantile(sw_b, 0.025)),
            "sw_ci_high": float(np.quantile(sw_b, 0.975)),
        }

    ref_df = by_model.get(ref_model)
    rows: list[dict[str, Any]] = []
    for m in model_order:
        sm = by_model[m]
        rel = sm["relative_nll_degradation_pct"].to_numpy(dtype=np.float64)
        kl = sm["kl_base_to_patched"].to_numpy(dtype=np.float64)
        top1 = sm["top1_agreement"].to_numpy(dtype=np.float64)
        ev = sm["explained_variance"].to_numpy(dtype=np.float64)
        nmse = sm["nmse"].to_numpy(dtype=np.float64)
        cos = sm["reconstruction_cosine"].to_numpy(dtype=np.float64)
        l0 = sm["mean_l0"].to_numpy(dtype=np.float64)

        st_rel = _boot_cw_sw(rel)
        st_kl = _boot_cw_sw(kl)
        st_top1 = _boot_cw_sw(top1)
        st_ev = _boot_cw_sw(ev)

        row: dict[str, Any] = {
            "model": m,
            "cohort": cohort_label,
            "patch_mode": patch_mode,
            "n_sequences": int(n_seq),
            "n_clusters": int(n_clu),
            "kish_g_eff": round(g_eff, 4),
            "n_valid_residue_tokens": int(sm["seq_len"].sum()),
            "base_nll_sw_mean": float(sm["base_nll"].mean()),
            "patched_nll_sw_mean": float(sm["patched_nll"].mean()),
            "delta_nll_sw_mean": float(sm["delta_nll"].mean()),
            "rel_delta_nll_pct_cw_mean": st_rel["cw_mean"],
            "rel_delta_nll_pct_cw_ci_low": st_rel["cw_ci_low"],
            "rel_delta_nll_pct_cw_ci_high": st_rel["cw_ci_high"],
            "rel_delta_nll_pct_sw_mean": st_rel["sw_mean"],
            "rel_delta_nll_pct_sw_ci_low": st_rel["sw_ci_low"],
            "rel_delta_nll_pct_sw_ci_high": st_rel["sw_ci_high"],
            "rel_delta_nll_pct_median": float(np.median(rel)),
            "rel_delta_nll_pct_p95": float(np.quantile(rel, 0.95)),
            "kl_cw_mean": st_kl["cw_mean"],
            "kl_cw_ci_low": st_kl["cw_ci_low"],
            "kl_cw_ci_high": st_kl["cw_ci_high"],
            "kl_sw_mean": st_kl["sw_mean"],
            "kl_sw_ci_low": st_kl["sw_ci_low"],
            "kl_sw_ci_high": st_kl["sw_ci_high"],
            "kl_median": float(np.median(kl)),
            "top1_cw_mean": st_top1["cw_mean"],
            "top1_cw_ci_low": st_top1["cw_ci_low"],
            "top1_cw_ci_high": st_top1["cw_ci_high"],
            "top1_sw_mean": st_top1["sw_mean"],
            "top1_sw_ci_low": st_top1["sw_ci_low"],
            "top1_sw_ci_high": st_top1["sw_ci_high"],
            "ev_cw_mean": st_ev["cw_mean"],
            "ev_sw_mean": st_ev["sw_mean"],
            "nmse_sw_mean": float(nmse.mean()),
            "reconstruction_cosine_sw_mean": float(cos.mean()),
            "mean_l0": float(l0.mean()),
        }

        if dict_stats_by_model and m in dict_stats_by_model:
            ds = dict_stats_by_model[m]
            row["heldout_utilization"] = float(ds["utilization"])
            row["heldout_dead_fraction"] = float(ds["dead_fraction"])
            row["heldout_inv_simpson_d_eff"] = float(ds["inverse_simpson_effective_dict_size"])

        if ref_df is not None and m != ref_model:
            d_rel = rel - ref_df["relative_nll_degradation_pct"].to_numpy(dtype=np.float64)
            d_kl = kl - ref_df["kl_base_to_patched"].to_numpy(dtype=np.float64)
            d_top1 = top1 - ref_df["top1_agreement"].to_numpy(dtype=np.float64)
            p_rel = _boot_cw_sw(d_rel)
            p_kl = _boot_cw_sw(d_kl)
            p_top1 = _boot_cw_sw(d_top1)
            row.update(
                {
                    "paired_delta_rel_nll_cw": p_rel["cw_mean"],
                    "paired_delta_rel_nll_cw_ci_low": p_rel["cw_ci_low"],
                    "paired_delta_rel_nll_cw_ci_high": p_rel["cw_ci_high"],
                    "paired_delta_rel_nll_sw": p_rel["sw_mean"],
                    "paired_delta_rel_nll_sw_ci_low": p_rel["sw_ci_low"],
                    "paired_delta_rel_nll_sw_ci_high": p_rel["sw_ci_high"],
                    "paired_delta_kl_cw": p_kl["cw_mean"],
                    "paired_delta_kl_cw_ci_low": p_kl["cw_ci_low"],
                    "paired_delta_kl_cw_ci_high": p_kl["cw_ci_high"],
                    "paired_delta_kl_sw": p_kl["sw_mean"],
                    "paired_delta_kl_sw_ci_low": p_kl["sw_ci_low"],
                    "paired_delta_kl_sw_ci_high": p_kl["sw_ci_high"],
                    "paired_delta_top1_cw": p_top1["cw_mean"],
                    "paired_delta_top1_cw_ci_low": p_top1["cw_ci_low"],
                    "paired_delta_top1_cw_ci_high": p_top1["cw_ci_high"],
                    "frac_proteins_lower_nll_deg_than_trial140": float((d_rel < 0).mean()),
                    "frac_proteins_lower_kl_than_trial140": float((d_kl < 0).mean()),
                }
            )
        rows.append(row)

    return pd.DataFrame(rows)
