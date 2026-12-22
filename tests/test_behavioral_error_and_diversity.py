from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from analysis.fidelity.behavioral_error_distribution import (
    cluster_bootstrap_stat,
    compute_positive_tail_shares,
    compute_sensitivity_means,
)
from analysis.dictionary.effective_dictionary_diversity import gini_coefficient, weighted_diversity_metrics
from analysis.fidelity.behavioral_error_reproducibility import (
    balanced_nested_variance_decomposition,
    paired_cluster_bootstrap_metrics,
    within_config_variance_decomposition,
)
from analysis.visualization.behavioral_fidelity_figures import build_all_sprint7b_figures
from experiments.standalone_benchmarks.synthetic_behavior_benchmark import (
    StandaloneTopKSAE,
    evaluate_sae_on_head,
    fit_frozen_head,
    generate_synthetic_nonbio_dataset,
    verify_resume_exact,
)


def test_cluster_bootstrap_reproducible_and_rejects_nonfinite():
    x = np.array([1.0, 2.0, 3.0, 10.0, 25.0])
    a = cluster_bootstrap_stat(x, np.mean, n_draws=200, seed=42)
    b = cluster_bootstrap_stat(x, np.mean, n_draws=200, seed=42)
    assert a == b
    assert a[1] <= a[0] <= a[2]
    with pytest.raises(ValueError):
        cluster_bootstrap_stat(np.array([1.0, np.nan]), np.mean)


def test_tail_shares_and_sensitivity_means_exact():
    # 10 values: one negative (-2), eight small positives (1), one huge positive (92)
    # Total positive = 8 + 92 = 100; top 10% (k=1) contributes 92% of positive degradation
    x = np.array([-2.0] + [1.0] * 8 + [92.0])
    shares = compute_positive_tail_shares(x, fractions=(0.10, 0.20))
    assert shares["total_positive_sum"] == pytest.approx(100.0)
    assert shares["top10pct_pos_share"] == pytest.approx(0.92)
    assert shares["top20pct_pos_share"] == pytest.approx(0.93)

    sens = compute_sensitivity_means(x)
    assert sens["full_mean"] == pytest.approx(9.8)
    assert sens["full_median"] == pytest.approx(1.0)
    assert sens["trim_top10pct_mean"] == pytest.approx(6.0 / 9.0)


def test_balanced_nested_variance_decomposition_exact_conservation():
    rng = np.random.default_rng(7)
    protein = rng.normal(0, 10.0, size=(32, 1, 1))
    config = np.array([[[0.0], [2.0]]])
    noise = rng.normal(0, 0.5, size=(32, 2, 3))
    y = protein + config + noise
    vd = balanced_nested_variance_decomposition(y)
    total_share = (
        vd["share_protein"]
        + vd["share_config"]
        + vd["share_protein_x_config"]
        + vd["share_seed_within_config"]
        + vd["share_residual_protein_x_seed"]
    )
    assert total_share == pytest.approx(1.0, abs=1e-12)
    assert vd["share_protein"] > 0.90

    wv = within_config_variance_decomposition(y[:, 0, :])
    assert wv["icc_single_seed"] > 0.95


def test_paired_cluster_bootstrap_reproducible():
    rng = np.random.default_rng(11)
    x = rng.normal(size=40)
    y = x + rng.normal(scale=0.1, size=40)
    a = paired_cluster_bootstrap_metrics(x, y, n_draws=200, seed=42)
    b = paired_cluster_bootstrap_metrics(x, y, n_draws=200, seed=42)
    assert a == b
    assert a["pearson"] > 0.95
    assert a["pearson_ci_low"] <= a["pearson"] <= a["pearson_ci_high"]


def test_gini_and_weighted_diversity_known_distributions():
    uniform = np.ones(100, dtype=float)
    assert gini_coefficient(uniform) == pytest.approx(0.0, abs=1e-12)
    m_uni = weighted_diversity_metrics(uniform)
    assert m_uni["effective_size_inv_simpson"] == pytest.approx(100.0)
    assert m_uni["shannon_entropy_norm"] == pytest.approx(1.0)

    point_mass = np.array([10.0] + [0.0] * 99)
    assert gini_coefficient(point_mass) == pytest.approx(0.99)
    m_pt = weighted_diversity_metrics(point_mass)
    assert m_pt["effective_size_inv_simpson"] == pytest.approx(1.0)
    assert m_pt["shannon_entropy_nats"] == pytest.approx(0.0)

    with pytest.raises(ValueError):
        gini_coefficient(np.array([-1.0, 2.0]))


def test_standalone_sae_unit_norm_tangent_grad_and_resume():
    data = generate_synthetic_nonbio_dataset(n_train=256, n_dev=64, n_assess=64, seed=123)
    head = fit_frozen_head(data["x_train"], data["y_train"], steps=20, batch_size=64, seed=123)
    mean = data["x_train"].mean(dim=0)
    std = data["x_train"].var(dim=0, unbiased=False).clamp_min(1e-6).sqrt()

    sae = StandaloneTopKSAE(d_in=64, d_sae=128, k=8)
    assert float((sae.decoder.weight.data.norm(dim=0) - 1.0).abs().max()) < 1e-6
    ev = evaluate_sae_on_head(sae, head, data["x_dev"], data["y_dev"], mean, std)
    assert ev["identity_max_abs_logit_diff"] == 0.0

    # Check tangent gradient orthogonality
    x_norm = (data["x_train"][:32] - mean) / std
    x_hat, _ = sae(x_norm)
    (x_hat - x_norm).square().mean().backward()
    sae.project_decoder_grad_tangent_()
    dots = (sae.decoder.weight.data * sae.decoder.weight.grad).sum(dim=0)
    assert float(dots.abs().max()) < 1e-6

    # Check exact CPU resume
    diff = verify_resume_exact(head, data["x_train"], mean, std, d_sae=128, k=8, kl_lambda=0.05, steps=6)
    assert diff == 0.0


def test_sprint7b_canonical_summaries_and_figure_reproduction(tmp_path: Path):
    s7b = Path("results/summaries/behavioral_error_and_diversity")
    # Verify canonical Experiment 1 reconciliation against Sprint 6B final_seed_metrics.csv
    e1 = pd.read_csv(s7b / "exp1_behavioral_error_distribution.csv")
    s6b = pd.read_csv("results/summaries/independent_replication/final_seed_metrics.csv")
    for r in s6b.itertuples():
        row = e1[(e1["trial"] == r.trial) & (e1["seed"] == r.init_seed) & (e1["metric"] == "relative_nll_degradation_pct")].iloc[0]
        assert row["mean"] == pytest.approx(r.relative_delta_nll_pct, abs=1e-10)

    # Verify figures render cleanly to isolated temp dir (PNG-only)
    fig_dir = tmp_path / "figs"
    man_path = tmp_path / "manifest.csv"
    entries = build_all_sprint7b_figures(fig_dir=fig_dir, manifest_path=man_path, s7b=s7b)
    assert len(entries) == 5
    assert len(list(fig_dir.rglob("*.png"))) == 5
    assert len(list(fig_dir.rglob("*.pdf"))) == 0
    assert len(list(fig_dir.rglob("*.svg"))) == 0
    assert man_path.exists()
