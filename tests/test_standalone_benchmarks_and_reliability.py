from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from analysis.visualization.standalone_benchmark_figures import build_all_sprint7c_figures
from experiments.standalone_benchmarks.digits_benchmark import DigitsMLP, make_stratified_split
from experiments.standalone_benchmarks.checkpoint_reliability import (
    CHECKPOINT_SCHEMA_VERSION,
    HardenedStandaloneTopKSAE,
    atomic_save_checkpoint,
    capture_rng_state,
    load_validated_checkpoint,
    validate_normalization,
)
from experiments.standalone_benchmarks.synthetic_replication import summarize_across_datasets


def test_hardened_sae_rejects_invalid_sparsity_dims_and_nonfinite_inputs():
    with pytest.raises(ValueError):
        HardenedStandaloneTopKSAE(64, 256, 0)
    with pytest.raises(ValueError):
        HardenedStandaloneTopKSAE(64, 256, 257)
    with pytest.raises(ValueError):
        HardenedStandaloneTopKSAE(0, 256, 8)
    with pytest.raises(ValueError):
        HardenedStandaloneTopKSAE(64, 256, True)  # bool is not valid int sparsity

    sae = HardenedStandaloneTopKSAE(64, 256, 8)
    with pytest.raises(ValueError):
        sae(torch.zeros(64))  # 1D rejected
    with pytest.raises(ValueError):
        sae(torch.zeros(8, 32))  # wrong feature dim

    x_nan = torch.zeros(4, 64)
    x_nan[1, 3] = float("nan")
    with pytest.raises(ValueError):
        sae(x_nan)

    x_inf = torch.zeros(4, 64)
    x_inf[0, 0] = float("inf")
    with pytest.raises(ValueError):
        sae(x_inf)


def test_normalization_and_checkpoint_validation_and_atomic_crash_safety(tmp_path: Path):
    with pytest.raises(ValueError):
        validate_normalization(torch.zeros(32), torch.ones(32), d_in=64)
    with pytest.raises(ValueError):
        validate_normalization(torch.zeros(64), torch.zeros(64), d_in=64)
    bad_mean = torch.zeros(64)
    bad_mean[0] = float("nan")
    with pytest.raises(ValueError):
        validate_normalization(bad_mean, torch.ones(64), d_in=64)

    sae = HardenedStandaloneTopKSAE(8, 32, 4)
    opt = torch.optim.AdamW(sae.parameters(), lr=1e-3)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "config": {"d_in": 8, "d_sae": 32, "k": 4, "kl_lambda": 0.05, "lr": 1e-3},
        "model_state_dict": sae.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "normalization": {"mean": torch.zeros(8), "std": torch.ones(8)},
        "rng_state": capture_rng_state(),
        "step": 10,
        "batch_indices_sha256_history": ["abc"],
    }
    ckpt = tmp_path / "valid.pt"
    atomic_save_checkpoint(payload, ckpt)
    loaded = load_validated_checkpoint(ckpt, expected_d_in=8)
    assert loaded["step"] == 10

    # Wrong expected_d_in fails closed
    with pytest.raises(ValueError):
        load_validated_checkpoint(ckpt, expected_d_in=16)

    # Simulated crash preserves existing valid checkpoint byte-for-byte
    h_before = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    with pytest.raises(IOError):
        atomic_save_checkpoint(payload, ckpt, simulate_crash=True)
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == h_before
    assert list(tmp_path.glob("*.tmp.*")) == []

    # Missing keys & corrupt file rejected
    bad = tmp_path / "missing.pt"
    torch.save({"schema_version": CHECKPOINT_SCHEMA_VERSION}, bad)
    with pytest.raises(ValueError):
        load_validated_checkpoint(bad)
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"NOT_A_TORCH_FILE")
    with pytest.raises(ValueError):
        load_validated_checkpoint(corrupt)


def test_summarize_across_datasets_and_stratified_digits_split():
    vals = np.array([-0.20, -0.15, -0.25, -0.18, -0.22, -0.19, -0.21, -0.16])
    s = summarize_across_datasets(vals, n_boot=500, seed=42)
    assert s["n_datasets"] == 8
    assert s["n_improved_lt0"] == 8
    assert s["t_ci95_low"] < s["mean"] < s["t_ci95_high"] < 0.0
    assert s["boot_ci95_low"] < s["mean"] < s["boot_ci95_high"] < 0.0

    # Disjointness and shape of stratified split
    x = np.random.default_rng(0).normal(size=(200, 64)).astype(np.float32)
    y = np.tile(np.arange(10), 20)
    sp = make_stratified_split(x, y, split_seed=501)
    assert len(sp["x_train"]) + len(sp["x_dev"]) + len(sp["x_assess"]) == 200
    clf = DigitsMLP(64, 64, 10)
    assert clf(sp["x_train"][:4]).shape == (4, 10)


def test_sprint7c_canonical_outputs_and_figure_reproduction(tmp_path: Path):
    s7c = Path("results/summaries/standalone_benchmarks")
    e1 = pd.read_csv(s7c / "exp1_synthetic_dataset_paired_summary.csv")
    assert len(e1) == 8
    assert (e1["paired_kl_diff_mean"] < 0).all()

    e3 = pd.read_csv(s7c / "exp3_checkpoint_recovery.csv")
    assert (e3["status"] == "PASS").all()
    assert (e3["model_max_abs_diff"] == 0.0).all()

    fig_dir = tmp_path / "figs"
    man = tmp_path / "manifest.csv"
    entries = build_all_sprint7c_figures(fig_dir=fig_dir, manifest_path=man, s7c=s7c)
    assert len(entries) == 3
    assert len(list(fig_dir.rglob("*.png"))) == 3
    assert len(list(fig_dir.rglob("*.pdf"))) == 0
    assert len(list(fig_dir.rglob("*.svg"))) == 0
    assert man.exists()
