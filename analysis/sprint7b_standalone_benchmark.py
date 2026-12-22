"""Sprint 7B Section 8: Standalone general-purpose CPU behavior-preservation
benchmark on unrelated synthetic non-biological data.

Strictly isolated from ProGen-3, protein activations, and protein-design workflows.
Tests whether numerical reconstruction fidelity (MSE / EV) and downstream
predictive fidelity (KL / relative NLL / Top-1) can diverge under TopK sparsity,
and evaluates matched MSE-only vs MSE + lambda*KL training across 5 seeds.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SUMMARY_DIR = Path("results/summaries/sprint7b_quantitative_characterization")
MANIFEST_DIR = Path("results/20261222/sprint7b/manifests")


def _model_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, param in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class FrozenPredictiveHead(nn.Module):
    """Frozen nonlinear downstream predictive head mimicking post-layer LM blocks."""

    def __init__(self, d_in: int = 64, d_hidden: int = 128, n_classes: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class StandaloneTopKSAE(nn.Module):
    """Minimal standalone TopK SAE with post-step unit-norm & tangent gradient projection."""

    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.encoder = nn.Linear(d_in, d_sae, bias=True)
        self.decoder = nn.Linear(d_sae, d_in, bias=True)
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.zeros_(self.decoder.bias)
        self.project_decoder_unit_norm_()

    @torch.no_grad()
    def project_decoder_unit_norm_(self) -> None:
        w = self.decoder.weight.data
        norms = w.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.data = w / norms

    @torch.no_grad()
    def project_decoder_grad_tangent_(self) -> None:
        if self.decoder.weight.grad is None:
            return
        w = self.decoder.weight.data
        g = self.decoder.weight.grad
        radial = (g * w).sum(dim=0, keepdim=True) * w
        self.decoder.weight.grad = g - radial

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(self.encoder(x))
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        x_hat = self.decoder(z)
        return x_hat, z


def generate_synthetic_nonbio_dataset(
    n_train: int = 8192,
    n_dev: int = 2048,
    n_assess: int = 4096,
    d_in: int = 64,
    n_nuisance: int = 28,
    n_predictive: int = 16,
    n_classes: int = 16,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Synthetic non-biological sparse-factor representation dataset.

    High-variance nuisance factors carry ~84% of input variance, while lower-variance
    predictive factors drive the 16-class target distribution through a nonlinear map.
    """
    rng = np.random.default_rng(seed)
    # Orthonormal basis split into nuisance vs behavior-critical subspaces
    q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    u_nuis = q[:, :n_nuisance]
    u_pred = q[:, n_nuisance : n_nuisance + n_predictive]

    # Nonlinear class readout map depending exclusively on the predictive subspace
    w1 = rng.standard_normal((n_predictive, 48)) * 0.9
    w2 = rng.standard_normal((48, n_classes)) * 0.9

    def sample_split(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Sparse non-negative nuisance activations (high amplitude)
        mask_n = rng.random((n, n_nuisance)) < 0.22
        z_n = mask_n * rng.exponential(scale=2.2, size=(n, n_nuisance))
        # Sparse non-negative predictive activations (lower amplitude -> lower MSE weight)
        mask_p = rng.random((n, n_predictive)) < 0.20
        z_p = mask_p * rng.exponential(scale=0.65, size=(n, n_predictive))

        h = z_n @ u_nuis.T + z_p @ u_pred.T + rng.normal(0.0, 0.08, size=(n, d_in))
        logits_true = np.tanh(z_p @ w1) @ w2
        # Softmax sampling for realistic stochastic label noise
        logits_shift = logits_true - logits_true.max(axis=1, keepdims=True)
        probs = np.exp(logits_shift)
        probs /= probs.sum(axis=1, keepdims=True)
        cdf = np.cumsum(probs, axis=1)
        u = rng.random((n, 1))
        y = (u > cdf).sum(axis=1).clip(0, n_classes - 1)
        return torch.tensor(h, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

    x_tr, y_tr = sample_split(n_train)
    x_dv, y_dv = sample_split(n_dev)
    x_as, y_as = sample_split(n_assess)
    nuis_var = float((x_tr.numpy() @ u_nuis).var(axis=0).sum())
    pred_var = float((x_tr.numpy() @ u_pred).var(axis=0).sum())
    tot_var = float(x_tr.numpy().var(axis=0).sum())
    return {
        "x_train": x_tr,
        "y_train": y_tr,
        "x_dev": x_dv,
        "y_dev": y_dv,
        "x_assess": x_as,
        "y_assess": y_as,
        "nuisance_var_fraction": nuis_var / tot_var,
        "predictive_var_fraction": pred_var / tot_var,
    }


def fit_frozen_head(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    d_in: int = 64,
    n_classes: int = 16,
    steps: int = 400,
    batch_size: int = 256,
    seed: int = 1000,
) -> FrozenPredictiveHead:
    torch.manual_seed(seed)
    head = FrozenPredictiveHead(d_in=d_in, d_hidden=128, n_classes=n_classes)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = len(x_train)
    head.train()
    for _ in range(steps):
        idx = rng.integers(0, n, size=batch_size)
        logits = head(x_train[idx])
        loss = F.cross_entropy(logits, y_train[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    head.eval().requires_grad_(False)
    return head


def evaluate_sae_on_head(
    sae: StandaloneTopKSAE,
    head: FrozenPredictiveHead,
    x_raw: torch.Tensor,
    y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict[str, float]:
    sae.eval()
    with torch.no_grad():
        native_logits = head(x_raw)
        identity_diff = float((head(x_raw.clone()) - native_logits).abs().max())
        x_norm = (x_raw - mean) / std
        x_hat_norm, z = sae(x_norm)
        x_hat_raw = x_hat_norm * std + mean
        patched_logits = head(x_hat_raw)

        mse_norm = float((x_hat_norm - x_norm).square().mean())
        var_x = float(x_norm.var(dim=0, unbiased=False).mean())
        var_res = float((x_norm - x_hat_norm).var(dim=0, unbiased=False).mean())
        ev = float(1.0 - var_res / (var_x + 1e-8))
        nmse = float(mse_norm / float(x_norm.square().mean().clamp_min(1e-8)))

        base_nll = float(F.cross_entropy(native_logits, y, reduction="mean"))
        patched_nll = float(F.cross_entropy(patched_logits, y, reduction="mean"))
        rel_nll_pct = float(100.0 * (patched_nll - base_nll) / base_nll)

        lp = F.log_softmax(native_logits, dim=-1)
        lq = F.log_softmax(patched_logits, dim=-1)
        kl = float((lp.exp() * (lp - lq)).sum(dim=-1).mean())

        top1 = float((native_logits.argmax(dim=-1) == patched_logits.argmax(dim=-1)).float().mean())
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
        "base_nll": base_nll,
        "patched_nll": patched_nll,
        "delta_nll": patched_nll - base_nll,
        "relative_nll_degradation_pct": rel_nll_pct,
        "kl_base_to_patched": kl,
        "top1_agreement": top1,
        "mean_l0": l0,
        "dictionary_utilization": util,
        "effective_mass_features": eff_mass,
    }


def train_standalone_sae(
    head: FrozenPredictiveHead,
    x_train_raw: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    d_sae: int,
    k: int,
    kl_lambda: float,
    init_seed: int,
    data_seed: int = 42,
    steps: int = 600,
    batch_size: int = 256,
    lr: float = 1e-3,
    checkpoint_step: int | None = None,
) -> tuple[StandaloneTopKSAE, dict[str, float], dict | None]:
    torch.manual_seed(init_seed)
    sae = StandaloneTopKSAE(d_in=x_train_raw.shape[1], d_sae=d_sae, k=k)
    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(data_seed)
    n = len(x_train_raw)

    with torch.no_grad():
        x_train_norm = (x_train_raw - mean) / std
        native_logits_all = head(x_train_raw)
        native_log_probs_all = F.log_softmax(native_logits_all, dim=-1)
        native_probs_all = native_log_probs_all.exp()

    mse_grad_norms = []
    kl_grad_norms = []
    total_grad_norms = []
    clipped = 0
    saved_ckpt = None

    sae.train()
    for step in range(1, steps + 1):
        idx = rng.integers(0, n, size=batch_size)
        xb_norm = x_train_norm[idx]
        x_hat_norm, _ = sae(xb_norm)
        loss_mse = (x_hat_norm - xb_norm).square().mean()

        if kl_lambda > 0.0:
            x_hat_raw = x_hat_norm * std + mean
            patched_logits = head(x_hat_raw)
            lq = F.log_softmax(patched_logits, dim=-1)
            lp = native_log_probs_all[idx]
            p_nat = native_probs_all[idx]
            loss_kl = (p_nat * (lp - lq)).sum(dim=-1).mean()
            loss = loss_mse + kl_lambda * loss_kl
        else:
            loss_kl = torch.zeros_like(loss_mse)
            loss = loss_mse

        # Periodically log isolated component gradient norms without altering update
        if step in (1, steps // 4, steps // 2, steps):
            g_mse = torch.autograd.grad(loss_mse, list(sae.parameters()), retain_graph=True)
            mse_gn = float(torch.sqrt(sum(g.detach().square().sum() for g in g_mse)))
            mse_grad_norms.append(mse_gn)
            if kl_lambda > 0.0:
                g_kl = torch.autograd.grad(kl_lambda * loss_kl, list(sae.parameters()), retain_graph=True)
                kl_gn = float(torch.sqrt(sum(g.detach().square().sum() for g in g_kl)))
            else:
                kl_gn = 0.0
            kl_grad_norms.append(kl_gn)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        sae.project_decoder_grad_tangent_()
        gn = float(torch.nn.utils.clip_grad_norm_(sae.parameters(), 2.0))
        if not np.isfinite(gn):
            raise RuntimeError(f"Non-finite gradient norm at step {step}")
        if gn > 2.0:
            clipped += 1
        total_grad_norms.append(gn)
        opt.step()
        sae.project_decoder_unit_norm_()

        if checkpoint_step is not None and step == checkpoint_step:
            saved_ckpt = {
                "model": copy.deepcopy(sae.state_dict()),
                "opt": copy.deepcopy(opt.state_dict()),
                "rng_state": copy.deepcopy(rng.bit_generator.state),
                "step": step,
            }

    stats = {
        "mean_mse_grad_norm": float(np.mean(mse_grad_norms)),
        "mean_scaled_kl_grad_norm": float(np.mean(kl_grad_norms)),
        "mean_total_grad_norm": float(np.mean(total_grad_norms)),
        "clip_fraction": float(clipped / steps),
        "decoder_max_unit_norm_err": float((sae.decoder.weight.data.norm(dim=0) - 1.0).abs().max()),
    }
    return sae, stats, saved_ckpt


def verify_resume_exact(
    head: FrozenPredictiveHead,
    x_train_raw: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    d_sae: int = 256,
    k: int = 8,
    kl_lambda: float = 0.2,
    steps: int = 20,
) -> float:
    """Verify exact N vs N/2 + restore + N/2 parity on CPU."""
    full_sae, _, ckpt = train_standalone_sae(
        head, x_train_raw, mean, std, d_sae, k, kl_lambda, init_seed=42, data_seed=42, steps=steps, checkpoint_step=steps // 2
    )
    assert ckpt is not None
    # Resume from step N/2
    torch.manual_seed(999)  # Deliberately different seed to confirm full state restore
    resumed = StandaloneTopKSAE(d_in=x_train_raw.shape[1], d_sae=d_sae, k=k)
    resumed.load_state_dict(ckpt["model"])
    opt = torch.optim.AdamW(resumed.parameters(), lr=1e-3, weight_decay=0.0)
    opt.load_state_dict(ckpt["opt"])
    rng = np.random.default_rng(0)
    rng.bit_generator.state = copy.deepcopy(ckpt["rng_state"])

    with torch.no_grad():
        x_train_norm = (x_train_raw - mean) / std
        lp_all = F.log_softmax(head(x_train_raw), dim=-1)
        p_all = lp_all.exp()

    n = len(x_train_raw)
    resumed.train()
    for _ in range(steps // 2, steps):
        idx = rng.integers(0, n, size=256)
        xb_norm = x_train_norm[idx]
        x_hat_norm, _ = resumed(xb_norm)
        loss_mse = (x_hat_norm - xb_norm).square().mean()
        lq = F.log_softmax(head(x_hat_norm * std + mean), dim=-1)
        loss_kl = (p_all[idx] * (lp_all[idx] - lq)).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        (loss_mse + kl_lambda * loss_kl).backward()
        resumed.project_decoder_grad_tangent_()
        torch.nn.utils.clip_grad_norm_(resumed.parameters(), 2.0)
        opt.step()
        resumed.project_decoder_unit_norm_()

    max_diff = max(
        float((full_sae.state_dict()[name] - resumed.state_dict()[name]).abs().max())
        for name in full_sae.state_dict()
    )
    return max_diff


def run_standalone_benchmark(
    summary_dir: Path = SUMMARY_DIR,
    manifest_dir: Path = MANIFEST_DIR,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    steps: int = 600,
) -> dict[str, Path]:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # Prespecified protocol frozen before outcomes
    protocol = {
        "benchmark": "Sprint 7B Standalone Non-Biological Behavior-Preservation Benchmark",
        "domain_isolation": "100% synthetic non-biological sparse-factor MLP classification; zero ProGen-3 or protein data loaded",
        "hypotheses": {
            "H1_divergence": "High-variance nuisance factors vs lower-variance predictive factors cause MSE-only TopK SAE (k=8) to achieve strong numerical EV while incurring substantial downstream KL/NLL degradation.",
            "H2_kl_alignment": "Augmenting MSE with aligned KL(native||reconstructed) at matched sparsity (k=8), post-step unit-norm + tangent decoder gradient projection, and identical seed/data order reduces held-out KL and relative NLL degradation relative to matched MSE-only across 5 independent seeds.",
        },
        "prespecified_dev_lambda_grid": [0.0, 0.05, 0.2, 0.5, 1.0],
        "selection_rule": "Select lambda minimizing development KL subject to dev explained_variance >= 0.85 and dev utilization >= 0.90; evaluate frozen lambda once on untouched assessment split across 5 seeds.",
        "controls": [
            "Untouched frozen predictive head + exact identity patch (max_abs_logit_diff == 0.0)",
            "Matched MSE-only TopK SAE (k=8, lambda=0.0) across all 5 seeds",
            "Dense MSE-only diagnostic (k=16, lambda=0.0) across all 5 seeds",
        ],
        "stopping_criteria": "Abort if identity_max_abs_logit_diff > 0, non-finite gradients, resume_max_diff > 0, or backbone fingerprint drift.",
        "transfer_limitation": "Results test algorithmic behavior-preservation mechanics on synthetic non-biological data only and do NOT establish ProGen-3 efficacy.",
    }

    data = generate_synthetic_nonbio_dataset()
    head = fit_frozen_head(data["x_train"], data["y_train"])
    fp_before = _model_fingerprint(head)

    # Train-only normalization
    mean = data["x_train"].mean(dim=0)
    std = data["x_train"].var(dim=0, unbiased=False).clamp_min(1e-6).sqrt()

    # Exact resume verification
    resume_max_diff = verify_resume_exact(head, data["x_train"], mean, std)
    if resume_max_diff != 0.0:
        raise AssertionError(f"Resume parity failed: {resume_max_diff}")

    # Phase 1: Development-only lambda selection (seed 42 only, never touching x_assess)
    dev_rows = []
    for lam in protocol["prespecified_dev_lambda_grid"]:
        sae, tr_stats, _ = train_standalone_sae(
            head, data["x_train"], mean, std, d_sae=256, k=8, kl_lambda=lam, init_seed=42, data_seed=42, steps=steps
        )
        ev_dev = evaluate_sae_on_head(sae, head, data["x_dev"], data["y_dev"], mean, std)
        if ev_dev["identity_max_abs_logit_diff"] != 0.0:
            raise AssertionError("Identity patch failed")
        dev_rows.append({"split": "development", "condition": f"k8_lam{lam}", "k": 8, "kl_lambda": lam, "seed": 42, **ev_dev, **tr_stats})

    dev_df = pd.DataFrame(dev_rows)
    feasible = dev_df[(dev_df["explained_variance"] >= 0.85) & (dev_df["dictionary_utilization"] >= 0.90)]
    if len(feasible) == 0:
        selected_lambda = float(dev_df.sort_values("kl_base_to_patched").iloc[0]["kl_lambda"])
    else:
        selected_lambda = float(feasible.sort_values("kl_base_to_patched").iloc[0]["kl_lambda"])

    # Phase 2: Held-out untouched assessment across 5 seeds for MSE-only (k=8), Selected MSE+KL (k=8), and Dense MSE-only (k=16)
    assess_rows = []
    conditions = [
        ("MSE_only_k8", 8, 0.0),
        (f"MSE_plus_KL_k8_lam{selected_lambda}", 8, selected_lambda),
        ("Dense_MSE_only_k16", 16, 0.0),
    ]
    for cond_name, k_val, lam in conditions:
        for s in seeds:
            sae, tr_stats, _ = train_standalone_sae(
                head, data["x_train"], mean, std, d_sae=256, k=k_val, kl_lambda=lam, init_seed=s, data_seed=42, steps=steps
            )
            ev_as = evaluate_sae_on_head(sae, head, data["x_assess"], data["y_assess"], mean, std)
            assess_rows.append(
                {
                    "split": "assessment",
                    "condition": cond_name,
                    "k": k_val,
                    "kl_lambda": lam,
                    "seed": s,
                    **ev_as,
                    **tr_stats,
                }
            )

    fp_after = _model_fingerprint(head)
    if fp_after != fp_before:
        raise AssertionError("Frozen head parameters mutated during SAE training")

    assess_df = pd.DataFrame(assess_rows)
    # Seed-level summary per condition
    summary_rows = []
    for cond_name, g in assess_df.groupby("condition", sort=False):
        row = {"condition": cond_name, "k": int(g["k"].iloc[0]), "kl_lambda": float(g["kl_lambda"].iloc[0]), "n_seeds": len(g)}
        for col in [
            "explained_variance",
            "nmse",
            "relative_nll_degradation_pct",
            "kl_base_to_patched",
            "top1_agreement",
            "mean_l0",
            "dictionary_utilization",
            "effective_mass_features",
            "mean_mse_grad_norm",
            "mean_scaled_kl_grad_norm",
            "clip_fraction",
        ]:
            vals = g[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_sd"] = float(vals.std(ddof=1))
            row[f"{col}_min"] = float(vals.min())
            row[f"{col}_max"] = float(vals.max())
        summary_rows.append(row)

    # Paired across-seed comparison: MSE+KL vs MSE-only at k=8
    base_k8 = assess_df[assess_df["condition"] == "MSE_only_k8"].sort_values("seed").reset_index(drop=True)
    kl_k8 = assess_df[assess_df["condition"] == f"MSE_plus_KL_k8_lam{selected_lambda}"].sort_values("seed").reset_index(drop=True)
    paired_seed_diffs = {
        "n_seeds": len(seeds),
        "selected_lambda": selected_lambda,
        "kl_diff_mean": float((kl_k8["kl_base_to_patched"] - base_k8["kl_base_to_patched"]).mean()),
        "kl_diff_sd": float((kl_k8["kl_base_to_patched"] - base_k8["kl_base_to_patched"]).std(ddof=1)),
        "kl_relative_reduction_pct": float(
            100.0 * (base_k8["kl_base_to_patched"].mean() - kl_k8["kl_base_to_patched"].mean()) / base_k8["kl_base_to_patched"].mean()
        ),
        "rel_nll_diff_pp_mean": float((kl_k8["relative_nll_degradation_pct"] - base_k8["relative_nll_degradation_pct"]).mean()),
        "rel_nll_diff_pp_sd": float((kl_k8["relative_nll_degradation_pct"] - base_k8["relative_nll_degradation_pct"]).std(ddof=1)),
        "top1_diff_pp_mean": float(100.0 * (kl_k8["top1_agreement"] - base_k8["top1_agreement"]).mean()),
        "ev_diff_pp_mean": float(100.0 * (kl_k8["explained_variance"] - base_k8["explained_variance"]).mean()),
        "kl_improved_all_seeds": bool((kl_k8["kl_base_to_patched"] < base_k8["kl_base_to_patched"]).all()),
        "rel_nll_improved_all_seeds": bool((kl_k8["relative_nll_degradation_pct"] < base_k8["relative_nll_degradation_pct"]).all()),
    }

    paths = {
        "dev_grid": summary_dir / "exp5_standalone_dev_lambda_grid.csv",
        "assessment_seeds": summary_dir / "exp5_standalone_assessment_seeds.csv",
        "assessment_summary": summary_dir / "exp5_standalone_assessment_summary.csv",
        "manifest": manifest_dir / "exp5_standalone_benchmark_manifest.json",
    }
    dev_df.to_csv(paths["dev_grid"], index=False)
    assess_df.to_csv(paths["assessment_seeds"], index=False)
    pd.DataFrame(summary_rows).to_csv(paths["assessment_summary"], index=False)

    manifest = {
        "status": "COMPLETE",
        "compute": "CPU_ONLY",
        "protocol": protocol,
        "dataset_properties": {
            "n_train": int(len(data["x_train"])),
            "n_dev": int(len(data["x_dev"])),
            "n_assess": int(len(data["x_assess"])),
            "d_in": 64,
            "n_classes": 16,
            "nuisance_var_fraction": data["nuisance_var_fraction"],
            "predictive_var_fraction": data["predictive_var_fraction"],
        },
        "invariants": {
            "frozen_head_fingerprint": fp_before,
            "frozen_head_preserved": fp_before == fp_after,
            "resume_max_state_diff": resume_max_diff,
            "max_identity_logit_diff": float(max(dev_df["identity_max_abs_logit_diff"].max(), assess_df["identity_max_abs_logit_diff"].max())),
            "max_decoder_unit_norm_err": float(max(dev_df["decoder_max_unit_norm_err"].max(), assess_df["decoder_max_unit_norm_err"].max())),
        },
        "selected_lambda_from_dev": selected_lambda,
        "paired_seed_comparison_k8": paired_seed_diffs,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    out = run_standalone_benchmark()
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))
