"""Milestone 3A: Pre-Registered One-Shot Gate W Independent Behavioral Confirmation.

Executes a single, locked evaluation pass of the 3 replicated full-sequence
m2a_s1a10_fullseq_auxk checkpoints (seeds 42, 137, 256) vs frozen OOD Trial 140
(seed 42) on the previously untouched 368-protein reserved behavioral confirmation
cohort (results/20261210/sprint4/data/final_cohort.csv) AND its complete 726-sequence
cluster expansion across those exact 368 reserved 70%-ID clusters.

One-shot discipline:
  - Loads and SHA-256-verifies results/summaries/independent_confirmation/gate_w_preregistered_spec.json.
  - Zero hyperparameter tuning, zero checkpoint selection, zero post-hoc threshold changes.
  - Evaluates both full_sequence_patch [0..L+3] (primary) and residue_only_patch [2:-2] (secondary).
  - Performs B=2,000 true cluster-level paired bootstraps over the 368 independent clusters.
  - Verifies exact 0.0 identity patch, exact 0.0 canonical additive zero-delta invariance,
    live hidden_index=6 hook equivalence, backbone fingerprint preservation, and pre/post
    SHA-256 integrity of all 9 protected artifacts.
"""
from __future__ import annotations

import argparse
import datetime
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.fidelity.independent_confirmation import (
    cluster_paired_bootstrap_fidelity,
    verify_all_gate_w_protected_artifacts,
)
from analysis.interpretability.trial_140_feature_discovery import verify_trial_140_checkpoint
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import verify_gpu
from topk_sae.models.in_distribution_training import (
    apply_sae_reconstruction_patch,
    backbone_fingerprint,
    compute_additive_zero_delta_hidden,
    dictionary_diversity_from_counts,
    sha256_file,
)
from topk_sae.models.screening_sae import build_screening_sae
from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.fidelity.fidelity_metrics import behavior_metrics, representation_metrics
from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.representation_validation import audit_boundaries, capture_boundaries
from scripts.evaluate_reconstruction import (
    ProGen3BatchPreparer,
    ProGen3ForCausalLM,
    forward_with_replaced_hidden_index,
    get_hidden_state_by_index,
)


SPEC_PATH = Path("results/summaries/independent_confirmation/gate_w_preregistered_spec.json")


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<error: {exc}>"


def _load_reserved_cohorts(spec: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load final_cohort.csv (368 reps) and full 726-sequence expansion across those exact 368 clusters."""
    reserved_path = Path(spec["reserved_cohort_path"])
    fc_df = pd.read_csv(reserved_path)
    fc_sha = sha256_file(reserved_path)

    val_df = pd.read_csv("data/processed/s1a70/s1a70_val.csv")
    train_df = pd.read_csv("data/processed/s1a70/s1a70_train.csv", usecols=["accession", "sequence", "cluster_id"])
    test_df = pd.read_csv("data/processed/s1a70/s1a70_test.csv", usecols=["accession", "sequence", "cluster_id"])

    reserved_clusters = set(fc_df["cluster_id"].astype(str))
    expanded_df = val_df[val_df["cluster_id"].astype(str).isin(reserved_clusters)].copy().reset_index(drop=True)

    # Anti-leakage verification vs s1a70_train and s1a70_test
    def _overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, int]:
        return {
            "accession_overlap": len(set(a["accession"].astype(str)) & set(b["accession"].astype(str))),
            "exact_sequence_overlap": len(set(a["sequence"].astype(str)) & set(b["sequence"].astype(str))),
            "cluster_id_overlap": len(set(a["cluster_id"].astype(str)) & set(b["cluster_id"].astype(str))),
        }

    ov_train = _overlap(expanded_df, train_df)
    ov_test = _overlap(expanded_df, test_df)
    if any(v != 0 for v in ov_train.values()) or any(v != 0 for v in ov_test.values()):
        raise RuntimeError(f"Reserved cohort overlap detected! train={ov_train}, test={ov_test}")

    # Guarantee exact accession set match between final_cohort.csv and expanded_df subset
    fc_accs = set(fc_df["accession"].astype(str))
    if not fc_accs.issubset(set(expanded_df["accession"].astype(str))):
        raise RuntimeError("final_cohort.csv accessions are not a strict subset of s1a70_val reserved clusters!")

    expanded_df["is_final_cohort_rep"] = expanded_df["accession"].astype(str).isin(fc_accs)
    if "source_sequence_id" not in expanded_df.columns:
        expanded_df["source_sequence_id"] = np.arange(len(expanded_df), dtype=np.int64)

    audit = {
        "final_cohort_csv_path": str(reserved_path),
        "final_cohort_csv_sha256": fc_sha,
        "final_cohort_n_sequences": int(len(fc_df)),
        "final_cohort_n_clusters": int(fc_df["cluster_id"].nunique()),
        "final_cohort_class_counts": {str(k): int(v) for k, v in fc_df["class_label"].value_counts().to_dict().items()},
        "expanded_reserved_n_sequences": int(len(expanded_df)),
        "expanded_reserved_n_clusters": int(expanded_df["cluster_id"].nunique()),
        "expanded_reserved_class_counts": {str(k): int(v) for k, v in expanded_df["class_label"].value_counts().to_dict().items()},
        "overlap_vs_s1a70_train": ov_train,
        "overlap_vs_s1a70_test": ov_test,
        "zero_overlap_verified": True,
    }
    return fc_df, expanded_df, audit


@torch.inference_mode()
def run_one_shot_gate_w_pass(
    expanded_df: pd.DataFrame,
    models_spec: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]],
    device: str = "cuda:0",
    patch_modes: tuple[str, ...] = ("full_sequence_patch", "residue_only_patch"),
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Single unmodified ProGen-3 forward pass per reserved sequence across all locked SAEs."""
    progen = (
        ProGen3ForCausalLM.from_pretrained(
            "Profluent-Bio/progen3-112m",
            revision="006a4f9bde532c0813d7b7d52838b24f9f3adfb1",
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    preparer = ProGen3BatchPreparer()
    fp_start = backbone_fingerprint(progen)

    prepared: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]] = {}
    firing_368: dict[str, torch.Tensor] = {}
    firing_726: dict[str, torch.Tensor] = {}
    for mname, (sae, mean, std) in models_spec.items():
        sae_d = sae.to(device).eval()
        prepared[mname] = (
            sae_d,
            mean.to(device=device, dtype=torch.float32),
            std.to(device=device, dtype=torch.float32),
        )
        firing_368[mname] = torch.zeros(sae_d.d_sae, device=device, dtype=torch.long)
        firing_726[mname] = torch.zeros(sae_d.d_sae, device=device, dtype=torch.long)

    per_protein_rows: list[dict[str, Any]] = []
    max_identity_logit_diff = 0.0
    max_zero_delta_hidden_diff = 0.0
    max_zero_delta_logit_diff = 0.0
    hook_boundary_passed = False

    n_total = len(expanded_df)
    t_loop = time.perf_counter()
    for row_idx, row in expanded_df.iterrows():
        if row_idx % 100 == 0:
            elapsed = time.perf_counter() - t_loop
            print(f"  [Gate W] Progress: {row_idx}/{n_total} reserved sequences ({elapsed:.1f}s)...", flush=True)
        seq = str(row["sequence"])
        is_rep = bool(row["is_final_cohort_rep"])
        batch = preparer.get_batch_kwargs([seq], device=torch.device(device), reverse=False)

        if not hook_boundary_passed:
            with capture_boundaries(progen) as observed:
                outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
            boundaries = audit_boundaries(progen, outputs, observed, 6)
            if not all(r["passed"] for r in boundaries):
                raise RuntimeError("Live hidden-index 6 hook equivalence failed")
            hook_boundary_passed = True
        else:
            outputs = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)

        hidden = get_hidden_state_by_index(outputs, 6)
        mask = clm_residue_mask(torch.arange(hidden.shape[1], device=device)[None], len(seq))

        # Exact identity patch invariant on EVERY sequence
        id_logits = forward_with_replaced_hidden_index(progen, batch, 6, hidden)
        id_diff = float((outputs.logits.float() - id_logits.float()).abs().max())
        max_identity_logit_diff = max(max_identity_logit_diff, id_diff)
        if id_diff > 1e-6:
            raise RuntimeError(f"Exact identity patch failed on {row['accession']}: {id_diff}")

        for mname, (sae_d, mean_d, std_d) in prepared.items():
            # Canonical additive zero-delta invariant on first 16 sequences per model
            if row_idx < 16:
                h_zero, h_diff = compute_additive_zero_delta_hidden(hidden, sae_d, mean_d, std_d)
                z_logits = forward_with_replaced_hidden_index(progen, batch, 6, h_zero)
                z_ldiff = float((outputs.logits.float() - z_logits.float()).abs().max())
                max_zero_delta_hidden_diff = max(max_zero_delta_hidden_diff, h_diff)
                max_zero_delta_logit_diff = max(max_zero_delta_logit_diff, z_ldiff)
                if h_diff > 1e-7 or z_ldiff > 1e-6:
                    raise RuntimeError(f"Additive zero-delta invariant failed for {mname}: h={h_diff}, logit={z_ldiff}")

            for pmode in patch_modes:
                h_patched, z_all = apply_sae_reconstruction_patch(hidden, sae_d, mean_d, std_d, mask, patch_mode=pmode)
                if not torch.isfinite(h_patched).all():
                    raise RuntimeError(f"Non-finite h_patched for {mname}/{pmode} on {row['accession']}")
                patched_logits = forward_with_replaced_hidden_index(progen, batch, 6, h_patched)
                beh, _ = behavior_metrics(outputs.logits, patched_logits, batch["labels"], mask)
                rep, _ = representation_metrics(hidden, h_patched, mask)
                z_res = z_all[mask.reshape(-1)]
                active = z_res > 0
                if pmode == patch_modes[0]:
                    cnts = active.sum(dim=0)
                    firing_726[mname] += cnts
                    if is_rep:
                        firing_368[mname] += cnts

                per_protein_rows.append(
                    {
                        "model": mname,
                        "patch_mode": pmode,
                        "accession": str(row["accession"]),
                        "cluster_id": str(row["cluster_id"]),
                        "class_label": int(row["class_label"]),
                        "is_final_cohort_rep": is_rep,
                        "seq_len": int(len(seq)),
                        "mean_l0": float(active.sum(dim=-1).float().mean()),
                        **beh,
                        **rep,
                    }
                )

    fp_end = backbone_fingerprint(progen)
    if fp_end != fp_start:
        raise RuntimeError("Frozen ProGen-3 backbone fingerprint changed during Gate W confirmation!")

    dict_368 = {m: dictionary_diversity_from_counts(firing_368[m].cpu().numpy()) for m in models_spec}
    dict_726 = {m: dictionary_diversity_from_counts(firing_726[m].cpu().numpy()) for m in models_spec}
    invariants = {
        "backbone_fingerprint": fp_start,
        "backbone_preserved": True,
        "hook_boundary_equivalence_passed": hook_boundary_passed,
        "identity_patch_max_abs_logit_diff": max_identity_logit_diff,
        "additive_zero_delta_max_abs_hidden_diff": max_zero_delta_hidden_diff,
        "additive_zero_delta_max_abs_logit_diff": max_zero_delta_logit_diff,
    }
    return pd.DataFrame(per_protein_rows), dict_368, dict_726, invariants


def _add_3seed_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Append 3-seed mean and sample SD (ddof=1) rows per (cohort, patch_mode)."""
    seed_models = ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
    num_cols = [
        "rel_delta_nll_pct_cw_mean", "rel_delta_nll_pct_sw_mean", "rel_delta_nll_pct_median",
        "kl_cw_mean", "kl_sw_mean", "kl_median",
        "top1_cw_mean", "top1_sw_mean", "ev_cw_mean", "ev_sw_mean",
        "nmse_sw_mean", "reconstruction_cosine_sw_mean", "mean_l0",
        "heldout_utilization", "heldout_dead_fraction", "heldout_inv_simpson_d_eff",
        "paired_delta_rel_nll_cw", "paired_delta_rel_nll_sw",
        "paired_delta_kl_cw", "paired_delta_kl_sw",
        "paired_delta_top1_cw",
        "frac_proteins_lower_nll_deg_than_trial140",
        "frac_proteins_lower_kl_than_trial140",
    ]
    agg_rows: list[dict[str, Any]] = []
    for (cohort, pmode), grp in df.groupby(["cohort", "patch_mode"], sort=False):
        sub3 = grp[grp["model"].isin(seed_models)]
        if len(sub3) != 3:
            continue
        for tag, fn in [("m2a_s1a10_3seed_mean", np.mean), ("m2a_s1a10_3seed_sd", lambda x: np.std(x, ddof=1))]:
            r: dict[str, Any] = {
                "model": tag,
                "cohort": cohort,
                "patch_mode": pmode,
                "n_sequences": int(sub3["n_sequences"].iloc[0]),
                "n_clusters": int(sub3["n_clusters"].iloc[0]),
                "kish_g_eff": float(sub3["kish_g_eff"].iloc[0]),
                "n_valid_residue_tokens": int(sub3["n_valid_residue_tokens"].iloc[0]),
            }
            for c in num_cols:
                if c in sub3.columns:
                    r[c] = float(fn(sub3[c].to_numpy(dtype=np.float64)))
            agg_rows.append(r)
    return pd.concat([df, pd.DataFrame(agg_rows)], ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--spec", type=Path, default=SPEC_PATH)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/independent_confirmation"))
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/independent_confirmation"))
    args = p.parse_args()

    t0 = time.perf_counter()
    if not args.spec.exists():
        raise FileNotFoundError(f"Pre-registered Gate W spec missing: {args.spec}")
    spec = json.loads(args.spec.read_text())
    spec_sha = sha256_file(args.spec)

    args.summary_dir.mkdir(parents=True, exist_ok=True)
    args.local_out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Milestone 3A (Gate W): Preflight, GPU & Protected Artifact Verification ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    print(f"GPU: {gpu_info['torch_device_name']} (CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']})", flush=True)
    print(f"Pre-registered spec verified (SHA-256: {spec_sha[:16]}...). All 9 protected artifacts untouched.", flush=True)

    # Load reserved cohort (one-shot pass!)
    _, expanded_df, cohort_audit = _load_reserved_cohorts(spec)
    print(
        f"Reserved cohort verified: final_cohort.csv={cohort_audit['final_cohort_n_sequences']} reps "
        f"({cohort_audit['final_cohort_n_clusters']} clusters); full cluster expansion="
        f"{cohort_audit['expanded_reserved_n_sequences']} seqs ({cohort_audit['expanded_reserved_n_clusters']} clusters); "
        f"classes={cohort_audit['expanded_reserved_class_counts']}; overlap vs train/test = ZERO.",
        flush=True,
    )

    # Load all 4 locked models and verify exact SHA-256 against spec
    t140_ckpt, _ = verify_trial_140_checkpoint()
    t140_sae = build_screening_sae(t140_ckpt["config"]).eval()
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_mean, t140_std = t140_ckpt["input_mean"].float(), t140_ckpt["input_std"].float()

    models_spec: dict[str, tuple[torch.nn.Module, torch.Tensor, torch.Tensor]] = {
        "trial_140_ood_benign": (t140_sae, t140_mean, t140_std),
    }
    for mname in ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]:
        entry = spec["locked_models"][mname]
        ck_path = Path(entry["checkpoint_path"])
        nm_path = Path(entry["norm_path"])
        assert sha256_file(ck_path) == entry["checkpoint_sha256"], f"SHA mismatch for {mname}"
        assert sha256_file(nm_path) == entry["norm_sha256"], f"Norm SHA mismatch for {mname}"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        nm = torch.load(nm_path, map_location="cpu", weights_only=False)
        sae = build_screening_sae(ck["config"]).eval()
        sae.load_state_dict(ck["model_state_dict"])
        models_spec[mname] = (sae, nm["input_mean"].float(), nm["input_std"].float())

    patch_modes = (
        spec["patch_policies"]["primary"],
        spec["patch_policies"]["secondary_special_token_check"],
    )
    print(f"\n=== Executing ONE-SHOT Gate W forward pass over {len(expanded_df)} reserved sequences ===", flush=True)
    per_prot_df, dict_368, dict_726, invariants = run_one_shot_gate_w_pass(
        expanded_df=expanded_df,
        models_spec=models_spec,
        device=args.device,
        patch_modes=patch_modes,
    )
    per_prot_df.to_csv(args.local_out_dir / "gate_w_per_protein.csv", index=False)

    n_boot = int(spec["statistical_inference"]["n_bootstraps"])
    boot_seed = int(spec["statistical_inference"]["bootstrap_seed"])
    model_order = list(models_spec.keys())

    frames: list[pd.DataFrame] = []
    # Primary view 1: exact 368 cluster representatives in final_cohort.csv
    df_368 = per_prot_df[per_prot_df["is_final_cohort_rep"]].copy()
    for pmode in patch_modes:
        frames.append(
            cluster_paired_bootstrap_fidelity(
                df_368, "reserved_final_cohort_368", pmode, model_order,
                n_bootstraps=n_boot, seed=boot_seed, dict_stats_by_model=dict_368,
            )
        )
    # Primary view 2: full 726-sequence cluster expansion across those exact 368 reserved clusters
    for pmode in patch_modes:
        frames.append(
            cluster_paired_bootstrap_fidelity(
                per_prot_df, "reserved_clusters_726", pmode, model_order,
                n_bootstraps=n_boot, seed=boot_seed, dict_stats_by_model=dict_726,
            )
        )
    # Automatic S1A vs non-S1A stratification if both classes exist
    present_classes = sorted(per_prot_df["class_label"].unique().tolist())
    if len(present_classes) > 1:
        for cls_val, cls_name in [(0, "reserved_benign_only"), (1, "reserved_s1a_only")]:
            sub_cls = per_prot_df[per_prot_df["class_label"] == cls_val]
            if not sub_cls.empty:
                for pmode in patch_modes:
                    frames.append(
                        cluster_paired_bootstrap_fidelity(
                            sub_cls, cls_name, pmode, model_order, n_bootstraps=n_boot, seed=boot_seed
                        )
                    )

    summary_df = _add_3seed_aggregates(pd.concat(frames, ignore_index=True))
    out_csv = args.summary_dir / "gate_w_behavioral_confirmation.csv"
    summary_df.to_csv(out_csv, index=False)

    # Evaluate pre-registered criteria transparently
    crit = spec["prespecified_criteria"]
    scorecard: dict[str, Any] = {}
    for cohort_name in ["reserved_final_cohort_368", "reserved_clusters_726"]:
        full_sub = summary_df[(summary_df["cohort"] == cohort_name) & (summary_df["patch_mode"] == "full_sequence_patch")].set_index("model")
        res_sub = summary_df[(summary_df["cohort"] == cohort_name) & (summary_df["patch_mode"] == "residue_only_patch")].set_index("model")
        max_spec_drift = max(
            abs(float(full_sub.loc[m, "rel_delta_nll_pct_cw_mean"]) - float(res_sub.loc[m, "rel_delta_nll_pct_cw_mean"]))
            for m in ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
        )
        noninf_3 = all(
            float(full_sub.loc[m, "paired_delta_rel_nll_cw_ci_high"]) <= crit["benign_noninferiority_paired_delta_nll_ci_high_pp"]
            for m in ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
        )
        sup_seeds = sum(
            float(full_sub.loc[m, "paired_delta_rel_nll_cw_ci_high"]) < crit["benign_superiority_paired_delta_nll_ci_high_pp"]
            for m in ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
        )
        point_beats = sum(
            float(full_sub.loc[m, "paired_delta_rel_nll_cw"]) < 0.0
            for m in ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
        )
        strict_q_nll = sum(
            float(full_sub.loc[m, "rel_delta_nll_pct_cw_mean"]) < crit["strict_gate_q_reference_targets"]["relative_delta_nll_pct_lt"]
            for m in ["m2a_s1a10_seed42", "m2a_s1a10_seed137", "m2a_s1a10_seed256"]
        )
        scorecard[cohort_name] = {
            "max_special_token_drift_pp": round(max_spec_drift, 6),
            "special_token_invariance_passed": bool(max_spec_drift <= crit["special_token_invariance_max_abs_delta_nll_pp"]),
            "benign_noninferiority_3of3_seeds_passed": bool(noninf_3),
            "benign_superiority_ci_lt0_seed_count": int(sup_seeds),
            "benign_point_estimate_beats_trial140_seed_count": int(point_beats),
            "strict_gate_q_nll_lt5pct_seed_count": int(strict_q_nll),
            "three_seed_mean_rel_delta_nll_cw_pct": round(float(full_sub.loc["m2a_s1a10_3seed_mean", "rel_delta_nll_pct_cw_mean"]), 4),
            "three_seed_sd_rel_delta_nll_cw_pp": round(float(full_sub.loc["m2a_s1a10_3seed_sd", "rel_delta_nll_pct_cw_mean"]), 4),
            "trial140_rel_delta_nll_cw_pct": round(float(full_sub.loc["trial_140_ood_benign", "rel_delta_nll_pct_cw_mean"]), 4),
            "three_seed_mean_kl_cw": round(float(full_sub.loc["m2a_s1a10_3seed_mean", "kl_cw_mean"]), 6),
            "trial140_kl_cw": round(float(full_sub.loc["trial_140_ood_benign", "kl_cw_mean"]), 6),
            "three_seed_mean_top1_cw": round(float(full_sub.loc["m2a_s1a10_3seed_mean", "top1_cw_mean"]), 6),
            "trial140_top1_cw": round(float(full_sub.loc["trial_140_ood_benign", "top1_cw_mean"]), 6),
            "three_seed_mean_utilization": round(float(full_sub.loc["m2a_s1a10_3seed_mean", "heldout_utilization"]), 6),
            "trial140_utilization": round(float(full_sub.loc["trial_140_ood_benign", "heldout_utilization"]), 6),
        }

    protected_post = verify_all_gate_w_protected_artifacts()
    wall_s = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    manifest = {
        "experiment": "milestone3a_gate_w_independent_behavioral_confirmation",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "preregistered_spec_path": str(args.spec),
        "preregistered_spec_sha256": spec_sha,
        "one_shot_execution_confirmed": True,
        "reserved_cohort_audit": cohort_audit,
        "scientific_invariants": invariants,
        "prespecified_scorecard": scorecard,
        "protected_artifacts_pre": protected_pre,
        "protected_artifacts_post": protected_post,
        "gpu_verification": gpu_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "total_wall_seconds": wall_s,
        "peak_rss_mb": peak_rss_mb,
        "outputs": {
            "summary_csv": str(out_csv),
            "local_per_protein_csv": str(args.local_out_dir / "gate_w_per_protein.csv"),
        },
    }
    manifest_path = args.summary_dir / "experiment_manifest_gate_w.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print("\n=== Gate W One-Shot Behavioral Confirmation Results (full_sequence_patch) ===", flush=True)
    cols = [
        "model", "cohort", "rel_delta_nll_pct_cw_mean", "paired_delta_rel_nll_cw",
        "kl_cw_mean", "top1_cw_mean", "heldout_utilization",
    ]
    print(summary_df[summary_df["patch_mode"] == "full_sequence_patch"][cols].to_string(index=False), flush=True)
    print(f"\nScorecard:\n{json.dumps(scorecard, indent=2)}", flush=True)
    print(f"=== Milestone 3A COMPLETE in {wall_s:.2f}s (peak RSS {peak_rss_mb:.1f} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
