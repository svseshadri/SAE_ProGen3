"""Task 1 — Circuit Deep-Dive: Contrastive Gemini Neon Auto-Interpretation & Blinded M3B Verification.

Runs the exact Stage 2 contrastive discovery exemplar extraction (ZERO held-out leakage) +
models/gemini-4-neon hypothesis generation + blinded Milestone 3B held-out simulation verification on:
  - All 8 seed-137 Trypsin-vs-Chymotrypsin circuit latents:
      [6045, 13078, 3653, 16928, 29608, 17315, 9406, 21821]
  - All 8 seed-137 Basic-vs-Hydrophobic S1 circuit latents (from experiment_manifest_bio_confirmation.json):
      [3653, 1732, 21223, 13078, 22696, 9427, 25374, 20077]
  - Gly193 z[22583] and SWG216 W z[28803]
(16 unique latents total; enforces a strict $5.00 hard cap / $4.50 circuit breaker.)

Explicitly inspects and documents why z[6045] and z[9406] matched IPR000209 in Stage 1B.
"""
from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from analysis.fidelity.independent_confirmation import verify_all_gate_w_protected_artifacts
from analysis.interpretability.multiscale_atlas_and_llm import (
    BudgetTracker,
    call_gemini_json,
    extract_contrastive_windows_gpu,
    load_gemini_api_key_redacted,
    merge_uniprot_tables,
    resolve_gemini_neon_model,
    verify_secret_git_ignored,
)
from experiments.biological_feature_discovery.run_protease_feature_atlas_stage1 import (
    M2B_CKPTS,
    M2B_SHARED_NORM,
    _filter_and_verify_disjoint_vs_reserved_and_m3b,
)
from experiments.biological_feature_discovery.run_protease_feature_atlas_stage1b import (
    _build_disc_loader,
    _load_m3b_660_and_loader,
)
from experiments.biological_feature_discovery.run_protease_feature_atlas_stage2_llm import (
    HYPOTHESIS_SCHEMA,
    SIMULATION_SCHEMA,
    _prepare_heldout_eval_set,
    build_blinded_simulation_prompt,
    build_contrastive_hypothesis_prompt,
    score_simulation_predictions,
)
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import (
    _load_stage1_cohorts_and_sources,
    verify_gpu,
)
from topk_sae.models.screening_sae import build_screening_sae


TRYP_CHYM_SEED137_LIDS = [6045, 13078, 3653, 16928, 29608, 17315, 9406, 21821]
EXTRA_LANDMARK_LIDS = [22583, 28803]


@torch.inference_mode()
def _compute_sparse_seq_max_for_subset(
    n_seq: int,
    raw_seq_loader: Any,
    encode_fn: Any,
    target_lids: list[int],
    d_sae: int = 32768,
    device: str = "cuda:0",
    batch_tokens: int = 8192,
) -> sp.csr_matrix:
    """Fast single-pass GPU sequence-max matrix populated ONLY for target_lids (needed by exemplar extractor)."""
    dev = torch.device(device)
    lids_t = torch.tensor(target_lids, dtype=torch.long, device=dev)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    buf_x: list[np.ndarray] = []
    buf_meta: list[tuple[int, int]] = []
    buf_t = 0
    for i in range(n_seq):
        arr = raw_seq_loader(i)
        L = int(arr.shape[0])
        buf_x.append(arr)
        buf_meta.append((i, L))
        buf_t += L
        if buf_t < batch_tokens and i < n_seq - 1:
            continue
        xb = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(dev, dtype=torch.float32)
        zb = encode_fn(xb)[:, lids_t]  # [T, n_target]
        off = 0
        for si, L_s in buf_meta:
            smax = zb[off : off + L_s].max(dim=0).values.cpu().numpy()
            off += L_s
            for j, v in enumerate(smax):
                if v > 0.0:
                    rows.append(si)
                    cols.append(int(target_lids[j]))
                    vals.append(float(v))
        buf_x.clear()
        buf_meta.clear()
        buf_t = 0

    return sp.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_seq, d_sae),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stage1-local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--atlas-local-dir", type=Path, default=Path("results/20261224/protease_feature_atlas"))
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/pre_milestone4"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/pre_milestone4"))
    p.add_argument("--env-file", type=Path, default=Path("GEMINI_API_KEY.env"))
    p.add_argument("--hard-cap-usd", type=float, default=5.0)
    p.add_argument("--circuit-breaker-usd", type=float, default=4.5)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Task 1: Circuit Deep-Dive Pre-Flight ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    secret_audit = verify_secret_git_ignored(args.env_file)
    api_key = load_gemini_api_key_redacted(args.env_file)
    neon_info = resolve_gemini_neon_model(api_key)
    model_id = neon_info["model_id"]
    print(
        f"GPU: {gpu_info['torch_device_name']} | CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']} | "
        f"Gemini model: {model_id}",
        flush=True,
    )

    # Read frozen Milestone 3B bio confirmation manifest for exact seed 137 circuit lists & weights
    m3b_manifest = json.loads(
        Path("results/summaries/independent_confirmation/experiment_manifest_bio_confirmation.json").read_text()
    )
    tc_cfg = m3b_manifest["frozen_discovery_artifacts"]["k8_trypsin_vs_chymotrypsin_circuits"]["m2a_s1a10_seed137"]
    bh_cfg = m3b_manifest["frozen_discovery_artifacts"]["k8_basic_vs_hydrophobic_circuits"]["m2a_s1a10_seed137"]
    tc_lids = [int(x) for x in tc_cfg["selected_latents"]]
    bh_lids = [int(x) for x in bh_cfg["selected_latents"]]
    assert tc_lids == TRYP_CHYM_SEED137_LIDS, f"Manifest mismatch: {tc_lids} != {TRYP_CHYM_SEED137_LIDS}"

    tc_coef_map = {int(lid): float(c) for lid, c in zip(tc_lids, tc_cfg["coef"])}
    bh_coef_map = {int(lid): float(c) for lid, c in zip(bh_lids, bh_cfg["coef"])}
    target_lids = list(dict.fromkeys(tc_lids + bh_lids + EXTRA_LANDMARK_LIDS))
    print(
        f"Targets ({len(target_lids)} unique): Tryp/Chym={tc_lids} | Basic/Hyd={bh_lids} | Extra={EXTRA_LANDMARK_LIDS}",
        flush=True,
    )

    # Load seed 137 atlas metadata
    atlas_df = pd.read_csv("results/summaries/protease_feature_atlas/seed137_protease_and_bg_atlas_annotated.csv")
    atlas_idx = atlas_df.set_index("latent_id")
    enriched_df = pd.read_csv(args.atlas_local_dir / "stage1b_seed137_32k_enriched.csv.gz").set_index("latent_id")

    # Load discovery (verified disjoint vs reserved + M3B) and M3B held-out 660 sequences
    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(args.stage1_local_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().assign(role="s1a")
    bg_df = cm_df[cm_df["class_label"] == 0].copy().assign(role="bg")
    s8_df = hn_df[hn_df["class_label"] == 0].copy().assign(role="s8")
    disc_raw = pd.concat([s1a_df, s8_df, bg_df], ignore_index=True).drop_duplicates("accession").reset_index(drop=True)
    disc_df, disjoint_audit = _filter_and_verify_disjoint_vs_reserved_and_m3b(disc_raw)
    assert disjoint_audit["m3b_heldout_strictly_disjoint_70id"], f"Disjointness failed: {disjoint_audit}"
    disc_loader = _build_disc_loader([seq_source_map[str(a)] for a in disc_df["accession"]])
    m3b_df, m3b_loader = _load_m3b_660_and_loader()

    ft_disc = merge_uniprot_tables(
        args.atlas_local_dir / "uniprot_discovery_ft_annotations.tsv",
        args.atlas_local_dir / "uniprot_discovery_multiscale_extra.tsv",
    )
    ft_m3b = pd.read_csv(args.atlas_local_dir / "uniprot_m3b_660_multiscale.tsv", sep="\t")

    # Load frozen m2a_s1a10_fullseq_auxk seed 137 + shared norm
    dev = torch.device(args.device)
    ckpt = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae = build_screening_sae(ckpt["config"]).to(dev).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    norm = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu = norm["mean"].to(dev, dtype=torch.float32)
    sd = norm["std"].to(dev, dtype=torch.float32)

    @torch.inference_mode()
    def encode_fn(xb: torch.Tensor) -> torch.Tensor:
        return sae((xb - mu) / sd)["z"]

    print("Computing sparse seq-max matrices for the 16 target latents on discovery + M3B...", flush=True)
    X_disc = _compute_sparse_seq_max_for_subset(len(disc_df), disc_loader, encode_fn, target_lids, device=args.device)
    X_m3b = _compute_sparse_seq_max_for_subset(len(m3b_df), m3b_loader, encode_fn, target_lids, device=args.device)

    dom_aa_map = {lid: str(atlas_idx.loc[lid, "dominant_peak_aa"] or "") for lid in target_lids}

    print("Extracting contrastive discovery windows (8 pos + 5 silent hard neg) & M3B held-out windows...", flush=True)
    disc_windows = extract_contrastive_windows_gpu(
        disc_df, disc_loader, ft_disc, encode_fn, target_lids, X_disc, dom_aa_map,
        device=args.device, n_pos=8, n_neg=5, window_half=10, is_heldout=False, seed=42,
    )
    m3b_windows = extract_contrastive_windows_gpu(
        m3b_df, m3b_loader, ft_m3b, encode_fn, target_lids, X_m3b, dom_aa_map,
        device=args.device, n_pos=6, n_neg=6, window_half=10, is_heldout=True, seed=137,
    )

    # Save raw extracted windows locally for reproducibility / audit
    (args.local_out_dir / "task1_circuit_windows.json").write_text(
        json.dumps(
            {
                "target_lids": target_lids,
                "discovery_windows": {str(k): v for k, v in disc_windows.items()},
                "heldout_m3b_windows": {str(k): v for k, v in m3b_windows.items()},
            },
            indent=2,
        )
        + "\n"
    )

    # Run Gemini Neon hypothesis generation + blinded M3B held-out simulation with $5.00 hard cap / $4.50 breaker
    budget = BudgetTracker(hard_cap_usd=args.hard_cap_usd, circuit_breaker_usd=args.circuit_breaker_usd)
    rows: list[dict[str, Any]] = []
    ipr000209_audit: dict[str, Any] = {}

    for lid in target_lids:
        budget.check_budget()
        rmeta = enriched_df.loc[lid].to_dict() if lid in enriched_df.index else atlas_idx.loc[lid].to_dict()
        ameta = atlas_idx.loc[lid]

        # Build contrastive hypothesis prompt (strictly discovery split only!)
        prompt_h = build_contrastive_hypothesis_prompt(disc_windows[lid], rmeta, blind_context=False)
        if lid in (6045, 9406):
            prompt_h += (
                "\n\nAdditional diagnostic note: In protein-level InterPro screening this latent correlated with "
                "IPR000209 (Peptidase S8/S53) alongside S1A/BG firing. Inspect the exact residue windows above "
                "and explain clearly whether it detects a true S8-specific feature, a shared cross-family "
                "structural/glycine/cysteine motif, or a broad fold/composition pattern."
            )
        hyp, usage_h = call_gemini_json(
            api_key, model_id, prompt_h, HYPOTHESIS_SCHEMA, max_output_tokens=4096, thinking_level="LOW"
        )
        budget.record(usage_h)
        budget.check_budget()

        # Blinded Milestone 3B held-out simulation verification
        ho_items, ho_y = _prepare_heldout_eval_set(m3b_windows[lid], seed=2000 + lid)
        sim_metrics = {
            "pearson_r": float("nan"),
            "spearman_rho": float("nan"),
            "binary_f1": float("nan"),
            "auroc": float("nan"),
        }
        usage_s: dict[str, Any] = {}
        if len(ho_items) >= 4:
            prompt_s = build_blinded_simulation_prompt(hyp, ho_items)
            sim_out, usage_s = call_gemini_json(
                api_key, model_id, prompt_s, SIMULATION_SCHEMA, max_output_tokens=4096, thinking_level="LOW"
            )
            budget.record(usage_s)
            budget.check_budget()
            scores = sim_out.get("scores", [])
            if len(scores) == len(ho_y):
                sim_metrics = score_simulation_predictions(ho_y, np.array(scores, dtype=np.float64))

        in_tc = lid in tc_coef_map
        in_bh = lid in bh_coef_map
        if in_tc and in_bh:
            group = "both_tryp_chym_and_basic_hyd"
        elif in_tc:
            group = "tryp_vs_chym_k8"
        elif in_bh:
            group = "basic_vs_hyd_k8"
        else:
            group = "rescued_landmark"

        llm_verified = bool(
            np.isfinite(sim_metrics["pearson_r"])
            and sim_metrics["pearson_r"] >= 0.40
            and np.isfinite(sim_metrics["binary_f1"])
            and sim_metrics["binary_f1"] >= 0.60
        )

        # Inspect top discovery exemplar roles & motifs for IPR000209 diagnostic
        pos_roles = [it["role"] for it in disc_windows[lid]["positives"]]
        pos_seqs = [it["window_plain"] for it in disc_windows[lid]["positives"][:4]]
        if lid in (6045, 9406):
            ipr000209_audit[str(lid)] = {
                "latent_id": lid,
                "seq_fire_rate_s1a": float(ameta["seq_fire_rate_s1a"]),
                "seq_fire_rate_s8": float(ameta["seq_fire_rate_s8"]),
                "seq_fire_rate_bg": float(ameta["seq_fire_rate_bg"]),
                "tok_fire_rate_bg": float(ameta["tok_fire_rate_bg"]),
                "spatial_scope": str(ameta["spatial_scope"]),
                "s1a_median_offset_ser195": float(ameta["s1a_median_offset_ser195"])
                if pd.notna(ameta["s1a_median_offset_ser195"]) else None,
                "tryp_chym_coef": tc_coef_map.get(lid),
                "top8_discovery_roles": pos_roles,
                "sample_discovery_windows": pos_seqs,
                "llm_label": hyp["llm_label"],
                "biochemical_mechanism": hyp["biochemical_mechanism"],
                "contrastive_distinction": hyp["contrastive_distinction"],
                "heldout_m3b_pearson_r": sim_metrics["pearson_r"],
                "heldout_m3b_binary_f1": sim_metrics["binary_f1"],
                "heldout_m3b_auroc": sim_metrics["auroc"],
                "llm_verified_heldout": llm_verified,
            }

        row = {
            "latent_id": int(lid),
            "circuit_group": group,
            "in_tryp_chym_k8": in_tc,
            "tryp_chym_coef": round(tc_coef_map[lid], 6) if in_tc else np.nan,
            "in_basic_hyd_k8": in_bh,
            "basic_hyd_coef": round(bh_coef_map[lid], 6) if in_bh else np.nan,
            "seq_fire_rate_s1a": float(ameta["seq_fire_rate_s1a"]),
            "seq_fire_rate_s8": float(ameta["seq_fire_rate_s8"]),
            "seq_fire_rate_bg": float(ameta["seq_fire_rate_bg"]),
            "tok_fire_rate_bg": float(ameta["tok_fire_rate_bg"]),
            "spatial_scope": str(ameta["spatial_scope"]),
            "dominant_peak_aa": str(ameta["dominant_peak_aa"]),
            "s1a_median_offset_ser195": ameta["s1a_median_offset_ser195"],
            "s1a_iqr_offset_ser195": ameta["s1a_iqr_offset_ser195"],
            "min_cross_seed_cos": float(ameta["min_cross_seed_cos"]),
            "is_seed_universal": bool(ameta["is_seed_universal"]),
            "stage1b_top_concept": str(ameta["ms_top_concept"]),
            "stage1b_cw_f1": float(ameta["ms_top_cw_f1"]),
            "llm_label": hyp["llm_label"],
            "biochemical_mechanism": hyp["biochemical_mechanism"],
            "contrastive_distinction": hyp["contrastive_distinction"],
            "scope_prediction": hyp["scope_prediction"],
            "motif_or_rule": hyp["motif_or_rule"],
            "confidence": hyp["confidence"],
            "llm_val_n_windows": int(len(ho_items)),
            "llm_val_pearson_r": sim_metrics["pearson_r"],
            "llm_val_spearman_rho": sim_metrics["spearman_rho"],
            "llm_val_binary_f1": sim_metrics["binary_f1"],
            "llm_val_auroc": sim_metrics["auroc"],
            "llm_verified_heldout": llm_verified,
            "top8_discovery_roles": ",".join(pos_roles),
        }
        rows.append(row)
        print(
            f"  z[{lid:5d}] ({group:28s}) off={str(ameta['s1a_median_offset_ser195']):>6s} | "
            f"'{hyp['llm_label']}' | M3B r={sim_metrics['pearson_r']}, F1={sim_metrics['binary_f1']}, "
            f"AUROC={sim_metrics['auroc']} | verified={llm_verified} | spend=${budget.estimated_usd():.3f}",
            flush=True,
        )

    del api_key
    df_out = pd.DataFrame(rows)
    out_csv = args.summary_dir / "circuit_deep_dive_annotations.csv"
    df_out.to_csv(out_csv, index=False)

    protected_post = verify_all_gate_w_protected_artifacts()
    manifest = {
        "experiment": "pre_milestone4_task1_circuit_deep_dive",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "gemini_model_id": model_id,
        "gemini_display_name": neon_info["display_name"],
        "n_latents_evaluated": int(len(df_out)),
        "n_llm_verified_heldout": int(df_out["llm_verified_heldout"].sum()),
        "mean_heldout_pearson_r": round(float(df_out["llm_val_pearson_r"].mean()), 4),
        "mean_heldout_binary_f1": round(float(df_out["llm_val_binary_f1"].mean()), 4),
        "mean_heldout_auroc": round(float(df_out["llm_val_auroc"].mean()), 4),
        "ipr000209_resolution_audit": ipr000209_audit,
        "api_spend": budget.to_dict(),
        "secret_audit": secret_audit,
        "disjoint_audit": disjoint_audit,
        "protected_artifacts_verified": bool(protected_pre == protected_post),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "output_csv": str(out_csv),
    }
    (args.summary_dir / "task1_circuit_deep_dive_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(
        f"\nTask 1 COMPLETE in {manifest['wall_seconds']:.1f}s | "
        f"Verified={manifest['n_llm_verified_heldout']}/{manifest['n_latents_evaluated']} | "
        f"Mean M3B r={manifest['mean_heldout_pearson_r']} | Spend=${manifest['api_spend']['estimated_total_usd']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
