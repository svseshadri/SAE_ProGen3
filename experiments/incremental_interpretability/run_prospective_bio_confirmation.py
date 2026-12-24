"""Milestone 3B: Prospective Independent Biological Confirmation (Frozen Milestone 2B Latents).

Phase 1 (--acquire-only or full run, CPU-only):
  - Fetches strictly vetted reviewed UniProtKB/Swiss-Prot cohorts:
      (a) S1A proteases (IPR001314 / PF00089, length 150-600, with ft_act_site & EC)
      (b) S8 subtilisin hard negatives (IPR000209, length 150-600)
      (c) Non-S1A reviewed background (InterPro-annotated, length 150-600)
  - Runs MMseqs2 70%-ID anti-leakage (BOTH easy-search AND joint easy-cluster) against
    the complete union of s1a70_{train,val,test}, final_cohort.csv, and Stage 1 cohorts.
  - Runs MMseqs2 30%-ID S1A anti-contamination on S8 and BG negative controls.
  - Clusters surviving prospective sequences at 70% ID, length-matches BG to S1A
    (|SMD_length| < 0.10), and writes results/summaries/independent_confirmation/prospective_cohort_audit.json.

Phase 2 (full run, GPU 5):
  - Verifies GPU 5 idle + pre/post SHA-256 of all 9 protected artifacts.
  - Extracts ProGen-3 112M Layer 6 (hidden_index=6) [2:-2] residue activations for the
    verified prospective Swiss-Prot cohort.
  - Fits & freezes k=8 Trypsin vs Chymotrypsin max-pool circuits and <1% BG selective
    latents STRICTLY on the discovery cohort (s1a70_val eligible + Stage 1 cohorts).
  - Evaluates ALL frozen Milestone 2B latents (3 seeds: 42, 137, 256), frozen Trial 140,
    and 5-seed Random 32K (10% norm) strictly out-of-sample on the prospective Swiss-Prot
    cohort with ZERO feature re-selection, ZERO scaler/probe refitting, and ZERO threshold
    re-tuning, using B=1,000 paired cluster bootstraps.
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
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from analysis.fidelity.independent_confirmation import (
    kish_effective_cluster_count,
    verify_all_gate_w_protected_artifacts,
)
from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
)
from analysis.interpretability.path_b_stage3_benchmark import make_random_topk_matrix
from analysis.interpretability.prospective_bio_confirmation import (
    FROZEN_M2B_ANCHORS,
    FROZEN_TRIAL140_ANCHORS,
    PROSPECTIVE_BG_BAND_QUERIES,
    PROSPECTIVE_EC_SUBCLASS_QUERIES,
    PROSPECTIVE_S1A_QUERY,
    PROSPECTIVE_S8_QUERY,
    anti_leakage_filter_and_cluster_mmseqs,
    apply_frozen_k8_circuit,
    fetch_swissprot_vetted,
    fit_frozen_k8_circuit_on_discovery,
    length_match_background,
    load_all_prior_sequences_union,
    parse_prospective_act_site_and_ec,
    select_frozen_lt1pct_bg_latent_on_discovery,
)
from analysis.interpretability.stage2_interpretability import (
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _paired_cluster_bootstrap_binary,
    _token_cluster_weights,
    build_s1a_residue_masks,
    evaluate_residue_localization_two_pass_gpu,
)
from analysis.interpretability.trial_140_feature_discovery import verify_trial_140_checkpoint
from experiments.path_b_id_protease_sae.run_milestone2a_production_screen import (
    RANDOM_SEEDS,
    _extract_sae_max_mean_csr,
)
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import (
    _build_ec_task_masks,
    _load_stage1_cohorts_and_sources,
    verify_gpu,
)
from scripts.evaluate_reconstruction import (
    ProGen3BatchPreparer,
    ProGen3ForCausalLM,
    get_hidden_state_by_index,
)
from topk_sae.models.in_distribution_training import backbone_fingerprint, sha256_file
from topk_sae.models.screening_sae import build_screening_sae


M2B_SEEDS = (42, 137, 256)
M2B_CKPTS = {
    42: Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/milestone_268435456.pt"),
    137: Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed137/milestone_268435456.pt"),
    256: Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed256/milestone_268435456.pt"),
}
M2B_SHARED_NORM = Path(
    "results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/normalization_m2a_s1a10_fullseq_auxk.pt"
)


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<error: {exc}>"


def acquire_prospective_cohorts(
    local_dir: Path, summary_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fetch, anti-leakage filter, 70%-ID cluster, and length-match prospective UniProtKB cohorts."""
    raw_dir = local_dir / "external_swissprot_raw"
    coh_dir = local_dir / "prospective_cohorts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    coh_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== [M3B Acquisition] Fetching reviewed UniProtKB/Swiss-Prot cohorts ===", flush=True)
    s1a_raw, prov_s1a = fetch_swissprot_vetted(
        PROSPECTIVE_S1A_QUERY, max_rows=2000, raw_output_path=raw_dir / "swissprot_s1a_raw.tsv",
        exclude_s1a_xrefs=False, reviewed_only=True,
    )
    print(f"  S1A reviewed Swiss-Prot fetched: {prov_s1a['n_raw_fetched']} -> {len(s1a_raw)} clean", flush=True)

    s8_raw, prov_s8 = fetch_swissprot_vetted(
        PROSPECTIVE_S8_QUERY, max_rows=1000, raw_output_path=raw_dir / "swissprot_s8_raw.tsv",
        exclude_s1a_xrefs=True, reviewed_only=True,
    )
    print(f"  S8 reviewed Swiss-Prot fetched: {prov_s8['n_raw_fetched']} -> {len(s8_raw)} clean", flush=True)

    bg_frames, prov_bg_bands = [], {}
    for band_name, band_q in PROSPECTIVE_BG_BAND_QUERIES:
        bdf, bprov = fetch_swissprot_vetted(
            band_q, max_rows=1000, raw_output_path=raw_dir / f"swissprot_{band_name}_raw.tsv",
            exclude_s1a_xrefs=True, reviewed_only=True,
        )
        bg_frames.append(bdf)
        prov_bg_bands[band_name] = bprov
        print(f"  BG reviewed Swiss-Prot ({band_name}): {bprov['n_raw_fetched']} -> {len(bdf)} clean", flush=True)
    bg_raw = pd.concat(bg_frames, ignore_index=True).drop_duplicates("accession").drop_duplicates("sequence").reset_index(drop=True)

    # Segregated authoritative UniProtKB (IPR001314-verified) EC specificity panel
    target_ecs = {"3.4.21.4", "3.4.21.35", "3.4.21.1", "3.4.21.36"}
    ec_frames, prov_ec_sub = [], {}
    for sub_name, sub_q in PROSPECTIVE_EC_SUBCLASS_QUERIES.items():
        max_r = 1000 if ("chymotrypsin" in sub_name or "elastase" in sub_name) else 500
        edf, eprov = fetch_swissprot_vetted(
            sub_q, max_rows=max_r, raw_output_path=raw_dir / f"uniprot_{sub_name}_raw.tsv",
            exclude_s1a_xrefs=False, reviewed_only=False,
        )
        # Strict local exact-EC filter (guard against UniProtKB ec: prefix expansion)
        exact_mask = edf["ec_number"].astype(str).apply(
            lambda s: bool({t.strip() for t in s.replace(",", ";").split(";") if t.strip()} & target_ecs)
        )
        edf = edf[exact_mask].copy().reset_index(drop=True)
        eprov["n_after_exact_ec_filter"] = int(len(edf))
        ec_frames.append(edf)
        prov_ec_sub[sub_name] = eprov
        print(f"  EC UniProtKB ({sub_name}): {eprov['n_raw_fetched']} -> {len(edf)} exact-EC clean (reviewed={int(edf['reviewed'].sum())})", flush=True)
    ec_raw = pd.concat(ec_frames, ignore_index=True).drop_duplicates("accession").drop_duplicates("sequence").reset_index(drop=True)

    prior_union, prior_counts = load_all_prior_sequences_union()
    print(f"  Prior union loaded: {prior_counts['union_unique_accessions']} unique accessions across all prior splits", flush=True)

    print("=== [M3B Acquisition] Running MMseqs2 70%-ID anti-leakage + 30%-ID anti-contamination ===", flush=True)
    s1a_df, aud_s1a = anti_leakage_filter_and_cluster_mmseqs(
        s1a_raw, prior_union, cluster_prefix="prosp_s1a", screen_s1a_contam=False
    )
    s1a_df["class_label"] = 1

    ec_df, aud_ec = anti_leakage_filter_and_cluster_mmseqs(
        ec_raw, prior_union, cluster_prefix="prosp_ec", screen_s1a_contam=False
    )
    ec_df["class_label"] = 1

    s8_df, aud_s8 = anti_leakage_filter_and_cluster_mmseqs(
        s8_raw, prior_union, cluster_prefix="prosp_s8", screen_s1a_contam=True, extra_s1a_ref_df=s1a_df
    )
    s8_df["class_label"] = 0

    bg_all_df, aud_bg_all = anti_leakage_filter_and_cluster_mmseqs(
        bg_raw, prior_union, cluster_prefix="prosp_bg", screen_s1a_contam=True, extra_s1a_ref_df=s1a_df
    )
    bg_all_df["class_label"] = 0

    used = set(s1a_df["accession"].astype(str)) | set(s8_df["accession"].astype(str)) | set(ec_df["accession"].astype(str))
    bg_all_df = bg_all_df[~bg_all_df["accession"].astype(str).isin(used)].copy().reset_index(drop=True)

    bg_df, smd_len = length_match_background(s1a_df, bg_all_df, target_ratio=1.5, n_bins=12, seed=42)
    if abs(smd_len) >= 0.10:
        bg_df, smd_len = length_match_background(s1a_df, bg_all_df, target_ratio=1.0, n_bins=16, seed=42)

    parsed_s1a = parse_prospective_act_site_and_ec(s1a_df)
    parsed_ec = parse_prospective_act_site_and_ec(ec_df)

    def _task_stats(df_ref: pd.DataFrame, mask: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        sub = df_ref[mask]
        pos_clu = sub.loc[y == 1, "cluster_id"]
        neg_clu = sub.loc[y == 0, "cluster_id"]
        return {
            "n_sequences": int(len(sub)),
            "n_pos_sequences": int((y == 1).sum()),
            "n_neg_sequences": int((y == 0).sum()),
            "n_reviewed_sequences": int(sub["reviewed"].sum()) if "reviewed" in sub.columns else 0,
            "n_clusters": int(sub["cluster_id"].nunique()) if not sub.empty else 0,
            "n_pos_clusters": int(pos_clu.nunique()) if len(pos_clu) else 0,
            "n_neg_clusters": int(neg_clu.nunique()) if len(neg_clu) else 0,
            "kish_g_eff_total": round(kish_effective_cluster_count(sub["cluster_id"]), 4) if not sub.empty else 0.0,
            "kish_g_eff_pos": round(kish_effective_cluster_count(pos_clu), 4) if len(pos_clu) else 0.0,
            "kish_g_eff_neg": round(kish_effective_cluster_count(neg_clu), 4) if len(neg_clu) else 0.0,
        }

    his_mask = parsed_s1a["targets"]["act_site_his_exact"]["seq_mask"]
    ser_mask = parsed_s1a["targets"]["act_site_ser_exact"]["seq_mask"]
    sp_tc_mask, sp_tc_y = parsed_s1a["ec_tasks"]["within_s1a_ec_trypsin_vs_chymotrypsin"]
    sp_bh_mask, sp_bh_y = parsed_s1a["ec_tasks"]["within_s1a_ec_basic_vs_hydrophobic_s1"]
    ec_tc_mask, ec_tc_y = parsed_ec["ec_tasks"]["within_s1a_ec_trypsin_vs_chymotrypsin"]
    ec_bh_mask, ec_bh_y = parsed_ec["ec_tasks"]["within_s1a_ec_basic_vs_hydrophobic_s1"]

    s1a_df.to_csv(coh_dir / "prospective_s1a.csv", index=False)
    s8_df.to_csv(coh_dir / "prospective_s8.csv", index=False)
    bg_df.to_csv(coh_dir / "prospective_bg_matched.csv", index=False)
    ec_df.to_csv(coh_dir / "prospective_uniprot_ec.csv", index=False)

    audit = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prior_union_counts": prior_counts,
        "provenance": {
            "s1a_swissprot": prov_s1a,
            "s8_swissprot": prov_s8,
            "bg_swissprot_bands": prov_bg_bands,
            "ec_uniprotkb_subclasses": prov_ec_sub,
        },
        "anti_leakage_audit": {
            "s1a_swissprot": aud_s1a,
            "s8_swissprot": aud_s8,
            "bg_swissprot_pool_pre_length_match": aud_bg_all,
            "ec_uniprotkb_segregated": aud_ec,
            "bg_length_matched": {
                "n_sequences": int(len(bg_df)),
                "n_clusters_70id": int(bg_df["cluster_id"].nunique()),
                "kish_g_eff": round(kish_effective_cluster_count(bg_df["cluster_id"]), 4),
                "mean_length_s1a": round(float(s1a_df["sequence"].str.len().mean()), 2),
                "mean_length_bg": round(float(bg_df["sequence"].str.len().mean()), 2),
                "smd_length_s1a_vs_bg": round(float(smd_len), 6),
                "length_balance_ok_lt_0_10": bool(abs(smd_len) < 0.10),
            },
        },
        "s1a_annotation_support": {
            "n_s1a_sequences": int(len(s1a_df)),
            "n_s1a_clusters_70id": int(s1a_df["cluster_id"].nunique()),
            "s1a_kish_g_eff": round(kish_effective_cluster_count(s1a_df["cluster_id"]), 4),
            "n_unique_taxa": int(s1a_df["taxon_id"].nunique()),
            "verified_act_site_his_seqs": int(his_mask.sum()),
            "verified_act_site_his_clusters": int(s1a_df.loc[his_mask, "cluster_id"].nunique()),
            "verified_act_site_his_kish_g_eff": round(kish_effective_cluster_count(s1a_df.loc[his_mask, "cluster_id"]), 4),
            "verified_act_site_ser_seqs": int(ser_mask.sum()),
            "verified_act_site_ser_clusters": int(s1a_df.loc[ser_mask, "cluster_id"].nunique()),
            "verified_act_site_ser_kish_g_eff": round(kish_effective_cluster_count(s1a_df.loc[ser_mask, "cluster_id"]), 4),
            "swissprot_only_ec_trypsin_vs_chymotrypsin": _task_stats(s1a_df, sp_tc_mask, sp_tc_y),
            "swissprot_only_ec_basic_vs_hydrophobic_s1": _task_stats(s1a_df, sp_bh_mask, sp_bh_y),
            "segregated_uniprotkb_ec_trypsin_vs_chymotrypsin": _task_stats(ec_df, ec_tc_mask, ec_tc_y),
            "segregated_uniprotkb_ec_basic_vs_hydrophobic_s1": _task_stats(ec_df, ec_bh_mask, ec_bh_y),
        },
        "all_cohorts_zero_prior_70id_overlap": bool(
            aud_s1a["zero_prior_overlap_verified"]
            and aud_s8["zero_prior_overlap_verified"]
            and aud_bg_all["zero_prior_overlap_verified"]
            and aud_ec["zero_prior_overlap_verified"]
        ),
    }
    audit_path = summary_dir / "prospective_cohort_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"  Saved {audit_path}", flush=True)
    print(json.dumps(audit["s1a_annotation_support"], indent=2), flush=True)
    print(
        f"  S8 surviving: {aud_s8['n_surviving_sequences']} seqs ({aud_s8['n_surviving_clusters_70id']} clusters, G_eff={aud_s8['kish_g_eff']}); "
        f"BG matched: {len(bg_df)} seqs ({bg_df['cluster_id'].nunique()} clusters, |SMD_len|={abs(smd_len):.4f})",
        flush=True,
    )
    return s1a_df, s8_df, bg_df, ec_df, audit


@torch.inference_mode()
def extract_progen3_layer6_residues(
    all_df: pd.DataFrame,
    device: str = "cuda:0",
) -> tuple[torch.Tensor, list[tuple[int, int]], str]:
    """Extract ProGen-3 112M Layer 6 (hidden_index=6) [2:-2] residue activations in fp16."""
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
    fp = backbone_fingerprint(progen)

    chunks: list[torch.Tensor] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for i, seq in enumerate(all_df["sequence"].astype(str)):
        if i % 250 == 0:
            print(f"  [ProGen-3 L6 Extract] {i}/{len(all_df)} sequences...", flush=True)
        batch = preparer.get_batch_kwargs([seq], device=torch.device(device), reverse=False)
        out = progen(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h = get_hidden_state_by_index(out, 6)[0]  # [L+4, 384]
        res = h[2:-2].to(dtype=torch.float16).cpu()
        if res.shape[0] != len(seq):
            raise RuntimeError(f"Residue slice length mismatch: {res.shape[0]} != {len(seq)}")
        chunks.append(res)
        spans.append((offset, len(seq)))
        offset += len(seq)

    if backbone_fingerprint(progen) != fp:
        raise RuntimeError("ProGen-3 backbone fingerprint changed during extraction!")
    del progen
    torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0), spans, fp


@torch.no_grad()
def _extract_single_latent_token_activations(
    acts_f16: torch.Tensor,
    spans: list[tuple[int, int]],
    encode_fn: Any,
    latent_id: int,
    device: str,
    batch_tokens: int = 8192,
) -> np.ndarray:
    """Return 1D float32 token activation array for a single frozen latent_id across spans."""
    total = sum(L for _, L in spans)
    out = np.zeros(total, dtype=np.float32)
    pos = 0
    i = 0
    while i < len(spans):
        buf = []
        tot_b = 0
        while i < len(spans) and (tot_b == 0 or tot_b + spans[i][1] <= batch_tokens):
            st, L = spans[i]
            buf.append(acts_f16[st : st + L])
            tot_b += L
            i += 1
        xb = torch.cat(buf, dim=0).to(device=device, dtype=torch.float32)
        z = encode_fn(xb)
        out[pos : pos + tot_b] = z[:, latent_id].detach().cpu().numpy()
        pos += tot_b
    return out


def _evaluate_frozen_structural_anchor(
    tok_scores_s1a: np.ndarray,
    seq_max_s1a: np.ndarray,
    seq_max_s8: np.ndarray,
    seq_max_bg: np.ndarray,
    s1a_df: pd.DataFrame,
    parsed_s1a: dict[str, Any],
    target_offsets: tuple[int, ...],
    window_offsets: tuple[int, int],
) -> dict[str, Any]:
    """Evaluate a frozen structural pocket anchor (Val213 +14 or PGVY +31/+32) out-of-sample."""
    starts = parsed_s1a["starts"]
    lengths = parsed_s1a["lengths"]
    ser_pos = parsed_s1a["ser_pos"]

    offsets = []
    exact_hits = []
    within1_hits = []
    window_hits = []
    n_fired_with_ser = 0
    for i in range(len(s1a_df)):
        if ser_pos[i] < 0:
            continue
        st, L = int(starts[i]), int(lengths[i])
        seg = tok_scores_s1a[st : st + L]
        mx = float(seg.max())
        if mx <= 0.0:
            continue
        n_fired_with_ser += 1
        pk = int(np.argmax(seg))
        off = pk - int(ser_pos[i])
        offsets.append(off)
        exact_hits.append(off in target_offsets)
        within1_hits.append(any(abs(off - t) <= 1 for t in target_offsets))
        window_hits.append(window_offsets[0] <= off <= window_offsets[1])

    s1a_fire = float((seq_max_s1a > 0).mean())
    s8_fire = float((seq_max_s8 > 0).mean())
    bg_fire = float((seq_max_bg > 0).mean())
    return {
        "n_fired_with_ser195": int(n_fired_with_ser),
        "s1a_firing_rate": round(s1a_fire, 6),
        "s8_firing_rate": round(s8_fire, 6),
        "bg_firing_rate": round(bg_fire, 6),
        "median_peak_offset_vs_ser195": float(np.median(offsets)) if offsets else float("nan"),
        "iqr_peak_offset_vs_ser195": float(np.subtract(*np.percentile(offsets, [75, 25]))) if offsets else float("nan"),
        "exact_offset_accuracy": round(float(np.mean(exact_hits)), 6) if exact_hits else float("nan"),
        "within_1aa_offset_accuracy": round(float(np.mean(within1_hits)), 6) if within1_hits else float("nan"),
        "window_accuracy": round(float(np.mean(window_hits)), 6) if window_hits else float("nan"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--acquire-only", action="store_true")
    p.add_argument("--reuse-acquired", action="store_true")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/independent_confirmation"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/independent_confirmation"))
    p.add_argument("--stage1-local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    args = p.parse_args()

    t0 = time.perf_counter()
    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    coh_dir = args.local_out_dir / "prospective_cohorts"
    if args.reuse_acquired and (coh_dir / "prospective_s1a.csv").exists() and (coh_dir / "prospective_uniprot_ec.csv").exists():
        print("=== [M3B] Reusing verified prospective cohorts from disk ===", flush=True)
        s1a_df = pd.read_csv(coh_dir / "prospective_s1a.csv")
        s8_df = pd.read_csv(coh_dir / "prospective_s8.csv")
        bg_df = pd.read_csv(coh_dir / "prospective_bg_matched.csv")
        ec_df = pd.read_csv(coh_dir / "prospective_uniprot_ec.csv")
        cohort_audit = json.loads((args.summary_dir / "prospective_cohort_audit.json").read_text())
    else:
        s1a_df, s8_df, bg_df, ec_df, cohort_audit = acquire_prospective_cohorts(args.local_out_dir, args.summary_dir)

    if args.acquire_only:
        print("=== [M3B] --acquire-only COMPLETE ===", flush=True)
        return

    print("\n=== Milestone 3B Phase 2: GPU Verification, Activation Extraction & Frozen Out-of-Sample Evaluation ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    dev = torch.device(args.device)
    print(f"GPU: {gpu_info['torch_device_name']} (CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']})", flush=True)
    print("All 9 protected artifacts verified untouched pre-run.", flush=True)

    # Combine prospective cohorts into a single activation cache (saved locally, Git-ignored)
    prosp_all_df = pd.concat(
        [
            s1a_df.assign(cohort_role="s1a"),
            s8_df.assign(cohort_role="s8"),
            bg_df.assign(cohort_role="bg"),
            ec_df.assign(cohort_role="uniprot_ec"),
        ],
        ignore_index=True,
    )
    act_cache_path = args.local_out_dir / "prospective_swissprot_layer6_residues.pt"
    if act_cache_path.exists():
        cache_obj = torch.load(act_cache_path, map_location="cpu", weights_only=False)
        if len(cache_obj["spans"]) == len(prosp_all_df):
            print(f"  Loading cached prospective Layer 6 activations from {act_cache_path}", flush=True)
            prosp_acts_f16 = cache_obj["acts_f16"]
            prosp_spans = cache_obj["spans"]
            backbone_fp = cache_obj["backbone_fingerprint"]
        else:
            prosp_acts_f16, prosp_spans, backbone_fp = extract_progen3_layer6_residues(prosp_all_df, device=args.device)
            torch.save({"acts_f16": prosp_acts_f16, "spans": prosp_spans, "backbone_fingerprint": backbone_fp}, act_cache_path)
    else:
        prosp_acts_f16, prosp_spans, backbone_fp = extract_progen3_layer6_residues(prosp_all_df, device=args.device)
        torch.save({"acts_f16": prosp_acts_f16, "spans": prosp_spans, "backbone_fingerprint": backbone_fp}, act_cache_path)

    n_s1a = len(s1a_df)
    n_s8 = len(s8_df)
    n_bg = len(bg_df)
    n_ec = len(ec_df)
    s1a_spans = prosp_spans[:n_s1a]
    s8_spans = prosp_spans[n_s1a : n_s1a + n_s8]
    bg_spans = prosp_spans[n_s1a + n_s8 : n_s1a + n_s8 + n_bg]
    ec_offset = n_s1a + n_s8 + n_bg
    prosp_sources = [(prosp_acts_f16, st, L) for st, L in prosp_spans]

    parsed_prosp = parse_prospective_act_site_and_ec(s1a_df)
    parsed_ec_prosp = parse_prospective_act_site_and_ec(ec_df)
    s1a_clu_prosp = s1a_df["cluster_id"].astype(str).to_numpy()
    ec_clu_prosp = ec_df["cluster_id"].astype(str).to_numpy()
    tok_cw_prosp = _token_cluster_weights(parsed_prosp["tok_seq_idx"], s1a_clu_prosp, parsed_prosp["lengths"])

    # Load frozen models (Trial 140 + 3 replicated Milestone 2B seeds)
    t140_ckpt, _ = verify_trial_140_checkpoint()
    t140_sae = build_screening_sae(t140_ckpt["config"]).to(dev).eval()
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_m = t140_ckpt["input_mean"].to(device=dev, dtype=torch.float32)
    t140_s = t140_ckpt["input_std"].to(device=dev, dtype=torch.float32)

    norm_obj = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    m2b_m_cpu, m2b_s_cpu = norm_obj["input_mean"].float(), norm_obj["input_std"].float()
    m2b_m = m2b_m_cpu.to(device=dev, dtype=torch.float32)
    m2b_s = m2b_s_cpu.to(device=dev, dtype=torch.float32)

    m2b_models: dict[int, torch.nn.Module] = {}
    for s in M2B_SEEDS:
        ck = torch.load(M2B_CKPTS[s], map_location="cpu", weights_only=False)
        mod = build_screening_sae(ck["config"]).to(dev).eval()
        mod.load_state_dict(ck["model_state_dict"])
        m2b_models[s] = mod

    # -------------------------------------------------------------------------
    # STEP 1: Freeze discovery-only k=8 EC circuits & <1% BG selective latents
    # (STRICTLY on discovery cohorts — NEVER touching prospective data!)
    # -------------------------------------------------------------------------
    print("\n=== [M3B] Freezing discovery-only k=8 EC circuits, <1% BG latents & Random 32K anchors ===", flush=True)
    cm_disc, hn_disc, disc_source_map = _load_stage1_cohorts_and_sources(args.stage1_local_dir)
    s1a_disc = cm_disc[cm_disc["class_label"] == 1].copy().reset_index(drop=True)
    s1a_disc_clu = s1a_disc["cluster_id"].to_numpy()
    uniprot_disc_tsv = args.stage1_local_dir / "external_data/uniprot_s1a_active_site_ec_merops.tsv"
    res_disc = build_s1a_residue_masks(s1a_disc, uniprot_disc_tsv)
    ec_disc = _build_ec_task_masks(res_disc["ec_labels"])

    disc_uniq_accs = sorted(set(cm_disc["accession"].astype(str)) | set(hn_disc["accession"].astype(str)))
    disc_sources = [disc_source_map[a] for a in disc_uniq_accs]
    disc_acc_to_idx = {a: i for i, a in enumerate(disc_uniq_accs)}
    s1a_disc_idx = np.array([disc_acc_to_idx[str(a)] for a in s1a_disc["accession"]], dtype=np.int64)
    cm_disc_idx = np.array([disc_acc_to_idx[str(a)] for a in cm_disc["accession"]], dtype=np.int64)
    hn_disc_idx = np.array([disc_acc_to_idx[str(a)] for a in hn_disc["accession"]], dtype=np.int64)

    tc_disc_mask, tc_disc_y, _ = ec_disc["within_s1a_ec_trypsin_vs_chymotrypsin"]
    tc_disc_idx = s1a_disc_idx[tc_disc_mask]
    tc_disc_clu = s1a_disc_clu[tc_disc_mask]

    bh_disc_mask, bh_disc_y, _ = ec_disc["within_s1a_ec_basic_vs_hydrophobic_s1"]
    bh_disc_idx = s1a_disc_idx[bh_disc_mask]
    bh_disc_clu = s1a_disc_clu[bh_disc_mask]

    # Discovery raw acts for 5-seed Random 32K 1-AA modal latent identification
    s1a_disc_raw = [
        disc_source_map[str(a)][0][disc_source_map[str(a)][1] : disc_source_map[str(a)][1] + disc_source_map[str(a)][2]].numpy()
        for a in s1a_disc["accession"]
    ]
    res_disc_1aa = {**res_disc, "targets": {k: res_disc["targets"][k] for k in ("act_site_his_exact", "act_site_ser_exact")}}

    # Extract sequence-level max CSR on discovery AND prospective for Trial 140 + 3 M2B seeds
    frozen_artifacts: dict[str, Any] = {
        "m2b_anchors_from_milestone2b": FROZEN_M2B_ANCHORS,
        "trial140_anchors_from_milestone2b": FROZEN_TRIAL140_ANCHORS,
        "k8_trypsin_vs_chymotrypsin_circuits": {},
        "k8_basic_vs_hydrophobic_circuits": {},
        "lt1pct_bg_selective_latents": {},
        "random_32k_s1a10_norm_frozen_anchors": {},
    }

    t140_disc_mx, _ = _extract_sae_max_mean_csr(disc_sources, t140_sae, t140_ckpt["input_mean"].float(), t140_ckpt["input_std"].float(), device=args.device)
    t140_prosp_mx, _ = _extract_sae_max_mean_csr(prosp_sources, t140_sae, t140_ckpt["input_mean"].float(), t140_ckpt["input_std"].float(), device=args.device)

    frozen_artifacts["k8_trypsin_vs_chymotrypsin_circuits"]["trial_140_ood_benign"] = fit_frozen_k8_circuit_on_discovery(
        t140_disc_mx[tc_disc_idx], tc_disc_y, tc_disc_clu, k=8, seed=42
    )
    frozen_artifacts["k8_basic_vs_hydrophobic_circuits"]["trial_140_ood_benign"] = fit_frozen_k8_circuit_on_discovery(
        t140_disc_mx[bh_disc_idx], bh_disc_y, bh_disc_clu, k=8, seed=42
    )
    frozen_artifacts["lt1pct_bg_selective_latents"]["trial_140_ood_benign"] = {
        "curation_matched": select_frozen_lt1pct_bg_latent_on_discovery(
            t140_disc_mx[cm_disc_idx], cm_disc["class_label"].to_numpy(dtype=np.int8), cm_disc["cluster_id"].to_numpy(), max_bg_fpr=0.01
        ),
        "hard_negative_s8": select_frozen_lt1pct_bg_latent_on_discovery(
            t140_disc_mx[hn_disc_idx], hn_disc["class_label"].to_numpy(dtype=np.int8), hn_disc["cluster_id"].to_numpy(), max_bg_fpr=0.01
        ),
    }

    m2b_prosp_mx: dict[int, sp.csr_matrix] = {}
    for s in M2B_SEEDS:
        mname = f"m2a_s1a10_seed{s}"
        print(f"  Freezing discovery circuits & extracting prospective CSR for {mname}...", flush=True)
        d_mx, _ = _extract_sae_max_mean_csr(disc_sources, m2b_models[s], m2b_m_cpu, m2b_s_cpu, device=args.device)
        p_mx, _ = _extract_sae_max_mean_csr(prosp_sources, m2b_models[s], m2b_m_cpu, m2b_s_cpu, device=args.device)
        m2b_prosp_mx[s] = p_mx

        frozen_artifacts["k8_trypsin_vs_chymotrypsin_circuits"][mname] = fit_frozen_k8_circuit_on_discovery(
            d_mx[tc_disc_idx], tc_disc_y, tc_disc_clu, k=8, seed=42
        )
        frozen_artifacts["k8_basic_vs_hydrophobic_circuits"][mname] = fit_frozen_k8_circuit_on_discovery(
            d_mx[bh_disc_idx], bh_disc_y, bh_disc_clu, k=8, seed=42
        )
        frozen_artifacts["lt1pct_bg_selective_latents"][mname] = {
            "curation_matched": select_frozen_lt1pct_bg_latent_on_discovery(
                d_mx[cm_disc_idx], cm_disc["class_label"].to_numpy(dtype=np.int8), cm_disc["cluster_id"].to_numpy(), max_bg_fpr=0.01
            ),
            "hard_negative_s8": select_frozen_lt1pct_bg_latent_on_discovery(
                d_mx[hn_disc_idx], hn_disc["class_label"].to_numpy(dtype=np.int8), hn_disc["cluster_id"].to_numpy(), max_bg_fpr=0.01
            ),
        }

    # 5-seed Random 32K (10% norm): freeze discovery 1-AA anchors, k=8 circuits, and <1% BG latents
    class _RandomTopKWrapper(torch.nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.w = w
            self.d_sae = int(w.shape[1])
            self.k = 32
        def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            pre = torch.relu(x @ self.w)
            vals, idxs = torch.topk(pre, k=32, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(1, idxs, vals)
            return {"z": z}

    rand_prosp_mx: dict[int, sp.csr_matrix] = {}
    rand_wrappers: dict[int, _RandomTopKWrapper] = {}
    for rs in RANDOM_SEEDS:
        print(f"  Freezing discovery anchors & circuits for Random 32K (10% norm) seed={rs}...", flush=True)
        w = torch.from_numpy(make_random_topk_matrix(384, 32768, rs)).to(dev)
        wrap = _RandomTopKWrapper(w).to(dev).eval()
        rand_wrappers[rs] = wrap
        loc_r = evaluate_residue_localization_two_pass_gpu(
            s1a_disc_raw, s1a_disc_clu, res_disc_1aa,
            lambda xb, _wr=wrap: _wr((xb - m2b_m) / m2b_s)["z"],
            32768, False, device=args.device, n_folds=5, seed=42,
        )
        frozen_artifacts["random_32k_s1a10_norm_frozen_anchors"][str(rs)] = {
            "act_site_his_exact_1aa": int(pd.Series([d[0] for d in loc_r["act_site_his_exact"]["fold_dirs"]]).mode().iloc[0]),
            "act_site_ser_exact_1aa": int(pd.Series([d[0] for d in loc_r["act_site_ser_exact"]["fold_dirs"]]).mode().iloc[0]),
        }
        r_d_mx, _ = _extract_sae_max_mean_csr(disc_sources, wrap, m2b_m_cpu, m2b_s_cpu, device=args.device)
        r_p_mx, _ = _extract_sae_max_mean_csr(prosp_sources, wrap, m2b_m_cpu, m2b_s_cpu, device=args.device)
        rand_prosp_mx[rs] = r_p_mx
        frozen_artifacts["k8_trypsin_vs_chymotrypsin_circuits"][f"random_32k_s1a10_seed{rs}"] = fit_frozen_k8_circuit_on_discovery(
            r_d_mx[tc_disc_idx], tc_disc_y, tc_disc_clu, k=8, seed=42
        )
        frozen_artifacts["k8_basic_vs_hydrophobic_circuits"][f"random_32k_s1a10_seed{rs}"] = fit_frozen_k8_circuit_on_discovery(
            r_d_mx[bh_disc_idx], bh_disc_y, bh_disc_clu, k=8, seed=42
        )
        frozen_artifacts["lt1pct_bg_selective_latents"][f"random_32k_s1a10_seed{rs}"] = {
            "curation_matched": select_frozen_lt1pct_bg_latent_on_discovery(
                r_d_mx[cm_disc_idx], cm_disc["class_label"].to_numpy(dtype=np.int8), cm_disc["cluster_id"].to_numpy(), max_bg_fpr=0.01
            ),
            "hard_negative_s8": select_frozen_lt1pct_bg_latent_on_discovery(
                r_d_mx[hn_disc_idx], hn_disc["class_label"].to_numpy(dtype=np.int8), hn_disc["cluster_id"].to_numpy(), max_bg_fpr=0.01
            ),
        }

    # -------------------------------------------------------------------------
    # STEP 2: Strictly Out-of-Sample Evaluation on Prospective Swiss-Prot Cohort
    # -------------------------------------------------------------------------
    print("\n=== [M3B] Evaluating FROZEN Milestone 2B latents & circuits on Prospective Swiss-Prot Cohort ===", flush=True)
    rows: list[dict[str, Any]] = []

    # --- Benchmark 1: Tier-1 1-AA Catalytic His & Ser Localization (Frozen Latents) ---
    def _eval_1aa_frozen(tok_scores: np.ndarray, ref_tok_scores: np.ndarray, tkey: str) -> dict[str, Any]:
        seq_mask = parsed_prosp["targets"][tkey]["seq_mask"]
        eval_tok_mask = seq_mask[parsed_prosp["tok_seq_idx"]]
        ev_idx = np.flatnonzero(eval_tok_mask)
        y_ev = parsed_prosp["targets"][tkey]["y_tok"][ev_idx]
        sc_ev = tok_scores[ev_idx]
        ref_ev = ref_tok_scores[ev_idx]
        tok_seq_ev = parsed_prosp["tok_seq_idx"][ev_idx]
        tok_cw_ev = tok_cw_prosp[ev_idx]
        _, tok_clu_inv = np.unique(s1a_clu_prosp[tok_seq_ev], return_inverse=True)
        n_clu_t = int(len(np.unique(s1a_clu_prosp[seq_mask])))
        bm = _fast_binned_cluster_bootstrap_auprc(y_ev, sc_ev, ref_ev, tok_clu_inv, n_clu_t, tok_cw_ev, n_boot=args.n_boot, seed=42)
        nat = _binary_metrics_weighted(y_ev, (sc_ev > 0).astype(np.int8), tok_cw_ev)

        # Exact peak-AA accuracy among sequences with annotated catalytic residue
        pos_arr = parsed_prosp["his_pos"] if "his" in tkey else parsed_prosp["ser_pos"]
        exact_pk, firing_seqs = [], 0
        for si in np.flatnonzero(seq_mask):
            st, L = int(parsed_prosp["starts"][si]), int(parsed_prosp["lengths"][si])
            seg = tok_scores[st : st + L]
            if float(seg.max()) > 0.0:
                firing_seqs += 1
                exact_pk.append(int(np.argmax(seg)) == int(pos_arr[si]))
            else:
                exact_pk.append(False)
        return {
            "n_sequences": int(seq_mask.sum()),
            "n_clusters": int(n_clu_t),
            "kish_g_eff": round(kish_effective_cluster_count(s1a_clu_prosp[seq_mask]), 4),
            "primary_value": float(bm["cw_oof_auprc"]),
            "ci_low": float(bm["cw_oof_auprc_ci_low"]),
            "ci_high": float(bm["cw_oof_auprc_ci_high"]),
            "secondary_sw_value": float(bm["tok_oof_auprc"]),
            "natural_zero_cw_f1": round(float(nat["f1"]), 6),
            "exact_peak_aa_acc": round(float(np.mean(exact_pk)), 6),
            "exact_peak_aa_acc_given_firing": round(float(sum(exact_pk) / max(firing_seqs, 1)), 6),
            "delta_vs_trial140": float(bm["cw_delta_auprc_vs_ref"]),
            "delta_ci_low": float(bm["cw_delta_auprc_ci_low"]),
            "delta_ci_high": float(bm["cw_delta_auprc_ci_high"]),
            "noskill_baseline": round(float(np.average(y_ev, weights=tok_cw_ev)), 6),
        }

    t140_fn = lambda xb: t140_sae((xb - t140_m) / t140_s)["z"]
    t140_1aa_tok: dict[str, np.ndarray] = {}
    for tkey, akey in [("act_site_his_exact", "act_site_his_exact_1aa"), ("act_site_ser_exact", "act_site_ser_exact_1aa")]:
        lid = FROZEN_TRIAL140_ANCHORS[akey]
        tok_s = _extract_single_latent_token_activations(prosp_acts_f16, s1a_spans, t140_fn, lid, args.device)
        t140_1aa_tok[tkey] = tok_s
        res_t = _eval_1aa_frozen(tok_s, tok_s, tkey)
        rows.append({
            "model": "trial_140_ood_benign", "benchmark": "tier1_catalytic_1aa_frozen", "task": tkey,
            "frozen_latent_or_circuit": f"z[{lid}]", "metric_name": "cw_auprc", **res_t, "extra_info": "frozen_from_m2b",
        })

    # 3 M2B seeds: Tier-1 1-AA His/Ser + Tier-1/2 Val213 (+14) & PGVY (+31/+32)
    for s in M2B_SEEDS:
        mname = f"m2a_s1a10_seed{s}"
        sae_fn = lambda xb, _m=m2b_models[s]: _m((xb - m2b_m) / m2b_s)["z"]
        for tkey, akey in [("act_site_his_exact", "act_site_his_exact_1aa"), ("act_site_ser_exact", "act_site_ser_exact_1aa")]:
            lid = FROZEN_M2B_ANCHORS[akey][s]
            tok_s = _extract_single_latent_token_activations(prosp_acts_f16, s1a_spans, sae_fn, lid, args.device)
            res_s = _eval_1aa_frozen(tok_s, t140_1aa_tok[tkey], tkey)
            rows.append({
                "model": mname, "benchmark": "tier1_catalytic_1aa_frozen", "task": tkey,
                "frozen_latent_or_circuit": f"z[{lid}]", "metric_name": "cw_auprc", **res_s, "extra_info": "frozen_from_m2b",
            })

        # Structural S1-pocket anchors: Val213 (+14) and PGVY (+31/+32)
        for akey, target_offs, win_offs in [
            ("s1_pocket_val213_entry_p14", (14,), (13, 15)),
            ("s1_pocket_wall_pgvy_p31", (31, 32), (16, 34)),
        ]:
            lid = FROZEN_M2B_ANCHORS[akey][s]
            tok_s = _extract_single_latent_token_activations(prosp_acts_f16, s1a_spans, sae_fn, lid, args.device)
            mx_all = m2b_prosp_mx[s][:, lid].toarray().reshape(-1)
            st_a = _evaluate_frozen_structural_anchor(
                tok_s, mx_all[:n_s1a], mx_all[n_s1a : n_s1a + n_s8], mx_all[n_s1a + n_s8 : n_s1a + n_s8 + n_bg],
                s1a_df, parsed_prosp, target_offs, win_offs,
            )
            rows.append({
                "model": mname,
                "benchmark": "tier1_2_s1_pocket_structural_anchor_frozen",
                "task": akey,
                "frozen_latent_or_circuit": f"z[{lid}]",
                "metric_name": "exact_offset_accuracy",
                "n_sequences": int(st_a["n_fired_with_ser195"]),
                "n_clusters": int(s1a_df.loc[parsed_prosp["ser_pos"] >= 0, "cluster_id"].nunique()),
                "kish_g_eff": round(kish_effective_cluster_count(s1a_clu_prosp[parsed_prosp["ser_pos"] >= 0]), 4),
                "primary_value": st_a["exact_offset_accuracy"],
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "secondary_sw_value": st_a["within_1aa_offset_accuracy"],
                "natural_zero_cw_f1": st_a["window_accuracy"],
                "exact_peak_aa_acc": st_a["exact_offset_accuracy"],
                "exact_peak_aa_acc_given_firing": st_a["exact_offset_accuracy"],
                "delta_vs_trial140": float("nan"),
                "delta_ci_low": float("nan"),
                "delta_ci_high": float("nan"),
                "noskill_baseline": float("nan"),
                "extra_info": (
                    f"med_off={st_a['median_peak_offset_vs_ser195']};iqr={st_a['iqr_peak_offset_vs_ser195']};"
                    f"s1a_fire={st_a['s1a_firing_rate']:.4f};s8_fire={st_a['s8_firing_rate']:.4f};bg_fire={st_a['bg_firing_rate']:.4f}"
                ),
            })

    # 5-seed Random 32K (10% norm) frozen 1-AA anchors
    for tkey, akey in [("act_site_his_exact", "act_site_his_exact_1aa"), ("act_site_ser_exact", "act_site_ser_exact_1aa")]:
        r_res_list = []
        for rs in RANDOM_SEEDS:
            lid = frozen_artifacts["random_32k_s1a10_norm_frozen_anchors"][str(rs)][akey]
            r_fn = lambda xb, _wr=rand_wrappers[rs]: _wr((xb - m2b_m) / m2b_s)["z"]
            tok_r = _extract_single_latent_token_activations(prosp_acts_f16, s1a_spans, r_fn, lid, args.device)
            r_res_list.append(_eval_1aa_frozen(tok_r, t140_1aa_tok[tkey], tkey))
        med = sorted(r_res_list, key=lambda d: d["primary_value"])[len(r_res_list) // 2]
        rows.append({
            "model": "random_32k_s1a10_norm_5seed",
            "benchmark": "tier1_catalytic_1aa_frozen",
            "task": tkey,
            "frozen_latent_or_circuit": "5seed_frozen_discovery_anchors",
            "metric_name": "cw_auprc",
            "n_sequences": med["n_sequences"],
            "n_clusters": med["n_clusters"],
            "kish_g_eff": med["kish_g_eff"],
            "primary_value": round(float(np.mean([d["primary_value"] for d in r_res_list])), 6),
            "ci_low": med["ci_low"],
            "ci_high": med["ci_high"],
            "secondary_sw_value": round(float(np.mean([d["secondary_sw_value"] for d in r_res_list])), 6),
            "natural_zero_cw_f1": round(float(np.mean([d["natural_zero_cw_f1"] for d in r_res_list])), 6),
            "exact_peak_aa_acc": round(float(np.mean([d["exact_peak_aa_acc"] for d in r_res_list])), 6),
            "exact_peak_aa_acc_given_firing": round(float(np.mean([d["exact_peak_aa_acc_given_firing"] for d in r_res_list])), 6),
            "delta_vs_trial140": round(float(np.mean([d["delta_vs_trial140"] for d in r_res_list])), 6),
            "delta_ci_low": med["delta_ci_low"],
            "delta_ci_high": med["delta_ci_high"],
            "noskill_baseline": med["noskill_baseline"],
            "extra_info": f"seed_sd={float(np.std([d['primary_value'] for d in r_res_list], ddof=1)):.4f}",
        })

    # --- Benchmark 2: Frozen k=8 EC S1-Pocket Circuits (ZERO re-selection/re-fitting!) ---
    # Evaluated on segregated prospective UniProtKB (IPR001314-verified) EC cohort (0% 70%-ID overlap)
    for ec_task_name, circ_key in [
        ("within_s1a_ec_trypsin_vs_chymotrypsin", "k8_trypsin_vs_chymotrypsin_circuits"),
        ("within_s1a_ec_basic_vs_hydrophobic_s1", "k8_basic_vs_hydrophobic_circuits"),
    ]:
        ec_mask, ec_y = parsed_ec_prosp["ec_tasks"][ec_task_name]
        n_pos = int((ec_y == 1).sum())
        n_neg = int((ec_y == 0).sum())
        if n_pos < 2 or n_neg < 2:
            print(f"  [WARN] Skipping {ec_task_name}: insufficient prospective EC support (pos={n_pos}, neg={n_neg})", flush=True)
            continue
        ec_local_idx = np.flatnonzero(ec_mask)
        ec_idx = ec_offset + ec_local_idx
        ec_clu = ec_clu_prosp[ec_local_idx]
        g_eff = round(kish_effective_cluster_count(ec_clu), 4)
        cw_ec = _sequence_and_cluster_weights(ec_clu)
        noskill_auprc = round(float(np.average(ec_y, weights=cw_ec)), 6)

        t140_sc = apply_frozen_k8_circuit(t140_prosp_mx[ec_idx], frozen_artifacts[circ_key]["trial_140_ood_benign"])
        t140_bm = _paired_cluster_bootstrap_weighted(ec_y, t140_sc, t140_sc, ec_clu, n_boot=args.n_boot, seed=42)
        rows.append({
            "model": "trial_140_ood_benign", "benchmark": "frozen_k8_s1_pocket_circuit", "task": ec_task_name,
            "frozen_latent_or_circuit": str(frozen_artifacts[circ_key]["trial_140_ood_benign"]["selected_latents"]),
            "metric_name": "cw_auroc",
            "n_sequences": int(len(ec_y)), "n_clusters": int(len(np.unique(ec_clu))), "kish_g_eff": g_eff,
            "primary_value": round(float(t140_bm["cw_oof_auroc"]), 6),
            "ci_low": round(float(t140_bm["cw_oof_auroc_ci_low"]), 6),
            "ci_high": round(float(t140_bm["cw_oof_auroc_ci_high"]), 6),
            "secondary_sw_value": round(float(t140_bm["seq_oof_auroc"]), 6),
            "natural_zero_cw_f1": round(float(t140_bm["cw_oof_auprc"]), 6),
            "exact_peak_aa_acc": float("nan"), "exact_peak_aa_acc_given_firing": float("nan"),
            "delta_vs_trial140": 0.0, "delta_ci_low": 0.0, "delta_ci_high": 0.0,
            "noskill_baseline": noskill_auprc,
            "extra_info": f"n_pos={n_pos};n_neg={n_neg};cw_auprc={t140_bm['cw_oof_auprc']:.4f};C={frozen_artifacts[circ_key]['trial_140_ood_benign']['selected_C']}",
        })

        for s in M2B_SEEDS:
            mname = f"m2a_s1a10_seed{s}"
            fc = frozen_artifacts[circ_key][mname]
            sc = apply_frozen_k8_circuit(m2b_prosp_mx[s][ec_idx], fc)
            bm = _paired_cluster_bootstrap_weighted(ec_y, sc, t140_sc, ec_clu, n_boot=args.n_boot, seed=42)
            rows.append({
                "model": mname, "benchmark": "frozen_k8_s1_pocket_circuit", "task": ec_task_name,
                "frozen_latent_or_circuit": str(fc["selected_latents"]),
                "metric_name": "cw_auroc",
                "n_sequences": int(len(ec_y)), "n_clusters": int(len(np.unique(ec_clu))), "kish_g_eff": g_eff,
                "primary_value": round(float(bm["cw_oof_auroc"]), 6),
                "ci_low": round(float(bm["cw_oof_auroc_ci_low"]), 6),
                "ci_high": round(float(bm["cw_oof_auroc_ci_high"]), 6),
                "secondary_sw_value": round(float(bm["seq_oof_auroc"]), 6),
                "natural_zero_cw_f1": round(float(bm["cw_oof_auprc"]), 6),
                "exact_peak_aa_acc": float("nan"), "exact_peak_aa_acc_given_firing": float("nan"),
                "delta_vs_trial140": round(float(bm["cw_delta_auroc_vs_ref"]), 6),
                "delta_ci_low": round(float(bm["cw_delta_auroc_ci_low"]), 6),
                "delta_ci_high": round(float(bm["cw_delta_auroc_ci_high"]), 6),
                "noskill_baseline": noskill_auprc,
                "extra_info": f"n_pos={n_pos};n_neg={n_neg};cw_auprc={bm['cw_oof_auprc']:.4f};C={fc['selected_C']};disc_cv={fc['discovery_inner_cv_cw_auroc']}",
            })

        r_bms = []
        for rs in RANDOM_SEEDS:
            fc = frozen_artifacts[circ_key][f"random_32k_s1a10_seed{rs}"]
            sc = apply_frozen_k8_circuit(rand_prosp_mx[rs][ec_idx], fc)
            r_bms.append(_paired_cluster_bootstrap_weighted(ec_y, sc, t140_sc, ec_clu, n_boot=args.n_boot, seed=42))
        med = sorted(r_bms, key=lambda d: d["cw_oof_auroc"])[len(r_bms) // 2]
        rows.append({
            "model": "random_32k_s1a10_norm_5seed", "benchmark": "frozen_k8_s1_pocket_circuit", "task": ec_task_name,
            "frozen_latent_or_circuit": "5seed_frozen_k8_circuits",
            "metric_name": "cw_auroc",
            "n_sequences": int(len(ec_y)), "n_clusters": int(len(np.unique(ec_clu))), "kish_g_eff": g_eff,
            "primary_value": round(float(np.mean([d["cw_oof_auroc"] for d in r_bms])), 6),
            "ci_low": round(float(med["cw_oof_auroc_ci_low"]), 6),
            "ci_high": round(float(med["cw_oof_auroc_ci_high"]), 6),
            "secondary_sw_value": round(float(np.mean([d["seq_oof_auroc"] for d in r_bms])), 6),
            "natural_zero_cw_f1": round(float(np.mean([d["cw_oof_auprc"] for d in r_bms])), 6),
            "exact_peak_aa_acc": float("nan"), "exact_peak_aa_acc_given_firing": float("nan"),
            "delta_vs_trial140": round(float(np.mean([d["cw_delta_auroc_vs_ref"] for d in r_bms])), 6),
            "delta_ci_low": round(float(med["cw_delta_auroc_ci_low"]), 6),
            "delta_ci_high": round(float(med["cw_delta_auroc_ci_high"]), 6),
            "noskill_baseline": noskill_auprc,
            "extra_info": f"seed_sd={float(np.std([d['cw_oof_auroc'] for d in r_bms], ddof=1)):.4f}",
        })

    # --- Benchmark 3: Frozen <1% BG Natural (z > 0) Sparse Specificity ---
    prosp_spec_tasks = [
        ("prospective_s1a_vs_reviewed_bg", "curation_matched", np.r_[np.arange(n_s1a), np.arange(n_s1a + n_s8, n_s1a + n_s8 + n_bg)], np.r_[np.ones(n_s1a, dtype=np.int8), np.zeros(n_bg, dtype=np.int8)], np.r_[s1a_clu_prosp, bg_df["cluster_id"].astype(str).to_numpy()]),
        ("prospective_s1a_vs_s8_subtilisin", "hard_negative_s8", np.r_[np.arange(n_s1a), np.arange(n_s1a, n_s1a + n_s8)], np.r_[np.ones(n_s1a, dtype=np.int8), np.zeros(n_s8, dtype=np.int8)], np.r_[s1a_clu_prosp, s8_df["cluster_id"].astype(str).to_numpy()]),
    ]
    for task_name, disc_key, idx_t, y_t, clu_t in prosp_spec_tasks:
        g_eff = round(kish_effective_cluster_count(clu_t), 4)
        lid_t140 = frozen_artifacts["lt1pct_bg_selective_latents"]["trial_140_ood_benign"][disc_key]["frozen_latent_id"]
        pred_t140 = (t140_prosp_mx[idx_t, lid_t140].toarray().reshape(-1) > 0).astype(np.int8)
        bm_t140 = _paired_cluster_bootstrap_binary(y_t, pred_t140, pred_t140, clu_t, n_boot=args.n_boot, seed=42)
        rows.append({
            "model": "trial_140_ood_benign", "benchmark": "frozen_lt1pct_bg_sparse_specificity", "task": task_name,
            "frozen_latent_or_circuit": f"z[{lid_t140}]", "metric_name": "natural_zero_cw_f1",
            "n_sequences": int(len(y_t)), "n_clusters": int(len(np.unique(clu_t))), "kish_g_eff": g_eff,
            "primary_value": round(float(bm_t140["cw_f1"]), 6),
            "ci_low": round(float(bm_t140["cw_f1_ci_low"]), 6),
            "ci_high": round(float(bm_t140["cw_f1_ci_high"]), 6),
            "secondary_sw_value": round(float(bm_t140["seq_f1"]), 6),
            "natural_zero_cw_f1": round(float(bm_t140["cw_f1"]), 6),
            "exact_peak_aa_acc": float("nan"), "exact_peak_aa_acc_given_firing": float("nan"),
            "delta_vs_trial140": 0.0, "delta_ci_low": 0.0, "delta_ci_high": 0.0, "noskill_baseline": float("nan"),
            "extra_info": f"bg_fpr={bm_t140['cw_actual_bg_fpr']:.4f};s1a_tpr={bm_t140['cw_recall']:.4f}",
        })

        for s in M2B_SEEDS:
            mname = f"m2a_s1a10_seed{s}"
            lid = frozen_artifacts["lt1pct_bg_selective_latents"][mname][disc_key]["frozen_latent_id"]
            pred_s = (m2b_prosp_mx[s][idx_t, lid].toarray().reshape(-1) > 0).astype(np.int8)
            bm_s = _paired_cluster_bootstrap_binary(y_t, pred_s, pred_t140, clu_t, n_boot=args.n_boot, seed=42)
            rows.append({
                "model": mname, "benchmark": "frozen_lt1pct_bg_sparse_specificity", "task": task_name,
                "frozen_latent_or_circuit": f"z[{lid}]", "metric_name": "natural_zero_cw_f1",
                "n_sequences": int(len(y_t)), "n_clusters": int(len(np.unique(clu_t))), "kish_g_eff": g_eff,
                "primary_value": round(float(bm_s["cw_f1"]), 6),
                "ci_low": round(float(bm_s["cw_f1_ci_low"]), 6),
                "ci_high": round(float(bm_s["cw_f1_ci_high"]), 6),
                "secondary_sw_value": round(float(bm_s["seq_f1"]), 6),
                "natural_zero_cw_f1": round(float(bm_s["cw_f1"]), 6),
                "exact_peak_aa_acc": float("nan"), "exact_peak_aa_acc_given_firing": float("nan"),
                "delta_vs_trial140": round(float(bm_s["cw_delta_f1_vs_ref"]), 6),
                "delta_ci_low": round(float(bm_s["cw_delta_f1_ci_low"]), 6),
                "delta_ci_high": round(float(bm_s["cw_delta_f1_ci_high"]), 6),
                "noskill_baseline": float("nan"),
                "extra_info": f"bg_fpr={bm_s['cw_actual_bg_fpr']:.4f};s1a_tpr={bm_s['cw_recall']:.4f}",
            })

        r_bms = []
        for rs in RANDOM_SEEDS:
            lid = frozen_artifacts["lt1pct_bg_selective_latents"][f"random_32k_s1a10_seed{rs}"][disc_key]["frozen_latent_id"]
            pred_r = (rand_prosp_mx[rs][idx_t, lid].toarray().reshape(-1) > 0).astype(np.int8)
            r_bms.append(_paired_cluster_bootstrap_binary(y_t, pred_r, pred_t140, clu_t, n_boot=args.n_boot, seed=42))
        med = sorted(r_bms, key=lambda d: d["cw_f1"])[len(r_bms) // 2]
        rows.append({
            "model": "random_32k_s1a10_norm_5seed", "benchmark": "frozen_lt1pct_bg_sparse_specificity", "task": task_name,
            "frozen_latent_or_circuit": "5seed_frozen_lt1pct_latents", "metric_name": "natural_zero_cw_f1",
            "n_sequences": int(len(y_t)), "n_clusters": int(len(np.unique(clu_t))), "kish_g_eff": g_eff,
            "primary_value": round(float(np.mean([d["cw_f1"] for d in r_bms])), 6),
            "ci_low": round(float(med["cw_f1_ci_low"]), 6),
            "ci_high": round(float(med["cw_f1_ci_high"]), 6),
            "secondary_sw_value": round(float(np.mean([d["seq_f1"] for d in r_bms])), 6),
            "natural_zero_cw_f1": round(float(np.mean([d["cw_f1"] for d in r_bms])), 6),
            "exact_peak_aa_acc": float("nan"), "exact_peak_aa_acc_given_firing": float("nan"),
            "delta_vs_trial140": round(float(np.mean([d["cw_delta_f1_vs_ref"] for d in r_bms])), 6),
            "delta_ci_low": round(float(med["cw_delta_f1_ci_low"]), 6),
            "delta_ci_high": round(float(med["cw_delta_f1_ci_high"]), 6),
            "noskill_baseline": float("nan"),
            "extra_info": f"seed_sd={float(np.std([d['cw_f1'] for d in r_bms], ddof=1)):.4f};med_bg_fpr={med['cw_actual_bg_fpr']:.4f}",
        })

    # Append 3-seed mean & SD rows per (benchmark, task)
    res_df = pd.DataFrame(rows)
    agg_rows: list[dict[str, Any]] = []
    seed_names = [f"m2a_s1a10_seed{s}" for s in M2B_SEEDS]
    for (bm_name, task_name), grp in res_df.groupby(["benchmark", "task"], sort=False):
        sub3 = grp[grp["model"].isin(seed_names)]
        if len(sub3) != 3:
            continue
        for tag, fn in [("m2a_s1a10_3seed_mean", np.nanmean), ("m2a_s1a10_3seed_sd", lambda x: np.nanstd(x, ddof=1))]:
            r: dict[str, Any] = {
                "model": tag,
                "benchmark": bm_name,
                "task": task_name,
                "frozen_latent_or_circuit": "seeds=[42,137,256]",
                "metric_name": str(sub3["metric_name"].iloc[0]),
                "n_sequences": int(sub3["n_sequences"].iloc[0]),
                "n_clusters": int(sub3["n_clusters"].iloc[0]),
                "kish_g_eff": float(sub3["kish_g_eff"].iloc[0]),
            }
            for col in ["primary_value", "secondary_sw_value", "natural_zero_cw_f1", "exact_peak_aa_acc", "exact_peak_aa_acc_given_firing", "delta_vs_trial140"]:
                vals = sub3[col].to_numpy(dtype=np.float64)
                r[col] = round(float(fn(vals)), 6) if np.isfinite(vals).all() else float("nan")
            agg_rows.append(r)

    full_df = pd.concat([res_df, pd.DataFrame(agg_rows)], ignore_index=True)
    out_csv = args.summary_dir / "prospective_bio_confirmation.csv"
    full_df.to_csv(out_csv, index=False)

    protected_post = verify_all_gate_w_protected_artifacts()
    wall_s = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    manifest = {
        "experiment": "milestone3b_prospective_independent_biological_confirmation",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "zero_feature_reselection_on_prospective_confirmed": True,
        "zero_scaler_or_probe_refitting_on_prospective_confirmed": True,
        "backbone_fingerprint": backbone_fp,
        "prospective_cohort_audit_path": str(args.summary_dir / "prospective_cohort_audit.json"),
        "prospective_cohort_audit_sha256": sha256_file(args.summary_dir / "prospective_cohort_audit.json"),
        "all_cohorts_zero_prior_70id_overlap": cohort_audit["all_cohorts_zero_prior_70id_overlap"],
        "frozen_discovery_artifacts": frozen_artifacts,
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
            "prospective_bio_confirmation_csv": str(out_csv),
            "prospective_cohort_audit_json": str(args.summary_dir / "prospective_cohort_audit.json"),
            "local_activation_cache": str(act_cache_path),
        },
    }
    manifest_path = args.summary_dir / "experiment_manifest_bio_confirmation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print("\n=== Milestone 3B Prospective Biological Confirmation Summary ===", flush=True)
    show_cols = ["model", "benchmark", "task", "metric_name", "n_clusters", "kish_g_eff", "primary_value", "natural_zero_cw_f1", "delta_vs_trial140"]
    print(full_df[show_cols].to_string(index=False), flush=True)
    print(f"=== Milestone 3B COMPLETE in {wall_s:.2f}s (peak RSS {peak_rss_mb:.1f} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
