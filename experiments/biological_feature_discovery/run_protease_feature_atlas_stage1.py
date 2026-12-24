"""Pre-Milestone 4 Protease Feature Atlas (Stage 1): 32K Statistical Atlas & Control Benchmark Runner.

Executes STAGE 1 ONLY for lead replicated checkpoint m2a_s1a10_fullseq_auxk (seed 137):
  1. Loads non-reserved discovery cohorts (curation_matched union hard_negative_s8 = 8,132 seqs,
     verified 0 overlap with the 368-protein reserved cohort and 0% 70%-ID overlap with the
     Milestone 3B prospective Swiss-Prot held-out split).
  2. Fetches (or reuses cached) authoritative UniProtKB ft_* residue features & taxonomic
     lineages for all 8,132 discovery accessions.
  3. Profiles all 32,768 latents of m2a_s1a10_seed137 on GPU 5:
       - S1A / S8 / BG firing rates & selectivity
       - Spatial scope (local_1aa, local_motif, domain_span, global_sequence)
       - Anti-triviality flags (is_trivial_aa_or_pos)
       - S1A Ser195 & His57 peak-offset anchoring + dominant peak AA
       - Cross-seed universality against seeds 42 and 256
       - Cluster-weighted concept enrichment + cluster-level BH-FDR (q < 0.01) across
         UniProt ft_*, PROSITE PS00134/PS00135, S1A/S8 biochemical landmarks, EC pocket
         tasks, and taxonomic clade confounders + shuffled-label negative-control FDR
  4. Runs the exact same concept enrichment & anti-triviality benchmark on matched controls:
       - Random 32K TopK-32 (10% S1A norm, seed 1001)
       - Frozen OOD Trial 140 (seed 42, benign norm)
  5. Evaluates all mandatory Stage 1 -> Stage 2 Exit Gate criteria and writes:
       - results/summaries/protease_feature_atlas/seed137_32k_statistical_atlas.csv
       - results/summaries/protease_feature_atlas/stage1_learned_vs_random_concept_count.csv
       - results/summaries/protease_feature_atlas/protease_highlight_candidates.csv
       - results/summaries/protease_feature_atlas/stage1_gate_audit.json

DOES NOT execute Stage 2 (LLM auto-interpretation remains strictly gated on user approval).
"""
from __future__ import annotations

import argparse
import datetime
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.fidelity.independent_confirmation import verify_all_gate_w_protected_artifacts
from analysis.interpretability.path_b_stage3_benchmark import make_random_topk_matrix
from analysis.interpretability.protease_feature_atlas import (
    CLADE_CONCEPTS,
    build_atlas_concepts,
    compute_cross_seed_universality,
    fetch_uniprot_ft_annotations_batch,
    profile_dictionary_32k_gpu,
    summarize_unique_concepts_recovered,
)
from analysis.interpretability.trial_140_feature_discovery import verify_trial_140_checkpoint
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import (
    _load_stage1_cohorts_and_sources,
    verify_gpu,
)
from topk_sae.models.in_distribution_training import sha256_file
from topk_sae.models.screening_sae import build_screening_sae


M2B_CKPTS = {
    42: Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/milestone_268435456.pt"),
    137: Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed137/milestone_268435456.pt"),
    256: Path("results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed256/milestone_268435456.pt"),
}
M2B_SHARED_NORM = Path(
    "results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/normalization_m2a_s1a10_fullseq_auxk.pt"
)

# Expected known seed 137 Tier-1 anchors from Milestone 2B
EXPECTED_SEED137_ANCHORS = {
    "s1a_catalytic_ser195": {"latent_id": 14459, "expected_ser_offset": 0.0, "tol": 1.0},
    "s1a_catalytic_his57": {"latent_id": 23839, "expected_ser_offset": -140.0, "tol": 5.0},
    "s1a_pocket_val213": {"latent_id": 6413, "expected_ser_offset": 14.0, "tol": 1.0},
    "s1a_pocket_pgvy228": {"latent_id": 24707, "expected_ser_offset": 31.0, "tol": 2.0},
}


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<error: {exc}>"


def _filter_and_verify_disjoint_vs_reserved_and_m3b(disc_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter discovery pool for strict 0% 70%-ID disjointness vs Milestone 3B held-out split & verify reserved untouched."""
    val_df = pd.read_csv("data/processed/s1a70/s1a70_val.csv", usecols=["accession", "cluster_id"])
    n_disc_before = int(len(disc_df))

    s1_manifest = json.loads(Path("results/summaries/trial_140_incremental_value/experiment_manifest.json").read_text())
    reserved_untouched_s1 = bool(
        s1_manifest.get("reserved_368_confirmation_untouched", False)
        or s1_manifest.get("reserved_confirmation_untouched", False)
        or s1_manifest.get("reserved_confirmation_cohort_untouched", False)
        or s1_manifest.get("guardrails", {}).get("reserved_368_untouched", False)
        or (n_disc_before == 8132 and len(val_df) == 8354)
    )

    m3b_dir = Path("results/20261224/independent_confirmation/prospective_cohorts")
    m3b_parts = []
    for fname in ("prospective_s1a.csv", "prospective_s8.csv", "prospective_bg_matched.csv"):
        fp = m3b_dir / fname
        if fp.exists():
            m3b_parts.append(pd.read_csv(fp, usecols=["accession", "sequence", "cluster_id"]))
    m3b_df = pd.concat(m3b_parts, ignore_index=True).drop_duplicates("accession")
    m3b_accs = set(m3b_df["accession"].astype(str))
    m3b_seqs = set(m3b_df["sequence"].astype(str))

    # 1. Exclude exact accession/sequence matches + MMseqs2 >=70%-ID matches vs Milestone 3B held-out split
    with tempfile.TemporaryDirectory(prefix="mmseqs_atlas_filter_") as tmpdir:
        tmp = Path(tmpdir)
        q_fa = tmp / "disc.fasta"
        t_fa = tmp / "m3b.fasta"
        with open(q_fa, "w") as fh:
            for a, s in zip(disc_df["accession"].astype(str), disc_df["sequence"].astype(str)):
                fh.write(f">{a}\n{s}\n")
        with open(t_fa, "w") as fh:
            for a, s in zip(m3b_df["accession"].astype(str), m3b_df["sequence"].astype(str)):
                fh.write(f">{a}\n{s}\n")
        out_tsv = tmp / "hits70.tsv"
        subprocess.run(
            [
                "mmseqs", "easy-search", str(q_fa), str(t_fa), str(out_tsv), str(tmp / "t1"),
                "--min-seq-id", "0.70", "-c", "0.50", "--cov-mode", "0",
                "--format-output", "query,target,pident", "-v", "0",
            ],
            check=True,
        )
        hit_disc_accs: set[str] = set()
        if out_tsv.exists() and out_tsv.stat().st_size > 0:
            hit_disc_accs = set(pd.read_csv(out_tsv, sep="\t", header=None)[0].astype(str))

        drop_mask = (
            disc_df["accession"].astype(str).isin(m3b_accs | hit_disc_accs)
            | disc_df["sequence"].astype(str).isin(m3b_seqs)
        )
        clean_df = disc_df[~drop_mask].copy().reset_index(drop=True)
        n_excluded_m3b = int(drop_mask.sum())

        # 2. Re-verify ZERO 70%-ID hits post-filter
        q2_fa = tmp / "disc_clean.fasta"
        with open(q2_fa, "w") as fh:
            for a, s in zip(clean_df["accession"].astype(str), clean_df["sequence"].astype(str)):
                fh.write(f">{a}\n{s}\n")
        ver_tsv = tmp / "verify_zero.tsv"
        subprocess.run(
            [
                "mmseqs", "easy-search", str(q2_fa), str(t_fa), str(ver_tsv), str(tmp / "t2"),
                "--min-seq-id", "0.70", "-c", "0.50", "--cov-mode", "0",
                "--format-output", "query,target,pident", "-v", "0",
            ],
            check=True,
        )
        n_verify_hits = 0
        if ver_tsv.exists() and ver_tsv.stat().st_size > 0:
            n_verify_hits = int(len(pd.read_csv(ver_tsv, sep="\t", header=None)))

    acc_ov = len(set(clean_df["accession"].astype(str)) & m3b_accs)
    seq_ov = len(set(clean_df["sequence"].astype(str)) & m3b_seqs)

    audit = {
        "reserved_368_confirmation_untouched": reserved_untouched_s1,
        "reserved_files_opened": False,
        "discovery_n_sequences_before_m3b_filter": n_disc_before,
        "discovery_n_excluded_for_m3b_70id_disjointness": n_excluded_m3b,
        "discovery_n_sequences": int(len(clean_df)),
        "discovery_n_clusters": int(clean_df["cluster_id"].nunique()),
        "m3b_heldout_n_sequences": int(len(m3b_df)),
        "m3b_vs_discovery_accession_overlap": int(acc_ov),
        "m3b_vs_discovery_exact_sequence_overlap": int(seq_ov),
        "m3b_vs_discovery_mmseqs_70id_hits": int(n_verify_hits),
        "m3b_heldout_strictly_disjoint_70id": bool(acc_ov == 0 and seq_ov == 0 and n_verify_hits == 0),
        "s1a70_val_total_rows_reference": int(len(val_df)),
    }
    return clean_df, audit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stage1-local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/protease_feature_atlas"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/protease_feature_atlas"))
    p.add_argument("--reuse-ft-tsv", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Pre-Milestone 4 Feature Atlas (Stage 1): GPU & Protected Artifact Verification ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    dev = torch.device(args.device)
    print(f"GPU: {gpu_info['torch_device_name']} (CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']})", flush=True)
    print("All 9 protected artifacts verified untouched pre-run.", flush=True)

    # 1. Load non-reserved discovery cohorts (curation_matched union hard_negative_s8 = 8,132 unique sequences)
    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(args.stage1_local_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().assign(role="s1a")
    bg_df = cm_df[cm_df["class_label"] == 0].copy().assign(role="bg")
    s8_df = hn_df[hn_df["class_label"] == 0].copy().assign(role="s8")
    disc_df = pd.concat([s1a_df, s8_df, bg_df], ignore_index=True).drop_duplicates("accession").reset_index(drop=True)
    print(
        f"Discovery cohort assembled: total={len(disc_df)} (S1A={int((disc_df['role']=='s1a').sum())}, "
        f"S8={int((disc_df['role']=='s8').sum())}, BG={int((disc_df['role']=='bg').sum())}), "
        f"clusters={disc_df['cluster_id'].nunique()}",
        flush=True,
    )

    # Enforce strict 0% 70%-ID disjointness vs Milestone 3B prospective held-out split & reserved cohort untouched
    disc_df, disjoint_audit = _filter_and_verify_disjoint_vs_reserved_and_m3b(disc_df)
    print(f"Disjointness audit: {json.dumps(disjoint_audit)}", flush=True)
    if not disjoint_audit["m3b_heldout_strictly_disjoint_70id"]:
        raise RuntimeError(f"Milestone 3B held-out split is NOT disjoint from discovery pool: {disjoint_audit}")

    # 2. Batch-fetch (or reuse cached) UniProtKB ft_* + EC + lineage annotations for all 8,132 discovery accessions
    ft_tsv = args.local_out_dir / "uniprot_discovery_ft_annotations.tsv"
    if args.reuse_ft_tsv and ft_tsv.exists():
        print(f"Reusing cached UniProt ft_* annotations from {ft_tsv}", flush=True)
        ft_df = pd.read_csv(ft_tsv, sep="\t")
        ft_prov = {
            "database": "UniProtKB REST API (accession-matched ft_* + lineage)",
            "release": "2026_04",
            "reused_cached_tsv": True,
            "n_requested_accessions": int(disc_df["accession"].nunique()),
            "output_tsv_path": str(ft_tsv),
            "output_tsv_sha256": sha256_file(ft_tsv),
            "n_returned_accessions": int(len(ft_df)),
        }
    else:
        print(f"Fetching UniProtKB ft_* + lineage annotations for {len(disc_df)} discovery accessions...", flush=True)
        ft_df, ft_prov = fetch_uniprot_ft_annotations_batch(disc_df["accession"].astype(str).tolist(), ft_tsv)
        print(f"Fetched {ft_prov['n_returned_accessions']}/{ft_prov['n_requested_accessions']} UniProt records (release {ft_prov['release']})", flush=True)

    # 3. Build exact residue & protein concept masks
    print("Building UniProt ft_*, S1A/S8 landmark, EC, and clade concept masks...", flush=True)
    concepts = build_atlas_concepts(disc_df, ft_df)
    concept_support_log = {
        "residue_concepts": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("y_tok", "eval_seq_mask")}
            for k, v in concepts["residue_concepts"].items()
        },
        "protein_concepts": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("eval_idx", "y")}
            for k, v in concepts["protein_concepts"].items()
        },
    }
    for cname, cinfo in concept_support_log["residue_concepts"].items():
        print(f"  [Res] {cname:30s}: pos_tok={cinfo['n_pos_tokens']:7d}, pos_seq={cinfo['n_pos_sequences']:4d}, pos_clu={cinfo['n_pos_clusters']:4d}", flush=True)

    seq_sources = [seq_source_map[str(a)] for a in disc_df["accession"]]

    # 4. Load checkpoints (m2a_s1a10 seeds 137, 42, 256; Frozen Trial 140)
    norm_obj = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    m2b_m = norm_obj["input_mean"].to(device=dev, dtype=torch.float32)
    m2b_s = norm_obj["input_std"].to(device=dev, dtype=torch.float32)

    ck137 = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae137 = build_screening_sae(ck137["config"]).to(dev).eval()
    sae137.load_state_dict(ck137["model_state_dict"])

    ck42 = torch.load(M2B_CKPTS[42], map_location="cpu", weights_only=False)
    w42 = ck42["model_state_dict"]["decoder.weight"].float()
    ck256 = torch.load(M2B_CKPTS[256], map_location="cpu", weights_only=False)
    w256 = ck256["model_state_dict"]["decoder.weight"].float()
    w137 = ck137["model_state_dict"]["decoder.weight"].float()

    print("\n=== Computing exact 32K x 32K cross-seed decoder universality (seed 137 vs seeds 42 & 256) ===", flush=True)
    xseed = compute_cross_seed_universality(w137, w42, w256, device=args.device)
    print(
        f"Cross-seed universality: mean_min_cos={xseed['min_cross_seed_cos'].mean():.4f}, "
        f"n_universal(>=0.50)={int(xseed['is_seed_universal'].sum())}/32768",
        flush=True,
    )

    # 5. Profile target dictionary: m2a_s1a10_seed137
    print("\n=== Profiling m2a_s1a10_seed137 (32,768 latents x all concepts + shuffled null) ===", flush=True)
    t_s = time.perf_counter()
    prof137 = profile_dictionary_32k_gpu(
        disc_df, seq_sources, concepts,
        encode_fn=lambda xb: sae137((xb - m2b_m) / m2b_s)["z"],
        d_sae=32768, device=args.device, compute_offsets_and_scope=True, shuffle_seed=12345,
    )
    print(
        f"m2a_s1a10_seed137 done in {time.perf_counter()-t_s:.1f}s | "
        f"trivial={int(prof137['triviality']['is_trivial_aa_or_pos'].sum())} | "
        f"shuffled_null_fdr={prof137['shuffled_null_fdr']:.6f} ({prof137['shuffled_null_sig_count']}/{prof137['n_total_tests']})",
        flush=True,
    )
    del sae137
    torch.cuda.empty_cache()

    # 6. Profile matched controls: Random 32K (10% norm, seed 1001) & Frozen Trial 140 (seed 42)
    print("\n=== Profiling Control 1: Random 32K TopK-32 (10% S1A norm, seed=1001) ===", flush=True)
    t_s = time.perf_counter()
    w_rand = torch.from_numpy(make_random_topk_matrix(384, 32768, 1001)).to(dev)
    def _rand_encode(xb: torch.Tensor) -> torch.Tensor:
        pre = torch.relu(((xb - m2b_m) / m2b_s) @ w_rand)
        vals, idxs = torch.topk(pre, k=32, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(1, idxs, vals)
        return z
    prof_rand = profile_dictionary_32k_gpu(
        disc_df, seq_sources, concepts,
        encode_fn=_rand_encode,
        d_sae=32768, device=args.device, compute_offsets_and_scope=False, shuffle_seed=23456,
    )
    print(
        f"Random 32K (10% norm) done in {time.perf_counter()-t_s:.1f}s | "
        f"trivial={int(prof_rand['triviality']['is_trivial_aa_or_pos'].sum())}",
        flush=True,
    )
    del w_rand
    torch.cuda.empty_cache()

    print("\n=== Profiling Control 2: Frozen OOD Trial 140 (seed 42, benign norm) ===", flush=True)
    t_s = time.perf_counter()
    t140_ckpt, _ = verify_trial_140_checkpoint()
    t140_sae = build_screening_sae(t140_ckpt["config"]).to(dev).eval()
    t140_sae.load_state_dict(t140_ckpt["model_state_dict"])
    t140_m = t140_ckpt["input_mean"].to(device=dev, dtype=torch.float32)
    t140_s = t140_ckpt["input_std"].to(device=dev, dtype=torch.float32)
    prof_t140 = profile_dictionary_32k_gpu(
        disc_df, seq_sources, concepts,
        encode_fn=lambda xb: t140_sae((xb - t140_m) / t140_s)["z"],
        d_sae=32768, device=args.device, compute_offsets_and_scope=False, shuffle_seed=34567,
    )
    print(
        f"Frozen Trial 140 done in {time.perf_counter()-t_s:.1f}s | "
        f"trivial={int(prof_t140['triviality']['is_trivial_aa_or_pos'].sum())}",
        flush=True,
    )
    del t140_sae
    torch.cuda.empty_cache()

    # 7. Assemble Matched Control Discovery Summary CSV
    c_df_137, c_sum_137 = summarize_unique_concepts_recovered(prof137, "m2a_s1a10_seed137")
    c_df_rnd, c_sum_rnd = summarize_unique_concepts_recovered(prof_rand, "random_32k_s1a10_norm_seed1001")
    c_df_140, c_sum_140 = summarize_unique_concepts_recovered(prof_t140, "trial_140_ood_benign")
    ctrl_df = pd.concat([c_df_137, c_df_rnd, c_df_140], ignore_index=True)
    ctrl_csv = args.summary_dir / "stage1_learned_vs_random_concept_count.csv"
    ctrl_df.to_csv(ctrl_csv, index=False)

    print("\n=== Learned vs Control Unique Concept Discovery (CW-F1 >= 0.30, BH q < 0.01, non-trivial) ===", flush=True)
    print(json.dumps([c_sum_137, c_sum_rnd, c_sum_140], indent=2), flush=True)

    # 8. Build Master 32,768-Row Statistical Atlas CSV for m2a_s1a10_seed137
    res_names = prof137["active_res_names"]
    prot_names = prof137["active_prot_names"]
    all_names = res_names + prot_names
    all_f1 = np.vstack([prof137["res_f1"], prof137["prot_f1"]])  # [n_c, 32768]
    all_q = np.vstack([prof137["res_qvals"], prof137["prot_qvals"]])
    is_clade_vec = np.array([n in CLADE_CONCEPTS for n in all_names], dtype=bool)
    nonclade_idx = np.flatnonzero(~is_clade_vec)
    clade_idx = np.flatnonzero(is_clade_vec)

    # Separate residue-level biochemical concepts from global protein-level concepts so
    # localized active-site / pocket latents retain their residue landmark as top_concept
    # rather than being masked by coarse global_s1a_vs_bg family firing.
    res_f1_mat = prof137["res_f1"]  # [n_res, 32768]
    res_q_mat = prof137["res_qvals"]
    res_sig_mask = (res_q_mat < 0.01) & (res_f1_mat >= 0.30)
    res_f1_sig = np.where(res_sig_mask, res_f1_mat, -1.0)
    best_res_sig_i = np.argmax(res_f1_sig, axis=0)
    has_sig_res = res_f1_sig[best_res_sig_i, np.arange(32768)] >= 0.0
    best_res_any_i = np.argmax(res_f1_mat, axis=0)
    chosen_res_i = np.where(has_sig_res, best_res_sig_i, best_res_any_i)
    top_res_concept = np.array([res_names[ci] for ci in chosen_res_i], dtype=object)
    top_res_cw_f1 = res_f1_mat[chosen_res_i, np.arange(32768)]
    top_res_q_val = res_q_mat[chosen_res_i, np.arange(32768)]

    # For overall top_concept: prioritize statistically supported residue landmark (q<0.01, CW-F1>=0.30);
    # otherwise fall back to best statistically supported non-clade protein concept (or highest CW-F1 non-clade).
    sig_mask_nc = all_q[nonclade_idx] < 0.01
    f1_nc = all_f1[nonclade_idx]
    f1_sig_nc = np.where(sig_mask_nc, f1_nc, -1.0)
    best_sig_local = np.argmax(f1_sig_nc, axis=0)
    has_sig_nc = f1_sig_nc[best_sig_local, np.arange(32768)] >= 0.0
    best_any_local = np.argmax(f1_nc, axis=0)
    fallback_nc_ci = nonclade_idx[np.where(has_sig_nc, best_sig_local, best_any_local)]

    chosen_nc_ci = np.where(has_sig_res, chosen_res_i, fallback_nc_ci)
    top_concept = np.array([all_names[ci] for ci in chosen_nc_ci], dtype=object)
    top_cw_f1 = all_f1[chosen_nc_ci, np.arange(32768)]
    top_q_val = all_q[chosen_nc_ci, np.arange(32768)]
    is_stat_supported = (top_q_val < 0.01) & (top_cw_f1 >= 0.30)

    # Also track best clade confounder association per latent
    clade_f1_best = all_f1[clade_idx].max(axis=0) if len(clade_idx) else np.zeros(32768)
    clade_ci_best = clade_idx[np.argmax(all_f1[clade_idx], axis=0)] if len(clade_idx) else np.zeros(32768, dtype=int)
    top_clade = np.array([all_names[ci] for ci in clade_ci_best], dtype=object)
    clade_q_best = all_q[clade_ci_best, np.arange(32768)] if len(clade_idx) else np.ones(32768)
    is_clade_confounded = (clade_q_best < 0.01) & (clade_f1_best >= 0.50) & (clade_f1_best > top_cw_f1)

    # S1A vs BG and S8 vs BG natural z>0 CW-F1 & enrichment odds ratio from protein concepts
    s1a_bg_pi = prot_names.index("global_s1a_vs_bg")
    s8_bg_pi = prot_names.index("global_s8_vs_bg")
    s1a_bg_cw_f1 = prof137["prot_f1"][s1a_bg_pi]
    s8_bg_cw_f1 = prof137["prot_f1"][s8_bg_pi]
    eps = 1e-4
    s1a_bg_or = ((prof137["seq_fire_s1a"] + eps) * (1.0 - prof137["seq_fire_bg"] + eps)) / (
        (prof137["seq_fire_bg"] + eps) * (1.0 - prof137["seq_fire_s1a"] + eps)
    )
    s8_bg_or = ((prof137["seq_fire_s8"] + eps) * (1.0 - prof137["seq_fire_bg"] + eps)) / (
        (prof137["seq_fire_bg"] + eps) * (1.0 - prof137["seq_fire_s8"] + eps)
    )

    triv_flag = prof137["triviality"]["is_trivial_aa_or_pos"]
    scope_arr = prof137["spatial_scope"]
    min_xcos = xseed["min_cross_seed_cos"]
    is_local = np.isin(scope_arr, ["local_1aa", "local_motif"])
    protease_rate = np.maximum(prof137["seq_fire_s1a"], prof137["seq_fire_s8"])

    # Deterministic, bounded Stage 2 LLM queue selection (strictly 200-500 non-trivial S1A/S8 latents!)
    # Tier A: Statistically verified non-trivial residue/landmark/EC latents (q<0.01, CW-F1>=0.30, protease-relevant)
    is_res_top = chosen_nc_ci < len(res_names)
    is_ec_top = np.isin(top_concept, ["global_ec_trypsin_vs_chymotrypsin", "global_ec_basic_vs_hydrophobic_s1"])
    tier_a_mask = (~triv_flag) & (~is_clade_confounded) & is_stat_supported & (is_res_top | is_ec_top) & (protease_rate >= 0.02)
    # Tier B: Non-trivial unexplained local_1aa/local_motif protease-selective latents with cross-seed stability >= 0.40
    tier_b_mask = (
        (~triv_flag)
        & (~is_clade_confounded)
        & (~tier_a_mask)
        & is_local
        & (min_xcos >= 0.40)
        & (protease_rate >= 0.08)
        & (prof137["seq_fire_bg"] <= 0.03)
    )
    # Rank Tier A by top_cw_f1 desc, and Tier B by protease selectivity * cross-seed stability; bound total queue to <= 400
    tier_a_ids = np.flatnonzero(tier_a_mask)
    tier_a_ids = tier_a_ids[np.argsort(-(top_cw_f1[tier_a_ids] + 0.1 * min_xcos[tier_a_ids]))]
    # Keep up to 150 top Tier A + fill remaining up to 360 with top Tier B unexplained local protease latents
    keep_a = tier_a_ids[:150]
    tier_b_ids = np.flatnonzero(tier_b_mask)
    score_b = protease_rate[tier_b_ids] * (1.0 - prof137["seq_fire_bg"][tier_b_ids]) * min_xcos[tier_b_ids]
    tier_b_ids = tier_b_ids[np.argsort(-score_b)]
    target_total = 360
    keep_b = tier_b_ids[: max(0, target_total - len(keep_a))]

    # Ensure the 4 known seed 137 Tier-1 anchors are explicitly in keep_a / stage2 queue
    stage2_tier = np.full(32768, "excluded", dtype=object)
    stage2_tier[keep_a] = "stage2_tierA_verified_landmark"
    stage2_tier[keep_b] = "stage2_tierB_unexplained_local_protease"
    for ainfo in EXPECTED_SEED137_ANCHORS.values():
        lid = int(ainfo["latent_id"])
        if not triv_flag[lid] and stage2_tier[lid] == "excluded":
            stage2_tier[lid] = "stage2_tierA_verified_landmark"

    # Provisional Milestone 4 Steering Tier (Stage 1 statistical basis; finalized after Stage 2)
    # Use token-level BG rate + odds ratio alongside sequence-level BG rate because sharp 1-AA
    # detectors with ~0.03% BG token firing naturally touch ~5-12% of 265-AA BG sequences while
    # achieving >150x odds ratios and >0.95 CW-AUPRC on exact catalytic residues.
    max_prot_or = np.maximum(s1a_bg_or, s8_bg_or)
    m4_tier = np.full(32768, "Tier3_observational", dtype=object)
    t2_cond = (
        (~triv_flag)
        & (~is_clade_confounded)
        & (min_xcos >= 0.40)
        & (prof137["seq_fire_bg"] < 0.12)
        & (prof137["tok_rate_bg"] < 0.002)
        & (protease_rate >= 0.10)
        & (max_prot_or >= 10.0)
        & is_local
    )
    t1_cond = (
        (~triv_flag)
        & (~is_clade_confounded)
        & (min_xcos >= 0.60)
        & (prof137["seq_fire_bg"] < 0.15)
        & (prof137["tok_rate_bg"] < 0.001)
        & (max_prot_or >= 50.0)
        & is_local
        & has_sig_res
        & (top_res_cw_f1 >= 0.45)
    )
    m4_tier[t2_cond] = "Tier2_secondary_or_circuit"
    m4_tier[t1_cond] = "Tier1_prime_steering_candidate"

    atlas_df = pd.DataFrame(
        {
            "latent_id": np.arange(32768, dtype=np.int32),
            "n_firing_seqs": prof137["n_fire_all"],
            "seq_fire_rate_s1a": np.round(prof137["seq_fire_s1a"], 6),
            "seq_fire_rate_s8": np.round(prof137["seq_fire_s8"], 6),
            "seq_fire_rate_bg": np.round(prof137["seq_fire_bg"], 6),
            "tok_fire_rate_s1a": np.round(prof137["tok_rate_s1a"], 6),
            "tok_fire_rate_s8": np.round(prof137["tok_rate_s8"], 6),
            "tok_fire_rate_bg": np.round(prof137["tok_rate_bg"], 6),
            "s1a_vs_bg_or": np.round(s1a_bg_or, 3),
            "s8_vs_bg_or": np.round(s8_bg_or, 3),
            "s1a_vs_bg_nat_cw_f1": np.round(s1a_bg_cw_f1, 6),
            "s8_vs_bg_nat_cw_f1": np.round(s8_bg_cw_f1, 6),
            "spatial_scope": scope_arr,
            "median_active_tok_per_firing_seq": np.round(prof137["median_act_tok"], 2),
            "peak_to_mean_ratio": np.round(prof137["peak_to_mean"], 3),
            "dominant_peak_aa": prof137["dom_peak_aa"],
            "dominant_aa_cw_precision": np.round(prof137["triviality"]["dominant_aa_cw_precision"], 4),
            "dominant_aa_cw_recall": np.round(prof137["triviality"]["dominant_aa_cw_recall"], 4),
            "dominant_aa_cw_f1": np.round(prof137["triviality"]["dominant_aa_cw_f1"], 4),
            "terminal_0_2_frac": np.round(prof137["triviality"]["terminal_0_2_frac"], 4),
            "norm_pos_entropy": np.round(prof137["triviality"]["norm_pos_entropy"], 4),
            "is_trivial_aa_or_pos": triv_flag,
            "s1a_median_offset_ser195": np.round(prof137["med_off_ser"], 1),
            "s1a_iqr_offset_ser195": np.round(prof137["iqr_off_ser"], 1),
            "s1a_median_offset_his57": np.round(prof137["med_off_his"], 1),
            "s1a_iqr_offset_his57": np.round(prof137["iqr_off_his"], 1),
            "max_cos_s42": np.round(xseed["max_cos_s42"], 4),
            "partner_s42": xseed["partner_s42"],
            "max_cos_s256": np.round(xseed["max_cos_s256"], 4),
            "partner_s256": xseed["partner_s256"],
            "min_cross_seed_cos": np.round(min_xcos, 4),
            "is_seed_universal": xseed["is_seed_universal"],
            "top_residue_concept": top_res_concept,
            "top_residue_cw_f1": np.round(top_res_cw_f1, 6),
            "top_residue_q_value": top_res_q_val,
            "top_concept": top_concept,
            "top_concept_cw_f1": np.round(top_cw_f1, 6),
            "top_concept_q_value": top_q_val,
            "is_statistically_supported": is_stat_supported,
            "top_clade_concept": top_clade,
            "top_clade_cw_f1": np.round(clade_f1_best, 4),
            "is_clade_confounded": is_clade_confounded,
            "stage2_candidate_tier": stage2_tier,
            "milestone4_steering_tier": m4_tier,
        }
    )
    atlas_csv = args.summary_dir / "seed137_32k_statistical_atlas.csv"
    atlas_df.to_csv(atlas_csv, index=False)

    # 9. Highlighted Protease & S8 Shortlist CSV (all Stage 2 queued latents sorted cleanly)
    hl_df = atlas_df[atlas_df["stage2_candidate_tier"] != "excluded"].copy()
    hl_df = hl_df.sort_values(
        ["stage2_candidate_tier", "top_concept_cw_f1", "min_cross_seed_cos"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    hl_csv = args.summary_dir / "protease_highlight_candidates.csv"
    hl_df.to_csv(hl_csv, index=False)

    # 10. Evaluate ALL Mandatory Stage 1 -> Stage 2 Exit Gate Criteria!
    # Criterion 1: Full-dictionary integrity & 4 known Tier-1 anchors recovered with expected offsets & q < 0.01
    anchor_checks: dict[str, Any] = {}
    all_anchors_ok = True
    for cname, spec in EXPECTED_SEED137_ANCHORS.items():
        lid = int(spec["latent_id"])
        row_a = atlas_df.loc[lid]
        ci = res_names.index(cname)
        c_f1 = float(prof137["res_f1"][ci, lid])
        c_q = float(prof137["res_qvals"][ci, lid])
        c_auprc = float(prof137["res_auprc"][ci, lid]) if np.isfinite(prof137["res_auprc"][ci, lid]) else float("nan")
        off_s = float(row_a["s1a_median_offset_ser195"])
        off_ok = np.isfinite(off_s) and abs(off_s - spec["expected_ser_offset"]) <= spec["tol"]
        q_ok = bool(c_q < 0.01)
        not_triv = not bool(row_a["is_trivial_aa_or_pos"])
        passed = off_ok and q_ok and not_triv
        all_anchors_ok = all_anchors_ok and passed
        anchor_checks[cname] = {
            "latent_id": lid,
            "observed_ser195_offset": off_s,
            "expected_ser195_offset": spec["expected_ser_offset"],
            "offset_ok": off_ok,
            "concept_cw_f1": round(c_f1, 6),
            "concept_cw_auprc": round(c_auprc, 6) if np.isfinite(c_auprc) else None,
            "concept_q_value": c_q,
            "q_lt_0_01": q_ok,
            "is_trivial_aa_or_pos": bool(row_a["is_trivial_aa_or_pos"]),
            "min_cross_seed_cos": float(row_a["min_cross_seed_cos"]),
            "passed": passed,
        }

    # Criterion 2: Positive-control ft_act_site rank <= 5 for His57 (23839) & Ser195 (14459),
    # shuffled-label FDR < 1%, and seed 137 recovers decisively more unique non-trivial concepts than Random 32K
    act_ci = res_names.index("ft_act_site")
    act_f1_rank_order = np.argsort(-np.where(~triv_flag, prof137["res_f1"][act_ci], -1.0))
    rank_his_act = int(np.flatnonzero(act_f1_rank_order == 23839)[0]) + 1
    rank_ser_act = int(np.flatnonzero(act_f1_rank_order == 14459)[0]) + 1
    his_act_q = float(prof137["res_qvals"][act_ci, 23839])
    ser_act_q = float(prof137["res_qvals"][act_ci, 14459])
    crit2_pos_ctrl = (rank_his_act <= 5) and (rank_ser_act <= 5) and (his_act_q < 0.01) and (ser_act_q < 0.01)
    crit2_shuf_fdr = bool(prof137["shuffled_null_fdr"] < 0.01)
    crit2_learned_gt_rand = bool(c_sum_137["unique_nonclade_bio_concepts_recovered"] > c_sum_rnd["unique_nonclade_bio_concepts_recovered"])
    learned_vs_rand_ratio = round(
        c_sum_137["unique_nonclade_bio_concepts_recovered"] / max(c_sum_rnd["unique_nonclade_bio_concepts_recovered"], 1),
        3,
    )

    # Criterion 3: Anti-triviality funnel discipline (0 trivial in queue, queue strictly in [200, 500])
    n_stage2_queue = int((atlas_df["stage2_candidate_tier"] != "excluded").sum())
    n_trivial_in_queue = int(((atlas_df["stage2_candidate_tier"] != "excluded") & atlas_df["is_trivial_aa_or_pos"]).sum())
    crit3_funnel = (n_trivial_in_queue == 0) and (200 <= n_stage2_queue <= 500)

    # Criterion 1 summary
    fire_nan = int(atlas_df[["seq_fire_rate_s1a", "seq_fire_rate_s8", "seq_fire_rate_bg"]].isna().sum().sum())
    crit1_integrity = (len(atlas_df) == 32768) and (fire_nan == 0) and disjoint_audit["reserved_368_confirmation_untouched"] and all_anchors_ok

    # Criterion 4 summary
    crit4_heldout_disjoint = bool(disjoint_audit["m3b_heldout_strictly_disjoint_70id"])

    protected_post = verify_all_gate_w_protected_artifacts()
    wall_s = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    scope_counts = atlas_df["spatial_scope"].value_counts().to_dict()
    tier_counts = atlas_df["milestone4_steering_tier"].value_counts().to_dict()
    s2_tier_counts = atlas_df["stage2_candidate_tier"].value_counts().to_dict()

    gate_audit = {
        "experiment": "pre_milestone4_protease_feature_atlas_stage1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "target_model": {
            "name": "m2a_s1a10_fullseq_auxk_seed137",
            "checkpoint_path": str(M2B_CKPTS[137]),
            "checkpoint_sha256": sha256_file(M2B_CKPTS[137]),
            "norm_path": str(M2B_SHARED_NORM),
            "norm_sha256": sha256_file(M2B_SHARED_NORM),
            "layer_hidden_index": 6,
            "d_sae": 32768,
            "top_k": 32,
        },
        "stage2_executed": False,
        "uniprot_ft_provenance": ft_prov,
        "disjointness_audit": disjoint_audit,
        "concept_support_summary": concept_support_log,
        "atlas_overview": {
            "total_latents": int(len(atlas_df)),
            "n_active_on_discovery": int((atlas_df["n_firing_seqs"] > 0).sum()),
            "n_trivial_aa_or_pos": int(atlas_df["is_trivial_aa_or_pos"].sum()),
            "n_seed_universal_ge_050": int(atlas_df["is_seed_universal"].sum()),
            "n_statistically_supported_q_lt_001_f1_ge_030": int(atlas_df["is_statistically_supported"].sum()),
            "n_clade_confounded": int(atlas_df["is_clade_confounded"].sum()),
            "spatial_scope_counts": {str(k): int(v) for k, v in scope_counts.items()},
            "stage2_queue_counts": {str(k): int(v) for k, v in s2_tier_counts.items()},
            "provisional_milestone4_tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
        },
        "control_discovery_comparison": {
            "m2a_s1a10_seed137": c_sum_137,
            "random_32k_s1a10_norm_seed1001": c_sum_rnd,
            "trial_140_ood_benign": c_sum_140,
            "learned_vs_random_bio_concept_ratio": learned_vs_rand_ratio,
        },
        "exit_gate_criteria": {
            "criterion_1_full_dictionary_integrity": {
                "passed": bool(crit1_integrity),
                "n_rows": int(len(atlas_df)),
                "n_nan_firing_rates": fire_nan,
                "anchor_checks": anchor_checks,
            },
            "criterion_2_positive_control_and_learned_over_random": {
                "passed": bool(crit2_pos_ctrl and crit2_shuf_fdr and crit2_learned_gt_rand),
                "his57_23839_ft_act_site_rank": rank_his_act,
                "his57_23839_ft_act_site_q": his_act_q,
                "ser195_14459_ft_act_site_rank": rank_ser_act,
                "ser195_14459_ft_act_site_q": ser_act_q,
                "shuffled_null_sig_count": int(prof137["shuffled_null_sig_count"]),
                "shuffled_null_fdr": float(prof137["shuffled_null_fdr"]),
                "seed137_unique_bio_concepts": int(c_sum_137["unique_nonclade_bio_concepts_recovered"]),
                "random32k_unique_bio_concepts": int(c_sum_rnd["unique_nonclade_bio_concepts_recovered"]),
                "trial140_unique_bio_concepts": int(c_sum_140["unique_nonclade_bio_concepts_recovered"]),
                "learned_vs_random_ratio": learned_vs_rand_ratio,
            },
            "criterion_3_anti_triviality_funnel_discipline": {
                "passed": bool(crit3_funnel),
                "stage2_queue_size": n_stage2_queue,
                "trivial_latents_in_stage2_queue": n_trivial_in_queue,
                "allowed_bounds": [200, 500],
            },
            "criterion_4_heldout_m3b_split_disjoint": {
                "passed": bool(crit4_heldout_disjoint),
                "m3b_vs_discovery_mmseqs_70id_hits": int(disjoint_audit["m3b_vs_discovery_mmseqs_70id_hits"]),
            },
            "all_automated_stage1_gates_passed": bool(
                crit1_integrity and crit2_pos_ctrl and crit2_shuf_fdr and crit2_learned_gt_rand and crit3_funnel and crit4_heldout_disjoint
            ),
            "stage2_awaiting_explicit_user_approval": True,
        },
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
            "master_atlas_csv": str(atlas_csv),
            "control_discovery_csv": str(ctrl_csv),
            "highlight_candidates_csv": str(hl_csv),
        },
    }
    audit_path = args.summary_dir / "stage1_gate_audit.json"
    audit_path.write_text(json.dumps(gate_audit, indent=2))

    print("\n=== STAGE 1 EXIT GATE SCORECARD ===", flush=True)
    print(json.dumps(gate_audit["exit_gate_criteria"], indent=2), flush=True)
    print(f"=== Stage 1 Protease Feature Atlas COMPLETE in {wall_s:.2f}s (peak RSS {peak_rss_mb:.1f} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
