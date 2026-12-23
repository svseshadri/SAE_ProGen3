"""Execute Stage 3: Data-Driven Redundancy Structure & Comparative Evidence Synthesis (CPU-only).

Uses frozen Trial 140 checkpoint decoder weights (W_dec), cached Stage 1/2 S1A activations,
and committed Stage 1/2/historical canonical summaries. Never opens reserved 368-protein files.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from analysis.interpretability.incremental_value import _sparse_exact_auroc_auprc
from analysis.interpretability.stage3_redundancy_and_synthesis import (
    THRESHOLD_SWEEP,
    analyze_candidate_pool_redundancy,
    build_comparative_evidence_matrix,
)
from analysis.interpretability.trial_140_feature_discovery import (
    EXPECTED_S1A_VAL_CSV,
    EXPECTED_S1A_VAL_RAW_PT,
    verify_trial_140_checkpoint,
)


def _git_info() -> tuple[str, bool]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    clean = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() == ""
    return head, clean


def _compute_random32k_s1a_matrices_cpu(
    s1a_df: pd.DataFrame,
    trial_140_ckpt: dict[str, Any],
    random_seed: int = 1001,
) -> tuple[np.ndarray, sp.csr_matrix, sp.csr_matrix]:
    """Compute Random 32K TopK-32 (seed 1001) weight matrix and S1A max/mean sparse matrices on CPU."""
    mean_t = trial_140_ckpt["input_mean"].numpy().astype(np.float32)
    std_t = trial_140_ckpt["input_std"].numpy().astype(np.float32)
    d_sae = int(trial_140_ckpt["config"]["d_sae"])
    k = int(trial_140_ckpt["config"]["k"])

    w_np = np.random.default_rng(random_seed).standard_normal((384, d_sae)).astype(np.float32)
    w_np /= np.maximum(np.linalg.norm(w_np, axis=0, keepdims=True), 1e-8)
    W_t = torch.from_numpy(w_np)
    mean_torch = torch.from_numpy(mean_t)
    std_torch = torch.from_numpy(std_t)

    # Map eligible non-reserved S1A accessions from s1a70_val_layer6_raw.pt
    needed = set(s1a_df["accession"].astype(str))
    val_csv = pd.read_csv(EXPECTED_S1A_VAL_CSV, usecols=["accession"])
    val_raw = torch.load(EXPECTED_S1A_VAL_RAW_PT, map_location="cpu", weights_only=False, mmap=True)
    val_lens = val_raw["lengths"].numpy().astype(np.int64)
    val_offs = np.r_[0, np.cumsum(val_lens)]
    val_acts = val_raw["activations"]
    acc_to_slice: dict[str, tuple[int, int]] = {}
    for row_id, acc in enumerate(val_csv["accession"].astype(str)):
        if acc in needed and acc not in acc_to_slice:
            acc_to_slice[acc] = (int(val_offs[row_id]) + 2, int(val_lens[row_id]) - 4)

    n_seq = len(s1a_df)
    indptr = np.zeros(n_seq + 1, dtype=np.int64)
    idx_list: list[np.ndarray] = []
    max_list: list[np.ndarray] = []
    mean_list: list[np.ndarray] = []

    torch.set_num_threads(16)
    with torch.inference_mode():
        batch_accs = s1a_df["accession"].astype(str).tolist()
        cursor = 0
        while cursor < n_seq:
            b_ids, b_lens, b_slices = [], [], []
            b_toks = 0
            while cursor < n_seq:
                a, L = acc_to_slice[batch_accs[cursor]]
                if b_toks > 0 and b_toks + L > 16384:
                    break
                b_slices.append(val_acts[a : a + L])
                b_ids.append(cursor)
                b_lens.append(L)
                b_toks += L
                cursor += 1
            xb = torch.cat(b_slices, dim=0).to(dtype=torch.float32)
            xn = (xb - mean_torch) / std_torch
            vals, idxs = torch.topk(torch.relu(xn @ W_t), k=k, dim=-1)
            v_np = vals.numpy()
            i_np = idxs.numpy().astype(np.int32)
            off = 0
            for local_i, L in zip(b_ids, b_lens):
                vv = v_np[off : off + L]
                ii = i_np[off : off + L]
                pm = vv > 0.0
                if pm.any():
                    ff = ii[pm]
                    vpos = vv[pm]
                    order = np.lexsort((-vpos, ff))
                    f_s = ff[order]
                    v_s = vpos[order]
                    uniq_f, st_idx = np.unique(f_s, return_index=True)
                    max_v = v_s[st_idx]
                    mean_v = (np.add.reduceat(v_s.astype(np.float64), st_idx) / float(L)).astype(np.float32)
                    idx_list.append(uniq_f.astype(np.int32))
                    max_list.append(max_v.astype(np.float32))
                    mean_list.append(mean_v)
                    indptr[local_i + 1] = indptr[local_i] + len(uniq_f)
                else:
                    indptr[local_i + 1] = indptr[local_i]
                off += L

    idxs_all = np.concatenate(idx_list)
    mx_all = np.concatenate(max_list)
    mn_all = np.concatenate(mean_list)
    return (
        w_np,
        sp.csr_matrix((mx_all, idxs_all.copy(), indptr.copy()), shape=(n_seq, d_sae)),
        sp.csr_matrix((mn_all, idxs_all.copy(), indptr.copy()), shape=(n_seq, d_sae)),
    )


def run_stage3(
    summary_dir: Path = Path("results/summaries/trial_140_incremental_value"),
    local_dir: Path = Path("results/20261222/trial_140_incremental_value"),
    discovery_local_dir: Path = Path("results/20261222/trial_140_feature_discovery"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    summary_dir.mkdir(parents=True, exist_ok=True)
    local_stage3 = local_dir / "stage3_redundancy"
    local_stage3.mkdir(parents=True, exist_ok=True)

    print("[Stage 3.1] Loading frozen Trial 140 checkpoint W_dec and S1A sparse activations...", flush=True)
    trial_140_ckpt, ckpt_meta = verify_trial_140_checkpoint()
    W_dec = trial_140_ckpt["model_state_dict"]["decoder.weight"].numpy().astype(np.float32)  # [384, 32768]

    # Load exact eligible S1A sequence activations (3,059 non-reserved S1A sequences)
    sfs_dir = discovery_local_dir / "sequence_feature_statistics"
    elig_df = pd.read_csv(sfs_dir / "eligible_sequences.csv")
    X_max_all = sp.load_npz(sfs_dir / "max_act.npz").tocsr()
    X_mean_all = sp.load_npz(sfs_dir / "mean_act_incl_zeros.npz").tocsr()

    s1a_mask = (elig_df["class_label"] == 1).to_numpy()
    s1a_df = elig_df[s1a_mask].copy().reset_index(drop=True)
    X_s1a_max = X_max_all[s1a_mask].tocsc()
    X_s1a_mean = X_mean_all[s1a_mask].tocsc()
    s1a_clusters = s1a_df["cluster_id"].to_numpy()
    print(f"  Loaded Trial 140 S1A matrices: {X_s1a_max.shape} across {len(np.unique(s1a_clusters))} clusters.", flush=True)

    # ---- Define non-arbitrary candidate pools ----
    # Pool 1: Stage 2 top-66 pooling-test S1A latents (union of top-50 max & top-50 mean on curation_matched)
    pool_df = pd.read_csv(summary_dir / "pooling_mechanism_test.csv")
    pool_top66_ids = np.array(sorted(pool_df["latent_id"].astype(int).unique()), dtype=np.int64)

    # Pool 2: High-specificity S1A latents (<5% reviewed BG firing on eligible_sequences AND >=25% S1A recall,
    #         plus top-100 strict <1% BG firing latents ranked by S1A recall)
    bg_mask = (elig_df["class_label"] == 0).to_numpy()
    X_bg_max = X_max_all[bg_mask].tocsc()
    s1a_fire = np.asarray((X_s1a_max > 0).mean(axis=0)).ravel()
    bg_fire = np.asarray((X_bg_max > 0).mean(axis=0)).ravel()
    hs_lt1_mask = (bg_fire < 0.01) & (s1a_fire >= 0.15)
    pool_hs_lt1_ids = np.flatnonzero(hs_lt1_mask)
    # Sort descending by S1A recall
    pool_hs_lt1_ids = pool_hs_lt1_ids[np.argsort(-s1a_fire[pool_hs_lt1_ids])]

    # Pool 3: Broad S1A 488 discovery pool (exact 488 broad_family_associated latents)
    cand_dir = discovery_local_dir / "concept_specific_candidate_lists"
    s1a_cands = pd.read_csv(cand_dir / "s1a_class_label_candidates.csv")
    pool_broad488_ids = np.array(
        sorted(s1a_cands.loc[s1a_cands["candidate_category"] == "broad_family_associated", "latent_id"].astype(int).unique()),
        dtype=np.int64,
    )

    # Pool 4: Within-S1A motif-associated pool (top 50 positive PS00134 + top 50 positive PS00135 within S1A)
    c134 = pd.read_csv(cand_dir / "within_s1a_ps00134_candidates.csv")
    c135 = pd.read_csv(cand_dir / "within_s1a_ps00135_candidates.csv")
    top134 = c134[c134["direction"] == "positive"].sort_values("auroc", ascending=False)["latent_id"].astype(int).head(50).tolist()
    top135 = c135[c135["direction"] == "positive"].sort_values("auroc", ascending=False)["latent_id"].astype(int).head(50).tolist()
    pool_motif_ids = np.array(sorted(set(top134) | set(top135)), dtype=np.int64)

    print(
        f"  Trial 140 pools: top66={len(pool_top66_ids)}, high_spec_lt1pct={len(pool_hs_lt1_ids)}, "
        f"broad_488={len(pool_broad488_ids)}, within_s1a_motif={len(pool_motif_ids)}",
        flush=True,
    )

    summary_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    npz_payload: dict[str, np.ndarray] = {}

    t140_pools = [
        (
            "stage2_top66_pooling_pool",
            "Union of Stage 2 top-50 max-pooled and top-50 mean-pooled Trial 140 S1A latents on curation_matched",
            pool_top66_ids,
        ),
        (
            "high_specificity_bg_lt1pct_pool",
            "Trial 140 latents with <1% verified background firing and >=15% S1A sequence firing",
            pool_hs_lt1_ids,
        ),
        (
            "broad_s1a_488_pool",
            "All 488 broad family-associated Trial 140 latents (AUROC >= 0.85, q_CR1 < 0.01, >=20 pos clusters)",
            pool_broad488_ids,
        ),
        (
            "within_s1a_motif_top100_pool",
            "Union of top-50 positive within-S1A PS00134 and top-50 positive within-S1A PS00135 Trial 140 latents",
            pool_motif_ids,
        ),
    ]

    for pname, pdesc, fids in t140_pools:
        summ, sw, raw = analyze_candidate_pool_redundancy(
            pool_name=pname,
            pool_description=pdesc,
            representation="trial_140_sae",
            W_dec_pool=W_dec[:, fids],
            X_s1a_max_pool=X_s1a_max[:, fids].toarray(),
            X_s1a_mean_pool=X_s1a_mean[:, fids].toarray(),
            s1a_clusters=s1a_clusters,
            thresholds=THRESHOLD_SWEEP,
        )
        summary_rows.append(summ)
        sweep_rows.extend(sw)
        for k_arr, arr in raw.items():
            npz_payload[f"{pname}__{k_arr}"] = arr
        print(
            f"  {pname}: M={summ['n_features']} | dec PR={summ['dec_participation_ratio']:.1f} (eRank={summ['dec_shannon_erank']:.1f}) | "
            f"act_clu PR={summ['act_clu_max_participation_ratio']:.1f} (eRank={summ['act_clu_max_shannon_erank']:.1f}) | "
            f"geom-vs-act rho={summ['geom_vs_act_clu_spearman_rho']:.3f}",
            flush=True,
        )

    # ---- Matched Random 32K TopK-32 (seed 1001) control pools (top-66 and top-488 S1A features) ----
    print("[Stage 3.1] Computing matched Random 32K TopK-32 (seed 1001) redundancy control on CPU...", flush=True)
    # Use Stage 1's curation_matched cohort to rank top-488 Random 32K S1A directions cleanly, or rank by S1A firing rate vs all
    # Better: compute exact S1A vs BG AUROC on eligible S1A + reviewed BG (7,628 seqs) OR rank by S1A mean activation / firing rate
    # Wait: computing exact S1A activations for seed 1001 on 3,059 S1A seqs gives us exact activation correlation!
    # To select the matched top-66 and top-488 S1A features in Random 32K seed 1001 fairly, let's rank by S1A firing frequency
    # minus background firing frequency? Even better: compute exact Random 32K seed 1001 on all 7,628 eligible sequences (takes ~12s on CPU!)
    # and take top-66 and top-488 by exact S1A AUROC!
    W_rand, R_s1a_max, R_s1a_mean = _compute_random32k_s1a_matrices_cpu(s1a_df, trial_140_ckpt, random_seed=1001)
    # Also compute background firing on 500 sampled BG sequences for fast S1A-selective ranking, OR rank by S1A mean activation!
    # Wait: even cleaner & strictly matched: rank Random 32K features by S1A firing frequency >= 0.50 & highest mean activation on S1A
    # vs a quick 512-BG sample so we pick true S1A-enriched Random 32K features (not generic ubiquitous features)!
    bg_sample_df = elig_df[bg_mask].sample(n=512, random_state=42).reset_index(drop=True)
    _, R_bg_max, _ = _compute_random32k_s1a_matrices_cpu(bg_sample_df, trial_140_ckpt, random_seed=1001)
    R_comb = sp.vstack([R_s1a_max, R_bg_max], format="csc")
    y_comb = np.concatenate([np.ones(len(s1a_df), dtype=np.int8), np.zeros(len(bg_sample_df), dtype=np.int8)])
    r_aucs, _ = _sparse_exact_auroc_auprc(R_comb, y_comb)
    r_aucs = np.nan_to_num(r_aucs, nan=0.5)
    rand_order = np.argsort(-r_aucs)
    R_s1a_max_csc = R_s1a_max.tocsc()
    R_s1a_mean_csc = R_s1a_mean.tocsc()

    for pname, k_top in [("random_32k_seed1001_top66_pool", 66), ("random_32k_seed1001_top488_pool", 488)]:
        fids = rand_order[:k_top]
        summ, sw, raw = analyze_candidate_pool_redundancy(
            pool_name=pname,
            pool_description=f"Untrained Random 32K TopK-32 (seed 1001) top-{k_top} S1A-associated features (control)",
            representation="random_32k_topk32_seed1001",
            W_dec_pool=W_rand[:, fids],
            X_s1a_max_pool=R_s1a_max_csc[:, fids].toarray(),
            X_s1a_mean_pool=R_s1a_mean_csc[:, fids].toarray(),
            s1a_clusters=s1a_clusters,
            thresholds=THRESHOLD_SWEEP,
        )
        summary_rows.append(summ)
        sweep_rows.extend(sw)
        for k_arr, arr in raw.items():
            npz_payload[f"{pname}__{k_arr}"] = arr
        print(
            f"  {pname}: M={summ['n_features']} | dec PR={summ['dec_participation_ratio']:.1f} (eRank={summ['dec_shannon_erank']:.1f}) | "
            f"act_clu PR={summ['act_clu_max_participation_ratio']:.1f} (eRank={summ['act_clu_max_shannon_erank']:.1f}) | "
            f"geom-vs-act rho={summ['geom_vs_act_clu_spearman_rho']:.3f}",
            flush=True,
        )

    red_summary_df = pd.DataFrame(summary_rows)
    red_sweep_df = pd.DataFrame(sweep_rows)
    red_summary_df.to_csv(summary_dir / "redundancy_structure.csv", index=False)
    red_sweep_df.to_csv(summary_dir / "redundancy_threshold_sweep.csv", index=False)
    np.savez_compressed(local_stage3 / "redundancy_pairwise_arrays.npz", **npz_payload)

    # ---- Task 3.2: Build Comparative Evidence Matrix ----
    print("[Stage 3.2] Building comparative_evidence_matrix.csv from canonical Stage 1-3 & historical CSVs...", flush=True)
    matrix_df = build_comparative_evidence_matrix(summary_dir=summary_dir, redundancy_summary_df=red_summary_df)
    matrix_df.to_csv(summary_dir / "comparative_evidence_matrix.csv", index=False)

    # Save Stage 3 manifest (preserving Stage 1 & Stage 2 manifests intact!)
    git_head, working_clean = _git_info()
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    wall_secs = round(time.perf_counter() - t0, 2)

    stage3_manifest = {
        "experiment": "trial_140_incremental_value_stage3",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "working_tree_clean": working_clean,
        "source_snapshot_id": ckpt_meta["checkpoint_sha256"],
        "checkpoint": ckpt_meta,
        "device": "cpu",
        "threshold_sweep": list(THRESHOLD_SWEEP),
        "no_predetermined_cluster_count": True,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "cli_invocation": "python -m experiments.incremental_interpretability.run_stage3_synthesis",
        "total_wall_seconds": wall_secs,
        "peak_rss_mb": peak_rss_mb,
        "reserved_368_confirmation_untouched": True,
        "outputs": {
            "summary_dir": str(summary_dir),
            "files": [
                "redundancy_structure.csv",
                "redundancy_threshold_sweep.csv",
                "comparative_evidence_matrix.csv",
                "preregistration_framework.md",
                "experiment_manifest_stage3.json",
            ],
        },
    }
    (summary_dir / "experiment_manifest_stage3.json").write_text(json.dumps(stage3_manifest, indent=2), encoding="utf-8")
    em_path = summary_dir / "experiment_manifest.json"
    if em_path.is_file():
        em = json.loads(em_path.read_text(encoding="utf-8"))
        em["stage3_manifest_path"] = str(summary_dir / "experiment_manifest_stage3.json")
        em["stage3_timestamp_utc"] = stage3_manifest["timestamp_utc"]
        em["stage3_total_wall_seconds"] = wall_secs
        em_path.write_text(json.dumps(em, indent=2), encoding="utf-8")

    print(f"Stage 3 analysis COMPLETE in {wall_secs}s (peak RSS {peak_rss_mb} MiB) -> {summary_dir}", flush=True)
    return stage3_manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/trial_140_incremental_value"))
    p.add_argument("--local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--discovery-local-dir", type=Path, default=Path("results/20261222/trial_140_feature_discovery"))
    args = p.parse_args()
    run_stage3(args.summary_dir, args.local_dir, args.discovery_local_dir)


if __name__ == "__main__":
    main()
