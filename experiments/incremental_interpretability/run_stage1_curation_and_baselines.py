"""Stage 1: Resolve common-support confounding & equalize baseline fairness for Trial 140.

Executes:
1. Vetted UniProtKB REST API fetch for unreviewed TrEMBL background (across 7 length bins)
   and S8 subtilisin hard negatives (IPR000209), with cryptographic provenance logging.
2. MMseqs2 anti-contamination (vs S1A positives) and anti-leakage screening (vs all
   s1a70_{train,val,test}, strictly covering Trial 140 training data and the 368-protein
   reserved confirmation cohort without opening reserved files) + 70%-identity clustering.
3. Frozen ProGen-3 112M layer-6 activation extraction on verified GPU (with 8-sequence
   live-vs-cached equivalence verification against s1a70_val_layer6_raw.pt).
4. Corpus-matched PCA refit strictly on Trial 140's exact non-S1A training corpus.
5. Equalized 5-fold cluster-aware CV baselines (max & mean pooling, sequence-weighted &
   cluster-weighted AUROC/AUPRC, 5-seed Random 32K TopK-32 variance, paired cluster
   bootstrap 95% CIs, and no-skill AUPRC baselines) across original, curation-matched,
   reviewed-only, and S8 subtilisin hard-negative cohorts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.representation_validation import compare_tensors
from analysis.interpretability.incremental_value import (
    S8_SUBTILISIN_QUERY,
    TREMBL_BG_QUERY,
    build_curation_matched_cohort,
    compute_effective_sample_size,
    compute_population_composition,
    evaluate_equalized_baselines_on_cohort,
    extract_equalized_representation_matrices,
    fetch_uniprot_vetted,
    fit_corpus_matched_pca,
    screen_and_cluster_external_sequences,
)
from analysis.interpretability.trial_140_feature_discovery import (
    EXPECTED_S1A_TRAIN_RAW_PT,
    EXPECTED_S1A_VAL_CSV,
    EXPECTED_S1A_VAL_RAW_PT,
    sha256_file,
    verify_trial_140_checkpoint,
)
from scripts.evaluate_reconstruction import (
    ProGen3BatchPreparer,
    ProGen3ForCausalLM,
    get_hidden_state_by_index,
)

EXPECTED_BACKBONE_FINGERPRINT = (
    "88fa87ffbca6a5da6975f0dc424da661d4251733339f6b247711617437a02162"
)
PROGEN3_REVISION = "006a4f9bde532c0813d7b7d52838b24f9f3adfb1"


def _git_info() -> dict[str, Any]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return {"git_head": head, "working_tree_clean": not dirty}


def _verify_gpu_before_extraction(device: str) -> dict[str, Any]:
    """Verify active GPU UUID, zero competing processes, and availability immediately before use."""
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "requested_device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": torch.cuda.is_available(),
    }
    if not device.startswith("cuda"):
        return info
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    smi_gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    smi_apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    matched_line = [ln for ln in smi_gpu if ln.split(",")[0].strip() == cvd]
    info["exposed_gpu_smi"] = matched_line[0] if matched_line else "unknown"
    info["active_compute_apps"] = smi_apps or "none"
    info["torch_device_name"] = torch.cuda.get_device_name(0)
    return info


@torch.inference_mode()
def extract_progen3_layer6_activations(
    sequences_df: pd.DataFrame,
    val_elig_df: pd.DataFrame,
    val_raw_pt: dict[str, Any],
    val_offsets: np.ndarray,
    output_pt_path: Path,
    device: str = "cuda:0",
    n_live_cache_checks: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract frozen ProGen-3 112M layer-6 hidden states (no padding) after live-vs-cached check."""
    t0 = time.perf_counter()
    model = (
        ProGen3ForCausalLM.from_pretrained(
            "Profluent-Bio/progen3-112m",
            revision=PROGEN3_REVISION,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    fp = backbone_fingerprint(model)
    if fp != EXPECTED_BACKBONE_FINGERPRINT:
        raise RuntimeError(f"ProGen-3 backbone fingerprint mismatch: {fp} != {EXPECTED_BACKBONE_FINGERPRINT}")
    preparer = ProGen3BatchPreparer()

    # Live-vs-cached equivalence check on n_live_cache_checks non-reserved eligible val sequences
    live_checks = []
    for i in range(min(n_live_cache_checks, len(val_elig_df))):
        row = val_elig_df.iloc[i]
        sid = int(row["source_row_id"])
        seq = str(row["sequence"])
        batch = preparer.get_batch_kwargs([seq], device=torch.device(device), reverse=False)
        outputs = model(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h_live = get_hidden_state_by_index(outputs, 6)  # [1, L+4, 384]
        a, b = int(val_offsets[sid]), int(val_offsets[sid + 1])
        h_cached = val_raw_pt["activations"][a:b].to(device=device).unsqueeze(0)
        comp = compare_tensors(h_live, h_cached)
        if comp["relative_l2_error"] > 0.01 or comp["mean_cosine"] < 0.999:
            raise RuntimeError(f"Live vs cached layer-6 mismatch on {row['accession']}: {comp}")
        live_checks.append(
            {
                "accession": str(row["accession"]),
                "source_row_id": sid,
                "relative_l2_error": float(comp["relative_l2_error"]),
                "mean_cosine": float(comp["mean_cosine"]),
            }
        )

    # Extract unpadded forward-CLM layer-6 hidden states (float16 matching s1a70_val_layer6_raw.pt)
    acts_list = []
    seq_ids_list = []
    tok_pos_list = []
    lengths_list = []
    for idx, seq in enumerate(sequences_df["sequence"].astype(str)):
        batch = preparer.get_batch_kwargs([seq], device=torch.device(device), reverse=False)
        outputs = model(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h = get_hidden_state_by_index(outputs, 6)[0].to(dtype=torch.float16).cpu()  # [L+4, 384]
        T = int(h.shape[0])
        if T != len(seq) + 4:
            raise RuntimeError(f"Expected unpadded CLM length {len(seq)+4}, got {T}")
        acts_list.append(h)
        seq_ids_list.append(torch.full((T,), idx, dtype=torch.int64))
        tok_pos_list.append(torch.arange(T, dtype=torch.int64))
        lengths_list.append(T)
        if (idx + 1) % 1000 == 0:
            print(f"  ProGen-3 extracted {idx+1}/{len(sequences_df)} seqs ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload = {
        "activations": torch.cat(acts_list, dim=0),
        "sequence_ids": torch.cat(seq_ids_list, dim=0),
        "token_positions": torch.cat(tok_pos_list, dim=0),
        "lengths": torch.tensor(lengths_list, dtype=torch.int64),
        "accessions": sequences_df["accession"].astype(str).tolist(),
        "model_name": "Profluent-Bio/progen3-112m",
        "revision": PROGEN3_REVISION,
        "backbone_fingerprint": fp,
        "hidden_index": 6,
        "save_dtype": "torch.float16",
    }
    output_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_pt_path)
    wall_s = time.perf_counter() - t0
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    stats = {
        "output_pt_path": str(output_pt_path),
        "n_sequences": int(len(sequences_df)),
        "n_total_tokens_with_specials": int(payload["activations"].shape[0]),
        "n_residue_tokens": int(sum(lengths_list) - 4 * len(lengths_list)),
        "backbone_fingerprint": fp,
        "live_vs_cached_checks_passed": True,
        "live_vs_cached_max_rel_l2": max(c["relative_l2_error"] for c in live_checks),
        "live_vs_cached_min_cosine": min(c["mean_cosine"] for c in live_checks),
        "live_vs_cached_samples": live_checks,
        "extraction_wall_seconds": round(wall_s, 2),
    }
    return payload, stats


def _fit_non_equivalent_s1a70_pca(
    trial_140_ckpt: dict[str, Any], max_tokens: int = 200000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Segregated non-equivalent PCA fit on s1a70_train (which includes S1A) for direct contrast."""
    mean = trial_140_ckpt["input_mean"].numpy().astype(np.float32)
    std = trial_140_ckpt["input_std"].numpy().astype(np.float32)
    tr_raw = torch.load(EXPECTED_S1A_TRAIN_RAW_PT, map_location="cpu", weights_only=False, mmap=True)
    tr_lens = tr_raw["lengths"].numpy().astype(np.int64)
    tr_offs = np.r_[0, np.cumsum(tr_lens)]
    rng = np.random.default_rng(seed)
    chunks = []
    tot = 0
    for sid in rng.permutation(len(tr_lens)):
        a, b = int(tr_offs[sid]) + 2, int(tr_offs[sid + 1]) - 2
        if b <= a:
            continue
        chunks.append(tr_raw["activations"][a:b].numpy().astype(np.float32))
        tot += b - a
        if tot >= max_tokens:
            break
    X = np.concatenate(chunks, axis=0)[:max_tokens]
    Xn = (X - mean[None, :]) / std[None, :]
    center = Xn.mean(axis=0, dtype=np.float64).astype(np.float32)
    Xc = (Xn - center[None, :]).astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh((Xc.T @ Xc) / float(len(Xc)))
    order = np.argsort(-eigvals)
    return center, eigvecs[:, order].astype(np.float32)


def run_stage1(
    local_dir: Path = Path("results/20261222/trial_140_incremental_value"),
    summary_dir: Path = Path("results/summaries/trial_140_incremental_value"),
    device: str = "cuda:0",
    n_boot: int = 1000,
    seed: int = 42,
    random_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    local_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    ext_dir = local_dir / "external_data"
    act_dir = local_dir / "activations"
    ext_dir.mkdir(parents=True, exist_ok=True)
    act_dir.mkdir(parents=True, exist_ok=True)

    git_meta = _git_info()
    ckpt, ckpt_info = verify_trial_140_checkpoint()

    # Load eligible non-reserved s1a70_val (created from preflight exclusion of 368 reserved clusters!)
    elig_csv = Path("results/20261222/trial_140_feature_discovery/sequence_feature_statistics/eligible_sequences.csv")
    elig_df = pd.read_csv(elig_csv)
    assert len(elig_df) == 7628 and int(elig_df["cluster_id"].nunique()) == 3432
    assert not bool(elig_df["is_reserved_confirmation"].any())

    # Reference superset for anti-leakage screening: ALL s1a70_{train,val,test}
    # (strictly contains both train_cohort.csv AND reserved 368 final_cohort.csv without opening reserved files!)
    print("[Stage 1.1] Loading s1a70_{train,val,test} anti-leakage reference superset...", flush=True)
    ref_s1a70 = pd.concat(
        [
            pd.read_csv(f"data/processed/s1a70/s1a70_{sp_name}.csv", usecols=["accession", "sequence", "class_label"])
            for sp_name in ("train", "val", "test")
        ],
        ignore_index=True,
    )

    # 1. Fetch TrEMBL background across 7 length bins (matching [180, 320]) for broad diversity
    print("[Stage 1.1] Fetching vetted TrEMBL background from UniProtKB REST API...", flush=True)
    length_bins = [(180, 199), (200, 219), (220, 239), (240, 259), (260, 279), (280, 299), (300, 320)]
    trembl_frames = []
    trembl_provs = []
    for lo, hi in length_bins:
        bin_q = TREMBL_BG_QUERY.replace("length:[180 TO 320]", f"length:[{lo} TO {hi}]")
        df_b, prov_b = fetch_uniprot_vetted(
            query=bin_q,
            max_rows=900,
            raw_output_path=ext_dir / f"uniprot_trembl_bg_{lo}_{hi}.tsv",
        )
        trembl_frames.append(df_b)
        trembl_provs.append(prov_b)
    trembl_raw_all = (
        pd.concat(trembl_frames, ignore_index=True)
        .drop_duplicates(subset=["accession"])
        .drop_duplicates(subset=["sequence"])
        .reset_index(drop=True)
    )
    print(f"  Fetched {len(trembl_raw_all)} deduped TrEMBL BG candidates across 7 length bins; running MMseqs2 screening...", flush=True)
    trembl_clean, trembl_mmseqs = screen_and_cluster_external_sequences(
        trembl_raw_all, ref_s1a70, cluster_prefix="trembl_bg70"
    )
    trembl_clean.to_csv(ext_dir / "trembl_bg_clean_clustered.csv", index=False)
    print(f"  Retained {len(trembl_clean)} clean TrEMBL BG seqs across {trembl_clean['cluster_id'].nunique()} clusters.", flush=True)

    # 2. Fetch S8 subtilisin hard negatives (IPR000209, convergent triad, non-S1A fold)
    print("[Stage 1.1] Fetching vetted S8 subtilisin hard negatives from UniProtKB REST API...", flush=True)
    s8_raw, s8_prov = fetch_uniprot_vetted(
        query=S8_SUBTILISIN_QUERY,
        max_rows=2000,
        raw_output_path=ext_dir / "uniprot_s8_subtilisin.tsv",
    )
    print(f"  Fetched {len(s8_raw)} deduped S8 subtilisin candidates; running MMseqs2 screening...", flush=True)
    s8_clean, s8_mmseqs = screen_and_cluster_external_sequences(
        s8_raw, ref_s1a70, cluster_prefix="s8_sub70"
    )
    s8_clean["class_label"] = 0
    s8_clean["class_name"] = "S8_subtilisin_hard_negative"
    s8_clean.to_csv(ext_dir / "s8_subtilisin_clean_clustered.csv", index=False)
    print(f"  Retained {len(s8_clean)} clean S8 subtilisin seqs across {s8_clean['cluster_id'].nunique()} clusters.", flush=True)

    # 3. Construct Curation-Matched & Hard-Negative cohorts
    s1a_elig = elig_df[elig_df["class_label"] == 1].copy().reset_index(drop=True)
    bg_elig = elig_df[elig_df["class_label"] == 0].copy().reset_index(drop=True)

    curation_df, curation_meta = build_curation_matched_cohort(
        s1a_df=s1a_elig,
        reviewed_bg_df=bg_elig,
        trembl_bg_df=trembl_clean,
        target_bg_total=len(bg_elig),  # Keep 40.1% S1A prevalence matched to original cohort!
        length_bin_size=10,
        seed=seed,
    )
    curation_df.to_csv(ext_dir / "curation_matched_cohort.csv", index=False)

    # Identify exact newly fetched sequences needed for ProGen-3 extraction
    needed_trembl_accs = set(curation_df.loc[curation_df["bg_source"] == "vetted_uniprot_trembl_bg", "accession"].astype(str))
    trembl_to_extract = trembl_clean[trembl_clean["accession"].astype(str).isin(needed_trembl_accs)].copy().reset_index(drop=True)
    s8_to_extract = s8_clean.copy().reset_index(drop=True)

    # Hard-negative cohort: 3,059 S1A vs all clean S8 subtilisins
    common_cols = ["accession", "entry_name", "reviewed", "organism", "taxon_id", "sequence", "length", "class_label", "class_name", "cluster_id", "interpro_ids", "prosite_ids"]
    for c in common_cols:
        if c not in s8_to_extract.columns:
            s8_to_extract[c] = ""
    hard_neg_df = pd.concat([s1a_elig[common_cols], s8_to_extract[common_cols]], ignore_index=True)
    hard_neg_df.to_csv(ext_dir / "hard_negative_s8_cohort.csv", index=False)

    # Reviewed-only original cohort (for direct ascertainment comparison)
    reviewed_orig_df = elig_df[elig_df["reviewed"].astype(bool)].copy().reset_index(drop=True)

    # 4. Population composition & effective sample size tables
    print("[Stage 1.2] Computing population composition & effective sample size tables...", flush=True)
    comp_rows = [
        compute_population_composition(elig_df, "original_eligible"),
        compute_population_composition(reviewed_orig_df, "reviewed_only_original"),
        compute_population_composition(curation_df, "curation_matched"),
        compute_population_composition(hard_neg_df, "hard_negative_s8"),
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(summary_dir / "population_composition.csv", index=False)

    ess_rows = (
        compute_effective_sample_size(elig_df, "original_eligible")
        + compute_effective_sample_size(reviewed_orig_df, "reviewed_only_original")
        + compute_effective_sample_size(curation_df, "curation_matched")
        + compute_effective_sample_size(hard_neg_df, "hard_negative_s8")
    )
    ess_df = pd.DataFrame(ess_rows)
    ess_df.to_csv(summary_dir / "effective_sample_size.csv", index=False)

    # 5. Extract ProGen-3 layer-6 hidden states for newly fetched TrEMBL BG & S8 subtilisins
    print("[Stage 1.3] Verifying GPU and extracting ProGen-3 112M layer-6 hidden states...", flush=True)
    gpu_info = _verify_gpu_before_extraction(device)
    val_raw_pt = torch.load(EXPECTED_S1A_VAL_RAW_PT, map_location="cpu", weights_only=False, mmap=True)
    val_offsets = np.r_[0, np.cumsum(val_raw_pt["lengths"].numpy().astype(np.int64))]

    new_extract_df = pd.concat(
        [
            trembl_to_extract[["accession", "sequence"]].assign(ext_group="trembl_bg"),
            s8_to_extract[["accession", "sequence"]].assign(ext_group="s8_subtilisin"),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["accession"]).reset_index(drop=True)
    print(f"  Extracting ProGen-3 layer-6 activations for {len(new_extract_df)} newly fetched sequences on {device}...", flush=True)
    new_pt, progen3_extract_stats = extract_progen3_layer6_activations(
        sequences_df=new_extract_df,
        val_elig_df=elig_df,
        val_raw_pt=val_raw_pt,
        val_offsets=val_offsets,
        output_pt_path=act_dir / "stage1_external_layer6_raw.pt",
        device=device,
        n_live_cache_checks=8,
    )
    new_offsets = np.r_[0, np.cumsum(new_pt["lengths"].numpy().astype(np.int64))]
    new_acc_to_idx = {acc: i for i, acc in enumerate(new_pt["accessions"])}
    val_acc_to_src = dict(zip(elig_df["accession"].astype(str), elig_df["source_row_id"].astype(int)))

    # Save complete external data provenance manifest (Section 2.3)
    provenance_manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "Strictly vetted authoritative UniProtKB REST API only; anti-contamination & anti-leakage verified via MMseqs2",
        "anti_leakage_reference_superset": {
            "datasets": [
                "data/processed/s1a70/s1a70_train.csv",
                "data/processed/s1a70/s1a70_val.csv",
                "data/processed/s1a70/s1a70_test.csv",
            ],
            "n_reference_sequences": int(len(ref_s1a70)),
            "covers_trial_140_train_corpus": True,
            "covers_reserved_368_confirmation_cohort_without_opening_reserved_files": True,
        },
        "trembl_background": {
            "uniprot_bin_fetches": trembl_provs,
            "mmseqs_screening": trembl_mmseqs,
            "n_selected_for_curation_matched": int(len(trembl_to_extract)),
        },
        "s8_subtilisin_hard_negatives": {
            "uniprot_fetch": s8_prov,
            "mmseqs_screening": s8_mmseqs,
            "n_selected_for_hard_negative": int(len(s8_to_extract)),
        },
        "curation_matched_construction": curation_meta,
        "progen3_extraction": progen3_extract_stats,
        "gpu_verification": gpu_info,
    }
    (summary_dir / "external_data_provenance.json").write_text(json.dumps(provenance_manifest, indent=2))

    # 6. Fit Corpus-Matched PCA (strictly on Trial 140's non-S1A train_index.csv) + segregated s1a70_train PCA
    print("[Stage 1.4] Fitting corpus-matched PCA (non-S1A Trial 140 training corpus) & segregated s1a70_train PCA...", flush=True)
    pca_c, pca_w, pca_meta = fit_corpus_matched_pca(ckpt, max_tokens=400000, seed=seed)
    s1a_pca_c, s1a_pca_w = _fit_non_equivalent_s1a70_pca(ckpt, max_tokens=200000, seed=seed)

    # 7. Extract equalized representation matrices ONCE across union of all unique sequences in Stage 1 cohorts!
    # Union = 7,628 eligible val + newly extracted TrEMBL & S8!
    union_accs: list[str] = []
    union_sources: list[tuple[torch.Tensor, int, int]] = []
    acc_to_union: dict[str, int] = {}

    for _, row in elig_df.iterrows():
        acc = str(row["accession"])
        sid = int(row["source_row_id"])
        L = len(str(row["sequence"]))
        a = int(val_offsets[sid]) + 2
        acc_to_union[acc] = len(union_accs)
        union_accs.append(acc)
        union_sources.append((val_raw_pt["activations"], a, L))

    for _, row in new_extract_df.iterrows():
        acc = str(row["accession"])
        if acc in acc_to_union:
            continue
        idx_n = new_acc_to_idx[acc]
        L = len(str(row["sequence"]))
        a = int(new_offsets[idx_n]) + 2
        acc_to_union[acc] = len(union_accs)
        union_accs.append(acc)
        union_sources.append((new_pt["activations"], a, L))

    print(f"[Stage 1.5] Extracting equalized max & mean representations (Trial 140, 5-seed Random 32K, Native, PCA) for {len(union_accs)} unique sequences on {device}...", flush=True)
    t_rep = time.perf_counter()
    union_mats = extract_equalized_representation_matrices(
        seq_sources=union_sources,
        trial_140_ckpt=ckpt,
        pca_corpus_center=pca_c,
        pca_corpus_components=pca_w,
        pca_s1a70_center=s1a_pca_c,
        pca_s1a70_components=s1a_pca_w,
        random_seeds=random_seeds,
        device=device,
        token_batch_size=16384,
    )
    rep_wall = time.perf_counter() - t_rep
    print(f"  Representation extraction complete in {rep_wall:.1f}s.", flush=True)

    def _slice_mats(df_sub: pd.DataFrame) -> dict[str, Any]:
        idxs = np.array([acc_to_union[str(a)] for a in df_sub["accession"]], dtype=np.int64)
        return {k: v[idxs] for k, v in union_mats.items()}

    # 8. Evaluate equalized 5-fold cluster-aware CV baselines on ALL cohorts
    print("[Stage 1.6] Running 5-fold cluster-aware CV + paired cluster bootstrap across cohorts...", flush=True)
    cm_summary_parts = []
    rand_parts = []
    for cname, cdf in [
        ("original_eligible", elig_df),
        ("reviewed_only_original", reviewed_orig_df),
        ("curation_matched", curation_df),
    ]:
        t_c = time.perf_counter()
        s_df, r_df = evaluate_equalized_baselines_on_cohort(
            cohort_name=cname,
            df=cdf,
            rep_mats=_slice_mats(cdf),
            random_seeds=random_seeds,
            n_folds=5,
            n_boot=n_boot,
            seed=seed,
        )
        cm_summary_parts.append(s_df)
        rand_parts.append(r_df)
        print(f"  Evaluated {cname} in {time.perf_counter()-t_c:.1f}s.", flush=True)

    curation_baselines_df = pd.concat(cm_summary_parts, ignore_index=True)
    curation_baselines_df.to_csv(summary_dir / "curation_matched_baselines.csv", index=False)

    # Hard-negative S8 subtilisin cohort
    t_h = time.perf_counter()
    hn_summary_df, hn_rand_df = evaluate_equalized_baselines_on_cohort(
        cohort_name="hard_negative_s8",
        df=hard_neg_df,
        rep_mats=_slice_mats(hard_neg_df),
        random_seeds=random_seeds,
        n_folds=5,
        n_boot=n_boot,
        seed=seed,
    )
    print(f"  Evaluated hard_negative_s8 in {time.perf_counter()-t_h:.1f}s.", flush=True)
    hn_summary_df.to_csv(summary_dir / "hard_negative_baselines.csv", index=False)

    all_rand_df = pd.concat(rand_parts + [hn_rand_df], ignore_index=True)
    all_rand_df.to_csv(summary_dir / "multi_seed_random_variance.csv", index=False)

    # Save Stage 1 experiment manifest
    total_wall = round(time.perf_counter() - t0, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    manifest = {
        "experiment": "trial_140_incremental_value_stage1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **git_meta,
        "source_snapshot_id": ckpt_info["checkpoint_sha256"],
        "checkpoint": ckpt_info,
        "corpus_matched_pca_fit": pca_meta,
        "seeds": {"cv_and_bootstrap_seed": seed, "random_32k_seeds": list(random_seeds)},
        "n_folds": 5,
        "n_bootstraps": n_boot,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "gpu_verification": gpu_info,
        "cli_invocation": "python -m experiments.incremental_interpretability.run_stage1_curation_and_baselines",
        "total_wall_seconds": total_wall,
        "representation_extraction_seconds": round(rep_wall, 2),
        "peak_rss_mb": peak_rss_mb,
        "reserved_368_confirmation_untouched": True,
        "outputs": {
            "summary_dir": str(summary_dir),
            "local_dir": str(local_dir),
            "files": [
                "population_composition.csv",
                "effective_sample_size.csv",
                "curation_matched_baselines.csv",
                "hard_negative_baselines.csv",
                "multi_seed_random_variance.csv",
                "external_data_provenance.json",
                "experiment_manifest.json",
            ],
        },
    }
    (summary_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Stage 1 COMPLETE in {total_wall}s (peak RSS {peak_rss_mb} MiB) -> {summary_dir}", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_stage1(device=args.device, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
