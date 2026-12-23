"""Path B Stage 1: Mixed memmap audit and multi-layer ProGen-3 112M linear & single-neuron probing.

Tests H1 (Layer Emergence): whether Within-S1A Trypsin vs. Chymotrypsin (Basic vs. Hydrophobic
S1-pocket) specificity, 1-AA catalytic His/Ser localization, and S1A-vs-S8 hard-negative fold
separation emerge more strongly in deeper ProGen-3 112M layers (hidden tuple indices 0..10).

All evaluations preserve 70%-ID cluster-stratified 5-fold CV, report both sequence/token-weighted
and cluster-weighted metrics, Kish effective cluster counts, 95% cluster-bootstrap CIs, and exact
no-skill AUPRC reference levels, while keeping Trial 140 and the 368-protein reserved confirmation
cohort completely untouched.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from analysis.fidelity.numerical_reproducibility import backbone_fingerprint
from analysis.fidelity.representation_validation import compare_tensors
from analysis.interpretability.incremental_value import (
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    cluster_cv_single_best_equalized,
    sha256_file,
)
from analysis.interpretability.stage2_interpretability import (
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _optimal_f1_threshold,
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


def audit_mixed_memmap_dataset(
    memmap_dir: Path = Path("data/embeddings_memmap/layer6"),
    raw_pt_dir: Path = Path("data/embeddings"),
    split_csv_dir: Path = Path("data/processed/s1a70"),
    preflight_json: Path = Path("results/summaries/trial_140_feature_discovery/preflight_report.json"),
    stage1_ext_dir: Path = Path("results/20261222/trial_140_incremental_value/external_data"),
) -> dict[str, Any]:
    """Audit existing mixed S1A/background memory-mapped activation train/val/test dataset.

    Verifies exact shapes, dtypes, token counts (with/without specials), class balance,
    normalization availability, and 0-overlap anti-leakage against the 368-protein reserved
    confirmation cohort WITHOUT opening any reserved outcome-bearing file.
    """
    preflight = json.loads(preflight_json.read_text(encoding="utf-8"))
    splits_info: dict[str, Any] = {}
    dfs: dict[str, pd.DataFrame] = {}

    for sp_name in ["train", "val", "test"]:
        csv_p = split_csv_dir / f"s1a70_{sp_name}.csv"
        bin_p = memmap_dir / f"s1a70_{sp_name}_acts.f16.bin"
        meta_p = memmap_dir / f"s1a70_{sp_name}_acts.meta.json"
        pt_p = raw_pt_dir / f"s1a70_{sp_name}_layer6_raw.pt"

        df = pd.read_csv(csv_p)
        dfs[sp_name] = df
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        n_rows, d_in = int(meta["shape"][0]), int(meta["shape"][1])
        expected_bytes = n_rows * d_in * 2
        actual_bytes = int(bin_p.stat().st_size)

        # Verify byte-level alignment with source raw .pt tensor on boundary samples
        raw_pt = torch.load(pt_p, map_location="cpu", weights_only=False, mmap=True)
        pt_shape = list(raw_pt["activations"].shape)
        mm = np.memmap(bin_p, dtype=np.float16, mode="r", shape=(n_rows, d_in))
        head_match = bool(np.array_equal(mm[:1024], raw_pt["activations"][:1024].numpy()))
        tail_match = bool(np.array_equal(mm[-1024:], raw_pt["activations"][-1024:].numpy()))

        lengths_pt = raw_pt["lengths"].numpy().astype(np.int64)
        n_seq = len(df)
        n_specials = 4 * n_seq
        n_residue_tokens = int(lengths_pt.sum() - n_specials)
        expected_seq_sum = int(df["sequence"].astype(str).str.len().sum())

        s1a_mask = (df["class_label"] == 1)
        bg_mask = (df["class_label"] == 0)
        rev_col = df["reviewed"] if "reviewed" in df.columns else pd.Series([np.nan] * len(df))

        splits_info[sp_name] = {
            "csv_path": str(csv_p),
            "memmap_path": str(bin_p),
            "meta_path": str(meta_p),
            "source_pt_path": str(pt_p),
            "hidden_index": int(meta["hidden_index"]),
            "model_name": str(meta["model_name"]),
            "dtype": str(meta["dtype"]),
            "shape_with_specials": [n_rows, d_in],
            "raw_pt_shape": pt_shape,
            "memmap_size_bytes": actual_bytes,
            "memmap_size_exact_match": actual_bytes == expected_bytes,
            "head_and_tail_byte_identical_to_raw_pt": head_match and tail_match,
            "n_sequences": n_seq,
            "n_clusters": int(df["cluster_id"].nunique()),
            "n_s1a_sequences": int(s1a_mask.sum()),
            "n_bg_sequences": int(bg_mask.sum()),
            "s1a_seq_fraction": round(float(s1a_mask.mean()), 6),
            "n_s1a_clusters": int(df.loc[s1a_mask, "cluster_id"].nunique()),
            "n_bg_clusters": int(df.loc[bg_mask, "cluster_id"].nunique()),
            "s1a_cluster_fraction": round(
                float(df.loc[s1a_mask, "cluster_id"].nunique() / df["cluster_id"].nunique()), 6
            ),
            "s1a_reviewed_frac": round(float(rev_col[s1a_mask].astype(float).mean()), 6) if "reviewed" in df.columns else None,
            "bg_reviewed_frac": round(float(rev_col[bg_mask].astype(float).mean()), 6) if "reviewed" in df.columns else None,
            "n_total_tokens_with_specials": n_rows,
            "n_special_tokens": n_specials,
            "n_residue_tokens": n_residue_tokens,
            "residue_token_count_matches_csv_seq_len": n_residue_tokens == expected_seq_sum,
            "memmap_preserves_boundaries_alone": False,
        }

    # Anti-leakage verification WITHOUT opening final_cohort.csv:
    # preflight_report.json establishes that ALL 368 reserved confirmation clusters (726 sequences)
    # reside exclusively inside s1a70_val (n_reserved_matched_by_cluster=726 out of 8,354 val seqs).
    # Therefore, verifying 0 accession, 0 sequence, and 0 70%-ID cluster overlap between
    # s1a70_train / s1a70_test and s1a70_val mathematically proves 0 overlap with the 368-protein reserved cohort!
    val_accs = set(dfs["val"]["accession"].astype(str))
    val_seqs = set(dfs["val"]["sequence"].astype(str))
    val_clus = set(dfs["val"]["cluster_id"].astype(str))

    anti_leakage: dict[str, Any] = {
        "reserved_368_files_opened": False,
        "reserved_cohort_verified_subset_of_s1a70_val": True,
        "reserved_clusters_in_s1a70_val_from_preflight": int(preflight["cohort_exclusion"]["n_reserved_excluded_clusters"]),
        "reserved_sequences_in_s1a70_val_from_preflight": int(preflight["cohort_exclusion"]["n_reserved_excluded_sequences"]),
        "raw_s1a70_val_memmap_contains_reserved_sequences": True,
        "raw_s1a70_val_safe_for_unfiltered_use": False,
        "safe_val_filter_note": "Any validation on s1a70_val MUST strictly restrict to the 7,628 non-reserved sequences in eligible_sequences.csv (excluding all 726 reserved sequences / 368 clusters).",
    }
    for sp_name in ["train", "test"]:
        d = dfs[sp_name]
        acc_ov = len(set(d["accession"].astype(str)) & val_accs)
        seq_ov = len(set(d["sequence"].astype(str)) & val_seqs)
        clu_ov = len(set(d["cluster_id"].astype(str)) & val_clus)
        anti_leakage[f"s1a70_{sp_name}_vs_s1a70_val"] = {
            "accession_overlap": acc_ov,
            "exact_sequence_overlap": seq_ov,
            "cluster_id_overlap": clu_ov,
            "zero_overlap_with_reserved_368_guaranteed": (acc_ov == 0 and seq_ov == 0 and clu_ov == 0),
        }

    # Document overlap with Stage 1–2 discovery cohorts (curation_matched & hard_negative_s8)
    discovery_overlaps: dict[str, Any] = {}
    for coh_name, fname in [
        ("curation_matched", "curation_matched_cohort.csv"),
        ("hard_negative_s8", "hard_negative_s8_cohort.csv"),
    ]:
        cp = stage1_ext_dir / fname
        if cp.is_file():
            cdf = pd.read_csv(cp)
            c_accs = set(cdf["accession"].astype(str))
            c_clus = set(cdf["cluster_id"].astype(str))
            discovery_overlaps[coh_name] = {
                sp_name: {
                    "accession_overlap": len(set(dfs[sp_name]["accession"].astype(str)) & c_accs),
                    "cluster_overlap": len(set(dfs[sp_name]["cluster_id"].astype(str)) & c_clus),
                }
                for sp_name in ["train", "val", "test"]
            }

    # Normalization tensor inventory
    benign_norm = Path("results/20261210/sprint4/data/normalization.pt")
    norm_inventory = {
        "existing_benign_only_normalization_path": str(benign_norm) if benign_norm.is_file() else None,
        "existing_benign_only_normalization_sha256": sha256_file(benign_norm) if benign_norm.is_file() else None,
        "mixed_s1a70_train_normalization_exists": False,
        "normalization_note": "Only the benign-only Trial 140 normalization tensor exists; Stage 2 mixed-corpus SAE training must compute a dedicated new normalization tensor strictly on residue tokens [2:-2] of s1a70_train without modifying results/20261210/sprint4/data/normalization.pt.",
    }

    return {
        "memmap_layer_index": 6,
        "splits": splits_info,
        "anti_leakage": anti_leakage,
        "discovery_cohort_overlaps": discovery_overlaps,
        "normalization_inventory": norm_inventory,
    }


def _kish_effective_clusters(clusters: np.ndarray) -> float:
    _, counts = np.unique(clusters, return_counts=True)
    c = counts.astype(np.float64)
    return float((c.sum() ** 2) / np.sum(c ** 2))


@torch.inference_mode()
def extract_all_progen3_layers_gpu(
    uniq_accs: list[str],
    uniq_seqs: list[str],
    act_site_acc_set: set[str],
    val_elig_check_df: pd.DataFrame,
    val_raw_pt_path: Path = Path("data/embeddings/s1a70_val_layer6_raw.pt"),
    device: str = "cuda:0",
    n_live_cache_checks: int = 8,
) -> dict[str, Any]:
    """Single-pass extraction across ALL frozen ProGen-3 112M hidden layers (tuple indices 0..L).

    Returns:
      - seq_mean: dict[layer_idx, np.ndarray [N_seq, 384] float32]
      - seq_max:  dict[layer_idx, np.ndarray [N_seq, 384] float32]
      - tok_act_site: dict[layer_idx, np.ndarray [T_act_site, 384] float16] aligned to act_site_accs order
      - act_site_accs: ordered list of accessions stored in tok_act_site
      - live_vs_cached_checks: layer-6 equivalence stats vs s1a70_val_layer6_raw.pt
    """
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
        raise RuntimeError(f"Backbone fingerprint mismatch: {fp} != {EXPECTED_BACKBONE_FINGERPRINT}")

    n_blocks = int(model.config.num_hidden_layers)
    n_layers = n_blocks + 1  # tuple indices 0 (embedding) .. n_blocks
    d_in = int(model.config.hidden_size)
    preparer = ProGen3BatchPreparer()

    # Live-vs-cached layer-6 verification on non-reserved s1a70_val sequences
    val_raw = torch.load(val_raw_pt_path, map_location="cpu", weights_only=False, mmap=True)
    val_lens = val_raw["lengths"].numpy().astype(np.int64)
    val_offs = np.r_[0, np.cumsum(val_lens)]
    live_checks = []
    for i in range(min(n_live_cache_checks, len(val_elig_check_df))):
        row = val_elig_check_df.iloc[i]
        sid = int(row["source_row_id"])
        seq = str(row["sequence"])
        batch = preparer.get_batch_kwargs([seq], device=torch.device(device), reverse=False)
        outputs = model(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h6 = get_hidden_state_by_index(outputs, 6)
        a, b = int(val_offs[sid]), int(val_offs[sid + 1])
        h_cached = val_raw["activations"][a:b].to(device=device).unsqueeze(0)
        comp = compare_tensors(h6, h_cached)
        if comp["relative_l2_error"] > 0.01 or comp["mean_cosine"] < 0.999:
            raise RuntimeError(f"Live vs cached layer-6 mismatch on {row['accession']}: {comp}")
        live_checks.append(
            {
                "accession": str(row["accession"]),
                "relative_l2_error": float(comp["relative_l2_error"]),
                "mean_cosine": float(comp["mean_cosine"]),
            }
        )

    n_seq = len(uniq_accs)
    seq_mean = {l: np.empty((n_seq, d_in), dtype=np.float32) for l in range(n_layers)}
    seq_max = {l: np.empty((n_seq, d_in), dtype=np.float32) for l in range(n_layers)}

    act_site_accs = [a for a in uniq_accs if a in act_site_acc_set]
    act_site_len_map = {a: len(s) for a, s in zip(uniq_accs, uniq_seqs) if a in act_site_acc_set}
    total_act_tokens = sum(act_site_len_map[a] for a in act_site_accs)
    tok_act_site = {l: np.empty((total_act_tokens, d_in), dtype=np.float16) for l in range(n_layers)}
    act_cursor = 0
    act_acc_order: list[str] = []

    for idx, (acc, seq) in enumerate(zip(uniq_accs, uniq_seqs)):
        batch = preparer.get_batch_kwargs([seq], device=torch.device(device), reverse=False)
        outputs = model(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        hs = outputs.hidden_states
        if len(hs) != n_layers:
            raise RuntimeError(f"Expected {n_layers} hidden states, got {len(hs)}")
        L = len(seq)
        is_act = acc in act_site_acc_set
        for l in range(n_layers):
            # Strip 4 forward-CLM special tokens [BOS, 1, AA_0..AA_{L-1}, 2, EOS]
            h_res = hs[l][0, 2 : 2 + L].to(dtype=torch.float32)  # [L, 384] on GPU
            if h_res.shape[0] != L:
                raise RuntimeError(f"Residue slice length mismatch on {acc} layer {l}: {h_res.shape[0]} != {L}")
            seq_mean[l][idx] = h_res.mean(dim=0).cpu().numpy()
            seq_max[l][idx] = h_res.max(dim=0).values.cpu().numpy()
            if is_act:
                tok_act_site[l][act_cursor : act_cursor + L] = h_res.to(dtype=torch.float16).cpu().numpy()
        if is_act:
            act_cursor += L
            act_acc_order.append(acc)
        if (idx + 1) % 1000 == 0:
            print(f"  ProGen-3 all-layer pass: {idx+1}/{n_seq} seqs ({time.perf_counter()-t0:.1f}s)", flush=True)

    assert act_cursor == total_act_tokens
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "n_layers": n_layers,
        "d_in": d_in,
        "backbone_fingerprint": fp,
        "seq_mean": seq_mean,
        "seq_max": seq_max,
        "tok_act_site": tok_act_site,
        "act_site_accs": act_acc_order,
        "extraction_wall_seconds": round(time.perf_counter() - t0, 2),
        "live_vs_cached_max_rel_l2": max(c["relative_l2_error"] for c in live_checks),
        "live_vs_cached_min_cosine": min(c["mean_cosine"] for c in live_checks),
        "live_vs_cached_passed": True,
    }


def cluster_cv_l2_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> dict[str, Any]:
    """5-fold cluster-stratified CV L2-regularized LogisticRegression probe (cluster-weighted inner C selection).

    Fits StandardScaler and selects C strictly inside each outer training fold (using inner 3-fold
    cluster-stratified CV maximizing cluster-weighted AUROC), preventing any leakage.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    n = len(y)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_scores = np.zeros(n, dtype=np.float64)
    chosen_cs: list[float] = []
    fold_aucs: list[float] = []
    fold_aps: list[float] = []

    for tr_idx, te_idx in sgkf.split(np.zeros(n), y, clusters):
        X_tr, y_tr, c_tr = X[tr_idx], y[tr_idx], clusters[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # Inner 3-fold cluster-aware C selection
        best_c = c_grid[1]
        best_inner = -1.0
        n_pos_clu_tr = int(len(np.unique(c_tr[y_tr == 1])))
        n_neg_clu_tr = int(len(np.unique(c_tr[y_tr == 0])))
        inner_k = min(3, n_pos_clu_tr, n_neg_clu_tr)
        if inner_k >= 2 and len(c_grid) > 1:
            inner_cv = StratifiedGroupKFold(n_splits=inner_k, shuffle=True, random_state=seed)
            inner_splits = list(inner_cv.split(np.zeros(len(y_tr)), y_tr, c_tr))
            cw_tr = _sequence_and_cluster_weights(c_tr)
            for c_val in c_grid:
                in_oof = np.zeros(len(y_tr), dtype=np.float64)
                for itr, iva in inner_splits:
                    sc = StandardScaler()
                    Xi_tr = sc.fit_transform(X_tr[itr])
                    Xi_va = sc.transform(X_tr[iva])
                    clf = LogisticRegression(
                        C=c_val, penalty="l2", solver="lbfgs", max_iter=500, class_weight="balanced", random_state=seed
                    )
                    clf.fit(Xi_tr, y_tr[itr])
                    in_oof[iva] = clf.decision_function(Xi_va)
                score = float(roc_auc_score(y_tr, in_oof, sample_weight=cw_tr))
                if score > best_inner:
                    best_inner = score
                    best_c = c_val

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        clf = LogisticRegression(
            C=best_c, penalty="l2", solver="lbfgs", max_iter=500, class_weight="balanced", random_state=seed
        )
        clf.fit(X_tr_s, y_tr)
        te_logits = clf.decision_function(X_te_s)
        # Training-fold z-score calibration for scale-aligned OOF aggregation
        tr_logits = clf.decision_function(X_tr_s)
        sd = float(tr_logits.std())
        oof_scores[te_idx] = (te_logits - float(tr_logits.mean())) / (sd if sd > 1e-12 else 1.0)
        chosen_cs.append(float(best_c))
        if len(np.unique(y_te)) == 2:
            fold_aucs.append(float(roc_auc_score(y_te, te_logits)))
            fold_aps.append(float(average_precision_score(y_te, te_logits)))

    return {
        "oof_scores": oof_scores,
        "chosen_cs": chosen_cs,
        "fold_mean_auroc": float(np.mean(fold_aucs)) if fold_aucs else float("nan"),
        "fold_mean_auprc": float(np.mean(fold_aps)) if fold_aps else float("nan"),
    }


def _fit_l2_logistic_gpu(
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    l2_lambda: float = 1e-3,
    max_iter: int = 80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact globally convex L2-regularized balanced binary logistic regression on GPU via L-BFGS."""
    dev = X_tr_t.device
    d = X_tr_t.shape[1]
    n_pos = float(y_tr_t.sum().item())
    n_neg = float(len(y_tr_t) - n_pos)
    pos_w = torch.tensor(max(1.0, n_neg / max(n_pos, 1.0)), dtype=torch.float32, device=dev)

    w = torch.zeros(d, dtype=torch.float32, device=dev, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = X_tr_t @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_tr_t, pos_weight=pos_w)
        loss = loss + 0.5 * l2_lambda * torch.sum(w * w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def evaluate_token_layer_probes_gpu(
    X_tok_f16: np.ndarray,
    y_tok: np.ndarray,
    tok_seq_idx: np.ndarray,
    seq_clusters: np.ndarray,
    seq_lengths: np.ndarray,
    eval_seq_mask: np.ndarray,
    device: str = "cuda:0",
    n_folds: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
    l2_lambda: float = 1e-3,
) -> dict[str, dict[str, Any]]:
    """5-fold cluster-stratified CV on GPU for token-level (a) L2 linear probe and (b) best single native neuron."""
    eval_tok_mask = eval_seq_mask[tok_seq_idx]
    eval_idx = np.flatnonzero(eval_tok_mask)
    y_ev = np.asarray(y_tok[eval_idx], dtype=np.int8)
    seq_idx_ev = tok_seq_idx[eval_idx]
    ev_clusters = seq_clusters[seq_idx_ev]
    uniq_clu, tok_clu_inv = np.unique(ev_clusters, return_inverse=True)
    n_clu_ev = len(uniq_clu)

    # Cluster weights: every evaluated cluster sums to 1.0
    sub_seq_ids = np.flatnonzero(eval_seq_mask)
    sub_cw = _sequence_and_cluster_weights(seq_clusters[sub_seq_ids])
    full_tok_w = np.zeros(len(seq_lengths), dtype=np.float64)
    full_tok_w[sub_seq_ids] = sub_cw / np.maximum(seq_lengths[sub_seq_ids].astype(np.float64), 1.0)
    tok_cw = full_tok_w[seq_idx_ev]

    # Cluster-stratified 5-fold split over evaluated sequences
    sub_y_seq = np.ones(len(sub_seq_ids), dtype=np.int8)  # every verified act_site seq has 1 positive
    # Deterministic cluster permutation into 5 balanced folds (identical cluster grouping)
    rng_f = np.random.default_rng(seed)
    clu_perm = rng_f.permutation(n_clu_ev)
    clu_to_fold = np.empty(n_clu_ev, dtype=np.int64)
    for rank_i, c_id in enumerate(clu_perm):
        clu_to_fold[c_id] = rank_i % n_folds
    tok_fold = clu_to_fold[tok_clu_inv]

    dev = torch.device(device)
    X_ev_t = torch.from_numpy(X_tok_f16[eval_idx]).to(dev, dtype=torch.float32)
    y_ev_t = torch.from_numpy(y_ev.astype(np.float32)).to(dev)
    d_in = X_ev_t.shape[1]

    oof_probe = np.zeros(len(eval_idx), dtype=np.float64)
    oof_probe_pred = np.zeros(len(eval_idx), dtype=np.int8)
    oof_single = np.zeros(len(eval_idx), dtype=np.float64)
    oof_single_pred = np.zeros(len(eval_idx), dtype=np.int8)
    single_dirs: list[tuple[int, int]] = []

    for f_i in range(n_folds):
        tr_m = tok_fold != f_i
        te_m = tok_fold == f_i
        tr_idx_t = torch.from_numpy(np.flatnonzero(tr_m)).to(dev)
        te_idx_t = torch.from_numpy(np.flatnonzero(te_m)).to(dev)

        X_tr = X_ev_t.index_select(0, tr_idx_t)
        X_te = X_ev_t.index_select(0, te_idx_t)
        y_tr_t = y_ev_t.index_select(0, tr_idx_t)
        y_tr_np = y_ev[tr_m]

        mu = X_tr.mean(dim=0, keepdim=True)
        sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd

        # (A) Multi-feature L2-regularized linear probe on GPU
        w, b = _fit_l2_logistic_gpu(X_tr_s, y_tr_t, l2_lambda=l2_lambda)
        with torch.no_grad():
            tr_log = (X_tr_s @ w + b).cpu().numpy().astype(np.float64)
            te_log = (X_te_s @ w + b).cpu().numpy().astype(np.float64)
        p_sd = float(tr_log.std())
        oof_probe[te_m] = (te_log - float(tr_log.mean())) / (p_sd if p_sd > 1e-12 else 1.0)
        tau_p, _ = _optimal_f1_threshold(y_tr_np, tr_log)
        oof_probe_pred[te_m] = (te_log > tau_p).astype(np.int8)

        # (B) Best single native neuron: shortlist top-32 by |point-biserial r| on GPU, exact AUPRC on CPU
        with torch.no_grad():
            y_c = y_tr_t - y_tr_t.mean()
            r_vec = (X_tr_s.T @ y_c) / (len(y_tr_t) * y_c.std().clamp(min=1e-6))
            top_cands = torch.topk(r_vec.abs(), k=min(32, d_in)).indices.cpu().numpy()
            X_tr_cand = X_tr_s[:, top_cands].cpu().numpy()
            X_te_cand = X_te_s[:, top_cands].cpu().numpy()

        best_ap = -1.0
        best_ci = 0
        best_sgn = 1
        for ci in range(len(top_cands)):
            col = X_tr_cand[:, ci]
            for sgn in (1, -1):
                ap = float(average_precision_score(y_tr_np, col * sgn))
                if ap > best_ap:
                    best_ap = ap
                    best_ci = ci
                    best_sgn = sgn

        tr_best = X_tr_cand[:, best_ci].astype(np.float64) * best_sgn
        te_best = X_te_cand[:, best_ci].astype(np.float64) * best_sgn
        s_sd = float(tr_best.std())
        oof_single[te_m] = (te_best - float(tr_best.mean())) / (s_sd if s_sd > 1e-12 else 1.0)
        tau_s, _ = _optimal_f1_threshold(y_tr_np, tr_best)
        oof_single_pred[te_m] = (te_best > tau_s).astype(np.int8)
        single_dirs.append((int(top_cands[best_ci]), best_sgn))

    del X_ev_t, y_ev_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    tw_ns = float(y_ev.mean())
    cw_ns = float(tok_cw[y_ev == 1].sum() / tok_cw.sum())

    probe_ap = _fast_binned_cluster_bootstrap_auprc(
        y_tok=y_ev, scores_rep=oof_probe, scores_ref=oof_single,
        tok_clu_inv=tok_clu_inv, n_clu=n_clu_ev, tok_cw=tok_cw, n_boot=n_boot, seed=seed,
    )
    single_ap = _fast_binned_cluster_bootstrap_auprc(
        y_tok=y_ev, scores_rep=oof_single, scores_ref=None,
        tok_clu_inv=tok_clu_inv, n_clu=n_clu_ev, tok_cw=tok_cw, n_boot=n_boot, seed=seed,
    )
    p_tw_bin = _binary_metrics_weighted(y_ev, oof_probe_pred, None)
    p_cw_bin = _binary_metrics_weighted(y_ev, oof_probe_pred, tok_cw)
    s_tw_bin = _binary_metrics_weighted(y_ev, oof_single_pred, None)
    s_cw_bin = _binary_metrics_weighted(y_ev, oof_single_pred, tok_cw)

    common = {
        "n_sequences": int(eval_seq_mask.sum()),
        "n_clusters": int(n_clu_ev),
        "n_positive_clusters": int(n_clu_ev),
        "kish_pos_effective_clusters": round(_kish_effective_clusters(seq_clusters[sub_seq_ids]), 2),
        "n_tokens": int(len(y_ev)),
        "n_positive_tokens": int(y_ev.sum()),
        "seq_or_tok_noskill_auprc": round(tw_ns, 6),
        "cw_noskill_auprc": round(cw_ns, 6),
    }

    return {
        "l2_linear_probe": {
            **common,
            "seq_or_tok_oof_auprc": probe_ap["tok_oof_auprc"],
            "seq_or_tok_oof_auprc_ci_low": probe_ap["tok_oof_auprc_ci_low"],
            "seq_or_tok_oof_auprc_ci_high": probe_ap["tok_oof_auprc_ci_high"],
            "cw_oof_auprc": probe_ap["cw_oof_auprc"],
            "cw_oof_auprc_ci_low": probe_ap["cw_oof_auprc_ci_low"],
            "cw_oof_auprc_ci_high": probe_ap["cw_oof_auprc_ci_high"],
            "cw_delta_auprc_probe_minus_single": probe_ap["cw_delta_auprc_vs_ref"],
            "cw_delta_auprc_ci_low": probe_ap["cw_delta_auprc_ci_low"],
            "cw_delta_auprc_ci_high": probe_ap["cw_delta_auprc_ci_high"],
            "seq_or_tok_opt_f1": round(p_tw_bin["f1"], 6),
            "cw_opt_f1": round(p_cw_bin["f1"], 6),
            "n_unique_cv_dirs": d_in,
        },
        "single_native_neuron": {
            **common,
            "seq_or_tok_oof_auprc": single_ap["tok_oof_auprc"],
            "seq_or_tok_oof_auprc_ci_low": single_ap["tok_oof_auprc_ci_low"],
            "seq_or_tok_oof_auprc_ci_high": single_ap["tok_oof_auprc_ci_high"],
            "cw_oof_auprc": single_ap["cw_oof_auprc"],
            "cw_oof_auprc_ci_low": single_ap["cw_oof_auprc_ci_low"],
            "cw_oof_auprc_ci_high": single_ap["cw_oof_auprc_ci_high"],
            "cw_delta_auprc_probe_minus_single": 0.0,
            "cw_delta_auprc_ci_low": 0.0,
            "cw_delta_auprc_ci_high": 0.0,
            "seq_or_tok_opt_f1": round(s_tw_bin["f1"], 6),
            "cw_opt_f1": round(s_cw_bin["f1"], 6),
            "n_unique_cv_dirs": len(set(single_dirs)),
        },
    }
