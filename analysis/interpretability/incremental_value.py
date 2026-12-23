"""Stage 1 comparative representation interpretability: curation-matched cohorts & equalized baselines.

Implements:
- Vetted UniProtKB REST API fetching with cryptographic provenance logging.
- MMseqs2 anti-contamination (excluding remote S1A homologs) and anti-leakage screening
  against all s1a70_{train,val,test} sequences (strict superset of Trial 140 training
  corpus and the 368-protein reserved confirmation cohort, without opening reserved files).
- Curation-matched (reviewed/TrEMBL + length-bin matched) and hard-negative (S8 subtilisin)
  cohort construction.
- Population composition, standardized imbalance (SMD), and Kish effective sample size.
- Equalized 5-fold cluster-aware CV baselines:
  - Corpus-matched PCA refit strictly on Trial 140's non-S1A training corpus.
  - Multi-seed (5 seeds) width-matched Random 32K TopK-32.
  - Both max-pooling and mean-pooling across Trial 140, Native ProGen-3, corpus-matched PCA,
    and Random 32K TopK-32 (plus explicitly segregated non-equivalent s1a70_train PCA).
  - Both sequence-weighted and cluster-weighted AUROC/AUPRC, paired cluster-bootstrap 95% CIs,
    and exact no-skill AUPRC reference baselines.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from analysis.interpretability.trial_140_feature_discovery import (
    EXPECTED_TRIAL_140_CHECKPOINT,
    EXPECTED_TRIAL_140_SHA256,
    _sparse_exact_auroc_auprc,
    sha256_file,
    verify_trial_140_checkpoint,
)
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.models.screening_sae import build_screening_sae

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_FIELDS = [
    "accession",
    "id",
    "reviewed",
    "organism_name",
    "organism_id",
    "length",
    "sequence",
    "xref_interpro",
    "xref_prosite",
    "xref_pfam",
]

# Vetted UniProtKB REST API queries (Section 2.3)
TREMBL_BG_QUERY = (
    "reviewed:false AND length:[180 TO 320] AND xref:InterPro-* "
    "NOT xref:InterPro-IPR001314 NOT xref:InterPro-IPR001254 "
    "NOT xref:InterPro-IPR009003 NOT xref:InterPro-IPR043504 "
    "NOT xref:PROSITE-PS00134 NOT xref:PROSITE-PS00135 NOT xref:Pfam-PF00089"
)

S8_SUBTILISIN_QUERY = (
    "xref:InterPro-IPR000209 AND length:[180 TO 320] "
    "NOT xref:InterPro-IPR001314 NOT xref:InterPro-IPR001254 "
    "NOT xref:InterPro-IPR009003 NOT xref:InterPro-IPR043504 "
    "NOT xref:PROSITE-PS00134 NOT xref:PROSITE-PS00135 NOT xref:Pfam-PF00089"
)

S1A_FORBIDDEN_XREFS = {
    "IPR001314",
    "IPR001254",
    "IPR009003",
    "IPR043504",
    "PS00134",
    "PS00135",
    "PF00089",
}

VALID_AA_SET = set("ACDEFGHIKLMNPQRSTVWY")


def fetch_uniprot_vetted(
    query: str,
    max_rows: int,
    raw_output_path: Path,
    page_size: int = 500,
    timeout: int = 60,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch sequences exclusively from authoritative UniProtKB REST API with full provenance."""
    raw_output_path = Path(raw_output_path)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)

    params: dict[str, Any] | None = {
        "query": query,
        "format": "tsv",
        "fields": ",".join(UNIPROT_FIELDS),
        "size": min(page_size, max_rows),
    }
    url: str | None = UNIPROT_SEARCH_URL
    frames: list[pd.DataFrame] = []
    release = None
    release_date = None
    total_available = None
    first_request_url = None
    fetched_utc = datetime.now(timezone.utc).isoformat()
    total_rows = 0

    while url and total_rows < max_rows:
        resp = None
        for attempt in range(1, 6):
            try:
                resp = requests.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2.0 * attempt)
        assert resp is not None
        if first_request_url is None:
            first_request_url = resp.url
            release = resp.headers.get("X-UniProt-Release")
            release_date = resp.headers.get("X-UniProt-Release-Date")
            total_available = resp.headers.get("X-Total-Results")

        df_page = pd.read_csv(StringIO(resp.text), sep="\t")
        if df_page.empty:
            break
        frames.append(df_page)
        total_rows += len(df_page)

        next_url = None
        link_hdr = resp.headers.get("Link", "")
        if 'rel="next"' in link_hdr:
            next_url = link_hdr.split(";")[0].strip("<> ")
        url = next_url
        params = None
        time.sleep(0.12)

    raw_df = pd.concat(frames, ignore_index=True).iloc[:max_rows].copy() if frames else pd.DataFrame()
    raw_df.to_csv(raw_output_path, sep="\t", index=False)

    # Normalize columns to match s1a70 schema
    rename_map = {
        "Entry": "accession",
        "Entry Name": "entry_name",
        "Reviewed": "reviewed",
        "Organism": "organism",
        "Organism (ID)": "taxon_id",
        "Length": "length",
        "Sequence": "sequence",
        "InterPro": "interpro_ids",
        "PROSITE": "prosite_ids",
        "Pfam": "pfam_ids",
    }
    df = raw_df.rename(columns=rename_map).copy()
    for c in ["interpro_ids", "prosite_ids", "pfam_ids"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["reviewed"] = df["reviewed"].astype(str).str.strip().str.lower().eq("reviewed")
    df["length"] = pd.to_numeric(df["length"], errors="coerce")

    # Filter to standard 20 AAs, length [180, 320], exact sequence dedup, and explicit xref exclusion
    valid_seq = df["sequence"].apply(
        lambda s: isinstance(s, str) and 180 <= len(s) <= 320 and set(s).issubset(VALID_AA_SET)
    )
    df = df[valid_seq].copy()
    df = df.drop_duplicates(subset=["accession"]).drop_duplicates(subset=["sequence"]).copy()

    # Defense-in-depth annotation check: ensure zero forbidden S1A xrefs slip through
    def _has_forbidden(row: pd.Series) -> bool:
        tokens = set()
        for col in ("interpro_ids", "prosite_ids", "pfam_ids"):
            tokens.update(t.strip() for t in str(row[col]).split(";") if t.strip())
        return bool(tokens & S1A_FORBIDDEN_XREFS)

    n_before_xref = len(df)
    df = df[~df.apply(_has_forbidden, axis=1)].copy().reset_index(drop=True)
    n_xref_removed = n_before_xref - len(df)

    provenance = {
        "database": "UniProtKB REST API",
        "release": release,
        "release_date": release_date,
        "exact_query": query,
        "request_url": first_request_url,
        "total_matching_in_uniprot": int(total_available) if total_available and str(total_available).isdigit() else total_available,
        "downloaded_utc": fetched_utc,
        "raw_tsv_path": str(raw_output_path),
        "raw_tsv_sha256": sha256_file(raw_output_path),
        "n_raw_fetched": int(len(raw_df)),
        "n_after_aa_dedup_and_xref_screen": int(len(df)),
        "n_removed_by_local_xref_screen": int(n_xref_removed),
    }
    return df, provenance


def _write_fasta(df: pd.DataFrame, path: Path) -> None:
    with open(path, "w") as fh:
        for acc, seq in zip(df["accession"].astype(str), df["sequence"].astype(str)):
            fh.write(f">{acc}\n{seq}\n")


def screen_and_cluster_external_sequences(
    cand_df: pd.DataFrame,
    reference_s1a70_df: pd.DataFrame,
    cluster_prefix: str,
    mmseqs_bin: str = "mmseqs",
    s1a_contam_min_seq_id: float = 0.30,
    s1a_contam_cov: float = 0.50,
    leakage_min_seq_id: float = 0.70,
    leakage_cov: float = 0.80,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run MMseqs2 anti-contamination (vs S1A positives), anti-leakage (vs all s1a70), and 70% clustering.

    Screening against all s1a70_{train,val,test} strictly guarantees zero 70%-identity cluster
    overlap with BOTH Trial 140's training corpus (subset of s1a70_train) AND the 368-protein
    reserved confirmation cohort (subset of s1a70_val), without opening reserved files.
    """
    df = cand_df.copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("Candidate dataframe is empty before MMseqs2 screening")

    # 1. Exact accession & exact sequence exclusion against reference_s1a70_df
    ref_accs = set(reference_s1a70_df["accession"].astype(str))
    ref_seqs = set(reference_s1a70_df["sequence"].astype(str))
    exact_hit = df["accession"].astype(str).isin(ref_accs) | df["sequence"].astype(str).isin(ref_seqs)
    n_exact_removed = int(exact_hit.sum())
    df = df[~exact_hit].copy().reset_index(drop=True)

    with tempfile.TemporaryDirectory(prefix="mmseqs_stage1_") as tmpdir:
        tmp = Path(tmpdir)
        cand_fa = tmp / "cand.fasta"
        ref_all_fa = tmp / "ref_all.fasta"
        ref_s1a_fa = tmp / "ref_s1a.fasta"
        _write_fasta(df, cand_fa)
        _write_fasta(reference_s1a70_df.drop_duplicates("accession"), ref_all_fa)
        s1a_only = reference_s1a70_df[reference_s1a70_df["class_label"] == 1].drop_duplicates("accession")
        _write_fasta(s1a_only, ref_s1a_fa)

        # 2. Anti-contamination search vs ALL S1A positives (remote homology screen: >=30% id, >=50% cov, e<=1e-3)
        contam_tsv = tmp / "contam.tsv"
        subprocess.run(
            [
                mmseqs_bin,
                "easy-search",
                str(cand_fa),
                str(ref_s1a_fa),
                str(contam_tsv),
                str(tmp / "tmp_contam"),
                "--min-seq-id",
                str(s1a_contam_min_seq_id),
                "-c",
                str(s1a_contam_cov),
                "--cov-mode",
                "0",
                "-e",
                "1e-3",
                "-v",
                "1",
            ],
            check=True,
        )
        contam_accs: set[str] = set()
        if contam_tsv.exists() and contam_tsv.stat().st_size > 0:
            contam_accs = set(pd.read_csv(contam_tsv, sep="\t", header=None, usecols=[0])[0].astype(str))

        # 3. Anti-leakage search vs ALL s1a70_{train,val,test} (>=70% id, >=80% cov — same threshold as s1a70 clustering)
        leak_tsv = tmp / "leak.tsv"
        subprocess.run(
            [
                mmseqs_bin,
                "easy-search",
                str(cand_fa),
                str(ref_all_fa),
                str(leak_tsv),
                str(tmp / "tmp_leak"),
                "--min-seq-id",
                str(leakage_min_seq_id),
                "-c",
                str(leakage_cov),
                "--cov-mode",
                "0",
                "-v",
                "1",
            ],
            check=True,
        )
        leak_accs: set[str] = set()
        if leak_tsv.exists() and leak_tsv.stat().st_size > 0:
            leak_accs = set(pd.read_csv(leak_tsv, sep="\t", header=None, usecols=[0])[0].astype(str))

        remove_accs = contam_accs | leak_accs
        df_clean = df[~df["accession"].astype(str).isin(remove_accs)].copy().reset_index(drop=True)

        # 4. 70%-identity clustering of clean fetched cohort (matching s1a70 protocol)
        clean_fa = tmp / "clean.fasta"
        _write_fasta(df_clean, clean_fa)
        clu_prefix = tmp / "clu70"
        subprocess.run(
            [
                mmseqs_bin,
                "easy-cluster",
                str(clean_fa),
                str(clu_prefix),
                str(tmp / "tmp_clu"),
                "--min-seq-id",
                "0.7",
                "-c",
                "0.8",
                "--cov-mode",
                "0",
                "-v",
                "1",
            ],
            check=True,
        )
        clu_df = pd.read_csv(f"{clu_prefix}_cluster.tsv", sep="\t", header=None, names=["cluster_rep", "accession"])
        clu_df["cluster_id"] = cluster_prefix + "__" + clu_df["cluster_rep"].astype(str)
        df_clean = df_clean.merge(clu_df[["accession", "cluster_id", "cluster_rep"]], on="accession", how="left")
        if df_clean["cluster_id"].isna().any():
            raise RuntimeError("Missing MMseqs2 cluster assignment after clustering")
        clu_sizes = df_clean.groupby("cluster_id")["accession"].transform("size")
        df_clean["cluster_size"] = clu_sizes.astype(int)

        # 5. Post-filter verification: re-verify 0 hits against ref_all at >=70% id!
        verify_tsv = tmp / "verify_zero.tsv"
        subprocess.run(
            [
                mmseqs_bin,
                "easy-search",
                str(clean_fa),
                str(ref_all_fa),
                str(verify_tsv),
                str(tmp / "tmp_ver"),
                "--min-seq-id",
                str(leakage_min_seq_id),
                "-c",
                str(leakage_cov),
                "--cov-mode",
                "0",
                "-v",
                "1",
            ],
            check=True,
        )
        n_post_verify_hits = 0
        if verify_tsv.exists() and verify_tsv.stat().st_size > 0:
            n_post_verify_hits = len(pd.read_csv(verify_tsv, sep="\t", header=None))
        if n_post_verify_hits != 0:
            raise RuntimeError(f"Post-filter anti-leakage verification failed: {n_post_verify_hits} hits")

    audit = {
        "n_input_candidates": int(len(cand_df)),
        "n_removed_exact_acc_or_seq": n_exact_removed,
        "n_removed_remote_s1a_homologs": int(len(contam_accs)),
        "n_removed_70pct_overlap_s1a70": int(len(leak_accs)),
        "n_removed_mmseqs_union": int(len(remove_accs)),
        "n_retained_sequences": int(len(df_clean)),
        "n_retained_clusters": int(df_clean["cluster_id"].nunique()),
        "post_filter_70pct_hits_vs_s1a70_all": n_post_verify_hits,
        "anti_leakage_covers_trial140_train_and_reserved368": True,
        "s1a_contam_params": f"min_seq_id={s1a_contam_min_seq_id}, cov={s1a_contam_cov}, e=1e-3",
        "leakage_params": f"min_seq_id={leakage_min_seq_id}, cov={leakage_cov}",
    }
    return df_clean, audit


def build_curation_matched_cohort(
    s1a_df: pd.DataFrame,
    reviewed_bg_df: pd.DataFrame,
    trembl_bg_df: pd.DataFrame,
    target_bg_total: int | None = None,
    length_bin_size: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct curation-matched discovery cohort matching reviewed proportion & length bins.

    Selects complete clusters (or length-bin matched sequences with deterministic RNG) so that:
    - S1A sequences are preserved intact (e.g. 3,059 seqs, 4.58% reviewed / 95.42% TrEMBL).
    - Background matches S1A's reviewed fraction (4.58% reviewed Swiss-Prot from non-reserved
      eligible BG + 95.42% screened TrEMBL BG) and matches S1A's 10-AA length-bin distribution,
      while preserving controlled positive-class prevalence.
    """
    rng = np.random.default_rng(seed)
    s1a = s1a_df.copy()
    rev_bg = reviewed_bg_df.copy()
    tr_bg = trembl_bg_df.copy()

    s1a_rev_frac = float(s1a["reviewed"].mean())
    s1a["len_bin"] = (s1a["length"].astype(int) // length_bin_size) * length_bin_size
    rev_bg["len_bin"] = (rev_bg["length"].astype(int) // length_bin_size) * length_bin_size
    tr_bg["len_bin"] = (tr_bg["length"].astype(int) // length_bin_size) * length_bin_size

    # Determine feasible total background count so length bins match S1A without exceeding TrEMBL supply
    s1a_bin_fracs = s1a["len_bin"].value_counts(normalize=True).sort_index()
    max_feasible_trembl = len(tr_bg)
    if target_bg_total is None:
        target_bg_total = min(len(rev_bg), int(math.floor(max_feasible_trembl / max(1.0 - s1a_rev_frac, 1e-6))))

    # Compute exact length-bin-matched TrEMBL sample (cluster-preserving greedy or sequence-level deterministic)
    target_rev_n = int(round(target_bg_total * s1a_rev_frac))
    target_tr_n = target_bg_total - target_rev_n

    def _sample_by_length_bin(pool: pd.DataFrame, n_target: int, r: np.random.Generator) -> pd.DataFrame:
        if n_target <= 0 or pool.empty:
            return pool.iloc[:0].copy()
        n_target = min(n_target, len(pool))
        # Allocate per bin proportional to S1A length-bin weights, capped by bin availability
        desired = {b: int(round(n_target * frac)) for b, frac in s1a_bin_fracs.items()}
        picked_idx: list[int] = []
        used_idx: set[int] = set()
        for b, want in sorted(desired.items()):
            cand = pool.index[pool["len_bin"] == b].to_numpy()
            if len(cand) == 0 or want <= 0:
                continue
            take = min(want, len(cand))
            chosen = r.choice(cand, size=take, replace=False).tolist()
            picked_idx.extend(chosen)
            used_idx.update(chosen)
        # Top up from remaining pool closest to S1A length distribution if shortfall
        shortfall = n_target - len(picked_idx)
        if shortfall > 0:
            rem = np.array([i for i in pool.index if i not in used_idx])
            if len(rem) > 0:
                take = min(shortfall, len(rem))
                picked_idx.extend(r.choice(rem, size=take, replace=False).tolist())
        return pool.loc[sorted(picked_idx[:n_target])].copy()

    sel_rev = _sample_by_length_bin(rev_bg, target_rev_n, rng)
    sel_tr = _sample_by_length_bin(tr_bg, target_tr_n, rng)
    # Recompute exact realized reviewed proportion: if TrEMBL had slightly fewer in extreme bins,
    # adjust reviewed count so reviewed proportion matches S1A within <0.1 pp
    realized_tr_n = len(sel_tr)
    adj_rev_n = int(round(realized_tr_n * s1a_rev_frac / max(1.0 - s1a_rev_frac, 1e-6)))
    if adj_rev_n < len(sel_rev):
        sel_rev = sel_rev.iloc[sorted(rng.choice(len(sel_rev), size=adj_rev_n, replace=False))].copy()

    sel_rev["bg_source"] = "eligible_swissprot_bg"
    sel_tr["bg_source"] = "vetted_uniprot_trembl_bg"
    s1a["bg_source"] = "eligible_s1a"
    sel_tr["class_label"] = 0
    sel_tr["class_name"] = "background_trembl"

    common_cols = [
        "accession",
        "entry_name",
        "reviewed",
        "organism",
        "taxon_id",
        "sequence",
        "length",
        "class_label",
        "class_name",
        "cluster_id",
        "interpro_ids",
        "prosite_ids",
        "bg_source",
    ]
    for frame in (s1a, sel_rev, sel_tr):
        for c in common_cols:
            if c not in frame.columns:
                frame[c] = ""
    combined = pd.concat([s1a[common_cols], sel_rev[common_cols], sel_tr[common_cols]], ignore_index=True)

    meta = {
        "n_total": int(len(combined)),
        "n_s1a": int(len(s1a)),
        "n_bg_total": int(len(sel_rev) + len(sel_tr)),
        "n_bg_reviewed": int(len(sel_rev)),
        "n_bg_trembl": int(len(sel_tr)),
        "s1a_prevalence": round(len(s1a) / float(len(combined)), 6),
        "s1a_reviewed_frac": round(float(s1a["reviewed"].mean()), 6),
        "bg_reviewed_frac": round(float(combined.loc[combined["class_label"] == 0, "reviewed"].mean()), 6),
        "n_clusters_total": int(combined["cluster_id"].nunique()),
        "n_s1a_clusters": int(s1a["cluster_id"].nunique()),
        "n_bg_clusters": int(combined.loc[combined["class_label"] == 0, "cluster_id"].nunique()),
        "seed": seed,
    }
    return combined, meta


def compute_effective_sample_size(df: pd.DataFrame, cohort_name: str) -> list[dict[str, Any]]:
    """Compute nominal N, independent clusters G, Kish G_eff, and cluster concentration diagnostics."""
    rows: list[dict[str, Any]] = []
    for group_name, sub in [
        ("all", df),
        ("positive_s1a", df[df["class_label"] == 1]),
        ("negative_comp", df[df["class_label"] == 0]),
    ]:
        if sub.empty:
            continue
        sizes = sub.groupby("cluster_id").size().to_numpy(dtype=np.float64)
        n_seq = int(len(sub))
        n_clu = int(len(sizes))
        # Kish effective cluster count under equal-per-sequence weighting: (sum m_g)^2 / sum(m_g^2)
        kish_eff_clu = float((sizes.sum() ** 2) / np.sum(sizes ** 2))
        design_effect = float(n_seq / kish_eff_clu) if kish_eff_clu > 0 else np.nan
        sorted_sz = np.sort(sizes)[::-1]
        top10_share = float(sorted_sz[: min(10, n_clu)].sum() / n_seq)
        top1pct_k = max(1, int(math.ceil(0.01 * n_clu)))
        top1pct_share = float(sorted_sz[:top1pct_k].sum() / n_seq)
        singleton_frac = float((sizes == 1).mean())
        rows.append(
            {
                "cohort": cohort_name,
                "subgroup": group_name,
                "n_sequences": n_seq,
                "n_clusters": n_clu,
                "mean_cluster_size": round(float(sizes.mean()), 4),
                "median_cluster_size": round(float(np.median(sizes)), 4),
                "iqr_cluster_size": round(float(np.quantile(sizes, 0.75) - np.quantile(sizes, 0.25)), 4),
                "max_cluster_size": int(sorted_sz[0]),
                "singleton_cluster_frac": round(singleton_frac, 4),
                "kish_effective_clusters": round(kish_eff_clu, 2),
                "kish_design_effect": round(design_effect, 4),
                "top10_clusters_seq_share": round(top10_share, 4),
                "top1pct_clusters_seq_share": round(top1pct_share, 4),
            }
        )
    return rows


def compute_population_composition(df: pd.DataFrame, cohort_name: str) -> dict[str, Any]:
    """Compute sequence-weighted & cluster-weighted composition + standardized mean differences."""
    pos = df[df["class_label"] == 1].copy()
    neg = df[df["class_label"] == 0].copy()

    def _cluster_weighted_mean(sub: pd.DataFrame, col: str) -> float:
        return float(sub.groupby("cluster_id")[col].mean().mean())

    def _smd(a: np.ndarray, b: np.ndarray) -> float:
        va, vb = float(np.var(a, ddof=1)) if len(a) > 1 else 0.0, float(np.var(b, ddof=1)) if len(b) > 1 else 0.0
        pooled = math.sqrt(0.5 * (va + vb))
        if pooled < 1e-12:
            return 0.0 if abs(float(np.mean(a)) - float(np.mean(b))) < 1e-12 else float("inf")
        return (float(np.mean(a)) - float(np.mean(b))) / pooled

    pos_len = pos["length"].astype(float).to_numpy()
    neg_len = neg["length"].astype(float).to_numpy()
    pos_rev = pos["reviewed"].astype(float).to_numpy()
    neg_rev = neg["reviewed"].astype(float).to_numpy()

    # Cluster-weighted prevalence (each cluster weight = 1)
    n_pos_clu = int(pos["cluster_id"].nunique())
    n_neg_clu = int(neg["cluster_id"].nunique())
    seq_prev = float(len(pos) / len(df)) if len(df) else np.nan
    clu_prev = float(n_pos_clu / (n_pos_clu + n_neg_clu)) if (n_pos_clu + n_neg_clu) else np.nan

    pos_ipr_cov = float(pos["interpro_ids"].fillna("").astype(str).str.strip().ne("").mean())
    neg_ipr_cov = float(neg["interpro_ids"].fillna("").astype(str).str.strip().ne("").mean())

    return {
        "cohort": cohort_name,
        "n_sequences": int(len(df)),
        "n_clusters": int(df["cluster_id"].nunique()),
        "n_pos_sequences": int(len(pos)),
        "n_neg_sequences": int(len(neg)),
        "n_pos_clusters": n_pos_clu,
        "n_neg_clusters": n_neg_clu,
        "seq_weighted_prevalence_noskill_auprc": round(seq_prev, 6),
        "cluster_weighted_prevalence_noskill_auprc": round(clu_prev, 6),
        "pos_reviewed_seq_frac": round(float(pos_rev.mean()), 6),
        "neg_reviewed_seq_frac": round(float(neg_rev.mean()), 6),
        "pos_reviewed_cluster_mean": round(_cluster_weighted_mean(pos.assign(r=pos_rev), "r"), 6),
        "neg_reviewed_cluster_mean": round(_cluster_weighted_mean(neg.assign(r=neg_rev), "r"), 6),
        "smd_reviewed_status": round(_smd(pos_rev, neg_rev), 4),
        "pos_length_mean": round(float(pos_len.mean()), 2),
        "neg_length_mean": round(float(neg_len.mean()), 2),
        "pos_length_median": round(float(np.median(pos_len)), 1),
        "neg_length_median": round(float(np.median(neg_len)), 1),
        "pos_length_iqr": round(float(np.quantile(pos_len, 0.75) - np.quantile(pos_len, 0.25)), 1),
        "neg_length_iqr": round(float(np.quantile(neg_len, 0.75) - np.quantile(neg_len, 0.25)), 1),
        "pos_length_cluster_mean": round(_cluster_weighted_mean(pos, "length"), 2),
        "neg_length_cluster_mean": round(_cluster_weighted_mean(neg, "length"), 2),
        "smd_length": round(_smd(pos_len, neg_len), 4),
        "pos_n_taxa": int(pos["taxon_id"].nunique()),
        "neg_n_taxa": int(neg["taxon_id"].nunique()),
        "pos_interpro_completeness": round(pos_ipr_cov, 4),
        "neg_interpro_completeness": round(neg_ipr_cov, 4),
    }


def fit_corpus_matched_pca(
    trial_140_ckpt: dict[str, Any],
    train_index_csv: Path = Path("results/20261210/sprint4/data/train_index.csv"),
    max_tokens: int = 400000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit PCA strictly on Trial 140's exact non-S1A training corpus (zero S1A exposure!).

    Uses residue tokens [2:-2] from train_index.csv standardized by Trial 140's frozen
    input_mean and input_std, eliminating the Phase 0 training-exposure asymmetry.
    """
    view = IndexedActivationCache(train_index_csv)
    mean = trial_140_ckpt["input_mean"].numpy().astype(np.float32)
    std = trial_140_ckpt["input_std"].numpy().astype(np.float32)

    # Verify zero S1A sequences in Trial 140 training corpus
    if "class_label" in view.index.columns and (view.index["class_label"] == 1).any():
        raise ValueError("Unexpected S1A sequence found in Trial 140 benign training corpus!")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(view.index))
    chunks = []
    n_tok = 0
    n_seq_used = 0
    for idx in order:
        arr = view.sequence(int(idx))  # [L+4, 384] float16
        res = arr[2:-2].astype(np.float32)
        if len(res) == 0:
            continue
        chunks.append(res)
        n_tok += len(res)
        n_seq_used += 1
        if n_tok >= max_tokens:
            break
    X = np.concatenate(chunks, axis=0)[:max_tokens]
    Xn = (X - mean[None, :]) / std[None, :]
    center = Xn.mean(axis=0, dtype=np.float64).astype(np.float32)
    Xc = (Xn - center[None, :]).astype(np.float64)
    cov = (Xc.T @ Xc) / float(len(Xc))
    eigvals, eigvecs = np.linalg.eigh(cov)
    desc = np.argsort(-eigvals)
    components = eigvecs[:, desc].astype(np.float32)  # [384, 384]
    evr = (eigvals[desc] / np.sum(eigvals[desc])).astype(float)

    meta = {
        "train_index_csv": str(train_index_csv),
        "n_sequences_total_in_corpus": int(len(view.index)),
        "n_sequences_sampled": int(n_seq_used),
        "n_residue_tokens_fit": int(len(X)),
        "s1a_sequences_in_fit_corpus": 0,
        "top32_explained_variance_ratio": round(float(evr[:32].sum()), 6),
        "seed": seed,
    }
    return center, components, meta


def _sequence_and_cluster_weights(cluster_ids: np.ndarray) -> np.ndarray:
    """Return cluster-equal weights w_i = 1 / cluster_size(i) so each cluster sums to 1.0."""
    s = pd.Series(cluster_ids).astype(str)
    sizes = s.map(s.value_counts()).to_numpy(dtype=np.float64)
    return 1.0 / sizes


def _paired_cluster_bootstrap_weighted(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster-level bootstrap for BOTH sequence-weighted and cluster-weighted AUROC & AUPRC.

    Explicitly conditional on fixed OOF predictions (does not re-run inner CV direction selection
    inside each bootstrap replicate).
    """
    rng = np.random.default_rng(seed)
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1)
    clu_indices = [np.nonzero(codes == g)[0] for g in range(G)]
    clu_weights = _sequence_and_cluster_weights(cluster_ids)

    seq_roc_a = float(roc_auc_score(y, scores_a))
    seq_roc_b = float(roc_auc_score(y, scores_b))
    seq_prc_a = float(average_precision_score(y, scores_a))
    seq_prc_b = float(average_precision_score(y, scores_b))

    cw_roc_a = float(roc_auc_score(y, scores_a, sample_weight=clu_weights))
    cw_roc_b = float(roc_auc_score(y, scores_b, sample_weight=clu_weights))
    cw_prc_a = float(average_precision_score(y, scores_a, sample_weight=clu_weights))
    cw_prc_b = float(average_precision_score(y, scores_b, sample_weight=clu_weights))

    draws = {k: [] for k in [
        "seq_roc", "seq_prc", "seq_droc", "seq_dprc",
        "cw_roc", "cw_prc", "cw_droc", "cw_dprc",
    ]}
    for _ in range(n_boot):
        sampled = rng.integers(0, G, size=G)
        idx = np.concatenate([clu_indices[g] for g in sampled])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        # Within each resampled cluster copy, each cluster gets total weight 1.0
        wb = clu_weights[idx]
        sa, sb = scores_a[idx], scores_b[idx]

        sra = float(roc_auc_score(yb, sa))
        srb = float(roc_auc_score(yb, sb))
        spa = float(average_precision_score(yb, sa))
        spb = float(average_precision_score(yb, sb))

        cra = float(roc_auc_score(yb, sa, sample_weight=wb))
        crb = float(roc_auc_score(yb, sb, sample_weight=wb))
        cpa = float(average_precision_score(yb, sa, sample_weight=wb))
        cpb = float(average_precision_score(yb, sb, sample_weight=wb))

        draws["seq_roc"].append(sra)
        draws["seq_prc"].append(spa)
        draws["seq_droc"].append(sra - srb)
        draws["seq_dprc"].append(spa - spb)
        draws["cw_roc"].append(cra)
        draws["cw_prc"].append(cpa)
        draws["cw_droc"].append(cra - crb)
        draws["cw_dprc"].append(cpa - cpb)

    def _ci(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))

    sr_lo, sr_hi = _ci(draws["seq_roc"])
    sp_lo, sp_hi = _ci(draws["seq_prc"])
    sdr_lo, sdr_hi = _ci(draws["seq_droc"])
    sdp_lo, sdp_hi = _ci(draws["seq_dprc"])
    cr_lo, cr_hi = _ci(draws["cw_roc"])
    cp_lo, cp_hi = _ci(draws["cw_prc"])
    cdr_lo, cdr_hi = _ci(draws["cw_droc"])
    cdp_lo, cdp_hi = _ci(draws["cw_dprc"])

    return {
        "seq_oof_auroc": seq_roc_a,
        "seq_oof_auroc_ci_low": sr_lo,
        "seq_oof_auroc_ci_high": sr_hi,
        "seq_oof_auprc": seq_prc_a,
        "seq_oof_auprc_ci_low": sp_lo,
        "seq_oof_auprc_ci_high": sp_hi,
        "seq_delta_auroc_vs_ref": seq_roc_a - seq_roc_b,
        "seq_delta_auroc_ci_low": sdr_lo,
        "seq_delta_auroc_ci_high": sdr_hi,
        "seq_delta_auprc_vs_ref": seq_prc_a - seq_prc_b,
        "seq_delta_auprc_ci_low": sdp_lo,
        "seq_delta_auprc_ci_high": sdp_hi,
        "cw_oof_auroc": cw_roc_a,
        "cw_oof_auroc_ci_low": cr_lo,
        "cw_oof_auroc_ci_high": cr_hi,
        "cw_oof_auprc": cw_prc_a,
        "cw_oof_auprc_ci_low": cp_lo,
        "cw_oof_auprc_ci_high": cp_hi,
        "cw_delta_auroc_vs_ref": cw_roc_a - cw_roc_b,
        "cw_delta_auroc_ci_low": cdr_lo,
        "cw_delta_auroc_ci_high": cdr_hi,
        "cw_delta_auprc_vs_ref": cw_prc_a - cw_prc_b,
        "cw_delta_auprc_ci_low": cdp_lo,
        "cw_delta_auprc_ci_high": cdp_hi,
        "n_valid_bootstraps": len(draws["seq_roc"]),
    }


def cluster_cv_single_best_equalized(
    X: np.ndarray | sp.csr_matrix | sp.csc_matrix,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
    signed_directions: bool = False,
) -> dict[str, Any]:
    """5-fold cluster-stratified CV selecting the single best direction on training clusters only.

    For dense matrices (<=384 dims), evaluates EXACT AUROC on EVERY column (no pre-filtering!).
    For sparse matrices (32,768 dims), evaluates EXACT sparse AUROC on EVERY column.
    Standardizes each fold's selected direction using training-fold mean/std for scale-aligned OOF.
    """
    n_seq, n_dim = X.shape
    y = np.asarray(y, dtype=np.int8)
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1)
    rng = np.random.default_rng(seed)

    clu_y = np.array([int(y[codes == g].mean() >= 0.5) for g in range(G)])
    pos_clu = rng.permutation(np.nonzero(clu_y == 1)[0])
    neg_clu = rng.permutation(np.nonzero(clu_y == 0)[0])
    fold_of_clu = np.zeros(G, dtype=np.int64)
    for i, g in enumerate(pos_clu):
        fold_of_clu[g] = i % n_folds
    for i, g in enumerate(neg_clu):
        fold_of_clu[g] = i % n_folds
    fold_of_seq = fold_of_clu[codes]

    oof_scores = np.zeros(n_seq, dtype=np.float64)
    is_sparse = sp.issparse(X)
    fold_seq_auroc: list[float] = []
    fold_seq_auprc: list[float] = []
    selected_dirs: list[int] = []

    for f in range(n_folds):
        tr_idx = np.nonzero(fold_of_seq != f)[0]
        va_idx = np.nonzero(fold_of_seq == f)[0]
        y_tr, y_va = y[tr_idx], y[va_idx]

        if is_sparse:
            X_tr = X[tr_idx].tocsc()
            aucs, _ = _sparse_exact_auroc_auprc(X_tr, y_tr)
            best_j = int(np.nanargmax(aucs))
            sign = 1.0
            tr_vec = X[tr_idx, best_j].toarray().ravel().astype(np.float64)
            va_vec = X[va_idx, best_j].toarray().ravel().astype(np.float64)
        else:
            X_tr = np.asarray(X[tr_idx], dtype=np.float64)
            best_j = 0
            best_auc = -1.0
            sign = 1.0
            for j in range(n_dim):
                col = X_tr[:, j]
                if np.ptp(col) == 0.0:
                    continue
                a = float(roc_auc_score(y_tr, col))
                if signed_directions and (1.0 - a) > a:
                    if (1.0 - a) > best_auc:
                        best_auc = 1.0 - a
                        best_j = j
                        sign = -1.0
                else:
                    if a > best_auc:
                        best_auc = a
                        best_j = j
                        sign = 1.0
            tr_vec = sign * np.asarray(X[tr_idx, best_j], dtype=np.float64)
            va_vec = sign * np.asarray(X[va_idx, best_j], dtype=np.float64)

        tr_mu = float(tr_vec.mean())
        tr_sd = float(tr_vec.std())
        oof_scores[va_idx] = (va_vec - tr_mu) / max(tr_sd, 1e-8)
        selected_dirs.append(int(best_j))
        if len(np.unique(y_va)) == 2:
            fold_seq_auroc.append(float(roc_auc_score(y_va, va_vec)))
            fold_seq_auprc.append(float(average_precision_score(y_va, va_vec)))

    return {
        "oof_scores": oof_scores,
        "selected_dirs_per_fold": selected_dirs,
        "n_unique_selected_dirs": len(set(selected_dirs)),
        "fold_mean_auroc": float(np.mean(fold_seq_auroc)) if fold_seq_auroc else float("nan"),
        "fold_mean_auprc": float(np.mean(fold_seq_auprc)) if fold_seq_auprc else float("nan"),
    }


def extract_equalized_representation_matrices(
    seq_sources: list[tuple[torch.Tensor, int, int]],
    trial_140_ckpt: dict[str, Any],
    pca_corpus_center: np.ndarray,
    pca_corpus_components: np.ndarray,
    pca_s1a70_center: np.ndarray | None,
    pca_s1a70_components: np.ndarray | None,
    random_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005),
    device: str = "cpu",
    token_batch_size: int = 16384,
    num_threads: int = 32,
) -> dict[str, Any]:
    """Compute BOTH max-pooled and mean-pooled sequence matrices for all equalized representations.

    seq_sources: list of (raw_activations_tensor, residue_start_idx, residue_length) for each sequence.
    Supports streaming on GPU (fast!) or CPU without materializing any dense [T, 32768] tensor.
    """
    if device == "cpu":
        torch.set_num_threads(num_threads)

    sae = build_screening_sae(trial_140_ckpt["config"]).to(device).eval()
    sae.load_state_dict(trial_140_ckpt["model_state_dict"])
    mean_t = trial_140_ckpt["input_mean"].to(device=device, dtype=torch.float32)
    std_t = trial_140_ckpt["input_std"].to(device=device, dtype=torch.float32)
    d_sae = int(trial_140_ckpt["config"]["d_sae"])
    k = int(trial_140_ckpt["config"]["k"])

    pca_c_t = torch.from_numpy(pca_corpus_center).to(device=device, dtype=torch.float32)
    pca_w_t = torch.from_numpy(pca_corpus_components).to(device=device, dtype=torch.float32)
    has_s1a_pca = pca_s1a70_center is not None and pca_s1a70_components is not None
    if has_s1a_pca:
        s1a_c_t = torch.from_numpy(pca_s1a70_center).to(device=device, dtype=torch.float32)
        s1a_w_t = torch.from_numpy(pca_s1a70_components).to(device=device, dtype=torch.float32)

    # Pre-build 5 independent unit-norm Random 32,768 projection matrices
    rand_weights: dict[int, torch.Tensor] = {}
    for rs in random_seeds:
        w = np.random.default_rng(rs).standard_normal((384, d_sae)).astype(np.float32)
        w /= np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
        rand_weights[rs] = torch.from_numpy(w).to(device=device)

    n_seq = len(seq_sources)
    native_max = np.zeros((n_seq, 384), dtype=np.float32)
    native_mean = np.zeros((n_seq, 384), dtype=np.float32)
    pca_max = np.zeros((n_seq, 384), dtype=np.float32)
    pca_mean = np.zeros((n_seq, 384), dtype=np.float32)
    s1a_pca_max = np.zeros((n_seq, 384), dtype=np.float32) if has_s1a_pca else None
    s1a_pca_mean = np.zeros((n_seq, 384), dtype=np.float32) if has_s1a_pca else None

    # Sparse CSR builders for Trial 140 and each of the 5 Random 32K TopK-32 seeds (both max & mean!)
    sparse_keys = ["trial_140"] + [f"random_32k_seed_{rs}" for rs in random_seeds]
    indptrs = {sk: np.zeros(n_seq + 1, dtype=np.int64) for sk in sparse_keys}
    idx_lists: dict[str, list[np.ndarray]] = {sk: [] for sk in sparse_keys}
    max_lists: dict[str, list[np.ndarray]] = {sk: [] for sk in sparse_keys}
    mean_lists: dict[str, list[np.ndarray]] = {sk: [] for sk in sparse_keys}

    def _accum_sparse(key: str, local_i: int, L: int, vals_seq: np.ndarray, idxs_seq: np.ndarray) -> None:
        pm = vals_seq > 0.0
        if not pm.any():
            indptrs[key][local_i + 1] = indptrs[key][local_i]
            return
        ff = idxs_seq[pm]
        vv = vals_seq[pm]
        order = np.lexsort((-vv, ff))
        f_s = ff[order]
        v_s = vv[order]
        uniq_f, start_idx = np.unique(f_s, return_index=True)
        max_v = v_s[start_idx]
        mean_v = (np.add.reduceat(v_s.astype(np.float64), start_idx) / float(L)).astype(np.float32)
        idx_lists[key].append(uniq_f.astype(np.int32))
        max_lists[key].append(max_v.astype(np.float32))
        mean_lists[key].append(mean_v)
        indptrs[key][local_i + 1] = indptrs[key][local_i] + len(uniq_f)

    cursor = 0
    with torch.inference_mode():
        while cursor < n_seq:
            b_ids = []
            b_lens = []
            b_slices = []
            b_toks = 0
            while cursor < n_seq:
                raw_t, a, L = seq_sources[cursor]
                if b_toks > 0 and b_toks + L > token_batch_size:
                    break
                b_slices.append(raw_t[a : a + L])
                b_ids.append(cursor)
                b_lens.append(L)
                b_toks += L
                cursor += 1

            xb = torch.cat(b_slices, dim=0).to(device=device, dtype=torch.float32)
            xn = (xb - mean_t) / std_t

            # Dense bases
            xpca = (xn - pca_c_t) @ pca_w_t
            xn_np = xn.cpu().numpy()
            xpca_np = xpca.cpu().numpy()
            if has_s1a_pca:
                xs1a_np = ((xn - s1a_c_t) @ s1a_w_t).cpu().numpy()

            # Trial 140 sparse top-k
            t140_vals, t140_idx = torch.topk(torch.relu(sae.encode_pre(xn)), k=k, dim=-1)
            t140_v_np = t140_vals.cpu().numpy()
            t140_i_np = t140_idx.cpu().numpy().astype(np.int32)

            # 5-seed Random 32K TopK-32
            rand_out = {}
            for rs in random_seeds:
                rv, ri = torch.topk(torch.relu(xn @ rand_weights[rs]), k=k, dim=-1)
                rand_out[rs] = (rv.cpu().numpy(), ri.cpu().numpy().astype(np.int32))

            off = 0
            for local_i, L in zip(b_ids, b_lens):
                native_max[local_i] = xn_np[off : off + L].max(axis=0)
                native_mean[local_i] = xn_np[off : off + L].mean(axis=0)
                pca_max[local_i] = xpca_np[off : off + L].max(axis=0)
                pca_mean[local_i] = xpca_np[off : off + L].mean(axis=0)
                if has_s1a_pca:
                    assert s1a_pca_max is not None and s1a_pca_mean is not None
                    s1a_pca_max[local_i] = xs1a_np[off : off + L].max(axis=0)
                    s1a_pca_mean[local_i] = xs1a_np[off : off + L].mean(axis=0)
                _accum_sparse("trial_140", local_i, L, t140_v_np[off : off + L], t140_i_np[off : off + L])
                for rs in random_seeds:
                    rv_np, ri_np = rand_out[rs]
                    _accum_sparse(
                        f"random_32k_seed_{rs}", local_i, L, rv_np[off : off + L], ri_np[off : off + L]
                    )
                off += L

    def _finalize(key: str) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        idxs = np.concatenate(idx_lists[key]) if idx_lists[key] else np.empty(0, dtype=np.int32)
        mxs = np.concatenate(max_lists[key]) if max_lists[key] else np.empty(0, dtype=np.float32)
        mns = np.concatenate(mean_lists[key]) if mean_lists[key] else np.empty(0, dtype=np.float32)
        return (
            sp.csr_matrix((mxs, idxs.copy(), indptrs[key].copy()), shape=(n_seq, d_sae)),
            sp.csr_matrix((mns, idxs.copy(), indptrs[key].copy()), shape=(n_seq, d_sae)),
        )

    out: dict[str, Any] = {
        "native_384_max": native_max,
        "native_384_mean": native_mean,
        "pca_384_corpus_matched_max": pca_max,
        "pca_384_corpus_matched_mean": pca_mean,
        "pca_32_corpus_matched_max": pca_max[:, :32],
        "pca_32_corpus_matched_mean": pca_mean[:, :32],
    }
    if has_s1a_pca:
        out["pca_384_s1a70_train_non_equiv_max"] = s1a_pca_max
        out["pca_384_s1a70_train_non_equiv_mean"] = s1a_pca_mean

    t140_mx, t140_mn = _finalize("trial_140")
    out["trial_140_sae_max"] = t140_mx
    out["trial_140_sae_mean"] = t140_mn
    for rs in random_seeds:
        rmx, rmn = _finalize(f"random_32k_seed_{rs}")
        out[f"random_32k_topk32_seed{rs}_max"] = rmx
        out[f"random_32k_topk32_seed{rs}_mean"] = rmn
    return out


def evaluate_equalized_baselines_on_cohort(
    cohort_name: str,
    df: pd.DataFrame,
    rep_mats: dict[str, Any],
    random_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005),
    n_folds: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run equalized 5-fold cluster-aware CV + paired cluster bootstrap for one cohort.

    Returns:
      - summary_df: one row per (cohort, representation, pooling) comparing vs Trial 140 of the
        SAME pooling mode (max vs Trial 140 max; mean vs Trial 140 mean) plus Trial 140 max ref.
      - random_seeds_df: all 5 individual Random 32K TopK-32 seed runs (max & mean) so
        initialization variance (mean +/- SD) is reported explicitly alongside sampling CI.
    """
    y = (df["class_label"].to_numpy() == 1).astype(np.int8)
    clusters = df["cluster_id"].to_numpy()
    n_seq = len(y)
    n_pos = int(y.sum())
    n_clu = int(pd.Series(clusters).nunique())
    n_pos_clu = int(pd.Series(clusters[y == 1]).nunique())
    clu_w = _sequence_and_cluster_weights(clusters)
    seq_noskill = float(n_pos / n_seq)
    cw_noskill = float(clu_w[y == 1].sum() / clu_w.sum())

    # Compute Trial 140 OOF references for BOTH max and mean pooling
    ref_cv = {
        "max": cluster_cv_single_best_equalized(
            rep_mats["trial_140_sae_max"], y, clusters, n_folds=n_folds, seed=seed, signed_directions=False
        ),
        "mean": cluster_cv_single_best_equalized(
            rep_mats["trial_140_sae_mean"], y, clusters, n_folds=n_folds, seed=seed, signed_directions=False
        ),
    }

    specs = [
        ("trial_140_sae", "max", "trial_140_sae_max", 32768, False, "benign_train_only_no_s1a", True),
        ("trial_140_sae", "mean", "trial_140_sae_mean", 32768, False, "benign_train_only_no_s1a", True),
        ("native_progen3_384", "max", "native_384_max", 384, True, "pretrained_progen3_no_sae_fit", True),
        ("native_progen3_384", "mean", "native_384_mean", 384, True, "pretrained_progen3_no_sae_fit", True),
        ("pca_384_corpus_matched", "max", "pca_384_corpus_matched_max", 384, True, "benign_train_only_no_s1a", True),
        ("pca_384_corpus_matched", "mean", "pca_384_corpus_matched_mean", 384, True, "benign_train_only_no_s1a", True),
        ("pca_32_corpus_matched", "max", "pca_32_corpus_matched_max", 32, True, "benign_train_only_no_s1a", True),
        ("pca_32_corpus_matched", "mean", "pca_32_corpus_matched_mean", 32, True, "benign_train_only_no_s1a", True),
    ]
    if "pca_384_s1a70_train_non_equiv_max" in rep_mats:
        specs.extend(
            [
                ("pca_384_s1a70_train_non_equiv", "max", "pca_384_s1a70_train_non_equiv_max", 384, True, "non_equivalent_includes_s1a", False),
                ("pca_384_s1a70_train_non_equiv", "mean", "pca_384_s1a70_train_non_equiv_mean", 384, True, "non_equivalent_includes_s1a", False),
            ]
        )

    rows: list[dict[str, Any]] = []
    for rep_name, pooling, mat_key, n_dims, signed, train_scope, is_equalized in specs:
        cv = ref_cv[pooling] if rep_name == "trial_140_sae" else cluster_cv_single_best_equalized(
            rep_mats[mat_key], y, clusters, n_folds=n_folds, seed=seed, signed_directions=signed
        )
        boot = _paired_cluster_bootstrap_weighted(
            y, cv["oof_scores"], ref_cv[pooling]["oof_scores"], clusters, n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "cohort": cohort_name,
                "representation": rep_name,
                "pooling": pooling,
                "candidate_directions": n_dims,
                "signed_direction_allowed": signed,
                "training_corpus_scope": train_scope,
                "corpus_matched_equalized": is_equalized,
                "n_sequences": n_seq,
                "n_positive_sequences": n_pos,
                "n_clusters": n_clu,
                "n_positive_clusters": n_pos_clu,
                "seq_noskill_auprc": round(seq_noskill, 6),
                "cw_noskill_auprc": round(cw_noskill, 6),
                "n_unique_cv_dirs": cv["n_unique_selected_dirs"],
                "fold_mean_auroc": round(cv["fold_mean_auroc"], 6),
                "fold_mean_auprc": round(cv["fold_mean_auprc"], 6),
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in boot.items()},
                "init_seed_count": 1,
                "init_auroc_sd": np.nan,
                "init_auprc_sd": np.nan,
                "ci_scope": "conditional_on_fixed_5fold_oof_predictions",
            }
        )

    # Multi-seed Random 32K TopK-32 (5 independent seeds, both max & mean!)
    rand_rows: list[dict[str, Any]] = []
    for pooling in ("max", "mean"):
        seed_boots = []
        seed_cvs = []
        for rs in random_seeds:
            cv = cluster_cv_single_best_equalized(
                rep_mats[f"random_32k_topk32_seed{rs}_{pooling}"],
                y,
                clusters,
                n_folds=n_folds,
                seed=seed,
                signed_directions=False,
            )
            boot = _paired_cluster_bootstrap_weighted(
                y, cv["oof_scores"], ref_cv[pooling]["oof_scores"], clusters, n_boot=n_boot, seed=seed
            )
            seed_boots.append(boot)
            seed_cvs.append(cv)
            rand_rows.append(
                {
                    "cohort": cohort_name,
                    "representation": "random_32k_topk32",
                    "pooling": pooling,
                    "random_seed": int(rs),
                    "candidate_directions": 32768,
                    "n_sequences": n_seq,
                    "n_clusters": n_clu,
                    "seq_noskill_auprc": round(seq_noskill, 6),
                    "cw_noskill_auprc": round(cw_noskill, 6),
                    "n_unique_cv_dirs": cv["n_unique_selected_dirs"],
                    "fold_mean_auroc": round(cv["fold_mean_auroc"], 6),
                    "fold_mean_auprc": round(cv["fold_mean_auprc"], 6),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in boot.items()},
                }
            )
        # Aggregate across 5 random seeds (mean across seeds + SD initialization variance;
        # report median-seed paired bootstrap CI alongside seed SD!)
        seq_aucs = np.array([b["seq_oof_auroc"] for b in seed_boots])
        seq_prcs = np.array([b["seq_oof_auprc"] for b in seed_boots])
        cw_aucs = np.array([b["cw_oof_auroc"] for b in seed_boots])
        cw_prcs = np.array([b["cw_oof_auprc"] for b in seed_boots])
        med_i = int(np.argsort(seq_aucs)[len(seq_aucs) // 2])
        med_boot = seed_boots[med_i]
        rows.append(
            {
                "cohort": cohort_name,
                "representation": "random_32k_topk32_5seed_mean",
                "pooling": pooling,
                "candidate_directions": 32768,
                "signed_direction_allowed": False,
                "training_corpus_scope": "untrained_width_matched_k32_5seeds",
                "corpus_matched_equalized": True,
                "n_sequences": n_seq,
                "n_positive_sequences": n_pos,
                "n_clusters": n_clu,
                "n_positive_clusters": n_pos_clu,
                "seq_noskill_auprc": round(seq_noskill, 6),
                "cw_noskill_auprc": round(cw_noskill, 6),
                "n_unique_cv_dirs": int(np.median([c["n_unique_selected_dirs"] for c in seed_cvs])),
                "fold_mean_auroc": round(float(np.mean([c["fold_mean_auroc"] for c in seed_cvs])), 6),
                "fold_mean_auprc": round(float(np.mean([c["fold_mean_auprc"] for c in seed_cvs])), 6),
                "seq_oof_auroc": round(float(seq_aucs.mean()), 6),
                "seq_oof_auroc_ci_low": round(med_boot["seq_oof_auroc_ci_low"], 6),
                "seq_oof_auroc_ci_high": round(med_boot["seq_oof_auroc_ci_high"], 6),
                "seq_oof_auprc": round(float(seq_prcs.mean()), 6),
                "seq_oof_auprc_ci_low": round(med_boot["seq_oof_auprc_ci_low"], 6),
                "seq_oof_auprc_ci_high": round(med_boot["seq_oof_auprc_ci_high"], 6),
                "seq_delta_auroc_vs_ref": round(float(np.mean([b["seq_delta_auroc_vs_ref"] for b in seed_boots])), 6),
                "seq_delta_auroc_ci_low": round(med_boot["seq_delta_auroc_ci_low"], 6),
                "seq_delta_auroc_ci_high": round(med_boot["seq_delta_auroc_ci_high"], 6),
                "seq_delta_auprc_vs_ref": round(float(np.mean([b["seq_delta_auprc_vs_ref"] for b in seed_boots])), 6),
                "seq_delta_auprc_ci_low": round(med_boot["seq_delta_auprc_ci_low"], 6),
                "seq_delta_auprc_ci_high": round(med_boot["seq_delta_auprc_ci_high"], 6),
                "cw_oof_auroc": round(float(cw_aucs.mean()), 6),
                "cw_oof_auroc_ci_low": round(med_boot["cw_oof_auroc_ci_low"], 6),
                "cw_oof_auroc_ci_high": round(med_boot["cw_oof_auroc_ci_high"], 6),
                "cw_oof_auprc": round(float(cw_prcs.mean()), 6),
                "cw_oof_auprc_ci_low": round(med_boot["cw_oof_auprc_ci_low"], 6),
                "cw_oof_auprc_ci_high": round(med_boot["cw_oof_auprc_ci_high"], 6),
                "cw_delta_auroc_vs_ref": round(float(np.mean([b["cw_delta_auroc_vs_ref"] for b in seed_boots])), 6),
                "cw_delta_auroc_ci_low": round(med_boot["cw_delta_auroc_ci_low"], 6),
                "cw_delta_auroc_ci_high": round(med_boot["cw_delta_auroc_ci_high"], 6),
                "cw_delta_auprc_vs_ref": round(float(np.mean([b["cw_delta_auprc_vs_ref"] for b in seed_boots])), 6),
                "cw_delta_auprc_ci_low": round(med_boot["cw_delta_auprc_ci_low"], 6),
                "cw_delta_auprc_ci_high": round(med_boot["cw_delta_auprc_ci_high"], 6),
                "n_valid_bootstraps": med_boot["n_valid_bootstraps"],
                "init_seed_count": len(random_seeds),
                "init_auroc_sd": round(float(seq_aucs.std(ddof=1)), 6),
                "init_auprc_sd": round(float(seq_prcs.std(ddof=1)), 6),
                "ci_scope": "median_seed_cluster_ci_plus_5seed_init_sd",
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(rand_rows)
