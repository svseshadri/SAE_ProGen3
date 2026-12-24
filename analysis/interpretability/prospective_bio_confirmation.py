"""Milestone 3B: Prospective Independent Biological Confirmation Library.

Implements strictly vetted UniProtKB/Swiss-Prot cohort acquisition, MMseqs2
70%-identity anti-leakage filtering against the union of all prior splits
(s1a70_train, s1a70_val, s1a70_test, final_cohort.csv, and Stage 1 external cohorts),
length-matched negative control construction (|SMD_length| < 0.10), and strictly
out-of-sample frozen-latent evaluation (ZERO feature re-selection, ZERO scaler/probe
re-fitting, ZERO threshold re-tuning on prospective data).
"""
from __future__ import annotations

import json
import math
import re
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from analysis.fidelity.independent_confirmation import kish_effective_cluster_count
from analysis.interpretability.incremental_value import (
    S1A_FORBIDDEN_XREFS,
    UNIPROT_SEARCH_URL,
    VALID_AA_SET,
    _paired_cluster_bootstrap_weighted,
    _sequence_and_cluster_weights,
    _sparse_exact_auroc_auprc,
)
from analysis.interpretability.stage2_interpretability import (
    ACT_SITE_REGEX,
    _binary_metrics_weighted,
    _fast_binned_cluster_bootstrap_auprc,
    _paired_cluster_bootstrap_binary,
    _token_cluster_weights,
)
from topk_sae.models.in_distribution_training import sha256_file


SWISSPROT_FIELDS = [
    "accession",
    "id",
    "reviewed",
    "organism_name",
    "organism_id",
    "length",
    "sequence",
    "ec",
    "ft_act_site",
    "xref_interpro",
    "xref_prosite",
    "xref_pfam",
]

# Authoritative UniProtKB/Swiss-Prot (reviewed-only) queries
PROSPECTIVE_S1A_QUERY = (
    "reviewed:true AND (xref:InterPro-IPR001314 OR xref:Pfam-PF00089) "
    "AND length:[150 TO 600]"
)

PROSPECTIVE_S8_QUERY = (
    "reviewed:true AND xref:InterPro-IPR000209 AND length:[150 TO 600] "
    "NOT xref:InterPro-IPR001314 NOT xref:InterPro-IPR001254 "
    "NOT xref:InterPro-IPR009003 NOT xref:InterPro-IPR043504 "
    "NOT xref:PROSITE-PS00134 NOT xref:PROSITE-PS00135 NOT xref:Pfam-PF00089"
)

PROSPECTIVE_BG_BAND_QUERIES: list[tuple[str, str]] = [
    (
        "bg_150_300",
        "reviewed:true AND xref:InterPro-* AND length:[150 TO 300] "
        "NOT xref:InterPro-IPR001314 NOT xref:InterPro-IPR001254 "
        "NOT xref:InterPro-IPR009003 NOT xref:InterPro-IPR043504 "
        "NOT xref:PROSITE-PS00134 NOT xref:PROSITE-PS00135 NOT xref:Pfam-PF00089 "
        "NOT xref:InterPro-IPR000209",
    ),
    (
        "bg_301_450",
        "reviewed:true AND xref:InterPro-* AND length:[301 TO 450] "
        "NOT xref:InterPro-IPR001314 NOT xref:InterPro-IPR001254 "
        "NOT xref:InterPro-IPR009003 NOT xref:InterPro-IPR043504 "
        "NOT xref:PROSITE-PS00134 NOT xref:PROSITE-PS00135 NOT xref:Pfam-PF00089 "
        "NOT xref:InterPro-IPR000209",
    ),
    (
        "bg_451_600",
        "reviewed:true AND xref:InterPro-* AND length:[451 TO 600] "
        "NOT xref:InterPro-IPR001314 NOT xref:InterPro-IPR001254 "
        "NOT xref:InterPro-IPR009003 NOT xref:InterPro-IPR043504 "
        "NOT xref:PROSITE-PS00134 NOT xref:PROSITE-PS00135 NOT xref:Pfam-PF00089 "
        "NOT xref:InterPro-IPR000209",
    ),
]

# Segregated authoritative UniProtKB (IPR001314-verified) EC specificity queries
# Spanning both [150..320] and [321..600] so non-overlapping (<70%-ID) Trypsin, Kallikrein,
# Chymotrypsin, and Elastase clusters are captured cleanly after MMseqs2 anti-leakage.
PROSPECTIVE_EC_SUBCLASS_QUERIES: dict[str, str] = {
    "ec_3_4_21_4_trypsin_321_600": "xref:InterPro-IPR001314 AND ec:3.4.21.4 AND length:[321 TO 600]",
    "ec_3_4_21_4_trypsin_150_320": "xref:InterPro-IPR001314 AND ec:3.4.21.4 AND length:[150 TO 320]",
    "ec_3_4_21_35_kallikrein": "xref:InterPro-IPR001314 AND ec:3.4.21.35 AND length:[150 TO 600]",
    "ec_3_4_21_1_chymotrypsin": "xref:InterPro-IPR001314 AND protein_name:chymotrypsin AND ec:3.4.21.1 AND length:[150 TO 600]",
    "ec_3_4_21_36_elastase": "xref:InterPro-IPR001314 AND ec:3.4.21.36 AND length:[150 TO 600]",
}

# Frozen Milestone 2B cross-seed matched biological anchors (DO NOT RE-SELECT)
FROZEN_M2B_ANCHORS: dict[str, dict[int, int]] = {
    "act_site_ser_exact_1aa": {42: 10234, 137: 14459, 256: 25253},
    "act_site_his_exact_1aa": {42: 31293, 137: 23839, 256: 5679},
    "s1_pocket_val213_entry_p14": {42: 26540, 137: 6413, 256: 11279},
    "s1_pocket_wall_pgvy_p31": {42: 5741, 137: 24707, 256: 31048},
}

# Frozen Trial 140 modal fold directions from Milestone 2B (DO NOT RE-SELECT)
FROZEN_TRIAL140_ANCHORS: dict[str, int] = {
    "act_site_his_exact_1aa": 22062,
    "act_site_ser_exact_1aa": 18168,
}


def fetch_swissprot_vetted(
    query: str,
    max_rows: int,
    raw_output_path: Path,
    exclude_s1a_xrefs: bool,
    reviewed_only: bool = True,
    page_size: int = 500,
    timeout: int = 60,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch reviewed Swiss-Prot sequences exclusively from UniProtKB REST API with provenance."""
    raw_output_path = Path(raw_output_path)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)

    params: dict[str, Any] | None = {
        "query": query,
        "format": "tsv",
        "fields": ",".join(SWISSPROT_FIELDS),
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
        time.sleep(0.15)

    raw_df = pd.concat(frames, ignore_index=True).iloc[:max_rows].copy() if frames else pd.DataFrame()
    raw_df.to_csv(raw_output_path, sep="\t", index=False)

    rename_map = {
        "Entry": "accession",
        "Entry Name": "entry_name",
        "Reviewed": "reviewed",
        "Organism": "organism",
        "Organism (ID)": "taxon_id",
        "Length": "length",
        "Sequence": "sequence",
        "EC number": "ec_number",
        "Active site": "active_site",
        "InterPro": "interpro_ids",
        "PROSITE": "prosite_ids",
        "Pfam": "pfam_ids",
    }
    df = raw_df.rename(columns=rename_map).copy()
    for c in ["ec_number", "active_site", "interpro_ids", "prosite_ids", "pfam_ids"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["reviewed"] = df["reviewed"].astype(str).str.strip().str.lower().eq("reviewed")
    df["length"] = pd.to_numeric(df["length"], errors="coerce")

    # Enforce standard 20 AAs, length [150, 600], optional reviewed-only Swiss-Prot filter, deduplication
    seq_ok = df["sequence"].apply(
        lambda s: isinstance(s, str) and 150 <= len(s) <= 600 and set(s).issubset(VALID_AA_SET)
    )
    valid = (df["reviewed"] & seq_ok) if reviewed_only else seq_ok
    df = df[valid].copy()
    df = df.drop_duplicates(subset=["accession"]).drop_duplicates(subset=["sequence"]).copy()

    n_xref_removed = 0
    if exclude_s1a_xrefs:
        def _has_forbidden(row: pd.Series) -> bool:
            tokens = set()
            for col in ("interpro_ids", "prosite_ids", "pfam_ids"):
                tokens.update(t.strip() for t in str(row[col]).split(";") if t.strip())
            return bool(tokens & S1A_FORBIDDEN_XREFS)

        n_before = len(df)
        df = df[~df.apply(_has_forbidden, axis=1)].copy()
        n_xref_removed = n_before - len(df)

    df = df.reset_index(drop=True)
    provenance = {
        "database": (
            "UniProtKB/Swiss-Prot REST API (reviewed-only)"
            if reviewed_only
            else "UniProtKB REST API (IPR001314-verified, reviewed+TrEMBL)"
        ),
        "release": release,
        "release_date": release_date,
        "exact_query": query,
        "request_url": first_request_url,
        "total_matching_in_uniprot": int(total_available) if total_available and str(total_available).isdigit() else total_available,
        "downloaded_utc": fetched_utc,
        "raw_tsv_path": str(raw_output_path),
        "raw_tsv_sha256": sha256_file(raw_output_path),
        "n_raw_fetched": int(len(raw_df)),
        "n_after_swissprot_aa_dedup_xref": int(len(df)),
        "n_removed_by_xref_screen": int(n_xref_removed),
    }
    return df, provenance


def _write_fasta(df: pd.DataFrame, path: Path, prefix: str = "") -> None:
    with open(path, "w") as fh:
        for acc, seq in zip(df["accession"].astype(str), df["sequence"].astype(str)):
            fh.write(f">{prefix}{acc}\n{seq}\n")


def load_all_prior_sequences_union() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load union of ALL prior sequences across s1a70_{train,val,test}, final_cohort.csv, and Stage 1 external cohorts."""
    sources = {
        "s1a70_train": Path("data/processed/s1a70/s1a70_train.csv"),
        "s1a70_val": Path("data/processed/s1a70/s1a70_val.csv"),
        "s1a70_test": Path("data/processed/s1a70/s1a70_test.csv"),
        "final_cohort_reserved": Path("results/20261210/sprint4/data/final_cohort.csv"),
    }
    stage1_ext_dir = Path("results/20261222/trial_140_incremental_value/cohorts")
    for extra_name in ("hard_negative_s8.csv", "curation_matched.csv"):
        ep = stage1_ext_dir / extra_name
        if ep.exists():
            sources[f"stage1_{extra_name[:-4]}"] = ep

    frames: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    for name, path in sources.items():
        cols = pd.read_csv(path, nrows=0).columns
        usecols = [c for c in ("accession", "sequence", "class_label") if c in cols]
        d = pd.read_csv(path, usecols=usecols)
        if "class_label" not in d.columns:
            d["class_label"] = 0
        counts[name] = int(len(d))
        frames.append(d[["accession", "sequence", "class_label"]])

    union_df = pd.concat(frames, ignore_index=True)
    union_df["accession"] = union_df["accession"].astype(str)
    union_df["sequence"] = union_df["sequence"].astype(str)
    # Keep max class_label per accession so any S1A sequence is tagged as S1A
    union_df = union_df.sort_values("class_label", ascending=False).drop_duplicates("accession").reset_index(drop=True)
    counts["union_unique_accessions"] = int(len(union_df))
    counts["union_unique_sequences"] = int(union_df["sequence"].nunique())
    return union_df, counts


def anti_leakage_filter_and_cluster_mmseqs(
    cand_df: pd.DataFrame,
    prior_union_df: pd.DataFrame,
    cluster_prefix: str,
    screen_s1a_contam: bool = False,
    extra_s1a_ref_df: pd.DataFrame | None = None,
    mmseqs_bin: str = "mmseqs",
    leakage_min_seq_id: float = 0.70,
    leakage_cov: float = 0.50,
    cluster_min_seq_id: float = 0.70,
    cluster_cov: float = 0.80,
    contam_min_seq_id: float = 0.30,
    contam_cov: float = 0.50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strict 70%-ID anti-leakage screening (both search AND joint clustering) + prospective 70%-ID clustering.

    Drops any candidate sharing:
      1. Exact accession or exact sequence with ANY prior split.
      2. >=70% sequence identity alignment (mmseqs easy-search) to ANY prior sequence.
      3. A joint 70%-ID MMseqs2 cluster with ANY prior sequence.
      4. (For negative controls) >=30% sequence identity alignment to ANY known S1A protease.
    """
    df = cand_df.copy().reset_index(drop=True)
    n_input = len(df)
    if n_input == 0:
        return df, {"n_input": 0, "n_surviving": 0}

    prior_accs = set(prior_union_df["accession"].astype(str))
    prior_seqs = set(prior_union_df["sequence"].astype(str))
    exact_hit = df["accession"].astype(str).isin(prior_accs) | df["sequence"].astype(str).isin(prior_seqs)
    n_exact_removed = int(exact_hit.sum())
    df = df[~exact_hit].copy().reset_index(drop=True)

    n_search70_removed = 0
    n_joint_cluster70_removed = 0
    n_s1a_contam_removed = 0

    with tempfile.TemporaryDirectory(prefix="mmseqs_m3b_") as tmpdir:
        tmp = Path(tmpdir)
        cand_fa = tmp / "cand.fasta"
        prior_fa = tmp / "prior.fasta"
        joint_fa = tmp / "joint.fasta"
        _write_fasta(df, cand_fa, prefix="CAND__")
        _write_fasta(prior_union_df, prior_fa, prefix="PRIOR__")

        # Step 1: mmseqs easy-search at >=70% sequence identity vs ALL prior sequences
        search_out = tmp / "search70.tsv"
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(cand_fa), str(prior_fa), str(search_out), str(tmp / "t_s70"),
                "--min-seq-id", str(leakage_min_seq_id),
                "-c", str(leakage_cov),
                "--cov-mode", "0",
                "--format-output", "query,target,pident,qcov,tcov",
                "-v", "0",
            ],
            check=True,
        )
        hit70_accs: set[str] = set()
        if search_out.exists() and search_out.stat().st_size > 0:
            sdf = pd.read_csv(search_out, sep="\t", header=None, names=["q", "t", "pident", "qcov", "tcov"])
            hit70_accs = {q.replace("CAND__", "", 1) for q in sdf["q"].astype(str)}

        # Step 2: Joint 70%-ID clustering (cand + prior) — drop any candidate in a cluster containing any PRIOR__ member
        with open(joint_fa, "w") as out_fh:
            out_fh.write(cand_fa.read_text())
            out_fh.write(prior_fa.read_text())
        j_pref = tmp / "joint_clu"
        subprocess.run(
            [
                mmseqs_bin, "easy-cluster", str(joint_fa), str(j_pref), str(tmp / "t_j70"),
                "--min-seq-id", str(cluster_min_seq_id),
                "-c", str(cluster_cov),
                "--cov-mode", "0",
                "-v", "0",
            ],
            check=True,
        )
        j_tsv = Path(f"{j_pref}_cluster.tsv")
        jdf = pd.read_csv(j_tsv, sep="\t", header=None, names=["rep", "mem"])
        prior_reps = set(jdf.loc[jdf["mem"].astype(str).str.startswith("PRIOR__"), "rep"].astype(str))
        joint_hit_accs = {
            m.replace("CAND__", "", 1)
            for m in jdf.loc[jdf["rep"].astype(str).isin(prior_reps) & jdf["mem"].astype(str).str.startswith("CAND__"), "mem"].astype(str)
        }

        n_search70_removed = int(df["accession"].astype(str).isin(hit70_accs).sum())
        df = df[~df["accession"].astype(str).isin(hit70_accs)].copy().reset_index(drop=True)
        n_joint_cluster70_removed = int(df["accession"].astype(str).isin(joint_hit_accs).sum())
        df = df[~df["accession"].astype(str).isin(joint_hit_accs)].copy().reset_index(drop=True)

        # Step 3: Optional remote-homolog S1A anti-contamination for S8 / BG negatives (>=30% ID)
        if screen_s1a_contam and not df.empty:
            s1a_parts = [prior_union_df[prior_union_df["class_label"] == 1][["accession", "sequence"]]]
            if extra_s1a_ref_df is not None and not extra_s1a_ref_df.empty:
                s1a_parts.append(extra_s1a_ref_df[["accession", "sequence"]])
            s1a_all = pd.concat(s1a_parts, ignore_index=True).drop_duplicates("accession")
            cand2_fa = tmp / "cand2.fasta"
            s1a_fa = tmp / "s1a_all.fasta"
            _write_fasta(df, cand2_fa)
            _write_fasta(s1a_all, s1a_fa)
            c_out = tmp / "contam30.tsv"
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(cand2_fa), str(s1a_fa), str(c_out), str(tmp / "t_c30"),
                    "--min-seq-id", str(contam_min_seq_id),
                    "-c", str(contam_cov),
                    "--cov-mode", "0",
                    "--format-output", "query,target,pident,qcov,tcov",
                    "-v", "0",
                ],
                check=True,
            )
            contam_accs: set[str] = set()
            if c_out.exists() and c_out.stat().st_size > 0:
                cdf = pd.read_csv(c_out, sep="\t", header=None, names=["q", "t", "pident", "qcov", "tcov"])
                contam_accs = set(cdf["q"].astype(str))
            n_s1a_contam_removed = int(df["accession"].astype(str).isin(contam_accs).sum())
            df = df[~df["accession"].astype(str).isin(contam_accs)].copy().reset_index(drop=True)

        # Step 4: Independent 70%-ID clustering of surviving prospective sequences
        if not df.empty:
            surv_fa = tmp / "surv.fasta"
            _write_fasta(df, surv_fa)
            s_pref = tmp / "surv_clu"
            subprocess.run(
                [
                    mmseqs_bin, "easy-cluster", str(surv_fa), str(s_pref), str(tmp / "t_surv"),
                    "--min-seq-id", str(cluster_min_seq_id),
                    "-c", str(cluster_cov),
                    "--cov-mode", "0",
                    "-v", "0",
                ],
                check=True,
            )
            stsv = Path(f"{s_pref}_cluster.tsv")
            sdf_c = pd.read_csv(stsv, sep="\t", header=None, names=["rep", "mem"])
            mem_to_rep = dict(zip(sdf_c["mem"].astype(str), sdf_c["rep"].astype(str)))
            df["cluster_id"] = df["accession"].astype(str).map(lambda a: f"{cluster_prefix}__{mem_to_rep.get(a, a)}")

            # Final verification: ZERO >=70% search hits vs prior_union_df
            v_out = tmp / "verify_zero.tsv"
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(surv_fa), str(prior_fa), str(v_out), str(tmp / "t_ver"),
                    "--min-seq-id", str(leakage_min_seq_id),
                    "-c", str(leakage_cov),
                    "--cov-mode", "0",
                    "--format-output", "query,target,pident",
                    "-v", "0",
                ],
                check=True,
            )
            n_verify_hits = 0
            if v_out.exists() and v_out.stat().st_size > 0:
                n_verify_hits = int(len(pd.read_csv(v_out, sep="\t", header=None)))
            if n_verify_hits != 0:
                raise RuntimeError(f"Post-filter anti-leakage verification failed: {n_verify_hits} hits remain!")
        else:
            df["cluster_id"] = []
            n_verify_hits = 0

    audit = {
        "n_input": int(n_input),
        "n_removed_exact_acc_or_seq": int(n_exact_removed),
        "n_removed_mmseqs_search70": int(n_search70_removed),
        "n_removed_mmseqs_joint_cluster70": int(n_joint_cluster70_removed),
        "n_removed_s1a_contam30": int(n_s1a_contam_removed),
        "n_surviving_sequences": int(len(df)),
        "n_surviving_clusters_70id": int(df["cluster_id"].nunique()) if not df.empty else 0,
        "kish_g_eff": round(kish_effective_cluster_count(df["cluster_id"]), 4) if not df.empty else 0.0,
        "post_filter_verify_70id_hits_vs_prior": int(n_verify_hits),
        "zero_prior_overlap_verified": bool(n_verify_hits == 0),
    }
    return df, audit


def length_match_background(
    s1a_df: pd.DataFrame,
    bg_df: pd.DataFrame,
    target_ratio: float = 2.0,
    n_bins: int = 12,
    seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Deterministically nearest-neighbor length-match reviewed BG sequences to S1A (|SMD_length| < 0.10)."""
    del n_bins
    rng = np.random.default_rng(seed)
    s_len = s1a_df["sequence"].str.len().to_numpy(dtype=np.float64)
    b_len = bg_df["sequence"].str.len().to_numpy(dtype=np.float64)

    k_per = max(1, int(round(target_ratio)))
    k_per = min(k_per, max(1, len(bg_df) // max(len(s1a_df), 1)))

    # Shuffle ties deterministically, then match each S1A protein to its k_per nearest unused BG lengths
    bg_perm = rng.permutation(len(bg_df))
    bg_lens_perm = b_len[bg_perm]
    avail_mask = np.ones(len(bg_df), dtype=bool)
    picked_orig: list[int] = []

    s_order = rng.permutation(len(s1a_df))
    for _ in range(k_per):
        for si in s_order:
            avail_idx = np.flatnonzero(avail_mask)
            if len(avail_idx) == 0:
                break
            diffs = np.abs(bg_lens_perm[avail_idx] - s_len[si])
            best_local = int(avail_idx[int(np.argmin(diffs))])
            avail_mask[best_local] = False
            picked_orig.append(int(bg_perm[best_local]))

    matched = bg_df.iloc[sorted(picked_orig)].copy().reset_index(drop=True)
    m_len = matched["sequence"].str.len().to_numpy(dtype=np.float64)
    pooled_sd = math.sqrt(0.5 * (float(np.var(s_len, ddof=1)) + float(np.var(m_len, ddof=1))))
    smd = (float(s_len.mean()) - float(m_len.mean())) / max(pooled_sd, 1e-8)
    return matched, float(smd)


def parse_prospective_act_site_and_ec(s1a_df: pd.DataFrame) -> dict[str, Any]:
    """Parse exact 0-indexed UniProtKB ft_act_site catalytic His/Ser coordinates & EC specificity labels."""
    lengths = s1a_df["sequence"].str.len().to_numpy(dtype=np.int64)
    total_tok = int(lengths.sum())
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    tok_seq_idx = np.repeat(np.arange(len(s1a_df), dtype=np.int64), lengths)

    y_his = np.zeros(total_tok, dtype=np.int8)
    y_ser = np.zeros(total_tok, dtype=np.int8)
    has_his = np.zeros(len(s1a_df), dtype=bool)
    has_ser = np.zeros(len(s1a_df), dtype=bool)
    his_pos = np.full(len(s1a_df), -1, dtype=np.int32)
    ser_pos = np.full(len(s1a_df), -1, dtype=np.int32)
    ec_list: list[set[str]] = []

    for i, row in s1a_df.iterrows():
        seq = str(row["sequence"])
        act_str = str(row.get("active_site", ""))
        coords = [int(m) for m in ACT_SITE_REGEX.findall(act_str)]
        for c1 in coords:
            c0 = c1 - 1
            if 0 <= c0 < len(seq):
                aa = seq[c0]
                if aa == "H":
                    y_his[starts[i] + c0] = 1
                    has_his[i] = True
                    if his_pos[i] < 0:
                        his_pos[i] = c0
                elif aa == "S":
                    y_ser[starts[i] + c0] = 1
                    has_ser[i] = True
                    if ser_pos[i] < 0:
                        ser_pos[i] = c0

        raw_ec = str(row.get("ec_number", ""))
        ecs = {t.strip() for t in re.split(r"[;,\s]+", raw_ec) if t.strip() and t.strip().lower() != "nan"}
        ec_list.append(ecs)

    # Authoritative EC specificity tasks matching Stage 2/3 & M2B definitions
    tryp_set = {"3.4.21.4"}
    chym_set = {"3.4.21.1"}
    basic_set = {"3.4.21.4", "3.4.21.35"}
    hydro_set = {"3.4.21.1", "3.4.21.36"}

    def _build_ec_task(pos_set: set[str], neg_set: set[str]) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros(len(s1a_df), dtype=bool)
        y = np.zeros(len(s1a_df), dtype=np.int8)
        for i, ecs in enumerate(ec_list):
            is_p = bool(ecs & pos_set)
            is_n = bool(ecs & neg_set)
            if is_p and not is_n:
                mask[i] = True
                y[i] = 1
            elif is_n and not is_p:
                mask[i] = True
                y[i] = 0
        return mask, y[mask]

    tc_mask, tc_y = _build_ec_task(tryp_set, chym_set)
    bh_mask, bh_y = _build_ec_task(basic_set, hydro_set)

    return {
        "lengths": lengths,
        "starts": starts,
        "tok_seq_idx": tok_seq_idx,
        "his_pos": his_pos,
        "ser_pos": ser_pos,
        "targets": {
            "act_site_his_exact": {"y_tok": y_his, "seq_mask": has_his},
            "act_site_ser_exact": {"y_tok": y_ser, "seq_mask": has_ser},
        },
        "ec_tasks": {
            "within_s1a_ec_trypsin_vs_chymotrypsin": (tc_mask, tc_y),
            "within_s1a_ec_basic_vs_hydrophobic_s1": (bh_mask, bh_y),
        },
    }


def fit_frozen_k8_circuit_on_discovery(
    X_disc: sp.csr_matrix,
    y_disc: np.ndarray,
    clu_disc: np.ndarray,
    k: int = 8,
    seed: int = 42,
    screen_top_m: int = 64,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> dict[str, Any]:
    """Fit and freeze greedy k-sparse max-pool logistic circuit STRICTLY on discovery cohort.

    Uses the exact Milestone 2B/Stage 3 algorithm (exact AUROC screening -> 3-fold inner
    cluster-CV greedy forward selection maximizing CW-AUROC -> inner-CV C selection ->
    final fit on full discovery cohort). Returned weights/scaler/indices are frozen
    before evaluating on prospective data.
    """
    y = np.asarray(y_disc, dtype=np.int8)
    cw = _sequence_and_cluster_weights(clu_disc)
    X_csc = X_disc.tocsc()
    aucs, _ = _sparse_exact_auroc_auprc(X_csc, y)
    aucs = np.nan_to_num(aucs, nan=0.5)
    eff = np.maximum(aucs, 1.0 - aucs)
    m_take = min(screen_top_m, X_disc.shape[1])
    cand_cols = np.argsort(eff)[::-1][:m_take]
    X_c = X_csc[:, cand_cols].toarray().astype(np.float64)

    # Inner 3-fold cluster-stratified split strictly on discovery cohort
    in_codes, _ = pd.factorize(pd.Series(clu_disc).astype(str), sort=True)
    in_G = int(in_codes.max() + 1)
    in_rng = np.random.default_rng(seed + 777)
    in_cy = np.array([int(y[in_codes == g].mean() >= 0.5) for g in range(in_G)])
    in_pos = in_rng.permutation(np.nonzero(in_cy == 1)[0])
    in_neg = in_rng.permutation(np.nonzero(in_cy == 0)[0])
    in_fold_clu = np.zeros(in_G, dtype=np.int64)
    for ii, g in enumerate(in_pos):
        in_fold_clu[g] = ii % 3
    for ii, g in enumerate(in_neg):
        in_fold_clu[g] = ii % 3
    in_fold_seq = in_fold_clu[in_codes]

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_c)

    selected_local: list[int] = []
    remaining = list(range(len(cand_cols)))
    for _ in range(min(k, len(cand_cols))):
        best_j = remaining[0]
        best_sc = -1.0
        for j_cand in remaining:
            cols = selected_local + [j_cand]
            in_oof = np.zeros(len(y), dtype=np.float64)
            for inf in range(3):
                itr = in_fold_seq != inf
                iva = in_fold_seq == inf
                if len(np.unique(y[itr])) < 2:
                    continue
                clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs")
                clf.fit(X_std[itr][:, cols], y[itr], sample_weight=cw[itr])
                in_oof[iva] = clf.decision_function(X_std[iva][:, cols])
            sc = float(roc_auc_score(y, in_oof, sample_weight=cw))
            if sc > best_sc:
                best_sc = sc
                best_j = j_cand
        selected_local.append(best_j)
        remaining.remove(best_j)

    best_c = c_grid[0]
    best_c_sc = -1.0
    for c_val in c_grid:
        in_oof = np.zeros(len(y), dtype=np.float64)
        for inf in range(3):
            itr = in_fold_seq != inf
            iva = in_fold_seq == inf
            if len(np.unique(y[itr])) < 2:
                continue
            clf = LogisticRegression(C=c_val, max_iter=400, solver="lbfgs")
            clf.fit(X_std[itr][:, selected_local], y[itr], sample_weight=cw[itr])
            in_oof[iva] = clf.decision_function(X_std[iva][:, selected_local])
        sc = float(roc_auc_score(y, in_oof, sample_weight=cw))
        if sc > best_c_sc:
            best_c_sc = sc
            best_c = c_val

    sel_latents = [int(cand_cols[j]) for j in selected_local]
    X_sel = X_csc[:, sel_latents].toarray().astype(np.float64)
    final_scaler = StandardScaler()
    X_sel_std = final_scaler.fit_transform(X_sel)
    clf_final = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs")
    clf_final.fit(X_sel_std, y, sample_weight=cw)
    tr_dec = clf_final.decision_function(X_sel_std)

    return {
        "k": int(len(sel_latents)),
        "selected_latents": sel_latents,
        "selected_C": float(best_c),
        "discovery_inner_cv_cw_auroc": round(float(best_c_sc), 6),
        "scaler_mean": final_scaler.mean_.tolist(),
        "scaler_scale": final_scaler.scale_.tolist(),
        "coef": clf_final.coef_.reshape(-1).tolist(),
        "intercept": float(clf_final.intercept_[0]),
        "train_dec_mean": float(tr_dec.mean()),
        "train_dec_std": float(max(tr_dec.std(), 1e-8)),
    }


def apply_frozen_k8_circuit(X_prosp: sp.csr_matrix, frozen_circuit: dict[str, Any]) -> np.ndarray:
    """Apply frozen discovery k=8 scaler & logistic weights out-of-sample (ZERO refitting)."""
    sel = frozen_circuit["selected_latents"]
    X_sub = X_prosp[:, sel].toarray().astype(np.float64)
    mean = np.asarray(frozen_circuit["scaler_mean"], dtype=np.float64)
    scale = np.where(np.asarray(frozen_circuit["scaler_scale"], dtype=np.float64) == 0.0, 1.0, np.asarray(frozen_circuit["scaler_scale"], dtype=np.float64))
    coef = np.asarray(frozen_circuit["coef"], dtype=np.float64)
    intercept = float(frozen_circuit["intercept"])
    raw_dec = ((X_sub - mean) / scale) @ coef + intercept
    return (raw_dec - float(frozen_circuit["train_dec_mean"])) / float(frozen_circuit["train_dec_std"])


def select_frozen_lt1pct_bg_latent_on_discovery(
    X_disc: sp.csr_matrix,
    y_disc: np.ndarray,
    clu_disc: np.ndarray,
    max_bg_fpr: float = 0.01,
) -> dict[str, Any]:
    """Select the single best <1% BG natural (z > 0) selective latent STRICTLY on discovery cohort."""
    y = np.asarray(y_disc, dtype=np.int8)
    cw = _sequence_and_cluster_weights(clu_disc)
    pos_m = y == 1
    neg_m = y == 0
    pos_w_tot = float(cw[pos_m].sum())
    neg_w_tot = float(cw[neg_m].sum())

    X_csc = X_disc.tocsc()
    bin_X = X_csc.copy()
    bin_X.data = (bin_X.data > 0).astype(np.float64)

    # Vectorized weighted TP and FP across all 32,768 latents simultaneously
    tp_cw = np.asarray((cw * pos_m) @ bin_X).reshape(-1)
    fp_cw = np.asarray((cw * neg_m) @ bin_X).reshape(-1)
    fpr_cw = fp_cw / max(neg_w_tot, 1e-12)
    rec_cw = tp_cw / max(pos_w_tot, 1e-12)
    prec_cw = np.divide(tp_cw, tp_cw + fp_cw, out=np.zeros_like(tp_cw), where=(tp_cw + fp_cw) > 0)
    f1_cw = np.divide(2.0 * prec_cw * rec_cw, prec_cw + rec_cw, out=np.zeros_like(tp_cw), where=(prec_cw + rec_cw) > 0)

    qual = fpr_cw <= max_bg_fpr
    n_qual = int(qual.sum())
    if n_qual == 0:
        best_j = int(np.argmin(fpr_cw))
    else:
        scores = np.where(qual, f1_cw, -1.0)
        best_j = int(np.argmax(scores))

    return {
        "frozen_latent_id": int(best_j),
        "discovery_n_qualifying": n_qual,
        "discovery_cw_f1": round(float(f1_cw[best_j]), 6),
        "discovery_cw_bg_fpr": round(float(fpr_cw[best_j]), 6),
        "discovery_cw_s1a_tpr": round(float(rec_cw[best_j]), 6),
    }
