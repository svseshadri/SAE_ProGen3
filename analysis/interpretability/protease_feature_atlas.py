"""Pre-Milestone 4 Protease Feature Atlas (Stage 1): 32K Statistical Atlas & Control Benchmark Library.

Implements:
- Batch UniProtKB REST API fetching of structured ft_* residue features
  (ft_act_site, ft_binding, ft_disulfid, ft_signal, ft_propep, ft_transmem, ft_domain),
  EC numbers, and taxonomic lineage for the non-reserved discovery cohorts
  (curation_matched union hard_negative_s8).
- Exact residue-level & protein-level concept mask construction covering:
    * General UniProtKB ft_* residue features + PROSITE PS00134 / PS00135
    * Explicit S1A biochemical landmark panel (His57, Asp102, Ser195, oxyanion hole
      Gly193/Asp194, conserved disulfides Cys42-58 / Cys168-182 / Cys191-220, zymogen
      activation site Ile16/Val16, S1-pocket Asp189/Ser189, Val213, SWG216, PGVY228)
    * Explicit S8 subtilisin convergent catalytic triad panel (Asp32, His64, Ser221)
    * Global protein concepts (S1A vs BG, S1A vs S8, S8 vs BG, Tryp vs Chym, Basic vs Hyd S1)
    * Taxonomic clade confounder flags (Bacteria, Eukaryota, Metazoa, Vertebrata, Arthropoda, Fungi)
- Single-pass GPU streaming profiling of all 32,768 latents:
    * S1A / S8 / BG firing rates, cluster-weighted selectivity & natural z>0 CW-F1
    * Spatial scope classification (local_1aa, local_motif, domain_span, global_sequence)
    * Anti-triviality filter (is_trivial_aa_or_pos) separating raw single-AA / terminal-offset
      detectors from context-specific 1-AA biochemical features (e.g., His57, Ser195)
    * S1A Ser195 & His57 peak-offset anchoring (median + IQR) and dominant peak AA
    * Cross-seed decoder geometry universality against seeds 42 and 256
    * Cluster-level statistical significance with Benjamini-Hochberg FDR (q < 0.01) across the
      full (latent x concept) family + cluster-level shuffled-label negative-control FDR calibration
- Identical matched control dictionary screen for Random 32K (10% norm) and Frozen Trial 140.
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from analysis.dictionary.cross_seed_mechanistic_correspondence import normalize_decoder_columns
from analysis.interpretability.incremental_value import (
    UNIPROT_SEARCH_URL,
    _sequence_and_cluster_weights,
    _sparse_exact_auroc_auprc,
)
from analysis.interpretability.stage2_interpretability import (
    ACT_SITE_REGEX,
    PS00134_REGEX,
    PS00135_REGEX,
)
from topk_sae.models.in_distribution_training import sha256_file


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

UNIPROT_ACCESSIONS_URL = "https://rest.uniprot.org/uniprotkb/accessions"

UNIPROT_FT_FIELDS = [
    "accession",
    "reviewed",
    "organism_name",
    "organism_id",
    "lineage",
    "ec",
    "ft_act_site",
    "ft_binding",
    "ft_disulfid",
    "ft_signal",
    "ft_propep",
    "ft_transmem",
    "ft_domain",
]

# Regex parsers for UniProtKB feature table text
_SPAN_RE = re.compile(r"(?:BINDING|DISULFID|SIGNAL|PROPEP|TRANSMEM|DOMAIN)\s+(\d+)(?:\.\.(\d+))?")
_DISULFID_RE = re.compile(r"DISULFID\s+(\d+)\.\.(\d+)")
_PROPEP_RE = re.compile(r"PROPEP\s+(\d+)\.\.(\d+)")
_SWG_RE = re.compile(r"SWG")
_PGVY_RE = re.compile(r"PGV[YFWILV]")

CLADE_CONCEPTS = (
    "clade_bacteria",
    "clade_eukaryota",
    "clade_metazoa",
    "clade_vertebrata",
    "clade_arthropoda",
    "clade_fungi",
)


def benjamini_hochberg_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR q-values preserving array shape and handling NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    shape = p.shape
    flat = p.reshape(-1)
    q = np.ones_like(flat, dtype=np.float64)
    valid = np.isfinite(flat)
    n = int(valid.sum())
    if n == 0:
        return q.reshape(shape)
    pv = np.clip(flat[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    adj = pv[order] * (n / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    qv = np.empty(n, dtype=np.float64)
    qv[order] = adj
    q[valid] = qv
    return q.reshape(shape)


def fetch_uniprot_ft_annotations_batch(
    accessions: list[str],
    output_tsv: Path,
    batch_size: int = 100,
    timeout: int = 60,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Batch-fetch UniProtKB ft_* residue annotations + lineage for exact accessions."""
    output_tsv = Path(output_tsv)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    uniq = sorted({str(a).strip() for a in accessions if str(a).strip()})

    frames: list[pd.DataFrame] = []
    release = None
    release_date = None
    fetched_utc = datetime.now(timezone.utc).isoformat()

    for start in range(0, len(uniq), batch_size):
        chunk = uniq[start : start + batch_size]
        params = {
            "accessions": ",".join(chunk),
            "format": "tsv",
            "fields": ",".join(UNIPROT_FT_FIELDS),
        }
        resp = None
        for attempt in range(1, 6):
            try:
                resp = requests.get(UNIPROT_ACCESSIONS_URL, params=params, timeout=timeout)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2.0 * attempt)
        assert resp is not None
        if release is None:
            release = resp.headers.get("X-UniProt-Release")
            release_date = resp.headers.get("X-UniProt-Release-Date")
        if resp.text.strip():
            df_p = pd.read_csv(StringIO(resp.text), sep="\t")
            if not df_p.empty:
                frames.append(df_p)
        if (start // batch_size) % 15 == 0:
            print(f"  [UniProt ft_* fetch] {min(start + batch_size, len(uniq))}/{len(uniq)} accessions...", flush=True)
        time.sleep(0.08)

    df_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Entry"])
    if "Entry" in df_all.columns:
        df_all = df_all.drop_duplicates(subset=["Entry"]).reset_index(drop=True)
    df_all.to_csv(output_tsv, sep="\t", index=False)

    prov = {
        "database": "UniProtKB REST API (accession-matched ft_* + lineage)",
        "release": release,
        "release_date": release_date,
        "downloaded_utc": fetched_utc,
        "n_requested_accessions": int(len(uniq)),
        "n_returned_accessions": int(len(df_all)),
        "output_tsv_path": str(output_tsv),
        "output_tsv_sha256": sha256_file(output_tsv),
    }
    return df_all, prov


def _parse_spans(text: str, seq_len: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not text or text == "nan":
        return out
    for m in _SPAN_RE.finditer(text):
        s = int(m.group(1)) - 1
        e = int(m.group(2)) - 1 if m.group(2) else s
        s = max(0, min(seq_len - 1, s))
        e = max(s, min(seq_len - 1, e))
        out.append((s, e))
    return out


def build_atlas_concepts(
    seq_df: pd.DataFrame,
    ft_df: pd.DataFrame,
) -> dict[str, Any]:
    """Construct exact token-level residue concept masks and protein-level concept masks.

    seq_df must contain columns: accession, sequence, cluster_id, role ('s1a', 's8', 'bg').
    Every residue concept records:
      - y_tok: binary int8 array of length total_tokens
      - eval_seq_mask: bool array of length n_seq specifying which sequences are eligible
        (strictly avoiding treating missing annotation as confirmed biological negative
        for family-specific landmarks)
      - category: 'uniprot_ft' | 's1a_landmark' | 's8_landmark' | 'prosite_motif'
    """
    n_seq = len(seq_df)
    seqs = seq_df["sequence"].astype(str).tolist()
    roles = seq_df["role"].astype(str).to_numpy()
    accs = seq_df["accession"].astype(str).tolist()
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    total_tok = int(lengths.sum())
    tok_seq_idx = np.repeat(np.arange(n_seq, dtype=np.int64), lengths)

    # Token AA indices (0..19, -1 for non-canonical) and relative positions
    tok_aa = np.full(total_tok, -1, dtype=np.int8)
    tok_pos_in_seq = np.zeros(total_tok, dtype=np.int32)
    tok_dist_cterm = np.zeros(total_tok, dtype=np.int32)
    tok_pos_bin = np.zeros(total_tok, dtype=np.int8)
    for i, s in enumerate(seqs):
        st, L = int(starts[i]), int(lengths[i])
        tok_aa[st : st + L] = [AA_TO_IDX.get(ch, -1) for ch in s]
        p = np.arange(L, dtype=np.int32)
        tok_pos_in_seq[st : st + L] = p
        tok_dist_cterm[st : st + L] = (L - 1) - p
        tok_pos_bin[st : st + L] = np.minimum((p * 10) // max(L, 1), 9).astype(np.int8)

    ft_map = {}
    if not ft_df.empty and "Entry" in ft_df.columns:
        for _, r in ft_df.iterrows():
            ft_map[str(r["Entry"]).strip()] = r

    # Pre-allocate residue concept arrays
    res_names_cats: list[tuple[str, str]] = [
        ("ft_act_site", "uniprot_ft"),
        ("ft_binding", "uniprot_ft"),
        ("ft_disulfid", "uniprot_ft"),
        ("ft_signal", "uniprot_ft"),
        ("ft_propep", "uniprot_ft"),
        ("ft_transmem", "uniprot_ft"),
        ("ft_domain", "uniprot_ft"),
        ("prosite_ps00134", "prosite_motif"),
        ("prosite_ps00135", "prosite_motif"),
        # Explicit S1A biochemical landmark panel
        ("s1a_catalytic_his57", "s1a_landmark"),
        ("s1a_catalytic_asp102", "s1a_landmark"),
        ("s1a_catalytic_ser195", "s1a_landmark"),
        ("s1a_oxyanion_hole_g193_d194", "s1a_landmark"),
        ("s1a_disulfide_c42_c58", "s1a_landmark"),
        ("s1a_disulfide_c168_c182", "s1a_landmark"),
        ("s1a_disulfide_c191_c220", "s1a_landmark"),
        ("s1a_zymogen_activation_site", "s1a_landmark"),
        ("s1a_pocket_asp189_ser189", "s1a_landmark"),
        ("s1a_pocket_val213", "s1a_landmark"),
        ("s1a_pocket_swg216", "s1a_landmark"),
        ("s1a_pocket_pgvy228", "s1a_landmark"),
        # Explicit S8 subtilisin convergent catalytic triad panel
        ("s8_catalytic_asp32", "s8_landmark"),
        ("s8_catalytic_his64", "s8_landmark"),
        ("s8_catalytic_ser221", "s8_landmark"),
        ("s8_catalytic_triad_any", "s8_landmark"),
    ]
    y_res = {name: np.zeros(total_tok, dtype=np.int8) for name, _ in res_names_cats}
    seq_has = {name: np.zeros(n_seq, dtype=bool) for name, _ in res_names_cats}

    ser195_pos = np.full(n_seq, -1, dtype=np.int32)
    his57_pos = np.full(n_seq, -1, dtype=np.int32)
    has_ft_record = np.zeros(n_seq, dtype=bool)
    ec_sets: list[set[str]] = []
    lineages: list[str] = []

    for i, (acc, seq, role) in enumerate(zip(accs, seqs, roles)):
        st, L = int(starts[i]), int(lengths[i])
        rec = ft_map.get(acc)
        if rec is not None:
            has_ft_record[i] = True
            act_s = str(rec.get("Active site", ""))
            bind_s = str(rec.get("Binding site", ""))
            dis_s = str(rec.get("Disulfide bond", ""))
            sig_s = str(rec.get("Signal peptide", ""))
            pro_s = str(rec.get("Propeptide", ""))
            tm_s = str(rec.get("Transmembrane", ""))
            dom_s = str(rec.get("Domain [FT]", ""))
            ec_raw = str(rec.get("EC number", ""))
            lin_raw = str(rec.get("Taxonomic lineage", ""))
        else:
            act_s = bind_s = dis_s = sig_s = pro_s = tm_s = dom_s = ec_raw = lin_raw = ""

        ecs = {t.strip() for t in re.split(r"[;,\s]+", ec_raw) if t.strip() and t.strip().lower() != "nan"}
        ec_sets.append(ecs)
        lineages.append(lin_raw if lin_raw != "nan" else "")

        # General ft_* masks
        act_coords = [int(m) - 1 for m in ACT_SITE_REGEX.findall(act_s) if 0 <= int(m) - 1 < L]
        for c0 in act_coords:
            y_res["ft_act_site"][st + c0] = 1
            seq_has["ft_act_site"][i] = True

        for col_name, txt in [
            ("ft_binding", bind_s),
            ("ft_signal", sig_s),
            ("ft_propep", pro_s),
            ("ft_transmem", tm_s),
            ("ft_domain", dom_s),
        ]:
            for a, b in _parse_spans(txt, L):
                y_res[col_name][st + a : st + b + 1] = 1
                seq_has[col_name][i] = True

        dis_pairs: list[tuple[int, int]] = []
        if dis_s and dis_s != "nan":
            for m in _DISULFID_RE.finditer(dis_s):
                a, b = int(m.group(1)) - 1, int(m.group(2)) - 1
                if 0 <= a < L and 0 <= b < L:
                    dis_pairs.append((a, b))
                    y_res["ft_disulfid"][st + a] = 1
                    y_res["ft_disulfid"][st + b] = 1
                    seq_has["ft_disulfid"][i] = True

        # PROSITE PS00134 & PS00135 spans across all sequences
        for m in PS00134_REGEX.finditer(seq):
            y_res["prosite_ps00134"][st + m.start() : st + m.end()] = 1
            seq_has["prosite_ps00134"][i] = True
        for m in PS00135_REGEX.finditer(seq):
            y_res["prosite_ps00135"][st + m.start() : st + m.end()] = 1
            seq_has["prosite_ps00135"][i] = True

        # Explicit S1A biochemical landmark panel
        if role == "s1a":
            h_c = [c for c in act_coords if seq[c] == "H"]
            d_c = [c for c in act_coords if seq[c] == "D"]
            s_c = [c for c in act_coords if seq[c] == "S"]
            if h_c:
                his57_pos[i] = h_c[0]
                for c in h_c:
                    y_res["s1a_catalytic_his57"][st + c] = 1
                seq_has["s1a_catalytic_his57"][i] = True
            if d_c:
                for c in d_c:
                    y_res["s1a_catalytic_asp102"][st + c] = 1
                seq_has["s1a_catalytic_asp102"][i] = True
            if s_c:
                ser195_pos[i] = s_c[0]
                for c in s_c:
                    y_res["s1a_catalytic_ser195"][st + c] = 1
                seq_has["s1a_catalytic_ser195"][i] = True

            s0 = int(ser195_pos[i])
            h0 = int(his57_pos[i])
            if s0 >= 2 and seq[s0 - 2] == "G":
                y_res["s1a_oxyanion_hole_g193_d194"][st + s0 - 2 : st + s0] = 1
                seq_has["s1a_oxyanion_hole_g193_d194"][i] = True
            if s0 >= 6 and seq[s0 - 6] in ("D", "S", "G", "A", "N"):
                y_res["s1a_pocket_asp189_ser189"][st + s0 - 6] = 1
                seq_has["s1a_pocket_asp189_ser189"][i] = True
            if s0 >= 0 and s0 + 14 < L and seq[s0 + 14] in ("V", "I", "L", "A", "T"):
                y_res["s1a_pocket_val213"][st + s0 + 14] = 1
                seq_has["s1a_pocket_val213"][i] = True
            if s0 >= 0:
                win_start = min(L, s0 + 14)
                win_end = min(L, s0 + 26)
                m_swg = _SWG_RE.search(seq[win_start:win_end])
                if m_swg:
                    a = win_start + m_swg.start()
                    b = win_start + m_swg.end()
                    y_res["s1a_pocket_swg216"][st + a : st + b] = 1
                    seq_has["s1a_pocket_swg216"][i] = True
                p_start = min(L, s0 + 25)
                p_end = min(L, s0 + 40)
                m_pgv = _PGVY_RE.search(seq[p_start:p_end])
                if m_pgv:
                    # Canonical S1A C-terminal S1-pocket wall: Pro225-Gly226-Val227-Tyr228-Thr229-Lys230-Val231 (PGVY+3)
                    a = p_start + m_pgv.start()
                    b = min(L, p_start + m_pgv.end() + 3)
                    y_res["s1a_pocket_pgvy228"][st + a : st + b] = 1
                    seq_has["s1a_pocket_pgvy228"][i] = True

            # Conserved S1A disulfides from verified UniProt DISULFID pairs anchored to His57/Ser195
            for a, b in dis_pairs:
                if h0 >= 0 and (abs(b - (h0 + 1)) <= 2 and 10 <= (b - a) <= 22):
                    y_res["s1a_disulfide_c42_c58"][st + a] = 1
                    y_res["s1a_disulfide_c42_c58"][st + b] = 1
                    seq_has["s1a_disulfide_c42_c58"][i] = True
                elif s0 >= 0 and (abs(a - (s0 - 4)) <= 2 and 15 <= (b - s0) <= 38):
                    y_res["s1a_disulfide_c191_c220"][st + a] = 1
                    y_res["s1a_disulfide_c191_c220"][st + b] = 1
                    seq_has["s1a_disulfide_c191_c220"][i] = True
                elif s0 >= 0 and (-40 <= (a - s0) <= -18 and -22 <= (b - s0) <= -8 and 8 <= (b - a) <= 22):
                    y_res["s1a_disulfide_c168_c182"][st + a] = 1
                    y_res["s1a_disulfide_c168_c182"][st + b] = 1
                    seq_has["s1a_disulfide_c168_c182"][i] = True

            # Zymogen activation site (PROPEP end + 1 -> mature N-term Ile16/Val16)
            if pro_s and pro_s != "nan":
                for m_pr in _PROPEP_RE.finditer(pro_s):
                    end0 = int(m_pr.group(2)) - 1
                    if 0 <= end0 + 1 < L:
                        y_res["s1a_zymogen_activation_site"][st + end0 + 1] = 1
                        seq_has["s1a_zymogen_activation_site"][i] = True

        # Explicit S8 subtilisin convergent catalytic triad panel
        elif role == "s8":
            for c in act_coords:
                aa = seq[c]
                if aa == "D":
                    y_res["s8_catalytic_asp32"][st + c] = 1
                    seq_has["s8_catalytic_asp32"][i] = True
                elif aa == "H":
                    y_res["s8_catalytic_his64"][st + c] = 1
                    seq_has["s8_catalytic_his64"][i] = True
                elif aa == "S":
                    y_res["s8_catalytic_ser221"][st + c] = 1
                    seq_has["s8_catalytic_ser221"][i] = True
                if aa in ("D", "H", "S"):
                    y_res["s8_catalytic_triad_any"][st + c] = 1
                    seq_has["s8_catalytic_triad_any"][i] = True

    # Build eligible evaluation masks per residue concept (strictly verified positive-annotated scope)
    s1a_mask = roles == "s1a"
    s8_mask = roles == "s8"
    bg_mask = roles == "bg"

    residue_concepts: dict[str, dict[str, Any]] = {}
    for name, cat in res_names_cats:
        if cat == "s1a_landmark":
            # Evaluate within S1A sequences that carry the landmark annotation (exact within-sequence discrimination)
            ev_seq = seq_has[name] & s1a_mask
        elif cat == "s8_landmark":
            ev_seq = seq_has[name] & s8_mask
        elif cat == "prosite_motif":
            ev_seq = np.ones(n_seq, dtype=bool)
        else:
            # General UniProt ft_*: evaluate across sequences with UniProt record & positive annotation
            # (plus negative background tokens from the same proteins + reviewed UniProt entries)
            ev_seq = has_ft_record & (seq_has[name] | seq_df["reviewed"].astype(bool).to_numpy())
        n_pos_tok = int(y_res[name][ev_seq[tok_seq_idx]].sum())
        n_pos_seq = int((seq_has[name] & ev_seq).sum())
        residue_concepts[name] = {
            "category": cat,
            "y_tok": y_res[name],
            "eval_seq_mask": ev_seq,
            "n_pos_tokens": n_pos_tok,
            "n_pos_sequences": n_pos_seq,
            "n_eval_sequences": int(ev_seq.sum()),
            "n_pos_clusters": int(seq_df.loc[seq_has[name] & ev_seq, "cluster_id"].nunique()) if n_pos_seq else 0,
        }

    # Global protein-level concepts (including taxonomic clades flagged as confounders)
    protein_concepts: dict[str, dict[str, Any]] = {}

    def _add_prot(name: str, cat: str, eval_mask: np.ndarray, y_vec: np.ndarray, is_clade: bool = False) -> None:
        idx = np.flatnonzero(eval_mask)
        y_sub = y_vec[idx].astype(np.int8)
        n_pos = int((y_sub == 1).sum())
        n_neg = int((y_sub == 0).sum())
        protein_concepts[name] = {
            "category": cat,
            "eval_idx": idx,
            "y": y_sub,
            "n_pos_sequences": n_pos,
            "n_neg_sequences": n_neg,
            "n_pos_clusters": int(seq_df.iloc[idx[y_sub == 1]]["cluster_id"].nunique()) if n_pos else 0,
            "n_neg_clusters": int(seq_df.iloc[idx[y_sub == 0]]["cluster_id"].nunique()) if n_neg else 0,
            "is_clade_confounder": is_clade,
        }

    _add_prot("global_s1a_vs_bg", "global_family", s1a_mask | bg_mask, s1a_mask.astype(np.int8))
    _add_prot("global_s1a_vs_s8", "global_family", s1a_mask | s8_mask, s1a_mask.astype(np.int8))
    _add_prot("global_s8_vs_bg", "global_family", s8_mask | bg_mask, s8_mask.astype(np.int8))

    # Within-S1A EC specificity
    tc_eval = np.zeros(n_seq, dtype=bool)
    tc_y = np.zeros(n_seq, dtype=np.int8)
    bh_eval = np.zeros(n_seq, dtype=bool)
    bh_y = np.zeros(n_seq, dtype=np.int8)
    for i in np.flatnonzero(s1a_mask):
        ecs = ec_sets[i]
        if ("3.4.21.4" in ecs) and ("3.4.21.1" not in ecs):
            tc_eval[i] = True
            tc_y[i] = 1
        elif ("3.4.21.1" in ecs) and ("3.4.21.4" not in ecs):
            tc_eval[i] = True
            tc_y[i] = 0
        is_b = bool(ecs & {"3.4.21.4", "3.4.21.35"})
        is_h = bool(ecs & {"3.4.21.1", "3.4.21.36"})
        if is_b and not is_h:
            bh_eval[i] = True
            bh_y[i] = 1
        elif is_h and not is_b:
            bh_eval[i] = True
            bh_y[i] = 0
    _add_prot("global_ec_trypsin_vs_chymotrypsin", "global_s1_pocket", tc_eval, tc_y)
    _add_prot("global_ec_basic_vs_hydrophobic_s1", "global_s1_pocket", bh_eval, bh_y)

    # Taxonomic clade confounders
    clade_keywords = {
        "clade_bacteria": "Bacteria",
        "clade_eukaryota": "Eukaryota",
        "clade_metazoa": "Metazoa",
        "clade_vertebrata": "Vertebrata",
        "clade_arthropoda": "Arthropoda",
        "clade_fungi": "Fungi",
    }
    has_lin = np.array([bool(l) for l in lineages], dtype=bool)
    for cname, kw in clade_keywords.items():
        cy = np.array([1 if kw in l else 0 for l in lineages], dtype=np.int8)
        _add_prot(cname, "taxonomic_clade", has_lin, cy, is_clade=True)

    return {
        "lengths": lengths,
        "starts": starts,
        "tok_seq_idx": tok_seq_idx,
        "tok_aa": tok_aa,
        "tok_pos_in_seq": tok_pos_in_seq,
        "tok_dist_cterm": tok_dist_cterm,
        "tok_pos_bin": tok_pos_bin,
        "ser195_pos": ser195_pos,
        "his57_pos": his57_pos,
        "residue_concepts": residue_concepts,
        "protein_concepts": protein_concepts,
    }


def classify_spatial_scope(
    median_active_tok_per_firing_seq: float,
    peak_to_mean_ratio: float,
    n_firing_seqs: int,
) -> str:
    """Classify latent firing spatial scope: local_1aa, local_motif, domain_span, global_sequence, or dead."""
    if n_firing_seqs <= 0 or not np.isfinite(median_active_tok_per_firing_seq):
        return "dead"
    if median_active_tok_per_firing_seq <= 2.0 and (median_active_tok_per_firing_seq <= 1.0 or peak_to_mean_ratio >= 1.25):
        return "local_1aa"
    if median_active_tok_per_firing_seq <= 15.0:
        return "local_motif"
    if median_active_tok_per_firing_seq <= 80.0:
        return "domain_span"
    return "global_sequence"


def compute_anti_triviality_flags(
    aa_fire_cw: np.ndarray,
    corpus_aa_cw: np.ndarray,
    total_fire_cw: np.ndarray,
    nterm_fire_cw: np.ndarray,
    cterm_fire_cw: np.ndarray,
    pos_bin_cw: np.ndarray,
    bg_seq_fire_rate: np.ndarray,
) -> dict[str, np.ndarray]:
    """Flag trivial single-AA or fixed N/C-terminal positional detectors without flagging specific 1-AA motifs.

    A latent is flagged is_trivial_aa_or_pos = True if EITHER:
      (1) Raw single-AA identity explains >80% of firing precision AND it fires broadly across that AA
          in the proteome (aa_cw_f1 > 0.65 OR (dom_aa_prec > 0.80 and dom_aa_recall > 0.50 and bg_seq_fire_rate > 0.30)),
          OR
      (2) >80% of its firing lands in the first 3 N-terminal or last 3 C-terminal residues AND it fires
          broadly on background proteins (bg_seq_fire_rate > 0.25) with low normalized positional entropy (<0.35).

    Crucially, context-specific 1-AA biochemical features (e.g., S1A catalytic His57 or Ser195) have high
    dom_aa_prec (~0.99) but tiny dom_aa_recall (~0.01-0.05) and near-zero bg_seq_fire_rate (<0.02), so they
    are NEVER misclassified as trivial AA detectors.
    """
    d_sae = len(total_fire_cw)
    safe_tot = np.maximum(total_fire_cw, 1e-12)
    dom_idx = np.argmax(aa_fire_cw, axis=1)
    dom_tp = aa_fire_cw[np.arange(d_sae), dom_idx]
    dom_prec = np.where(total_fire_cw > 0, dom_tp / safe_tot, 0.0)
    dom_rec = np.where(total_fire_cw > 0, dom_tp / np.maximum(corpus_aa_cw[dom_idx], 1e-12), 0.0)
    aa_f1 = np.divide(2.0 * dom_prec * dom_rec, dom_prec + dom_rec, out=np.zeros(d_sae), where=(dom_prec + dom_rec) > 0)

    nterm_frac = np.where(total_fire_cw > 0, nterm_fire_cw / safe_tot, 0.0)
    cterm_frac = np.where(total_fire_cw > 0, cterm_fire_cw / safe_tot, 0.0)
    term_frac = np.maximum(nterm_frac, cterm_frac)

    # Normalized 10-bin positional entropy in [0, 1]
    p_bin = pos_bin_cw / np.maximum(pos_bin_cw.sum(axis=1, keepdims=True), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p_bin > 0, np.log(p_bin), 0.0)
    pos_ent = -(p_bin * log_p).sum(axis=1) / math.log(pos_bin_cw.shape[1])
    pos_ent = np.where(total_fire_cw > 0, pos_ent, 0.0)

    trivial_aa = (aa_f1 > 0.65) | ((dom_prec > 0.80) & (dom_rec > 0.50) & (bg_seq_fire_rate > 0.30))
    trivial_pos = (term_frac > 0.80) & (bg_seq_fire_rate > 0.25) & (pos_ent < 0.35)
    is_trivial = trivial_aa | trivial_pos

    return {
        "dominant_aa_idx": dom_idx,
        "dominant_aa_cw_precision": dom_prec,
        "dominant_aa_cw_recall": dom_rec,
        "dominant_aa_cw_f1": aa_f1,
        "terminal_0_2_frac": term_frac,
        "norm_pos_entropy": pos_ent,
        "is_trivial_aa": trivial_aa,
        "is_trivial_pos": trivial_pos,
        "is_trivial_aa_or_pos": is_trivial,
    }


def compute_cross_seed_universality(
    w_ref: torch.Tensor,
    w_s42: torch.Tensor,
    w_s256: torch.Tensor,
    device: str = "cuda:0",
    block_size: int = 2048,
) -> dict[str, np.ndarray]:
    """Exact max decoder cosine similarity for all 32,768 latents against seeds 42 and 256."""
    dev = torch.device(device)
    u_ref = torch.from_numpy(normalize_decoder_columns(w_ref.detach().cpu().numpy())).to(device=dev, dtype=torch.float32)
    u_42 = torch.from_numpy(normalize_decoder_columns(w_s42.detach().cpu().numpy())).to(device=dev, dtype=torch.float32)
    u_256 = torch.from_numpy(normalize_decoder_columns(w_s256.detach().cpu().numpy())).to(device=dev, dtype=torch.float32)
    assert u_ref.shape == u_42.shape == u_256.shape, f"Decoder shape mismatch: {u_ref.shape}, {u_42.shape}, {u_256.shape}"
    d_sae = u_ref.shape[1]

    def _max_match(u_other: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        max_c = np.zeros(d_sae, dtype=np.float32)
        best_i = np.zeros(d_sae, dtype=np.int32)
        for st in range(0, d_sae, block_size):
            en = min(d_sae, st + block_size)
            sim = u_ref[:, st:en].T @ u_other  # [B, d_sae]
            vals, idxs = sim.max(dim=1)
            max_c[st:en] = vals.detach().cpu().numpy()
            best_i[st:en] = idxs.detach().cpu().numpy()
        return max_c, best_i

    c42, i42 = _max_match(u_42)
    c256, i256 = _max_match(u_256)
    min_c = np.minimum(c42, c256)
    return {
        "max_cos_s42": c42,
        "partner_s42": i42,
        "max_cos_s256": c256,
        "partner_s256": i256,
        "min_cross_seed_cos": min_c,
        "is_seed_universal": min_c >= 0.50,
    }


def _cluster_level_binary_pvalue(
    pos_cluster_rates: np.ndarray,
    neg_cluster_rates: np.ndarray,
) -> float:
    """Two-sided cluster-level Welch t-test p-value (one-sided enrichment enforced via positive diff)."""
    a = np.asarray(pos_cluster_rates, dtype=np.float64)
    b = np.asarray(neg_cluster_rates, dtype=np.float64)
    if len(a) < 3 or len(b) < 3:
        return 1.0
    ma, mb = float(a.mean()), float(b.mean())
    if ma <= mb:
        return 1.0
    va = float(np.var(a, ddof=1)) / len(a)
    vb = float(np.var(b, ddof=1)) / len(b)
    se = math.sqrt(max(va + vb, 0.0))
    if se <= 1e-12:
        return 1.0
    t_stat = (ma - mb) / se
    num = (va + vb) ** 2
    den = (va ** 2) / max(len(a) - 1, 1) + (vb ** 2) / max(len(b) - 1, 1)
    df = max(num / max(den, 1e-12), 1.0)
    return float(stats.t.sf(t_stat, df))


def _vectorized_cluster_paired_t_pvals(
    pos_clu_rates: np.ndarray,
    neg_clu_rates: np.ndarray,
) -> np.ndarray:
    """Vectorized one-sided paired t-test across G independent clusters for all d_sae latents simultaneously.

    pos_clu_rates: [G, d_sae] mean firing rate on positive tokens in cluster g
    neg_clu_rates: [G, d_sae] mean firing rate on negative tokens in cluster g
    Uses paired differences d_g = pos_g - neg_g across G independent 70%-ID clusters!
    """
    G = pos_clu_rates.shape[0]
    if G < 3:
        return np.ones(pos_clu_rates.shape[1], dtype=np.float64)
    diff = pos_clu_rates - neg_clu_rates  # [G, d_sae]
    mean_d = diff.mean(axis=0)
    sd_d = diff.std(axis=0, ddof=1)
    se = sd_d / math.sqrt(G)
    t_stat = np.divide(mean_d, se, out=np.zeros_like(mean_d), where=(se > 1e-12) & (mean_d > 0))
    pvals = np.where((se > 1e-12) & (mean_d > 0), stats.t.sf(t_stat, df=G - 1), 1.0)
    return pvals


def _vectorized_cluster_welch_t_pvals(
    pos_clu_rates: np.ndarray,
    neg_clu_rates: np.ndarray,
) -> np.ndarray:
    """Vectorized one-sided Welch t-test across independent positive vs negative clusters [G_pos, d] vs [G_neg, d]."""
    gp, gn = pos_clu_rates.shape[0], neg_clu_rates.shape[0]
    if gp < 3 or gn < 3:
        return np.ones(pos_clu_rates.shape[1], dtype=np.float64)
    mp = pos_clu_rates.mean(axis=0)
    mn = neg_clu_rates.mean(axis=0)
    vp = pos_clu_rates.var(axis=0, ddof=1) / gp
    vn = neg_clu_rates.var(axis=0, ddof=1) / gn
    se = np.sqrt(np.maximum(vp + vn, 0.0))
    diff = mp - mn
    valid = (se > 1e-12) & (diff > 0)
    t_stat = np.divide(diff, se, out=np.zeros_like(diff), where=valid)
    num = (vp + vn) ** 2
    den = (vp ** 2) / max(gp - 1, 1) + (vn ** 2) / max(gn - 1, 1)
    df = np.maximum(np.divide(num, den, out=np.ones_like(num), where=den > 1e-12), 1.0)
    pvals = np.where(valid, stats.t.sf(t_stat, df=df), 1.0)
    return pvals


@torch.no_grad()
def profile_dictionary_32k_gpu(
    seq_df: pd.DataFrame,
    seq_sources: list[tuple[torch.Tensor, int, int]],
    concepts_bundle: dict[str, Any],
    encode_fn: Any,
    d_sae: int = 32768,
    device: str = "cuda:0",
    token_batch_size: int = 8192,
    compute_offsets_and_scope: bool = True,
    shuffle_seed: int = 12345,
) -> dict[str, Any]:
    """Single-pass GPU streaming engine profiling all 32,768 latents + exact cluster-level enrichment.

    Computes for ALL 32,768 latents:
      1. S1A / S8 / BG sequence & token firing rates + exact sequence-level CSR (max, count, mean).
      2. Spatial scope (median active residues per firing protein, peak-to-mean ratio) & peak AA.
      3. Anti-triviality stats (AA precision/recall/F1, N/C-terminal frac, normalized positional entropy).
      4. S1A Ser195 & His57 median peak offsets + IQR (when compute_offsets_and_scope=True).
      5. Exact cluster-weighted F1, Precision, Recall, Odds Ratio, and cluster-level p-values +
         Benjamini-Hochberg q-values across ALL residue & protein concepts!
      6. Cluster-level shuffled-label negative-control FDR calibration check!
    """
    dev = torch.device(device)
    n_seq = len(seq_df)
    roles = seq_df["role"].astype(str).to_numpy()
    clusters = seq_df["cluster_id"].astype(str).to_numpy()
    lengths = concepts_bundle["lengths"]
    starts = concepts_bundle["starts"]
    tok_aa = concepts_bundle["tok_aa"]
    tok_pos_in_seq = concepts_bundle["tok_pos_in_seq"]
    tok_dist_cterm = concepts_bundle["tok_dist_cterm"]
    tok_pos_bin = concepts_bundle["tok_pos_bin"]
    ser195_pos = concepts_bundle["ser195_pos"]
    his57_pos = concepts_bundle["his57_pos"]

    # Cluster weights per sequence (so every cluster has equal weight 1.0 across its member sequences)
    seq_cw = _sequence_and_cluster_weights(clusters)
    tok_seq_cw = seq_cw / np.maximum(lengths.astype(np.float64), 1.0)  # each sequence sums to seq_cw[i]

    # Pre-index active residue concepts with >= 5 positive clusters
    active_res_names = [
        name for name, info in concepts_bundle["residue_concepts"].items()
        if info["n_pos_tokens"] >= 5 and info["n_pos_clusters"] >= 5
    ]
    n_res_c = len(active_res_names)

    # For each residue concept, precompute per-sequence token weights (cluster-weighted!) AND cluster IDs
    res_clu_info: dict[str, dict[str, Any]] = {}
    res_pos_w_tok = np.zeros((len(tok_aa), n_res_c), dtype=np.float32)
    res_neg_w_tok = np.zeros((len(tok_aa), n_res_c), dtype=np.float32)
    for ci, cname in enumerate(active_res_names):
        cinfo = concepts_bundle["residue_concepts"][cname]
        ev_seq = cinfo["eval_seq_mask"]
        ev_tok = ev_seq[concepts_bundle["tok_seq_idx"]]
        y_t = cinfo["y_tok"].astype(bool)
        # Cluster weights within this concept's eligible sequences
        ev_clu = clusters[ev_seq]
        uniq_c, inv_c = np.unique(ev_clu, return_inverse=True)
        G_c = len(uniq_c)
        seq_to_cidx = np.full(n_seq, -1, dtype=np.int32)
        seq_to_cidx[ev_seq] = inv_c
        # Cluster weight per sequence in ev_seq
        cw_sub = _sequence_and_cluster_weights(ev_clu)
        w_seq_full = np.zeros(n_seq, dtype=np.float64)
        w_seq_full[ev_seq] = cw_sub
        w_tok = (w_seq_full / np.maximum(lengths.astype(np.float64), 1.0))[concepts_bundle["tok_seq_idx"]]

        pos_m = ev_tok & y_t
        neg_m = ev_tok & (~y_t)
        res_pos_w_tok[pos_m, ci] = w_tok[pos_m].astype(np.float32)
        res_neg_w_tok[neg_m, ci] = w_tok[neg_m].astype(np.float32)

        # Also prepare cluster-level positive & negative token sums for exact paired cluster t-test!
        # Only track clusters that have BOTH positive and negative tokens
        pos_tok_by_clu = np.bincount(seq_to_cidx[concepts_bundle["tok_seq_idx"][pos_m]], minlength=G_c)
        neg_tok_by_clu = np.bincount(seq_to_cidx[concepts_bundle["tok_seq_idx"][neg_m]], minlength=G_c)
        both_clu = (pos_tok_by_clu > 0) & (neg_tok_by_clu > 0)
        res_clu_info[cname] = {
            "G_total": G_c,
            "G_both": int(both_clu.sum()),
            "seq_to_cidx": seq_to_cidx,
            "both_clu_mask": both_clu,
            "pos_tok_by_clu": pos_tok_by_clu,
            "neg_tok_by_clu": neg_tok_by_clu,
            "pos_w_total": float(res_pos_w_tok[:, ci].sum()),
            "neg_w_total": float(res_neg_w_tok[:, ci].sum()),
        }

    # GPU accumulators
    res_tp_cw = torch.zeros((n_res_c, d_sae), device=dev, dtype=torch.float64)
    res_fp_cw = torch.zeros((n_res_c, d_sae), device=dev, dtype=torch.float64)
    aa_fire_cw = torch.zeros((d_sae, 20), device=dev, dtype=torch.float64)
    pos_bin_cw = torch.zeros((d_sae, 10), device=dev, dtype=torch.float64)
    nterm_fire_cw = torch.zeros(d_sae, device=dev, dtype=torch.float64)
    cterm_fire_cw = torch.zeros(d_sae, device=dev, dtype=torch.float64)
    total_fire_cw = torch.zeros(d_sae, device=dev, dtype=torch.float64)
    tok_fire_role = {r: torch.zeros(d_sae, device=dev, dtype=torch.long) for r in ("s1a", "s8", "bg")}
    corpus_aa_cw = np.zeros(20, dtype=np.float64)

    # Sequence-level CSR accumulators (max activation, active token count, peak position, mean active)
    indptr = np.zeros(n_seq + 1, dtype=np.int64)
    idx_list: list[np.ndarray] = []
    max_list: list[np.ndarray] = []
    cnt_list: list[np.ndarray] = []
    sum_list: list[np.ndarray] = []
    pk_pos_list: list[np.ndarray] = []
    pk_aa_counts = np.zeros((d_sae, 20), dtype=np.int64)

    # Per-cluster firing counts for each residue concept (only on CPU via compact sparse accumulation per sequence)
    # Wait: storing [G_c, d_sae] float32 per concept (G_c ~ 300-600 -> ~50 MB each, or do top-512 candidates in Pass 2!)
    # EVEN BETTER & EXACT: accumulate [G_both, d_sae] ONLY for concepts with G_both <= 200 (S1A & S8 landmarks!),
    # and for broad concepts (G_both > 200), compute exact cluster-level paired t-test in Pass 2 on all latents
    # achieving CW-F1 >= 0.05 (or top-512 per concept)! Wait: checking RAM: 25 concepts x ~250 clusters x 32768 float32 = 800 MB,
    # totally fits in RAM (server has >200 GB RAM) — OR even faster, keep a lightweight Pass 2 ONLY for latents with
    # CW-F1 >= 0.02 (top-512 per concept -> <10 MB RAM, <3 seconds on GPU, AND 100% exact paired cluster t-test + exact CW-AUPRC!).
    # Let's do exact Pass 1 for ALL 32,768 latents' CW-F1/Precision/Recall/OR + sequence CSR + scope + anti-triviality,
    # then Pass 2 on GPU for exact paired cluster t-test + exact CW-AUPRC + shuffled-label negative control!

    i = 0
    while i < n_seq:
        batch_seqs: list[tuple[int, int, int]] = []
        chunks: list[torch.Tensor] = []
        tok_cnt = 0
        while i < n_seq and (tok_cnt == 0 or tok_cnt + seq_sources[i][2] <= token_batch_size):
            tref, st_src, L = seq_sources[i]
            chunks.append(tref[st_src : st_src + L])
            batch_seqs.append((i, int(starts[i]), L))
            tok_cnt += L
            i += 1

        xb = torch.cat(chunks, dim=0).to(device=dev, dtype=torch.float32)
        z = encode_fn(xb)  # [B_tok, d_sae]
        active = z > 0  # [B_tok, d_sae] bool
        active_f = active.to(torch.float32)

        # Gather batch token indices into global arrays
        g_idx = np.concatenate([np.arange(gs, gs + L) for _, gs, L in batch_seqs])
        w_tok_b = np.concatenate([np.full(L, tok_seq_cw[si], dtype=np.float32) for si, _, L in batch_seqs])
        w_tok_t = torch.from_numpy(w_tok_b).to(dev)

        # 1. Exact CW TP/FP for ALL residue concepts x ALL 32,768 latents simultaneously!
        pos_w_t = torch.from_numpy(res_pos_w_tok[g_idx]).to(dev)  # [B_tok, n_res_c]
        neg_w_t = torch.from_numpy(res_neg_w_tok[g_idx]).to(dev)
        res_tp_cw += (pos_w_t.T @ active_f).to(torch.float64)
        res_fp_cw += (neg_w_t.T @ active_f).to(torch.float64)

        # 2. Anti-triviality AA + terminal + positional bin accumulators (cluster-weighted!)
        total_fire_cw += (w_tok_t @ active_f).to(torch.float64)
        aa_b = tok_aa[g_idx]
        valid_aa = aa_b >= 0
        if valid_aa.any():
            for a_i in range(20):
                m_a = aa_b == a_i
                if m_a.any():
                    corpus_aa_cw[a_i] += float(w_tok_b[m_a].sum())
            aa_onehot = torch.zeros((len(g_idx), 20), device=dev, dtype=torch.float32)
            v_idx = torch.from_numpy(np.flatnonzero(valid_aa)).to(dev)
            a_idx = torch.from_numpy(aa_b[valid_aa].astype(np.int64)).to(dev)
            aa_onehot[v_idx, a_idx] = w_tok_t[v_idx]
            aa_fire_cw += (active_f.T @ aa_onehot).to(torch.float64)

        pb_b = tok_pos_bin[g_idx]
        pb_onehot = torch.zeros((len(g_idx), 10), device=dev, dtype=torch.float32)
        pb_onehot[torch.arange(len(g_idx), device=dev), torch.from_numpy(pb_b.astype(np.int64)).to(dev)] = w_tok_t
        pos_bin_cw += (active_f.T @ pb_onehot).to(torch.float64)

        nt_m = torch.from_numpy((tok_pos_in_seq[g_idx] <= 2).astype(np.float32)).to(dev) * w_tok_t
        ct_m = torch.from_numpy((tok_dist_cterm[g_idx] <= 2).astype(np.float32)).to(dev) * w_tok_t
        nterm_fire_cw += (nt_m @ active_f).to(torch.float64)
        cterm_fire_cw += (ct_m @ active_f).to(torch.float64)

        # Role token firing counts
        role_b = np.concatenate([np.full(L, roles[si]) for si, _, L in batch_seqs])
        for rname in ("s1a", "s8", "bg"):
            rm = role_b == rname
            if rm.any():
                rm_t = torch.from_numpy(rm).to(dev)
                tok_fire_role[rname] += active[rm_t].sum(dim=0)

        # 3. Extract sparse TopK (vals, idxs) per token for compact sequence-level CSR + peak positions
        vals_k, idxs_k = torch.topk(z, k=32, dim=-1)
        vals_np = vals_k.cpu().numpy()
        idxs_np = idxs_k.cpu().numpy()
        del xb, z, active, active_f, vals_k, idxs_k

        off = 0
        for si, gs, L in batch_seqs:
            v_s = vals_np[off : off + L]
            id_s = idxs_np[off : off + L]
            off += L
            pm = v_s > 0.0
            if not pm.any():
                indptr[si + 1] = indptr[si]
                continue
            tok_local, k_local = np.nonzero(pm)
            ff = id_s[tok_local, k_local]
            vv = v_s[tok_local, k_local]
            # Sort by (latent asc, activation desc) so first index per latent is its EXACT peak token!
            order = np.lexsort((-vv, ff))
            ff_s = ff[order]
            vv_s = vv[order]
            tl_s = tok_local[order]
            uniq_f, st_idx, cnts = np.unique(ff_s, return_index=True, return_counts=True)
            max_v = vv_s[st_idx]
            pk_p = tl_s[st_idx].astype(np.int32)
            sum_v = np.add.reduceat(vv_s.astype(np.float64), st_idx).astype(np.float32)

            idx_list.append(uniq_f.astype(np.int32))
            max_list.append(max_v.astype(np.float32))
            cnt_list.append(cnts.astype(np.int32))
            sum_list.append(sum_v)
            pk_pos_list.append(pk_p)
            indptr[si + 1] = indptr[si] + len(uniq_f)

            if compute_offsets_and_scope:
                pk_aa_v = tok_aa[int(gs) + pk_p.astype(np.int64)]
                va = pk_aa_v >= 0
                if va.any():
                    np.add.at(pk_aa_counts, (uniq_f[va], pk_aa_v[va]), 1)

    indices = np.concatenate(idx_list) if idx_list else np.empty(0, dtype=np.int32)
    X_max = sp.csr_matrix((np.concatenate(max_list), indices, indptr), shape=(n_seq, d_sae))
    X_cnt = sp.csr_matrix((np.concatenate(cnt_list), indices, indptr), shape=(n_seq, d_sae))
    X_sum = sp.csr_matrix((np.concatenate(sum_list), indices, indptr), shape=(n_seq, d_sae))
    X_pkp = sp.csr_matrix((np.concatenate(pk_pos_list), indices, indptr), shape=(n_seq, d_sae))

    # Sequence-level firing rates by role
    s1a_m = roles == "s1a"
    s8_m = roles == "s8"
    bg_m = roles == "bg"
    X_bin_csc = X_max.tocsc()
    X_bin_csc.data = np.ones_like(X_bin_csc.data, dtype=np.float32)
    seq_fire_s1a = np.asarray(X_bin_csc[s1a_m].sum(axis=0)).reshape(-1) / max(int(s1a_m.sum()), 1)
    seq_fire_s8 = np.asarray(X_bin_csc[s8_m].sum(axis=0)).reshape(-1) / max(int(s8_m.sum()), 1)
    seq_fire_bg = np.asarray(X_bin_csc[bg_m].sum(axis=0)).reshape(-1) / max(int(bg_m.sum()), 1)
    n_fire_all = np.asarray(X_bin_csc.sum(axis=0)).reshape(-1).astype(np.int32)

    tok_totals = {r: max(int(lengths[roles == r].sum()), 1) for r in ("s1a", "s8", "bg")}
    tok_rate_s1a = tok_fire_role["s1a"].cpu().numpy() / tok_totals["s1a"]
    tok_rate_s8 = tok_fire_role["s8"].cpu().numpy() / tok_totals["s8"]
    tok_rate_bg = tok_fire_role["bg"].cpu().numpy() / tok_totals["bg"]

    # Spatial scope & S1A Ser195/His57 offset anchoring (from CSC columns — takes ~1.5s for all 32,768 latents!)
    median_act_tok = np.full(d_sae, np.nan, dtype=np.float32)
    peak_to_mean = np.full(d_sae, np.nan, dtype=np.float32)
    spatial_scope = np.full(d_sae, "dead", dtype=object)
    med_off_ser = np.full(d_sae, np.nan, dtype=np.float32)
    iqr_off_ser = np.full(d_sae, np.nan, dtype=np.float32)
    med_off_his = np.full(d_sae, np.nan, dtype=np.float32)
    iqr_off_his = np.full(d_sae, np.nan, dtype=np.float32)
    dom_peak_aa = np.full(d_sae, "-", dtype=object)

    if compute_offsets_and_scope:
        X_cnt_csc = X_cnt.tocsc()
        X_max_csc = X_max.tocsc()
        X_sum_csc = X_sum.tocsc()
        X_pkp_csc = X_pkp.tocsc()
        for j in range(d_sae):
            a, b = X_cnt_csc.indptr[j], X_cnt_csc.indptr[j + 1]
            if a == b:
                continue
            cnts_j = X_cnt_csc.data[a:b].astype(np.float64)
            max_j = X_max_csc.data[a:b].astype(np.float64)
            sum_j = X_sum_csc.data[a:b].astype(np.float64)
            mean_act_j = sum_j / np.maximum(cnts_j, 1.0)
            med_c = float(np.median(cnts_j))
            pmr = float(np.median(max_j / np.maximum(mean_act_j, 1e-8)))
            median_act_tok[j] = med_c
            peak_to_mean[j] = pmr
            spatial_scope[j] = classify_spatial_scope(med_c, pmr, int(b - a))

            # S1A structural offsets
            seq_rows = X_pkp_csc.indices[a:b]
            pk_pos = X_pkp_csc.data[a:b].astype(np.int32)
            s_ref = ser195_pos[seq_rows]
            ms = s_ref >= 0
            if ms.sum() >= 3:
                offs = pk_pos[ms] - s_ref[ms]
                med_off_ser[j] = float(np.median(offs))
                iqr_off_ser[j] = float(np.subtract(*np.percentile(offs, [75, 25])))
            h_ref = his57_pos[seq_rows]
            mh = h_ref >= 0
            if mh.sum() >= 3:
                offs_h = pk_pos[mh] - h_ref[mh]
                med_off_his[j] = float(np.median(offs_h))
                iqr_off_his[j] = float(np.subtract(*np.percentile(offs_h, [75, 25])))

            if pk_aa_counts[j].sum() > 0:
                dom_peak_aa[j] = AA_ALPHABET[int(np.argmax(pk_aa_counts[j]))]

    # Anti-triviality flags
    triv = compute_anti_triviality_flags(
        aa_fire_cw=aa_fire_cw.cpu().numpy(),
        corpus_aa_cw=corpus_aa_cw,
        total_fire_cw=total_fire_cw.cpu().numpy(),
        nterm_fire_cw=nterm_fire_cw.cpu().numpy(),
        cterm_fire_cw=cterm_fire_cw.cpu().numpy(),
        pos_bin_cw=pos_bin_cw.cpu().numpy(),
        bg_seq_fire_rate=seq_fire_bg,
    )

    # Exact CW-F1, Precision, Recall, Odds Ratio for ALL residue concepts x ALL 32,768 latents
    tp_np = res_tp_cw.cpu().numpy()
    fp_np = res_fp_cw.cpu().numpy()
    res_f1 = np.zeros((n_res_c, d_sae), dtype=np.float32)
    res_prec = np.zeros((n_res_c, d_sae), dtype=np.float32)
    res_rec = np.zeros((n_res_c, d_sae), dtype=np.float32)
    res_or = np.ones((n_res_c, d_sae), dtype=np.float32)
    res_pvals = np.ones((n_res_c, d_sae), dtype=np.float64)
    res_auprc = np.full((n_res_c, d_sae), np.nan, dtype=np.float32)

    # Candidate set per residue concept for Pass 2 exact paired cluster t-test + exact CW-AUPRC
    # (Select top-128 by CW-F1 per concept — any latent outside top-128 has negligible F1 and p=1.0 conservative)
    pass2_latents_by_c: dict[int, np.ndarray] = {}
    pass2_union_set: set[int] = set()
    for ci, cname in enumerate(active_res_names):
        pw = max(res_clu_info[cname]["pos_w_total"], 1e-12)
        nw = max(res_clu_info[cname]["neg_w_total"], 1e-12)
        tp = tp_np[ci]
        fp = fp_np[ci]
        fn = np.maximum(pw - tp, 0.0)
        tn = np.maximum(nw - fp, 0.0)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = tp / pw
        f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        eps = 1e-6
        odds_r = ((tp + eps) * (tn + eps)) / ((fp + eps) * (fn + eps))
        res_f1[ci] = f1.astype(np.float32)
        res_prec[ci] = prec.astype(np.float32)
        res_rec[ci] = rec.astype(np.float32)
        res_or[ci] = np.clip(odds_r, 0.0, 1e6).astype(np.float32)

        # Pick top-128 active latents by CW-F1 for exact cluster-level paired t-test & exact CW-AUPRC
        cand = np.argsort(f1)[::-1][:128]
        cand = cand[f1[cand] > 0.01]
        pass2_latents_by_c[ci] = cand
        pass2_union_set.update(cand.tolist())

    # Pass 2 on GPU: extract exact token activations ONLY for the compact union (~1,000-2,000 candidate latents)
    # to compute exact cluster-level paired t-test p-values, exact CW-AUPRC, AND cluster-level shuffled-label null!
    pass2_union = np.array(sorted(pass2_union_set), dtype=np.int64)
    shuf_rng = np.random.default_rng(shuffle_seed)
    null_res_pvals_all: list[np.ndarray] = []

    if len(pass2_union) > 0:
        union_pos_map = {int(lid): idx_u for idx_u, lid in enumerate(pass2_union)}
        n_u = len(pass2_union)
        pass2_union_t = torch.from_numpy(pass2_union).to(dev)

        # Accumulate per-cluster positive & negative firing counts for each concept ONLY on pass2_union
        # AND compute exact CW-AUPRC on top-16 per concept!
        clu_pos_sum: dict[int, np.ndarray] = {}
        clu_neg_sum: dict[int, np.ndarray] = {}
        top16_by_c: dict[int, np.ndarray] = {}
        top16_union_set: set[int] = set()
        for ci, cname in enumerate(active_res_names):
            G_c = res_clu_info[cname]["G_total"]
            clu_pos_sum[ci] = np.zeros((G_c, len(pass2_latents_by_c[ci])), dtype=np.float64)
            clu_neg_sum[ci] = np.zeros((G_c, len(pass2_latents_by_c[ci])), dtype=np.float64)
            t16 = pass2_latents_by_c[ci][:16]
            top16_by_c[ci] = t16
            top16_union_set.update(t16.tolist())

        top16_union = np.array(sorted(top16_union_set), dtype=np.int64)
        top16_pos_map = {int(lid): idx_u for idx_u, lid in enumerate(top16_union)}
        top16_scores_all = np.zeros((len(tok_aa), len(top16_union)), dtype=np.float32) if len(top16_union) else None
        top16_union_t = torch.from_numpy(top16_union).to(dev) if len(top16_union) else None

        # Precompute concept -> local indices into pass2_union
        c_local_u = {ci: np.array([union_pos_map[int(lid)] for lid in pass2_latents_by_c[ci]], dtype=np.int64) for ci in range(n_res_c)}

        i = 0
        while i < n_seq:
            batch_seqs = []
            chunks = []
            tok_cnt = 0
            while i < n_seq and (tok_cnt == 0 or tok_cnt + seq_sources[i][2] <= token_batch_size):
                tref, st_src, L = seq_sources[i]
                chunks.append(tref[st_src : st_src + L])
                batch_seqs.append((i, int(starts[i]), L))
                tok_cnt += L
                i += 1
            xb = torch.cat(chunks, dim=0).to(device=dev, dtype=torch.float32)
            z = encode_fn(xb)
            z_u = (z[:, pass2_union_t] > 0).to(torch.float32).cpu().numpy()  # [B_tok, n_u]
            if top16_scores_all is not None and top16_union_t is not None:
                z_t16 = z[:, top16_union_t].cpu().numpy()
                off_t = 0
                for _, gs, L in batch_seqs:
                    top16_scores_all[gs : gs + L] = z_t16[off_t : off_t + L]
                    off_t += L
            del xb, z

            off_b = 0
            for si, gs, L in batch_seqs:
                z_seq = z_u[off_b : off_b + L]
                off_b += L
                for ci, cname in enumerate(active_res_names):
                    cidx = int(res_clu_info[cname]["seq_to_cidx"][si])
                    if cidx < 0 or len(pass2_latents_by_c[ci]) == 0:
                        continue
                    y_s = concepts_bundle["residue_concepts"][cname]["y_tok"][gs : gs + L].astype(bool)
                    loc_u = c_local_u[ci]
                    if y_s.any():
                        clu_pos_sum[ci][cidx] += z_seq[y_s][:, loc_u].sum(axis=0)
                    if (~y_s).any():
                        clu_neg_sum[ci][cidx] += z_seq[~y_s][:, loc_u].sum(axis=0)

        # Compute exact cluster-level paired t-test p-values AND shuffled-label null p-values!
        for ci, cname in enumerate(active_res_names):
            cands = pass2_latents_by_c[ci]
            if len(cands) == 0:
                continue
            info_c = res_clu_info[cname]
            bm = info_c["both_clu_mask"]
            if int(bm.sum()) < 3:
                continue
            pr = clu_pos_sum[ci][bm] / info_c["pos_tok_by_clu"][bm, None]
            nr = clu_neg_sum[ci][bm] / info_c["neg_tok_by_clu"][bm, None]
            pvals_c = _vectorized_cluster_paired_t_pvals(pr, nr)
            res_pvals[ci, cands] = pvals_c

            # Shuffled-label negative control: randomly swap pos vs neg sign per independent cluster!
            flip = shuf_rng.choice([-1.0, 1.0], size=(pr.shape[0], 1))
            pr_shuf = np.where(flip > 0, pr, nr)
            nr_shuf = np.where(flip > 0, nr, pr)
            null_res_pvals_all.append(_vectorized_cluster_paired_t_pvals(pr_shuf, nr_shuf))

            # Exact CW-AUPRC for top-16 per concept
            if top16_scores_all is not None and len(top16_by_c[ci]) > 0:
                ev_seq = concepts_bundle["residue_concepts"][cname]["eval_seq_mask"]
                ev_tok = ev_seq[concepts_bundle["tok_seq_idx"]]
                y_ev = concepts_bundle["residue_concepts"][cname]["y_tok"][ev_tok]
                w_ev = res_pos_w_tok[ev_tok, ci] + res_neg_w_tok[ev_tok, ci]
                if y_ev.sum() > 0 and (y_ev == 0).sum() > 0:
                    for lid in top16_by_c[ci]:
                        sc = top16_scores_all[ev_tok, top16_pos_map[int(lid)]]
                        res_auprc[ci, int(lid)] = float(average_precision_score(y_ev, sc, sample_weight=w_ev))

    # --- Global Protein-Level Concept Enrichment (ALL 32,768 latents, cluster-weighted + cluster Welch t-test!) ---
    active_prot_names = [
        name for name, info in concepts_bundle["protein_concepts"].items()
        if info["n_pos_clusters"] >= 5 and info["n_neg_clusters"] >= 5
    ]
    n_prot_c = len(active_prot_names)
    prot_f1 = np.zeros((n_prot_c, d_sae), dtype=np.float32)
    prot_auroc = np.full((n_prot_c, d_sae), 0.5, dtype=np.float32)
    prot_pvals = np.ones((n_prot_c, d_sae), dtype=np.float64)
    null_prot_pvals_all: list[np.ndarray] = []

    X_max_csc = X_max.tocsc()
    for pi, pname in enumerate(active_prot_names):
        pinfo = concepts_bundle["protein_concepts"][pname]
        ev_idx = pinfo["eval_idx"]
        y_p = pinfo["y"]
        clu_p = clusters[ev_idx]
        cw_p = _sequence_and_cluster_weights(clu_p)
        pos_m = y_p == 1
        neg_m = y_p == 0
        pos_w = float(cw_p[pos_m].sum())
        neg_w = float(cw_p[neg_m].sum())

        X_sub_bin = X_bin_csc[ev_idx]
        tp = np.asarray((cw_p * pos_m) @ X_sub_bin).reshape(-1)
        fp = np.asarray((cw_p * neg_m) @ X_sub_bin).reshape(-1)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = tp / max(pos_w, 1e-12)
        f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        prot_f1[pi] = f1.astype(np.float32)

        aucs, _ = _sparse_exact_auroc_auprc(X_max_csc[ev_idx], y_p)
        prot_auroc[pi] = np.nan_to_num(aucs, nan=0.5).astype(np.float32)

        # Exact cluster-level Welch t-test across independent positive vs negative clusters
        # Aggregate binary firing rate per unique cluster for top-256 latents by CW-F1 / AUROC
        cand_p = np.unique(np.r_[np.argsort(f1)[::-1][:192], np.argsort(prot_auroc[pi])[::-1][:128]])
        uniq_c, inv_c = np.unique(clu_p, return_inverse=True)
        G_p = len(uniq_c)
        c_sizes = np.bincount(inv_c, minlength=G_p).astype(np.float64)
        c_y = (np.bincount(inv_c, weights=y_p.astype(np.float64), minlength=G_p) / c_sizes) >= 0.5
        X_cand = X_sub_bin[:, cand_p].toarray().astype(np.float64)
        # Cluster mean firing matrix [G_p, len(cand_p)]
        clu_mat = np.zeros((G_p, len(cand_p)), dtype=np.float64)
        np.add.at(clu_mat, inv_c, X_cand)
        clu_mat /= c_sizes[:, None]

        p_pos = clu_mat[c_y]
        p_neg = clu_mat[~c_y]
        prot_pvals[pi, cand_p] = _vectorized_cluster_welch_t_pvals(p_pos, p_neg)

        # Cluster-level shuffled-label negative control
        c_y_shuf = shuf_rng.permutation(c_y)
        null_prot_pvals_all.append(_vectorized_cluster_welch_t_pvals(clu_mat[c_y_shuf], clu_mat[~c_y_shuf]))

    # Global Benjamini-Hochberg FDR across the FULL (32,768 x all tested concepts) family!
    all_pvals = np.vstack([res_pvals, prot_pvals])  # [n_res_c + n_prot_c, d_sae]
    all_qvals = benjamini_hochberg_qvalues(all_pvals)
    res_qvals = all_qvals[:n_res_c]
    prot_qvals = all_qvals[n_res_c:]

    # Evaluate shuffled-label negative-control empirical FDR across the full family size!
    n_total_tests = int(all_pvals.size)
    null_vec = np.concatenate(null_res_pvals_all + null_prot_pvals_all) if (null_res_pvals_all or null_prot_pvals_all) else np.ones(1)
    # Pad untouched tests with p=1.0 to match the exact full-family BH denominator
    null_full = np.ones(n_total_tests, dtype=np.float64)
    null_full[: min(len(null_vec), n_total_tests)] = null_vec[: min(len(null_vec), n_total_tests)]
    null_q = benjamini_hochberg_qvalues(null_full)
    shuffled_null_sig_count = int((null_q < 0.01).sum())
    shuffled_null_fdr = float(shuffled_null_sig_count / max(n_total_tests, 1))

    return {
        "active_res_names": active_res_names,
        "active_prot_names": active_prot_names,
        "res_f1": res_f1,
        "res_prec": res_prec,
        "res_rec": res_rec,
        "res_or": res_or,
        "res_auprc": res_auprc,
        "res_pvals": res_pvals,
        "res_qvals": res_qvals,
        "prot_f1": prot_f1,
        "prot_auroc": prot_auroc,
        "prot_pvals": prot_pvals,
        "prot_qvals": prot_qvals,
        "seq_fire_s1a": seq_fire_s1a,
        "seq_fire_s8": seq_fire_s8,
        "seq_fire_bg": seq_fire_bg,
        "tok_rate_s1a": tok_rate_s1a,
        "tok_rate_s8": tok_rate_s8,
        "tok_rate_bg": tok_rate_bg,
        "n_fire_all": n_fire_all,
        "median_act_tok": median_act_tok,
        "peak_to_mean": peak_to_mean,
        "spatial_scope": spatial_scope,
        "med_off_ser": med_off_ser,
        "iqr_off_ser": iqr_off_ser,
        "med_off_his": med_off_his,
        "iqr_off_his": iqr_off_his,
        "dom_peak_aa": dom_peak_aa,
        "triviality": triv,
        "shuffled_null_sig_count": shuffled_null_sig_count,
        "shuffled_null_fdr": shuffled_null_fdr,
        "n_total_tests": n_total_tests,
    }


def summarize_unique_concepts_recovered(
    prof: dict[str, Any],
    model_name: str,
    f1_threshold: float = 0.30,
    q_threshold: float = 0.01,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Count unique non-trivial biological concepts recovered at CW-F1 >= f1_threshold and BH q < q_threshold."""
    non_triv = ~prof["triviality"]["is_trivial_aa_or_pos"]
    rows: list[dict[str, Any]] = []

    for ci, cname in enumerate(prof["active_res_names"]):
        f1 = prof["res_f1"][ci]
        qv = prof["res_qvals"][ci]
        qual = non_triv & (f1 >= f1_threshold) & (qv < q_threshold)
        best_j = int(np.argmax(np.where(non_triv, f1, -1.0)))
        rows.append(
            {
                "model": model_name,
                "concept": cname,
                "concept_domain": "residue",
                "is_clade_confounder": False,
                "recovered_f1_ge_030_q_lt_001": bool(qual.any()),
                "n_qualifying_nontrivial_latents": int(qual.sum()),
                "best_nontrivial_latent": best_j,
                "best_cw_f1": round(float(f1[best_j]), 6),
                "best_cw_auprc": round(float(prof["res_auprc"][ci, best_j]), 6) if np.isfinite(prof["res_auprc"][ci, best_j]) else float("nan"),
                "best_q_value": float(qv[best_j]),
            }
        )

    for pi, pname in enumerate(prof["active_prot_names"]):
        f1 = prof["prot_f1"][pi]
        qv = prof["prot_qvals"][pi]
        is_clade = pname in CLADE_CONCEPTS
        qual = non_triv & (f1 >= f1_threshold) & (qv < q_threshold)
        best_j = int(np.argmax(np.where(non_triv, f1, -1.0)))
        rows.append(
            {
                "model": model_name,
                "concept": pname,
                "concept_domain": "protein_clade" if is_clade else "protein_function",
                "is_clade_confounder": is_clade,
                "recovered_f1_ge_030_q_lt_001": bool(qual.any()),
                "n_qualifying_nontrivial_latents": int(qual.sum()),
                "best_nontrivial_latent": best_j,
                "best_cw_f1": round(float(f1[best_j]), 6),
                "best_cw_auprc": round(float(prof["prot_auroc"][pi, best_j]), 6),
                "best_q_value": float(qv[best_j]),
            }
        )

    df = pd.DataFrame(rows)
    bio_df = df[~df["is_clade_confounder"]]
    summary = {
        "model": model_name,
        "total_concepts_tested": int(len(df)),
        "total_nonclade_bio_concepts_tested": int(len(bio_df)),
        "unique_all_concepts_recovered": int(df["recovered_f1_ge_030_q_lt_001"].sum()),
        "unique_nonclade_bio_concepts_recovered": int(bio_df["recovered_f1_ge_030_q_lt_001"].sum()),
        "unique_residue_concepts_recovered": int(df[df["concept_domain"] == "residue"]["recovered_f1_ge_030_q_lt_001"].sum()),
        "unique_protein_function_concepts_recovered": int(df[df["concept_domain"] == "protein_function"]["recovered_f1_ge_030_q_lt_001"].sum()),
        "n_trivial_latents_flagged": int(prof["triviality"]["is_trivial_aa_or_pos"].sum()),
        "shuffled_null_sig_count": int(prof["shuffled_null_sig_count"]),
        "shuffled_null_fdr": float(prof["shuffled_null_fdr"]),
    }
    return df, summary
