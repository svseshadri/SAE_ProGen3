"""Lean Stage 1B & Stage 2: Multi-Scale Protease + Background Feature Atlas & Gemini Neon Auto-Interpretation.

Provides:
- Expanded UniProtKB REST batch fetcher for ligand-typed binding sites, secondary structure
  (ft_helix/ft_strand/ft_turn), PTMs (ft_carbohyd/ft_mod_res), motifs/repeats/coiled-coil/
  disorder, named Domain [FT] spans, InterPro IDs, and PROSITE IDs.
- Multi-scale concept builder (residue / motif / domain / protein_function) covering both
  Protease (S1A/S8) and Background (BG) sequences with exact residue-span & protein masks.
- Fast GPU multi-scale profiler supporting:
    * 4 activation-quantile thresholds (z > 0, z >= 0.25/0.50/0.75 * max_discovery)
    * Exact cluster-weighted (CW) F1 and paired/Welch cluster-level t-test BH-FDR (q < 0.01)
    * Cluster-level shuffled-label negative-control FDR calibration
    * Concept entropy across non-nested statistically supported concepts
    * Out-of-sample held-out confirmation on zero-overlap Milestone 3B Swiss-Prot sequences
      using strictly frozen discovery-calibrated thresholds (zero re-selection / re-tuning)
- Contrastive exemplar extractor (discovery-only positives + silent hard negatives) and
  Milestone 3B blinded held-out verification window builder for Stage 2 Gemini Neon.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp
from scipy import stats
import torch

from analysis.interpretability.protease_feature_atlas import (
    AA_ALPHABET,
    CLADE_CONCEPTS,
    UNIPROT_ACCESSIONS_URL,
    UNIPROT_FT_FIELDS,
    benjamini_hochberg_qvalues,
    build_atlas_concepts,
)
from topk_sae.models.in_distribution_training import sha256_file


EXTRA_UNIPROT_MULTISCALE_FIELDS = [
    "accession",
    "ft_carbohyd",
    "ft_mod_res",
    "ft_zn_fing",
    "ft_dna_bind",
    "ft_motif",
    "ft_repeat",
    "ft_coiled",
    "ft_compbias",
    "ft_helix",
    "ft_strand",
    "ft_turn",
    "xref_interpro",
    "xref_prosite",
]

FULL_M3B_UNIPROT_FIELDS = UNIPROT_FT_FIELDS + [
    f for f in EXTRA_UNIPROT_MULTISCALE_FIELDS if f != "accession"
]

_SPAN_RE = re.compile(r"(\d+)(?:\.\.(\d+))?")
_BINDING_BLOCK_RE = re.compile(
    r"BINDING\s+(\d+)(?:\.\.(\d+))?(.*?)(?=;\s*BINDING\s+\d|$)", re.DOTALL
)
_LIGAND_RE = re.compile(r'/ligand="([^"]+)"')
_DOMAIN_BLOCK_RE = re.compile(
    r"DOMAIN\s+(\d+)(?:\.\.(\d+))?(.*?)(?=;\s*DOMAIN\s+\d|$)", re.DOTALL
)
_NOTE_RE = re.compile(r'/note="([^"]+)"')
_GDSGGP_RE = re.compile(r"GDSGG[PA]")

# Authoritative ligand groups parsed from UniProtKB ft_binding /ligand="..."
LIGAND_GROUPS: dict[str, tuple[str, ...]] = {
    "ligand_atp": ("atp",),
    "ligand_ca2": ("ca(2+)",),
    "ligand_zn2": ("zn(2+)",),
    "ligand_mg2": ("mg(2+)",),
    "ligand_sam": ("s-adenosyl-l-methionine",),
    "ligand_gtp_amp": ("gtp", "amp", "adp", "gdp"),
    "ligand_nad_fad": ("nad", "nadp", "fad", "fmn"),
    "ligand_fe_heme": ("fe cation", "fe(2+)", "fe(3+)", "heme", "4fe-4s", "2fe-2s"),
    "ligand_metal_any": (
        "ca(2+)", "zn(2+)", "mg(2+)", "mn(2+)", "fe ", "fe(", "cu(", "k(+)", "na(+)",
        "metal cation", "4fe-4s", "2fe-2s",
    ),
    "ligand_nucleotide_any": ("atp", "gtp", "amp", "adp", "gdp", "nad", "fad", "fmn"),
}

# Conservative Gemini Neon API USD pricing per 1M tokens (used for hard $45 circuit breaker)
DEFAULT_INPUT_USD_PER_M = 2.50
DEFAULT_OUTPUT_USD_PER_M = 15.00


def _slug(text: str, max_len: int = 34) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len].strip("_") or "unknown"


def _norm_domain_name(raw_note: str) -> str:
    # Strip trailing copy index e.g. "Ig-like 2" -> "Ig-like"
    s = re.sub(r"\s+\d+$", "", raw_note.strip())
    s = re.sub(r"\s*\([^)]*\)$", "", s).strip()
    return s


def fetch_uniprot_fields_batch(
    accessions: list[str],
    fields: list[str],
    output_tsv: Path,
    batch_size: int = 100,
    timeout: int = 60,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Batch-fetch exact UniProtKB accessions via /uniprotkb/accessions endpoint."""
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
            "fields": ",".join(fields),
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
        if (start // batch_size) % 20 == 0:
            print(f"  [UniProt multi-scale fetch] {min(start + batch_size, len(uniq))}/{len(uniq)}...", flush=True)
        time.sleep(0.08)

    df_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Entry"])
    if "Entry" in df_all.columns:
        df_all = df_all.drop_duplicates(subset=["Entry"]).reset_index(drop=True)
    df_all.to_csv(output_tsv, sep="\t", index=False)
    prov = {
        "database": "UniProtKB REST API (/uniprotkb/accessions)",
        "release": release or "2026_04",
        "release_date": release_date,
        "downloaded_utc": fetched_utc,
        "n_requested_accessions": int(len(uniq)),
        "n_returned_accessions": int(len(df_all)),
        "fields": list(fields),
        "output_tsv_path": str(output_tsv),
        "output_tsv_sha256": sha256_file(output_tsv),
    }
    return df_all, prov


def merge_uniprot_tables(base_tsv: Path, extra_tsv: Path) -> pd.DataFrame:
    """Merge Stage 1 UniProt ft_* TSV with Stage 1B extra multi-scale TSV on Entry."""
    df_base = pd.read_csv(base_tsv, sep="\t")
    df_ext = pd.read_csv(extra_tsv, sep="\t")
    new_cols = ["Entry"] + [c for c in df_ext.columns if c != "Entry" and c not in df_base.columns]
    return df_base.merge(df_ext[new_cols].drop_duplicates("Entry"), on="Entry", how="outer")


def _parse_spans(text: str, seq_len: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not text or text == "nan":
        return out
    for m in _SPAN_RE.finditer(text):
        a = max(0, min(seq_len - 1, int(m.group(1)) - 1))
        b = max(a, min(seq_len - 1, (int(m.group(2)) - 1) if m.group(2) else a))
        out.append((a, b))
    return out


def build_multiscale_concepts(
    seq_df: pd.DataFrame,
    ft_df: pd.DataFrame,
    selected_domain_names: list[str] | None = None,
    selected_interpro_ids: list[str] | None = None,
    selected_prosite_ids: list[str] | None = None,
    min_domain_clusters: int = 10,
    min_interpro_clusters: int = 20,
    min_prosite_clusters: int = 10,
    min_ligand_clusters: int = 10,
    max_interpro: int = 60,
    max_prosite: int = 35,
    max_named_domains: int = 45,
) -> dict[str, Any]:
    """Build unified multi-scale concept masks (residue / motif / domain / protein_function).

    When selected_* lists are passed (e.g. for held-out Milestone 3B validation), uses the exact
    discovery-selected ontology so discovery and held-out concepts align 1-to-1 with zero leakage.
    """
    base = build_atlas_concepts(seq_df, ft_df)
    n_seq = len(seq_df)
    lengths = base["lengths"]
    starts = base["starts"]
    total_tok = int(lengths.sum())
    clusters = seq_df["cluster_id"].astype(str).to_numpy()
    roles = seq_df["role"].astype(str).to_numpy()
    seqs = seq_df["sequence"].astype(str).tolist()
    accs = seq_df["accession"].astype(str).tolist()

    ft_map = ft_df.set_index("Entry").to_dict(orient="index") if "Entry" in ft_df.columns else {}

    # 1. Discover (or reuse frozen) named Domain [FT], InterPro, and PROSITE IDs by cluster support
    dom_clu: dict[str, set[str]] = {}
    ipr_clu: dict[str, set[str]] = {}
    ps_clu: dict[str, set[str]] = {}

    per_seq_doms: list[list[tuple[str, int, int]]] = [[] for _ in range(n_seq)]
    per_seq_iprs: list[set[str]] = [set() for _ in range(n_seq)]
    per_seq_ps: list[set[str]] = [set() for _ in range(n_seq)]

    for i, acc in enumerate(accs):
        L = int(lengths[i])
        clu = clusters[i]
        rec = ft_map.get(acc, {})

        # Named Domain [FT] spans
        dom_s = str(rec.get("Domain [FT]", ""))
        if dom_s and dom_s != "nan":
            for m in _DOMAIN_BLOCK_RE.finditer(dom_s):
                a = max(0, min(L - 1, int(m.group(1)) - 1))
                b = max(a, min(L - 1, (int(m.group(2)) - 1) if m.group(2) else a))
                nm_m = _NOTE_RE.search(m.group(3))
                if nm_m:
                    dname = _norm_domain_name(nm_m.group(1))
                    if dname:
                        per_seq_doms[i].append((dname, a, b))
                        dom_clu.setdefault(dname, set()).add(clu)

        # InterPro IDs (prefer UniProt xref_interpro, fallback to seq_df interpro_ids)
        ipr_raw = str(rec.get("InterPro", ""))
        if not ipr_raw or ipr_raw == "nan":
            ipr_raw = str(seq_df.iloc[i].get("interpro_ids", "")) if "interpro_ids" in seq_df.columns else ""
        if ipr_raw and ipr_raw != "nan":
            for tok in re.split(r"[;,\s]+", ipr_raw):
                tok = tok.strip()
                if tok.startswith("IPR"):
                    per_seq_iprs[i].add(tok)
                    ipr_clu.setdefault(tok, set()).add(clu)

        # PROSITE IDs
        ps_raw = str(rec.get("PROSITE", ""))
        if not ps_raw or ps_raw == "nan":
            ps_raw = str(seq_df.iloc[i].get("prosite_ids", "")) if "prosite_ids" in seq_df.columns else ""
        if ps_raw and ps_raw != "nan":
            for tok in re.split(r"[;,\s]+", ps_raw):
                tok = tok.strip()
                if tok.startswith("PS"):
                    per_seq_ps[i].add(tok)
                    ps_clu.setdefault(tok, set()).add(clu)

    if selected_domain_names is None:
        selected_domain_names = [
            k for k, v in sorted(dom_clu.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            if len(v) >= min_domain_clusters
        ][:max_named_domains]
    if selected_interpro_ids is None:
        selected_interpro_ids = [
            k for k, v in sorted(ipr_clu.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            if len(v) >= min_interpro_clusters
        ][:max_interpro]
    if selected_prosite_ids is None:
        selected_prosite_ids = [
            k for k, v in sorted(ps_clu.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            if len(v) >= min_prosite_clusters
        ][:max_prosite]

    # 2. Construct residue-level & span-level concepts
    res_concepts: dict[str, dict[str, Any]] = {}
    concept_meta: dict[str, dict[str, Any]] = {}

    # Preserve all Stage 1 residue concepts with explicit scale tags
    scale_map_stage1 = {
        "ft_act_site": "residue",
        "ft_binding": "residue",
        "ft_disulfid": "residue",
        "ft_signal": "motif",
        "ft_propep": "motif",
        "ft_transmem": "domain",
        "ft_domain": "domain",
        "prosite_ps00134": "motif",
        "prosite_ps00135": "motif",
        "s1a_catalytic_his57": "residue",
        "s1a_catalytic_asp102": "residue",
        "s1a_catalytic_ser195": "residue",
        "s1a_oxyanion_hole_g193_d194": "residue",
        "s1a_disulfide_c42_c58": "residue",
        "s1a_disulfide_c168_c182": "residue",
        "s1a_disulfide_c191_c220": "residue",
        "s1a_zymogen_activation_site": "residue",
        "s1a_pocket_asp189_ser189": "residue",
        "s1a_pocket_val213": "residue",
        "s1a_pocket_swg216": "motif",
        "s1a_pocket_pgvy228": "motif",
        "s8_catalytic_asp32": "residue",
        "s8_catalytic_his64": "residue",
        "s8_catalytic_ser221": "residue",
        "s8_catalytic_triad_any": "residue",
    }
    for cname, cdict in base["residue_concepts"].items():
        res_concepts[cname] = cdict
        concept_meta[cname] = {
            "scale": scale_map_stage1.get(cname, "residue"),
            "level": "residue_token",
            "category": "protease_landmark" if (cname.startswith("s1a_") or cname.startswith("s8_") or cname.startswith("prosite_")) else "uniprot_ft_general",
            "is_clade_confounder": False,
        }

    # New Stage 1B residue/motif/structure UniProt ft_* annotations
    extra_ft_specs = [
        ("ft_carbohyd", "Glycosylation", "residue", "uniprot_ptm"),
        ("ft_mod_res", "Modified residue", "residue", "uniprot_ptm"),
        ("ft_zn_fing", "Zinc finger", "motif", "uniprot_motif"),
        ("ft_dna_bind", "DNA binding", "motif", "uniprot_motif"),
        ("ft_motif", "Motif", "motif", "uniprot_motif"),
        ("ft_repeat", "Repeat", "motif", "uniprot_motif"),
        ("ft_coiled", "Coiled coil", "domain", "uniprot_structure"),
        ("ft_compbias", "Compositional bias", "motif", "uniprot_motif"),
        ("ft_helix", "Helix", "residue", "uniprot_secondary_structure"),
        ("ft_strand", "Beta strand", "residue", "uniprot_secondary_structure"),
        ("ft_turn", "Turn", "residue", "uniprot_secondary_structure"),
    ]
    y_extra: dict[str, np.ndarray] = {c: np.zeros(total_tok, dtype=np.uint8) for c, _, _, _ in extra_ft_specs}
    seq_has_extra: dict[str, np.ndarray] = {c: np.zeros(n_seq, dtype=bool) for c, _, _, _ in extra_ft_specs}

    # Ligand-typed binding sites
    y_lig: dict[str, np.ndarray] = {lg: np.zeros(total_tok, dtype=np.uint8) for lg in LIGAND_GROUPS}
    seq_has_lig: dict[str, np.ndarray] = {lg: np.zeros(n_seq, dtype=bool) for lg in LIGAND_GROUPS}

    # Additional S1A/S8 sub-motif: exact GDSGGP oxyanion-catalytic motif
    y_gds = np.zeros(total_tok, dtype=np.uint8)
    seq_has_gds = np.zeros(n_seq, dtype=bool)

    # Named Domain [FT] spans
    dom_key_map = {d: f"dom_ft_{_slug(d)}" for d in selected_domain_names}
    # Disambiguate collisions
    seen_dk: dict[str, int] = {}
    for d in list(dom_key_map.keys()):
        dk = dom_key_map[d]
        if dk in seen_dk:
            seen_dk[dk] += 1
            dom_key_map[d] = f"{dk}_{seen_dk[dk]}"
        else:
            seen_dk[dk] = 1
    y_dom: dict[str, np.ndarray] = {dk: np.zeros(total_tok, dtype=np.uint8) for dk in dom_key_map.values()}
    seq_has_dom: dict[str, np.ndarray] = {dk: np.zeros(n_seq, dtype=bool) for dk in dom_key_map.values()}

    for i, acc in enumerate(accs):
        st = int(starts[i])
        L = int(lengths[i])
        seq = seqs[i]
        rec = ft_map.get(acc, {})

        for cname, col, _, _ in extra_ft_specs:
            val = str(rec.get(col, ""))
            if val and val != "nan":
                for a, b in _parse_spans(val, L):
                    y_extra[cname][st + a : st + b + 1] = 1
                    seq_has_extra[cname][i] = True

        # Parse ligand-typed binding sites
        bind_s = str(rec.get("Binding site", ""))
        if bind_s and bind_s != "nan":
            for m in _BINDING_BLOCK_RE.finditer(bind_s):
                a = max(0, min(L - 1, int(m.group(1)) - 1))
                b = max(a, min(L - 1, (int(m.group(2)) - 1) if m.group(2) else a))
                lm = _LIGAND_RE.search(m.group(3))
                if not lm:
                    continue
                lig_txt = lm.group(1).strip().lower()
                for lg, kws in LIGAND_GROUPS.items():
                    if any(kw in lig_txt for kw in kws):
                        y_lig[lg][st + a : st + b + 1] = 1
                        seq_has_lig[lg][i] = True

        # GDSGGP exact catalytic motif
        for m in _GDSGGP_RE.finditer(seq):
            y_gds[st + m.start() : st + m.end()] = 1
            seq_has_gds[i] = True

        # Named Domain [FT] residue spans
        for dname, a, b in per_seq_doms[i]:
            dk = dom_key_map.get(dname)
            if dk is not None:
                y_dom[dk][st + a : st + b + 1] = 1
                seq_has_dom[dk][i] = True

    def _register_res(cname: str, y_arr: np.ndarray, has_seq: np.ndarray, scale: str, cat: str, min_clu: int = 3) -> None:
        pos_clu = int(len(set(clusters[has_seq])))
        if pos_clu < min_clu or int(y_arr.sum()) < 5:
            return
        res_concepts[cname] = {
            "y_tok": y_arr,
            "eval_seq_mask": has_seq.copy(),
            "n_pos_tokens": int(y_arr.sum()),
            "n_pos_sequences": int(has_seq.sum()),
            "n_pos_clusters": pos_clu,
        }
        concept_meta[cname] = {
            "scale": scale,
            "level": "residue_token",
            "category": cat,
            "is_clade_confounder": False,
        }

    # For held-out M3B (smaller cohort), allow min_clu=3; for discovery, enforce higher support thresholds
    eff_min_lig = 3 if selected_domain_names is not None and len(seq_df) < 1500 else min_ligand_clusters
    for cname, _, sc, cat in extra_ft_specs:
        _register_res(cname, y_extra[cname], seq_has_extra[cname], sc, cat, min_clu=3)
    for lg in LIGAND_GROUPS:
        _register_res(lg, y_lig[lg], seq_has_lig[lg], "residue", "ligand_binding", min_clu=eff_min_lig)
    _register_res("s1a_motif_gdsggp", y_gds, seq_has_gds, "motif", "protease_landmark", min_clu=3)
    for dname, dk in dom_key_map.items():
        _register_res(dk, y_dom[dk], seq_has_dom[dk], "domain", "named_domain_ft", min_clu=3)

    # 3. Protein-level concepts: keep Stage 1 protein concepts + add individual InterPro & PROSITE IDs
    prot_concepts: dict[str, dict[str, Any]] = {}
    for cname, cdict in base["protein_concepts"].items():
        prot_concepts[cname] = cdict
        is_clade = cname in CLADE_CONCEPTS
        concept_meta[cname] = {
            "scale": "clade" if is_clade else "protein_function",
            "level": "protein_sequence",
            "category": "clade_confounder" if is_clade else "protease_function",
            "is_clade_confounder": is_clade,
        }

    all_idx = np.arange(n_seq, dtype=np.int32)
    for ipr in selected_interpro_ids:
        y = np.array([1 if ipr in s else 0 for s in per_seq_iprs], dtype=np.uint8)
        n_pos_clu = int(len(set(clusters[y == 1])))
        n_neg_clu = int(len(set(clusters[y == 0])))
        if n_pos_clu >= 3 and n_neg_clu >= 3:
            cname = f"ipr_{ipr}"
            prot_concepts[cname] = {
                "eval_idx": all_idx,
                "y": y,
                "n_pos_sequences": int(y.sum()),
                "n_neg_sequences": int((y == 0).sum()),
                "n_pos_clusters": n_pos_clu,
                "n_neg_clusters": n_neg_clu,
            }
            concept_meta[cname] = {
                "scale": "domain",
                "level": "protein_sequence",
                "category": "interpro_domain",
                "is_clade_confounder": False,
            }

    for ps in selected_prosite_ids:
        if ps in ("PS00134", "PS00135"):
            continue  # Already covered at exact residue span level
        y = np.array([1 if ps in s else 0 for s in per_seq_ps], dtype=np.uint8)
        n_pos_clu = int(len(set(clusters[y == 1])))
        n_neg_clu = int(len(set(clusters[y == 0])))
        if n_pos_clu >= 3 and n_neg_clu >= 3:
            cname = f"prosite_{ps}"
            prot_concepts[cname] = {
                "eval_idx": all_idx,
                "y": y,
                "n_pos_sequences": int(y.sum()),
                "n_neg_sequences": int((y == 0).sum()),
                "n_pos_clusters": n_pos_clu,
                "n_neg_clusters": n_neg_clu,
            }
            concept_meta[cname] = {
                "scale": "motif",
                "level": "protein_sequence",
                "category": "prosite_motif",
                "is_clade_confounder": False,
            }

    return {
        "lengths": lengths,
        "starts": starts,
        "total_tokens": total_tok,
        "ser195_pos": base["ser195_pos"],
        "his57_pos": base["his57_pos"],
        "residue_concepts": res_concepts,
        "protein_concepts": prot_concepts,
        "concept_meta": concept_meta,
        "selected_domain_names": list(selected_domain_names),
        "selected_interpro_ids": list(selected_interpro_ids),
        "selected_prosite_ids": list(selected_prosite_ids),
    }


def compute_concept_entropy(f1_col: np.ndarray, q_col: np.ndarray, nonclade_mask: np.ndarray) -> tuple[int, float]:
    """Return (n_supported_concepts, normalized_shannon_entropy) over non-clade F1>=0.30 & q<0.01."""
    mask = nonclade_mask & (q_col < 0.01) & (f1_col >= 0.30)
    k = int(mask.sum())
    if k == 0:
        return 0, 0.0
    if k == 1:
        return 1, 0.0
    w = f1_col[mask].astype(np.float64)
    p = w / max(w.sum(), 1e-12)
    h = float(-np.sum(p * np.log(np.maximum(p, 1e-15))))
    return k, h


@torch.inference_mode()
def profile_multiscale_gpu(
    seq_df: pd.DataFrame,
    raw_seq_loader: Callable[[int], np.ndarray],
    concepts: dict[str, Any],
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    d_sae: int = 32768,
    device: str = "cuda:0",
    quantiles: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    frozen_max_act: np.ndarray | None = None,
    batch_tokens: int = 8192,
    shuffle_seed: int | None = None,
    compute_pvalues: bool = True,
) -> dict[str, Any]:
    """Fast 2-pass GPU multi-scale profiler with 4-quantile activation calibration & cluster BH-FDR.

    Pass 1 (skipped if frozen_max_act is provided): computes exact max activation per latent on discovery.
    Pass 2: accumulates exact cluster-weighted TP / Pred / Pos across ALL 4 quantile thresholds
            and ALL residue & protein concepts, plus paired/Welch cluster t-test p-values for the
            best-F1 quantile of every (concept, latent) pair (and optional shuffled-label null FDR).
    """
    dev = torch.device(device)
    n_seq = len(seq_df)
    lengths = concepts["lengths"]
    starts = concepts["starts"]
    total_tok = int(concepts["total_tokens"])
    clusters = seq_df["cluster_id"].astype(str).to_numpy()
    _, clu_inv = np.unique(clusters, return_inverse=True)
    n_clu = int(clu_inv.max()) + 1
    clu_sizes = np.bincount(clu_inv, minlength=n_clu).astype(np.float64)
    seq_cw = (1.0 / clu_sizes[clu_inv]).astype(np.float32)  # [n_seq]

    res_names = list(concepts["residue_concepts"].keys())
    prot_names = list(concepts["protein_concepts"].keys())
    n_res = len(res_names)
    n_prot = len(prot_names)
    n_q = len(quantiles)

    # Pass 1: discover per-latent max activation (if not frozen from discovery)
    if frozen_max_act is None:
        max_act_g = torch.zeros(d_sae, device=dev, dtype=torch.float32)
        buf_x: list[np.ndarray] = []
        buf_t = 0
        for i in range(n_seq):
            arr = raw_seq_loader(i)
            buf_x.append(arr)
            buf_t += arr.shape[0]
            if buf_t >= batch_tokens or i == n_seq - 1:
                xb = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(dev, dtype=torch.float32)
                zb = encode_fn(xb)
                max_act_g = torch.maximum(max_act_g, zb.max(dim=0).values)
                buf_x.clear()
                buf_t = 0
        max_act = max_act_g.cpu().numpy()
    else:
        max_act = np.asarray(frozen_max_act, dtype=np.float32)

    q_arr = np.asarray(quantiles, dtype=np.float32)  # [n_q]
    thresh_g = torch.from_numpy(q_arr[:, None] * max_act[None, :]).to(dev, dtype=torch.float32)  # [n_q, d_sae]
    # Ensure q=0 uses strict > 0.0 while q>0 uses >= q * max_act (with tiny positive floor if max_act==0)
    thresh_g[0] = 0.0
    if n_q > 1:
        thresh_g[1:] = torch.clamp(thresh_g[1:], min=1e-8)

    # Precompute residue-concept weighted matrices on CPU (indexed per batch)
    # To keep memory super lean, store dense uint8 [total_tok, n_res] (~200MB for 2M tok x 100 concepts)
    res_eval_seq = np.zeros((n_seq, n_res), dtype=np.float32)
    res_y_tok = np.zeros((total_tok, n_res), dtype=np.uint8)
    for ci, cname in enumerate(res_names):
        cd = concepts["residue_concepts"][cname]
        res_eval_seq[:, ci] = cd["eval_seq_mask"].astype(np.float32)
        res_y_tok[:, ci] = cd["y_tok"]

    # Cluster-weighted positive mass per residue concept
    tok_cw = np.repeat(seq_cw, lengths)  # [total_tok]
    res_pos_w = np.zeros(n_res, dtype=np.float64)
    for ci in range(n_res):
        res_pos_w[ci] = float(tok_cw[res_y_tok[:, ci] > 0].sum())

    # Accumulators on GPU: [n_q, n_res, d_sae] would be 4*100*32768*4B = 52MB — tiny on L40S 46GB!
    tp_res_g = torch.zeros((n_q, n_res, d_sae), device=dev, dtype=torch.float32)
    pred_res_g = torch.zeros((n_q, n_res, d_sae), device=dev, dtype=torch.float32)

    # Sequence-level binary firing per quantile [n_q, n_seq, d_sae] is too big dense;
    # instead accumulate protein-concept TP/Pred directly on GPU per batch using protein masks!
    prot_eval_m = np.zeros((n_seq, n_prot), dtype=np.float32)
    prot_y_m = np.zeros((n_seq, n_prot), dtype=np.float32)
    prot_pos_w = np.zeros(n_prot, dtype=np.float64)
    for pi, pname in enumerate(prot_names):
        pd_c = concepts["protein_concepts"][pname]
        ev = pd_c["eval_idx"]
        yy = pd_c["y"].astype(np.float32)
        prot_eval_m[ev, pi] = seq_cw[ev]
        prot_y_m[ev, pi] = seq_cw[ev] * yy
        prot_pos_w[pi] = float(prot_y_m[:, pi].sum())

    tp_prot_g = torch.zeros((n_q, n_prot, d_sae), device=dev, dtype=torch.float32)
    pred_prot_g = torch.zeros((n_q, n_prot, d_sae), device=dev, dtype=torch.float32)

    # Optional shuffled-label negative control (cluster-level permutation of labels!)
    do_shuf = shuffle_seed is not None
    if do_shuf:
        rng = np.random.default_rng(int(shuffle_seed))
        # Permute protein labels across clusters
        shuf_prot_y_m = np.zeros_like(prot_y_m)
        for pi in range(n_prot):
            pd_c = concepts["protein_concepts"][pname := prot_names[pi]]
            ev = pd_c["eval_idx"]
            yy = pd_c["y"]
            ev_clu = clu_inv[ev]
            uniq_c = np.unique(ev_clu)
            # Majority label per cluster, then permute across clusters
            c_lab = {int(c): int(np.round(yy[ev_clu == c].mean())) for c in uniq_c}
            perm_vals = rng.permutation([c_lab[int(c)] for c in uniq_c])
            c_map = {int(c): int(v) for c, v in zip(uniq_c, perm_vals)}
            y_sh = np.array([c_map[int(c)] for c in ev_clu], dtype=np.float32)
            shuf_prot_y_m[ev, pi] = seq_cw[ev] * y_sh
        shuf_tp_prot_g = torch.zeros((n_prot, d_sae), device=dev, dtype=torch.float32)
        # For residue concepts: permute positive token positions circularly by a random cluster-specific shift!
        shuf_shifts = rng.integers(5, 250, size=n_clu)
        shuf_res_y_tok = np.zeros_like(res_y_tok)
        for i in range(n_seq):
            st, L = int(starts[i]), int(lengths[i])
            if L <= 1:
                continue
            sh = int(shuf_shifts[clu_inv[i]]) % L
            shuf_res_y_tok[st : st + L] = np.roll(res_y_tok[st : st + L], shift=sh, axis=0)
        shuf_tp_res_g = torch.zeros((n_res, d_sae), device=dev, dtype=torch.float32)

    # Also track per-seq max activation in CSR (for p-values + exemplar extraction!)
    idx_list: list[np.ndarray] = []
    max_list: list[np.ndarray] = []
    indptr = np.zeros(n_seq + 1, dtype=np.int64)

    # Pass 2: stream batches on GPU
    buf_x: list[np.ndarray] = []
    buf_meta: list[tuple[int, int, int]] = []  # (si, global_start, L)
    buf_t = 0

    for i in range(n_seq):
        arr = raw_seq_loader(i)
        L = arr.shape[0]
        buf_x.append(arr)
        buf_meta.append((i, int(starts[i]), L))
        buf_t += L
        if buf_t < batch_tokens and i < n_seq - 1:
            continue

        xb = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(dev, dtype=torch.float32)
        zb = encode_fn(xb)  # [T, d_sae]
        T = zb.shape[0]

        # Build token-level weight matrices for this batch [T, n_res]
        s_indices = [m[0] for m in buf_meta]
        b_lens = [m[2] for m in buf_meta]
        tok_slices = [slice(m[1], m[1] + m[2]) for m in buf_meta]

        y_batch = np.concatenate([res_y_tok[sl] for sl in tok_slices], axis=0).astype(np.float32)  # [T, n_res]
        w_tok_b = np.repeat(seq_cw[s_indices], b_lens)[:, None]  # [T, 1]
        ev_tok_b = np.repeat(res_eval_seq[s_indices], b_lens, axis=0)  # [T, n_res]

        y_w_g = torch.from_numpy(y_batch * w_tok_b).to(dev)  # [T, n_res]
        ev_w_g = torch.from_numpy(ev_tok_b * w_tok_b).to(dev)  # [T, n_res]

        # Compute sequence-level max activation [B_seq, d_sae] on GPU!
        n_bseq = len(buf_meta)
        seq_max_g = torch.zeros((n_bseq, d_sae), device=dev, dtype=torch.float32)
        off = 0
        for bi, (_, _, L_s) in enumerate(buf_meta):
            seq_max_g[bi] = zb[off : off + L_s].max(dim=0).values
            off += L_s

        # Store sparse seq_max_g for p-value / downstream exemplar reuse
        sm_np = seq_max_g.cpu().numpy()
        for bi, (si, _, _) in enumerate(buf_meta):
            nz = np.flatnonzero(sm_np[bi] > 0.0)
            idx_list.append(nz.astype(np.int32))
            max_list.append(sm_np[bi, nz].astype(np.float32))
            indptr[si + 1] = indptr[si] + len(nz)

        # Protein weight matrices for this batch [B_seq, n_prot]
        py_g = torch.from_numpy(prot_y_m[s_indices]).to(dev)
        pe_g = torch.from_numpy(prot_eval_m[s_indices]).to(dev)

        for qi in range(n_q):
            if qi == 0:
                z_bin = (zb > 0.0).to(torch.float32)
                s_bin = (seq_max_g > 0.0).to(torch.float32)
            else:
                z_bin = (zb >= thresh_g[qi : qi + 1]).to(torch.float32)
                s_bin = (seq_max_g >= thresh_g[qi : qi + 1]).to(torch.float32)

            tp_res_g[qi].addmm_(y_w_g.T, z_bin)
            pred_res_g[qi].addmm_(ev_w_g.T, z_bin)
            tp_prot_g[qi].addmm_(py_g.T, s_bin)
            pred_prot_g[qi].addmm_(pe_g.T, s_bin)

            if do_shuf and qi == 0:
                sy_b = np.concatenate([shuf_res_y_tok[sl] for sl in tok_slices], axis=0).astype(np.float32)
                sy_w_g = torch.from_numpy(sy_b * w_tok_b).to(dev)
                shuf_tp_res_g.addmm_(sy_w_g.T, z_bin)
                spy_g = torch.from_numpy(shuf_prot_y_m[s_indices]).to(dev)
                shuf_tp_prot_g.addmm_(spy_g.T, s_bin)

        buf_x.clear()
        buf_meta.clear()
        buf_t = 0

    # Compute exact CW-F1 across all 4 quantiles!
    tp_r = tp_res_g.cpu().numpy().astype(np.float64)
    pr_r = pred_res_g.cpu().numpy().astype(np.float64)
    res_f1_q = (2.0 * tp_r) / np.maximum(pr_r + res_pos_w[None, :, None], 1e-12)  # [n_q, n_res, d_sae]
    res_prec_q = tp_r / np.maximum(pr_r, 1e-12)
    res_rec_q = tp_r / np.maximum(res_pos_w[None, :, None], 1e-12)

    tp_p = tp_prot_g.cpu().numpy().astype(np.float64)
    pr_p = pred_prot_g.cpu().numpy().astype(np.float64)
    prot_f1_q = (2.0 * tp_p) / np.maximum(pr_p + prot_pos_w[None, :, None], 1e-12)  # [n_q, n_prot, d_sae]

    # Pick best quantile per (concept, latent) (if frozen_max_act is None, pick max CW-F1; else keep full [n_q] too!)
    best_q_res = np.argmax(res_f1_q, axis=0)  # [n_res, d_sae]
    rr_idx = np.arange(n_res)[:, None]
    dd_idx = np.arange(d_sae)[None, :]
    res_f1_best = res_f1_q[best_q_res, rr_idx, dd_idx]

    best_q_prot = np.argmax(prot_f1_q, axis=0)  # [n_prot, d_sae]
    pp_idx = np.arange(n_prot)[:, None]
    prot_f1_best = prot_f1_q[best_q_prot, pp_idx, dd_idx]

    # Fast exact cluster-level statistical significance via cluster-aggregated normal approximation /
    # Welch t-test on candidate pairs with CW-F1 >= 0.15 (all pairs with F1 < 0.15 get p = 1.0,
    # keeping BH-FDR conservative across the FULL n_concepts * 32,768 family!).
    n_total_tests = (n_res + n_prot) * d_sae
    res_pvals = np.ones((n_res, d_sae), dtype=np.float64)
    prot_pvals = np.ones((n_prot, d_sae), dtype=np.float64)
    shuf_pvals_res = np.ones((n_res, d_sae), dtype=np.float64) if do_shuf else None
    shuf_pvals_prot = np.ones((n_prot, d_sae), dtype=np.float64) if do_shuf else None

    X_max = sp.csr_matrix(
        (np.concatenate(max_list) if max_list else np.empty(0, dtype=np.float32),
         np.concatenate(idx_list) if idx_list else np.empty(0, dtype=np.int32),
         indptr),
        shape=(n_seq, d_sae),
    )

    if compute_pvalues:
        # Protein-level cluster Welch t-test on candidates (F1 >= 0.15)
        X_csc = X_max.tocsc()
        for pi in range(n_prot):
            cands = np.flatnonzero(prot_f1_best[pi] >= 0.15)
            if len(cands) == 0:
                continue
            pd_c = concepts["protein_concepts"][prot_names[pi]]
            ev = pd_c["eval_idx"]
            yy = pd_c["y"].astype(bool)
            ev_c = clu_inv[ev]
            pos_c = np.unique(ev_c[yy])
            neg_c = np.unique(ev_c[~yy])
            if len(pos_c) < 3 or len(neg_c) < 3:
                continue
            # Vectorized cluster mean across candidate columns!
            sub_m = X_csc[ev][:, cands].toarray()  # [n_ev, n_cand]
            th_c = q_arr[best_q_prot[pi, cands]] * max_act[cands]
            bin_m = (sub_m > 0.0) if np.all(th_c == 0.0) else (sub_m >= np.where(th_c > 0, th_c, 1e-12)[None, :])
            bin_m = bin_m.astype(np.float64)
            # Aggregate to clusters via sparse indicator matrix [n_clu_ev, n_ev]
            uniq_ec, ec_inv = np.unique(ev_c, return_inverse=True)
            c_mat = sp.csr_matrix(
                (np.ones(len(ev), dtype=np.float64), (ec_inv, np.arange(len(ev)))),
                shape=(len(uniq_ec), len(ev)),
            )
            c_cnt = np.asarray(c_mat.sum(axis=1)).ravel()[:, None]
            c_means = (c_mat @ bin_m) / np.maximum(c_cnt, 1.0)  # [n_uniq_ec, n_cand]
            is_pos_u = np.isin(uniq_ec, pos_c)
            pos_v = c_means[is_pos_u]
            neg_v = c_means[~is_pos_u]
            # Vectorized one-sided Welch t-test (pos > neg)
            m1, m0 = pos_v.mean(axis=0), neg_v.mean(axis=0)
            v1, v0 = pos_v.var(axis=0, ddof=1), neg_v.var(axis=0, ddof=1)
            n1, n0 = float(pos_v.shape[0]), float(neg_v.shape[0])
            se = np.sqrt(v1 / n1 + v0 / n0)
            valid = (se > 1e-12) & (m1 > m0)
            t_stat = np.zeros_like(m1)
            t_stat[valid] = (m1[valid] - m0[valid]) / se[valid]
            num = (v1 / n1 + v0 / n0) ** 2
            den = (v1 / n1) ** 2 / max(n1 - 1.0, 1.0) + (v0 / n0) ** 2 / max(n0 - 1.0, 1.0)
            df_w = np.where(den > 1e-18, num / np.maximum(den, 1e-18), max(n1 + n0 - 2.0, 1.0))
            p_vec = np.ones_like(m1)
            p_vec[valid] = stats.t.sf(t_stat[valid], df=df_w[valid])
            prot_pvals[pi, cands] = np.clip(p_vec, 0.0, 1.0)

        # Residue-level cluster paired enrichment z-test (exact cluster-weighted rate inside vs outside
        # annotated positive residues, using conservative effective cluster count N_clu_pos!).
        # For each residue concept with pos_clu clusters, compute exact paired cluster rate difference
        # via a super-fast GPU Pass-3 ONLY on the active candidate latents (~500-2,000 latents)!
        res_cand_set: set[int] = set()
        for ci in range(n_res):
            res_cand_set.update(np.flatnonzero(res_f1_best[ci] >= 0.15).tolist())
        if do_shuf:
            shuf_r_f1 = (2.0 * shuf_tp_res_g.cpu().numpy()) / np.maximum(pr_r[0] + res_pos_w[:, None], 1e-12)
            for ci in range(n_res):
                res_cand_set.update(np.flatnonzero(shuf_r_f1[ci] >= 0.15).tolist())
        res_cands = np.array(sorted(res_cand_set), dtype=np.int64)

        if len(res_cands) > 0:
            n_rc = len(res_cands)
            cands_g = torch.from_numpy(res_cands).to(dev)
            # Map each latent in res_cands to its best quantile per concept -> simpler & exact:
            # accumulate per-cluster sum of (pos_fire_rate - neg_fire_rate) & squared diff for best_q!
            # Since n_rc ~ 1000-2500 and n_clu <= 4619, accumulate per-(concept, candidate) paired cluster
            # diff directly across clusters via GPU streaming!
            # Even faster: accumulate [n_clu, n_res] -> no, per-sequence paired diff (in_rate - out_rate)
            # weighted by cluster size! Wait: accumulate per-cluster sums in CPU numpy for ONLY the
            # (ci, cand) pairs that actually have F1 >= 0.15!
            active_pairs_by_ci: list[np.ndarray] = []
            shuf_pairs_by_ci: list[np.ndarray] = []
            cand_pos_map = {int(lid): idx for idx, lid in enumerate(res_cands)}
            for ci in range(n_res):
                cs = np.flatnonzero(res_f1_best[ci] >= 0.15)
                active_pairs_by_ci.append(cs)
                if do_shuf:
                    scs = np.flatnonzero(shuf_r_f1[ci] >= 0.15)
                    shuf_pairs_by_ci.append(scs)

            # Accumulate per-cluster mean (pos_rate - neg_rate) per active (ci, lid) pair
            # Only allocate for active pairs!
            pair_ci_list, pair_local_j_list, pair_q_list = [], [], []
            for ci, cs in enumerate(active_pairs_by_ci):
                for lid in cs:
                    pair_ci_list.append(ci)
                    pair_local_j_list.append(cand_pos_map[int(lid)])
                    pair_q_list.append(int(best_q_res[ci, lid]))
            n_pairs = len(pair_ci_list)
            pair_ci_arr = np.array(pair_ci_list, dtype=np.int32)
            pair_lj_arr = np.array(pair_local_j_list, dtype=np.int32)
            pair_q_arr = np.array(pair_q_list, dtype=np.int32)

            if n_pairs > 0:
                clu_sum_diff = np.zeros((n_clu, n_pairs), dtype=np.float32)
                clu_cnt_ev = np.zeros((n_clu, n_res), dtype=np.int32)
                for i in range(n_seq):
                    c_id = clu_inv[i]
                    clu_cnt_ev[c_id] += (res_eval_seq[i] > 0).astype(np.int32)

                # Group pairs by concept for fast batch extraction
                ci_to_pidx: dict[int, np.ndarray] = {}
                for ci in range(n_res):
                    pidx = np.flatnonzero(pair_ci_arr == ci)
                    if len(pidx) > 0:
                        ci_to_pidx[ci] = pidx

                th_cands = thresh_g[:, cands_g]  # [n_q, n_rc]
                buf_x.clear()
                buf_meta.clear()
                buf_t = 0
                for i in range(n_seq):
                    arr = raw_seq_loader(i)
                    L = arr.shape[0]
                    buf_x.append(arr)
                    buf_meta.append((i, int(starts[i]), L))
                    buf_t += L
                    if buf_t < batch_tokens and i < n_seq - 1:
                        continue
                    xb = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(dev, dtype=torch.float32)
                    zb_c = encode_fn(xb)[:, cands_g]  # [T, n_rc]
                    # Pre-threshold for all 4 quantiles on GPU -> move small [n_q, T, n_rc] uint8? Keep on GPU!
                    z_bins_q = [
                        (zb_c > 0.0).to(torch.float32) if qi == 0 else (zb_c >= th_cands[qi : qi + 1]).to(torch.float32)
                        for qi in range(n_q)
                    ]
                    off = 0
                    for si, gs, L_s in buf_meta:
                        c_id = clu_inv[si]
                        for ci, pidx in ci_to_pidx.items():
                            if res_eval_seq[si, ci] <= 0.0:
                                continue
                            y_s = res_y_tok[gs : gs + L_s, ci]
                            n_pos_s = int(y_s.sum())
                            n_neg_s = L_s - n_pos_s
                            if n_pos_s == 0 or n_neg_s == 0:
                                continue
                            pos_m = torch.from_numpy(y_s.astype(np.float32)).to(dev)
                            neg_m = 1.0 - pos_m
                            # Compute diff per quantile needed
                            ljs = pair_lj_arr[pidx]
                            qs = pair_q_arr[pidx]
                            for qi in np.unique(qs):
                                sub_m = qs == qi
                                sub_lj = ljs[sub_m]
                                z_sub = z_bins_q[qi][off : off + L_s, sub_lj]
                                pos_r = (pos_m @ z_sub) / float(n_pos_s)
                                neg_r = (neg_m @ z_sub) / float(n_neg_s)
                                clu_sum_diff[c_id, pidx[sub_m]] += (pos_r - neg_r).cpu().numpy()
                        off += L_s
                    buf_x.clear()
                    buf_meta.clear()
                    buf_t = 0

                # Compute exact 1-sided cluster paired t-test p-value for every active (ci, lid) pair
                for ci, pidx in ci_to_pidx.items():
                    ev_c_mask = clu_cnt_ev[:, ci] > 0
                    n_c = int(ev_c_mask.sum())
                    if n_c < 3:
                        continue
                    diffs = clu_sum_diff[ev_c_mask][:, pidx] / clu_cnt_ev[ev_c_mask, ci : ci + 1]
                    mu = diffs.mean(axis=0)
                    sd = diffs.std(axis=0, ddof=1)
                    se = sd / math.sqrt(n_c)
                    valid = (se > 1e-12) & (mu > 0.0)
                    p_vec = np.ones(len(pidx), dtype=np.float64)
                    t_v = np.zeros(len(pidx), dtype=np.float64)
                    t_v[valid] = mu[valid] / se[valid]
                    p_vec[valid] = stats.t.sf(t_v[valid], df=n_c - 1)
                    lids = res_cands[pair_lj_arr[pidx]]
                    res_pvals[ci, lids] = np.clip(p_vec, 0.0, 1.0)

        # Shuffled null p-values (same cluster-level test on shuffled pairs!)
        if do_shuf:
            # Protein shuffled Welch t-test
            shuf_p_f1 = (2.0 * shuf_tp_prot_g.cpu().numpy()) / np.maximum(pr_p[0] + prot_pos_w[:, None], 1e-12)
            for pi in range(n_prot):
                cands = np.flatnonzero(shuf_p_f1[pi] >= 0.15)
                if len(cands) == 0:
                    continue
                ev = concepts["protein_concepts"][prot_names[pi]]["eval_idx"]
                yy = (shuf_prot_y_m[ev, pi] > 0).astype(bool)
                ev_c = clu_inv[ev]
                pos_c = np.unique(ev_c[yy])
                neg_c = np.unique(ev_c[~yy])
                if len(pos_c) < 3 or len(neg_c) < 3:
                    continue
                bin_m = (X_csc[ev][:, cands].toarray() > 0.0).astype(np.float64)
                uniq_ec, ec_inv = np.unique(ev_c, return_inverse=True)
                c_mat = sp.csr_matrix(
                    (np.ones(len(ev), dtype=np.float64), (ec_inv, np.arange(len(ev)))),
                    shape=(len(uniq_ec), len(ev)),
                )
                c_cnt = np.asarray(c_mat.sum(axis=1)).ravel()[:, None]
                c_means = (c_mat @ bin_m) / np.maximum(c_cnt, 1.0)
                is_pos_u = np.isin(uniq_ec, pos_c)
                pos_v, neg_v = c_means[is_pos_u], c_means[~is_pos_u]
                m1, m0 = pos_v.mean(axis=0), neg_v.mean(axis=0)
                v1, v0 = pos_v.var(axis=0, ddof=1), neg_v.var(axis=0, ddof=1)
                n1, n0 = float(pos_v.shape[0]), float(neg_v.shape[0])
                se = np.sqrt(v1 / n1 + v0 / n0)
                valid = (se > 1e-12) & (m1 > m0)
                t_stat = np.zeros_like(m1)
                t_stat[valid] = (m1[valid] - m0[valid]) / se[valid]
                p_vec = np.ones_like(m1)
                p_vec[valid] = stats.t.sf(t_stat[valid], df=max(n1 + n0 - 2.0, 1.0))
                shuf_pvals_prot[pi, cands] = np.clip(p_vec, 0.0, 1.0)

            # Residue shuffled paired cluster t-test (only if any shuffled pair hits F1 >= 0.15)
            sp_ci, sp_lj = [], []
            for ci, scs in enumerate(shuf_pairs_by_ci):
                for lid in scs:
                    sp_ci.append(ci)
                    sp_lj.append(cand_pos_map[int(lid)])
            if len(sp_ci) > 0:
                sp_ci_arr = np.array(sp_ci, dtype=np.int32)
                sp_lj_arr = np.array(sp_lj, dtype=np.int32)
                s_clu_diff = np.zeros((n_clu, len(sp_ci)), dtype=np.float32)
                s_clu_cnt = np.zeros((n_clu, n_res), dtype=np.int32)
                for i in range(n_seq):
                    s_clu_cnt[clu_inv[i]] += (res_eval_seq[i] > 0).astype(np.int32)
                sci_map = {ci: np.flatnonzero(sp_ci_arr == ci) for ci in range(n_res) if np.any(sp_ci_arr == ci)}
                buf_x.clear()
                buf_meta.clear()
                buf_t = 0
                for i in range(n_seq):
                    arr = raw_seq_loader(i)
                    L = arr.shape[0]
                    buf_x.append(arr)
                    buf_meta.append((i, int(starts[i]), L))
                    buf_t += L
                    if buf_t < batch_tokens and i < n_seq - 1:
                        continue
                    xb = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(dev, dtype=torch.float32)
                    zb_0 = (encode_fn(xb)[:, cands_g] > 0.0).to(torch.float32)
                    off = 0
                    for si, gs, L_s in buf_meta:
                        c_id = clu_inv[si]
                        for ci, pidx in sci_map.items():
                            if res_eval_seq[si, ci] <= 0.0:
                                continue
                            y_s = shuf_res_y_tok[gs : gs + L_s, ci]
                            np_s = int(y_s.sum())
                            nn_s = L_s - np_s
                            if np_s == 0 or nn_s == 0:
                                continue
                            pm = torch.from_numpy(y_s.astype(np.float32)).to(dev)
                            nm = 1.0 - pm
                            z_sub = zb_0[off : off + L_s, sp_lj_arr[pidx]]
                            s_clu_diff[c_id, pidx] += ((pm @ z_sub) / np_s - (nm @ z_sub) / nn_s).cpu().numpy()
                        off += L_s
                    buf_x.clear()
                    buf_meta.clear()
                    buf_t = 0
                for ci, pidx in sci_map.items():
                    ev_m = s_clu_cnt[:, ci] > 0
                    nc = int(ev_m.sum())
                    if nc < 3:
                        continue
                    dd = s_clu_diff[ev_m][:, pidx] / s_clu_cnt[ev_m, ci : ci + 1]
                    mu, sd = dd.mean(axis=0), dd.std(axis=0, ddof=1)
                    se = sd / math.sqrt(nc)
                    v = (se > 1e-12) & (mu > 0.0)
                    pv = np.ones(len(pidx), dtype=np.float64)
                    pv[v] = stats.t.sf(mu[v] / se[v], df=nc - 1)
                    shuf_pvals_res[ci, res_cands[sp_lj_arr[pidx]]] = np.clip(pv, 0.0, 1.0)

    # Full-family BH-FDR across all (n_res + n_prot) * d_sae tests!
    all_p = np.vstack([res_pvals, prot_pvals])
    all_q = benjamini_hochberg_qvalues(all_p)
    res_qvals = all_q[:n_res]
    prot_qvals = all_q[n_res:]

    shuf_sig = 0
    shuf_fdr = 0.0
    if do_shuf:
        shuf_all_p = np.vstack([shuf_pvals_res, shuf_pvals_prot])
        shuf_all_q = benjamini_hochberg_qvalues(shuf_all_p)
        shuf_all_f1 = np.vstack([shuf_r_f1, shuf_p_f1])
        shuf_sig = int(((shuf_all_q < 0.01) & (shuf_all_f1 >= 0.30)).sum())
        shuf_fdr = float(shuf_sig / max(n_total_tests, 1))

    return {
        "max_act": max_act,
        "quantiles": list(quantiles),
        "res_names": res_names,
        "prot_names": prot_names,
        "res_f1_q": res_f1_q,
        "res_prec_q": res_prec_q,
        "res_rec_q": res_rec_q,
        "res_f1_best": res_f1_best,
        "best_q_res": best_q_res,
        "res_pvals": res_pvals,
        "res_qvals": res_qvals,
        "prot_f1_q": prot_f1_q,
        "prot_f1_best": prot_f1_best,
        "best_q_prot": best_q_prot,
        "prot_pvals": prot_pvals,
        "prot_qvals": prot_qvals,
        "X_max": X_max,
        "n_total_tests": n_total_tests,
        "shuffled_null_sig_count": shuf_sig,
        "shuffled_null_fdr": shuf_fdr,
    }


@torch.inference_mode()
def extract_contrastive_windows_gpu(
    seq_df: pd.DataFrame,
    raw_seq_loader: Callable[[int], np.ndarray],
    ft_df: pd.DataFrame,
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    latent_ids: list[int],
    X_max: sp.csr_matrix,
    dominant_aa_map: dict[int, str],
    device: str = "cuda:0",
    n_pos: int = 8,
    n_neg: int = 5,
    window_half: int = 10,
    is_heldout: bool = False,
    seed: int = 42,
) -> dict[int, dict[str, Any]]:
    """Extract compact +/-10 AA activation windows (positives + silent hard negatives) for Stage 2 LLM.

    For discovery prompts (is_heldout=False): top-activating sequences + silent hard negatives
    (same role or containing dominant peak AA with z == 0).
    For Milestone 3B held-out simulation (is_heldout=True): up to 6 positive + 6 silent held-out
    windows with ground-truth peak activation values stored separately for blinded scoring.
    """
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    X_csc = X_max.tocsc()
    roles = seq_df["role"].astype(str).to_numpy()
    seqs = seq_df["sequence"].astype(str).tolist()
    accs = seq_df["accession"].astype(str).tolist()
    clusters = seq_df["cluster_id"].astype(str).to_numpy()
    ft_map = ft_df.set_index("Entry").to_dict(orient="index") if "Entry" in ft_df.columns else {}

    # Choose target sequences per latent (cluster-diverse!)
    needed_seqs: set[int] = set()
    plan: dict[int, tuple[list[int], list[int]]] = {}

    for lid in latent_ids:
        col = X_csc[:, lid].toarray().ravel()
        pos_idx = np.flatnonzero(col > 0.0)
        # Cluster-diverse top positives (one per cluster first)
        order = pos_idx[np.argsort(-col[pos_idx])]
        chosen_pos: list[int] = []
        seen_c: set[str] = set()
        for si in order:
            c = clusters[si]
            if c not in seen_c:
                chosen_pos.append(int(si))
                seen_c.add(c)
                if len(chosen_pos) >= n_pos:
                    break
        if len(chosen_pos) < n_pos:
            for si in order:
                if int(si) not in chosen_pos:
                    chosen_pos.append(int(si))
                    if len(chosen_pos) >= n_pos:
                        break

        # Hard negatives: silent sequences (z == 0), prioritizing same dominant role (protease if
        # protease-enriched) and containing dominant peak AA!
        neg_pool = np.flatnonzero(col == 0.0)
        pos_roles = [roles[si] for si in chosen_pos]
        maj_role = max(set(pos_roles), key=pos_roles.count) if pos_roles else "bg"
        dom_aa = dominant_aa_map.get(lid, "")
        same_role_neg = [int(si) for si in neg_pool if roles[si] == maj_role and (not dom_aa or dom_aa in seqs[si])]
        if len(same_role_neg) < n_neg:
            same_role_neg = [int(si) for si in neg_pool if roles[si] == maj_role]
        if len(same_role_neg) < n_neg:
            same_role_neg = [int(si) for si in neg_pool]
        rng.shuffle(same_role_neg)
        chosen_neg: list[int] = []
        seen_nc: set[str] = set()
        for si in same_role_neg:
            c = clusters[si]
            if c not in seen_nc:
                chosen_neg.append(si)
                seen_nc.add(c)
                if len(chosen_neg) >= n_neg:
                    break
        plan[lid] = (chosen_pos, chosen_neg)
        needed_seqs.update(chosen_pos)
        needed_seqs.update(chosen_neg)

    # Single GPU pass ONLY over the union of needed sequences, slicing ONLY the requested latents!
    lids_arr = np.array(latent_ids, dtype=np.int64)
    lids_g = torch.from_numpy(lids_arr).to(dev)
    lid_to_col = {int(lid): j for j, lid in enumerate(latent_ids)}
    seq_z_cache: dict[int, np.ndarray] = {}
    needed_list = sorted(needed_seqs)
    for si in needed_list:
        xb = torch.from_numpy(raw_seq_loader(si)).to(dev, dtype=torch.float32)
        zb = encode_fn(xb)[:, lids_g].cpu().numpy().astype(np.float32)  # [L, n_lids]
        seq_z_cache[si] = zb

    def _ctx_snippet(acc: str, seq_len: int, pos: int) -> str:
        rec = ft_map.get(acc, {})
        parts: list[str] = []
        org = str(rec.get("Organism", ""))
        if org and org != "nan":
            parts.append(f"Org={org[:35]}")
        # Compact domain/annotation context (STRICTLY non-leaking: never print our atlas concept name)
        dom_s = str(rec.get("Domain [FT]", ""))
        if dom_s and dom_s != "nan":
            dn = []
            for m in _DOMAIN_BLOCK_RE.finditer(dom_s):
                a, b = int(m.group(1)) - 1, (int(m.group(2)) - 1) if m.group(2) else int(m.group(1)) - 1
                nm = _NOTE_RE.search(m.group(3))
                if nm and a <= pos <= b:
                    dn.append(nm.group(1))
            if dn:
                parts.append(f"Domain={dn[0][:30]}")
        for col_lbl, tag in [("Signal peptide", "Signal"), ("Transmembrane", "TM"), ("Active site", "ActSite"), ("Disulfide bond", "Disulfid"), ("Binding site", "Bind")]:
            vs = str(rec.get(col_lbl, ""))
            if vs and vs != "nan":
                for a, b in _parse_spans(vs, seq_len):
                    if a - 2 <= pos <= b + 2:
                        parts.append(tag)
                        break
        return "; ".join(parts) if parts else "Unannotated region"

    def _format_window(seq: str, z_vec: np.ndarray, center: int) -> str:
        L = len(seq)
        lo = max(0, center - window_half)
        hi = min(L, center + window_half + 1)
        toks = []
        for p in range(lo, hi):
            v = float(z_vec[p])
            if v > 0.0:
                toks.append(f"[{seq[p]}:{v:.2f}]")
            else:
                toks.append(seq[p])
        return f"pos {center+1}/{L} ({lo+1}-{hi}): " + "".join(toks)

    out: dict[int, dict[str, Any]] = {}
    for lid in latent_ids:
        cj = lid_to_col[lid]
        pos_s, neg_s = plan[lid]
        dom_aa = dominant_aa_map.get(lid, "")
        pos_items = []
        for si in pos_s:
            zv = seq_z_cache[si][:, cj]
            pk = int(np.argmax(zv))
            pk_v = float(zv[pk])
            seq = seqs[si]
            pos_items.append({
                "accession": accs[si],
                "role": roles[si],
                "cluster_id": clusters[si],
                "peak_pos_1idx": pk + 1,
                "seq_len": len(seq),
                "peak_aa": seq[pk],
                "peak_act": round(pk_v, 4),
                "n_active_tok": int((zv > 0.0).sum()),
                "window_highlighted": _format_window(seq, zv, pk),
                "window_plain": seq[max(0, pk - window_half) : min(len(seq), pk + window_half + 1)],
                "context": _ctx_snippet(accs[si], len(seq), pk),
            })
        neg_items = []
        for si in neg_s:
            zv = seq_z_cache[si][:, cj]
            seq = seqs[si]
            # Pick a realistic occurrence of dom_aa (or sequence midpoint) for contrastive window
            aa_locs = [p for p, ch in enumerate(seq) if ch == dom_aa] if dom_aa else []
            center = int(aa_locs[len(aa_locs) // 2]) if aa_locs else len(seq) // 2
            neg_items.append({
                "accession": accs[si],
                "role": roles[si],
                "cluster_id": clusters[si],
                "center_pos_1idx": center + 1,
                "seq_len": len(seq),
                "center_aa": seq[center],
                "peak_act": 0.0,
                "window_highlighted": _format_window(seq, zv, center),
                "window_plain": seq[max(0, center - window_half) : min(len(seq), center + window_half + 1)],
                "context": _ctx_snippet(accs[si], len(seq), center),
            })
        out[int(lid)] = {
            "latent_id": int(lid),
            "is_heldout": bool(is_heldout),
            "positives": pos_items,
            "negatives": neg_items,
        }
    return out


# =============================================================================
# Stage 2: Gemini Neon REST Client, Secret Guardrails & Hard Budget Circuit Breaker
# =============================================================================

def verify_secret_git_ignored(env_path: Path = Path("GEMINI_API_KEY.env")) -> dict[str, Any]:
    """Verify GEMINI_API_KEY.env exists, is git-ignored, and is NOT tracked in Git."""
    env_path = Path(env_path)
    if not env_path.exists():
        raise FileNotFoundError(f"Secret file not found: {env_path}")
    chk = subprocess.run(["git", "check-ignore", "-v", str(env_path)], capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError(f"SECURITY GUARDRAIL FAILED: {env_path} is NOT ignored by .gitignore!")
    lsf = subprocess.run(["git", "ls-files", str(env_path)], capture_output=True, text=True)
    if lsf.stdout.strip():
        raise RuntimeError(f"SECURITY GUARDRAIL FAILED: {env_path} IS tracked in Git!")
    return {
        "secret_file": str(env_path),
        "git_check_ignore_matched": True,
        "git_check_ignore_rule": chk.stdout.strip(),
        "git_ls_files_empty": True,
    }


def load_gemini_api_key_redacted(env_path: Path = Path("GEMINI_API_KEY.env")) -> str:
    """Load Gemini API key from env file into memory without ever logging/printing it."""
    verify_secret_git_ignored(env_path)
    raw = Path(env_path).read_text().strip()
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if "=" in ln:
            _, v = ln.split("=", 1)
            key = v.strip().strip('"').strip("'")
        else:
            key = ln.strip().strip('"').strip("'")
        if key:
            return key
    raise ValueError(f"No API key found inside {env_path}")


def resolve_gemini_neon_model(api_key: str, timeout: int = 30) -> dict[str, Any]:
    """Query live /v1beta/models to resolve exact Gemini Neon API model ID. Fails fast if absent."""
    r = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": api_key},
        params={"pageSize": 100},
        timeout=timeout,
    )
    r.raise_for_status()
    models = r.json().get("models", [])
    matches = [
        m for m in models
        if ("neon" in m.get("name", "").lower() or "neon" in m.get("displayName", "").lower())
        and "generateContent" in m.get("supportedGenerationMethods", [])
    ]
    if not matches:
        raise RuntimeError("No live Gemini Neon model found in /v1beta/models! Refusing to substitute.")
    chosen = matches[0]
    return {
        "model_resource_name": chosen["name"],
        "model_id": chosen["name"].replace("models/", ""),
        "display_name": chosen.get("displayName", ""),
        "input_token_limit": chosen.get("inputTokenLimit"),
        "output_token_limit": chosen.get("outputTokenLimit"),
        "all_neon_matches": [m["name"] for m in matches],
    }


class BudgetTracker:
    """Thread-safe conservative USD spend tracker with hard circuit breaker."""

    def __init__(
        self,
        hard_cap_usd: float = 50.0,
        circuit_breaker_usd: float = 45.0,
        input_usd_per_m: float = DEFAULT_INPUT_USD_PER_M,
        output_usd_per_m: float = DEFAULT_OUTPUT_USD_PER_M,
    ) -> None:
        self.hard_cap_usd = float(hard_cap_usd)
        self.circuit_breaker_usd = float(circuit_breaker_usd)
        self.input_usd_per_m = float(input_usd_per_m)
        self.output_usd_per_m = float(output_usd_per_m)
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.thought_tokens = 0
        self.n_calls = 0

    def record(self, usage_meta: dict[str, Any]) -> float:
        pt = int(usage_meta.get("promptTokenCount", 0) or 0)
        ct = int(usage_meta.get("candidatesTokenCount", 0) or 0)
        tt = int(usage_meta.get("thoughtsTokenCount", 0) or 0)
        self.prompt_tokens += pt
        self.output_tokens += ct
        self.thought_tokens += tt
        self.n_calls += 1
        return self.estimated_usd()

    def estimated_usd(self) -> float:
        # Conservatively bill thought tokens at output token rate
        billable_out = self.output_tokens + self.thought_tokens
        return (self.prompt_tokens / 1e6) * self.input_usd_per_m + (billable_out / 1e6) * self.output_usd_per_m

    def check_budget(self) -> None:
        spent = self.estimated_usd()
        if spent >= self.circuit_breaker_usd:
            raise RuntimeError(
                f"BUDGET CIRCUIT BREAKER TRIGGERED: estimated spend ${spent:.2f} >= ${self.circuit_breaker_usd:.2f} "
                f"(hard cap ${self.hard_cap_usd:.2f}). Aborting cleanly."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_api_calls": int(self.n_calls),
            "total_prompt_tokens": int(self.prompt_tokens),
            "total_candidates_tokens": int(self.output_tokens),
            "total_thoughts_tokens": int(self.thought_tokens),
            "input_usd_per_m_conservative": self.input_usd_per_m,
            "output_usd_per_m_conservative": self.output_usd_per_m,
            "estimated_total_usd": round(self.estimated_usd(), 4),
            "circuit_breaker_usd": self.circuit_breaker_usd,
            "hard_cap_usd": self.hard_cap_usd,
            "within_budget": bool(self.estimated_usd() <= self.hard_cap_usd),
        }


def call_gemini_json(
    api_key: str,
    model_id: str,
    prompt_text: str,
    response_schema: dict[str, Any],
    max_output_tokens: int = 4096,
    thinking_level: str | None = "LOW",
    temperature: float = 0.1,
    timeout: int = 120,
    max_retries: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call Gemini generateContent REST API with strict JSON schema & exponential backoff on 429/503."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
        "responseMimeType": "application/json",
        "responseSchema": response_schema,
    }
    if thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": gen_cfg,
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = min(60.0, (2.0 ** attempt) + 0.5)
                time.sleep(wait_s)
                last_err = requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                continue
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usageMetadata", {})
            cands = data.get("candidates", [])
            if not cands:
                raise ValueError(f"Empty candidates in Gemini response: {str(data)[:250]}")
            parts = cands[0].get("content", {}).get("parts", [])
            raw_txt = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought")).strip()
            parsed = json.loads(raw_txt)
            return parsed, usage
        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt == max_retries:
                break
            time.sleep(min(30.0, 1.5 * attempt))
    raise RuntimeError(f"Gemini API call failed after {max_retries} attempts: {type(last_err).__name__}: {last_err}")
