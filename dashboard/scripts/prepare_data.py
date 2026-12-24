#!/usr/bin/env python3
"""Reproducible data preparation pipeline for the ProGen-3 Feature Atlas dashboard.

Reads ONLY authorized canonical summaries and non-reserved discovery/M3B artifacts
(NEVER opens final_cohort.csv or reserved 726 sequences) and exports typed, compact
JSON indexes plus a SHA-256 provenance manifest under dashboard/.generated/.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "dashboard" / ".generated"

# Regex to parse highlighted windows like: pos 63/270 (53-73): LTEEWVLTAA[H:8.35]CVDPNDNPIP
_WIN_HDR_RE = re.compile(r"pos\s+(\d+)/(\d+)\s+\((\d+)-(\d+)\):\s*(.*)")
_WIN_TOK_RE = re.compile(r"\[([A-Za-z]):([0-9.eE+-]+)\]|([A-Za-z])")
_SPAN_RE = re.compile(r"(\d+)(?:\.\.(\d+))?")
_DOMAIN_RE = re.compile(r"DOMAIN\s+(\d+)(?:\.\.(\d+))?(.*?)(?=;\s*DOMAIN\s+\d|$)", re.DOTALL)
_NOTE_RE = re.compile(r'/note="([^"]+)"')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_num(v: Any, ndigits: int | None = None) -> float | None:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return float(int(v))
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits) if ndigits is not None else fv


def clean_int(v: Any) -> int | None:
    nv = clean_num(v)
    return int(round(nv)) if nv is not None else None


def clean_bool(v: Any) -> bool | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def clean_str(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return None
    return s


def parse_highlighted_window(win_str: str) -> dict[str, Any]:
    """Parse 'pos 63/270 (53-73): LTEE[H:8.35]CV' into structured per-residue tokens."""
    m = _WIN_HDR_RE.match(str(win_str).strip())
    if not m:
        return {"center_1idx": None, "seq_len": None, "start_1idx": 1, "end_1idx": 0, "residues": []}
    center, seq_len, start_1, end_1, body = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
    residues = []
    pos = start_1
    for tm in _WIN_TOK_RE.finditer(body):
        if tm.group(1) is not None:
            aa = tm.group(1)
            val = clean_num(tm.group(2), 3) or 0.0
        else:
            aa = tm.group(3)
            val = 0.0
        residues.append({"pos": pos, "aa": aa, "act": val})
        pos += 1
    return {
        "center_1idx": center,
        "seq_len": seq_len,
        "start_1idx": start_1,
        "end_1idx": end_1,
        "residues": residues,
    }


def df_to_clean_records(df: pd.DataFrame, round_digits: int = 6) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        rec: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (bool, np.bool_)):
                rec[k] = bool(v)
            elif isinstance(v, (int, np.integer)):
                rec[k] = int(v)
            elif isinstance(v, (float, np.floating)):
                rec[k] = clean_num(v, round_digits)
            else:
                rec[k] = clean_str(v)
        records.append(rec)
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_sources: list[dict[str, Any]] = []

    def reg(
        rel_path: str,
        experiment: str,
        checkpoint: str,
        seed: str,
        cohort: str,
        metrics: str,
        transform: str = "Direct typed ingestion (missing values preserved as null)",
    ) -> Path | None:
        p = REPO_ROOT / rel_path
        avail = p.exists()
        entry: dict[str, Any] = {
            "path": rel_path,
            "format": p.suffix.lstrip(".") or "unknown",
            "experiment": experiment,
            "checkpoint": checkpoint,
            "seed": seed,
            "cohort": cohort,
            "transformation": transform,
            "metric_definitions": metrics,
            "available": avail,
            "size_bytes": int(p.stat().st_size) if avail else None,
            "sha256": sha256_file(p) if (avail and p.stat().st_size < 50_000_000) else None,
        }
        manifest_sources.append(entry)
        return p if avail else None

    print("=== ProGen-3 Feature Atlas: Preparing Typed Dashboard Indexes ===", flush=True)

    # 1. Primary 32,768-feature Atlas (Stage 1 + Stage 1B + Stage 2 merged for m2a_s1a10_fullseq_auxk seed 137)
    p_s1 = reg(
        "results/summaries/protease_feature_atlas/seed137_32k_statistical_atlas.csv",
        "Stage 1 32K Statistical Feature Atlas",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Non-reserved discovery (8,022 seqs / 4,619 clusters: 3,059 S1A, 1,938 S8, 3,025 BG)",
        "Firing rates (seq/tok), OR, spatial scope, anti-triviality, Ser195/His57 offsets, 32K x 32K cross-seed cosines",
    )
    p_ann = reg(
        "results/summaries/protease_feature_atlas/seed137_protease_and_bg_atlas_annotated.csv",
        "Stage 1B + Stage 2 Unified Annotated Atlas",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Discovery (8,022 seqs) + M3B Held-Out (660 seqs, 0% 70%-ID overlap)",
        "178-concept multi-scale CW-F1/q, 4-quantile thresholds, concept entropy, Gemini Neon labels & blinded M3B sim r/AUROC/F1",
    )
    p_menu = reg(
        "results/summaries/protease_feature_atlas/milestone4_tier1_steering_menu.csv",
        "Stage 2 Milestone 4 Steering Menu",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Discovery + M3B Held-Out Verified Tier-1 Subset (447 latents)",
        "steering_rank, composite_steering_priority, verification_status, cross-seed cosine, BG token firing < 0.001",
    )
    p_1b_full = reg(
        "results/20261224/protease_feature_atlas/stage1b_seed137_32k_enriched.csv.gz",
        "Stage 1B Full 32K Enriched Table (local)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Discovery (8,022 seqs) + M3B Held-Out (660 seqs)",
        "Full 32,768-row Stage 1B ms_top_concept/scale/cw_f1/q/entropy for unannotated tail features",
        "Merged onto Stage 1 32K base so all 32,768 latents have complete Stage 1B columns",
    )
    p_ex = reg(
        "results/20261224/protease_feature_atlas/stage2_exemplars.json.gz",
        "Stage 2 Contrastive Discovery & M3B Held-Out Exemplars (local)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Non-reserved discovery (8 pos / 5 hard-neg) + M3B held-out (6 pos / 6 neg) across 431 latents",
        "Exact +/-10 AA per-residue activation windows [AA:act], peak positions, UniProt context",
        "Parsed into per-residue token arrays for Feature Sequence Viewer & Protein Explorer",
    )
    p_s1_audit = reg(
        "results/summaries/protease_feature_atlas/stage1_gate_audit.json",
        "Stage 1 Exit Gate Audit",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Discovery (8,022 seqs) vs M3B Held-Out (660 seqs)",
        "Exit Gate criteria 1-4, disjointness audit, shuffled-null FDR, protected SHA-256",
    )
    p_1b_audit = reg(
        "results/summaries/protease_feature_atlas/stage1b_gate_audit.json",
        "Stage 1B Multi-Scale Pre-Flight & Dry-Run Audit",
        "m2a_s1a10_fullseq_auxk (seeds 42, 137, 256) vs controls",
        "42, 137, 256",
        "Discovery (8,022 seqs) + M3B Held-Out (660 seqs)",
        "5-model concept recovery, BG/S1A/S8 coverage, 5-latent Gemini Neon blinded dry run",
    )
    p_s2_man = reg(
        "results/summaries/protease_feature_atlas/stage2_api_spend_manifest.json",
        "Stage 2 Gemini Neon Spend & Verification Manifest",
        "m2a_s1a10_fullseq_auxk (seed 137) + gemini-4-neon",
        "137",
        "431 Stage 2 latents + 80 shuffled-description null pairs on M3B held-out",
        "Blinded simulation Pearson r, AUROC, binary F1, MWU p-value, API token & USD spend",
    )

    assert p_s1 is not None and p_ann is not None and p_menu is not None
    df_s1 = pd.read_csv(p_s1).set_index("latent_id")
    df_ann = pd.read_csv(p_ann).set_index("latent_id")
    df_menu = pd.read_csv(p_menu).set_index("latent_id")
    df_1b_enr = pd.read_csv(p_1b_full).set_index("latent_id") if p_1b_full is not None else None

    exemplars_raw: dict[str, Any] = {}
    if p_ex is not None:
        with gzip.open(p_ex, "rt", encoding="utf-8") as gz:
            exemplars_raw = json.load(gz)
    disc_win_raw = exemplars_raw.get("discovery_windows", {})
    ho_win_raw = exemplars_raw.get("heldout_m3b_windows", {})

    # Build compact 32,768-row feature table + rich per-feature detail map
    atlas_compact: list[dict[str, Any]] = []
    features_rich: dict[str, dict[str, Any]] = {}

    for lid in range(32768):
        r1 = df_s1.loc[lid]
        has_ann = lid in df_ann.index
        ra = df_ann.loc[lid] if has_ann else None
        r1b = df_1b_enr.loc[lid] if (df_1b_enr is not None and lid in df_1b_enr.index) else None
        rm = df_menu.loc[lid] if lid in df_menu.index else None

        def pick(col: str, fallback: Any = None) -> Any:
            if ra is not None and col in ra.index:
                val = ra[col]
                if not (isinstance(val, float) and math.isnan(val)):
                    return val
            if r1b is not None and col in r1b.index:
                val = r1b[col]
                if not (isinstance(val, float) and math.isnan(val)):
                    return val
            if col in r1.index:
                val = r1[col]
                if not (isinstance(val, float) and math.isnan(val)):
                    return val
            return fallback

        v_status = clean_str(ra["verification_status"]) if ra is not None else "unannotated"
        m4_tier = clean_str(ra["milestone4_steering_tier"]) if ra is not None else clean_str(r1["milestone4_steering_tier"])
        has_ex = str(lid) in disc_win_raw

        ms_concept = clean_str(pick("ms_top_concept")) or clean_str(r1.get("top_concept"))
        ms_scale = clean_str(pick("ms_top_scale"))
        ms_f1 = clean_num(pick("ms_top_cw_f1"), 4)
        ms_f1_z0 = clean_num(pick("ms_top_cw_f1_z0"), 4)
        ms_q = clean_num(pick("ms_top_q_value"))
        ms_qfrac = clean_num(pick("ms_best_quantile_frac"), 2)
        m3b_f1 = clean_num(pick("m3b_heldout_cw_f1"), 4)
        m3b_conf = clean_bool(pick("m3b_heldout_confirmed"))
        repro_3s = clean_bool(pick("ms_3seed_partner_functional_match"))
        llm_label = clean_str(ra["llm_label"]) if ra is not None else None
        llm_r = clean_num(ra["llm_val_pearson_r"], 4) if ra is not None else None
        llm_auc = clean_num(ra["llm_val_auroc"], 4) if ra is not None else None
        llm_f1 = clean_num(ra["llm_val_binary_f1"], 4) if ra is not None else None
        q_grp = clean_str(ra["queue_group"]) if ra is not None else None

        rec = {
            "id": lid,
            "s1a": clean_num(r1["seq_fire_rate_s1a"], 5),
            "s8": clean_num(r1["seq_fire_rate_s8"], 5),
            "bg": clean_num(r1["seq_fire_rate_bg"], 5),
            "tok_bg": clean_num(r1["tok_fire_rate_bg"], 6),
            "or_s1a": clean_num(r1["s1a_vs_bg_or"], 2),
            "or_s8": clean_num(r1["s8_vs_bg_or"], 2),
            "scope": clean_str(r1["spatial_scope"]) or "local_1aa",
            "aa": clean_str(r1["dominant_peak_aa"]),
            "triv": bool(clean_bool(r1["is_trivial_aa_or_pos"]) or False),
            "off_ser": clean_num(r1["s1a_median_offset_ser195"], 1),
            "iqr_ser": clean_num(r1["s1a_iqr_offset_ser195"], 1),
            "off_his": clean_num(r1["s1a_median_offset_his57"], 1),
            "xcos": clean_num(r1["min_cross_seed_cos"], 4),
            "univ": bool(clean_bool(r1["is_seed_universal"]) or False),
            "clade": bool(clean_bool(r1["is_clade_confounded"]) or False),
            "concept": ms_concept,
            "scale": ms_scale,
            "f1": ms_f1,
            "f1_z0": ms_f1_z0,
            "qfrac": ms_qfrac,
            "q": ms_q,
            "m3b_f1": m3b_f1,
            "m3b_ok": m3b_conf,
            "repro3": repro_3s,
            "vstatus": v_status,
            "m4": m4_tier,
            "llm": llm_label,
            "llm_r": llm_r,
            "llm_auc": llm_auc,
            "llm_f1": llm_f1,
            "qgrp": q_grp,
            "has_ex": has_ex,
            "srank": clean_int(rm["steering_rank"]) if rm is not None else None,
        }
        atlas_compact.append(rec)

        # Store full rich record for every annotated/verified/exemplar/Tier1-2 latent (~9,400)
        if has_ann or has_ex or m4_tier != "Tier3_observational":
            features_rich[str(lid)] = {
                "latent_id": lid,
                "n_firing_seqs": clean_int(r1["n_firing_seqs"]),
                "tok_fire_rate_s1a": clean_num(r1["tok_fire_rate_s1a"], 6),
                "tok_fire_rate_s8": clean_num(r1["tok_fire_rate_s8"], 6),
                "tok_fire_rate_bg": clean_num(r1["tok_fire_rate_bg"], 6),
                "s1a_vs_bg_nat_cw_f1": clean_num(r1["s1a_vs_bg_nat_cw_f1"], 4),
                "s8_vs_bg_nat_cw_f1": clean_num(r1["s8_vs_bg_nat_cw_f1"], 4),
                "median_active_tok_per_firing_seq": clean_num(r1["median_active_tok_per_firing_seq"], 2),
                "peak_to_mean_ratio": clean_num(r1["peak_to_mean_ratio"], 3),
                "dominant_aa_cw_precision": clean_num(r1["dominant_aa_cw_precision"], 4),
                "dominant_aa_cw_recall": clean_num(r1["dominant_aa_cw_recall"], 4),
                "dominant_aa_cw_f1": clean_num(r1["dominant_aa_cw_f1"], 4),
                "terminal_0_2_frac": clean_num(r1["terminal_0_2_frac"], 4),
                "norm_pos_entropy": clean_num(r1["norm_pos_entropy"], 4),
                "s1a_iqr_offset_his57": clean_num(r1["s1a_iqr_offset_his57"], 1),
                "max_cos_s42": clean_num(r1["max_cos_s42"], 4),
                "partner_s42": clean_int(r1["partner_s42"]),
                "max_cos_s256": clean_num(r1["max_cos_s256"], 4),
                "partner_s256": clean_int(r1["partner_s256"]),
                "top_residue_concept": clean_str(r1["top_residue_concept"]),
                "top_residue_cw_f1": clean_num(r1["top_residue_cw_f1"], 4),
                "top_residue_q_value": clean_num(r1["top_residue_q_value"]),
                "top_clade_concept": clean_str(r1["top_clade_concept"]),
                "top_clade_cw_f1": clean_num(r1["top_clade_cw_f1"], 4),
                "ms_n_supported_concepts": clean_int(pick("ms_n_supported_concepts")),
                "ms_concept_entropy": clean_num(pick("ms_concept_entropy"), 4),
                "m3b_heldout_q_value": clean_num(pick("m3b_heldout_q_value")),
                "biochemical_mechanism": clean_str(ra["biochemical_mechanism"]) if ra is not None else None,
                "contrastive_distinction": clean_str(ra["contrastive_distinction"]) if ra is not None else None,
                "scope_prediction": clean_str(ra["scope_prediction"]) if ra is not None else None,
                "motif_or_rule": clean_str(ra["motif_or_rule"]) if ra is not None else None,
                "confidence": clean_str(ra["confidence"]) if ra is not None else None,
                "llm_val_n_windows": clean_int(ra["llm_val_n_windows"]) if ra is not None else None,
                "llm_val_spearman_rho": clean_num(ra["llm_val_spearman_rho"], 4) if ra is not None else None,
                "composite_steering_priority": clean_num(rm["composite_steering_priority"], 4) if rm is not None else None,
            }

    # Also build quick cross-seed partner map for ALL 32,768 latents (compact array of [p42, c42, p256, c256])
    partners_32k = [
        [
            int(df_s1.loc[lid, "partner_s42"]),
            clean_num(df_s1.loc[lid, "max_cos_s42"], 4),
            int(df_s1.loc[lid, "partner_s256"]),
            clean_num(df_s1.loc[lid, "max_cos_s256"], 4),
            clean_int(df_s1.loc[lid, "n_firing_seqs"]),
            clean_num(df_s1.loc[lid, "median_active_tok_per_firing_seq"], 2),
            clean_str(df_s1.loc[lid, "top_residue_concept"]),
            clean_num(df_s1.loc[lid, "top_residue_cw_f1"], 4),
        ]
        for lid in range(32768)
    ]

    (OUT_DIR / "atlas_compact.json").write_text(json.dumps(atlas_compact, separators=(",", ":")))
    (OUT_DIR / "features_rich.json").write_text(json.dumps(features_rich, separators=(",", ":")))
    (OUT_DIR / "partners_32k.json").write_text(json.dumps(partners_32k, separators=(",", ":")))
    print(f"Wrote atlas_compact.json ({len(atlas_compact)} features) & features_rich.json ({len(features_rich)} rich records)", flush=True)

    # 2. Parse Exemplar Windows & Build Protein Explorer Index (2,535 authorized non-reserved proteins!)
    exemplars_parsed: dict[str, Any] = {}
    protein_hits: dict[str, dict[str, Any]] = {}

    for lid_str in sorted(disc_win_raw.keys(), key=int):
        lid = int(lid_str)
        rec_a = atlas_compact[lid]
        d_raw = disc_win_raw[lid_str]
        h_raw = ho_win_raw.get(lid_str, {"positives": [], "negatives": []})

        def _proc_items(items: list[dict[str, Any]], split_name: str, is_pos: bool) -> list[dict[str, Any]]:
            out_items = []
            for it in items:
                parsed_w = parse_highlighted_window(it.get("window_highlighted", ""))
                acc = str(it["accession"])
                row_item = {
                    "accession": acc,
                    "role": it.get("role", "bg"),
                    "cluster_id": it.get("cluster_id"),
                    "peak_pos_1idx": it.get("peak_pos_1idx") or it.get("center_pos_1idx"),
                    "seq_len": it.get("seq_len"),
                    "peak_aa": it.get("peak_aa") or it.get("center_aa"),
                    "peak_act": clean_num(it.get("peak_act"), 3),
                    "n_active_tok": it.get("n_active_tok", 0),
                    "context": it.get("context", ""),
                    "window_plain": it.get("window_plain", ""),
                    "window": parsed_w,
                }
                out_items.append(row_item)
                if is_pos and (row_item["peak_act"] or 0.0) > 0.0:
                    ph = protein_hits.setdefault(acc, {
                        "accession": acc,
                        "role": row_item["role"],
                        "split": split_name,
                        "cluster_id": row_item["cluster_id"],
                        "seq_len": row_item["seq_len"],
                        "context": row_item["context"],
                        "activations": {},
                    })
                    # Record this latent's peak activation & residue window on this protein
                    prev = ph["activations"].get(lid)
                    if prev is None or (row_item["peak_act"] or 0.0) > (prev["peak_act"] or 0.0):
                        ph["activations"][lid] = {
                            "latent_id": lid,
                            "label": rec_a["llm"] or rec_a["concept"] or f"Latent {lid}",
                            "vstatus": rec_a["vstatus"],
                            "scope": rec_a["scope"],
                            "peak_pos_1idx": row_item["peak_pos_1idx"],
                            "peak_aa": row_item["peak_aa"],
                            "peak_act": row_item["peak_act"],
                            "n_active_tok": row_item["n_active_tok"],
                            "window": parsed_w,
                        }
            return out_items

        exemplars_parsed[lid_str] = {
            "latent_id": lid,
            "discovery": {
                "positives": _proc_items(d_raw.get("positives", []), "discovery", True),
                "negatives": _proc_items(d_raw.get("negatives", []), "discovery", False),
            },
            "heldout_m3b": {
                "positives": _proc_items(h_raw.get("positives", []), "m3b_heldout", True),
                "negatives": _proc_items(h_raw.get("negatives", []), "m3b_heldout", False),
            },
        }

    (OUT_DIR / "exemplars_by_latent.json").write_text(json.dumps(exemplars_parsed, separators=(",", ":")))

    # Enrich the 2,535 exemplar proteins with sequences & UniProt annotations from authorized non-reserved files!
    seq_lookup: dict[str, dict[str, Any]] = {}
    for rel_c in [
        "results/20261224/independent_confirmation/prospective_cohorts/prospective_s1a.csv",
        "results/20261224/independent_confirmation/prospective_cohorts/prospective_s8.csv",
        "results/20261224/independent_confirmation/prospective_cohorts/prospective_bg_matched.csv",
        "data/processed/s1a70/s1a70_val.csv",
        "results/20261222/trial_140_incremental_value/hard_negative_s8_cohort.csv",
    ]:
        pc = REPO_ROOT / rel_c
        if not pc.exists():
            continue
        reg(rel_c, "Authorized non-reserved protein sequence lookup", "N/A", "N/A", "Discovery or M3B Held-Out", "accession, sequence, entry_name, organism, reviewed")
        cdf = pd.read_csv(pc)
        for row in cdf.to_dict(orient="records"):
            acc = str(row.get("accession", "")).strip()
            if acc in protein_hits and acc not in seq_lookup:
                seq_lookup[acc] = {
                    "sequence": clean_str(row.get("sequence")),
                    "entry_name": clean_str(row.get("entry_name")),
                    "organism": clean_str(row.get("organism")),
                    "reviewed": clean_bool(row.get("reviewed")),
                }

    # Also read cached UniProt ft_* tables for exact annotations (Active site, Disulfide, Domain, EC)
    ft_lookup: dict[str, dict[str, Any]] = {}
    for rel_ft in [
        "results/20261224/protease_feature_atlas/uniprot_discovery_ft_annotations.tsv",
        "results/20261224/protease_feature_atlas/uniprot_m3b_660_multiscale.tsv",
    ]:
        pft = REPO_ROOT / rel_ft
        if not pft.exists():
            continue
        reg(rel_ft, "Cached UniProtKB Release 2026_04 ft_* annotations", "N/A", "N/A", "Discovery / M3B", "Active site, Disulfide bond, Signal peptide, Transmembrane, Domain [FT], EC number")
        fdf = pd.read_csv(pft, sep="\t")
        for row in fdf.to_dict(orient="records"):
            acc = str(row.get("Entry", "")).strip()
            if acc in protein_hits and acc not in ft_lookup:
                ft_lookup[acc] = row

    def _extract_ft_tracks(rec: dict[str, Any], seq_len: int) -> list[dict[str, Any]]:
        tracks = []
        for col, kind in [
            ("Active site", "active_site"),
            ("Binding site", "binding_site"),
            ("Disulfide bond", "disulfide"),
            ("Signal peptide", "signal"),
            ("Transmembrane", "transmembrane"),
        ]:
            raw = clean_str(rec.get(col))
            if not raw:
                continue
            for m in _SPAN_RE.finditer(raw):
                a = max(1, min(seq_len, int(m.group(1))))
                b = max(a, min(seq_len, int(m.group(2)) if m.group(2) else a))
                tracks.append({"kind": kind, "start": a, "end": b, "label": col})
        dom_s = clean_str(rec.get("Domain [FT]"))
        if dom_s:
            for m in _DOMAIN_RE.finditer(dom_s):
                a = max(1, min(seq_len, int(m.group(1))))
                b = max(a, min(seq_len, int(m.group(2)) if m.group(2) else a))
                nm = _NOTE_RE.search(m.group(3))
                tracks.append({"kind": "domain", "start": a, "end": b, "label": nm.group(1) if nm else "Domain"})
        return tracks

    proteins_index: list[dict[str, Any]] = []
    proteins_detail: dict[str, dict[str, Any]] = {}
    for acc, ph in sorted(protein_hits.items(), key=lambda kv: (-len(kv[1]["activations"]), kv[0])):
        sinfo = seq_lookup.get(acc, {})
        finfo = ft_lookup.get(acc, {})
        seq_str = sinfo.get("sequence")
        slen = len(seq_str) if seq_str else (ph["seq_len"] or 0)
        acts_sorted = sorted(ph["activations"].values(), key=lambda x: -(x["peak_act"] or 0.0))
        org = clean_str(finfo.get("Organism")) or sinfo.get("organism")
        ec = clean_str(finfo.get("EC number"))
        rev = clean_bool(finfo.get("Reviewed")) if "Reviewed" in finfo else sinfo.get("reviewed")
        if rev is None and isinstance(finfo.get("Reviewed"), str):
            rev = finfo["Reviewed"].strip().lower() == "reviewed"
        ft_tracks = _extract_ft_tracks(finfo, slen) if finfo and slen > 0 else []
        dom_names = sorted({t["label"] for t in ft_tracks if t["kind"] == "domain"})

        proteins_index.append({
            "accession": acc,
            "entry_name": sinfo.get("entry_name"),
            "organism": org,
            "role": ph["role"],
            "split": ph["split"],
            "reviewed": bool(rev) if rev is not None else None,
            "seq_len": slen,
            "ec_number": ec,
            "domains": dom_names[:3],
            "n_active_latents": len(acts_sorted),
            "top_latent_id": acts_sorted[0]["latent_id"] if acts_sorted else None,
            "top_latent_label": acts_sorted[0]["label"] if acts_sorted else None,
            "max_activation": acts_sorted[0]["peak_act"] if acts_sorted else None,
            "has_sequence": bool(seq_str),
        })
        proteins_detail[acc] = {
            "accession": acc,
            "entry_name": sinfo.get("entry_name"),
            "organism": org,
            "lineage": clean_str(finfo.get("Taxonomic lineage")),
            "role": ph["role"],
            "split": ph["split"],
            "reviewed": bool(rev) if rev is not None else None,
            "seq_len": slen,
            "ec_number": ec,
            "sequence": seq_str,
            "alphafold_pdb_url": f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.pdb",
            "annotations": ft_tracks,
            "activations": acts_sorted,
        }

    (OUT_DIR / "proteins_index.json").write_text(json.dumps(proteins_index, separators=(",", ":")))
    (OUT_DIR / "proteins_detail.json").write_text(json.dumps(proteins_detail, separators=(",", ":")))
    print(f"Wrote proteins_index.json ({len(proteins_index)} proteins; {sum(1 for p in proteins_index if p['has_sequence'])} with full sequences)", flush=True)

    # Pick a canonical reviewed S1A protease with real recorded catalytic/pocket activations for Overview Hero!
    hero_candidates = [
        p for p in proteins_index
        if p["role"] == "s1a" and p["has_sequence"] and p["reviewed"] and p["n_active_latents"] >= 3
    ]
    hero_acc = hero_candidates[0]["accession"] if hero_candidates else proteins_index[0]["accession"]
    hero_protein = proteins_detail[hero_acc]
    print(f"Selected Hero 3D protein: {hero_acc} (role={hero_protein['role']}, len={hero_protein['seq_len']}, n_latents={len(hero_protein['activations'])}, org={hero_protein['organism']})", flush=True)

    # 3. Model Fidelity Bundle (/fidelity)
    p_rep_final = reg("results/summaries/independent_replication/final_seed_metrics.csv", "Benign 3-Seed Independent Replication (Trials 140/40/150)", "Trial 140 / Trial 40 / Trial 150", "42, 43, 44", "Internal benign validation (256 proteins)", "NLL, KL, Top-1, EV, NMSE, L0, utilization")
    p_rep_ckpt = reg("results/summaries/independent_replication/seed_checkpoint_metrics.csv", "Benign Convergence Trajectories (33M-268M tokens)", "Trial 140 / Trial 40", "42, 43, 44", "Internal benign validation (256 proteins)", "Per-milestone NLL, KL, Top-1, EV, utilization")
    p_div = reg("results/summaries/behavioral_error_and_diversity/exp3_dictionary_diversity_trajectories.csv", "Dictionary Utilization vs Inverse-Simpson Effective Diversity", "Trial 140 / Trial 40", "42, 43, 44", "Benign training & validation", "raw_utilization, mass_effective_size_inv_simpson, mass_top1pct_share")
    p_err = reg("results/summaries/behavioral_error_and_diversity/exp1_behavioral_error_distribution.csv", "Behavioral Error Distribution & Tail Skew", "Trial 140 / Trial 40 / Trial 150", "42, 43, 44", "Internal benign validation (256 proteins)", "mean, median, q90, q95, max, frac_improved_lt0")
    p_tail = reg("results/summaries/behavioral_error_and_diversity/exp1_cumulative_positive_contribution.csv", "Cumulative Positive Degradation Concentration", "Trial 140 / Trial 40", "42, 43, 44", "Internal benign validation (256 proteins)", "top_fraction, cumulative_positive_share")
    p_s2_fid = reg("results/summaries/path_b_id_protease_sae/stage2_behavioral_fidelity_comparison.csv", "Path B Stage 2 Residue-Only ID SAE Fidelity & Special-Token Fragility", "id_mixed_s1a70_l6_32k_k32 vs Trial 140", "42", "benign_val_256 & s1a_val_256 (s1a70_test)", "residue_only [2:-2] vs full_seq [0..L+3] ΔNLL, KL, Top-1, EV")
    p_m2a_fid = reg("results/summaries/path_b_production_retraining/screen_fidelity_comparison.csv", "Milestone 2A 5% vs 10% S1A Full-Sequence AuxK Screen", "m2a_s1a05/s1a10 vs Trial 140 / Stage 2 ID", "42", "benign_val_256 & s1a_val_256", "full_seq vs residue_only ΔNLL, KL, Top-1, utilization")
    p_m2a_traj = reg("results/summaries/path_b_production_retraining/screen_training_trajectory.csv", "Milestone 2A Training Trajectories (0-268.4M tokens)", "m2a_s1a05 / m2a_s1a10", "42", "Mixed 90/10 & 95/5 training + test subsample", "EV, NMSE, L0, utilization, dead latents, AuxK loss")
    p_m2b_fid = reg("results/summaries/path_b_production_retraining/m2b_3seed_fidelity_summary.csv", "Milestone 2B 3-Seed Full-Sequence AuxK Replication", "m2a_s1a10_fullseq_auxk", "42, 137, 256", "benign_val_256 & s1a_val_256 (s1a70_test)", "Paired benign & S1A ΔNLL, KL, Top-1, EV, utilization, 95% CIs")
    p_gw_fid = reg("results/summaries/independent_confirmation/gate_w_behavioral_confirmation.csv", "Milestone 3A One-Shot Gate W Independent Behavioral Confirmation", "m2a_s1a10_fullseq_auxk (42/137/256) vs Trial 140", "42, 137, 256", "Untouched 368 reserved clusters (368 reps & 726 seqs) — summary only", "CW/SW Rel ΔNLL, KL, Top-1, EV, paired ID-OOD 95% cluster-bootstrap CIs, identity invariant")

    # Downsample exp1_cumulative_positive_contribution to seed 42 rel_delta_nll for clean plotting
    tail_rows = []
    if p_tail is not None:
        tdf = pd.read_csv(p_tail)
        tdf = tdf[(tdf["seed"] == 42) & (tdf["metric"] == "relative_delta_nll_pct")]
        # Sample ~40 points per trial evenly
        for tr, sub in tdf.groupby("trial"):
            idx = np.linspace(0, len(sub) - 1, min(40, len(sub)), dtype=int)
            tail_rows.extend(df_to_clean_records(sub.iloc[idx], 5))

    fidelity_bundle = {
        "gate_q_targets": {
            "rel_delta_nll_pct_max": 5.0,
            "kl_max": 0.05,
            "top1_min": 0.85,
            "l0_target": 32,
        },
        "benign_replication_final": df_to_clean_records(pd.read_csv(p_rep_final), 5) if p_rep_final else [],
        "benign_replication_trajectory": df_to_clean_records(pd.read_csv(p_rep_ckpt), 5) if p_rep_ckpt else [],
        "diversity_trajectories": df_to_clean_records(pd.read_csv(p_div), 5) if p_div else [],
        "error_distribution": df_to_clean_records(pd.read_csv(p_err), 5) if p_err else [],
        "tail_concentration_seed42": tail_rows,
        "stage2_id_fidelity": df_to_clean_records(pd.read_csv(p_s2_fid), 5) if p_s2_fid else [],
        "m2a_screen_fidelity": df_to_clean_records(pd.read_csv(p_m2a_fid), 5) if p_m2a_fid else [],
        "m2a_training_trajectory": df_to_clean_records(pd.read_csv(p_m2a_traj), 5) if p_m2a_traj else [],
        "m2b_3seed_fidelity": df_to_clean_records(pd.read_csv(p_m2b_fid), 5) if p_m2b_fid else [],
        "gate_w_confirmation": df_to_clean_records(pd.read_csv(p_gw_fid), 5) if p_gw_fid else [],
    }
    (OUT_DIR / "fidelity_bundle.json").write_text(json.dumps(fidelity_bundle, separators=(",", ":")))

    # 4. Biological Validation Bundle (/validation)
    p_s1_ctrl = reg("results/summaries/protease_feature_atlas/stage1_learned_vs_random_concept_count.csv", "Stage 1 Learned vs Random Concept Discovery", "m2a_s1a10_seed137 vs Random 32K vs Trial 140", "137 / 1001 / 42", "Discovery (8,022 seqs)", "36 concepts CW-F1, CW-AUPRC, BH q-value")
    p_1b_disc = reg("results/summaries/protease_feature_atlas/stage1b_multiscale_concept_discovery.csv", "Stage 1B Multi-Scale Discovery & M3B Held-Out Validation", "m2a_s1a10 (42/137/256) vs Random 32K vs Trial 140", "42, 137, 256, 1001", "Discovery (8,022) -> M3B Held-Out (660)", "178 concepts across residue/motif/domain/global; discovery vs M3B CW-F1 & q")
    p_1b_repro = reg("results/summaries/protease_feature_atlas/stage1b_3seed_functional_reproducibility.csv", "Stage 1B 3-Seed Functional Reproducibility", "m2a_s1a10_fullseq_auxk", "42, 137, 256", "Discovery + M3B Held-Out", "n_seeds_recovered_any_latent, partner_3seed_functional_match")
    p_m2b_xseed = reg("results/summaries/path_b_production_retraining/m2b_cross_seed_correspondence.csv", "Milestone 2B Cross-Seed Mechanistic Correspondence", "m2a_s1a10_fullseq_auxk", "42, 137, 256", "s1a70_val eligible S1A", "decoder_cosine, act_clu_spearman_rho, peak_exact_match_rate, null_cos_p99")
    p_m3b_bio = reg("results/summaries/independent_confirmation/prospective_bio_confirmation.csv", "Milestone 3B Prospective 0%-Overlap Biological Confirmation", "m2a_s1a10 (42/137/256) vs Trial 140 vs 5-seed Random", "42, 137, 256", "M3B Reviewed Swiss-Prot (660) + Segregated UniProtKB EC (400)", "Frozen 1-AA His/Ser CW-AUPRC, k=8 Tryp/Chym CW-AUROC, <1% BG natural F1")
    p_ml_probe = reg("results/summaries/path_b_id_protease_sae/multilayer_probe_scan.csv", "Path B Stage 1 Multi-Layer ProGen-3 Probe Scan (L0-L10)", "ProGen-3 112M native layers L0-L10", "42", "Discovery S1A/S8/BG", "Linear probe vs single neuron CW-AUROC & CW-AUPRC by layer")
    p_shuf_s2 = reg("results/20261224/protease_feature_atlas/stage2_shuffled_null_checkpoint.jsonl", "Stage 2 Shuffled-Description Negative Control (local)", "gemini-4-neon", "137", "80 mismatched description-window pairs on M3B", "pearson_r, spearman_rho, binary_f1, auroc")

    shuf_s2_rows = []
    if p_shuf_s2 is not None:
        for ln in p_shuf_s2.read_text().splitlines():
            if ln.strip():
                shuf_s2_rows.append(json.loads(ln))

    # Extract matched Stage 2 simulation distributions directly from atlas_compact
    s2_sim_points = [
        {
            "id": r["id"],
            "qgrp": r["qgrp"],
            "llm": r["llm"],
            "r": r["llm_r"],
            "auc": r["llm_auc"],
            "f1": r["llm_f1"],
            "vstatus": r["vstatus"],
        }
        for r in atlas_compact
        if r["llm"] is not None and r["llm_r"] is not None
    ]

    audit_1b_obj = json.loads(p_1b_audit.read_text()) if p_1b_audit else {}
    man_s2_obj = json.loads(p_s2_man.read_text()) if p_s2_man else {}
    audit_s1_obj = json.loads(p_s1_audit.read_text()) if p_s1_audit else {}

    validation_bundle = {
        "stage1_concept_comparison": df_to_clean_records(pd.read_csv(p_s1_ctrl), 5) if p_s1_ctrl else [],
        "stage1b_multiscale": df_to_clean_records(pd.read_csv(p_1b_disc), 5) if p_1b_disc else [],
        "stage1b_reproducibility": df_to_clean_records(pd.read_csv(p_1b_repro), 5) if p_1b_repro else [],
        "stage1b_model_summaries": audit_1b_obj.get("model_summaries", {}),
        "stage1b_coverage_audit": audit_1b_obj.get("coverage_and_3seed_audit", {}),
        "m2b_cross_seed": df_to_clean_records(pd.read_csv(p_m2b_xseed), 5) if p_m2b_xseed else [],
        "m3b_prospective_bio": df_to_clean_records(pd.read_csv(p_m3b_bio), 5) if p_m3b_bio else [],
        "multilayer_probe_scan": df_to_clean_records(pd.read_csv(p_ml_probe), 5) if p_ml_probe else [],
        "stage2_simulation_summary": man_s2_obj.get("heldout_m3b_simulation_verification", {}),
        "stage2_api_spend": man_s2_obj.get("api_spend", {}),
        "stage2_resolved_model": man_s2_obj.get("resolved_gemini_model", {}),
        "stage2_matched_points": s2_sim_points,
        "stage2_shuffled_null_points": shuf_s2_rows,
        "stage2_final_atlas_summary": man_s2_obj.get("final_atlas_summary", {}),
    }
    (OUT_DIR / "validation_bundle.json").write_text(json.dumps(validation_bundle, separators=(",", ":")))

    # 5. Overview Summary & Reconciled Metrics + Audit Notes
    v_counts: dict[str, int] = {}
    m4_counts: dict[str, int] = {}
    scope_counts: dict[str, int] = {}
    for r in atlas_compact:
        vs = r["vstatus"] or "unannotated"
        v_counts[vs] = v_counts.get(vs, 0) + 1
        m4 = r["m4"] or "Tier3_observational"
        m4_counts[m4] = m4_counts.get(m4, 0) + 1
        sc = r["scope"] or "local_1aa"
        scope_counts[sc] = scope_counts.get(sc, 0) + 1

    n_verified = (
        v_counts.get("statistically_verified", 0)
        + v_counts.get("llm_verified_heldout", 0)
        + v_counts.get("statistically_and_llm_verified", 0)
    )

    # Curated discovery gallery (diverse, verified S1A, S8, and BG highlights with real numbers!)
    curated_ids = [14459, 23839, 4021, 23728, 6413, 24707, 6761, 26019, 20723, 25566, 20560, 16332]
    curated_gallery = []
    for clid in curated_ids:
        rc = atlas_compact[clid]
        rr = features_rich.get(str(clid), {})
        curated_gallery.append({
            **rc,
            "biochemical_mechanism": rr.get("biochemical_mechanism"),
            "motif_or_rule": rr.get("motif_or_rule"),
            "top_residue_concept": rr.get("top_residue_concept"),
            "top_residue_cw_f1": rr.get("top_residue_cw_f1"),
        })

    # Reconciled discrepancies & transparency notes
    discrepancies = [
        {
            "id": "schema_llm_f1_col",
            "severity": "info",
            "summary": "Column name in seed137_protease_and_bg_atlas_annotated.csv is `llm_val_binary_f1` (mapped cleanly to `llm_f1` in dashboard).",
        },
        {
            "id": "tier1_menu_domain_share",
            "severity": "scientific_note",
            "summary": "Of 447 entries in milestone4_tier1_steering_menu.csv, 403 carry family-level InterPro/Domain top labels (e.g. IPR001254 / IPR015500) while 44 carry specific residue/motif top labels; key residue landmarks Asp189 z[4021] (Tier 3), Asp102 z[23728] (Tier 2), and Oxyanion Asp194 z[31870] (Tier 2) sit outside Tier 1 solely due to the strict tok_fire_rate_bg < 0.001 cutoff.",
        },
        {
            "id": "stage2_k8_circuit_unannotated",
            "severity": "scientific_note",
            "summary": "The 8 latents of the prospectively confirmed seed 137 k=8 Trypsin/Chymotrypsin circuit ([6045, 13078, 3653, 16928, 29608, 17315, 9406, 21821]) matched family-level InterPro concepts in Stage 1B and therefore were not included in Stage 2's unexplained-protease Gemini Neon queue.",
        },
        {
            "id": "val213_m3b_offset_shift",
            "severity": "scientific_note",
            "summary": "On longer reviewed Swiss-Prot S1A enzymes (396 AA mean) in Milestone 3B, Val213 z[6413] and PGVY z[24707] shift median Ser195 offsets from +14/+31 to +15/+35 due to loop insertions, lowering rigid integer-offset F1 (0.759 -> 0.047) while preserving S1A firing selectivity.",
        },
    ]

    overview_summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_model": {
            "family": "m2a_s1a10_fullseq_auxk",
            "backbone": "ProGen-3 112M",
            "layer_index": 6,
            "input_dim": 384,
            "dictionary_width": 32768,
            "top_k": 32,
            "training_tokens": 268435456,
            "training_mixture": "90% benign CLM / 10% S1A (full-sequence [0..L+3] with AuxK)",
            "replication_seeds": [42, 137, 256],
            "primary_atlas_seed": 137,
        },
        "kpis": {
            "dictionary_size": 32768,
            "verified_features": n_verified,
            "verified_coverage_pct": round(100.0 * n_verified / 32768.0, 2),
            "verification_status_counts": v_counts,
            "milestone4_tier_counts": m4_counts,
            "spatial_scope_counts": scope_counts,
            "concepts_evaluated_total": 178,
            "concepts_nonclade_tested": 172,
            "concepts_recovered_seed137": audit_1b_obj.get("model_summaries", {}).get("m2a_s1a10_seed137", {}).get("unique_nonclade_recovered_disc", 126),
            "concepts_recovered_random32k": audit_1b_obj.get("model_summaries", {}).get("random_32k_s1a10_norm_seed1001", {}).get("unique_nonclade_recovered_disc", 100),
            "concepts_reproduced_3seeds": audit_1b_obj.get("coverage_and_3seed_audit", {}).get("repro_3seed_concepts_any_latent", 119),
            "concepts_exact_partner_3seeds": audit_1b_obj.get("coverage_and_3seed_audit", {}).get("repro_3seed_concepts_partner_match", 75),
            "seed_universal_count": int(sum(1 for r in atlas_compact if r["univ"])),
            "llm_evaluated_count": man_s2_obj.get("total_annotated_latents", 431),
            "llm_verified_count": man_s2_obj.get("heldout_m3b_simulation_verification", {}).get("all_evaluated", {}).get("n_llm_verified_heldout", 251),
            "llm_matched_mean_r": man_s2_obj.get("heldout_m3b_simulation_verification", {}).get("all_evaluated", {}).get("mean_pearson_r", 0.4955),
            "llm_shuffled_mean_r": man_s2_obj.get("heldout_m3b_simulation_verification", {}).get("shuffled_description_negative_control", {}).get("mean_pearson_r", -0.0033),
            "heldout_utilization_pct": 100.0,
            "gate_w_cw_delta_nll_pct_3seed_mean": 5.954,
            "gate_w_cw_delta_nll_pct_3seed_sd": 0.187,
            "gate_w_trial140_cw_delta_nll_pct": 6.293,
            "m3b_his57_cw_auprc_3seed_mean": 0.989,
            "m3b_ser195_cw_auprc_3seed_mean": 0.816,
            "m3b_tryp_chym_k8_cw_auroc_3seed_mean": 0.741,
            "proteins_indexed": len(proteins_index),
        },
        "gates": [
            {
                "gate": "Gate V",
                "name": "3-Seed Replication & Integrity",
                "status": "PASS",
                "summary": "Seeds 42, 137, 256 independently trained through 268.4M tokens with bit-identical normalization, 0 clipped steps, and 100.0% held-out utilization.",
            },
            {
                "gate": "Gate W",
                "name": "Independent Behavioral Confirmation",
                "status": "PASS",
                "summary": "One-shot confirmation on 368 untouched reserved clusters (726 seqs): 5.954% ± 0.187 pp CW ΔNLL vs Trial 140 6.293% (3/3 non-inferior, 2/3 strict CI superior, 0.008 pp special-token drift).",
            },
            {
                "gate": "Gate AA",
                "name": "Prospective 0%-Overlap Bio Validation",
                "status": "PASS",
                "summary": "Frozen latents confirm 0.989 His57 / 0.816 Ser195 CW-AUPRC, 0.930 <1% BG F1, and 0.741 k=8 Tryp/Chym CW-AUROC on 0% 70%-ID overlap Swiss-Prot & EC panels.",
            },
            {
                "gate": "Gate Q",
                "name": "Strict Absolute Production Targets",
                "status": "BLOCKED",
                "summary": "Original absolute benign targets (<5% ΔNLL, ≤0.05 KL, ≥85% Top-1) remain unmet (5.95% reserved / 5.44% internal benign ΔNLL, KL 0.139 / 0.133, Top-1 76.3% / 77.1%).",
            },
            {
                "gate": "Gate F",
                "name": "Causal Steering & Functional Generation",
                "status": "NOT RUN",
                "summary": "No causal ablation, additive inference-time steering, or de novo protein generation has been executed yet. Observational & prospective atlas only.",
            },
        ],
        "hero_protein": {
            "accession": hero_acc,
            "entry_name": hero_protein["entry_name"],
            "organism": hero_protein["organism"],
            "role": hero_protein["role"],
            "split": hero_protein["split"],
            "seq_len": hero_protein["seq_len"],
            "alphafold_pdb_url": hero_protein["alphafold_pdb_url"],
            "activations": hero_protein["activations"][:8],
            "annotations": hero_protein["annotations"][:12],
        },
        "curated_gallery": curated_gallery,
        "timeline": [
            {"date": "Dec 9–11, 2026", "title": "Architecture Screening & 268M Benign Convergence", "status": "COMPLETE", "detail": "300 Optuna trials; 5 finalists through 268.4M benign tokens. Trial 140 (32K, TopK=32) emerged as benign reference (5.62% ΔNLL)."},
            {"date": "Dec 13–22, 2026", "title": "3-Seed Benign Replication & OOD Interpretability Audit", "status": "COMPLETE", "detail": "6-seed replication exposed tail error concentration (top 10% proteins = 52% of degradation), declining effective diversity, and OOD Trial 140 losing to Random 32K on 1-AA catalytic localization."},
            {"date": "Dec 23, 2026", "title": "11-Layer Probing & First In-Distribution Layer 6 SAE", "status": "COMPLETE", "detail": "Probing showed S1-pocket linear separability peaks at L4–L6. First ID SAE eliminated S1A KL (0.38 → 0.023) and unlocked 0.954 His / 0.872 Ser 1-AA latents, but regressed benign fidelity."},
            {"date": "Dec 24, 2026 (AM)", "title": "Full-Sequence AuxK Retraining & 3-Seed Replication", "status": "COMPLETE", "detail": "90% benign / 10% S1A full-sequence [0..L+3] AuxK (m2a_s1a10_fullseq_auxk, seeds 42/137/256) beat Trial 140 on benign (5.44%), preserved S1A (-0.32% ΔNLL), and hit 100.0% utilization."},
            {"date": "Dec 24, 2026 (Mid)", "title": "One-Shot Gate W & Prospective 0%-Overlap Bio Confirmation", "status": "COMPLETE", "detail": "Confirmed on 368 untouched reserved clusters (5.95% vs 6.29% Trial 140) and zero-overlap Swiss-Prot (0.989 His57, 0.816 Ser195, 0.741 k=8 Tryp/Chym)."},
            {"date": "Dec 24, 2026 (PM)", "title": "32K Multi-Scale Feature Atlas & Gemini Neon Verification", "status": "COMPLETE", "detail": "178-concept multi-scale ontology (29.75% BG / 89.7% S1A coverage) + 431 Gemini Neon blinded M3B verifications (r=0.496 vs -0.003 null, p=1.54e-18) -> 9,175 verified features (28.0%)."},
            {"date": "Next Gate", "title": "Milestone 4: Localized Additive Causal Interventions (Gate F)", "status": "NOT RUN", "detail": "Planned causal dose-response steering on curated Tier-1 catalytic & S1-pocket latents with matched random controls and zero-delta invariance."},
        ],
        "discrepancies": discrepancies,
        "unavailable_artifacts": [
            "Full 32,768 × 8,022 per-residue activation tensors remain local GPU memmaps and are not loaded into the browser; per-residue heatmaps are available for all 431 Stage 2 latents across 2,535 recorded non-reserved proteins.",
            "Per-protein raw sequences from the 368-protein reserved confirmation cohort (final_cohort.csv / 726 sequences) are intentionally excluded; only canonical aggregated Gate W summaries are displayed.",
            "3D AlphaFold DB structures load client-side from alphafold.ebi.ac.uk when online; when offline or unmapped, the interface cleanly displays the Ser195-anchored structural offset track.",
            "Causal intervention dose-response curves for m2a_s1a10_fullseq_auxk (Gate F) have not been executed yet and are intentionally not shown.",
        ],
    }
    (OUT_DIR / "overview_summary.json").write_text(json.dumps(overview_summary, indent=2))

    manifest = {
        "schema_version": "1.0.0",
        "generated_utc": overview_summary["generated_utc"],
        "primary_reference_model": overview_summary["primary_model"],
        "reserved_cohort_opened": False,
        "n_sources": len(manifest_sources),
        "sources": manifest_sources,
    }
    (OUT_DIR / "data_source_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"=== Data preparation COMPLETE: {len(manifest_sources)} sources logged to dashboard/.generated/data_source_manifest.json ===", flush=True)


if __name__ == "__main__":
    main()
