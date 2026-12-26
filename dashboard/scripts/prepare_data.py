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
        row_count: int | None = None,
    ) -> Path | None:
        p = REPO_ROOT / rel_path
        avail = p.exists()
        computed_rows = row_count
        if avail and computed_rows is None and p.suffix == ".csv":
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    computed_rows = max(0, sum(1 for _ in f) - 1)
            except OSError:
                computed_rows = None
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
            "row_count": computed_rows,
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

    # Pre-Milestone 4 Package (Tasks 1-6) canonical & local cached artifacts
    p_circ_ann = reg(
        "results/summaries/pre_milestone4/circuit_deep_dive_annotations.csv",
        "Pre-Milestone 4 Task 1 Circuit Deep-Dive (Gemini Neon)",
        "m2a_s1a10_fullseq_auxk (seed 137) + gemini-4-neon",
        "137",
        "16 Tryp/Chym & Basic/Hyd circuit + landmark latents on Discovery + M3B Held-Out",
        "llm_label, biochemical_mechanism, contrastive_distinction, M3B Pearson r, AUROC, binary F1, llm_verified_heldout",
        "Merged onto 32K atlas & rich index; latents with r>=0.40 & AUROC>=0.75 promoted to statistically_and_llm_verified",
    )
    p_circ_win = reg(
        "results/20261224/pre_milestone4/task1_circuit_windows.json",
        "Pre-Milestone 4 Task 1 Circuit Per-Residue Exemplar Windows (local)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "16 circuit/landmark latents across Discovery (8 pos / 5 neg) & M3B Held-Out (6 pos / 6 neg)",
        "Exact +/-10 AA per-residue activation windows [AA:act], peak positions, UniProt context",
        "Merged into per-feature exemplar index & protein explorer so circuit latents (incl. z[17315]) render interactive heatmaps & 3D overlays",
        row_count=16,
    )
    p_cpanel = reg(
        "results/summaries/pre_milestone4/milestone4_curated_causal_panel.json",
        "Pre-Milestone 4 Task 2 Preregistered 16-Latent Causal Panel",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "16 curated targets (incl. 3 rescued landmarks) + 2 excluded S8 confounders",
        "panel_rank, panel_role, category, matched_random_latent_id, orthogonal_control_seed, raw_direction_l2_norm",
        row_count=16,
    )
    p_3d_map = reg(
        "results/summaries/pre_milestone4/s1a_3d_structural_mapping.csv",
        "Pre-Milestone 4 Task 6 3D Structural Mapping (PDB 1S0Q & 4CHA)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "P00760 (1S0Q Bovine Trypsin) & P00766 (4CHA Bovine Chymotrypsin)",
        "Pairwise-aligned PDB residue, heavy-atom distances to Ser195 Og, Asp189 Cg / Ser189 Og, Asp194 Cg",
    )
    p_dms = reg(
        "results/summaries/pre_milestone4/insilico_dms_sensitivity.csv",
        "Pre-Milestone 4 Task 5 In-Silico DMS & Hedstrom/Craik Specificity Swap",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "P00760 & P00766 across 8 catalytic/pocket sites + N120 surface negative control + D189S/Loops 1&2 swap",
        "Per-latent Delta-z sensitivity across all 19 substitutions and k=8 Tryp/Chym logit shift",
    )
    p_logit = reg(
        "results/summaries/pre_milestone4/impulse_logit_lens_attribution.csv",
        "Pre-Milestone 4 Task 4 Causal-LM Impulse Logit-Lens (Layer 6 -> 11)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "P00760 & P00766 single-token +1s/+2s impulses vs matched orthogonal controls",
        "Exact next-token t+1..t+3 wt_dlogit, top-3 promoted AAs, KL_t+1, causal pre-t verification",
    )

    # Milestone 4 (Gate F) & Dec 25 Autoregressive Controllability Frontier
    p_gf_sc = reg(
        "results/summaries/milestone4_gate_f/gate_f_scorecard.json",
        "Milestone 4 (Gate F) Preregistered Pass/Fail Scorecard",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "n=34 S1A clusters, 17 S8 clusters, 16 BG clusters (zero overlap with reserved 368 cohort)",
        "C1 zero-delta invariants, C2 teacher-forced specificity, C3 +/-4s AR steering summary",
        row_count=3,
    )
    p_gf_fsc = reg(
        "results/summaries/milestone4_gate_f/gate_f_frontier_scorecard.json",
        "Milestone 4 (Gate F) Dec 25 Strict B=1 Autoregressive Frontier Scorecard",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 zero-overlap S1A + 4 S8 + 4 BG across -16s..+16s and 24/64/310 AA prefixes",
        "Strict directional C3 verdict, bipolar protective hits, dual-scale full-seq vs 35-AA suffix fluency boundaries",
        row_count=3,
    )
    p_gf_tf = reg(
        "results/summaries/milestone4_gate_f/gate_f_teacher_forced_dose_response.csv",
        "Milestone 4 (Gate F Part 1) Teacher-Forced Calibrated Dose-Response & Knockout",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "3 cohorts (34 S1A, 17 S8, 16 BG) x 16 targets x 3 conditions x 2 spatial modes x 8 doses",
        "mean_on_target_dlogit_mean3, mean_on_target_dnll_mean3, mean_kl_off_target, mean_kl_global",
    )
    p_gf_spec = reg(
        "results/summaries/milestone4_gate_f/gate_f_matched_kl_specificity.csv",
        "Milestone 4 (Gate F Part 1) Matched-KL Cluster-Bootstrap Specificity",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "n=34 S1A clusters (B=1,000 paired cluster bootstraps) vs matched random, orthogonal, S8 & BG",
        "target/random/orth signed dlogit, 95% CI vs random & orth, S1A/S8/BG KL selectivity",
    )
    p_gf_ar = reg(
        "results/summaries/milestone4_gate_f/gate_f_autoregressive_steering.csv",
        "Milestone 4 (Gate F Part 2) Autoregressive Prefix-Completion Steering (+/-4s)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 cluster-diverse S1A proteins x 16 samples/cond across Cutpoints 1 & 2",
        "GDSGG[PA], SWG, D189, S/G/M/A189 rates, degeneracy, unsteered fluency NLL",
    )
    # Milestone 5 — AlphaFold 3 Structural Geometry Benchmark (Gly193 z[22583])
    p_m5_seqs = reg(
        "results/summaries/milestone5_gly193_af3/milestone5_gly193_sequences.csv",
        "Milestone 5 Gly193 z[22583] Assembled Full-Length Sequences",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "4 backbones (P00760, P00766, O19045, P25155) x 5 conditions x 4 seeds + 4 WT refs (84 total)",
        "Full-length assembled sequences (prefix + 35-AA window + WT C-term tail), catalytic indices, motif flags, fluency NLL",
    )
    p_m5_metrics = reg(
        "results/summaries/milestone5_gly193_af3/gly193_af3_structural_metrics.csv",
        "Milestone 5 Gly193 z[22583] AlphaFold 3 Structural Geometry Metrics",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "84 identical MSA-only AF3 folds (templates=[], modelSeeds=[1]) vs WT AF3 & PDB 1S0Q/4CHA",
        "global/local pLDDT, pTM, scaffold/local C-alpha RMSD, 193 N - 195 N, res193 (phi, psi), His57-Ser195 & Asp102-His57",
    )
    p_m5_sc = reg(
        "results/summaries/milestone5_gly193_af3/gly193_af3_scorecard.json",
        "Milestone 5 Gly193 z[22583] AF3 Structural Scorecard & Paired Statistics",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Condition-level medians/IQRs and 10,000-permutation paired sign-flip + Mann-Whitney U tests",
        "Target +/-8s vs Orthogonal +/-8s & alpha=0 paired permutation and MWU p-values across structural metrics",
        row_count=6,
    )
    # Milestone 5B — Val213 z[6413] Gated Frontier & AF3 Replication
    p_m5b_sweep = reg(
        "results/summaries/milestone5b_val213_af3/val213_frontier_dose_sweep.csv",
        "Milestone 5B Stage 1 Val213 z[6413] Prefix-Completion Frontier",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 zero-overlap S1A backbones x 16 samples = 192/cond across -12s..+12s (cutpoint before Val213, +25 AA)",
        "Aligned [S/T]WG, Trp215, Cys220 rates, Fisher p vs base & orth, Delta-Flu, Delta-NLL_suffix, degeneracy",
    )
    p_m5b_fsc = reg(
        "results/summaries/milestone5b_val213_af3/val213_frontier_scorecard.json",
        "Milestone 5B Stage 1 Val213 z[6413] Automatic Gate Scorecard",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Stage 1 automatic gate decision, strict B=1 KV-cache invariants, inverted bipolar polarity audit",
        "gate_passed, selected_pareto_alpha (8s), passing_doses [-12, -8, +12]",
        row_count=1,
    )
    p_m5b_seqs = reg(
        "results/summaries/milestone5b_val213_af3/milestone5b_val213_sequences.csv",
        "Milestone 5B Stage 2 Val213 z[6413] Assembled Full-Length Sequences",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "4 backbones (P00760, P00766, O19045, P25155) x 5 conditions (+/-8s) x 4 seeds + 4 WT refs (84 total)",
        "Full-length assembled sequences (prefix + 25-AA window + WT C-term tail), Val213/SWG216/Cys191/Cys220 indices",
    )
    p_m5b_metrics = reg(
        "results/summaries/milestone5b_val213_af3/val213_af3_structural_metrics.csv",
        "Milestone 5B Stage 2 Val213 z[6413] AlphaFold 3 Structural Geometry Metrics",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "84 identical MSA-only AF3 folds (templates=[], modelSeeds=[1]) vs WT AF3 & PDB 1S0Q/4CHA",
        "global/local pLDDT, pTM, scaffold/local/SWG216 (213-217) RMSD, Ser214-Gly216 CA, Trp215 (phi, psi), Cys191-Cys220 SG",
    )
    p_m5b_sc = reg(
        "results/summaries/milestone5b_val213_af3/val213_af3_scorecard.json",
        "Milestone 5B Stage 2 Val213 z[6413] AF3 Structural Scorecard & Paired Statistics",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Condition-level medians/IQRs and 10,000-permutation paired sign-flip + Mann-Whitney U tests",
        "Target +/-8s vs Orthogonal +/-8s & alpha=0 paired permutation and MWU p-values across SWG216 & disulfide metrics",
        row_count=6,
    )
    # Milestone 5C — PGVYTK z[24707] Gated Frontier (Negative Control)
    p_m5c_sweep = reg(
        "results/summaries/milestone5c_pgvytk_af3/pgvytk_frontier_dose_sweep.csv",
        "Milestone 5C Stage 1 PGVYTK z[24707] C-Terminal Frontier",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 zero-overlap S1A backbones x 16 samples = 192/cond across -12s..+12s (cutpoint before Pro225, +25 AA)",
        "PGVYTK consensus rate, EOS rate, Fisher p vs base & orth, Delta-Flu, Delta-NLL_suffix, degeneracy",
    )
    p_m5c_sc = reg(
        "results/summaries/milestone5c_pgvytk_af3/pgvytk_frontier_scorecard.json",
        "Milestone 5C Stage 1 PGVYTK z[24707] Automatic Gate Scorecard",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "Preregistered Stage 1 gate failed (+12s p_orth=0.0341 > 0.01); Stage 2 AF3 cleanly skipped",
        "gate_passed=false, verdict=STAGE1_GATE_FAILED_NO_DIRECTIONAL_PASS",
        row_count=1,
    )
    # Milestone 5D — Multi-Latent Layer 6 S1-Pocket Diagnostic
    p_m5d_sweep = reg(
        "results/summaries/milestone5d_s1_multilatent/s1_multilatent_dose_schedule_sweep.csv",
        "Milestone 5D Multi-Latent Layer 6 S1-Pocket Decay vs Constant Sweep",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 zero-overlap S1A backbones x 16 samples = 192/cond across decay_tau=8 vs constant (z[4021,13078,21821,17315])",
        "Aligned D189 & Chym189 rates, GDSGG[PA], SWG, Delta-NLL_suffix, Fisher p vs base & orth",
    )
    p_m5d_sc = reg(
        "results/summaries/milestone5d_s1_multilatent/s1_multilatent_scorecard.json",
        "Milestone 5D Multi-Latent Layer 6 S1-Pocket Scorecard",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "0/8 passed (all D189 p_orth >= 0.307); closes single-layer L6 S1-pocket specificity steering",
        "verdict=FAIL_CLOSE_SINGLE_LAYER_L6_S1_POCKET, decay_tau=8 fluency validation",
        row_count=1,
    )
    # Phase 2A — Matched Layer 4 seed 137 TopKSAE
    p_p2a_metrics = reg(
        "results/summaries/phase2a_l4_sae/l4_sae_training_metrics.csv",
        "Phase 2A Layer 4 TopKSAE (seed 137) Training & Validation Trajectory",
        "l4_s1a10_fullseq_auxk_seed137",
        "137",
        "0..268.4M full-sequence [0..L+3] tokens (90% benign / 10% S1A), strict B=1 extraction",
        "normalized_reconstruction_mse, auxk_loss, dead_latent_fraction_auxk, val_fvu, val_r2, utilization",
    )
    p_p2a_sc = reg(
        "results/summaries/phase2a_l4_sae/l4_sae_fidelity_scorecard.json",
        "Phase 2A Layer 4 TopKSAE Fidelity & Zero-Ablation CE Recovery Scorecard",
        "l4_s1a10_fullseq_auxk_seed137",
        "137",
        "benign_val_256 & s1a_val_256 vs Layer 6 seed 137 reference + fast M3B screen summary",
        "R2, cosine, CE loss recovered, KL, Top-1, utilization, exact 0.0 invariants, reserved_cohort_opened=false",
        row_count=1,
    )
    p_p2a_cands = reg(
        "results/summaries/phase2a_l4_sae/l4_m3b_s1a_top_candidates.csv",
        "Phase 2A Layer 4 Top 50 M3B S1A & Tryp-vs-Chym Candidates",
        "l4_s1a10_fullseq_auxk_seed137",
        "137",
        "Top 25 S1A-selective + top 25 Cutpoint 2 (pos 184-195) D189 vs S/G/M/A189 candidates on M3B",
        "s1a_auroc, d189_vs_sgma189_r, d189_vs_sgma189_q_bh, modal_peak_chym_pos_184_195, val512_sigma_active",
    )
    # Phase 2B & 2B-AF3 — L4 -> L6 Attribution, Dual-Layer Synergy & 52-Fold AF3 Verification
    p_p2b_attr = reg(
        "results/summaries/phase2b_l4_l6_circuit/l4_to_l6_attribution.csv",
        "Phase 2B Stage 1 Balanced L4 -> L6 Teacher-Forced Causal Attribution",
        "l4_s1a10_fullseq_auxk_seed137 + m2a_s1a10_fullseq_auxk (seed 137)",
        "137",
        "Class-balanced 12 D189 vs 12 Chym189 M3B panel across 40 Layer 4 candidates (+/-4s Cutpoint 2)",
        "Antisymmetric L4->L6 transfer onto z[4021,13078,21821,17315], sign consistency, top-4 L4 drivers",
    )
    p_p2b_sweep = reg(
        "results/summaries/phase2b_l4_l6_circuit/l4_l6_synergy_sweep.csv",
        "Phase 2B Stage 2 Dual-Layer (L4 + L6) 2x2 Cutpoint 2 Synergy Sweep",
        "l4_s1a10_fullseq_auxk_seed137 + m2a_s1a10_fullseq_auxk (seed 137)",
        "137",
        "25 conditions x 192 strict B=1 completions (decay_tau=8) across Baseline, L4-only, L6-only, L4+L6 & Orth",
        "Aligned D189 & Chym189 rates, GDSGG[PA], SWG, Delta-NLL_suffix, Fisher p vs base & orth",
    )
    p_p2b_sc = reg(
        "results/summaries/phase2b_l4_l6_circuit/l4_l6_scorecard.json",
        "Phase 2B Dual-Layer (L4 + L6) Decision Gate & Synergy Scorecard",
        "l4_s1a10_fullseq_auxk_seed137 + m2a_s1a10_fullseq_auxk (seed 137)",
        "137",
        "PASS_L4_L6_ELIGIBLE_FOR_FINAL_COHORT at (+4s, +4s) (D189 60.4% -> 37.0%, p=6.44e-6)",
        "dual_layer_gate_passed, synergy_checks, dual_layer_zero_delta invariants",
        row_count=1,
    )
    p_p2b_af3_seqs = reg(
        "results/summaries/phase2b_l4_l6_af3/phase2b_af3_sequences.csv",
        "Phase 2B-AF3 52-Fold Full-Length Assembled S1-Pocket Sequences",
        "l4_s1a10_fullseq_auxk_seed137 + m2a_s1a10_fullseq_auxk (seed 137)",
        "137",
        "4 backbones (P00760, P00766, O19045, P25155) x 3 conditions x 4 matched seeds + 4 WT refs (52 total)",
        "Full-length spliced sequences (40-AA Cutpoint 2 window), pos189_class, Chym189-switch flag",
    )
    p_p2b_af3_metrics = reg(
        "results/summaries/phase2b_l4_l6_af3/phase2b_af3_structural_metrics.csv",
        "Phase 2B-AF3 52-Fold AlphaFold 3 Structural Geometry Metrics",
        "l4_s1a10_fullseq_auxk_seed137 + m2a_s1a10_fullseq_auxk (seed 137)",
        "137",
        "52 MSA-only AF3 folds (48 new + 4 reused WT refs, templates=[])",
        "pTM, global/local 40-AA pLDDT, scaffold/local/GDSGG[PA] RMSD, triad, oxyanion, S1 width, Cys191-Cys220",
    )
    p_p2b_af3_sc = reg(
        "results/summaries/phase2b_l4_l6_af3/phase2b_af3_scorecard.json",
        "Phase 2B-AF3 Structural Verification Scorecard & Switched-Subset Table",
        "l4_s1a10_fullseq_auxk_seed137 + m2a_s1a10_fullseq_auxk (seed 137)",
        "137",
        "Condition medians/IQRs, n=16 paired permutation/MWU tests, 13-fold Chym189-switched sub-table",
        "Intact fold/triad on 10/13 clean switches, Cys191-Cys220 disulfide retention trade-off",
        row_count=1,
    )
    p_gf_fdose = reg(
        "results/summaries/milestone4_gate_f/gate_f_frontier_dose_sweep.csv",
        "Milestone 4 (Gate F Follow-Up Exp A) Higher-Dose AR Frontier (-16s..+16s, Strict B=1)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 S1A x 16 B=1 completions/cond across Gly193 z[22583], Cys191-220 z[26019], Tryp/Chym z[17315]",
        "Primary/secondary motif rates, Fisher p vs base & orth, full-seq Delta-Flu, 35-40 AA suffix Delta-NLL, strict directional pass",
    )
    p_gf_fpref = reg(
        "results/summaries/milestone4_gate_f/gate_f_frontier_prefix_ablation.csv",
        "Milestone 4 (Gate F Follow-Up Exp B) Shorter-Prefix Ablation (24/64/310 AA, Strict B=1)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "12 S1A x 16 B=1 completions/cond across Full (~310 AA), Medium (64 AA), and Short (24 AA) prefixes",
        "Prefix-dependent motif/D189 rates, Fisher p vs base & orth, full-seq & suffix fluency",
    )
    p_gf_foff = reg(
        "results/summaries/milestone4_gate_f/gate_f_frontier_offtarget_fluency.csv",
        "Milestone 4 (Gate F Follow-Up Exp C) Off-Target S8 & BG Fluency Check (Strict B=1)",
        "m2a_s1a10_fullseq_auxk",
        "137",
        "4 M3B S8 subtilisins + 4 M3B benign BG proteins (n=32 completions/cohort x cond)",
        "Off-target full-seq & suffix Delta-Flu vs on-target S1A Pareto effect",
    )

    assert p_s1 is not None and p_ann is not None and p_menu is not None
    df_s1 = pd.read_csv(p_s1).set_index("latent_id")
    df_ann = pd.read_csv(p_ann).set_index("latent_id")
    df_menu = pd.read_csv(p_menu).set_index("latent_id")
    df_1b_enr = pd.read_csv(p_1b_full).set_index("latent_id") if p_1b_full is not None else None
    df_circ = pd.read_csv(p_circ_ann).set_index("latent_id") if p_circ_ann is not None else None
    cpanel_obj = json.loads(p_cpanel.read_text()) if p_cpanel is not None else {}
    cpanel_targets = {int(t["latent_id"]): t for t in cpanel_obj.get("targets", [])}
    cpanel_excluded = {int(t["latent_id"]): t for t in cpanel_obj.get("excluded_s8_confounders", [])}

    exemplars_raw: dict[str, Any] = {}
    if p_ex is not None:
        with gzip.open(p_ex, "rt", encoding="utf-8") as gz:
            exemplars_raw = json.load(gz)
    disc_win_raw = dict(exemplars_raw.get("discovery_windows", {}))
    ho_win_raw = dict(exemplars_raw.get("heldout_m3b_windows", {}))

    # Merge Pre-Milestone 4 Task 1 circuit +/-10 AA exemplar windows cleanly!
    n_task1_win_merged = 0
    if p_circ_win is not None:
        circ_win_obj = json.loads(p_circ_win.read_text())
        for lid_str, w_d in circ_win_obj.get("discovery_windows", {}).items():
            if lid_str not in disc_win_raw:
                disc_win_raw[lid_str] = w_d
                n_task1_win_merged += 1
        for lid_str, w_h in circ_win_obj.get("heldout_m3b_windows", {}).items():
            if lid_str not in ho_win_raw:
                ho_win_raw[lid_str] = w_h
    print(f"Merged {n_task1_win_merged} Pre-M4 Task 1 circuit exemplar window sets (total exemplar latents: {len(disc_win_raw)})", flush=True)

    # Build compact 32,768-row feature table + rich per-feature detail map
    atlas_compact: list[dict[str, Any]] = []
    features_rich: dict[str, dict[str, Any]] = {}

    for lid in range(32768):
        r1 = df_s1.loc[lid]
        has_ann = lid in df_ann.index
        ra = df_ann.loc[lid] if has_ann else None
        r1b = df_1b_enr.loc[lid] if (df_1b_enr is not None and lid in df_1b_enr.index) else None
        rm = df_menu.loc[lid] if lid in df_menu.index else None
        rcirc = df_circ.loc[lid] if (df_circ is not None and lid in df_circ.index) else None
        cp_info = cpanel_targets.get(lid)
        cp_excl = cpanel_excluded.get(lid)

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
        llm_src: str | None = "stage2" if llm_label is not None else None

        # Merge Pre-Milestone 4 Task 1 circuit deep-dive Gemini Neon annotations
        if rcirc is not None and llm_label is None:
            llm_label = clean_str(rcirc["llm_label"])
            llm_r = clean_num(rcirc["llm_val_pearson_r"], 4)
            llm_auc = clean_num(rcirc["llm_val_auroc"], 4)
            llm_f1 = clean_num(rcirc["llm_val_binary_f1"], 4)
            q_grp = f"pre_m4_{clean_str(rcirc['circuit_group']) or 'circuit'}"
            llm_src = "pre_m4_task1"
            # Promote Task 1 circuit latents meeting r >= 0.40 & AUROC >= 0.75 to Gemini Neon Verified
            if llm_r is not None and llm_auc is not None and llm_r >= 0.40 and llm_auc >= 0.75:
                v_status = (
                    "statistically_and_llm_verified"
                    if v_status in ("statistically_verified", "statistically_and_llm_verified")
                    else "llm_verified_heldout"
                )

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
            "llm_src": llm_src,
            "qgrp": q_grp,
            "has_ex": has_ex,
            "srank": clean_int(rm["steering_rank"]) if rm is not None else None,
            "cpanel": cp_info is not None,
            "crole": cp_info["panel_role"] if cp_info is not None else ("excluded_s8_confounder" if cp_excl is not None else None),
            "rescued": bool(cp_info.get("rescued_from_bg_filter", False)) if cp_info is not None else False,
            "s8_conf": cp_excl is not None,
        }
        atlas_compact.append(rec)

        # Store full rich record for every annotated/verified/exemplar/Tier1-2/causal-panel latent
        if has_ann or has_ex or rcirc is not None or cp_info is not None or cp_excl is not None or m4_tier != "Tier3_observational":
            def _pick_llm(col: str) -> Any:
                if ra is not None and col in ra.index:
                    v = ra[col]
                    if not (isinstance(v, float) and math.isnan(v)) and clean_str(v) is not None:
                        return v
                if rcirc is not None and col in rcirc.index:
                    return rcirc[col]
                return None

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
                "biochemical_mechanism": clean_str(_pick_llm("biochemical_mechanism")),
                "contrastive_distinction": clean_str(_pick_llm("contrastive_distinction")),
                "scope_prediction": clean_str(_pick_llm("scope_prediction")),
                "motif_or_rule": clean_str(_pick_llm("motif_or_rule")),
                "confidence": clean_str(_pick_llm("confidence")),
                "llm_val_n_windows": clean_int(_pick_llm("llm_val_n_windows")),
                "llm_val_spearman_rho": clean_num(_pick_llm("llm_val_spearman_rho"), 4),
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

    # 4B. Build Pre-Milestone 4 & Milestone 4 (Gate F) Per-Latent Causal Evidence Index + Validation Bundle Block
    df_3d = pd.read_csv(p_3d_map) if p_3d_map is not None else pd.DataFrame()
    df_dms = pd.read_csv(p_dms) if p_dms is not None else pd.DataFrame()
    df_logit = pd.read_csv(p_logit) if p_logit is not None else pd.DataFrame()
    df_gf_spec = pd.read_csv(p_gf_spec) if p_gf_spec is not None else pd.DataFrame()
    df_gf_tf = pd.read_csv(p_gf_tf) if p_gf_tf is not None else pd.DataFrame()
    df_gf_ar = pd.read_csv(p_gf_ar) if p_gf_ar is not None else pd.DataFrame()
    df_gf_fdose = pd.read_csv(p_gf_fdose) if p_gf_fdose is not None else pd.DataFrame()
    df_gf_fpref = pd.read_csv(p_gf_fpref) if p_gf_fpref is not None else pd.DataFrame()
    df_gf_foff = pd.read_csv(p_gf_foff) if p_gf_foff is not None else pd.DataFrame()
    gf_sc_obj = json.loads(p_gf_sc.read_text()) if p_gf_sc is not None else {}
    gf_fsc_obj = json.loads(p_gf_fsc.read_text()) if p_gf_fsc is not None else {}

    # Identify all latents with Pre-M4 / Gate F causal/structural data
    causal_lids: set[int] = set(cpanel_targets.keys()) | set(cpanel_excluded.keys())
    if len(df_3d):
        causal_lids |= {int(x) for x in df_3d["latent_id"].unique()}
    if df_circ is not None:
        causal_lids |= {int(x) for x in df_circ.index}

    frontier_key_by_lid = {22583: "Gly193_z22583", 26019: "Cys191_220_z26019", 17315: "TrypChym_z17315"}
    causal_by_latent: dict[str, Any] = {}
    for lid in sorted(causal_lids):
        cp_info = cpanel_targets.get(lid)
        cp_excl = cpanel_excluded.get(lid)

        # 3D structural distances (PDB 1S0Q / 4CHA)
        s3d_rows = []
        if len(df_3d):
            sub3d = df_3d[df_3d["latent_id"] == lid]
            for r3 in df_to_clean_records(sub3d, 3):
                s3d_rows.append({
                    "protein": r3.get("protein"),
                    "pdb_id": r3.get("pdb_id"),
                    "pdb_residue": r3.get("pdb_residue"),
                    "peak_aa": r3.get("peak_aa"),
                    "peak_z": r3.get("peak_z"),
                    "is_active_on_protein": r3.get("is_active_on_protein"),
                    "seq_offset_from_ser195": r3.get("seq_offset_from_ser195"),
                    "min_heavy_dist_ser195_og_A": r3.get("min_heavy_dist_ser195_og_A"),
                    "min_heavy_dist_pos189_anchor_A": r3.get("min_heavy_dist_pos189_anchor_A"),
                    "pos189_anchor_atom": r3.get("pos189_anchor_atom"),
                })

        # Top in-silico DMS sensitivities (|dz_z<lid>| across P00760 / P00766 + N120 surface control)
        dms_col = f"dz_z{lid}"
        dms_top = []
        dms_n120_mean = None
        if len(df_dms) and dms_col in df_dms.columns:
            sp_dms = df_dms[df_dms["experiment_kind"] == "single_point_dms"].copy()
            sp_dms["_abs"] = sp_dms[dms_col].abs()
            n120 = sp_dms[sp_dms["site_name"] == "N120_surface_ctrl"]
            if len(n120):
                dms_n120_mean = clean_num(n120["_abs"].mean(), 4)
            # Group by (protein, site_name) to get mean & max |dz| per mutated site
            for (prot_n, sname, sgrp), grp in sp_dms.groupby(["protein", "site_name", "site_group"]):
                idx_max = grp["_abs"].idxmax()
                best_row = grp.loc[idx_max]
                dms_top.append({
                    "protein": str(prot_n),
                    "site_name": str(sname),
                    "site_group": str(sgrp),
                    "mean_abs_dz": clean_num(grp["_abs"].mean(), 4),
                    "max_abs_dz": clean_num(best_row["_abs"], 4),
                    "top_mutation": clean_str(best_row["mutation_label"]),
                    "top_dz": clean_num(best_row[dms_col], 4),
                })
            dms_top = sorted(dms_top, key=lambda x: -(x["max_abs_dz"] or 0.0))[:6]

        # Impulse logit-lens summary (+2s target vs matched orthogonal)
        logit_rows = []
        if len(df_logit):
            subl = df_logit[(df_logit["latent_id"] == lid) & (df_logit["eps_sigma_mult"] == 2.0)]
            for rl in df_to_clean_records(subl, 5):
                logit_rows.append({
                    "protein": rl.get("protein"),
                    "condition": rl.get("condition"),
                    "wt_aa_at_t": rl.get("wt_aa_at_t"),
                    "t_plus_1_wt_aa": rl.get("t_plus_1_wt_aa"),
                    "t_plus_1_wt_dlogit": rl.get("t_plus_1_wt_dlogit"),
                    "t_plus_1_top3": rl.get("t_plus_1_top3"),
                    "kl_t_plus_1": rl.get("kl_t_plus_1"),
                })

        # Gate F Part 1: Teacher-forced localized knockout & best amplification
        tf_ko = None
        tf_best_amp = None
        tf_all_loc = []
        if len(df_gf_spec):
            sub_s = df_gf_spec[(df_gf_spec["latent_id"] == lid) & (df_gf_spec["spatial_mode"] == "localized")]
            tf_all_loc = df_to_clean_records(sub_s, 6)
            ko_m = sub_s[sub_s["dose_label"] == "knockout"]
            if len(ko_m):
                tf_ko = df_to_clean_records(ko_m, 6)[0]
            amp_m = sub_s[sub_s["direction"] == "amplification"].sort_values("target_signed_dlogit", ascending=False)
            if len(amp_m):
                tf_best_amp = df_to_clean_records(amp_m.head(1), 6)[0]

        # Gate F Part 2 & Dec 25 Frontier Autoregressive Summary
        ar_frontier = None
        fkey = frontier_key_by_lid.get(lid)
        if fkey is not None and len(df_gf_fdose):
            sub_fd = df_gf_fdose[df_gf_fdose["target_key"] == fkey].sort_values(["dose_sigma", "condition_type"])
            sub_fp = df_gf_fpref[df_gf_fpref["target_key"] == fkey] if len(df_gf_fpref) else pd.DataFrame()
            sub_fo = df_gf_foff[df_gf_foff["target_key"] == fkey] if len(df_gf_foff) else pd.DataFrame()
            verdict_map = {
                22583: {
                    "verdict": "PASS_BIPOLAR_SUPPRESSION",
                    "summary": "Strict directional PASS at -8σ (GDSGG[PA] 84.4% → 38.0% vs 57.8% orth, p=1.50e-4, full-seq ΔFlu=+0.071) & -12σ (0.0% vs 9.4% orth, p=5.02e-6, 3.6× lower BG ΔFlu), plus bipolar protective preservation at +8/+12/+16σ (+17.2/+26.0/+30.2 pp above orth). Caveat: local 35-AA suffix ΔNLL exceeds +0.25 at |α|≥8σ.",
                },
                26019: {
                    "verdict": "FAIL_CONTROL_MATCHED",
                    "summary": "No strict directional AR pass: at -8σ/-12σ/-16σ, the matched orthogonal control suppressed disulfide_pair_rate MORE than the target (10.9%/1.0%/0.0% orth vs 57.3%/15.1%/6.2% target), and +8σ reduced pair rate instead of enhancing it.",
                },
                17315: {
                    "verdict": "FAIL_S1_REPROGRAMMING",
                    "summary": "Strong bidirectional teacher-forced causal feature (+0.31 knockout, +0.55 at +6σ), but fails directional AR S1-pocket D189 reprogramming across all doses (-16σ..+16σ, all p_orth > 0.14) and shorter prefixes (64/24 AA collapse fold prior).",
                },
            }
            ar_frontier = {
                "target_key": fkey,
                **verdict_map[lid],
                "dose_sweep": df_to_clean_records(sub_fd, 5),
                "prefix_ablation": df_to_clean_records(sub_fp, 5),
                "offtarget_fluency": df_to_clean_records(sub_fo, 5),
            }

        ar_part2_rows = []
        if len(df_gf_ar) and lid in set(df_gf_ar["target_latent_id"].dropna().astype(int)):
            # Pull condition-level summaries from gate_f_scorecard.json matching this latent
            lid_tag = f"z{lid}"
            for r_ar in gf_sc_obj.get("autoregressive_condition_summaries", []):
                if lid_tag in str(r_ar.get("condition_label", "")) or r_ar.get("condition_label") == "unsteered_baseline":
                    ar_part2_rows.append(r_ar)

        causal_by_latent[str(lid)] = {
            "latent_id": lid,
            "in_curated_16_panel": cp_info is not None,
            "panel_rank": cp_info.get("panel_rank") if cp_info else None,
            "panel_role": cp_info.get("panel_role") if cp_info else None,
            "category": cp_info.get("category") if cp_info else None,
            "rescued_from_bg_filter": bool(cp_info.get("rescued_from_bg_filter", False)) if cp_info else False,
            "selection_note": cp_info.get("selection_note") if cp_info else None,
            "excluded_s8_confounder": cp_excl is not None,
            "excluded_reason": cp_excl.get("reason") if cp_excl else None,
            "matched_random_latent_id": cp_info.get("matched_random_latent_id") if cp_info else None,
            "orthogonal_control_seed": cp_info.get("orthogonal_control_seed") if cp_info else None,
            "structural_3d": s3d_rows,
            "dms_top_sensitivities": dms_top,
            "dms_n120_ctrl_mean_abs_dz": dms_n120_mean,
            "impulse_logit_lens_2s": logit_rows,
            "gate_f_teacher_forced_knockout": tf_ko,
            "gate_f_teacher_forced_best_amp": tf_best_amp,
            "gate_f_teacher_forced_localized_all": tf_all_loc,
            "gate_f_ar_frontier": ar_frontier,
            "gate_f_ar_part2_summary": ar_part2_rows,
        }

    (OUT_DIR / "causal_by_latent.json").write_text(json.dumps(causal_by_latent, separators=(",", ":")))
    print(f"Wrote causal_by_latent.json ({len(causal_by_latent)} latents with Pre-M4 / Gate F causal & 3D evidence)", flush=True)

    loc_ko_16 = (
        df_to_clean_records(
            df_gf_spec[(df_gf_spec["spatial_mode"] == "localized") & (df_gf_spec["dose_label"] == "knockout")].sort_values(
                "target_signed_dlogit", ascending=False
            ),
            6,
        )
        if len(df_gf_spec)
        else []
    )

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
        "gate_f": {
            "scorecard": gf_sc_obj,
            "frontier_scorecard": gf_fsc_obj,
            "localized_knockout_16": loc_ko_16,
            "frontier_dose_sweep": df_to_clean_records(df_gf_fdose, 5) if len(df_gf_fdose) else [],
            "frontier_prefix_ablation": df_to_clean_records(df_gf_fpref, 5) if len(df_gf_fpref) else [],
            "frontier_offtarget_fluency": df_to_clean_records(df_gf_foff, 5) if len(df_gf_foff) else [],
            "teacher_forced_dose_rows_count": int(len(df_gf_tf)),
        },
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

    # Curated discovery gallery (diverse verified catalytic, S1-pocket, causal Gate F, S8, and BG highlights!)
    curated_ids = [22583, 17315, 26019, 14459, 23839, 4021, 23728, 13078, 6413, 24707, 20723, 25566]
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

    n_llm_stage2_eval = int(man_s2_obj.get("total_annotated_latents", 431))
    n_llm_stage2_ver = int(man_s2_obj.get("heldout_m3b_simulation_verification", {}).get("all_evaluated", {}).get("n_llm_verified_heldout", 251))
    n_llm_task1_eval = int(len(df_circ)) if df_circ is not None else 0
    n_llm_task1_ver_r_auc = int(
        sum(
            1
            for r in atlas_compact
            if r["llm_src"] == "pre_m4_task1" and r["vstatus"] in ("llm_verified_heldout", "statistically_and_llm_verified")
        )
    )
    n_llm_task1_ver_strict_f1 = int(df_circ["llm_verified_heldout"].sum()) if df_circ is not None else 0
    n_llm_total_ver = int(
        sum(1 for r in atlas_compact if r["vstatus"] in ("llm_verified_heldout", "statistically_and_llm_verified"))
    )

    # Reconciled discrepancies & transparency notes
    discrepancies = [
        {
            "id": "schema_llm_f1_col",
            "severity": "info",
            "summary": "Column name in seed137_protease_and_bg_atlas_annotated.csv and circuit_deep_dive_annotations.csv is `llm_val_binary_f1` (mapped cleanly to `llm_f1` in dashboard).",
        },
        {
            "id": "task1_circuit_denominators",
            "severity": "info",
            "summary": f"Gemini Neon verification spans two disjoint batches: Stage 2 ({n_llm_stage2_ver}/{n_llm_stage2_eval} verified) + Pre-Milestone 4 Task 1 circuit deep-dive ({n_llm_task1_ver_r_auc}/{n_llm_task1_eval} at r≥0.40 & AUROC≥0.75; {n_llm_task1_ver_strict_f1}/{n_llm_task1_eval} also meeting F1≥0.60) = {n_llm_total_ver}/{n_llm_stage2_eval + n_llm_task1_eval} total Gemini Neon Verified.",
        },
        {
            "id": "curated_16_causal_panel_rescues",
            "severity": "scientific_note",
            "summary": "The preregistered 16-latent Milestone 4 causal panel rescued 3 key landmarks excluded from raw Tier 1 by tok_fire_rate_bg < 0.001 (Asp189 z[4021], Asp102 z[23728], Oxyanion Asp194 z[31870]) and excluded 2 S8 cross-family confounders (z[24678], z[30789]).",
        },
        {
            "id": "gate_f_c3_control_and_suffix_audit",
            "severity": "scientific_note",
            "summary": "Gate F Criterion 3 frontier achieved strict directional PASS on 1/3 targets (Gly193 z[22583] at -8σ/-12σ plus bipolar +8..+16σ protection), while Cys191-220 (-8..-16σ orthogonal over-destruction artifact), Tryp/Chym z[17315] (D189 rewriting null), and 64/24 AA short prefixes (fold-prior collapse) failed. Full-seq ΔFlu stays <0.25 across the grid, but local 35-AA suffix ΔNLL exceeds +0.25 at |α|≥8σ.",
        },
        {
            "id": "val213_m3b_offset_shift",
            "severity": "scientific_note",
            "summary": "On longer reviewed Swiss-Prot S1A enzymes (396 AA mean) in Milestone 3B, Val213 z[6413] and PGVY z[24707] shift median Ser195 offsets from +14/+31 to +15/+35 due to loop insertions, lowering rigid integer-offset F1 (0.759 -> 0.047) while preserving S1A firing selectivity.",
        },
        {
            "id": "milestone5_multidomain_hinge_and_plus8_nuance",
            "severity": "scientific_note",
            "summary": "In Milestone 5 (84 AF3 folds), multi-domain M3B backbones O19045 (490 AA) and P25155 (475 AA) exhibit 8–15 Å whole-scaffold RMSD even at α=0 due to flexible N-terminal non-catalytic domains, whereas single-domain P00766 stays at 0.42–1.17 Å across all 5 conditions while its 35-AA oxyanion loop jumps 2.02 → 10.33 Å under Target -8σ. On the +8σ arm, Orthogonal +8σ keeps 193 N–195 N at 4.24 Å (p=0.979 vs Target +8σ), so Target +8σ advantage is primarily protective preservation of Ser195 (100% vs 37.5%) and pTM (0.745 vs 0.735, p=0.0439).",
        },
    ]

    # ------------------------------------------------------------------
    # 7. Milestone 5 — Gly193 z[22583] AlphaFold 3 Structural Validation
    # ------------------------------------------------------------------
    m5_payload: dict[str, Any] | None = None
    m5_oxy_p_orth: float | None = None
    if p_m5_seqs.exists() and p_m5_metrics.exists() and p_m5_sc.exists():
        m5_seq_df = pd.read_csv(p_m5_seqs)
        m5_met_df = pd.read_csv(p_m5_metrics)
        m5_sc_obj = json.loads(p_m5_sc.read_text())
        m5_seq_map = {str(r["seq_id"]): r for _, r in m5_seq_df.iterrows()}

        m5_backbones_meta = [
            {
                "accession": "P00766",
                "label": "Bovine Chymotrypsinogen A (P00766)",
                "short_label": "P00766 · Chymotrypsin (245 AA)",
                "backbone_group": "canonical",
                "domain_note": "Single-domain S1A protease (clean scaffold RMSD 0.42–1.17 Å)",
                "pdb_ref_id": "4CHA",
                "full_len_aa": 245,
            },
            {
                "accession": "P00760",
                "label": "Bovine Cationic Trypsin (P00760)",
                "short_label": "P00760 · Trypsin (246 AA)",
                "backbone_group": "canonical",
                "domain_note": "Single-domain S1A protease + 15-AA flexible N-term signal peptide",
                "pdb_ref_id": "1S0Q",
                "full_len_aa": 246,
            },
            {
                "accession": "O19045",
                "label": "M3B S1A Coagulation Factor (O19045)",
                "short_label": "O19045 · M3B S1A (490 AA)",
                "backbone_group": "m3b_reviewed",
                "domain_note": "Multi-domain reviewed M3B S1A (flexible N-term domains → higher whole-scaffold RMSD)",
                "pdb_ref_id": None,
                "full_len_aa": 490,
            },
            {
                "accession": "P25155",
                "label": "M3B S1A Serine Protease (P25155)",
                "short_label": "P25155 · M3B S1A (475 AA)",
                "backbone_group": "m3b_reviewed",
                "domain_note": "Multi-domain reviewed M3B S1A (flexible N-term domains → higher whole-scaffold RMSD)",
                "pdb_ref_id": None,
                "full_len_aa": 475,
            },
        ]

        m5_structures: list[dict[str, Any]] = []
        for _, r in m5_met_df.iterrows():
            sid = str(r["seq_id"])
            sr = m5_seq_map.get(sid)
            if sr is None:
                continue
            cut_u0 = int(sr["cut_idx_u0"])
            h57_u0 = int(sr["wt_his57_u0"])
            d102_u0 = int(sr["wt_asp102_u0"])
            g193_u0 = int(sr["wt_gly193_u0"])
            s195_u0 = int(sr["wt_ser195_u0"])
            s1_189_u0 = s195_u0 - 6
            full_seq = str(sr["full_sequence"])
            res189_aa = full_seq[s1_189_u0] if 0 <= s1_189_u0 < len(full_seq) else ""
            cif_rel = f"results/20261225/milestone5_gly193_af3/af3_outputs/{sid}/{sid}_model.cif"
            cif_abs = REPO_ROOT / cif_rel

            m5_structures.append({
                "structure_id": sid,
                "accession": str(r["accession"]),
                "backbone_group": str(r["backbone_group"]),
                "condition": str(r["condition"]),
                "condition_type": str(r["condition_type"]),
                "dose_sigma": clean_num(r["dose_sigma"]),
                "seed_idx": int(r["seed_idx"]),
                "sample_seed": int(r["sample_seed"]),
                "full_len_aa": int(r["full_len_aa"]),
                "has_gdsggp": bool(int(r["has_gdsggp"])),
                "has_ps00135_core": bool(int(r["has_ps00135_core"])),
                "has_swg": bool(int(r["has_swg"])),
                "completion_35aa": str(sr["completion_35aa"]),
                "full_sequence_nll": clean_num(r["full_sequence_nll"]),
                "suffix_nll": clean_num(r["suffix_nll"]),
                "ranking_score": clean_num(r["ranking_score"]),
                "ptm": clean_num(r["ptm"]),
                "global_plddt": clean_num(r["global_plddt"]),
                "local_window_plddt": clean_num(r["local_window_plddt"]),
                "scaffold_ca_rmsd_vs_wt": clean_num(r["scaffold_ca_rmsd_vs_wt"]),
                "local_window_ca_rmsd_vs_wt": clean_num(r["local_window_ca_rmsd_vs_wt"]),
                "scaffold_aligned_local_rmsd_vs_wt": clean_num(r["scaffold_aligned_local_rmsd_vs_wt"]),
                "scaffold_ca_rmsd_vs_pdb": clean_num(r["scaffold_ca_rmsd_vs_pdb"]),
                "local_window_ca_rmsd_vs_pdb": clean_num(r["local_window_ca_rmsd_vs_pdb"]),
                "oxyanion_n193_n195_dist_a": clean_num(r["oxyanion_n193_n195_dist_a"]),
                "oxyanion_n193_n195_abs_dev_from_wt_a": clean_num(r["oxyanion_n193_n195_abs_dev_from_wt_a"]),
                "res193_phi_deg": clean_num(r["res193_phi_deg"]),
                "res193_psi_deg": clean_num(r["res193_psi_deg"]),
                "his57_ne2_ser195_og_dist_a": clean_num(r["his57_ne2_ser195_og_dist_a"]),
                "asp102_od_his57_nd1_dist_a": clean_num(r["asp102_od_his57_nd1_dist_a"]),
                "res57_aa": str(r["res57_aa"]) if pd.notna(r["res57_aa"]) else "",
                "res102_aa": str(r["res102_aa"]) if pd.notna(r["res102_aa"]) else "",
                "res189_aa": res189_aa,
                "res193_aa": str(r["res193_aa"]) if pd.notna(r["res193_aa"]) else "",
                "res195_aa": str(r["res195_aa"]) if pd.notna(r["res195_aa"]) else "",
                "his57_1idx": h57_u0 + 1,
                "asp102_1idx": d102_u0 + 1,
                "s1_189_1idx": s1_189_u0 + 1,
                "gly193_1idx": g193_u0 + 1,
                "ser195_1idx": s195_u0 + 1,
                "window_start_1idx": cut_u0 + 1,
                "window_end_1idx": cut_u0 + 35,
                "window_start": cut_u0 + 1,
                "window_end": cut_u0 + 35,
                "window_sequence": str(sr["completion_35aa"]),
                "cif_rel_path": cif_rel,
                "cif_available": bool(cif_abs.exists()),
            })

        key_stat_pairs = {
            ("target_minus8s", "orth_minus8s"),
            ("target_minus8s", "alpha_0"),
            ("target_minus8s", "target_plus8s"),
            ("target_plus8s", "orth_plus8s"),
            ("target_plus8s", "alpha_0"),
        }
        m5_stats_filtered = [
            s for s in m5_sc_obj.get("statistical_comparisons", [])
            if (s.get("cond_a"), s.get("cond_b")) in key_stat_pairs
        ]
        for s in m5_stats_filtered:
            if (
                s.get("metric") == "oxyanion_n193_n195_dist_a"
                and s.get("cond_a") == "target_minus8s"
                and s.get("cond_b") == "orth_minus8s"
            ):
                m5_oxy_p_orth = clean_num(s.get("paired_perm_p"))

        m5_payload = {
            "milestone": m5_sc_obj.get("milestone"),
            "target_latent": m5_sc_obj.get("target_latent"),
            "target_latent_id": 22583,
            "af3_configuration": m5_sc_obj.get("af3_configuration"),
            "design": m5_sc_obj.get("design"),
            "experimental_pdb_references": m5_sc_obj.get("experimental_pdb_references"),
            "timing_summary": m5_sc_obj.get("timing_summary"),
            "backbones": m5_backbones_meta,
            "condition_summary": m5_sc_obj.get("condition_summary"),
            "statistical_comparisons": m5_stats_filtered,
            "structures": m5_structures,
        }
        (OUT_DIR / "milestone5_gly193.json").write_text(json.dumps(m5_payload, indent=2))
        print(
            f"  [M5] Wrote dashboard/.generated/milestone5_gly193.json "
            f"({len(m5_structures)} folds, {sum(1 for x in m5_structures if x['cif_available'])} local .cif available)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 7B. Milestone 5B — Val213 z[6413] Frontier & AF3 Replication
    # ------------------------------------------------------------------
    m5b_payload: dict[str, Any] | None = None
    m5b_swg_rmsd_p_orth: float | None = None
    if (
        p_m5b_sweep.exists()
        and p_m5b_fsc.exists()
        and p_m5b_seqs.exists()
        and p_m5b_metrics.exists()
        and p_m5b_sc.exists()
    ):
        m5b_sweep_df = pd.read_csv(p_m5b_sweep)
        m5b_fsc_obj = json.loads(p_m5b_fsc.read_text())
        m5b_seq_df = pd.read_csv(p_m5b_seqs)
        m5b_met_df = pd.read_csv(p_m5b_metrics)
        m5b_sc_obj = json.loads(p_m5b_sc.read_text())
        m5b_seq_map = {str(r["seq_id"]): r for _, r in m5b_seq_df.iterrows()}

        m5b_structures: list[dict[str, Any]] = []
        for _, r in m5b_met_df.iterrows():
            sid = str(r["seq_id"])
            sr = m5b_seq_map.get(sid)
            if sr is None:
                continue
            cut_u0 = int(sr["cut_idx_u0"])
            c191_u0 = int(sr["wt_cys191_u0"])
            v213_u0 = int(sr["wt_val213_u0"])
            c220_u0 = int(sr["wt_cys220_u0"])
            cif_rel = f"results/20261225/milestone5b_val213_af3/af3_outputs/{sid}/{sid}_model.cif"
            cif_abs = REPO_ROOT / cif_rel

            m5b_structures.append({
                "structure_id": sid,
                "accession": str(r["accession"]),
                "backbone_group": str(r["backbone_group"]),
                "condition": str(r["condition"]),
                "condition_type": str(r["condition_type"]),
                "dose_sigma": clean_num(r["dose_sigma"]),
                "seed_idx": int(r["seed_idx"]),
                "sample_seed": int(r["sample_seed"]),
                "full_len_aa": int(r["full_len_aa"]),
                "has_swg": bool(int(r["has_swg"])),
                "has_trp215": bool(int(r["has_trp215"])),
                "has_cys220": bool(int(r["has_cys220"])),
                "completion_25aa": str(sr["completion_25aa"]),
                "full_sequence_nll": clean_num(r["full_sequence_nll"]),
                "suffix_nll": clean_num(r["suffix_nll"]),
                "ranking_score": clean_num(r["ranking_score"]),
                "ptm": clean_num(r["ptm"]),
                "global_plddt": clean_num(r["global_plddt"]),
                "local_window_plddt": clean_num(r["local_window_plddt"]),
                "scaffold_ca_rmsd_vs_wt": clean_num(r["scaffold_ca_rmsd_vs_wt"]),
                "local_window_ca_rmsd_vs_wt": clean_num(r["local_window_ca_rmsd_vs_wt"]),
                "scaffold_aligned_local_rmsd_vs_wt": clean_num(r["scaffold_aligned_local_rmsd_vs_wt"]),
                "swg213_217_ca_rmsd_vs_wt": clean_num(r["swg213_217_ca_rmsd_vs_wt"]),
                "scaffold_ca_rmsd_vs_pdb": clean_num(r["scaffold_ca_rmsd_vs_pdb"]),
                "local_window_ca_rmsd_vs_pdb": clean_num(r["local_window_ca_rmsd_vs_pdb"]),
                "ser214_ca_gly216_ca_dist_a": clean_num(r["ser214_ca_gly216_ca_dist_a"]),
                "trp215_phi_deg": clean_num(r["trp215_phi_deg"]),
                "trp215_psi_deg": clean_num(r["trp215_psi_deg"]),
                "cys191_sg_cys220_sg_dist_a": clean_num(r["cys191_sg_cys220_sg_dist_a"]),
                "res191_aa": str(r["res191_aa"]) if pd.notna(r["res191_aa"]) else "",
                "res213_aa": str(r["res213_aa"]) if pd.notna(r["res213_aa"]) else "",
                "res214_aa": str(r["res214_aa"]) if pd.notna(r["res214_aa"]) else "",
                "res215_aa": str(r["res215_aa"]) if pd.notna(r["res215_aa"]) else "",
                "res216_aa": str(r["res216_aa"]) if pd.notna(r["res216_aa"]) else "",
                "res220_aa": str(r["res220_aa"]) if pd.notna(r["res220_aa"]) else "",
                "cys191_1idx": c191_u0 + 1,
                "val213_1idx": v213_u0 + 1,
                "ser214_1idx": v213_u0 + 2,
                "trp215_1idx": v213_u0 + 3,
                "gly216_1idx": v213_u0 + 4,
                "cys220_1idx": c220_u0 + 1,
                "window_start_1idx": cut_u0 + 1,
                "window_end_1idx": cut_u0 + 25,
                "window_start": cut_u0 + 1,
                "window_end": cut_u0 + 25,
                "window_sequence": str(sr["completion_25aa"]),
                "cif_rel_path": cif_rel,
                "cif_available": bool(cif_abs.exists()),
            })

        m5b_key_pairs = {
            ("target_minus8s", "orth_minus8s"),
            ("target_minus8s", "alpha_0"),
            ("target_minus8s", "target_plus8s"),
            ("target_plus8s", "orth_plus8s"),
            ("target_plus8s", "alpha_0"),
        }
        m5b_stats_filtered = [
            s for s in m5b_sc_obj.get("statistical_comparisons", [])
            if (s.get("cond_a"), s.get("cond_b")) in m5b_key_pairs
        ]
        for s in m5b_stats_filtered:
            if (
                s.get("metric") == "swg213_217_ca_rmsd_vs_wt"
                and s.get("cond_a") == "target_minus8s"
                and s.get("cond_b") == "orth_minus8s"
            ):
                m5b_swg_rmsd_p_orth = clean_num(s.get("paired_perm_p"))

        m5b_payload = {
            "milestone": m5b_sc_obj.get("milestone"),
            "target_latent": m5b_sc_obj.get("target_latent"),
            "target_latent_id": 6413,
            "selected_pareto_alpha": m5b_sc_obj.get("selected_pareto_alpha", 8.0),
            "stage1_gate": m5b_fsc_obj.get("automatic_stage1_gate"),
            "stage1_frontier": df_to_clean_records(m5b_sweep_df, round_digits=6),
            "design": m5b_sc_obj.get("design"),
            "experimental_pdb_references": m5b_sc_obj.get("experimental_pdb_references"),
            "backbones": m5_backbones_meta if m5_payload else [],
            "condition_summary": m5b_sc_obj.get("condition_summary"),
            "statistical_comparisons": m5b_stats_filtered,
            "structures": m5b_structures,
        }
        (OUT_DIR / "milestone5b_val213.json").write_text(json.dumps(m5b_payload, indent=2))
        print(
            f"  [M5B] Wrote dashboard/.generated/milestone5b_val213.json "
            f"({len(m5b_structures)} folds, {sum(1 for x in m5b_structures if x['cif_available'])} local .cif available)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 9. Milestone 5C — PGVYTK z[24707] Frontier Gate (Negative Control)
    # ------------------------------------------------------------------
    m5c_payload: dict[str, Any] | None = None
    if p_m5c_sweep.exists() and p_m5c_sc.exists():
        m5c_df = pd.read_csv(p_m5c_sweep)
        m5c_sc_obj = json.loads(p_m5c_sc.read_text())
        m5c_payload = {
            "milestone": "Milestone 5C — PGVYTK z[24707] Gated C-Terminal Frontier",
            "target_latent_id": 24707,
            "target_latent": "PGVYTK z[24707] (Layer 6, seed 137)",
            "observational_m3b_r": 0.9571,
            "scorecard": m5c_sc_obj,
            "dose_sweep": df_to_clean_records(m5c_df, 5),
        }
        (OUT_DIR / "milestone5c_pgvytk.json").write_text(json.dumps(m5c_payload, indent=2))
        print(f"  [M5C] Wrote dashboard/.generated/milestone5c_pgvytk.json ({len(m5c_df)} dose rows)", flush=True)

    # ------------------------------------------------------------------
    # 10. Milestone 5D — Multi-Latent Layer 6 S1-Pocket Diagnostic
    # ------------------------------------------------------------------
    m5d_payload: dict[str, Any] | None = None
    if p_m5d_sweep.exists() and p_m5d_sc.exists():
        m5d_df = pd.read_csv(p_m5d_sweep)
        m5d_sc_obj = json.loads(p_m5d_sc.read_text())
        m5d_payload = {
            "milestone": "Milestone 5D — Multi-Latent Layer 6 S1-Pocket Decay vs. Constant Diagnostic",
            "cluster_latent_ids": [4021, 13078, 21821, 17315],
            "scorecard": m5d_sc_obj,
            "dose_schedule_sweep": df_to_clean_records(m5d_df, 5),
        }
        (OUT_DIR / "milestone5d_s1_multilatent.json").write_text(json.dumps(m5d_payload, indent=2))
        print(f"  [M5D] Wrote dashboard/.generated/milestone5d_s1_multilatent.json ({len(m5d_df)} rows)", flush=True)

    # ------------------------------------------------------------------
    # 11. Phase 2A — Matched Layer 4 seed 137 TopKSAE
    # ------------------------------------------------------------------
    p2a_payload: dict[str, Any] | None = None
    if p_p2a_metrics.exists() and p_p2a_sc.exists() and p_p2a_cands.exists():
        p2a_mdf = pd.read_csv(p_p2a_metrics)
        p2a_sc_obj = json.loads(p_p2a_sc.read_text())
        p2a_cdf = pd.read_csv(p_p2a_cands)
        p2a_payload = {
            "milestone": "Phase 2A — ProGen-3 Layer 4 TopKSAE (seed 137, 32K-D, TopK=32, AuxK)",
            "hidden_index": 4,
            "scorecard": p2a_sc_obj,
            "training_metrics": df_to_clean_records(p2a_mdf, 5),
            "top_candidates": df_to_clean_records(p2a_cdf, 5),
        }
        (OUT_DIR / "phase2a_l4_sae.json").write_text(json.dumps(p2a_payload, indent=2))
        print(
            f"  [P2A] Wrote dashboard/.generated/phase2a_l4_sae.json "
            f"({len(p2a_mdf)} trajectory rows, {len(p2a_cdf)} M3B candidates)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 12. Phase 2B & 2B-AF3 — L4 + L6 Circuit Synergy & 52-Fold AF3
    # ------------------------------------------------------------------
    p2b_payload: dict[str, Any] | None = None
    if (
        p_p2b_attr.exists()
        and p_p2b_sweep.exists()
        and p_p2b_sc.exists()
        and p_p2b_af3_seqs.exists()
        and p_p2b_af3_metrics.exists()
        and p_p2b_af3_sc.exists()
    ):
        p2b_attr_df = pd.read_csv(p_p2b_attr)
        p2b_sweep_df = pd.read_csv(p_p2b_sweep)
        p2b_sc_obj = json.loads(p_p2b_sc.read_text())
        p2b_af3_seq_df = pd.read_csv(p_p2b_af3_seqs)
        p2b_af3_met_df = pd.read_csv(p_p2b_af3_metrics)
        p2b_af3_sc_obj = json.loads(p_p2b_af3_sc.read_text())

        p2b_seq_map = {str(r["seq_id"]): r for _, r in p2b_af3_seq_df.iterrows()}

        # Exact 1-indexed catalytic & S1-pocket anchors per backbone (consistent with M5/M5B)
        p2b_anchor_map: dict[str, dict[str, int]] = {
            "P00760": {"his57": 41, "asp102": 85, "pos184": 166, "pos189": 171, "cys191": 173, "gly193": 175, "ser195": 177, "gly216": 195, "cys220": 199},
            "P00766": {"his57": 57, "asp102": 102, "pos184": 184, "pos189": 189, "cys191": 191, "gly193": 193, "ser195": 195, "gly216": 216, "cys220": 220},
            "O19045": {"his57": 291, "asp102": 337, "pos184": 421, "pos189": 426, "cys191": 428, "gly193": 430, "ser195": 432, "gly216": 452, "cys220": 456},
            "P25155": {"his57": 274, "asp102": 321, "pos184": 405, "pos189": 410, "cys191": 412, "gly193": 414, "ser195": 416, "gly216": 436, "cys220": 440},
        }
        p2b_backbones_meta = [
            {
                "accession": "P00760",
                "label": "Bovine Cationic Trypsinogen (P00760)",
                "short_label": "P00760 · Trypsin (WT D189)",
                "wt_aa189": "D",
                "domain_note": "Single-domain Trypsin (PDB 1S0Q); standout D189→S189 (s2) and D189→G189 (s11) designs retain intact triad, oxyanion hole, and Cys191–Cys220 disulfide.",
            },
            {
                "accession": "P00766",
                "label": "Bovine Chymotrypsinogen A (P00766)",
                "short_label": "P00766 · Chymotrypsin (WT S189)",
                "wt_aa189": "S",
                "domain_note": "Single-domain Chymotrypsin (PDB 4CHA); all 4/4 L4+L6 seeds achieve pTM 0.91–0.93 and scaffold RMSD 0.33–1.27 Å.",
            },
            {
                "accession": "O19045",
                "label": "Porcine Acrosin-Like S1A (O19045)",
                "short_label": "O19045 · M3B S1A (WT D189)",
                "wt_aa189": "D",
                "domain_note": "Multi-domain M3B S1A (490 AA); flexible N-terminal domain drives hinge RMSD even at baseline.",
            },
            {
                "accession": "P25155",
                "label": "Reviewed M3B S1A Protease (P25155)",
                "short_label": "P25155 · M3B S1A (WT D189)",
                "wt_aa189": "D",
                "domain_note": "Multi-domain M3B S1A (475 AA); flexible N-terminal domain drives hinge RMSD even at baseline.",
            },
        ]

        p2b_structures: list[dict[str, Any]] = []
        for _, mrow in p2b_af3_met_df.iterrows():
            sid = str(mrow["seq_id"])
            srow = p2b_seq_map.get(sid)
            acc = str(mrow["accession"])
            cut_u0 = int(srow["cut_idx_u0"]) if srow is not None else p2b_anchor_map[acc]["pos184"] - 1
            win_start_1 = cut_u0 + 1
            win_end_1 = cut_u0 + 40
            anc = p2b_anchor_map[acc]
            cif_rel = str(srow["cif_source"]) if srow is not None else ""
            cif_abs = REPO_ROOT / cif_rel if cif_rel else None
            p2b_structures.append(
                {
                    "structure_id": sid,
                    "accession": acc,
                    "condition": str(mrow["condition"]),
                    "seed_idx": int(mrow["seed_idx"]),
                    "pair_slot": int(srow["pair_slot"]) if (srow is not None and pd.notna(srow.get("pair_slot"))) else -1,
                    "wt_aa189": str(mrow["wt_aa189"]),
                    "completion_aa189": clean_str(mrow.get("completion_aa189")) or "",
                    "aligned_res189_aa": clean_str(mrow.get("aligned_res189_aa")) or "",
                    "pos189_class": str(mrow["pos189_class"]),
                    "is_d189_to_chym189_switch": bool(mrow["is_d189_to_chym189_switch"]),
                    "has_gdsggp": bool(mrow["has_gdsggp"]),
                    "has_swg": bool(mrow["has_swg"]),
                    "res57_aa": clean_str(mrow.get("res57_aa")) or "",
                    "res102_aa": clean_str(mrow.get("res102_aa")) or "",
                    "res193_aa": clean_str(mrow.get("res193_aa")) or "",
                    "res195_aa": clean_str(mrow.get("res195_aa")) or "",
                    "aligned_res191_aa": clean_str(mrow.get("aligned_res191_aa")) or "",
                    "aligned_res216_aa": clean_str(mrow.get("aligned_res216_aa")) or "",
                    "aligned_res220_aa": clean_str(mrow.get("aligned_res220_aa")) or "",
                    "cys191_c220_intact": bool(mrow["cys191_c220_intact"]),
                    "ptm": clean_num(mrow.get("ptm"), 4),
                    "ranking_score": clean_num(mrow.get("ranking_score"), 4),
                    "global_plddt": clean_num(mrow.get("global_plddt"), 2),
                    "local_40aa_plddt": clean_num(mrow.get("local_40aa_plddt"), 2),
                    "scaffold_ca_rmsd_wt_a": clean_num(mrow.get("scaffold_ca_rmsd_wt_a"), 3),
                    "local_40aa_ca_rmsd_wt_a": clean_num(mrow.get("local_40aa_ca_rmsd_wt_a"), 3),
                    "gdsggp_193_198_ca_rmsd_wt_a": clean_num(mrow.get("gdsggp_193_198_ca_rmsd_wt_a"), 4),
                    "oxyanion_n193_n195_dist_a": clean_num(mrow.get("oxyanion_n193_n195_dist_a"), 3),
                    "his57_ne2_ser195_og_dist_a": clean_num(mrow.get("his57_ne2_ser195_og_dist_a"), 3),
                    "asp102_od_his57_nd1_dist_a": clean_num(mrow.get("asp102_od_his57_nd1_dist_a"), 3),
                    "s1_width_189ca_216ca_a": clean_num(mrow.get("s1_width_189ca_216ca_a"), 3),
                    "disulfide_c191_c220_sg_a": clean_num(mrow.get("disulfide_c191_c220_sg_a"), 3),
                    "his57_1idx": anc["his57"],
                    "asp102_1idx": anc["asp102"],
                    "pos189_1idx": anc["pos189"],
                    "cys191_1idx": anc["cys191"],
                    "gly193_1idx": anc["gly193"],
                    "ser195_1idx": anc["ser195"],
                    "gly216_1idx": anc["gly216"],
                    "cys220_1idx": anc["cys220"],
                    "window_start_1idx": win_start_1,
                    "window_end_1idx": win_end_1,
                    "window_start": win_start_1,
                    "window_end": win_end_1,
                    "window_sequence": clean_str(srow["completion_40aa"]) if srow is not None else "",
                    "completion_40aa": clean_str(srow["completion_40aa"]) if srow is not None else "",
                    "cif_rel_path": cif_rel,
                    "cif_available": bool(cif_abs is not None and cif_abs.exists()),
                }
            )

        def _sanitize_json(obj: Any) -> Any:
            if isinstance(obj, float):
                return obj if math.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: _sanitize_json(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize_json(v) for v in obj]
            return obj

        p2b_payload = _sanitize_json({
            "milestone": "Phase 2B & 2B-AF3 — L4 + L6 Circuit Synergy & 52-Fold Structural Verification",
            "circuit_scorecard": p2b_sc_obj,
            "attribution": df_to_clean_records(p2b_attr_df, 5),
            "synergy_sweep": df_to_clean_records(p2b_sweep_df, 5),
            "af3_scorecard": p2b_af3_sc_obj,
            "backbones": p2b_backbones_meta,
            "structures": p2b_structures,
        })
        (OUT_DIR / "phase2b_l4_l6.json").write_text(json.dumps(p2b_payload, indent=2, allow_nan=False))
        print(
            f"  [P2B] Wrote dashboard/.generated/phase2b_l4_l6.json "
            f"({len(p2b_structures)} folds, {sum(1 for x in p2b_structures if x['cif_available'])} local .cif available)",
            flush=True,
        )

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
            "llm_evaluated_count": n_llm_stage2_eval + n_llm_task1_eval,
            "llm_stage2_evaluated_count": n_llm_stage2_eval,
            "llm_stage2_verified_count": n_llm_stage2_ver,
            "llm_task1_evaluated_count": n_llm_task1_eval,
            "llm_task1_verified_r_auc_count": n_llm_task1_ver_r_auc,
            "llm_task1_verified_strict_f1_count": n_llm_task1_ver_strict_f1,
            "llm_verified_count": n_llm_total_ver,
            "llm_matched_mean_r": man_s2_obj.get("heldout_m3b_simulation_verification", {}).get("all_evaluated", {}).get("mean_pearson_r", 0.4955),
            "llm_shuffled_mean_r": man_s2_obj.get("heldout_m3b_simulation_verification", {}).get("shuffled_description_negative_control", {}).get("mean_pearson_r", -0.0033),
            "curated_causal_panel_count": len(cpanel_targets),
            "gate_f_tf_positive_passing_targets": 13,
            "gate_f_tf_cohort_selective_targets": 11,
            "gate_f_ar_strict_passing_targets": int(gf_fsc_obj.get("n_strict_directional_passing_targets", 1)),
            "heldout_utilization_pct": 100.0,
            "gate_w_cw_delta_nll_pct_3seed_mean": 5.954,
            "gate_w_cw_delta_nll_pct_3seed_sd": 0.187,
            "gate_w_trial140_cw_delta_nll_pct": 6.293,
            "m3b_his57_cw_auprc_3seed_mean": 0.989,
            "m3b_ser195_cw_auprc_3seed_mean": 0.816,
            "m3b_tryp_chym_k8_cw_auroc_3seed_mean": 0.741,
            "proteins_indexed": len(proteins_index),
            "m5_total_af3_folds": int(m5_payload["design"]["n_total_af3_structures"]) if m5_payload else 0,
            "m5b_total_af3_folds": int(m5b_payload["design"]["n_total_af3_structures"]) if m5b_payload else 0,
            "phase2b_total_af3_folds": len(p2b_payload["structures"]) if p2b_payload else 0,
            "m5_combined_af3_folds": (
                (int(m5_payload["design"]["n_total_af3_structures"]) if m5_payload else 0)
                + (int(m5b_payload["design"]["n_total_af3_structures"]) if m5b_payload else 0)
                + (len(p2b_payload["structures"]) if p2b_payload else 0)
            ),
            "m5_validated_latents_count": (1 if m5_payload else 0) + (1 if m5b_payload else 0) + (1 if p2b_payload else 0),
            "phase2a_l4_s1a_r2": (
                p2a_payload["scorecard"]["cohorts"]["s1a_val_256"]["full_sequence_patch"]["explained_variance_mean"]
                if p2a_payload else None
            ),
            "phase2a_l4_ce_recovered_pct": (
                round(100.0 * p2a_payload["scorecard"]["cohorts"]["s1a_val_256"]["full_sequence_patch"]["ce_loss_recovered_corpus"], 2)
                if p2a_payload else None
            ),
            "phase2a_l4_dead_pct": (
                round(100.0 * p2a_payload["scorecard"]["dictionary_health"]["val512_dead_fraction"], 3)
                if p2a_payload else None
            ),
            "phase2b_d189_target_pct": 37.0,
            "phase2b_d189_base_pct": 60.4,
            "phase2b_d189_p_orth": 6.44e-6,
            "m5_oxyanion_target_minus8s_med_a": (
                m5_payload["condition_summary"]["target_minus8s"]["oxyanion_n193_n195_dist_a"]["median"]
                if m5_payload else None
            ),
            "m5_oxyanion_orth_minus8s_med_a": (
                m5_payload["condition_summary"]["orth_minus8s"]["oxyanion_n193_n195_dist_a"]["median"]
                if m5_payload else None
            ),
            "m5_oxyanion_perm_p_vs_orth": m5_oxy_p_orth,
            "m5_local_plddt_target_minus8s_med": (
                m5_payload["condition_summary"]["target_minus8s"]["local_window_plddt"]["median"]
                if m5_payload else None
            ),
            "m5b_swg_rmsd_target_minus8s_med_a": (
                m5b_payload["condition_summary"]["target_minus8s"]["swg213_217_ca_rmsd_vs_wt"]["median"]
                if m5b_payload else None
            ),
            "m5b_swg_rmsd_orth_minus8s_med_a": (
                m5b_payload["condition_summary"]["orth_minus8s"]["swg213_217_ca_rmsd_vs_wt"]["median"]
                if m5b_payload else None
            ),
            "m5b_swg_rmsd_perm_p_vs_orth": m5b_swg_rmsd_p_orth,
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
                "name": "Causal Steering & Autoregressive Frontier",
                "status": "PARTIAL",
                "summary": "C1 Invariants PASS (0.0 TF & strict B=1 KV-cache); C2 Teacher-Forced PASS (13/16 targets positive vs random & orth, Gly193 knockout +0.637 at 152× BG selectivity); C3 AR Frontier PARTIAL (Gly193 -8σ/-12σ bipolar control PASS; Cys191-220, D189 rewriting & short prefixes FAIL).",
            },
            {
                "gate": "Milestone 5 / 5B",
                "name": "AF3 3D Validation (Gly193 + Val213)",
                "status": "COMPLETE",
                "summary": "168 MSA-only AF3 folds across 2 independent latents: Gly193 z[22583] -8σ expands oxyanion 193N–195N (6.10 vs 4.23 Å, p=0.0014); Val213 z[6413] achieves inverted bipolar SWG control (-8σ 75.5% vs 43.2% orth, p=1.5e-10; ΔNLL_suffix=+0.006) with sub-Ångström SWG216 strand tightening (0.120 vs 0.187 Å, p=0.0288).",
            },
            {
                "gate": "Phase 2A–2B",
                "name": "Layer 4 SAE & L4+L6 Circuit Synergy",
                "status": "PASS",
                "summary": "Matched Layer 4 TopKSAE (R²=0.968, 100.3% CE rec, 0.043% dead) + L4+L6 (+4σ,+4σ) dual-layer steering overcomes L6 bottleneck (D189 60.4%→37.0%, p=6.44e-6); 52 AF3 folds confirm intact fold/triad on 10/13 switched designs (220 total AF3 folds; ready for reserved final_cohort.csv).",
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
            {"date": "Dec 24, 2026 (PM)", "title": "32K Multi-Scale Feature Atlas & Pre-M4 Mechanistic Package", "status": "COMPLETE", "detail": "178-concept ontology + 447 Gemini Neon annotations (Stage 2 + Task 1 circuit deep-dive; 264 verified at r≥0.40/AUROC≥0.75) + 1S0Q/4CHA 3D mapping, in-silico DMS, and locked 16-latent causal panel."},
            {"date": "Dec 24–25, 2026", "title": "Milestone 4 (Gate F) Causal Interventions & AR Frontier", "status": "PARTIAL", "detail": "C1 Invariants PASS (0.0 TF & B=1 KV-cache); C2 Teacher-Forced PASS (13/16 targets beat random & orth, Gly193 +0.637 at 152× BG selectivity); C3 AR Frontier PARTIAL (Gly193 -8σ/-12σ bipolar control PASS; Cys191-220 & D189 rewriting FAIL)."},
            {"date": "Dec 25, 2026 (PM)", "title": "Milestone 5 — AF3 3D Structural Geometry Validation (Gly193)", "status": "COMPLETE", "detail": "84 MSA-only AlphaFold 3 folds across P00760, P00766, O19045, P25155 confirm selective oxyanion-hole disruption under Target -8σ (193 N–195 N 6.10 Å vs 4.23 Å orth, perm p=0.0014; local pLDDT 45.4 vs 71.9) with preserved global S1A scaffold fold.", "href": "/features/22583#structural-validation"},
            {"date": "Dec 25–26, 2026", "title": "Milestone 5B — Val213 z[6413] Gated Frontier & AF3 Replication", "status": "COMPLETE", "detail": "Stage 1 PASS with inverted bipolar SWG control (Target -8σ 75.5% vs 43.2% orth, p=1.52e-10, ΔNLL_suffix=+0.006; +12σ 39.6% vs 62.0%, p=1.68e-5); Stage 2 (84 AF3 folds at ±8σ) shows sub-Ångström SWG216 strand tightening (0.120 vs 0.187 Å, p=0.0288) with preserved β-barrel & Cys191–Cys220 disulfide.", "href": "/features/6413#structural-validation"},
            {"date": "Dec 26, 2026 (AM)", "title": "Milestones 5C & 5D — Single-Layer L6 Causal Boundaries", "status": "COMPLETE", "detail": "PGVYTK z[24707] failed strict orthogonal gate (+12σ p_orth=0.0341; AF3 skipped); 4-latent L6 S1-pocket diagnostic (0/8 passed, all D189 p_orth ≥ 0.307) validated decay_tau=8 fluency gains while closing single-layer L6 S1-pocket specificity steering.", "href": "/features/24707#milestone5c-frontier"},
            {"date": "Dec 26, 2026 (PM)", "title": "Phase 2A–2B-AF3 — Layer 4 TopKSAE & L4 + L6 Circuit Synergy (52 Folds)", "status": "PASS", "detail": "Matched Layer 4 TopKSAE (R²=0.9681, 100.26% CE recovered, 0.043% dead) + balanced L4→L6 attribution unlocked L4+L6 (+4σ,+4σ) dual-layer steering (D189 60.4%→37.0% vs Orth 60.4%, p=6.44e-6; Chym189 9.9%→25.0%). 52 AF3 folds (220 total) confirm intact triad/oxyanion hole on 10/13 clean switches; ready for final_cohort.csv.", "href": "/validation#phase2b-synergy"},
        ],
        "discrepancies": discrepancies,
        "unavailable_artifacts": [
            "Full 32,768 × 8,022 per-residue activation tensors remain local GPU memmaps and are not loaded into the browser; per-residue heatmaps are available for all 447 Gemini Neon annotated latents (431 Stage 2 + 16 Pre-M4 Task 1 circuit latents) across recorded non-reserved proteins.",
            "Per-protein raw sequences from the 368-protein reserved confirmation cohort (final_cohort.csv / 726 sequences) are intentionally excluded; only canonical aggregated Gate W summaries are displayed.",
            "3D structures resolve dynamically via zero-disk server APIs: /api/structures/[accession] (AlphaFold DB / RCSB PDB) and /api/milestone5/structures/[structureId] (read-only allowlisted local AF3 .cif files under results/20261225/milestone5_gly193_af3/; zero .cif/.pdb files written inside dashboard/).",
            "Single-latent Layer 6 autoregressive S1-pocket D189 reprogramming did not clear matched orthogonal controls; multi-layer (L4+L6) compositional steering remains future work.",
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
