"""Dictionary-wide observational biological feature discovery for frozen Trial 140 SAE.

Implements:
- Phase 1: Preflight checkpoint, normalization, alignment, and reserved-cohort validation.
- Phase 2: Explicit VERIFIED_POSITIVE / VERIFIED_NEGATIVE / UNKNOWN annotation contract.
- Phase 3: Memory-efficient streaming top-k activation extraction and sparse accumulation.
- Phase 4: Cluster-aware dictionary-wide association screening (CR1 sandwich SE,
  cluster-block permutation tests, cluster-averaged MWU, BH-FDR across explicit families).
- Phase 5: Multi-category candidate ranking without hard exclusion gates.
- Phase 6: Train-only representation baselines (native 384, PCA, random projections,
  width-matched random TopK-32, and separately identified historical 4K SAE) with paired
  cluster-level bootstrap CIs for AUROC and AUPRC.
- Phase 7: Exploratory candidate feature profiles (0-based hidden-state residue offsets,
  no automatic +1 shift, no catalytic-residue localization claims from sequence labels).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import resource
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import stats as scipy_stats
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

from analysis.fidelity.autoregressive_metrics import clm_residue_mask
from analysis.interpretability.observational_benchmark import bh_preserving_missing
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.models.train_topk_sae import TopKSAE

EXPECTED_TRIAL_140_CHECKPOINT = Path(
    "results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt"
)
EXPECTED_TRIAL_140_SHA256 = (
    "abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15"
)
EXPECTED_NORMALIZATION_PATH = Path("results/20261210/sprint4/data/normalization.pt")
EXPECTED_NORMALIZATION_SHA256 = (
    "6bf6d06cbb50db4d98c10e817ffb5ed2c7ff4870023abf690e64c1eccf078fc5"
)
EXPECTED_RESERVED_COHORT_PATH = Path("results/20261210/sprint4/data/final_cohort.csv")
EXPECTED_DEVELOPMENT_COHORT_PATH = Path(
    "results/20261210/sprint4/data/development_cohort.csv"
)
EXPECTED_S1A_VAL_CSV = Path("data/processed/s1a70/s1a70_val.csv")
EXPECTED_S1A_VAL_RAW_PT = Path("data/embeddings/s1a70_val_layer6_raw.pt")
EXPECTED_S1A_VAL_MEMMAP = Path("data/embeddings_memmap/layer6/s1a70_val_acts.f16.bin")
EXPECTED_S1A_VAL_META = Path("data/embeddings_memmap/layer6/s1a70_val_acts.meta.json")
EXPECTED_S1A_TRAIN_RAW_PT = Path("data/embeddings/s1a70_train_layer6_raw.pt")
EXPECTED_S1A_TRAIN_CSV = Path("data/processed/s1a70/s1a70_train.csv")
EXPECTED_HISTORICAL_4K_CHECKPOINT = Path(
    "results/topk_sae_layer6_d4096_k32_run1/best.pt"
)

# Explicit separation: these IDs belong ONLY to the historical 4,096-D SAE and are never
# treated as candidate IDs in Trial 140.
HISTORICAL_4K_EXCLUDED_REFERENCE_NOTE = (
    "Historical 4,096-D SAE features (1, 727, 1644, 2942, 3228, 3256) are NOT transferable "
    "to the 32,768-D Trial 140 dictionary and are excluded from all candidate lists."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_trial_140_checkpoint(
    checkpoint_path: Path = EXPECTED_TRIAL_140_CHECKPOINT,
    expected_sha256: str = EXPECTED_TRIAL_140_SHA256,
    normalization_path: Path | None = EXPECTED_NORMALIZATION_PATH,
    expected_norm_sha256: str | None = EXPECTED_NORMALIZATION_SHA256,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and cryptographically verify the frozen Trial 140 checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    actual_sha = sha256_file(checkpoint_path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {checkpoint_path}: "
            f"expected {expected_sha256}, got {actual_sha}"
        )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    expected_cfg = {
        "architecture": "topk",
        "d_in": 384,
        "d_sae": 32768,
        "k": 32,
        "seed": 42,
    }
    for key, exp_val in expected_cfg.items():
        if cfg.get(key) != exp_val:
            raise ValueError(
                f"Trial 140 config mismatch on '{key}': expected {exp_val!r}, got {cfg.get(key)!r}"
            )
    if int(ckpt.get("tokens_processed", -1)) != 268435456:
        raise ValueError(
            f"Unexpected tokens_processed={ckpt.get('tokens_processed')} (expected 268435456)"
        )
    if tuple(ckpt["input_mean"].shape) != (384,) or tuple(ckpt["input_std"].shape) != (384,):
        raise ValueError("Invalid Trial 140 input normalization tensor shapes")
    if not (torch.isfinite(ckpt["input_mean"]).all() and torch.isfinite(ckpt["input_std"]).all()):
        raise ValueError("Nonfinite Trial 140 normalization tensors")
    if (ckpt["input_std"] <= 0).any():
        raise ValueError("Nonpositive Trial 140 input_std encountered")

    norm_verified = False
    norm_actual_sha = None
    if normalization_path is not None and Path(normalization_path).is_file():
        norm_actual_sha = sha256_file(Path(normalization_path))
        if expected_norm_sha256 and norm_actual_sha != expected_norm_sha256:
            raise ValueError(
                f"Normalization SHA-256 mismatch: expected {expected_norm_sha256}, got {norm_actual_sha}"
            )
        norm_pt = torch.load(normalization_path, map_location="cpu", weights_only=False)
        if not (
            torch.equal(ckpt["input_mean"], norm_pt["input_mean"])
            and torch.equal(ckpt["input_std"], norm_pt["input_std"])
        ):
            raise ValueError("Trial 140 checkpoint normalization tensors differ from normalization.pt")
        norm_verified = True

    info = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": actual_sha,
        "architecture": cfg["architecture"],
        "d_in": int(cfg["d_in"]),
        "d_sae": int(cfg["d_sae"]),
        "k": int(cfg["k"]),
        "seed": int(cfg["seed"]),
        "data_seed": int(cfg.get("data_seed", -1)),
        "tokens_processed": int(ckpt["tokens_processed"]),
        "step": int(ckpt.get("step", -1)),
        "backbone_fingerprint": ckpt.get("backbone_fingerprint"),
        "protocol_hash": ckpt.get("protocol_hash"),
        "normalization_path": str(normalization_path) if normalization_path else None,
        "normalization_sha256": norm_actual_sha,
        "normalization_matches_checkpoint": norm_verified,
        "historical_4k_separation_note": HISTORICAL_4K_EXCLUDED_REFERENCE_NOTE,
    }
    return ckpt, info


def validate_sequence_alignment_and_boundaries(
    val_df: pd.DataFrame,
    raw_pt: dict[str, Any],
    memmap_path: Path | None = None,
    meta_path: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify exact unpadded forward-CLM (BOS, 1, AA..., 2, EOS) token boundaries."""
    if int(raw_pt.get("hidden_index", -1)) != 6:
        raise ValueError(f"Expected hidden_index=6, got {raw_pt.get('hidden_index')}")
    lengths_aa = val_df["sequence"].str.len().to_numpy(dtype=np.int64)
    lengths_pt = raw_pt["lengths"].numpy().astype(np.int64)
    if len(val_df) != len(lengths_pt):
        raise ValueError(f"Row count mismatch: csv={len(val_df)} vs raw_pt={len(lengths_pt)}")
    if not np.array_equal(lengths_pt, lengths_aa + 4):
        raise ValueError("Cached token lengths do not satisfy forward-CLM contract AA + 4")

    offsets = np.r_[0, np.cumsum(lengths_pt)]
    n_total_tokens = int(raw_pt["activations"].shape[0])
    if int(offsets[-1]) != n_total_tokens:
        raise ValueError(f"Cumulative length {offsets[-1]} != activations rows {n_total_tokens}")
    if int(raw_pt["activations"].shape[1]) != 384:
        raise ValueError(f"Expected activation dim 384, got {raw_pt['activations'].shape[1]}")

    seq_ids = raw_pt["sequence_ids"].numpy()
    tok_pos = raw_pt["token_positions"].numpy()
    # Vectorized verification of contiguous sequence_ids and monotonic token_positions 0..L+3
    expected_seq_ids = np.repeat(np.arange(len(val_df), dtype=np.int64), lengths_pt)
    if not np.array_equal(seq_ids, expected_seq_ids):
        raise ValueError("sequence_ids are not contiguous 0..N-1 matching CSV row order")
    starts_per_tok = np.repeat(offsets[:-1], lengths_pt)
    expected_tok_pos = np.arange(n_total_tokens, dtype=np.int64) - starts_per_tok
    if not np.array_equal(tok_pos, expected_tok_pos):
        raise ValueError("token_positions do not match 0..(L+3) per sequence")

    # Verify residue mask contract on representative sequences
    for sid in [0, len(val_df) // 2, len(val_df) - 1]:
        a, b = int(offsets[sid]), int(offsets[sid + 1])
        pos_t = torch.from_numpy(tok_pos[a:b])
        mask = clm_residue_mask(pos_t, int(lengths_aa[sid]))
        if int(mask.sum().item()) != int(lengths_aa[sid]):
            raise ValueError(f"clm_residue_mask count mismatch on seq {sid}")
        if bool(mask[:2].any()) or bool(mask[-2:].any()):
            raise ValueError(f"Special tokens leaked into residue mask on seq {sid}")

    memmap_identical = None
    memmap_meta = None
    if meta_path is not None and Path(meta_path).is_file():
        memmap_meta = json.loads(Path(meta_path).read_text())
        if tuple(memmap_meta.get("shape", ())) != (n_total_tokens, 384):
            raise ValueError(f"Memmap meta shape mismatch: {memmap_meta.get('shape')}")
    if memmap_path is not None and Path(memmap_path).is_file():
        mm = np.memmap(memmap_path, dtype=np.float16, mode="r", shape=(n_total_tokens, 384))
        # Spot-check start, middle, end chunks + full equality check
        memmap_identical = bool(np.array_equal(mm, raw_pt["activations"].numpy()))
        if not memmap_identical:
            raise ValueError("Flattened memmap differs from raw_pt activations")

    report = {
        "n_sequences_total": int(len(val_df)),
        "n_total_tokens_with_specials": n_total_tokens,
        "n_residue_tokens_total": int(lengths_aa.sum()),
        "n_special_tokens_excluded_total": int(4 * len(val_df)),
        "hidden_index": int(raw_pt["hidden_index"]),
        "model_name": str(raw_pt.get("model_name")),
        "token_contract": "forward CLM [BOS, 1, AA_0..AA_{L-1}, 2, EOS]; retain [2, L+2)",
        "boundary_verification_passed": True,
        "memmap_byte_identical_to_raw_pt": memmap_identical,
        "memmap_preserves_boundaries_alone": False,
        "boundary_source": str(EXPECTED_S1A_VAL_RAW_PT),
        "memmap_meta": memmap_meta,
    }
    return offsets, report


def apply_reserved_cohort_exclusion(
    val_df: pd.DataFrame,
    reserved_df: pd.DataFrame,
    development_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude all sequences sharing accession, sequence, or cluster_id with reserved cohort."""
    res_acc = set(reserved_df["accession"].dropna().astype(str))
    res_seq = set(reserved_df["sequence"].dropna().astype(str))
    res_clu = (
        set(reserved_df["cluster_id"].dropna().astype(str))
        if "cluster_id" in reserved_df.columns
        else set()
    )

    in_acc = val_df["accession"].astype(str).isin(res_acc)
    in_seq = val_df["sequence"].astype(str).isin(res_seq)
    in_clu = val_df["cluster_id"].astype(str).isin(res_clu)
    excluded = in_acc | in_seq | in_clu

    annotated = val_df.copy()
    annotated["source_row_id"] = np.arange(len(annotated), dtype=np.int64)
    annotated["is_reserved_confirmation"] = excluded.to_numpy(dtype=bool)

    if development_df is not None and len(development_df) > 0:
        dev_clu = set(development_df["cluster_id"].dropna().astype(str))
        dev_acc = set(development_df["accession"].dropna().astype(str))
        in_dev = (
            annotated["cluster_id"].astype(str).isin(dev_clu)
            | annotated["accession"].astype(str).isin(dev_acc)
        ) & (~excluded)
    else:
        in_dev = pd.Series(False, index=annotated.index)

    annotated["is_benign_development_overlap"] = in_dev.to_numpy(dtype=bool)
    annotated["data_role"] = np.where(
        excluded,
        "reserved_confirmation_excluded",
        np.where(in_dev, "benign_development_overlap", "s1a_val_primary_eligible"),
    )

    eligible = annotated[~excluded].copy().reset_index(drop=True)
    # Double-check zero leakage
    assert not set(eligible["accession"].astype(str)) & res_acc
    assert not set(eligible["sequence"].astype(str)) & res_seq
    assert not set(eligible["cluster_id"].astype(str)) & res_clu

    summary = {
        "n_total_val_sequences": int(len(val_df)),
        "n_total_val_clusters": int(val_df["cluster_id"].nunique()),
        "n_reserved_matched_by_accession": int(in_acc.sum()),
        "n_reserved_matched_by_sequence": int(in_seq.sum()),
        "n_reserved_matched_by_cluster": int(in_clu.sum()),
        "n_reserved_excluded_sequences": int(excluded.sum()),
        "n_reserved_excluded_clusters": int(annotated.loc[excluded, "cluster_id"].nunique()),
        "n_eligible_sequences": int(len(eligible)),
        "n_eligible_clusters": int(eligible["cluster_id"].nunique()),
        "n_eligible_s1a_sequences": int((eligible["class_label"] == 1).sum()),
        "n_eligible_s1a_clusters": int(
            eligible.loc[eligible["class_label"] == 1, "cluster_id"].nunique()
        ),
        "n_eligible_bg_sequences": int((eligible["class_label"] == 0).sum()),
        "n_eligible_bg_clusters": int(
            eligible.loc[eligible["class_label"] == 0, "cluster_id"].nunique()
        ),
        "n_benign_development_overlap_sequences": int(in_dev.sum()),
        "n_benign_development_overlap_clusters": int(
            annotated.loc[in_dev, "cluster_id"].nunique()
        ),
        "reserved_leakage_verified_zero": True,
    }
    return annotated, summary


@dataclass(frozen=True)
class ConceptSpec:
    concept_id: str
    display_name: str
    concept_type: str  # family | domain | motif | confounder_control
    analysis_tier: str  # primary_verified | secondary_verified_vs_bg | exploratory_within_s1a | exploratory_bg_interpro | unavailable
    hypothesis_family: str
    negative_contract: str
    description: str


def _has_token_id(series: pd.Series, token: str) -> np.ndarray:
    return (
        series.fillna("")
        .astype(str)
        .apply(lambda s: token in {p.strip() for p in s.split(";") if p.strip()})
        .to_numpy(dtype=bool)
    )


def build_annotation_contract(
    annotated_df: pd.DataFrame,
) -> tuple[list[ConceptSpec], dict[str, np.ndarray], pd.DataFrame]:
    """Build strict VERIFIED_POSITIVE / VERIFIED_NEGATIVE / UNKNOWN annotation contract.

    Returns:
      - specs: list of ConceptSpec
      - label_arrays: dict[concept_id -> np.ndarray of str in {'VERIFIED_POSITIVE', 'VERIFIED_NEGATIVE', 'UNKNOWN'}]
        indexed over the ELIGIBLE (non-reserved) sequences only!
      - support_df: full support table across all roles (including reserved excluded counts).
    """
    specs = [
        ConceptSpec(
            concept_id="s1a_class_label",
            display_name="S1A dataset class label",
            concept_type="family",
            analysis_tier="primary_verified",
            hypothesis_family="primary_s1a_family",
            negative_contract="verified_uniprot_reviewed_exclusion",
            description="Dataset S1A positive (IPR001314) vs reviewed length-matched non-S1A background.",
        ),
        ConceptSpec(
            concept_id="ipr001314",
            display_name="IPR001314 (Peptidase S1A family)",
            concept_type="family",
            analysis_tier="primary_verified",
            hypothesis_family="primary_s1a_family",
            negative_contract="verified_uniprot_reviewed_exclusion",
            description="InterPro IPR001314 cross-reference (100% co-extensive with s1a_class_label in s1a70_val).",
        ),
        ConceptSpec(
            concept_id="s1a_reviewed_only",
            display_name="S1A vs BG (Swiss-Prot reviewed only)",
            concept_type="confounder_control",
            analysis_tier="primary_verified",
            hypothesis_family="confounder_controls",
            negative_contract="verified_uniprot_reviewed_exclusion",
            description="Controls for Swiss-Prot vs TrEMBL confounder (excludes 2,919 unreviewed S1A entries as UNKNOWN).",
        ),
        ConceptSpec(
            concept_id="pf00089",
            display_name="PF00089 (Trypsin Pfam domain)",
            concept_type="domain",
            analysis_tier="unavailable",
            hypothesis_family="unavailable",
            negative_contract="background_query_excluded_only_no_positive_column",
            description="Pfam PF00089 not independently recorded in interpro_ids/prosite_ids; 0 annotated positives.",
        ),
        ConceptSpec(
            concept_id="ps00134_vs_verified_bg",
            display_name="PS00134 His active-site motif vs verified BG",
            concept_type="motif",
            analysis_tier="secondary_verified_vs_bg",
            hypothesis_family="secondary_prosite_vs_bg",
            negative_contract="verified_uniprot_reviewed_exclusion_unknown_s1a_excluded",
            description="S1A PS00134+ vs reviewed BG; S1A entries lacking PS00134 xref coded UNKNOWN (excluded).",
        ),
        ConceptSpec(
            concept_id="ps00135_vs_verified_bg",
            display_name="PS00135 Ser active-site motif vs verified BG",
            concept_type="motif",
            analysis_tier="secondary_verified_vs_bg",
            hypothesis_family="secondary_prosite_vs_bg",
            negative_contract="verified_uniprot_reviewed_exclusion_unknown_s1a_excluded",
            description="S1A PS00135+ vs reviewed BG; S1A entries lacking PS00135 xref coded UNKNOWN (excluded).",
        ),
        ConceptSpec(
            concept_id="both_prosite_motifs_vs_verified_bg",
            display_name="Both PS00134+PS00135 motifs vs verified BG",
            concept_type="motif",
            analysis_tier="secondary_verified_vs_bg",
            hypothesis_family="secondary_prosite_vs_bg",
            negative_contract="verified_uniprot_reviewed_exclusion_unknown_s1a_excluded",
            description="S1A entries carrying both PROSITE catalytic motifs vs reviewed BG; unannotated S1A coded UNKNOWN.",
        ),
        ConceptSpec(
            concept_id="within_s1a_ps00134",
            display_name="Within-S1A PS00134 (annotated vs unannotated)",
            concept_type="motif",
            analysis_tier="exploratory_within_s1a",
            hypothesis_family="exploratory_within_s1a_motifs",
            negative_contract="exploratory_annotation_absence_only",
            description="EXPLORATORY: Within S1A only, PS00134 xref present vs absent (absence is NOT verified biological absence).",
        ),
        ConceptSpec(
            concept_id="within_s1a_ps00135",
            display_name="Within-S1A PS00135 (annotated vs unannotated)",
            concept_type="motif",
            analysis_tier="exploratory_within_s1a",
            hypothesis_family="exploratory_within_s1a_motifs",
            negative_contract="exploratory_annotation_absence_only",
            description="EXPLORATORY: Within S1A only, PS00135 xref present vs absent (absence is NOT verified biological absence).",
        ),
        ConceptSpec(
            concept_id="within_s1a_both_motifs",
            display_name="Within-S1A both motifs (annotated vs unannotated)",
            concept_type="motif",
            analysis_tier="exploratory_within_s1a",
            hypothesis_family="exploratory_within_s1a_motifs",
            negative_contract="exploratory_annotation_absence_only",
            description="EXPLORATORY: Within S1A only, both PS00134 & PS00135 present vs not both.",
        ),
        ConceptSpec(
            concept_id="within_s1a_ipr050127",
            display_name="Within-S1A IPR050127 (subfamily annotation)",
            concept_type="family",
            analysis_tier="exploratory_within_s1a",
            hypothesis_family="exploratory_within_s1a_subfamilies",
            negative_contract="exploratory_annotation_absence_only",
            description="EXPLORATORY: Within S1A only, InterPro IPR050127 present vs absent.",
        ),
        ConceptSpec(
            concept_id="within_s1a_ipr050430",
            display_name="Within-S1A IPR050430 (subfamily annotation)",
            concept_type="family",
            analysis_tier="exploratory_within_s1a",
            hypothesis_family="exploratory_within_s1a_subfamilies",
            negative_contract="exploratory_annotation_absence_only",
            description="EXPLORATORY: Within S1A only, InterPro IPR050430 present vs absent.",
        ),
        ConceptSpec(
            concept_id="within_s1a_ipr051487",
            display_name="Within-S1A IPR051487 (subfamily annotation)",
            concept_type="family",
            analysis_tier="exploratory_within_s1a",
            hypothesis_family="exploratory_within_s1a_subfamilies",
            negative_contract="exploratory_annotation_absence_only",
            description="EXPLORATORY: Within S1A only, InterPro IPR051487 present vs absent.",
        ),
        ConceptSpec(
            concept_id="bg_ipr027417",
            display_name="Background IPR027417 (P-loop NTPase)",
            concept_type="domain",
            analysis_tier="exploratory_bg_interpro",
            hypothesis_family="exploratory_bg_domains",
            negative_contract="exploratory_reviewed_bg_absence",
            description="EXPLORATORY: Within reviewed non-S1A background only, IPR027417 vs other reviewed BG.",
        ),
        ConceptSpec(
            concept_id="bg_ipr036291",
            display_name="Background IPR036291 (NAD(P)-binding domain)",
            concept_type="domain",
            analysis_tier="exploratory_bg_interpro",
            hypothesis_family="exploratory_bg_domains",
            negative_contract="exploratory_reviewed_bg_absence",
            description="EXPLORATORY: Within reviewed non-S1A background only, IPR036291 vs other reviewed BG.",
        ),
        ConceptSpec(
            concept_id="bg_ipr029063",
            display_name="Background IPR029063 (SAM methyltransferase)",
            concept_type="domain",
            analysis_tier="exploratory_bg_interpro",
            hypothesis_family="exploratory_bg_domains",
            negative_contract="exploratory_reviewed_bg_absence",
            description="EXPLORATORY: Within reviewed non-S1A background only, IPR029063 vs other reviewed BG.",
        ),
        ConceptSpec(
            concept_id="bg_ipr013785",
            display_name="Background IPR013785 (Aldolase TIM barrel)",
            concept_type="domain",
            analysis_tier="exploratory_bg_interpro",
            hypothesis_family="exploratory_bg_domains",
            negative_contract="exploratory_reviewed_bg_absence",
            description="EXPLORATORY: Within reviewed non-S1A background only, IPR013785 vs other reviewed BG.",
        ),
    ]

    def _compute_states(df: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(df)
        is_s1a = (df["class_label"].to_numpy() == 1)
        is_bg = (df["class_label"].to_numpy() == 0)
        is_rev = df["reviewed"].astype(bool).to_numpy()
        has_ipr = df["has_ipr001314"].astype(bool).to_numpy()
        has_ps134 = df["has_ps00134"].astype(bool).to_numpy()
        has_ps135 = df["has_ps00135"].astype(bool).to_numpy()
        has_both = df["has_both_catalytic_motifs"].astype(bool).to_numpy()

        def mk(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
            if (pos & neg).any():
                raise ValueError("Conflicting positive and negative annotations")
            out = np.full(n, "UNKNOWN", dtype=object)
            out[pos] = "VERIFIED_POSITIVE"
            out[neg] = "VERIFIED_NEGATIVE"
            return out

        def mk_exploratory_within(pos: np.ndarray, comp: np.ndarray) -> np.ndarray:
            if (pos & comp).any():
                raise ValueError("Conflicting exploratory groups")
            out = np.full(n, "UNKNOWN", dtype=object)
            out[pos] = "VERIFIED_POSITIVE"
            out[comp] = "UNANNOTATED_COMPARATOR"
            return out

        states: dict[str, np.ndarray] = {}
        states["s1a_class_label"] = mk(is_s1a, is_bg)
        states["ipr001314"] = mk(has_ipr, is_bg & (~has_ipr))
        states["s1a_reviewed_only"] = mk(is_s1a & is_rev, is_bg & is_rev)
        states["pf00089"] = mk(np.zeros(n, dtype=bool), is_bg)
        states["ps00134_vs_verified_bg"] = mk(is_s1a & has_ps134, is_bg)
        states["ps00135_vs_verified_bg"] = mk(is_s1a & has_ps135, is_bg)
        states["both_prosite_motifs_vs_verified_bg"] = mk(is_s1a & has_both, is_bg)
        # Exploratory within-S1A (absence is explicitly UNANNOTATED_COMPARATOR, not VERIFIED_NEGATIVE!)
        states["within_s1a_ps00134"] = mk_exploratory_within(is_s1a & has_ps134, is_s1a & (~has_ps134))
        states["within_s1a_ps00135"] = mk_exploratory_within(is_s1a & has_ps135, is_s1a & (~has_ps135))
        states["within_s1a_both_motifs"] = mk_exploratory_within(is_s1a & has_both, is_s1a & (~has_both))
        for cid, tok in [
            ("within_s1a_ipr050127", "IPR050127"),
            ("within_s1a_ipr050430", "IPR050430"),
            ("within_s1a_ipr051487", "IPR051487"),
        ]:
            hit = _has_token_id(df["interpro_ids"], tok)
            states[cid] = mk_exploratory_within(is_s1a & hit, is_s1a & (~hit))
        for cid, tok in [
            ("bg_ipr027417", "IPR027417"),
            ("bg_ipr036291", "IPR036291"),
            ("bg_ipr029063", "IPR029063"),
            ("bg_ipr013785", "IPR013785"),
        ]:
            hit = _has_token_id(df["interpro_ids"], tok)
            states[cid] = mk_exploratory_within(is_bg & hit, is_bg & (~hit))
        return states

    full_states = _compute_states(annotated_df)
    eligible_mask = ~annotated_df["is_reserved_confirmation"].to_numpy(dtype=bool)
    eligible_states = {cid: arr[eligible_mask] for cid, arr in full_states.items()}

    # Build annotation_support.csv across all data roles + eligible aggregate
    rows: list[dict[str, Any]] = []
    role_masks = {
        "eligible_non_reserved_all": eligible_mask,
        "s1a_val_primary_eligible": annotated_df["data_role"].to_numpy() == "s1a_val_primary_eligible",
        "benign_development_overlap": annotated_df["data_role"].to_numpy() == "benign_development_overlap",
        "reserved_confirmation_excluded": annotated_df["data_role"].to_numpy() == "reserved_confirmation_excluded",
    }
    for spec in specs:
        st = full_states[spec.concept_id]
        for role_name, rmask in role_masks.items():
            sub_df = annotated_df.loc[rmask]
            sub_st = st[rmask]
            for state_val in [
                "VERIFIED_POSITIVE",
                "VERIFIED_NEGATIVE",
                "UNANNOTATED_COMPARATOR",
                "UNKNOWN",
            ]:
                sm = sub_st == state_val
                if not sm.any() and state_val == "UNANNOTATED_COMPARATOR":
                    continue
                rows.append(
                    {
                        "concept_id": spec.concept_id,
                        "display_name": spec.display_name,
                        "concept_type": spec.concept_type,
                        "analysis_tier": spec.analysis_tier,
                        "hypothesis_family": spec.hypothesis_family,
                        "negative_contract": spec.negative_contract,
                        "data_role": role_name,
                        "annotation_state": state_val,
                        "n_sequences": int(sm.sum()),
                        "n_clusters": int(sub_df.loc[sm, "cluster_id"].nunique()) if sm.any() else 0,
                        "formal_test_eligible": bool(
                            spec.analysis_tier in {"primary_verified", "secondary_verified_vs_bg"}
                        ),
                    }
                )
    return specs, eligible_states, pd.DataFrame(rows)


def extract_dictionary_activations_streaming(
    eligible_df: pd.DataFrame,
    raw_pt: dict[str, Any],
    offsets: np.ndarray,
    ckpt: dict[str, Any],
    device: str = "cpu",
    token_batch_size: int = 16384,
    num_threads: int = 32,
) -> tuple[dict[str, sp.csr_matrix], pd.DataFrame, dict[str, Any]]:
    """Stream eligible residue activations through frozen Trial 140 SAE without dense [T, 32768].

    Returns:
      - sparse_mats: dict of scipy.sparse.csr_matrix (shape [N_seq, 32768]):
          max_act, sum_act, mean_act_incl_zeros, active_count, frac_active_tokens,
          mean_nonzero_act, binary_firing, top3_mean_act, argmax_pos_plus1
          (argmax_pos_plus1 stores (0-based residue index + 1) so 0 means inactive; NO +1 biological shift!)
      - latent_summary_df: per-latent global statistics across all 32,768 latents.
      - runtime_stats: wall time, peak RSS, throughput, device.
    """
    t0 = time.perf_counter()
    if device == "cpu":
        torch.set_num_threads(num_threads)

    sae = build_screening_sae(ckpt["config"]).to(device).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    mean = ckpt["input_mean"].to(device=device, dtype=torch.float32)
    std = ckpt["input_std"].to(device=device, dtype=torch.float32)
    d_sae = int(ckpt["config"]["d_sae"])
    k = int(ckpt["config"]["k"])

    n_seq = len(eligible_df)
    src_ids = eligible_df["source_row_id"].to_numpy(dtype=np.int64)
    seq_lengths = eligible_df["sequence"].str.len().to_numpy(dtype=np.int64)
    raw_acts = raw_pt["activations"]

    # Global latent accumulators (small: 32,768 entries each)
    global_tok_count = np.zeros(d_sae, dtype=np.int64)
    global_mass = np.zeros(d_sae, dtype=np.float64)
    global_max = np.zeros(d_sae, dtype=np.float32)
    pos_decile_mass = np.zeros((10, d_sae), dtype=np.float64)
    pos_decile_count = np.zeros((10, d_sae), dtype=np.int64)
    rel_pos_sum = np.zeros(d_sae, dtype=np.float64)
    rel_pos_sq_sum = np.zeros(d_sae, dtype=np.float64)

    # Sparse CSR builders across sequences
    indptr = np.zeros(n_seq + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    max_chunks: list[np.ndarray] = []
    sum_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []
    mean_chunks: list[np.ndarray] = []
    frac_chunks: list[np.ndarray] = []
    mnz_chunks: list[np.ndarray] = []
    top3_chunks: list[np.ndarray] = []
    argp1_chunks: list[np.ndarray] = []

    total_residue_tokens = 0
    seq_cursor = 0
    with torch.inference_mode():
        while seq_cursor < n_seq:
            # Pack whole sequences into a batch up to token_batch_size
            batch_sids = []
            batch_lens = []
            batch_slices = []
            batch_toks = 0
            while seq_cursor < n_seq:
                L = int(seq_lengths[seq_cursor])
                if batch_toks > 0 and batch_toks + L > token_batch_size:
                    break
                sid = int(src_ids[seq_cursor])
                a = int(offsets[sid]) + 2
                b = a + L
                batch_slices.append(raw_acts[a:b])
                batch_sids.append(seq_cursor)
                batch_lens.append(L)
                batch_toks += L
                seq_cursor += 1

            x_batch = torch.cat(batch_slices, dim=0).to(device=device, dtype=torch.float32)
            x_norm = (x_batch - mean) / std
            pre = sae.encode_pre(x_norm)
            z_relu = torch.relu(pre)
            topk_vals, topk_idx = torch.topk(z_relu, k=k, dim=-1)
            # Transfer ONLY sparse [B, k] arrays back to CPU
            vals_np = topk_vals.cpu().numpy()  # float32 [B, 32]
            idx_np = topk_idx.cpu().numpy().astype(np.int32)  # int32 [B, 32]
            if not np.isfinite(vals_np).all() or (vals_np < 0).any():
                raise ValueError("Nonfinite or negative SAE activations detected")

            tok_offset = 0
            for local_i, L in zip(batch_sids, batch_lens):
                v_seq = vals_np[tok_offset : tok_offset + L]  # [L, k]
                i_seq = idx_np[tok_offset : tok_offset + L]  # [L, k]
                tok_offset += L
                total_residue_tokens += L

                # Positive firing entries only (topk_vals can contain 0 if <k pre-acts are positive)
                pos_mask = v_seq > 0.0
                tok_r, _ = np.nonzero(pos_mask)
                if tok_r.size == 0:
                    indptr[local_i + 1] = indptr[local_i]
                    continue

                f_flat = i_seq[pos_mask]
                v_flat = v_seq[pos_mask]
                # Sort by (latent_id, -val, tok_r) for deterministic argmax (earliest residue on tie) & top3
                order = np.lexsort((tok_r, -v_flat, f_flat))
                f_sorted = f_flat[order]
                v_sorted = v_flat[order]
                p_sorted = tok_r[order]

                # Global updates
                np.add.at(global_tok_count, f_sorted, 1)
                np.add.at(global_mass, f_sorted, v_sorted.astype(np.float64))
                rel_pos = p_sorted.astype(np.float64) / max(L - 1, 1)
                np.add.at(rel_pos_sum, f_sorted, rel_pos)
                np.add.at(rel_pos_sq_sum, f_sorted, rel_pos * rel_pos)
                deciles = np.minimum((p_sorted * 10) // max(L, 1), 9)
                for bn in range(10):
                    bm = deciles == bn
                    if bm.any():
                        fb = f_sorted[bm]
                        np.add.at(pos_decile_mass[bn], fb, v_sorted[bm].astype(np.float64))
                        np.add.at(pos_decile_count[bn], fb, 1)

                # Group by unique latent in this sequence
                uniq_f, start_idx, counts = np.unique(
                    f_sorted, return_index=True, return_counts=True
                )
                # Because sorted by -v_sorted within each latent, start_idx IS the max & earliest argmax!
                max_v = v_sorted[start_idx]
                argmax_p = p_sorted[start_idx]
                sum_v = np.add.reduceat(v_sorted.astype(np.float64), start_idx).astype(np.float32)

                # Robust top-3 mean activation (sum of largest up to 3 active tokens / 3.0)
                # Offset of each element within its latent group:
                grp_pos = np.arange(len(f_sorted)) - np.repeat(start_idx, counts)
                top3_mask = grp_pos < 3
                # Reduceat over top3 entries per group
                top3_counts = np.minimum(counts, 3)
                top3_starts = np.r_[0, np.cumsum(top3_counts)[:-1]]
                top3_sum = np.add.reduceat(
                    v_sorted[top3_mask].astype(np.float64), top3_starts
                )
                top3_mean = (top3_sum / 3.0).astype(np.float32)

                np.maximum.at(global_max, uniq_f, max_v)

                idx_chunks.append(uniq_f.astype(np.int32))
                max_chunks.append(max_v.astype(np.float32))
                sum_chunks.append(sum_v)
                cnt_chunks.append(counts.astype(np.float32))
                mean_chunks.append((sum_v / float(L)).astype(np.float32))
                frac_chunks.append((counts / float(L)).astype(np.float32))
                mnz_chunks.append((sum_v / counts).astype(np.float32))
                top3_chunks.append(top3_mean)
                argp1_chunks.append((argmax_p + 1).astype(np.int32))
                indptr[local_i + 1] = indptr[local_i] + len(uniq_f)

    indices = np.concatenate(idx_chunks) if idx_chunks else np.empty(0, dtype=np.int32)

    def _mk_csr(chunks: list[np.ndarray], dtype) -> sp.csr_matrix:
        data = np.concatenate(chunks) if chunks else np.empty(0, dtype=dtype)
        return sp.csr_matrix((data, indices.copy(), indptr.copy()), shape=(n_seq, d_sae))

    max_csr = _mk_csr(max_chunks, np.float32)
    sum_csr = _mk_csr(sum_chunks, np.float32)
    cnt_csr = _mk_csr(cnt_chunks, np.float32)
    mean_csr = _mk_csr(mean_chunks, np.float32)
    frac_csr = _mk_csr(frac_chunks, np.float32)
    mnz_csr = _mk_csr(mnz_chunks, np.float32)
    top3_csr = _mk_csr(top3_chunks, np.float32)
    argp1_csr = _mk_csr(argp1_chunks, np.int32)
    bin_csr = sp.csr_matrix(
        (np.ones(len(indices), dtype=np.float32), indices.copy(), indptr.copy()),
        shape=(n_seq, d_sae),
    )

    # Sequence & cluster firing counts via sparse matrix multiply
    seq_fire_count = np.asarray((bin_csr > 0).sum(axis=0)).ravel().astype(np.int64)
    cluster_codes, _ = pd.factorize(eligible_df["cluster_id"].astype(str), sort=True)
    n_clusters = int(cluster_codes.max() + 1) if n_seq > 0 else 0
    C_bin = sp.csr_matrix(
        (np.ones(n_seq, dtype=np.float32), (cluster_codes, np.arange(n_seq))),
        shape=(n_clusters, n_seq),
    )
    cluster_hits = (C_bin @ bin_csr) > 0
    n_activating_clusters = np.asarray(cluster_hits.sum(axis=0)).ravel().astype(np.int64)

    # Check constant features (dead OR identical nonzero value across all sequences)
    max_csc = max_csr.tocsc()
    is_dead = global_tok_count == 0
    is_constant = np.zeros(d_sae, dtype=bool)
    is_constant[is_dead] = True
    # Only possible for a non-dead feature to be constant if seq_fire_count == n_seq and min == max
    full_fire = np.where(seq_fire_count == n_seq)[0]
    for j in full_fire:
        col_vals = max_csc.data[max_csc.indptr[j] : max_csc.indptr[j + 1]]
        if np.ptp(col_vals) == 0.0:
            is_constant[j] = True

    mean_active_mag = np.where(
        global_tok_count > 0,
        global_mass / np.maximum(global_tok_count, 1),
        np.nan,
    )
    mean_rel_pos = np.where(
        global_tok_count > 0,
        rel_pos_sum / np.maximum(global_tok_count, 1),
        np.nan,
    )
    var_rel_pos = np.where(
        global_tok_count > 0,
        np.maximum(rel_pos_sq_sum / np.maximum(global_tok_count, 1) - np.nan_to_num(mean_rel_pos) ** 2, 0.0),
        np.nan,
    )
    std_rel_pos = np.sqrt(var_rel_pos)
    preferred_decile = np.where(
        global_tok_count > 0,
        np.argmax(pos_decile_mass, axis=0),
        -1,
    )

    summary_cols: dict[str, Any] = {
        "latent_id": np.arange(d_sae, dtype=np.int32),
        "global_token_fire_count": global_tok_count,
        "global_token_fire_freq": global_tok_count / float(max(total_residue_tokens, 1)),
        "seq_fire_count": seq_fire_count,
        "seq_fire_freq": seq_fire_count / float(max(n_seq, 1)),
        "n_activating_clusters": n_activating_clusters,
        "cluster_fire_freq": n_activating_clusters / float(max(n_clusters, 1)),
        "total_activation_mass": global_mass,
        "mean_active_magnitude": mean_active_mag,
        "max_activation": global_max,
        "is_dead": is_dead,
        "is_constant": is_constant,
        "mean_rel_position": mean_rel_pos,
        "std_rel_position": std_rel_pos,
        "preferred_position_decile": preferred_decile,
    }
    for bn in range(10):
        summary_cols[f"pos_decile_{bn}_mass_frac"] = np.where(
            global_mass > 0, pos_decile_mass[bn] / np.maximum(global_mass, 1e-12), np.nan
        )
        summary_cols[f"pos_decile_{bn}_fire_count"] = pos_decile_count[bn]
    latent_summary_df = pd.DataFrame(summary_cols)

    wall_s = time.perf_counter() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    runtime_stats = {
        "device": device,
        "num_threads": num_threads if device == "cpu" else None,
        "token_batch_size": token_batch_size,
        "n_sequences_screened": int(n_seq),
        "n_clusters_screened": int(n_clusters),
        "n_residue_tokens_screened": int(total_residue_tokens),
        "n_latents_total": int(d_sae),
        "n_active_latents": int((~is_dead).sum()),
        "n_dead_latents": int(is_dead.sum()),
        "n_constant_latents": int(is_constant.sum()),
        "sparse_nnz_seq_latent": int(len(indices)),
        "wall_seconds": round(wall_s, 3),
        "tokens_per_second": round(total_residue_tokens / max(wall_s, 1e-9), 1),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }

    sparse_mats = {
        "max_act": max_csr,
        "sum_act": sum_csr,
        "mean_act_incl_zeros": mean_csr,
        "active_count": cnt_csr,
        "frac_active_tokens": frac_csr,
        "mean_nonzero_act": mnz_csr,
        "binary_firing": bin_csr,
        "top3_mean_act": top3_csr,
        "argmax_pos_plus1": argp1_csr,
    }
    return sparse_mats, latent_summary_df, runtime_stats


def validate_streaming_against_dense_reference(
    eligible_df: pd.DataFrame,
    raw_pt: dict[str, Any],
    offsets: np.ndarray,
    ckpt: dict[str, Any],
    n_ref_seqs: int = 8,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Independently compute dense SAE forward pass on n_ref_seqs and verify exact equivalence."""
    sub_df = eligible_df.iloc[:n_ref_seqs].copy().reset_index(drop=True)
    sparse_mats, latent_summary, _ = extract_dictionary_activations_streaming(
        sub_df, raw_pt, offsets, ckpt, device="cpu", token_batch_size=1024, num_threads=4
    )

    sae = build_screening_sae(ckpt["config"]).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    mean = ckpt["input_mean"].float()
    std = ckpt["input_std"].float()
    d_sae = int(ckpt["config"]["d_sae"])

    ref_max = np.zeros((n_ref_seqs, d_sae), dtype=np.float32)
    ref_mean = np.zeros((n_ref_seqs, d_sae), dtype=np.float32)
    ref_cnt = np.zeros((n_ref_seqs, d_sae), dtype=np.float32)
    ref_mnz = np.zeros((n_ref_seqs, d_sae), dtype=np.float32)
    ref_top3 = np.zeros((n_ref_seqs, d_sae), dtype=np.float32)
    ref_argp1 = np.zeros((n_ref_seqs, d_sae), dtype=np.int32)
    ref_global_cnt = np.zeros(d_sae, dtype=np.int64)
    ref_global_mass = np.zeros(d_sae, dtype=np.float64)

    with torch.inference_mode():
        for i in range(n_ref_seqs):
            sid = int(sub_df.iloc[i]["source_row_id"])
            L = len(sub_df.iloc[i]["sequence"])
            a = int(offsets[sid]) + 2
            x = raw_pt["activations"][a : a + L].float()
            z = sae((x - mean) / std)["z"].numpy()  # [L, d_sae]
            active = z > 0.0
            cnt = active.sum(axis=0)
            s = z.sum(axis=0, dtype=np.float64)
            mx = z.max(axis=0)
            ref_max[i] = mx
            ref_mean[i] = (s / L).astype(np.float32)
            ref_cnt[i] = cnt.astype(np.float32)
            ref_mnz[i] = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0).astype(np.float32)
            # Top-3 mean
            z_sorted = np.sort(z, axis=0)
            ref_top3[i] = (z_sorted[-3:, :].sum(axis=0) / 3.0).astype(np.float32)
            ref_argp1[i] = np.where(cnt > 0, np.argmax(z, axis=0) + 1, 0).astype(np.int32)
            ref_global_cnt += cnt
            ref_global_mass += s

    diffs = {
        "max_act_max_abs_diff": float(np.max(np.abs(sparse_mats["max_act"].toarray() - ref_max))),
        "mean_act_max_abs_diff": float(
            np.max(np.abs(sparse_mats["mean_act_incl_zeros"].toarray() - ref_mean))
        ),
        "active_count_max_abs_diff": float(
            np.max(np.abs(sparse_mats["active_count"].toarray() - ref_cnt))
        ),
        "mean_nonzero_max_abs_diff": float(
            np.max(np.abs(sparse_mats["mean_nonzero_act"].toarray() - ref_mnz))
        ),
        "top3_mean_max_abs_diff": float(
            np.max(np.abs(sparse_mats["top3_mean_act"].toarray() - ref_top3))
        ),
        "argmax_exact_match": bool(
            np.array_equal(sparse_mats["argmax_pos_plus1"].toarray(), ref_argp1)
        ),
        "global_count_exact_match": bool(
            np.array_equal(latent_summary["global_token_fire_count"].to_numpy(), ref_global_cnt)
        ),
        "global_mass_max_abs_diff": float(
            np.max(np.abs(latent_summary["total_activation_mass"].to_numpy() - ref_global_mass))
        ),
    }
    for k_name, v in diffs.items():
        if isinstance(v, bool):
            assert v, f"Streaming validation failed on {k_name}"
        else:
            assert v <= atol, f"Streaming validation exceeded atol={atol} on {k_name}: {v}"
    return {"n_reference_sequences": n_ref_seqs, "passed": True, **diffs}


def _sparse_exact_auroc_auprc(
    X_csc: sp.csc_matrix, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-adjusted AUROC and average-precision AUPRC for all columns of a nonnegative CSC matrix.

    Matches sklearn.metrics.roc_auc_score and sklearn.metrics.average_precision_score identically.
    """
    n_seq, n_feat = X_csc.shape
    y = np.asarray(y, dtype=np.int8)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    auroc = np.full(n_feat, np.nan, dtype=np.float64)
    auprc = np.full(n_feat, np.nan, dtype=np.float64)
    if n_pos == 0 or n_neg == 0:
        return auroc, auprc

    prevalence = n_pos / float(n_seq)
    indptr = X_csc.indptr
    indices = X_csc.indices
    data = X_csc.data
    denom_roc = float(n_pos) * float(n_neg)

    for j in range(n_feat):
        a, b = indptr[j], indptr[j + 1]
        if a == b:
            # Constant 0 vector
            auroc[j] = 0.5
            auprc[j] = prevalence
            continue
        vals = data[a:b]
        rows = indices[a:b]
        ys = y[rows]
        n_nz = len(vals)
        n_zero = n_seq - n_nz
        nz_pos = int(ys.sum())
        nz_neg = n_nz - nz_pos
        zero_pos = n_pos - nz_pos
        zero_neg = n_neg - nz_neg

        if n_zero == 0 and np.ptp(vals) == 0.0:
            auroc[j] = 0.5
            auprc[j] = prevalence
            continue

        # Sort descending by score value
        order = np.argsort(-vals, kind="mergesort")
        v_s = vals[order]
        y_s = ys[order]

        # Group tied values among nonzeros
        change = np.empty(n_nz, dtype=bool)
        change[0] = True
        if n_nz > 1:
            change[1:] = v_s[1:] != v_s[:-1]
        starts = np.nonzero(change)[0]
        ends = np.r_[starts[1:], n_nz]

        # Compute exact TP and FP at each distinct threshold (matching sklearn AP & ROC)
        cum_pos = np.cumsum(y_s, dtype=np.int64)
        tp_end = cum_pos[ends - 1]
        tot_end = ends
        fp_end = tot_end - tp_end
        tp_prev = np.r_[0, tp_end[:-1]]
        fp_prev = np.r_[0, fp_end[:-1]]
        delta_tp = tp_end - tp_prev
        delta_fp = fp_end - fp_prev

        # Exact ROC area (trapezoidal across tied blocks + zero block)
        # Area of trapezoid from (fp_prev, tp_prev) to (fp_end, tp_end): delta_fp * (tp_prev + tp_end) / 2
        roc_num = float(np.sum(delta_fp * (tp_prev + tp_end)) * 0.5)
        if n_zero > 0:
            # Final zero-tie block transitions from (nz_neg, nz_pos) to (n_neg, n_pos)
            roc_num += zero_neg * (nz_pos + n_pos) * 0.5
        auroc[j] = roc_num / denom_roc

        # Exact sklearn average_precision_score: sum_k (R_k - R_{k-1}) * P_k over distinct thresholds
        ap = float(np.sum((delta_tp / float(n_pos)) * (tp_end / tot_end.astype(np.float64))))
        if zero_pos > 0:
            ap += (zero_pos / float(n_pos)) * (n_pos / float(n_seq))
        auprc[j] = ap

    return auroc, auprc


def cluster_robust_cr1_tests(
    X_csr: sp.csr_matrix,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    col_chunk: int = 4096,
) -> dict[str, np.ndarray]:
    """Vectorized Liang-Zeger / CR1 cluster-robust difference-in-means t-tests across all latents.

    Mathematically identical to statsmodels OLS(x, [1, y]).fit(cov_type='cluster', groups=cluster_ids).
    Handles both pure clusters and within-cluster varying annotations.
    """
    n_seq, n_feat = X_csr.shape
    y = np.asarray(y, dtype=np.int8)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    beta = np.full(n_feat, np.nan, dtype=np.float64)
    se_cr1 = np.full(n_feat, np.nan, dtype=np.float64)
    t_cr1 = np.full(n_feat, np.nan, dtype=np.float64)
    p_cr1 = np.full(n_feat, np.nan, dtype=np.float64)
    mean_pos = np.full(n_feat, np.nan, dtype=np.float64)
    mean_neg = np.full(n_feat, np.nan, dtype=np.float64)
    point_r = np.full(n_feat, np.nan, dtype=np.float64)

    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1) if n_seq > 0 else 0
    if n_pos == 0 or n_neg == 0 or G < 3:
        return {
            "beta": beta,
            "se_cr1": se_cr1,
            "t_cr1": t_cr1,
            "p_cr1": p_cr1,
            "mean_pos": mean_pos,
            "mean_neg": mean_neg,
            "point_biserial_r": point_r,
            "n_clusters": G,
        }

    # Sparse cluster aggregation matrices C1 (1/n_pos for pos) and C0 (1/n_neg for neg)
    pos_idx = np.nonzero(y == 1)[0]
    neg_idx = np.nonzero(y == 0)[0]
    C1 = sp.csr_matrix(
        (np.full(n_pos, 1.0 / n_pos, dtype=np.float64), (codes[pos_idx], pos_idx)),
        shape=(G, n_seq),
    )
    C0 = sp.csr_matrix(
        (np.full(n_neg, 1.0 / n_neg, dtype=np.float64), (codes[neg_idx], neg_idx)),
        shape=(G, n_seq),
    )
    W = C1 - C0  # [G, N]
    a_vec = np.bincount(codes[pos_idx], minlength=G).astype(np.float64) / float(n_pos)
    b_vec = np.bincount(codes[neg_idx], minlength=G).astype(np.float64) / float(n_neg)

    # CR1 finite-sample adjustment: (G / (G - 1)) * ((N - 1) / (N - 2))
    dfc = (G / float(G - 1)) * ((n_seq - 1.0) / float(n_seq - 2.0))
    df_t = G - 1

    # Also compute exact point-biserial r across all columns
    y_float = y.astype(np.float64)
    y_centered = y_float - y_float.mean()
    y_norm = float(np.sqrt(np.sum(y_centered ** 2)))

    X_csc = X_csr.tocsc()
    for start in range(0, n_feat, col_chunk):
        end = min(start + col_chunk, n_feat)
        Xc = X_csc[:, start:end]
        # Cluster-weighted sums
        S1 = (C1 @ Xc).toarray()  # [G, C]
        S0 = (C0 @ Xc).toarray()  # [G, C]
        m1 = S1.sum(axis=0)  # [C]
        m0 = S0.sum(axis=0)  # [C]
        b_hat = m1 - m0
        U = (S1 - S0) - a_vec[:, None] * m1[None, :] + b_vec[:, None] * m0[None, :]
        var_b = dfc * np.sum(U * U, axis=0)
        se_b = np.sqrt(np.maximum(var_b, 0.0))

        mean_pos[start:end] = m1
        mean_neg[start:end] = m0
        beta[start:end] = b_hat
        se_cr1[start:end] = se_b

        valid = se_b > 1e-15
        t_chunk = np.full(end - start, np.nan, dtype=np.float64)
        p_chunk = np.full(end - start, np.nan, dtype=np.float64)
        if valid.any():
            t_vals = b_hat[valid] / se_b[valid]
            t_chunk[valid] = t_vals
            p_chunk[valid] = 2.0 * scipy_stats.t.sf(np.abs(t_vals), df=df_t)
        t_cr1[start:end] = t_chunk
        p_cr1[start:end] = p_chunk

        # Exact point-biserial r
        col_sum = np.asarray(Xc.sum(axis=0)).ravel().astype(np.float64)
        col_sq = np.asarray(Xc.multiply(Xc).sum(axis=0)).ravel().astype(np.float64)
        var_x = np.maximum(col_sq - (col_sum ** 2) / float(n_seq), 0.0)
        x_norm = np.sqrt(var_x)
        cov_xy = (y_centered @ Xc).ravel().astype(np.float64)
        r_chunk = np.where(x_norm > 1e-15, cov_xy / np.maximum(x_norm * y_norm, 1e-15), np.nan)
        point_r[start:end] = r_chunk

    return {
        "beta": beta,
        "se_cr1": se_cr1,
        "t_cr1": t_cr1,
        "p_cr1": p_cr1,
        "mean_pos": mean_pos,
        "mean_neg": mean_neg,
        "point_biserial_r": point_r,
        "n_clusters": G,
    }


def cluster_block_permutation_pvalues(
    X_csr: sp.csr_matrix,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
    perm_chunk: int = 250,
) -> np.ndarray:
    """Two-sided cluster-block permutation p-values for all columns simultaneously.

    Permutes cluster-level label vectors across clusters (keeping all sequences within a
    cluster intact so within-cluster dependence is preserved). For clusters with mixed labels,
    we permute cluster-averaged label weights across clusters (preserving total positive mass).
    """
    n_seq, n_feat = X_csr.shape
    y = np.asarray(y, dtype=np.float64)
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1) if n_seq > 0 else 0
    if G < 3 or n_perm <= 0:
        return np.full(n_feat, np.nan, dtype=np.float64)

    # Compute cluster-level mean label and cluster-aggregated activation matrix X_clu = sum_{i in g} x_i
    # Wait: permuting cluster identities of labels (assigning cluster g's label proportion to cluster pi(g))
    # preserves exact cluster structure of X!
    # Specifically, define cluster-level positive fraction y_clu[g] = mean_{i in g} y_i, and cluster sizes m_g.
    # For pure clusters (y_clu in {0, 1}), permuting cluster labels across clusters gives exact cluster-level
    # difference-in-means permutation test; using cluster-averaged activation X_clu_mean[g, j] gives equal
    # weight per cluster (immune to huge-cluster domination!) and exact cluster-exchangeable null!
    m_g = np.bincount(codes, minlength=G).astype(np.float64)
    C_mean = sp.csr_matrix(
        (1.0 / m_g[codes], (codes, np.arange(n_seq))),
        shape=(G, n_seq),
    )
    X_clu = (C_mean @ X_csr).tocsr()  # [G, 32768] sparse!
    y_clu = np.bincount(codes, weights=y, minlength=G) / m_g
    yc = y_clu - y_clu.mean()
    obs = np.abs(yc @ X_clu).ravel()  # proportional to |cluster-level covariance|

    # Identify active/non-constant columns on clusters
    col_sum = np.asarray(X_clu.sum(axis=0)).ravel()
    col_sq = np.asarray(X_clu.multiply(X_clu).sum(axis=0)).ravel()
    nonconst = (col_sq - (col_sum ** 2) / float(G)) > 1e-15

    exceed = np.zeros(n_feat, dtype=np.int64)
    rng = np.random.default_rng(seed)
    X_clu_T = X_clu.T.tocsr()  # [32768, G]
    done = 0
    while done < n_perm:
        b = min(perm_chunk, n_perm - done)
        P = np.empty((G, b), dtype=np.float32)
        for k_i in range(b):
            P[:, k_i] = rng.permutation(yc).astype(np.float32)
        perm_stats = np.abs(X_clu_T @ P)  # [32768, b]
        exceed += (perm_stats >= (obs[:, None] - 1e-12)).sum(axis=1)
        done += b

    pvals = np.full(n_feat, np.nan, dtype=np.float64)
    pvals[nonconst] = (exceed[nonconst] + 1.0) / float(n_perm + 1)
    return pvals


def screen_single_concept(
    concept_spec: ConceptSpec,
    states: np.ndarray,
    eligible_df: pd.DataFrame,
    sparse_mats: dict[str, sp.csr_matrix],
    n_perm: int = 1000,
    seed: int = 42,
    summary_name: str = "max_act",
) -> pd.DataFrame:
    """Run dictionary-wide cluster-aware association screen for one concept and activation summary."""
    pos_mask = states == "VERIFIED_POSITIVE"
    if concept_spec.analysis_tier in {"primary_verified", "secondary_verified_vs_bg"}:
        neg_mask = states == "VERIFIED_NEGATIVE"
    else:
        neg_mask = states == "UNANNOTATED_COMPARATOR"

    keep = pos_mask | neg_mask
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos < 2 or n_neg < 2:
        return pd.DataFrame()

    idx_keep = np.nonzero(keep)[0]
    y = pos_mask[idx_keep].astype(np.int8)
    clusters = eligible_df["cluster_id"].to_numpy()[idx_keep]
    n_pos_clu = int(pd.Series(clusters[y == 1]).nunique())
    n_neg_clu = int(pd.Series(clusters[y == 0]).nunique())
    n_tot_clu = int(pd.Series(clusters).nunique())

    X_csr = sparse_mats[summary_name][idx_keep]
    X_bin = sparse_mats["binary_firing"][idx_keep]
    X_csc = X_csr.tocsc()

    auroc, auprc = _sparse_exact_auroc_auprc(X_csc, y)
    cr1 = cluster_robust_cr1_tests(X_csr, y, clusters)
    p_perm = cluster_block_permutation_pvalues(
        X_csr, y, clusters, n_perm=n_perm, seed=seed
    )

    # Activation frequencies and activating cluster counts in pos vs neg
    pos_rows = np.nonzero(y == 1)[0]
    neg_rows = np.nonzero(y == 0)[0]
    pos_act_cnt = np.asarray(X_bin[pos_rows].sum(axis=0)).ravel().astype(np.int64)
    neg_act_cnt = np.asarray(X_bin[neg_rows].sum(axis=0)).ravel().astype(np.int64)
    pos_act_freq = pos_act_cnt / float(n_pos)
    neg_act_freq = neg_act_cnt / float(n_neg)
    # Haldane-smoothed enrichment ratio + raw diff
    eps = 0.5 / float(max(n_pos, n_neg))
    act_enrichment_ratio = (pos_act_freq + eps) / (neg_act_freq + eps)
    act_freq_diff = pos_act_freq - neg_act_freq

    # Activating cluster counts in pos vs neg
    pos_clu_codes, _ = pd.factorize(pd.Series(clusters[pos_rows]).astype(str), sort=True)
    neg_clu_codes, _ = pd.factorize(pd.Series(clusters[neg_rows]).astype(str), sort=True)
    C_pos = sp.csr_matrix(
        (np.ones(len(pos_rows), dtype=np.float32), (pos_clu_codes, np.arange(len(pos_rows)))),
        shape=(n_pos_clu, len(pos_rows)),
    )
    C_neg = sp.csr_matrix(
        (np.ones(len(neg_rows), dtype=np.float32), (neg_clu_codes, np.arange(len(neg_rows)))),
        shape=(n_neg_clu, len(neg_rows)),
    )
    n_pos_act_clu = np.asarray(((C_pos @ X_bin[pos_rows]) > 0).sum(axis=0)).ravel().astype(np.int64)
    n_neg_act_clu = np.asarray(((C_neg @ X_bin[neg_rows]) > 0).sum(axis=0)).ravel().astype(np.int64)

    # Standardized effect size (Cohen's d on sequence activations)
    col_sum_p = np.asarray(X_csr[pos_rows].sum(axis=0)).ravel().astype(np.float64)
    col_sq_p = np.asarray(X_csr[pos_rows].multiply(X_csr[pos_rows]).sum(axis=0)).ravel().astype(np.float64)
    var_p = np.maximum((col_sq_p - col_sum_p ** 2 / float(n_pos)) / max(n_pos - 1, 1), 0.0)
    col_sum_n = np.asarray(X_csr[neg_rows].sum(axis=0)).ravel().astype(np.float64)
    col_sq_n = np.asarray(X_csr[neg_rows].multiply(X_csr[neg_rows]).sum(axis=0)).ravel().astype(np.float64)
    var_n = np.maximum((col_sq_n - col_sum_n ** 2 / float(n_neg)) / max(n_neg - 1, 1), 0.0)
    pooled_sd = np.sqrt(((n_pos - 1) * var_p + (n_neg - 1) * var_n) / max(n_pos + n_neg - 2, 1))
    cohens_d = np.full_like(pooled_sd, np.nan, dtype=np.float64)
    np.divide(cr1["beta"], pooled_sd, out=cohens_d, where=pooled_sd > 1e-12)

    prevalence = n_pos / float(n_pos + n_neg)
    auprc_rel = auprc / prevalence

    # BH correction within this concept's hypothesis family (preserving NaN for dead/constant)
    q_cr1_within = bh_preserving_missing(cr1["p_cr1"])
    q_perm_within = bh_preserving_missing(p_perm)

    n_feat = X_csr.shape[1]
    df = pd.DataFrame(
        {
            "latent_id": np.arange(n_feat, dtype=np.int32),
            "concept_id": concept_spec.concept_id,
            "concept_type": concept_spec.concept_type,
            "analysis_tier": concept_spec.analysis_tier,
            "hypothesis_family": concept_spec.hypothesis_family,
            "summary_stat": summary_name,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_pos_clusters": n_pos_clu,
            "n_neg_clusters": n_neg_clu,
            "n_total_clusters": n_tot_clu,
            "prevalence": prevalence,
            "auroc": auroc,
            "auprc": auprc,
            "auprc_rel_prevalence": auprc_rel,
            "point_biserial_r": cr1["point_biserial_r"],
            "mean_pos": cr1["mean_pos"],
            "mean_neg": cr1["mean_neg"],
            "mean_diff": cr1["beta"],
            "se_cr1": cr1["se_cr1"],
            "t_cr1": cr1["t_cr1"],
            "p_cr1": cr1["p_cr1"],
            "q_cr1_within_concept": q_cr1_within,
            "p_cluster_perm": p_perm,
            "q_perm_within_concept": q_perm_within,
            "cohens_d": cohens_d,
            "pos_act_count": pos_act_cnt,
            "neg_act_count": neg_act_cnt,
            "pos_act_freq": pos_act_freq,
            "neg_act_freq": neg_act_freq,
            "act_freq_diff": act_freq_diff,
            "act_enrichment_ratio": act_enrichment_ratio,
            "n_pos_activating_clusters": n_pos_act_clu,
            "n_neg_activating_clusters": n_neg_act_clu,
            "direction": np.where(
                np.isnan(cr1["beta"]),
                "constant_or_dead",
                np.where(cr1["beta"] > 0, "positive", np.where(cr1["beta"] < 0, "negative", "zero")),
            ),
        }
    )
    return df


def categorize_candidates(assoc_df: pd.DataFrame) -> pd.DataFrame:
    """Assign transparent descriptive candidate categories without hard exclusion thresholds."""
    df = assoc_df.copy()
    cats = np.full(len(df), "null_or_unassociated", dtype=object)

    dead_const = df["p_cr1"].isna()
    cats[dead_const] = "dead_or_constant"

    sig = (~dead_const) & (df["q_cr1_within_concept"] < 0.01) & (df["p_cluster_perm"] < 0.05)
    pos_dir = df["auroc"] > 0.5
    neg_dir = df["auroc"] < 0.5
    is_within = df["analysis_tier"] == "exploratory_within_s1a"
    is_exploratory = df["analysis_tier"].isin({"exploratory_within_s1a", "exploratory_bg_interpro"})

    # Negative associations (preserved explicitly!)
    neg_mask = sig & neg_dir & ((df["auroc"] <= 0.35) | (df["point_biserial_r"] <= -0.15))
    cats[neg_mask] = "negative_association"

    # Needs additional evidence: statistically significant but sparse cluster support (<5 pos clusters)
    sparse_sig = sig & pos_dir & (df["n_pos_activating_clusters"] < 5)
    cats[sparse_sig] = "requires_additional_evidence"

    # Low-prevalence specialized (meaningful enrichment, moderate/low prevalence, >=5 pos clusters)
    low_prev = (
        sig
        & pos_dir
        & (df["n_pos_activating_clusters"] >= 5)
        & (df["pos_act_freq"] >= 0.01)
        & (df["pos_act_freq"] < 0.50)
        & ((df["act_enrichment_ratio"] >= 5.0) | (df["auprc_rel_prevalence"] >= 1.8))
    )
    cats[low_prev] = "low_prevalence_specialized"

    # Within-family annotation-associated
    within_cat = (
        sig
        & is_within
        & (np.abs(df["auroc"] - 0.5) >= 0.08)
        & (df["n_pos_activating_clusters"] >= 5)
    )
    cats[within_cat] = "within_family_annotation_associated"

    # High-specificity positive features (low background false firing <= 0.05, solid positive rate >= 0.15)
    high_spec = (
        sig
        & pos_dir
        & (~is_within)
        & (df["n_pos_activating_clusters"] >= 10)
        & (df["pos_act_freq"] >= 0.15)
        & (df["neg_act_freq"] <= 0.05)
        & (df["auroc"] >= 0.65)
    )
    cats[high_spec] = "high_specificity"

    # Broad family-associated features (provisional AUROC >= 0.85, q < 0.01, high coverage)
    broad = (
        sig
        & pos_dir
        & (~is_within)
        & (df["auroc"] >= 0.85)
        & (df["pos_act_freq"] >= 0.50)
        & (df["n_pos_activating_clusters"] >= 20)
    )
    cats[broad] = "broad_family_associated"

    # Significant positive but below specialized/broad thresholds -> requires_additional_evidence
    other_sig = sig & (cats == "null_or_unassociated")
    cats[other_sig] = "requires_additional_evidence"

    df["candidate_category"] = cats
    df["meets_provisional_high_priority"] = (
        (~dead_const) & (df["auroc"] >= 0.85) & (df["q_cr1_within_concept"] < 0.01)
    )
    df["exploratory_negative_contract_flag"] = is_exploratory
    # Deterministic ranking score: prioritize |AUROC - 0.5|, then AUPRC lift, then -log10(p_cr1), tie-break by latent_id
    df["abs_auroc_dev"] = np.abs(df["auroc"] - 0.5)
    df = df.sort_values(
        by=["concept_id", "auroc", "auprc", "p_cr1", "latent_id"],
        ascending=[True, False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    df["rank_within_concept_by_auroc"] = df.groupby("concept_id").cumcount() + 1
    return df


def _paired_cluster_bootstrap_diff(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster-level bootstrap for AUROC and AUPRC differences (no DeLong for AUPRC)."""
    rng = np.random.default_rng(seed)
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1)
    clu_indices = [np.nonzero(codes == g)[0] for g in range(G)]

    auroc_a = float(roc_auc_score(y, scores_a))
    auroc_b = float(roc_auc_score(y, scores_b))
    auprc_a = float(average_precision_score(y, scores_a))
    auprc_b = float(average_precision_score(y, scores_b))

    roc_diffs = []
    prc_diffs = []
    roc_a_draws = []
    prc_a_draws = []
    for _ in range(n_boot):
        sampled_clu = rng.integers(0, G, size=G)
        idx = np.concatenate([clu_indices[g] for g in sampled_clu])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        ra = float(roc_auc_score(yb, scores_a[idx]))
        rb = float(roc_auc_score(yb, scores_b[idx]))
        pa = float(average_precision_score(yb, scores_a[idx]))
        pb = float(average_precision_score(yb, scores_b[idx]))
        roc_a_draws.append(ra)
        prc_a_draws.append(pa)
        roc_diffs.append(ra - rb)
        prc_diffs.append(pa - pb)

    return {
        "auroc": auroc_a,
        "auroc_ci_low": float(np.quantile(roc_a_draws, 0.025)),
        "auroc_ci_high": float(np.quantile(roc_a_draws, 0.975)),
        "auprc": auprc_a,
        "auprc_ci_low": float(np.quantile(prc_a_draws, 0.025)),
        "auprc_ci_high": float(np.quantile(prc_a_draws, 0.975)),
        "delta_auroc_vs_trial140": auroc_a - auroc_b,
        "delta_auroc_ci_low": float(np.quantile(roc_diffs, 0.025)),
        "delta_auroc_ci_high": float(np.quantile(roc_diffs, 0.975)),
        "delta_auprc_vs_trial140": auprc_a - auprc_b,
        "delta_auprc_ci_low": float(np.quantile(prc_diffs, 0.025)),
        "delta_auprc_ci_high": float(np.quantile(prc_diffs, 0.975)),
        "n_valid_bootstraps": len(roc_diffs),
    }


def _cluster_cv_single_best_scores(
    X: np.ndarray | sp.csc_matrix,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
    signed_directions: bool = False,
) -> tuple[np.ndarray, int, float, float, float]:
    """5-fold cluster-stratified out-of-fold best single-feature evaluation.

    Selects the single best direction on training clusters ONLY (by AUROC on training folds),
    standardizes using training-fold mean/std so OOF scores are scale-aligned across folds,
    and also returns scale-invariant mean per-fold AUROC and AUPRC.
    """
    n_seq, n_dim = X.shape
    codes, _ = pd.factorize(pd.Series(cluster_ids).astype(str), sort=True)
    G = int(codes.max() + 1)
    rng = np.random.default_rng(seed)

    # Stratify clusters by cluster-majority class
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
    fold_aurocs: list[float] = []
    fold_auprcs: list[float] = []

    for f in range(n_folds):
        tr_idx = np.nonzero(fold_of_seq != f)[0]
        va_idx = np.nonzero(fold_of_seq == f)[0]
        y_tr = y[tr_idx]
        y_va = y[va_idx]
        if is_sparse:
            X_tr = X[tr_idx].tocsc()
            aucs, _ = _sparse_exact_auroc_auprc(X_tr, y_tr)
            best_j = int(np.nanargmax(aucs))
            tr_vec = X[tr_idx, best_j].toarray().ravel().astype(np.float64)
            va_vec = X[va_idx, best_j].toarray().ravel().astype(np.float64)
        else:
            X_tr = X[tr_idx]
            yc = y_tr.astype(np.float64) - y_tr.mean()
            xc = X_tr - X_tr.mean(axis=0, keepdims=True)
            denom = np.sqrt(np.sum(xc * xc, axis=0)) * np.sqrt(np.sum(yc * yc))
            r_vals = np.where(denom > 1e-12, (yc @ xc) / np.maximum(denom, 1e-12), 0.0)
            cand_k = min(64, n_dim)
            top_idx = np.argsort(-np.abs(r_vals) if signed_directions else -r_vals)[:cand_k]
            best_j = int(top_idx[0])
            best_auc = -1.0
            sign = 1.0
            for j in top_idx:
                a = float(roc_auc_score(y_tr, X_tr[:, j]))
                if signed_directions and (1.0 - a) > a:
                    if (1.0 - a) > best_auc:
                        best_auc = 1.0 - a
                        best_j = int(j)
                        sign = -1.0
                else:
                    if a > best_auc:
                        best_auc = a
                        best_j = int(j)
                        sign = 1.0
            tr_vec = sign * X[tr_idx, best_j].astype(np.float64)
            va_vec = sign * X[va_idx, best_j].astype(np.float64)

        # Training-fold z-score calibration prevents cross-fold scale distortion when pooling OOF
        tr_mu = float(tr_vec.mean())
        tr_sd = float(tr_vec.std())
        oof_scores[va_idx] = (va_vec - tr_mu) / max(tr_sd, 1e-8)
        if len(np.unique(y_va)) == 2:
            fold_aurocs.append(float(roc_auc_score(y_va, va_vec)))
            fold_auprcs.append(float(average_precision_score(y_va, va_vec)))

    # Full-cohort best feature ID (descriptive) and full-cohort best AUROC
    if is_sparse:
        aucs_full, _ = _sparse_exact_auroc_auprc(X.tocsc(), y)
        full_best_j = int(np.nanargmax(aucs_full))
        full_best_auc = float(aucs_full[full_best_j])
    else:
        yc = y.astype(np.float64) - y.mean()
        xc = X - X.mean(axis=0, keepdims=True)
        denom = np.sqrt(np.sum(xc * xc, axis=0)) * np.sqrt(np.sum(yc * yc))
        r_vals = np.where(denom > 1e-12, (yc @ xc) / np.maximum(denom, 1e-12), 0.0)
        cand_k = min(64, n_dim)
        top_idx = np.argsort(-np.abs(r_vals) if signed_directions else -r_vals)[:cand_k]
        full_best_j = int(top_idx[0])
        full_best_auc = -1.0
        for j in top_idx:
            a = float(roc_auc_score(y, X[:, j]))
            eff = max(a, 1.0 - a) if signed_directions else a
            if eff > full_best_auc:
                full_best_auc = eff
                full_best_j = int(j)
    return (
        oof_scores,
        full_best_j,
        full_best_auc,
        float(np.mean(fold_aurocs)) if fold_aurocs else float("nan"),
        float(np.mean(fold_auprcs)) if fold_auprcs else float("nan"),
    )


def run_preliminary_representation_baselines(
    eligible_df: pd.DataFrame,
    raw_pt: dict[str, Any],
    offsets: np.ndarray,
    trial_140_ckpt: dict[str, Any],
    trial_140_max_csr: sp.csr_matrix,
    train_raw_pt_path: Path = EXPECTED_S1A_TRAIN_RAW_PT,
    historical_4k_path: Path = EXPECTED_HISTORICAL_4K_CHECKPOINT,
    n_train_tokens_pca: int = 200000,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare Trial 140 against train-only native/PCA/random/width-matched-random & Historical 4K SAE."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_seq = len(eligible_df)
    src_ids = eligible_df["source_row_id"].to_numpy(dtype=np.int64)
    seq_lengths = eligible_df["sequence"].str.len().to_numpy(dtype=np.int64)
    raw_acts = raw_pt["activations"]
    mean = trial_140_ckpt["input_mean"].numpy().astype(np.float32)
    std = trial_140_ckpt["input_std"].numpy().astype(np.float32)

    # 1. Fit PCA strictly on s1a70_train residue tokens (excluding 4 special tokens per sequence)
    train_raw = torch.load(train_raw_pt_path, map_location="cpu", weights_only=False, mmap=True)
    tr_lengths = train_raw["lengths"].numpy().astype(np.int64)
    tr_offsets = np.r_[0, np.cumsum(tr_lengths)]
    n_tr_seq = len(tr_lengths)
    # Sample deterministic training sequences until n_train_tokens_pca residue tokens collected
    perm_tr = rng.permutation(n_tr_seq)
    tr_chunks = []
    tr_toks = 0
    for sid in perm_tr:
        a = int(tr_offsets[sid]) + 2
        b = int(tr_offsets[sid + 1]) - 2
        if b <= a:
            continue
        tr_chunks.append(train_raw["activations"][a:b].numpy().astype(np.float32))
        tr_toks += (b - a)
        if tr_toks >= n_train_tokens_pca:
            break
    X_tr_res = np.concatenate(tr_chunks, axis=0)[:n_train_tokens_pca]
    X_tr_norm = (X_tr_res - mean[None, :]) / std[None, :]
    pca_center = X_tr_norm.mean(axis=0, dtype=np.float64).astype(np.float32)
    Xc = (X_tr_norm - pca_center[None, :]).astype(np.float64)
    cov = (Xc.T @ Xc) / float(len(Xc))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(-eigvals)
    pca_components = eigvecs[:, order].astype(np.float32)  # [384, 384]
    del X_tr_res, X_tr_norm, Xc

    # 2. Construct seeded random projections: d=384, d=4096, and width-matched d=32768 ReLU+TopK-32
    def _unit_random(d_in: int, d_out: int, s: int) -> np.ndarray:
        r = np.random.default_rng(s).standard_normal((d_in, d_out)).astype(np.float32)
        r /= np.maximum(np.linalg.norm(r, axis=0, keepdims=True), 1e-8)
        return r

    W_rand_384 = _unit_random(384, 384, seed + 101)
    W_rand_4096 = _unit_random(384, 4096, seed + 202)
    W_rand_32768 = torch.from_numpy(_unit_random(384, 32768, seed + 303))  # [384, 32768]

    # Load historical 4K SAE separately with its OWN normalization
    hist_ckpt = torch.load(historical_4k_path, map_location="cpu", weights_only=False)
    hist_sha = sha256_file(historical_4k_path)
    hist_sae = TopKSAE(**hist_ckpt["config"]).eval()
    hist_sae.load_state_dict(hist_ckpt["model_state_dict"])
    hist_mean = hist_ckpt["input_mean"].float()
    hist_std = hist_ckpt["input_std"].float()

    # Extract sequence-max pooled representations on exact same eligible_df (residue tokens only!)
    native_max = np.zeros((n_seq, 384), dtype=np.float32)
    native_mean = np.zeros((n_seq, 384), dtype=np.float32)
    pca_max = np.zeros((n_seq, 384), dtype=np.float32)
    pca_mean = np.zeros((n_seq, 384), dtype=np.float32)
    rand384_max = np.zeros((n_seq, 384), dtype=np.float32)
    rand4096_max = np.zeros((n_seq, 4096), dtype=np.float32)

    # Sparse CSR for historical 4K SAE & width-matched random 32,768 TopK-32
    hist_indptr = np.zeros(n_seq + 1, dtype=np.int64)
    hist_idx_list: list[np.ndarray] = []
    hist_val_list: list[np.ndarray] = []

    r32k_indptr = np.zeros(n_seq + 1, dtype=np.int64)
    r32k_idx_list: list[np.ndarray] = []
    r32k_val_list: list[np.ndarray] = []

    W_r384_t = torch.from_numpy(W_rand_384)
    W_r4096_t = torch.from_numpy(W_rand_4096)
    pca_t = torch.from_numpy(pca_components)
    pca_c_t = torch.from_numpy(pca_center)
    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std)

    seq_cursor = 0
    with torch.inference_mode():
        while seq_cursor < n_seq:
            batch_sids = []
            batch_lens = []
            batch_slices = []
            btoks = 0
            while seq_cursor < n_seq:
                L = int(seq_lengths[seq_cursor])
                if btoks > 0 and btoks + L > 16384:
                    break
                sid = int(src_ids[seq_cursor])
                a = int(offsets[sid]) + 2
                batch_slices.append(raw_acts[a : a + L])
                batch_sids.append(seq_cursor)
                batch_lens.append(L)
                btoks += L
                seq_cursor += 1

            xb = torch.cat(batch_slices, dim=0).float()
            xn = (xb - mean_t) / std_t
            xpca = (xn - pca_c_t) @ pca_t
            xr384 = xn @ W_r384_t
            xr4096 = torch.relu(xn @ W_r4096_t)

            # Width-matched random 32,768 ReLU + TopK-32 (exact same width & sparsity as Trial 140!)
            r32_pre = torch.relu(xn @ W_rand_32768)
            r32_vals, r32_idx = torch.topk(r32_pre, k=32, dim=-1)
            r32_vals_np = r32_vals.numpy()
            r32_idx_np = r32_idx.numpy().astype(np.int32)

            # Historical 4K SAE (using its own input_mean/input_std)
            xh = (xb - hist_mean) / hist_std
            h_pre = torch.relu(hist_sae.encode_pre(xh))
            h_vals, h_idx = torch.topk(h_pre, k=int(hist_ckpt["config"]["k"]), dim=-1)
            h_vals_np = h_vals.numpy()
            h_idx_np = h_idx.numpy().astype(np.int32)

            xn_np = xn.numpy()
            xpca_np = xpca.numpy()
            xr384_np = xr384.numpy()
            xr4096_np = xr4096.numpy()

            off = 0
            for local_i, L in zip(batch_sids, batch_lens):
                s_xn = xn_np[off : off + L]
                s_xpca = xpca_np[off : off + L]
                s_xr384 = xr384_np[off : off + L]
                s_xr4096 = xr4096_np[off : off + L]
                native_max[local_i] = s_xn.max(axis=0)
                native_mean[local_i] = s_xn.mean(axis=0)
                pca_max[local_i] = s_xpca.max(axis=0)
                pca_mean[local_i] = s_xpca.mean(axis=0)
                rand384_max[local_i] = s_xr384.max(axis=0)
                rand4096_max[local_i] = s_xr4096.max(axis=0)

                # Sparse max for historical 4K SAE
                hv = h_vals_np[off : off + L]
                hi = h_idx_np[off : off + L]
                pm = hv > 0
                if pm.any():
                    ff = hi[pm]
                    vv = hv[pm]
                    ord_h = np.lexsort((-vv, ff))
                    uf, st_h = np.unique(ff[ord_h], return_index=True)
                    hist_idx_list.append(uf.astype(np.int32))
                    hist_val_list.append(vv[ord_h][st_h].astype(np.float32))
                    hist_indptr[local_i + 1] = hist_indptr[local_i] + len(uf)
                else:
                    hist_indptr[local_i + 1] = hist_indptr[local_i]

                # Sparse max for width-matched random 32,768 TopK-32
                rv = r32_vals_np[off : off + L]
                ri = r32_idx_np[off : off + L]
                rm = rv > 0
                if rm.any():
                    ff = ri[rm]
                    vv = rv[rm]
                    ord_r = np.lexsort((-vv, ff))
                    uf, st_r = np.unique(ff[ord_r], return_index=True)
                    r32k_idx_list.append(uf.astype(np.int32))
                    r32k_val_list.append(vv[ord_r][st_r].astype(np.float32))
                    r32k_indptr[local_i + 1] = r32k_indptr[local_i] + len(uf)
                else:
                    r32k_indptr[local_i + 1] = r32k_indptr[local_i]

                off += L

    hist_csr = sp.csr_matrix(
        (
            np.concatenate(hist_val_list) if hist_val_list else np.empty(0, dtype=np.float32),
            np.concatenate(hist_idx_list) if hist_idx_list else np.empty(0, dtype=np.int32),
            hist_indptr,
        ),
        shape=(n_seq, int(hist_ckpt["config"]["d_sae"])),
    )
    r32k_csr = sp.csr_matrix(
        (
            np.concatenate(r32k_val_list) if r32k_val_list else np.empty(0, dtype=np.float32),
            np.concatenate(r32k_idx_list) if r32k_idx_list else np.empty(0, dtype=np.int32),
            r32k_indptr,
        ),
        shape=(n_seq, 32768),
    )

    # Evaluate on primary S1A vs verified BG AND reviewed-only sensitivity cohort
    y_full = (eligible_df["class_label"].to_numpy() == 1).astype(np.int8)
    clu_full = eligible_df["cluster_id"].to_numpy()

    rev_mask = eligible_df["reviewed"].astype(bool).to_numpy()
    y_rev = y_full[rev_mask]
    clu_rev = clu_full[rev_mask]

    representations = [
        ("trial_140_sae_max", trial_140_max_csr, 32768, False, "benign_train_only_no_s1a", EXPECTED_TRIAL_140_SHA256),
        ("random_32768_topk32_max", r32k_csr, 32768, False, "untrained_width_matched_k32", "seeded_rng_345"),
        ("historical_4k_sae_max", hist_csr, 4096, False, "s1a70_train_includes_s1a_asymmetric", hist_sha),
        ("random_4096_relu_max", rand4096_max, 4096, False, "untrained_relu_4096", "seeded_rng_244"),
        ("native_progen3_384_max", native_max, 384, True, "raw_hidden_signed_max", "progen3_layer6"),
        ("native_progen3_384_mean", native_mean, 384, True, "raw_hidden_signed_mean", "progen3_layer6"),
        ("pca_384_train_only_max", pca_max, 384, True, "train_residue_pca_384", "s1a70_train_pca"),
        ("pca_384_train_only_mean", pca_mean, 384, True, "train_residue_pca_384", "s1a70_train_pca"),
        ("pca_32_train_only_max", pca_max[:, :32], 32, True, "train_residue_pca_top32", "s1a70_train_pca"),
        ("random_384_max", rand384_max, 384, True, "untrained_signed_384", "seeded_rng_143"),
    ]

    rows = []
    for cohort_name, cmask, y_c, clu_c in [
        ("s1a_vs_verified_bg", np.ones(n_seq, dtype=bool), y_full, clu_full),
        ("s1a_reviewed_only", rev_mask, y_rev, clu_rev),
    ]:
        # First compute Trial 140 OOF scores as reference for paired cluster bootstrap
        t140_X = trial_140_max_csr[cmask]
        t140_oof, _, _, _, _ = _cluster_cv_single_best_scores(
            t140_X, y_c, clu_c, n_folds=5, seed=seed, signed_directions=False
        )
        for rep_name, mat, n_dims, signed, train_scope, provenance in representations:
            Xc = mat[cmask]
            oof, full_best_j, full_best_auc, fold_mean_auc, fold_mean_prc = _cluster_cv_single_best_scores(
                Xc, y_c, clu_c, n_folds=5, seed=seed, signed_directions=signed
            )
            boot = _paired_cluster_bootstrap_diff(
                y_c, oof, t140_oof, clu_c, n_boot=n_boot, seed=seed
            )
            rows.append(
                {
                    "cohort": cohort_name,
                    "representation": rep_name,
                    "candidate_directions": int(n_dims),
                    "signed_direction_allowed": bool(signed),
                    "training_corpus_scope": train_scope,
                    "provenance": provenance,
                    "n_sequences": int(len(y_c)),
                    "n_clusters": int(pd.Series(clu_c).nunique()),
                    "n_positive": int(y_c.sum()),
                    "full_cohort_best_direction_id": int(full_best_j),
                    "full_cohort_best_auroc_descriptive": round(full_best_auc, 6),
                    "cv5_fold_mean_auroc": round(fold_mean_auc, 6),
                    "cv5_fold_mean_auprc": round(fold_mean_prc, 6),
                    "cv5_oof_auroc": round(boot["auroc"], 6),
                    "cv5_oof_auroc_ci_low": round(boot["auroc_ci_low"], 6),
                    "cv5_oof_auroc_ci_high": round(boot["auroc_ci_high"], 6),
                    "cv5_oof_auprc": round(boot["auprc"], 6),
                    "cv5_oof_auprc_ci_low": round(boot["auprc_ci_low"], 6),
                    "cv5_oof_auprc_ci_high": round(boot["auprc_ci_high"], 6),
                    "delta_auroc_vs_trial140": round(boot["delta_auroc_vs_trial140"], 6),
                    "delta_auroc_ci_low": round(boot["delta_auroc_ci_low"], 6),
                    "delta_auroc_ci_high": round(boot["delta_auroc_ci_high"], 6),
                    "delta_auprc_vs_trial140": round(boot["delta_auprc_vs_trial140"], 6),
                    "delta_auprc_ci_low": round(boot["delta_auprc_ci_low"], 6),
                    "delta_auprc_ci_high": round(boot["delta_auprc_ci_high"], 6),
                    "n_bootstraps": int(boot["n_valid_bootstraps"]),
                    "bootstrap_unit": "70pct_homology_cluster_paired",
                    "runtime_seconds_total_baselines": round(time.perf_counter() - t0, 2),
                }
            )
    return pd.DataFrame(rows)


def build_candidate_feature_profiles(
    selected_latents: list[tuple[int, str, str]],
    eligible_df: pd.DataFrame,
    raw_pt: dict[str, Any],
    offsets: np.ndarray,
    ckpt: dict[str, Any],
    sparse_mats: dict[str, sp.csr_matrix],
    latent_summary_df: pd.DataFrame,
    all_assoc_df: pd.DataFrame,
    window_radius: int = 10,
    top_n_seqs: int = 10,
    n_trace_seqs: int = 4,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Generate rich exploratory profiles + residue-level activation traces for priority latents.

    Explicitly records 0-based hidden-state residue position (NO automatic +1 shift).
    """
    sae = build_screening_sae(ckpt["config"]).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    mean = ckpt["input_mean"].float()
    std = ckpt["input_std"].float()

    max_csc = sparse_mats["max_act"].tocsc()
    argp1_csc = sparse_mats["argmax_pos_plus1"].tocsc()
    frac_csc = sparse_mats["frac_active_tokens"].tocsc()
    sum_csc = sparse_mats["sum_act"].tocsc()
    cnt_csc = sparse_mats["active_count"].tocsc()
    lat_summary_idx = latent_summary_df.set_index("latent_id")

    profiles: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    seen_latents: set[int] = set()
    for latent_id, primary_concept, selection_reason in selected_latents:
        if latent_id in seen_latents:
            continue
        seen_latents.add(latent_id)

        col_max = max_csc[:, latent_id].toarray().ravel()
        col_argp1 = argp1_csc[:, latent_id].toarray().ravel()
        col_frac = frac_csc[:, latent_id].toarray().ravel()
        col_cnt = cnt_csc[:, latent_id].toarray().ravel()

        top_seq_idx = np.argsort(-col_max)[:top_n_seqs]
        top_seq_records = []
        for rank_i, ridx in enumerate(top_seq_idx, start=1):
            mval = float(col_max[ridx])
            if mval <= 0.0:
                continue
            row = eligible_df.iloc[ridx]
            seq_str = str(row["sequence"])
            L = len(seq_str)
            pos0 = int(col_argp1[ridx]) - 1  # exact 0-based hidden-state residue offset
            w_lo = max(0, pos0 - window_radius)
            w_hi = min(L, pos0 + window_radius + 1)
            window_seq = seq_str[w_lo:w_hi]
            center_aa = seq_str[pos0] if 0 <= pos0 < L else ""
            top_seq_records.append(
                {
                    "rank": rank_i,
                    "eligible_row_index": int(ridx),
                    "accession": str(row["accession"]),
                    "entry_name": str(row["entry_name"]),
                    "class_label": int(row["class_label"]),
                    "class_name": str(row["class_name"]),
                    "reviewed": bool(row["reviewed"]),
                    "organism": str(row["organism"]),
                    "cluster_id": str(row["cluster_id"]),
                    "sequence_length": L,
                    "max_activation": round(mval, 5),
                    "active_token_count": int(col_cnt[ridx]),
                    "active_token_fraction": round(float(col_frac[ridx]), 5),
                    "argmax_residue_index_0based": pos0,
                    "argmax_relative_position": round(pos0 / max(L - 1, 1), 5),
                    "residue_at_argmax_hidden_state": center_aa,
                    "window_start_0based": w_lo,
                    "window_end_exclusive_0based": w_hi,
                    "sequence_window": window_seq,
                    "has_ps00134": bool(row["has_ps00134"]),
                    "has_ps00135": bool(row["has_ps00135"]),
                    "interpro_ids": str(row["interpro_ids"]) if pd.notna(row["interpro_ids"]) else "",
                    "prosite_ids": str(row["prosite_ids"]) if pd.notna(row["prosite_ids"]) else "",
                }
            )

        # Extract exact residue-level activation trace for top n_trace_seqs sequences
        with torch.inference_mode():
            for rec in top_seq_records[:n_trace_seqs]:
                ridx = rec["eligible_row_index"]
                sid = int(eligible_df.iloc[ridx]["source_row_id"])
                seq_str = str(eligible_df.iloc[ridx]["sequence"])
                L = len(seq_str)
                a = int(offsets[sid]) + 2
                x = raw_pt["activations"][a : a + L].float()
                pre = sae.encode_pre((x - mean) / std)
                z_relu = torch.relu(pre)
                vals, idxs = torch.topk(z_relu, k=int(ckpt["config"]["k"]), dim=-1)
                # Extract exact activation of latent_id at every residue position 0..L-1
                hit = idxs == latent_id
                act_trace = torch.where(hit, vals, torch.zeros_like(vals)).sum(dim=-1).numpy()
                for pos0 in range(L):
                    trace_rows.append(
                        {
                            "latent_id": int(latent_id),
                            "primary_concept": primary_concept,
                            "selection_reason": selection_reason,
                            "seq_rank": rec["rank"],
                            "accession": rec["accession"],
                            "entry_name": rec["entry_name"],
                            "class_label": rec["class_label"],
                            "reviewed": rec["reviewed"],
                            "residue_index_0based": pos0,
                            "relative_position": pos0 / max(L - 1, 1),
                            "amino_acid": seq_str[pos0],
                            "activation": float(act_trace[pos0]),
                        }
                    )

        # Annotation co-occurrence across ALL activating sequences for this latent
        act_mask = col_max > 0.0
        act_df = eligible_df.loc[act_mask]
        n_act_seq = int(act_mask.sum())
        cooccurrence = {
            "n_activating_sequences": n_act_seq,
            "n_activating_clusters": int(act_df["cluster_id"].nunique()) if n_act_seq else 0,
            "frac_s1a": float((act_df["class_label"] == 1).mean()) if n_act_seq else np.nan,
            "frac_reviewed": float(act_df["reviewed"].mean()) if n_act_seq else np.nan,
            "frac_ps00134_xref": float(act_df["has_ps00134"].mean()) if n_act_seq else np.nan,
            "frac_ps00135_xref": float(act_df["has_ps00135"].mean()) if n_act_seq else np.nan,
            "frac_both_motifs_xref": float(act_df["has_both_catalytic_motifs"].mean()) if n_act_seq else np.nan,
            "mean_active_tokens_per_activating_seq": float(col_cnt[act_mask].mean()) if n_act_seq else np.nan,
            "median_active_token_fraction_among_activating": float(np.median(col_frac[act_mask])) if n_act_seq else np.nan,
        }
        # Classify broad sequence-span vs localized pattern heuristically from active token fraction
        med_frac = cooccurrence["median_active_token_fraction_among_activating"]
        activity_pattern = (
            "localized_sparse_positions"
            if (not np.isnan(med_frac) and med_frac < 0.05)
            else ("distributed_domain_or_family_activity" if (not np.isnan(med_frac) and med_frac >= 0.05) else "inactive")
        )

        # Gather all concept associations for this latent (max_act summary)
        sub_assoc = all_assoc_df[
            (all_assoc_df["latent_id"] == latent_id) & (all_assoc_df["summary_stat"] == "max_act")
        ]
        concept_metrics = {}
        for _, ar in sub_assoc.iterrows():
            concept_metrics[str(ar["concept_id"])] = {
                "auroc": None if pd.isna(ar["auroc"]) else round(float(ar["auroc"]), 5),
                "auprc": None if pd.isna(ar["auprc"]) else round(float(ar["auprc"]), 5),
                "p_cr1": None if pd.isna(ar["p_cr1"]) else float(ar["p_cr1"]),
                "q_cr1_within_concept": None if pd.isna(ar["q_cr1_within_concept"]) else float(ar["q_cr1_within_concept"]),
                "p_cluster_perm": None if pd.isna(ar["p_cluster_perm"]) else float(ar["p_cluster_perm"]),
                "pos_act_freq": round(float(ar["pos_act_freq"]), 5),
                "neg_act_freq": round(float(ar["neg_act_freq"]), 5),
                "n_pos_activating_clusters": int(ar["n_pos_activating_clusters"]),
                "n_neg_activating_clusters": int(ar["n_neg_activating_clusters"]),
                "candidate_category": str(ar["candidate_category"]),
            }

        ls = lat_summary_idx.loc[latent_id]
        decile_profile = {
            f"decile_{bn}": None if pd.isna(ls[f"pos_decile_{bn}_mass_frac"]) else round(float(ls[f"pos_decile_{bn}_mass_frac"]), 5)
            for bn in range(10)
        }

        profiles.append(
            {
                "latent_id": int(latent_id),
                "originating_checkpoint": str(EXPECTED_TRIAL_140_CHECKPOINT),
                "originating_checkpoint_sha256": EXPECTED_TRIAL_140_SHA256,
                "primary_concept": primary_concept,
                "selection_reason": selection_reason,
                "activity_pattern_classification": activity_pattern,
                "global_token_fire_freq": float(ls["global_token_fire_freq"]),
                "seq_fire_freq": float(ls["seq_fire_freq"]),
                "n_activating_clusters": int(ls["n_activating_clusters"]),
                "mean_active_magnitude": None if pd.isna(ls["mean_active_magnitude"]) else float(ls["mean_active_magnitude"]),
                "mean_rel_position": None if pd.isna(ls["mean_rel_position"]) else float(ls["mean_rel_position"]),
                "std_rel_position": None if pd.isna(ls["std_rel_position"]) else float(ls["std_rel_position"]),
                "preferred_position_decile": int(ls["preferred_position_decile"]),
                "positional_decile_mass_fractions": decile_profile,
                "annotation_cooccurrence": cooccurrence,
                "concept_associations": concept_metrics,
                "top_activating_sequences": top_seq_records,
                "position_semantics_note": (
                    "Residue indices are 0-based positions of the residue represented by the ProGen-3 layer-6 "
                    "hidden state (clm_residue_mask [2, L+2)); NO automatic +1 next-token shift is applied. "
                    "At autoregressive position i, hidden state h_i encodes context up to residue i to predict residue i+1."
                ),
                "evidence_limitations": [
                    "Observational association only; does NOT establish causal relevance or biochemical function.",
                    "Sequence-level PROSITE/InterPro annotations cannot establish exact catalytic residue localization.",
                    "S1A positives are 95.4% unreviewed TrEMBL vs 100% reviewed Swiss-Prot background; inspect s1a_reviewed_only sensitivity.",
                    "Discovered on s1a70_val (non-reserved); requires independent confirmation on unseen sequences.",
                ],
            }
        )

    return profiles, pd.DataFrame(trace_rows)
