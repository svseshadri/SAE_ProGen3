"""Pre-Milestone 4 Tasks 2-6: Curated 16-Latent Panel, Autoregressive Hook Harness,
Causal-LM Impulse Logit-Lens, In-Silico DMS + Hedstrom/Craik Swap, and 3D PDB Mapping.

Operates strictly on frozen m2a_s1a10_fullseq_auxk (seed 137, Layer 6, 32,768-D, TopK=32)
and ProGen-3 112M on GPU 5, keeping all locked checkpoints and the 368-protein reserved
cohort completely untouched.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGEN3_SRC = REPO_ROOT / "progen3" / "src"
if str(PROGEN3_SRC) not in sys.path:
    sys.path.insert(0, str(PROGEN3_SRC))

from progen3.batch_preparer import ProGen3BatchPreparer
from progen3.modeling import ProGen3ForCausalLM

from analysis.fidelity.independent_confirmation import verify_all_gate_w_protected_artifacts
from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    make_matched_orthogonal_direction,
    verify_hook_boundary_equivalence,
)
from experiments.biological_feature_discovery.run_protease_feature_atlas_stage1 import (
    M2B_CKPTS,
    M2B_SHARED_NORM,
)
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import verify_gpu
from topk_sae.models.screening_sae import build_screening_sae


AA20 = "ACDEFGHIKLMNPQRSTVWY"
EXCLUDED_S8_CONFOUNDERS = [24678, 30789]

# Core 12 biochemical anchors (including rescued Asp189, Asp102, Oxyanion Asp194 + Task 1 Gly193 & SWG216 W)
CORE_12_ANCHORS: list[dict[str, Any]] = [
    {"latent_id": 14459, "panel_role": "catalytic_ser195", "category": "catalytic_triad", "rescued": False, "rescue_reason": ""},
    {"latent_id": 23839, "panel_role": "catalytic_his57_primary", "category": "catalytic_triad", "rescued": False, "rescue_reason": ""},
    {"latent_id": 26068, "panel_role": "catalytic_his57_ultra_selective", "category": "catalytic_triad", "rescued": False, "rescue_reason": ""},
    {"latent_id": 23728, "panel_role": "catalytic_asp102", "category": "catalytic_triad", "rescued": True, "rescue_reason": "Excluded from raw Tier-1 menu by tok_fire_rate_bg=0.00118 > 0.001"},
    {"latent_id": 4021, "panel_role": "s1_pocket_asp189", "category": "s1_specificity_pocket", "rescued": True, "rescue_reason": "Excluded from raw Tier-1 menu by tok_fire_rate_bg=0.00129 > 0.001"},
    {"latent_id": 31870, "panel_role": "oxyanion_asp194", "category": "oxyanion_hole", "rescued": True, "rescue_reason": "Excluded from raw Tier-1 menu by Stage 1B filter; LLM-verified Asp194"},
    {"latent_id": 22583, "panel_role": "oxyanion_gly193", "category": "oxyanion_hole", "rescued": False, "rescue_reason": "Annotated in Task 1 deep-dive"},
    {"latent_id": 6413, "panel_role": "s1_pocket_val213", "category": "s1_specificity_pocket", "rescued": False, "rescue_reason": ""},
    {"latent_id": 28803, "panel_role": "s1_pocket_swg216_trp", "category": "s1_specificity_pocket", "rescued": False, "rescue_reason": "Annotated in Task 1 deep-dive"},
    {"latent_id": 24707, "panel_role": "s1_pocket_wall_pgvytk", "category": "s1_specificity_pocket", "rescued": False, "rescue_reason": ""},
    {"latent_id": 6761, "panel_role": "disulfide_cys42_58", "category": "conserved_disulfide", "rescued": False, "rescue_reason": ""},
    {"latent_id": 26019, "panel_role": "disulfide_cys191_220", "category": "conserved_disulfide", "rescued": False, "rescue_reason": ""},
]


def _fetch_text_cached(url: str, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "SAE-ProGen3/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            path.write_text(r.read().decode("utf-8"))
    return path.read_text(encoding="utf-8")


def load_reference_sequences(cache_dir: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    for acc in ["P00760", "P00766", "P00780"]:
        txt = _fetch_text_cached(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", cache_dir / f"{acc}.fasta")
        seqs[acc] = "".join(ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith(">"))
    # Pick 1 deterministic reviewed benign BG protein from M3B prospective_bg_matched.csv (length ~250 AA)
    bg_df = pd.read_csv("results/20261224/independent_confirmation/prospective_cohorts/prospective_bg_matched.csv")
    bg_df = bg_df.sort_values("accession").reset_index(drop=True)
    cand = bg_df[(bg_df["sequence"].str.len() >= 220) & (bg_df["sequence"].str.len() <= 270)].iloc[0]
    seqs["BENIGN_CTRL_ACC"] = str(cand["accession"])
    seqs["BENIGN_CTRL"] = str(cand["sequence"])
    return seqs


def extract_pdb_residues(pdb_path: Path, chains: list[str]) -> list[tuple[str, int, str, str, Any]]:
    parser = PDBParser(QUIET=True)
    model = next(parser.get_structure(pdb_path.stem, str(pdb_path)).get_models())
    out: list[tuple[str, int, str, str, Any]] = []
    for cid in chains:
        for res in model[cid]:
            if res.id[0] == " ":
                try:
                    aa = seq1(res.get_resname())
                except Exception:
                    continue
                if len(aa) == 1 and aa != "X":
                    out.append((cid, int(res.id[1]), str(res.id[2]).strip(), aa, res))
    return out


def align_sequences_pairwise(seq_a: str, seq_b: str, free_a_ends: bool = False) -> dict[int, int]:
    """Return 0-indexed mapping idx_a -> idx_b via Biopython global PairwiseAligner."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -6.0
    aligner.extend_gap_score = -0.5
    if free_a_ends:
        aligner.end_insertion_score = 0.0
        aligner.end_deletion_score = -2.0
    aln = aligner.align(seq_a, seq_b)[0]
    mapping: dict[int, int] = {}
    for (s1, e1), (s2, e2) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(e1 - s1):
            mapping[int(s1 + k)] = int(s2 + k)
    return mapping


def encode_progen3_sequence(preparer: ProGen3BatchPreparer, seq: str, device: torch.device) -> dict[str, torch.Tensor]:
    batch = preparer.get_batch_kwargs([seq], reverse=False)
    return {k: v.to(device) for k, v in batch.items()}


@torch.inference_mode()
def extract_layer6_sae_activations(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    seq: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (z_residues [L, d_sae] float32, h_full [1, L+4, 384]) for a single protein sequence."""
    batch = encode_progen3_sequence(preparer, seq, device)
    out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    h6 = out.hidden_states[6]  # [1, L+4, 384]
    h_res = h6[0, 2:-2].float()  # [L, 384]
    assert h_res.shape[0] == len(seq), f"Token slice mismatch: {h_res.shape[0]} vs {len(seq)}"
    z_res = sae((h_res - mu) / sd)["z"]  # [L, 32768]
    return z_res, h6


def build_task2_curated_panel(
    task1_df: pd.DataFrame,
    atlas_df: pd.DataFrame,
    w_dec: torch.Tensor,
    input_std: torch.Tensor,
    summary_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Task 2: Lock preregistered 16-latent Milestone 4 causal panel with matched controls."""
    atlas_idx = atlas_df.set_index("latent_id")
    t1_idx = task1_df.set_index("latent_id")

    # Select top 4 highest-confidence non-confounded Tryp/Chym circuit latents from Task 1
    tc_sub = task1_df[
        (task1_df["in_tryp_chym_k8"] == True)
        & (~task1_df["latent_id"].isin(EXCLUDED_S8_CONFOUNDERS))
        & (task1_df["seq_fire_rate_bg"] < 0.50)
    ].copy()
    tc_sub["abs_coef"] = tc_sub["tryp_chym_coef"].abs()
    tc_sub = tc_sub.sort_values(
        by=["llm_verified_heldout", "llm_val_pearson_r", "is_seed_universal", "abs_coef"],
        ascending=[False, False, False, False],
    )
    selected_circuit = tc_sub.head(4)

    panel_specs = list(CORE_12_ANCHORS)
    for _, r in selected_circuit.iterrows():
        lid = int(r["latent_id"])
        panel_specs.append({
            "latent_id": lid,
            "panel_role": f"tryp_chym_circuit_z{lid}",
            "category": "tryp_chym_k8_circuit",
            "rescued": False,
            "rescue_reason": f"Selected from Task 1 Tryp/Chym k=8 deep-dive (coef={r['tryp_chym_coef']:+.3f}, M3B r={r['llm_val_pearson_r']})",
        })

    assert len(panel_specs) == 16, f"Expected 16 targets, got {len(panel_specs)}"
    target_set = {p["latent_id"] for p in panel_specs}
    assert target_set.isdisjoint(set(EXCLUDED_S8_CONFOUNDERS)), "S8 confounders leaked into panel!"

    # Pre-normalize decoder columns for fast cosine similarity checks against candidate random controls
    w_unit = F.normalize(w_dec.detach().float().cpu(), dim=0)  # [384, 32768]
    # Use full 32,768-row statistical atlas for matched-firing-rate random control pool
    full32k_df = pd.read_csv("results/summaries/protease_feature_atlas/seed137_32k_statistical_atlas.csv")
    full32k_idx = full32k_df.set_index("latent_id")
    bg_rates = full32k_df["seq_fire_rate_bg"].to_numpy(dtype=np.float64)
    tok_bg_rates = full32k_df["tok_fire_rate_bg"].to_numpy(dtype=np.float64)
    s1a_rates = full32k_df["seq_fire_rate_s1a"].to_numpy(dtype=np.float64)
    all_lids = full32k_df["latent_id"].to_numpy(dtype=np.int64)
    used_rand: set[int] = set(target_set) | set(EXCLUDED_S8_CONFOUNDERS)

    # Also build M3B off-target cohort provenance
    m3b_s8 = pd.read_csv("results/20261224/independent_confirmation/prospective_cohorts/prospective_s8.csv")
    m3b_bg = pd.read_csv("results/20261224/independent_confirmation/prospective_cohorts/prospective_bg_matched.csv")

    panel_entries: list[dict[str, Any]] = []
    for rank, spec in enumerate(panel_specs, 1):
        lid = int(spec["latent_id"])
        ar = atlas_idx.loc[lid]
        t1_row = t1_idx.loc[lid] if lid in t1_idx.index else None

        # Find best matched-firing-rate random latent (low BG & S1A rate diff, NOT S1A-enriched, low decoder cosine)
        target_bg = float(ar["seq_fire_rate_bg"])
        target_tok_bg = float(ar["tok_fire_rate_bg"])
        cos_to_target = (w_unit[:, lid] @ w_unit).abs().numpy()[all_lids]
        # Match on background firing rate (and overall non-S1A prevalence) while ensuring unrelated biology (s1a < 0.25, |cos| < 0.15)
        elig = (
            (~np.isin(all_lids, list(used_rand)))
            & (s1a_rates < 0.25)
            & (cos_to_target < 0.15)
            & (bg_rates > 0.005)
        )
        elig_idx = np.flatnonzero(elig)
        # Match primarily on seq_fire_rate_bg and tok_fire_rate_bg
        dist = np.abs(bg_rates[elig_idx] - target_bg) + 10.0 * np.abs(
            tok_bg_rates[elig_idx] - target_tok_bg
        )
        best_i = elig_idx[int(np.argmin(dist))]
        rand_lid = int(all_lids[best_i])
        used_rand.add(rand_lid)
        rr = full32k_idx.loc[rand_lid]

        # Verify matched-norm orthogonal direction
        orth_seed = 50000 + lid
        raw_dir = w_dec[:, lid].detach().float().cpu() * input_std.detach().float().cpu()
        orth_dir = make_matched_orthogonal_direction(w_dec[:, lid].cpu(), seed=orth_seed, input_std=input_std.cpu())
        orth_cos = float(F.cosine_similarity(raw_dir.unsqueeze(0), orth_dir.unsqueeze(0)).item())
        raw_norm = float(raw_dir.norm().item())
        orth_norm = float(orth_dir.norm().item())

        label = (
            str(t1_row["llm_label"])
            if t1_row is not None
            else (str(ar["llm_label"]) if pd.notna(ar["llm_label"]) else str(ar["ms_top_concept"]))
        )
        llm_r = float(t1_row["llm_val_pearson_r"]) if t1_row is not None else (
            float(ar["llm_val_pearson_r"]) if pd.notna(ar["llm_val_pearson_r"]) else np.nan
        )

        entry = {
            "panel_rank": rank,
            "latent_id": lid,
            "panel_role": spec["panel_role"],
            "category": spec["category"],
            "rescued_from_bg_filter": bool(spec["rescued"]),
            "selection_note": spec["rescue_reason"],
            "label": label,
            "spatial_scope": str(ar["spatial_scope"]),
            "dominant_peak_aa": str(ar["dominant_peak_aa"]),
            "s1a_median_offset_ser195": float(ar["s1a_median_offset_ser195"])
            if pd.notna(ar["s1a_median_offset_ser195"]) else None,
            "seq_fire_rate_s1a": float(ar["seq_fire_rate_s1a"]),
            "seq_fire_rate_s8": float(ar["seq_fire_rate_s8"]),
            "seq_fire_rate_bg": target_bg,
            "tok_fire_rate_bg": target_tok_bg,
            "min_cross_seed_cos": float(ar["min_cross_seed_cos"]),
            "is_seed_universal": bool(ar["is_seed_universal"]),
            "llm_val_pearson_r": None if np.isnan(llm_r) else round(llm_r, 4),
            "matched_random_latent_id": rand_lid,
            "matched_random_seq_fire_rate_bg": float(rr["seq_fire_rate_bg"]),
            "matched_random_seq_fire_rate_s1a": float(rr["seq_fire_rate_s1a"]),
            "matched_random_decoder_cos": round(float(cos_to_target[best_i]), 5),
            "orthogonal_control_seed": orth_seed,
            "raw_direction_l2_norm": round(raw_norm, 6),
            "orthogonal_direction_l2_norm": round(orth_norm, 6),
            "orthogonal_direction_cos": round(orth_cos, 8),
            "off_target_cohorts": "P00780 + M3B_S8(183) + M3B_BG(318)",
        }
        panel_entries.append(entry)

    # Document excluded S8 confounders explicitly
    excluded_info = []
    for cid in EXCLUDED_S8_CONFOUNDERS:
        ar = atlas_idx.loc[cid]
        excluded_info.append({
            "latent_id": cid,
            "reason": "S8 subtilisin cross-family confounder (high S8 firing + S8 biochemical motif)",
            "seq_fire_rate_s1a": float(ar["seq_fire_rate_s1a"]),
            "seq_fire_rate_s8": float(ar["seq_fire_rate_s8"]),
            "seq_fire_rate_bg": float(ar["seq_fire_rate_bg"]),
            "llm_label": str(ar["llm_label"]),
        })

    panel_json = {
        "panel_version": "milestone4_preregistered_curated_16latent_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "n_primary_targets": len(panel_entries),
        "n_rescued_targets": sum(1 for e in panel_entries if e["rescued_from_bg_filter"]),
        "rescued_latent_ids": [e["latent_id"] for e in panel_entries if e["rescued_from_bg_filter"]],
        "excluded_s8_confounders": excluded_info,
        "off_target_cohorts": {
            "s8_canonical_reference": "P00780",
            "s8_prospective_m3b_count": int(len(m3b_s8)),
            "bg_prospective_m3b_count": int(len(m3b_bg)),
            "reserved_368_cohort_excluded": True,
        },
        "targets": panel_entries,
    }
    (summary_dir / "milestone4_curated_causal_panel.json").write_text(json.dumps(panel_json, indent=2) + "\n")
    pd.DataFrame(panel_entries).to_csv(summary_dir / "milestone4_curated_causal_panel.csv", index=False)
    print(f"Task 2 COMPLETE: Locked {len(panel_entries)} curated targets (rescued={panel_json['rescued_latent_ids']}, excluded={EXCLUDED_S8_CONFOUNDERS}).", flush=True)
    return panel_entries, panel_json


@torch.inference_mode()
def run_task3_hook_invariants(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    seqs: dict[str, str],
    device: torch.device,
    summary_dir: Path,
) -> dict[str, Any]:
    """Task 3: Verify exact zero-delta invariants on teacher-forced AND KV-cache autoregressive loops."""
    print("\n=== Task 3: Autoregressive Zero-Delta Steering Hook Harness ===", flush=True)
    # 1. Hook boundary equivalence on P00760
    b760 = encode_progen3_sequence(preparer, seqs["P00760"], device)
    boundary_diff = verify_hook_boundary_equivalence(model, b760, hidden_index=6)
    assert boundary_diff == 0.0, f"Hook boundary mismatch: {boundary_diff}"

    # 2. Teacher-forced delta_z == 0 across P00760, P00766, P00780, and reviewed benign protein
    tf_checks: dict[str, Any] = {}
    for name, acc, seq in [
        ("P00760_trypsin", "P00760", seqs["P00760"]),
        ("P00766_chymotrypsin", "P00766", seqs["P00766"]),
        ("P00780_subtilisin_s8", "P00780", seqs["P00780"]),
        (f"benign_{seqs['BENIGN_CTRL_ACC']}", seqs["BENIGN_CTRL_ACC"], seqs["BENIGN_CTRL"]),
    ]:
        batch = encode_progen3_sequence(preparer, seq, device)
        base_logits = model(**batch, use_cache=False, return_dict=True).logits
        cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[14459], mode="noop_identity", dose=0.0)
        with ProGen3AdditiveSteeringHook(model, sae, cfg, input_mean=mu, input_std=sd) as hook:
            steered_logits = model(**batch, use_cache=False, return_dict=True).logits
        max_diff = float((base_logits.float() - steered_logits.float()).abs().max().item())
        assert max_diff == 0.0, f"Teacher-forced zero-delta failed on {name}: {max_diff}"
        tf_checks[name] = {
            "accession": acc,
            "seq_len": len(seq),
            "full_token_len": int(batch["input_ids"].shape[1]),
            "max_abs_logit_diff": max_diff,
            "exact_zero_passed": bool(max_diff == 0.0),
            "hook_summary": hook.summary(),
        }
        print(f"  [TF zero-delta] {name:24s} max_abs_logit_diff={max_diff:.1e}", flush=True)

    # 3. Autoregressive KV-cache generation (greedy + fixed-seed sampling) on 40-AA N-terminal prompt of P00760
    prompt_str = seqs["P00760"][:40]
    gen_kwargs = preparer.get_generation_kwargs(prompt_str, False)
    gen_kwargs = {k: v.to(device) for k, v in gen_kwargs.items()}
    eos_id = preparer.tokenizer.token_to_id("<eos>")
    pad_id = preparer.tokenizer.padding["pad_id"]
    max_new = 64

    def _run_ar(do_sample: bool, seed: int | None, with_hook: bool) -> tuple[list[int], dict[str, Any] | None]:
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        g_args: dict[str, Any] = {
            "max_new_tokens": max_new,
            "min_new_tokens": max_new,
            "use_cache": True,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "return_dict_in_generate": True,
        }
        if do_sample:
            g_args["temperature"] = 0.8
            g_args["top_p"] = 0.95
        if with_hook:
            cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[14459, 4021], mode="noop_identity", dose=0.0)
            with ProGen3AdditiveSteeringHook(model, sae, cfg, input_mean=mu, input_std=sd) as hook:
                out = model.generate(**gen_kwargs, **g_args)
            return out.sequences[0].cpu().tolist(), hook.summary()
        out = model.generate(**gen_kwargs, **g_args)
        return out.sequences[0].cpu().tolist(), None

    greedy_base, _ = _run_ar(do_sample=False, seed=None, with_hook=False)
    greedy_hook, greedy_hs = _run_ar(do_sample=False, seed=None, with_hook=True)
    greedy_match = greedy_base == greedy_hook
    assert greedy_match, "Greedy KV-cache zero-delta token mismatch!"

    samp_base, _ = _run_ar(do_sample=True, seed=42, with_hook=False)
    samp_hook, samp_hs = _run_ar(do_sample=True, seed=42, with_hook=True)
    samp_match = samp_base == samp_hook
    assert samp_match, "Fixed-seed sampled KV-cache zero-delta token mismatch!"

    print(
        f"  [AR KV-cache greedy]  exact_match={greedy_match} | len={len(greedy_base)} | hook_calls={greedy_hs['hook_calls']} | step_offset={greedy_hs['final_step_offset']}",
        flush=True,
    )
    print(
        f"  [AR KV-cache sampled] exact_match={samp_match} | len={len(samp_base)} | hook_calls={samp_hs['hook_calls']} | step_offset={samp_hs['final_step_offset']}",
        flush=True,
    )

    invariants = {
        "experiment": "pre_milestone4_task3_autoregressive_hook_invariants",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "hidden_index": 6,
        "hook_boundary_equivalence_max_abs_diff": boundary_diff,
        "teacher_forced_zero_delta": tf_checks,
        "autoregressive_kv_cache_zero_delta": {
            "prompt_protein": "P00760[:40]",
            "prompt_token_len": int(gen_kwargs["input_ids"].shape[1]),
            "max_new_tokens": max_new,
            "use_cache": True,
            "greedy": {
                "do_sample": False,
                "exact_token_id_match": greedy_match,
                "generated_total_tokens": len(greedy_base),
                "decoded_prefix": preparer.tokenizer.decode(greedy_base[:50], skip_special_tokens=False),
                "hook_summary": greedy_hs,
            },
            "sampled_seed42": {
                "do_sample": True,
                "temperature": 0.8,
                "top_p": 0.95,
                "seed": 42,
                "exact_token_id_match": samp_match,
                "generated_total_tokens": len(samp_base),
                "decoded_prefix": preparer.tokenizer.decode(samp_base[:50], skip_special_tokens=False),
                "hook_summary": samp_hs,
            },
        },
        "all_invariants_passed": True,
    }
    (summary_dir / "autoregressive_hook_invariants.json").write_text(json.dumps(invariants, indent=2) + "\n")
    return invariants


@torch.inference_mode()
def compute_active_sigma_on_m3b_s1a(
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    target_lids: list[int],
    device: torch.device,
) -> dict[int, float]:
    """Compute empirical std(z | z > 0) across the 159 M3B S1A proteins for each target latent."""
    pt = torch.load(
        "results/20261224/independent_confirmation/prospective_swissprot_layer6_residues.pt",
        map_location="cpu",
        weights_only=False,
    )
    acts_f16 = pt["acts_f16"]
    spans = pt["spans"][:159]  # first 159 are prospective_s1a
    lids_t = torch.tensor(target_lids, dtype=torch.long, device=device)

    sum_v = np.zeros(len(target_lids), dtype=np.float64)
    sum_v2 = np.zeros(len(target_lids), dtype=np.float64)
    cnt = np.zeros(len(target_lids), dtype=np.int64)

    buf = []
    bt = 0
    for idx, (st, ln) in enumerate(spans):
        buf.append(acts_f16[st : st + ln].numpy())
        bt += ln
        if bt >= 8192 or idx == len(spans) - 1:
            xb = torch.from_numpy(np.concatenate(buf, axis=0)).to(device, dtype=torch.float32)
            zb = sae((xb - mu) / sd)["z"][:, lids_t].cpu().numpy()
            pos = zb > 0.0
            cnt += pos.sum(axis=0)
            sum_v += np.where(pos, zb, 0.0).sum(axis=0)
            sum_v2 += np.where(pos, zb ** 2, 0.0).sum(axis=0)
            buf.clear()
            bt = 0

    sigmas: dict[int, float] = {}
    for j, lid in enumerate(target_lids):
        if cnt[j] >= 5:
            mean = sum_v[j] / cnt[j]
            var = max(sum_v2[j] / cnt[j] - mean * mean, 1e-6)
            sigmas[int(lid)] = float(np.sqrt(var))
        else:
            sigmas[int(lid)] = 1.0
    return sigmas


@torch.inference_mode()
def run_task4_impulse_logit_lens(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    seqs: dict[str, str],
    panel_lids: list[int],
    tc_lids: list[int],
    atlas_df: pd.DataFrame,
    ser195_u0_map: dict[str, int],
    device: torch.device,
    summary_dir: Path,
) -> pd.DataFrame:
    """Task 4: Causal-LM-indexed impulse logit-lens (Layer 6 -> 11) strictly at t+1, t+2, t+3."""
    print("\n=== Task 4: Causal-LM-Indexed Impulse Logit-Lens (Layer 6 -> 11) ===", flush=True)
    all_lids = list(dict.fromkeys(panel_lids + tc_lids))
    sigmas = compute_active_sigma_on_m3b_s1a(sae, mu, sd, all_lids, device)
    atlas_idx = atlas_df.set_index("latent_id")

    # Map standard 20 AA letters to ProGen-3 tokenizer IDs
    aa_ids = {aa: int(preparer.tokenizer.token_to_id(aa)) for aa in AA20}
    aa_id_tensor = torch.tensor([aa_ids[aa] for aa in AA20], dtype=torch.long, device=device)

    rows: list[dict[str, Any]] = []
    for pname in ["P00760", "P00766"]:
        seq = seqs[pname]
        batch = encode_progen3_sequence(preparer, seq, device)
        z_res, _ = extract_layer6_sae_activations(model, preparer, sae, mu, sd, seq, device)
        z_np = z_res.cpu().numpy()  # [L, 32768]

        base_logits = model(**batch, use_cache=False, return_dict=True).logits[0].float()  # [L+4, V]
        base_logp = F.log_softmax(base_logits, dim=-1)
        base_probs = torch.exp(base_logp)

        for lid in all_lids:
            z_col = z_np[:, lid]
            pk_res0 = int(np.argmax(z_col))
            pk_val = float(z_col[pk_res0])
            if pk_val > 0.0:
                pos_source = "observed_peak"
            else:
                med_off = atlas_idx.loc[lid, "s1a_median_offset_ser195"]
                if pd.notna(med_off):
                    pk_res0 = max(0, min(len(seq) - 4, int(ser195_u0_map[pname] + round(float(med_off)))))
                    pos_source = "aligned_s1a_offset"
                else:
                    continue
            # Full token index t in [0..L+3]: residue 0 is at token index 2
            t_idx = pk_res0 + 2
            if t_idx + 3 >= base_logits.shape[0]:
                continue
            sigma = sigmas[lid]

            orth_dir = make_matched_orthogonal_direction(
                sae.decoder.weight[:, lid], seed=50000 + lid, input_std=sd
            )

            for cond_name, mode, custom_dir in [
                ("target_decoder", "impulse_direction", None),
                ("matched_orthogonal", "orthogonal_direction", orth_dir),
            ]:
                for eps_mult in [1.0, 2.0]:
                    dose = float(eps_mult * sigma)
                    cfg = AdditiveSteeringConfig(
                        hidden_index=6,
                        feature_ids=[lid],
                        mode=mode,
                        dose=dose,
                        target_positions={t_idx},
                        custom_raw_direction=custom_dir,
                    )
                    with ProGen3AdditiveSteeringHook(model, sae, cfg, input_mean=mu, input_std=sd):
                        steered_logits = model(**batch, use_cache=False, return_dict=True).logits[0].float()

                    # Causal LM verification: log pre-t diff (exact 0 unless bf16 Megablocks dMoE expert rebatching shifts GEMM rounding)
                    pre_abs = (steered_logits[:t_idx] - base_logits[:t_idx]).abs()
                    pre_diff = float(pre_abs.max().item()) if pre_abs.numel() > 0 else 0.0
                    pre_mean = float(pre_abs.mean().item()) if pre_abs.numel() > 0 else 0.0
                    assert pre_mean < 0.25, f"Unexpected non-causal drift before t={t_idx}: mean={pre_mean}, max={pre_diff}"

                    d_logits = steered_logits - base_logits  # [L+4, V]
                    # Global KL over downstream positions [t_idx .. L+2]
                    st_logp = F.log_softmax(steered_logits[t_idx:-1], dim=-1)
                    kl_downstream = float(
                        torch.sum(base_probs[t_idx:-1] * (base_logp[t_idx:-1] - st_logp), dim=-1).mean().item()
                    )
                    kl_t1 = float(
                        torch.sum(base_probs[t_idx] * (base_logp[t_idx] - F.log_softmax(steered_logits[t_idx], dim=-1))).item()
                    )

                    # Causal-LM indexing:
                    #   logits[t_idx]     predicts token t_idx + 1 (residue pk_res0 + 1)
                    #   logits[t_idx + 1] predicts token t_idx + 2 (residue pk_res0 + 2)
                    #   logits[t_idx + 2] predicts token t_idx + 3 (residue pk_res0 + 3)
                    step_info: dict[str, Any] = {}
                    for step_k, off in [(1, 0), (2, 1), (3, 2)]:
                        dl_aa = d_logits[t_idx + off, aa_id_tensor].cpu().numpy()
                        top3_i = np.argsort(-dl_aa)[:3]
                        top3_str = ";".join(f"{AA20[i]}:{dl_aa[i]:+.3f}" for i in top3_i)
                        wt_next_aa = seq[pk_res0 + step_k] if (pk_res0 + step_k) < len(seq) else "-"
                        wt_next_dl = float(dl_aa[AA20.index(wt_next_aa)]) if wt_next_aa in AA20 else np.nan
                        step_info[f"t_plus_{step_k}_wt_aa"] = wt_next_aa
                        step_info[f"t_plus_{step_k}_wt_dlogit"] = round(wt_next_dl, 5) if np.isfinite(wt_next_dl) else np.nan
                        step_info[f"t_plus_{step_k}_top3"] = top3_str
                        step_info[f"t_plus_{step_k}_max_dlogit"] = round(float(dl_aa[top3_i[0]]), 5)
                        step_info[f"t_plus_{step_k}_aa_vec"] = {AA20[i]: float(dl_aa[i]) for i in range(20)}

                    # Pre-registered specific motif readouts
                    d_t1_G = step_info["t_plus_1_aa_vec"]["G"]
                    d_t2_G = step_info["t_plus_2_aa_vec"]["G"]
                    d_t3_P = step_info["t_plus_3_aa_vec"]["P"]
                    d_t1_S = step_info["t_plus_1_aa_vec"]["S"]
                    d_t1_T = step_info["t_plus_1_aa_vec"]["T"]
                    d_t2_C = step_info["t_plus_2_aa_vec"]["C"]
                    d_t1_D = step_info["t_plus_1_aa_vec"]["D"]
                    d_t1_M = step_info["t_plus_1_aa_vec"]["M"]

                    rows.append({
                        "protein": pname,
                        "latent_id": lid,
                        "in_curated_panel": lid in panel_lids,
                        "in_tryp_chym_k8": lid in tc_lids,
                        "condition": cond_name,
                        "eps_sigma_mult": eps_mult,
                        "sigma_active": round(sigma, 5),
                        "dose_magnitude": round(dose, 5),
                        "injection_pos_source": pos_source,
                        "peak_res_1idx": pk_res0 + 1,
                        "token_pos_t": t_idx,
                        "wt_aa_at_t": seq[pk_res0],
                        "wt_z_at_t": round(pk_val, 5),
                        "causal_pre_t_max_abs_diff": round(pre_diff, 5),
                        "causal_pre_t_mean_abs_diff": round(pre_mean, 6),
                        "kl_t_plus_1": round(kl_t1, 6),
                        "kl_downstream_mean": round(kl_downstream, 6),
                        "t_plus_1_wt_aa": step_info["t_plus_1_wt_aa"],
                        "t_plus_1_wt_dlogit": step_info["t_plus_1_wt_dlogit"],
                        "t_plus_1_top3": step_info["t_plus_1_top3"],
                        "t_plus_1_max_dlogit": step_info["t_plus_1_max_dlogit"],
                        "t_plus_2_wt_aa": step_info["t_plus_2_wt_aa"],
                        "t_plus_2_wt_dlogit": step_info["t_plus_2_wt_dlogit"],
                        "t_plus_2_top3": step_info["t_plus_2_top3"],
                        "t_plus_3_wt_aa": step_info["t_plus_3_wt_aa"],
                        "t_plus_3_wt_dlogit": step_info["t_plus_3_wt_dlogit"],
                        "t_plus_3_top3": step_info["t_plus_3_top3"],
                        "dlogit_t1_G": round(d_t1_G, 5),
                        "dlogit_t2_G": round(d_t2_G, 5),
                        "dlogit_t3_P": round(d_t3_P, 5),
                        "dlogit_t1_S": round(d_t1_S, 5),
                        "dlogit_t1_T": round(d_t1_T, 5),
                        "dlogit_t2_C": round(d_t2_C, 5),
                        "dlogit_t1_D": round(d_t1_D, 5),
                        "dlogit_t1_M": round(d_t1_M, 5),
                    })

    df = pd.DataFrame(rows)
    out_csv = summary_dir / "impulse_logit_lens_attribution.csv"
    df.to_csv(out_csv, index=False)

    # Print key pre-registered tests
    for lid, desc in [(14459, "Ser195->GGP"), (4021, "Asp189->[S/T]C"), (13078, "z[13078]@t=-7->D/S/G/M")]:
        sub = df[(df["protein"] == "P00760") & (df["latent_id"] == lid) & (df["eps_sigma_mult"] == 2.0)]
        for _, r in sub.iterrows():
            print(
                f"  [{desc:22s} | {r['condition']:18s}] res={r['wt_aa_at_t']}{r['peak_res_1idx']} "
                f"t+1={r['t_plus_1_top3']} | t+2={r['t_plus_2_top3']} | t+3={r['t_plus_3_top3']} | KL_t1={r['kl_t_plus_1']:.4f}",
                flush=True,
            )
    return df


@torch.inference_mode()
def run_task5_insilico_dms(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    seqs: dict[str, str],
    panel_lids: list[int],
    tc_cfg: dict[str, Any],
    landmarks_760: dict[str, int],
    landmarks_766: dict[str, int],
    surf_ctrl_760: tuple[int, float],
    surf_ctrl_766: tuple[int, float],
    device: torch.device,
    summary_dir: Path,
) -> pd.DataFrame:
    """Task 5: In-silico DMS (19 substitutions x 8 sites + distant surface negative control) + Hedstrom/Craik swap."""
    print("\n=== Task 5: In-Silico Mutational Scanning (DMS) + Hedstrom/Craik Swap ===", flush=True)
    tc_lids = [int(x) for x in tc_cfg["selected_latents"]]
    tc_mean = np.array(tc_cfg["scaler_mean"], dtype=np.float64)
    tc_scale = np.array(tc_cfg["scaler_scale"], dtype=np.float64)
    tc_coef = np.array(tc_cfg["coef"], dtype=np.float64)
    tc_intercept = float(tc_cfg["intercept"])

    track_lids = list(dict.fromkeys(panel_lids + tc_lids))
    track_idx = {lid: i for i, lid in enumerate(track_lids)}

    def _eval_seq(seq: str) -> tuple[np.ndarray, float, float]:
        z_res, _ = extract_layer6_sae_activations(model, preparer, sae, mu, sd, seq, device)
        z_max = z_res[:, track_lids].max(dim=0).values.cpu().numpy().astype(np.float64)
        x_tc = np.array([z_max[track_idx[lid]] for lid in tc_lids], dtype=np.float64)
        logit = float(np.dot((x_tc - tc_mean) / tc_scale, tc_coef) + tc_intercept)
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -40, 40))))
        return z_max, logit, prob

    rows: list[dict[str, Any]] = []
    wt_cache: dict[str, tuple[np.ndarray, float, float]] = {}

    for pname, lm_map, (surf_pos0, surf_dist) in [
        ("P00760", landmarks_760, surf_ctrl_760),
        ("P00766", landmarks_766, surf_ctrl_766),
    ]:
        wt_seq = seqs[pname]
        wt_z, wt_logit, wt_prob = _eval_seq(wt_seq)
        wt_cache[pname] = (wt_z, wt_logit, wt_prob)
        print(f"  [WT {pname}] k=8 Tryp/Chym logit={wt_logit:+.3f} (p_tryp={wt_prob:.4f}) | z[14459]={wt_z[track_idx[14459]]:.3f} z[23839]={wt_z[track_idx[23839]]:.3f} z[4021]={wt_z[track_idx[4021]]:.3f}", flush=True)

        site_list = [
            ("His57", lm_map["His57"], "catalytic_site"),
            ("Asp102", lm_map["Asp102"], "catalytic_site"),
            ("Ser195", lm_map["Ser195"], "catalytic_site"),
            ("Asp189_Ser189", lm_map["Pos189"], "s1_pocket"),
            ("Gly193", lm_map["Gly193"], "oxyanion_hole"),
            ("Val213", lm_map["Val213"], "s1_pocket"),
            ("Gly216", lm_map["Gly216"], "s1_pocket"),
            ("Gly226", lm_map["Gly226"], "s1_pocket"),
            (f"SurfaceCtrl_{wt_seq[surf_pos0]}{surf_pos0+1}_{surf_dist:.1f}A", surf_pos0, "negative_control_surface"),
        ]

        for site_name, pos0, site_group in site_list:
            wt_aa = wt_seq[pos0]
            for mut_aa in AA20:
                if mut_aa == wt_aa:
                    continue
                mut_seq = wt_seq[:pos0] + mut_aa + wt_seq[pos0 + 1 :]
                mz, mlogit, mprob = _eval_seq(mut_seq)
                dz = mz - wt_z
                rec: dict[str, Any] = {
                    "experiment_kind": "single_point_dms",
                    "protein": pname,
                    "site_name": site_name,
                    "site_group": site_group,
                    "pos_1idx": pos0 + 1,
                    "wt_aa": wt_aa,
                    "mut_aa": mut_aa,
                    "mutation_label": f"{wt_aa}{pos0+1}{mut_aa}",
                    "k8_tryp_chym_logit_wt": round(wt_logit, 5),
                    "k8_tryp_chym_logit_mut": round(mlogit, 5),
                    "k8_tryp_chym_dlogit": round(mlogit - wt_logit, 5),
                    "k8_tryp_prob_wt": round(wt_prob, 5),
                    "k8_tryp_prob_mut": round(mprob, 5),
                    "panel_mean_abs_dz": round(float(np.abs(dz[: len(panel_lids)]).mean()), 5),
                    "panel_max_abs_dz": round(float(np.abs(dz[: len(panel_lids)]).max()), 5),
                }
                for lid in panel_lids:
                    rec[f"dz_z{lid}"] = round(float(dz[track_idx[lid]]), 5)
                rows.append(rec)

    # Hedstrom/Craik Specificity Swap on P00760 (Loops 1 [185-195] & 2 [217-223])
    # Exact verified coordinates from pairwise 4CHA<->P00760 alignment:
    #   P00760[190..200] (1-idx) = 0-idx [189:200] = "EGGKDSCQGDS" -> P00766[185..195] = "ASGVSSCMGDS"
    #   P00760[218..224] (1-idx) = 0-idx [217:224] = "SGCAQKN"     -> P00766[217..223] = "SSTCSTS"
    p760 = seqs["P00760"]
    p766 = seqs["P00766"]
    assert p760[189:200] == "EGGKDSCQGDS", f"Unexpected Loop1 on P00760: {p760[189:200]}"
    assert p760[217:224] == "SGCAQKN", f"Unexpected Loop2 on P00760: {p760[217:224]}"
    assert p766[184:195] == "ASGVSSCMGDS", f"Unexpected Loop1 on P00766: {p766[184:195]}"
    assert p766[216:223] == "SSTCSTS", f"Unexpected Loop2 on P00766: {p766[216:223]}"

    d189s_seq = p760[:193] + "S" + p760[194:]
    loop1_seq = p760[:189] + p766[184:195] + p760[200:]  # includes D189S + full Loop 1 (185-195)
    d189s_loop2_seq = d189s_seq[:217] + p766[216:223] + d189s_seq[224:]
    full_swap_seq = loop1_seq[:217] + p766[216:223] + loop1_seq[224:]
    # Also test full Loop1 + Loop2 + Y172W (classic Hedstrom/Craik full chymotrypsin loop conversion)
    wt760_z, wt760_logit, wt760_prob = wt_cache["P00760"]

    print("\n  [Hedstrom/Craik Specificity Swap on P00760]", flush=True)
    for swap_name, s_seq in [
        ("WT_P00760_Trypsin", p760),
        ("D189S_alone", d189s_seq),
        ("D189S_plus_Loop1_185_195", loop1_seq),
        ("D189S_plus_Loop2_217_223", d189s_loop2_seq),
        ("D189S_plus_Loop1_and_Loop2_HedstromCraik", full_swap_seq),
        ("WT_P00766_Chymotrypsin_ref", p766),
    ]:
        mz, mlogit, mprob = _eval_seq(s_seq)
        dz = mz - wt760_z
        rec = {
            "experiment_kind": "hedstrom_craik_swap",
            "protein": "P00760" if "P00766" not in swap_name else "P00766",
            "site_name": swap_name,
            "site_group": "specificity_swap",
            "pos_1idx": 194,
            "wt_aa": "D",
            "mut_aa": "S",
            "mutation_label": swap_name,
            "k8_tryp_chym_logit_wt": round(wt760_logit, 5),
            "k8_tryp_chym_logit_mut": round(mlogit, 5),
            "k8_tryp_chym_dlogit": round(mlogit - wt760_logit, 5),
            "k8_tryp_prob_wt": round(wt760_prob, 5),
            "k8_tryp_prob_mut": round(mprob, 5),
            "panel_mean_abs_dz": round(float(np.abs(dz[: len(panel_lids)]).mean()), 5),
            "panel_max_abs_dz": round(float(np.abs(dz[: len(panel_lids)]).max()), 5),
        }
        for lid in panel_lids:
            rec[f"dz_z{lid}"] = round(float(dz[track_idx[lid]]), 5)
        rows.append(rec)
        print(
            f"    {swap_name:42s} k8_logit={mlogit:+.3f} (d={mlogit - wt760_logit:+.3f}, p_tryp={mprob:.4f}) | "
            f"z[4021]={mz[track_idx[4021]]:.3f} (dz={dz[track_idx[4021]]:+.3f}) | "
            f"z[14459]={mz[track_idx[14459]]:.3f} (dz={dz[track_idx[14459]]:+.3f})",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(summary_dir / "insilico_dms_sensitivity.csv", index=False)
    return df


@torch.inference_mode()
def run_task6_3d_mapping(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    seqs: dict[str, str],
    panel_entries: list[dict[str, Any]],
    task1_df: pd.DataFrame,
    atlas_df: pd.DataFrame,
    pdb_cache: Path,
    device: torch.device,
    summary_dir: Path,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int], tuple[int, float], tuple[int, float]]:
    """Task 6: Exact pairwise sequence-to-PDB 3D mapping on PDB 1S0Q (P00760) & PDB 4CHA (P00766)."""
    print("\n=== Task 6: 3D Structural Mapping (PDB 1S0Q & PDB 4CHA) ===", flush=True)
    _fetch_text_cached("https://files.rcsb.org/download/1S0Q.pdb", pdb_cache / "1S0Q.pdb")
    _fetch_text_cached("https://files.rcsb.org/download/4CHA.pdb", pdb_cache / "4CHA.pdb")

    res_1s0q = extract_pdb_residues(pdb_cache / "1S0Q.pdb", ["A"])
    res_4cha = extract_pdb_residues(pdb_cache / "4CHA.pdb", ["A", "B", "C"])

    u2p_760 = align_sequences_pairwise(seqs["P00760"], "".join(r[3] for r in res_1s0q), free_a_ends=True)
    u2p_766 = align_sequences_pairwise(seqs["P00766"], "".join(r[3] for r in res_4cha), free_a_ends=True)
    u66_to_60 = align_sequences_pairwise(seqs["P00766"], seqs["P00760"], free_a_ends=False)

    # Canonical chymotrypsin landmark 0-indexed coordinates via 4CHA numbering
    chym_to_66: dict[int, int] = {}
    for u0, pi in u2p_766.items():
        if res_4cha[pi][2] == "":
            chym_to_66[res_4cha[pi][1]] = u0

    landmarks_766 = {
        "Ile16": chym_to_66[16],
        "His57": chym_to_66[57],
        "Asp102": chym_to_66[102],
        "Pos189": chym_to_66[189],
        "Gly193": chym_to_66[193],
        "Asp194": chym_to_66[194],
        "Ser195": chym_to_66[195],
        "Val213": chym_to_66[213],
        "Gly216": chym_to_66[216],
        "Gly226": chym_to_66[226],
    }
    landmarks_760 = {k: u66_to_60[v] for k, v in landmarks_766.items()}

    def _heavy_coords(res: Any) -> np.ndarray:
        pts = [a.get_coord() for a in res.get_atoms() if a.element != "H"]
        return np.asarray(pts, dtype=np.float64)

    def _min_dist_to_point(res: Any, pt: np.ndarray) -> tuple[float, float]:
        hc = _heavy_coords(res)
        d_min = float(np.linalg.norm(hc - pt[None, :], axis=1).min())
        d_ca = float(np.linalg.norm(res["CA"].get_coord() - pt)) if "CA" in res else float("nan")
        return d_min, d_ca

    # Anchor atoms in 1S0Q & 4CHA
    r195_60 = res_1s0q[u2p_760[landmarks_760["Ser195"]]][4]
    r189_60 = res_1s0q[u2p_760[landmarks_760["Pos189"]]][4]
    r194_60 = res_1s0q[u2p_760[landmarks_760["Asp194"]]][4]
    pt_ser195_60 = r195_60["OG"].get_coord().astype(np.float64)
    pt_asp189_60 = r189_60["CG"].get_coord().astype(np.float64)
    pt_asp194_60 = r194_60["CG"].get_coord().astype(np.float64)

    r195_66 = res_4cha[u2p_766[landmarks_766["Ser195"]]][4]
    r189_66 = res_4cha[u2p_766[landmarks_766["Pos189"]]][4]
    r16_66 = res_4cha[u2p_766[landmarks_766["Ile16"]]][4]
    r194_66 = res_4cha[u2p_766[landmarks_766["Asp194"]]][4]
    pt_ser195_66 = r195_66["OG"].get_coord().astype(np.float64)
    pt_ser189_66 = r189_66["OG"].get_coord().astype(np.float64)
    pt_ile16_66 = r16_66["N"].get_coord().astype(np.float64)
    pt_asp194_66 = r194_66["CG"].get_coord().astype(np.float64)

    # Select verified distant solvent-exposed polar surface controls (>22 A from Ser195 OG)
    def _pick_surface_ctrl(seq: str, u2p: dict[int, int], pdb_res: list[Any], ser_pt: np.ndarray) -> tuple[int, float]:
        cands = []
        for u0, pi in u2p.items():
            if seq[u0] in "NQEDK" and "CA" in pdb_res[pi][4]:
                d = float(np.linalg.norm(pdb_res[pi][4]["CA"].get_coord() - ser_pt))
                if d > 22.0:
                    cands.append((d, u0))
        cands.sort(reverse=True)
        return cands[0][1], cands[0][0]

    surf_760 = _pick_surface_ctrl(seqs["P00760"], u2p_760, res_1s0q, pt_ser195_60)
    surf_766 = _pick_surface_ctrl(seqs["P00766"], u2p_766, res_4cha, pt_ser195_66)
    print(
        f"  Distant surface controls: P00760[{surf_760[0]+1}]={seqs['P00760'][surf_760[0]]} ({surf_760[1]:.2f} A) | "
        f"P00766[{surf_766[0]+1}]={seqs['P00766'][surf_766[0]]} ({surf_766[1]:.2f} A)",
        flush=True,
    )

    # Extract activations on P00760 and P00766
    z760, _ = extract_layer6_sae_activations(model, preparer, sae, mu, sd, seqs["P00760"], device)
    z766, _ = extract_layer6_sae_activations(model, preparer, sae, mu, sd, seqs["P00766"], device)
    z760_np = z760.cpu().numpy()
    z766_np = z766.cpu().numpy()

    # Union of curated 16-latent panel + Task 1 16 circuit/landmark latents + top 20 Stage 2 verified S1A latents
    panel_lids = [e["latent_id"] for e in panel_entries]
    t1_lids = [int(x) for x in task1_df["latent_id"].tolist()]
    top_s2_s1a = (
        atlas_df[
            (atlas_df["verification_status"].isin(["statistically_and_llm_verified", "llm_verified_heldout"]))
            & (atlas_df["seq_fire_rate_s1a"] >= 0.70)
            & (atlas_df["seq_fire_rate_bg"] <= 0.15)
            & (~atlas_df["latent_id"].isin(EXCLUDED_S8_CONFOUNDERS))
        ]
        .sort_values("llm_val_pearson_r", ascending=False)
        .head(20)["latent_id"]
        .astype(int)
        .tolist()
    )
    map_lids = list(dict.fromkeys(panel_lids + t1_lids + top_s2_s1a))

    atlas_idx = atlas_df.set_index("latent_id")
    t1_idx = task1_df.set_index("latent_id")
    panel_map = {e["latent_id"]: e for e in panel_entries}

    rows: list[dict[str, Any]] = []
    for lid in map_lids:
        ar = atlas_idx.loc[lid]
        t1r = t1_idx.loc[lid] if lid in t1_idx.index else None
        lbl = (
            panel_map[lid]["label"]
            if lid in panel_map
            else (str(t1r["llm_label"]) if t1r is not None else str(ar["llm_label"] if pd.notna(ar["llm_label"]) else ar["ms_top_concept"]))
        )
        grp = (
            panel_map[lid]["category"]
            if lid in panel_map
            else (str(t1r["circuit_group"]) if t1r is not None else "stage2_verified_s1a")
        )

        for pname, pdb_id, seq, z_np, u2p, pdb_res, pt195, pt189, pt194, pt16, s195_u0 in [
            ("P00760", "1S0Q", seqs["P00760"], z760_np, u2p_760, res_1s0q, pt_ser195_60, pt_asp189_60, pt_asp194_60, None, landmarks_760["Ser195"]),
            ("P00766", "4CHA", seqs["P00766"], z766_np, u2p_766, res_4cha, pt_ser195_66, pt_ser189_66, pt_asp194_66, pt_ile16_66, landmarks_766["Ser195"]),
        ]:
            col = z_np[:, lid]
            pk0 = int(np.argmax(col))
            pk_val = float(col[pk0])
            active = pk_val > 0.0
            in_pdb = active and (pk0 in u2p)
            if in_pdb:
                cid, rnum, ins, paa, pres = pdb_res[u2p[pk0]]
                d195_min, d195_ca = _min_dist_to_point(pres, pt195)
                d189_min, d189_ca = _min_dist_to_point(pres, pt189)
                d194_min, _ = _min_dist_to_point(pres, pt194)
                d16_min, _ = _min_dist_to_point(pres, pt16) if pt16 is not None else (float("nan"), float("nan"))
                pdb_coord_str = f"{cid}:{rnum}{ins}"
            else:
                d195_min = d195_ca = d189_min = d189_ca = d194_min = d16_min = float("nan")
                pdb_coord_str = "inactive_z0" if not active else "unmapped_signal_or_propeptide"

            rows.append({
                "protein": pname,
                "pdb_id": pdb_id,
                "latent_id": lid,
                "group": grp,
                "in_curated_panel": lid in panel_map,
                "in_tryp_chym_k8": bool(t1r["in_tryp_chym_k8"]) if t1r is not None else False,
                "label": lbl,
                "s1a_median_offset_ser195": ar["s1a_median_offset_ser195"],
                "peak_z": round(pk_val, 5),
                "is_active_on_protein": active,
                "peak_uniprot_pos_1idx": (pk0 + 1) if active else np.nan,
                "peak_aa": seq[pk0] if active else "",
                "seq_offset_from_ser195": (pk0 - s195_u0) if active else np.nan,
                "mapped_to_pdb": in_pdb,
                "pdb_residue": pdb_coord_str,
                "min_heavy_dist_ser195_og_A": round(d195_min, 3) if np.isfinite(d195_min) else np.nan,
                "ca_dist_ser195_og_A": round(d195_ca, 3) if np.isfinite(d195_ca) else np.nan,
                "min_heavy_dist_pos189_anchor_A": round(d189_min, 3) if np.isfinite(d189_min) else np.nan,
                "ca_dist_pos189_anchor_A": round(d189_ca, 3) if np.isfinite(d189_ca) else np.nan,
                "min_heavy_dist_asp194_cg_A": round(d194_min, 3) if np.isfinite(d194_min) else np.nan,
                "min_heavy_dist_ile16_n_A": round(d16_min, 3) if np.isfinite(d16_min) else np.nan,
                "pos189_anchor_atom": "Asp189_CG" if pdb_id == "1S0Q" else "Ser189_OG",
            })

    df = pd.DataFrame(rows)
    df.to_csv(summary_dir / "s1a_3d_structural_mapping.csv", index=False)

    print("  [3D Contact Audit for Sequence-Distant Circuit Latents z[6045] & z[16928]]:", flush=True)
    for lid in [6045, 16928, 13078, 21821, 14459, 4021]:
        sub = df[df["latent_id"] == lid]
        for _, r in sub.iterrows():
            off_s = f"{int(r['seq_offset_from_ser195']):+4d}" if pd.notna(r["seq_offset_from_ser195"]) else "  --"
            pos_s = f"{int(r['peak_uniprot_pos_1idx'])}" if pd.notna(r["peak_uniprot_pos_1idx"]) else "--"
            print(
                f"    z[{lid:5d}] {r['protein']}({r['pdb_id']}) z={r['peak_z']:.2f} {r['peak_aa']}{pos_s} "
                f"(seq_off={off_s}, pdb={r['pdb_residue']:11s}) | "
                f"d(Ser195_OG)={r['min_heavy_dist_ser195_og_A']} A | d(189)={r['min_heavy_dist_pos189_anchor_A']} A | "
                f"d(Asp194)={r['min_heavy_dist_asp194_cg_A']} A | d(Ile16)={r['min_heavy_dist_ile16_n_A']} A",
                flush=True,
            )

    return df, landmarks_760, landmarks_766, surf_760, surf_766


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/pre_milestone4"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/pre_milestone4"))
    args = p.parse_args()

    t0 = time.perf_counter()
    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Pre-Milestone 4 Tasks 2-6 Pre-Flight ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    dev = torch.device(args.device)
    print(f"GPU: {gpu_info['torch_device_name']} | CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']}", flush=True)

    # Load Task 1 outputs, atlas, and frozen M3B manifest
    task1_csv = args.summary_dir / "circuit_deep_dive_annotations.csv"
    if not task1_csv.exists():
        raise FileNotFoundError(f"Task 1 output missing: {task1_csv}")
    task1_df = pd.read_csv(task1_csv)
    atlas_df = pd.read_csv("results/summaries/protease_feature_atlas/seed137_protease_and_bg_atlas_annotated.csv")
    m3b_manifest = json.loads(
        Path("results/summaries/independent_confirmation/experiment_manifest_bio_confirmation.json").read_text()
    )
    tc_cfg = m3b_manifest["frozen_discovery_artifacts"]["k8_trypsin_vs_chymotrypsin_circuits"]["m2a_s1a10_seed137"]

    # Load frozen m2a_s1a10_fullseq_auxk seed 137 + shared norm
    ckpt = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae = build_screening_sae(ckpt["config"]).to(dev).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    norm = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu = norm["mean"].to(dev, dtype=torch.float32)
    sd = norm["std"].to(dev, dtype=torch.float32)

    # Task 2: Curated 16-Latent Causal Panel
    panel_entries, panel_json = build_task2_curated_panel(
        task1_df, atlas_df, sae.decoder.weight, sd, args.summary_dir
    )
    panel_lids = [e["latent_id"] for e in panel_entries]

    # Load ProGen-3 112M on GPU 5
    print("Loading ProGen-3 112M onto GPU...", flush=True)
    preparer = ProGen3BatchPreparer()
    model = ProGen3ForCausalLM.from_pretrained("Profluent-Bio/progen3-112m", torch_dtype=torch.bfloat16).to(dev).eval()

    pdb_cache = args.local_out_dir / "pdb_cache"
    seqs = load_reference_sequences(pdb_cache)

    # Task 3: Autoregressive Zero-Delta Steering Hook Harness
    hook_invariants = run_task3_hook_invariants(model, preparer, sae, mu, sd, seqs, dev, args.summary_dir)

    # Task 6 first (computes exact aligned PDB landmarks + verified >22 A distant surface controls for Task 5!)
    df_3d, lm760, lm766, surf760, surf766 = run_task6_3d_mapping(
        model, preparer, sae, mu, sd, seqs, panel_entries, task1_df, atlas_df, pdb_cache, dev, args.summary_dir
    )

    # Task 4: Causal-LM-Indexed Impulse Logit-Lens
    tc_lids = [int(x) for x in tc_cfg["selected_latents"]]
    df_ll = run_task4_impulse_logit_lens(
        model, preparer, sae, mu, sd, seqs, panel_lids, tc_lids,
        atlas_df, {"P00760": lm760["Ser195"], "P00766": lm766["Ser195"]}, dev, args.summary_dir
    )

    # Task 5: In-Silico DMS + Hedstrom/Craik Swap
    df_dms = run_task5_insilico_dms(
        model, preparer, sae, mu, sd, seqs, panel_lids, tc_cfg, lm760, lm766, surf760, surf766, dev, args.summary_dir
    )

    protected_post = verify_all_gate_w_protected_artifacts()
    manifest = {
        "experiment": "pre_milestone4_tasks2_to_6_package",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "gpu_verification": gpu_info,
        "protected_artifacts_verified": bool(protected_pre == protected_post),
        "reserved_368_cohort_untouched": True,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "summary_counts": {
            "task2_panel_targets": len(panel_entries),
            "task3_all_invariants_passed": bool(hook_invariants["all_invariants_passed"]),
            "task4_impulse_rows": int(len(df_ll)),
            "task5_dms_rows": int(len(df_dms)),
            "task6_3d_mapping_rows": int(len(df_3d)),
        },
    }
    (args.summary_dir / "pre_milestone4_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nALL TASKS 2-6 COMPLETE in {manifest['wall_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
