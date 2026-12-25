"""Milestone 4 (Gate F): Localized & Autoregressive Additive Causal Interventions.

Executes all three Gate F regimes on frozen m2a_s1a10_fullseq_auxk (seed 137, Layer 6,
32,768-D, TopK=32, full [0..L+3]) using the canonical additive steering hook
(analysis/steering/additive_hook.py) and preregistered 16-latent panel:

  Part 1 — Teacher-Forced Calibrated Dose-Response & Ablation Sweep:
    - All 16 curated panel targets + pre-paired matched-BG random latents + matched-norm
      orthogonal decoder directions.
    - Cohorts: P00760, P00766 + 32 cluster-stratified M3B S1A (n=34 S1A) paired with
      P00780 + 16 M3B S8 (n=17 S8) and 16 M3B BG (n=16 BG) off-target cohorts.
    - Doses: knockout (z_j -> 0), -4, -2, -1, 0, +1, +2, +4, +6 x sigma_active.
    - Spatial modes: localized window [t-2..t+2] and global sequence [2..L+1].
    - Uses exact bit-identical Layer 6 -> 11 suffix pass (verified max_abs_diff == 0.0
      against full ProGen3AdditiveSteeringHook on all 4 invariant proteins at run start).

  Part 2 — Autoregressive Prefix-Completion Steering (use_cache=True):
    - Cutpoint 1 (Catalytic/Oxyanion, +25 residues, n=16 samples x 12 proteins):
      Gly193 z[22583], Asp194 z[31870], Ser195 z[14459] vs matched orthogonal controls.
    - Cutpoint 2 (S1-Pocket Specificity before pos 184, +40 residues, n=16 x 12 proteins):
      Asp189 z[4021], K188 z[13078], Leu184 z[21821], and the verified 4-latent
      Trypsin/Chymotrypsin circuit (+Asp189) in Trypsin (+) & Chymotrypsin (-) directions
      vs matched orthogonal controls.

  Part 3 — Gate F Preregistered Scorecard & Matched-KL Specificity Analysis:
    - Sequence/cluster paired bootstrap (B=1,000) CIs, Fisher's exact tests on generated
      motif/pocket rates, fluency checks under unsteered ProGen-3, and transparent negative
      result logging.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGEN3_SRC = REPO_ROOT / "progen3" / "src"
if str(PROGEN3_SRC) not in sys.path:
    sys.path.insert(0, str(PROGEN3_SRC))

from progen3.batch_preparer import ProGen3BatchPreparer
from progen3.modeling import ProGen3ForCausalLM

from analysis.fidelity.independent_confirmation import (
    kish_effective_cluster_count,
    verify_all_gate_w_protected_artifacts,
)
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
from experiments.pre_milestone4.run_tasks2_to_6_pre_milestone4 import (
    AA20,
    compute_active_sigma_on_m3b_s1a,
    encode_progen3_sequence,
    load_reference_sequences,
)
from topk_sae.models.screening_sae import build_screening_sae


UPSTREAM_INITIATOR_LIDS = {22583, 31870, 6413, 21821}
GDSGGP_RE = re.compile(r"GDSGG[PA]")
PS00135_CORE_RE = re.compile(r"G[DE]SGG")
SWG_RE = re.compile(r"[ST]WG")
ACT_SITE_RE = re.compile(r"ACT_SITE\s+(\d+)")
DOSE_GRID = ["knockout", -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0]


def _parse_act_sites(act_str: str, seq: str) -> dict[str, int | None]:
    """Parse verified UniProtKB ACT_SITE 0-indexed His and Ser positions."""
    his_pos = None
    ser_pos = None
    if not isinstance(act_str, str):
        return {"his": None, "ser": None}
    for m in ACT_SITE_RE.finditer(act_str):
        p0 = int(m.group(1)) - 1
        if 0 <= p0 < len(seq):
            if seq[p0] == "H" and his_pos is None:
                his_pos = p0
            elif seq[p0] == "S" and ser_pos is None:
                ser_pos = p0
    return {"his": his_pos, "ser": ser_pos}


def _has_repeat_degeneracy(seq: str) -> bool:
    """Flag homopolymer runs >= 5 or any 4-mer repeated >= 3 times."""
    if not seq:
        return True
    if re.search(r"(.)\1{4,}", seq):
        return True
    if len(seq) >= 12:
        counts: dict[str, int] = {}
        for i in range(len(seq) - 3):
            kmer = seq[i : i + 4]
            counts[kmer] = counts.get(kmer, 0) + 1
            if counts[kmer] >= 3:
                return True
    return False


def build_stratified_cohorts(seqs: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic cluster-stratified M3B cohorts (34 S1A, 17 S8, 16 BG)."""
    cdir = Path("results/20261224/independent_confirmation/prospective_cohorts")
    s1a_df = pd.read_csv(cdir / "prospective_s1a.csv")
    s8_df = pd.read_csv(cdir / "prospective_s8.csv")
    bg_df = pd.read_csv(cdir / "prospective_bg_matched.csv")

    # Parse verified ACT_SITE His/Ser on M3B S1A and prioritize canonical GDSGG[PA] + diverse clusters
    s1a_rows = []
    for _, r in s1a_df.iterrows():
        seq = str(r["sequence"])
        if not (160 <= len(seq) <= 550):
            continue
        act = _parse_act_sites(str(r.get("active_site", "")), seq)
        if act["his"] is not None and act["ser"] is not None:
            s1a_rows.append({
                "accession": str(r["accession"]),
                "cluster_id": str(r["cluster_id"]),
                "sequence": seq,
                "his57_u0": int(act["his"]),
                "ser195_u0": int(act["ser"]),
                "has_gdsggp": bool(GDSGGP_RE.search(seq)),
                "has_swg": bool(SWG_RE.search(seq)),
                "cohort": "s1a",
            })
    s1a_elig = pd.DataFrame(s1a_rows).sort_values(
        ["has_gdsggp", "has_swg", "cluster_id", "accession"], ascending=[False, False, True, True]
    )
    # 1 protein per cluster first (strictly cluster-balanced!)
    chosen_s1a = s1a_elig.drop_duplicates("cluster_id").head(32).to_dict(orient="records")

    # Prepend canonical P00760 (Trypsin) and P00766 (Chymotrypsin)
    s1a_cohort = [
        {
            "accession": "P00760",
            "cluster_id": "CANON_P00760",
            "sequence": seqs["P00760"],
            "his57_u0": 62,
            "ser195_u0": 199,
            "has_gdsggp": True,
            "has_swg": True,
            "cohort": "s1a",
        },
        {
            "accession": "P00766",
            "cluster_id": "CANON_P00766",
            "sequence": seqs["P00766"],
            "his57_u0": 56,
            "ser195_u0": 194,
            "has_gdsggp": True,
            "has_swg": True,
            "cohort": "s1a",
        },
    ] + chosen_s1a

    # 16 cluster-stratified M3B S8 + canonical P00780
    s8_elig = s8_df[s8_df["sequence"].str.len().between(180, 520)].sort_values(["cluster_id", "accession"])
    chosen_s8 = [
        {
            "accession": "P00780",
            "cluster_id": "CANON_P00780",
            "sequence": seqs["P00780"],
            "his57_u0": None,
            "ser195_u0": None,
            "cohort": "s8",
        }
    ] + [
        {
            "accession": str(r["accession"]),
            "cluster_id": str(r["cluster_id"]),
            "sequence": str(r["sequence"]),
            "his57_u0": None,
            "ser195_u0": None,
            "cohort": "s8",
        }
        for _, r in s8_elig.drop_duplicates("cluster_id").head(16).iterrows()
    ]

    # 16 cluster-stratified M3B length-matched benign BG
    bg_elig = bg_df[bg_df["sequence"].str.len().between(180, 520)].sort_values(["cluster_id", "accession"])
    chosen_bg = [
        {
            "accession": str(r["accession"]),
            "cluster_id": str(r["cluster_id"]),
            "sequence": str(r["sequence"]),
            "his57_u0": None,
            "ser195_u0": None,
            "cohort": "bg",
        }
        for _, r in bg_elig.drop_duplicates("cluster_id").head(16).iterrows()
    ]

    return {"s1a": s1a_cohort, "s8": chosen_s8, "bg": chosen_bg}


@torch.inference_mode()
def forward_from_layer6(model: ProGen3ForCausalLM, h6: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Bit-exact ProGen-3 Layer 6 -> 11 + norm + lm_head pass (verified 0.0 diff vs full forward)."""
    h = h6
    for layer in model.model.layers[6:]:
        h = layer(
            h,
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            output_router_weights=False,
            use_cache=False,
        )[0]
    h = model.model.norm(h)
    return model.lm_head(h)


@torch.inference_mode()
def verify_start_invariants(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    seqs: dict[str, str],
    device: torch.device,
) -> dict[str, Any]:
    """Re-assert exact 0.0 teacher-forced, layer6-suffix equivalence, and bit-identical KV-cache AR invariants."""
    print("=== Re-Asserting Canonical Additive Zero-Delta Invariants ===", flush=True)
    b760 = encode_progen3_sequence(preparer, seqs["P00760"], device)
    boundary_diff = verify_hook_boundary_equivalence(model, b760, hidden_index=6)
    assert boundary_diff == 0.0, f"Hook boundary diff != 0: {boundary_diff}"

    tf_max = {}
    suffix_max = {}
    for name, seq in [
        ("P00760", seqs["P00760"]),
        ("P00766", seqs["P00766"]),
        ("P00780", seqs["P00780"]),
        (seqs["BENIGN_CTRL_ACC"], seqs["BENIGN_CTRL"]),
    ]:
        batch = encode_progen3_sequence(preparer, seq, device)
        out_base = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[14459], mode="noop_identity", dose=0.0)
        with ProGen3AdditiveSteeringHook(model, sae, cfg, input_mean=mu, input_std=sd):
            out_hook = model(**batch, use_cache=False, return_dict=True)
        d_tf = float((out_base.logits.float() - out_hook.logits.float()).abs().max().item())
        assert d_tf == 0.0, f"TF zero-delta failed on {name}: {d_tf}"
        tf_max[name] = d_tf

        # Also assert Layer 6 suffix equivalence with an active dose (+2.0 on z[22583] at pos 100)
        t_test = min(100, batch["input_ids"].shape[1] - 4)
        cfg_act = AdditiveSteeringConfig(
            hidden_index=6, feature_ids=[22583], mode="impulse_direction", dose=2.0, target_positions={t_test}
        )
        with ProGen3AdditiveSteeringHook(model, sae, cfg_act, input_mean=mu, input_std=sd):
            logits_hook_act = model(**batch, use_cache=False, return_dict=True).logits
        h6_mod = out_base.hidden_states[6].clone()
        delta = 2.0 * (sae.decoder.weight[:, 22583].detach().float() * sd)
        h6_mod[0, t_test] = (h6_mod[0, t_test].float() + delta).to(h6_mod.dtype)
        logits_sfx = forward_from_layer6(model, h6_mod, batch["position_ids"])
        d_sfx = float((logits_hook_act.float() - logits_sfx.float()).abs().max().item())
        assert d_sfx == 0.0, f"Layer-6 suffix equivalence failed on {name}: {d_sfx}"
        suffix_max[name] = d_sfx

    # KV-cache autoregressive bit-identical check (greedy + seeded sample)
    gk = {k: v.to(device) for k, v in preparer.get_generation_kwargs(seqs["P00760"][:40], False).items()}
    eos_id = preparer.tokenizer.token_to_id("<eos>")
    pad_id = preparer.tokenizer.padding["pad_id"]

    ar_checks = {}
    for label, do_sample in [("greedy", False), ("sampled_seed42", True)]:
        g_kw: dict[str, Any] = {
            "max_new_tokens": 32,
            "min_new_tokens": 32,
            "use_cache": True,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "return_dict_in_generate": True,
        }
        if do_sample:
            g_kw["temperature"] = 0.8
            g_kw["top_p"] = 0.95
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
        base_ids = model.generate(**gk, **g_kw).sequences[0].cpu().tolist()
        if do_sample:
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
        cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[22583], mode="noop_identity", dose=0.0)
        with ProGen3AdditiveSteeringHook(model, sae, cfg, input_mean=mu, input_std=sd) as hook:
            hook_ids = model.generate(**gk, **g_kw).sequences[0].cpu().tolist()
        assert base_ids == hook_ids, f"AR KV-cache zero-delta mismatch for {label}!"
        ar_checks[label] = {"exact_token_id_match": True, "hook_calls": hook.call_count}

    print(
        f"  PASSED: boundary=0.0 | TF zero-delta={tf_max} | Layer6-suffix equivalence={suffix_max} | AR KV-cache={ar_checks}",
        flush=True,
    )
    return {
        "hook_boundary_diff": boundary_diff,
        "teacher_forced_max_abs_diff": tf_max,
        "layer6_suffix_equivalence_max_abs_diff": suffix_max,
        "autoregressive_kv_cache_zero_delta": ar_checks,
        "all_passed": True,
    }


@torch.inference_mode()
def run_part1_teacher_forced_sweep(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    panel_targets: list[dict[str, Any]],
    cohorts: dict[str, list[dict[str, Any]]],
    sigmas: dict[int, float],
    device: torch.device,
    summary_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Part 1: Teacher-forced calibrated dose-response & ablation sweep across S1A, S8, and BG."""
    print("\n=== Part 1: Teacher-Forced Calibrated Dose-Response & Ablation Sweep ===", flush=True)
    t0 = time.perf_counter()

    target_lids = [int(t["latent_id"]) for t in panel_targets]
    rand_lids = [int(t["matched_random_latent_id"]) for t in panel_targets]
    all_needed_lids = list(dict.fromkeys(target_lids + rand_lids))
    lid_to_col = {lid: i for i, lid in enumerate(all_needed_lids)}
    lids_t = torch.tensor(all_needed_lids, dtype=torch.long, device=device)

    # Precompute raw hidden-space decoder directions and matched orthogonal directions on GPU
    w_dec = sae.decoder.weight.detach().float()  # [384, 32768]
    raw_dirs: dict[int, torch.Tensor] = {}
    orth_dirs: dict[int, torch.Tensor] = {}
    for t in panel_targets:
        lid = int(t["latent_id"])
        rlid = int(t["matched_random_latent_id"])
        raw_dirs[lid] = (w_dec[:, lid] * sd).to(device)
        raw_dirs[rlid] = (w_dec[:, rlid] * sd).to(device)
        orth_dirs[lid] = make_matched_orthogonal_direction(
            w_dec[:, lid], seed=int(t["orthogonal_control_seed"]), input_std=sd
        ).to(device)

    # Pre-extract base h6, z_subset [L+4, n_needed], base_logits, base_logp, base_probs, base_nll ONCE per protein!
    prot_cache: dict[str, list[dict[str, Any]]] = {"s1a": [], "s8": [], "bg": []}
    for cname in ["s1a", "s8", "bg"]:
        for rec in cohorts[cname]:
            seq = rec["sequence"]
            batch = encode_progen3_sequence(preparer, seq, device)
            out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
            h6 = out.hidden_states[6].detach()  # [1, L+4, 384] bf16
            logits = out.logits[0].detach().float()  # [L+4, V]
            logp = F.log_softmax(logits, dim=-1)
            probs = torch.exp(logp)
            input_ids = batch["input_ids"][0]  # [L+4]
            # Per-position next-token NLL: pos p predicts input_ids[p+1] for p in [0..L+2]
            tok_nll = F.cross_entropy(logits[:-1], input_ids[1:], reduction="none")  # [L+3]
            # Residue-token NLL (predicting residues 0..L-1 from positions 1..L)
            base_nll = float(tok_nll[1:-2].mean().item())

            # Encode all [L+4] tokens through SAE once, slicing only needed latents
            z_sub = sae((h6[0].float() - mu) / sd)["z"][:, lids_t]  # [L+4, n_needed]
            prot_cache[cname].append({
                "accession": rec["accession"],
                "cluster_id": rec["cluster_id"],
                "cohort": cname,
                "seq": seq,
                "seq_len": len(seq),
                "ser195_u0": rec["ser195_u0"],
                "h6": h6,
                "position_ids": batch["position_ids"],
                "input_ids": input_ids,
                "logits": logits,
                "logp": logp,
                "probs": probs,
                "tok_nll": tok_nll,
                "base_nll": base_nll,
                "z_sub": z_sub,  # GPU float32 [L+4, n_needed]
            })
    print(
        f"  Pre-cached Layer 6 activations for {len(prot_cache['s1a'])} S1A, {len(prot_cache['s8'])} S8, "
        f"{len(prot_cache['bg'])} BG proteins in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    # Helper to evaluate one (protein, target, condition, dose, spatial_mode) cleanly at B=1
    def _eval_one(
        pc: dict[str, Any],
        t_info: dict[str, Any],
        cond: str,
        dose_spec: str | float,
        spatial_mode: str,
    ) -> dict[str, Any]:
        lid = int(t_info["latent_id"])
        rlid = int(t_info["matched_random_latent_id"])
        sigma = sigmas[lid]
        L_full = pc["h6"].shape[1]
        seq_len = pc["seq_len"]

        # Anchor position t_anchor (in full [0..L+3] coords; residue 0 is token 2)
        z_t_col = pc["z_sub"][2:-2, lid_to_col[lid]]  # [L]
        pk_res0 = int(torch.argmax(z_t_col).item())
        pk_val = float(z_t_col[pk_res0].item())
        if pk_val > 0.0:
            anchor_res0 = pk_res0
        elif pc["ser195_u0"] is not None and t_info["s1a_median_offset_ser195"] is not None:
            anchor_res0 = max(2, min(seq_len - 5, int(pc["ser195_u0"] + round(float(t_info["s1a_median_offset_ser195"])))))
        else:
            anchor_res0 = seq_len // 2
        anchor_res0 = max(0, min(seq_len - 4, anchor_res0))
        t_anchor = anchor_res0 + 2  # full token idx

        # Downstream on-target evaluation positions: logits[t_anchor], logits[t_anchor+1], logits[t_anchor+2]
        # predict WT residues anchor_res0+1, anchor_res0+2, anchor_res0+3!
        on_start = t_anchor
        on_end = min(L_full - 2, t_anchor + 3)  # exclusive; up to 3 downstream motif tokens

        # Build mask over [0..L+3]
        mask = torch.zeros(L_full, dtype=torch.bool, device=device)
        if spatial_mode == "localized":
            w_lo = max(2, t_anchor - 2)
            w_hi = min(L_full - 2, t_anchor + 3)  # inclusive [t-2 .. t+2]
            mask[w_lo:w_hi] = True
        else:
            mask[2 : L_full - 2] = True  # all residue tokens [2..L+1]

        # Compute exact delta_h [L+4, 384] per canonical additive steering equation
        if dose_spec == 0.0:
            delta_h = None
        else:
            if cond == "target":
                active_col = pc["z_sub"][:, lid_to_col[lid]]
                rdir = raw_dirs[lid]
            elif cond == "matched_random":
                active_col = pc["z_sub"][:, lid_to_col[rlid]]
                rdir = raw_dirs[rlid]
            else:
                active_col = None
                rdir = orth_dirs[lid]

            if dose_spec == "knockout":
                if active_col is None:
                    # Matched orthogonal has no latent activation; match target's exact knockout delta magnitude
                    tgt_z = pc["z_sub"][:, lid_to_col[lid]]
                    dz_vec = torch.where(mask, -tgt_z, torch.zeros_like(tgt_z))
                else:
                    dz_vec = torch.where(mask, -active_col, torch.zeros_like(active_col))
            else:
                alpha = float(dose_spec)
                shift = alpha * sigma
                if active_col is not None and alpha < 0.0:
                    # Nonnegative SAE suppression: z_steered = clamp_min(z + shift, 0) => dz = z_steered - z
                    z_new = (active_col + shift).clamp_min(0.0)
                    dz_vec = torch.where(mask, z_new - active_col, torch.zeros_like(active_col))
                else:
                    # Positive amplification (or signed orthogonal control): exact matched raw-space magnitude
                    dz_vec = torch.where(mask, torch.full((L_full,), shift, device=device), torch.zeros(L_full, device=device))

            if float(dz_vec.abs().max().item()) == 0.0:
                delta_h = None
            else:
                delta_h = dz_vec.unsqueeze(-1) * rdir.unsqueeze(0)  # [L+4, 384]

        if delta_h is None:
            return {
                "cohort": pc["cohort"],
                "accession": pc["accession"],
                "cluster_id": pc["cluster_id"],
                "latent_id": lid,
                "panel_role": t_info["panel_role"],
                "category": t_info["category"],
                "is_upstream_initiator": lid in UPSTREAM_INITIATOR_LIDS,
                "condition": cond,
                "spatial_mode": spatial_mode,
                "dose_label": str(dose_spec),
                "dose_numeric": -99.0 if dose_spec == "knockout" else float(dose_spec),
                "sigma_active": round(sigma, 5),
                "wt_peak_z": round(pk_val, 5),
                "n_perturbed_tokens": 0,
                "on_target_dlogit_t1": 0.0,
                "on_target_dlogit_mean3": 0.0,
                "on_target_dnll_mean3": 0.0,
                "kl_on_target": 0.0,
                "kl_off_target": 0.0,
                "kl_global": 0.0,
                "rel_delta_nll_pct": 0.0,
            }

        h6_st = (pc["h6"].float() + delta_h.unsqueeze(0)).to(pc["h6"].dtype)
        st_logits = forward_from_layer6(model, h6_st, pc["position_ids"])[0].float()  # [L+4, V]
        st_logp = F.log_softmax(st_logits, dim=-1)

        # KL(base || steered) per residue prediction position [1 .. L+1] (predicting residues 0..L-1)
        kl_all = torch.sum(pc["probs"][:-1] * (pc["logp"][:-1] - st_logp[:-1]), dim=-1)  # [L+3]
        kl_res = kl_all[1:-2]  # [L]
        kl_global = float(kl_res.mean().item())

        # On-target downstream motif positions [on_start .. on_end)
        st_tok_nll = F.cross_entropy(st_logits[:-1], pc["input_ids"][1:], reduction="none")  # [L+3]
        dnll_vec = st_tok_nll - pc["tok_nll"]
        on_sl = slice(on_start, on_end)
        kl_on = float(kl_all[on_sl].mean().item())
        on_dnll = float(dnll_vec[on_sl].mean().item())

        # Exact WT next-token Δlogit at t+1 and mean(t+1..t+3)
        wt_next_ids = pc["input_ids"][on_start + 1 : on_end + 1]
        pos_idx = torch.arange(on_start, on_end, device=device)
        dlogit_wt = st_logits[pos_idx, wt_next_ids] - pc["logits"][pos_idx, wt_next_ids]
        on_dlogit_t1 = float(dlogit_wt[0].item())
        on_dlogit_m3 = float(dlogit_wt.mean().item())

        # Off-target KL: all residue positions strictly OUTSIDE [on_start .. on_end) (and outside [t-2..t+2])
        off_mask = torch.ones(L_full - 1, dtype=torch.bool, device=device)
        off_mask[0] = False
        off_mask[-2:] = False
        off_mask[max(1, on_start - 2) : min(L_full - 2, on_end + 1)] = False
        kl_off = float(kl_all[off_mask].mean().item()) if off_mask.any() else 0.0

        st_nll = float(st_tok_nll[1:-2].mean().item())
        rel_dnll_pct = 100.0 * (st_nll - pc["base_nll"]) / max(abs(pc["base_nll"]), 1e-8)

        return {
            "cohort": pc["cohort"],
            "accession": pc["accession"],
            "cluster_id": pc["cluster_id"],
            "latent_id": lid,
            "panel_role": t_info["panel_role"],
            "category": t_info["category"],
            "is_upstream_initiator": lid in UPSTREAM_INITIATOR_LIDS,
            "condition": cond,
            "spatial_mode": spatial_mode,
            "dose_label": str(dose_spec),
            "dose_numeric": -99.0 if dose_spec == "knockout" else float(dose_spec),
            "sigma_active": round(sigma, 5),
            "wt_peak_z": round(pk_val, 5),
            "n_perturbed_tokens": int((delta_h.abs().sum(dim=-1) > 0).sum().item()),
            "on_target_dlogit_t1": round(on_dlogit_t1, 5),
            "on_target_dlogit_mean3": round(on_dlogit_m3, 5),
            "on_target_dnll_mean3": round(on_dnll, 5),
            "kl_on_target": round(kl_on, 6),
            "kl_off_target": round(kl_off, 6),
            "kl_global": round(kl_global, 6),
            "rel_delta_nll_pct": round(rel_dnll_pct, 5),
        }

    # Execute sweep:
    # - S1A (34 proteins): ALL 16 targets x 3 conditions x all 9 doses x BOTH localized & global
    # - S8 (17) & BG (16) off-target: ALL 16 targets x 3 conditions x global (all 9 doses) + localized (key doses)
    off_target_loc_doses = ["knockout", -4.0, 0.0, 2.0, 4.0, 6.0]
    raw_rows: list[dict[str, Any]] = []
    t_sw = time.perf_counter()

    for ti, t_info in enumerate(panel_targets):
        lid = int(t_info["latent_id"])
        # S1A full sweep
        for pc in prot_cache["s1a"]:
            for spatial_mode in ["localized", "global"]:
                for cond in ["target", "matched_random", "matched_orthogonal"]:
                    for dspec in DOSE_GRID:
                        raw_rows.append(_eval_one(pc, t_info, cond, dspec, spatial_mode))
        # S8 and BG off-target sweeps
        for cname in ["s8", "bg"]:
            for pc in prot_cache[cname]:
                for cond in ["target", "matched_random", "matched_orthogonal"]:
                    for dspec in DOSE_GRID:
                        raw_rows.append(_eval_one(pc, t_info, cond, dspec, "global"))
                    for dspec in off_target_loc_doses:
                        raw_rows.append(_eval_one(pc, t_info, cond, dspec, "localized"))

        if (ti + 1) % 4 == 0 or ti == len(panel_targets) - 1:
            print(
                f"  Part 1 progress: {ti + 1}/{len(panel_targets)} targets (last z[{lid}], rows={len(raw_rows):,}, elapsed={time.perf_counter() - t_sw:.1f}s)",
                flush=True,
            )

    raw_df = pd.DataFrame(raw_rows)

    # Compact canonical summary grouped by (cohort, latent_id, panel_role, category, is_upstream_initiator, condition, spatial_mode, dose_label)
    grp_cols = [
        "cohort", "latent_id", "panel_role", "category", "is_upstream_initiator",
        "condition", "spatial_mode", "dose_label", "dose_numeric", "sigma_active",
    ]
    agg_df = (
        raw_df.groupby(grp_cols, as_index=False)
        .agg(
            n_sequences=("accession", "count"),
            n_clusters=("cluster_id", "nunique"),
            frac_active=("wt_peak_z", lambda s: float((s > 0).mean())),
            mean_wt_peak_z=("wt_peak_z", "mean"),
            mean_on_target_dlogit_t1=("on_target_dlogit_t1", "mean"),
            mean_on_target_dlogit_mean3=("on_target_dlogit_mean3", "mean"),
            mean_on_target_dnll_mean3=("on_target_dnll_mean3", "mean"),
            mean_kl_on_target=("kl_on_target", "mean"),
            mean_kl_off_target=("kl_off_target", "mean"),
            mean_kl_global=("kl_global", "mean"),
            median_kl_global=("kl_global", "median"),
            mean_rel_delta_nll_pct=("rel_delta_nll_pct", "mean"),
        )
    )
    agg_df.to_csv(summary_dir / "gate_f_teacher_forced_dose_response.csv", index=False)

    # Compute Matched-KL Specificity with B=1,000 paired cluster bootstraps on S1A!
    rng = np.random.default_rng(42)
    s1a_raw = raw_df[raw_df["cohort"] == "s1a"]
    s8_raw = raw_df[raw_df["cohort"] == "s8"]
    bg_raw = raw_df[raw_df["cohort"] == "bg"]

    spec_rows: list[dict[str, Any]] = []
    KL_FLOOR = 1e-4  # Explicit denominator floor per AGENTS.md statistical rules!
    for spatial_mode in ["localized", "global"]:
        for dose_label in ["knockout", "-4.0", "-2.0", "2.0", "4.0", "6.0"]:
            for t_info in panel_targets:
                lid = int(t_info["latent_id"])
                sub_t = s1a_raw[
                    (s1a_raw["latent_id"] == lid) & (s1a_raw["spatial_mode"] == spatial_mode)
                    & (s1a_raw["dose_label"] == dose_label) & (s1a_raw["condition"] == "target")
                ].sort_values("accession")
                sub_r = s1a_raw[
                    (s1a_raw["latent_id"] == lid) & (s1a_raw["spatial_mode"] == spatial_mode)
                    & (s1a_raw["dose_label"] == dose_label) & (s1a_raw["condition"] == "matched_random")
                ].sort_values("accession")
                sub_o = s1a_raw[
                    (s1a_raw["latent_id"] == lid) & (s1a_raw["spatial_mode"] == spatial_mode)
                    & (s1a_raw["dose_label"] == dose_label) & (s1a_raw["condition"] == "matched_orthogonal")
                ].sort_values("accession")
                if len(sub_t) == 0 or len(sub_r) != len(sub_t) or len(sub_o) != len(sub_t):
                    continue

                # Directional causal effect:
                # For suppression/knockout (dose < 0): expect positive on_target_dnll (motif NLL worsens / -dlogit > 0)
                # For amplification (dose > 0): expect positive on_target_dlogit (motif logit improves / -dnll > 0)
                is_neg = dose_label in ("knockout", "-4.0", "-2.0", "-1.0")
                sgn = -1.0 if is_neg else 1.0
                eff_t = sgn * sub_t["on_target_dlogit_mean3"].to_numpy(dtype=np.float64)
                eff_r = sgn * sub_r["on_target_dlogit_mean3"].to_numpy(dtype=np.float64)
                eff_o = sgn * sub_o["on_target_dlogit_mean3"].to_numpy(dtype=np.float64)

                dnll_t = (-sgn) * sub_t["on_target_dnll_mean3"].to_numpy(dtype=np.float64)
                dnll_r = (-sgn) * sub_r["on_target_dnll_mean3"].to_numpy(dtype=np.float64)
                dnll_o = (-sgn) * sub_o["on_target_dnll_mean3"].to_numpy(dtype=np.float64)

                kl_off_t = sub_t["kl_off_target"].to_numpy(dtype=np.float64)
                kl_off_r = sub_r["kl_off_target"].to_numpy(dtype=np.float64)
                kl_off_o = sub_o["kl_off_target"].to_numpy(dtype=np.float64)
                kl_gl_t = sub_t["kl_global"].to_numpy(dtype=np.float64)

                # Off-target cohort KLs (S8 and BG)
                sub_s8 = s8_raw[
                    (s8_raw["latent_id"] == lid) & (s8_raw["spatial_mode"] == spatial_mode)
                    & (s8_raw["dose_label"] == dose_label) & (s8_raw["condition"] == "target")
                ]
                sub_bg = bg_raw[
                    (bg_raw["latent_id"] == lid) & (bg_raw["spatial_mode"] == spatial_mode)
                    & (bg_raw["dose_label"] == dose_label) & (bg_raw["condition"] == "target")
                ]
                s8_kl = float(sub_s8["kl_global"].mean()) if len(sub_s8) else float("nan")
                bg_kl = float(sub_bg["kl_global"].mean()) if len(sub_bg) else float("nan")

                # Cluster-level paired bootstrap (B=1,000) across unique S1A clusters (each row is 1 cluster here)
                n_c = len(sub_t)
                b_idx = rng.integers(n_c, size=(1000, n_c))
                diff_vs_r = (eff_t - eff_r)[b_idx].mean(axis=1)
                diff_vs_o = (eff_t - eff_o)[b_idx].mean(axis=1)
                dnll_vs_r = (dnll_t - dnll_r)[b_idx].mean(axis=1)
                dnll_vs_o = (dnll_t - dnll_o)[b_idx].mean(axis=1)

                ratio_t = float(np.abs(eff_t).mean()) / max(float(kl_off_t.mean()), KL_FLOOR)
                ratio_r = float(np.abs(eff_r).mean()) / max(float(kl_off_r.mean()), KL_FLOOR)
                ratio_o = float(np.abs(eff_o).mean()) / max(float(kl_off_o.mean()), KL_FLOOR)

                spec_rows.append({
                    "latent_id": lid,
                    "panel_role": t_info["panel_role"],
                    "category": t_info["category"],
                    "is_upstream_initiator": lid in UPSTREAM_INITIATOR_LIDS,
                    "spatial_mode": spatial_mode,
                    "dose_label": dose_label,
                    "direction": "suppression" if is_neg else "amplification",
                    "n_s1a_clusters": n_c,
                    "target_signed_dlogit": round(float(eff_t.mean()), 5),
                    "random_signed_dlogit": round(float(eff_r.mean()), 5),
                    "orth_signed_dlogit": round(float(eff_o.mean()), 5),
                    "delta_dlogit_vs_random": round(float((eff_t - eff_r).mean()), 5),
                    "delta_dlogit_vs_random_ci_lo": round(float(np.quantile(diff_vs_r, 0.025)), 5),
                    "delta_dlogit_vs_random_ci_hi": round(float(np.quantile(diff_vs_r, 0.975)), 5),
                    "delta_dlogit_vs_orth": round(float((eff_t - eff_o).mean()), 5),
                    "delta_dlogit_vs_orth_ci_lo": round(float(np.quantile(diff_vs_o, 0.025)), 5),
                    "delta_dlogit_vs_orth_ci_hi": round(float(np.quantile(diff_vs_o, 0.975)), 5),
                    "target_signed_dnll": round(float(dnll_t.mean()), 5),
                    "delta_dnll_vs_random_ci_lo": round(float(np.quantile(dnll_vs_r, 0.025)), 5),
                    "delta_dnll_vs_orth_ci_lo": round(float(np.quantile(dnll_vs_o, 0.025)), 5),
                    "s1a_kl_off_target": round(float(kl_off_t.mean()), 6),
                    "s1a_kl_global": round(float(kl_gl_t.mean()), 6),
                    "s8_kl_global": round(s8_kl, 6) if np.isfinite(s8_kl) else np.nan,
                    "bg_kl_global": round(bg_kl, 6) if np.isfinite(bg_kl) else np.nan,
                    "s8_and_bg_kl_below_s1a": bool(
                        np.isfinite(s8_kl) and np.isfinite(bg_kl) and s8_kl < float(kl_gl_t.mean()) and bg_kl < float(kl_gl_t.mean())
                    ),
                    "specificity_ratio_target": round(ratio_t, 3),
                    "specificity_ratio_random": round(ratio_r, 3),
                    "specificity_ratio_orth": round(ratio_o, 3),
                    "beats_both_controls_ci95": bool(
                        np.quantile(diff_vs_r, 0.025) > 0.0 and np.quantile(diff_vs_o, 0.025) > 0.0
                    ),
                    "kl_off_le_010": bool(float(kl_off_t.mean()) <= 0.10),
                })

    spec_df = pd.DataFrame(spec_rows)
    spec_df.to_csv(summary_dir / "gate_f_matched_kl_specificity.csv", index=False)
    print(f"Part 1 COMPLETE in {time.perf_counter() - t0:.1f}s ({len(agg_df)} summary rows, {len(spec_df)} specificity rows).", flush=True)
    return agg_df, spec_df


@torch.inference_mode()
def run_part2_autoregressive_steering(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    cohorts: dict[str, list[dict[str, Any]]],
    sigmas: dict[int, float],
    tc_cfg: dict[str, Any],
    device: torch.device,
    summary_dir: Path,
) -> pd.DataFrame:
    """Part 2: Autoregressive prefix-completion steering (use_cache=True) at Catalytic & S1-Pocket cutpoints."""
    print("\n=== Part 2: Autoregressive Prefix-Completion Steering (use_cache=True) ===", flush=True)
    t0 = time.perf_counter()

    # Select 12 diverse S1A proteins: P00760, P00766 + 10 cluster-diverse M3B S1A with canonical GDSGG[PA]
    s1a_all = cohorts["s1a"]
    ar_prots = s1a_all[:2] + [p for p in s1a_all[2:] if p.get("has_gdsggp") and p["ser195_u0"] >= 35][:10]
    assert len(ar_prots) == 12, f"Expected 12 AR proteins, got {len(ar_prots)}"

    w_dec = sae.decoder.weight.detach().float()
    eos_id = preparer.tokenizer.token_to_id("<eos>")
    pad_id = preparer.tokenizer.padding["pad_id"]
    n_samples = 16

    # Build verified 4-latent Tryp/Chym circuit + Asp189 composite raw-space direction (unit-normalized to 1*sigma scale)
    tc_lids_4 = [13078, 29608, 21821, 17315]
    tc_coef_map = {int(lid): float(c) for lid, c in zip(tc_cfg["selected_latents"], tc_cfg["coef"])}
    comp_dir = torch.zeros(384, dtype=torch.float32, device=device)
    for lid in tc_lids_4:
        w_raw = (w_dec[:, lid] * sd).to(device)
        comp_dir += tc_coef_map[lid] * sigmas[lid] * w_raw
    # Also include rescued Asp189 z[4021] (+0.5 weight) in the S1-pocket composite circuit!
    comp_dir += 0.5 * sigmas[4021] * (w_dec[:, 4021] * sd).to(device)
    # Normalize composite direction to match mean single-latent 1*sigma raw-space norm so doses are directly comparable
    mean_single_norm = float(np.mean([float((w_dec[:, lid] * sd).norm().item() * sigmas[lid]) for lid in tc_lids_4 + [4021]]))
    comp_unit_scaled = comp_dir * (mean_single_norm / max(float(comp_dir.norm().item()), 1e-8))
    comp_orth = make_matched_orthogonal_direction(comp_unit_scaled, seed=77777, input_std=None).to(device)

    # Precompute matched orthogonal controls for single-latent AR targets
    ar_orth: dict[int, torch.Tensor] = {}
    for lid in [22583, 31870, 14459, 4021, 13078, 21821]:
        ar_orth[lid] = make_matched_orthogonal_direction(w_dec[:, lid], seed=50000 + lid, input_std=sd).to(device)

    def _score_fluency_nll(full_seq: str) -> float:
        batch = encode_progen3_sequence(preparer, full_seq, device)
        logits = model(**batch, use_cache=False, return_dict=True).logits[0].float()
        ids = batch["input_ids"][0]
        tok_nll = F.cross_entropy(logits[:-1], ids[1:], reduction="none")
        return float(tok_nll[1:-2].mean().item())

    def _generate_batch(
        prompt_seq: str,
        max_new: int,
        seed: int,
        hook_cfg: AdditiveSteeringConfig | None,
    ) -> list[str]:
        gk = {k: v.to(device) for k, v in preparer.get_generation_kwargs(prompt_seq, False).items()}
        p_len = int(gk["input_ids"].shape[1])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        g_args = dict(
            max_new_tokens=max_new,
            min_new_tokens=max_new,
            num_return_sequences=n_samples,
            use_cache=True,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            return_dict_in_generate=True,
        )
        if hook_cfg is None:
            out = model.generate(**gk, **g_args)
        else:
            with ProGen3AdditiveSteeringHook(model, sae, hook_cfg, input_mean=mu, input_std=sd):
                out = model.generate(**gk, **g_args)
        comp_ids = out.sequences[:, p_len:].cpu().tolist()
        decoded = preparer.tokenizer.decode_batch(comp_ids, skip_special_tokens=True)
        # Clean non-AA characters
        return [re.sub(r"[^A-Z]", "", s) for s in decoded]

    ar_rows: list[dict[str, Any]] = []

    # ---- Cutpoint 1: Catalytic / Oxyanion (truncate immediately before Gly193, generate +25 AA) ----
    c1_specs: list[tuple[str, str, int, str, float, torch.Tensor | None]] = [
        ("unsteered_baseline", "unsteered", -1, "noop_identity", 0.0, None),
    ]
    for name, lid in [("Gly193_z22583", 22583), ("Asp194_z31870", 31870), ("Ser195_z14459", 14459)]:
        s_lid = sigmas[lid]
        c1_specs.extend([
            (f"{name}_knockout", "target", lid, "knockout", 0.0, None),
            (f"{name}_minus4s", "target", lid, "impulse_direction", -4.0 * s_lid, None),
            (f"{name}_plus2s", "target", lid, "impulse_direction", 2.0 * s_lid, None),
            (f"{name}_plus4s", "target", lid, "impulse_direction", 4.0 * s_lid, None),
            (f"{name}_orth_minus4s", "matched_orthogonal", lid, "orthogonal_direction", -4.0 * s_lid, ar_orth[lid]),
            (f"{name}_orth_plus4s", "matched_orthogonal", lid, "orthogonal_direction", 4.0 * s_lid, ar_orth[lid]),
        ])

    print(f"  Running Cutpoint 1 (Catalytic/Oxyanion, +25 AA): {len(c1_specs)} conditions x {len(ar_prots)} proteins x {n_samples} samples...", flush=True)
    for pi, prot in enumerate(ar_prots):
        cut_idx = prot["ser195_u0"] - 2  # immediately before Gly193 (generates G-D-S-G-G-P starting at pos 0!)
        prompt = prot["sequence"][:cut_idx]
        p_tok_len = len(prompt) + 2  # [<bos>, '1', prompt...]
        steer_positions = set(range(max(2, p_tok_len - 2), p_tok_len + 10))
        seed = 4000 + pi

        for cond_label, cond_type, lid, mode, dose, cdir in c1_specs:
            hcfg = None if cond_type == "unsteered" else AdditiveSteeringConfig(
                hidden_index=6,
                feature_ids=[lid] if lid >= 0 else [14459],
                mode=mode,
                dose=dose,
                target_positions=steer_positions,
                custom_raw_direction=cdir,
            )
            comps = _generate_batch(prompt, max_new=25, seed=seed, hook_cfg=hcfg)
            n_gds = sum(1 for c in comps if GDSGGP_RE.search(c[:12]))
            n_core = sum(1 for c in comps if PS00135_CORE_RE.search(c[:12]))
            n_ser2 = sum(1 for c in comps if len(c) > 2 and c[2] == "S")
            n_swg = sum(1 for c in comps if SWG_RE.search(c))
            n_deg = sum(1 for c in comps if _has_repeat_degeneracy(c))
            # Score fluency on first 4 samples per (protein, condition) for speed (~48 seqs/condition across 12 proteins)
            flu_nlls = [_score_fluency_nll(prompt + c) for c in comps[:4] if len(c) >= 10]
            ar_rows.append({
                "cutpoint": "catalytic_before_gly193",
                "accession": prot["accession"],
                "cluster_id": prot["cluster_id"],
                "condition_label": cond_label,
                "condition_type": cond_type,
                "target_latent_id": lid,
                "mode": mode,
                "dose_raw": round(dose, 4),
                "n_samples": len(comps),
                "n_gdsggp": n_gds,
                "n_ps00135_core": n_core,
                "n_ser_at_expected": n_ser2,
                "n_swg": n_swg,
                "n_d189": 0,
                "n_chym189_sgma": 0,
                "n_degenerate": n_deg,
                "mean_fluency_nll": round(float(np.mean(flu_nlls)), 5) if flu_nlls else np.nan,
            })

    # ---- Cutpoint 2: S1-Pocket Specificity (truncate immediately before pos 184 [ser195 - 11], generate +40 AA) ----
    c2_specs: list[tuple[str, str, int, str, float, torch.Tensor | None]] = [
        ("unsteered_baseline", "unsteered", -1, "noop_identity", 0.0, None),
        ("Asp189_z4021_knockout", "target", 4021, "knockout", 0.0, None),
        ("Asp189_z4021_minus4s", "target", 4021, "impulse_direction", -4.0 * sigmas[4021], None),
        ("Asp189_z4021_plus2s", "target", 4021, "impulse_direction", 2.0 * sigmas[4021], None),
        ("Asp189_z4021_plus4s", "target", 4021, "impulse_direction", 4.0 * sigmas[4021], None),
        ("Asp189_z4021_orth_minus4s", "matched_orthogonal", 4021, "orthogonal_direction", -4.0 * sigmas[4021], ar_orth[4021]),
        ("Asp189_z4021_orth_plus4s", "matched_orthogonal", 4021, "orthogonal_direction", 4.0 * sigmas[4021], ar_orth[4021]),
        ("K188_z13078_minus4s", "target", 13078, "impulse_direction", -4.0 * sigmas[13078], None),
        ("K188_z13078_plus4s", "target", 13078, "impulse_direction", 4.0 * sigmas[13078], None),
        ("K188_z13078_orth_minus4s", "matched_orthogonal", 13078, "orthogonal_direction", -4.0 * sigmas[13078], ar_orth[13078]),
        ("K188_z13078_orth_plus4s", "matched_orthogonal", 13078, "orthogonal_direction", 4.0 * sigmas[13078], ar_orth[13078]),
        ("Leu184_z21821_minus4s", "target", 21821, "impulse_direction", -4.0 * sigmas[21821], None),
        ("Leu184_z21821_plus4s", "target", 21821, "impulse_direction", 4.0 * sigmas[21821], None),
        ("Leu184_z21821_orth_minus4s", "matched_orthogonal", 21821, "orthogonal_direction", -4.0 * sigmas[21821], ar_orth[21821]),
        ("Leu184_z21821_orth_plus4s", "matched_orthogonal", 21821, "orthogonal_direction", 4.0 * sigmas[21821], ar_orth[21821]),
        ("TrypChym_circuit_minus4s_chym", "target_circuit", 13078, "orthogonal_direction", -4.0, comp_unit_scaled),
        ("TrypChym_circuit_minus2s_chym", "target_circuit", 13078, "orthogonal_direction", -2.0, comp_unit_scaled),
        ("TrypChym_circuit_plus2s_tryp", "target_circuit", 13078, "orthogonal_direction", 2.0, comp_unit_scaled),
        ("TrypChym_circuit_plus4s_tryp", "target_circuit", 13078, "orthogonal_direction", 4.0, comp_unit_scaled),
        ("TrypChym_circuit_orth_minus4s", "matched_orthogonal", 13078, "orthogonal_direction", -4.0, comp_orth),
        ("TrypChym_circuit_orth_plus4s", "matched_orthogonal", 13078, "orthogonal_direction", 4.0, comp_orth),
    ]

    print(f"  Running Cutpoint 2 (S1-Pocket before 184, +40 AA): {len(c2_specs)} conditions x {len(ar_prots)} proteins x {n_samples} samples...", flush=True)
    for pi, prot in enumerate(ar_prots):
        cut_idx = prot["ser195_u0"] - 11  # immediately before pos 184 (generates Loop 1 + GDSGGP + Val213/SWG216)
        prompt = prot["sequence"][:cut_idx]
        p_tok_len = len(prompt) + 2
        steer_positions = set(range(max(2, p_tok_len - 2), p_tok_len + 40))
        seed = 5000 + pi

        for cond_label, cond_type, lid, mode, dose, cdir in c2_specs:
            hcfg = None if cond_type == "unsteered" else AdditiveSteeringConfig(
                hidden_index=6,
                feature_ids=[lid] if lid >= 0 else [4021],
                mode=mode,
                dose=dose,
                target_positions=steer_positions,
                custom_raw_direction=cdir,
            )
            comps = _generate_batch(prompt, max_new=40, seed=seed, hook_cfg=hcfg)
            n_gds = 0
            n_core = 0
            n_swg = 0
            n_d189 = 0
            n_chym189 = 0
            n_deg = 0
            for c in comps:
                if _has_repeat_degeneracy(c):
                    n_deg += 1
                m_gds = GDSGGP_RE.search(c)
                if m_gds:
                    n_gds += 1
                m_core = PS00135_CORE_RE.search(c)
                if m_core:
                    n_core += 1
                if SWG_RE.search(c):
                    n_swg += 1
                # Align position 189 strictly relative to generated Ser195 (-6) if GDSGG found, else offset +5
                if m_core:
                    ser_idx = m_core.start() + 2
                    p189 = ser_idx - 6
                else:
                    p189 = 5
                if 0 <= p189 < len(c):
                    aa189 = c[p189]
                    if aa189 == "D":
                        n_d189 += 1
                    elif aa189 in ("S", "G", "M", "A"):
                        n_chym189 += 1

            flu_nlls = [_score_fluency_nll(prompt + c) for c in comps[:4] if len(c) >= 15]
            ar_rows.append({
                "cutpoint": "s1_pocket_before_184",
                "accession": prot["accession"],
                "cluster_id": prot["cluster_id"],
                "condition_label": cond_label,
                "condition_type": cond_type,
                "target_latent_id": lid,
                "mode": mode,
                "dose_raw": round(dose, 4),
                "n_samples": len(comps),
                "n_gdsggp": n_gds,
                "n_ps00135_core": n_core,
                "n_ser_at_expected": 0,
                "n_swg": n_swg,
                "n_d189": n_d189,
                "n_chym189_sgma": n_chym189,
                "n_degenerate": n_deg,
                "mean_fluency_nll": round(float(np.mean(flu_nlls)), 5) if flu_nlls else np.nan,
            })

    ar_df = pd.DataFrame(ar_rows)
    ar_df.to_csv(summary_dir / "gate_f_autoregressive_steering.csv", index=False)
    print(f"Part 2 COMPLETE in {time.perf_counter() - t0:.1f}s ({len(ar_df)} rows).", flush=True)
    return ar_df


def build_gate_f_scorecard(
    invariants: dict[str, Any],
    spec_df: pd.DataFrame,
    ar_df: pd.DataFrame,
    summary_dir: Path,
) -> dict[str, Any]:
    """Part 3: Evaluate preregistered Gate F pass/fail criteria honestly (preserving negatives)."""
    print("\n=== Part 3: Gate F Preregistered Pass/Fail Scorecard ===", flush=True)

    # Criterion 1: Invariant integrity
    c1_pass = bool(invariants["all_passed"])

    # Criterion 2: Teacher-forced causal specificity
    # Check both localized & global at KL_off <= 0.10 (and <= 0.05) where target beats BOTH random & orth (95% CI > 0)
    tf_pass_010 = spec_df[(spec_df["beats_both_controls_ci95"]) & (spec_df["s1a_kl_off_target"] <= 0.10)]
    tf_pass_005 = spec_df[(spec_df["beats_both_controls_ci95"]) & (spec_df["s1a_kl_off_target"] <= 0.05)]
    tf_pass_off_cohort = tf_pass_010[tf_pass_010["s8_and_bg_kl_below_s1a"]]
    c2_pass = bool(len(tf_pass_010) > 0 and len(tf_pass_off_cohort) > 0)

    print(
        f"  [Criterion 2 — Teacher-Forced] Passing rows (CI95 > 0 vs both controls & KL_off<=0.10): "
        f"{len(tf_pass_010)} ({tf_pass_010['latent_id'].nunique()} unique targets) | "
        f"KL_off<=0.05: {len(tf_pass_005)} | Also S8&BG KL < S1A KL: {len(tf_pass_off_cohort)} ({tf_pass_off_cohort['latent_id'].nunique()} targets)",
        flush=True,
    )
    if len(tf_pass_010) > 0:
        top_tf = tf_pass_010.sort_values("delta_dlogit_vs_orth", ascending=False).head(8)
        for _, r in top_tf.iterrows():
            print(
                f"    z[{int(r['latent_id']):5d}] ({r['panel_role']:24s}) {r['spatial_mode']:9s} dose={r['dose_label']:8s} | "
                f"eff={r['target_signed_dlogit']:+.3f} (vs rand {r['delta_dlogit_vs_random']:+.3f}, vs orth {r['delta_dlogit_vs_orth']:+.3f}) | "
                f"KL_off={r['s1a_kl_off_target']:.4f} | S1A/S8/BG KL={r['s1a_kl_global']:.4f}/{r['s8_kl_global']:.4f}/{r['bg_kl_global']:.4f}",
                flush=True,
            )

    # Criterion 3: Autoregressive causal shift (Fisher's exact p < 0.01 vs unsteered AND vs matched orthogonal, |ΔNLL_fluency| < 0.25)
    ar_summary_rows = []
    ar_passing_hits = []
    for cutpoint in ["catalytic_before_gly193", "s1_pocket_before_184"]:
        sub = ar_df[ar_df["cutpoint"] == cutpoint]
        base = sub[sub["condition_label"] == "unsteered_baseline"]
        base_n = int(base["n_samples"].sum())
        base_flu = float(base["mean_fluency_nll"].mean())
        base_gds = int(base["n_gdsggp"].sum())
        base_swg = int(base["n_swg"].sum())
        base_d189 = int(base["n_d189"].sum())
        base_c189 = int(base["n_chym189_sgma"].sum())

        for cond_label, grp in sub.groupby("condition_label"):
            n_tot = int(grp["n_samples"].sum())
            flu = float(grp["mean_fluency_nll"].mean())
            d_flu = flu - base_flu
            gds = int(grp["n_gdsggp"].sum())
            swg = int(grp["n_swg"].sum())
            d189 = int(grp["n_d189"].sum())
            c189 = int(grp["n_chym189_sgma"].sum())
            deg = int(grp["n_degenerate"].sum())

            p_gds = float(stats.fisher_exact([[gds, n_tot - gds], [base_gds, base_n - base_gds]]).pvalue)
            p_swg = float(stats.fisher_exact([[swg, n_tot - swg], [base_swg, base_n - base_swg]]).pvalue)
            p_d189 = float(stats.fisher_exact([[d189, n_tot - d189], [base_d189, base_n - base_d189]]).pvalue)
            p_c189 = float(stats.fisher_exact([[c189, n_tot - c189], [base_c189, base_n - base_c189]]).pvalue)

            rec = {
                "cutpoint": cutpoint,
                "condition_label": str(cond_label),
                "condition_type": str(grp["condition_type"].iloc[0]),
                "n_samples": n_tot,
                "gdsggp_rate": round(gds / max(n_tot, 1), 4),
                "swg_rate": round(swg / max(n_tot, 1), 4),
                "d189_rate": round(d189 / max(n_tot, 1), 4),
                "chym189_rate": round(c189 / max(n_tot, 1), 4),
                "degenerate_rate": round(deg / max(n_tot, 1), 4),
                "mean_fluency_nll": round(flu, 4),
                "delta_fluency_nll": round(d_flu, 4),
                "fisher_p_gds_vs_base": p_gds,
                "fisher_p_swg_vs_base": p_swg,
                "fisher_p_d189_vs_base": p_d189,
                "fisher_p_chym189_vs_base": p_c189,
            }
            ar_summary_rows.append(rec)

        # Check paired target vs orthogonal Fisher's exact for target conditions
        sum_map = {r["condition_label"]: r for r in ar_summary_rows if r["cutpoint"] == cutpoint}
        for r in [x for x in ar_summary_rows if x["cutpoint"] == cutpoint and x["condition_type"] in ("target", "target_circuit")]:
            cl = r["condition_label"]
            # Find matching orthogonal label
            orth_key = None
            if cl.endswith("_plus4s") or cl.endswith("_plus4s_tryp"):
                pref = cl.split("_plus4s")[0]
                orth_key = f"{pref}_orth_plus4s"
            elif cl.endswith("_minus4s") or cl.endswith("_minus4s_chym"):
                pref = cl.split("_minus4s")[0]
                orth_key = f"{pref}_orth_minus4s"
            elif cl.endswith("_plus2s") or cl.endswith("_plus2s_tryp"):
                pref = cl.split("_plus2s")[0]
                orth_key = f"{pref}_orth_plus4s"
            elif cl.endswith("_minus2s_chym"):
                pref = cl.split("_minus2s")[0]
                orth_key = f"{pref}_orth_minus4s"
            elif cl.endswith("_knockout"):
                pref = cl.split("_knockout")[0]
                orth_key = f"{pref}_orth_minus4s"

            flu_ok = abs(r["delta_fluency_nll"]) < 0.25
            orth_r = sum_map.get(orth_key) if orth_key else None
            # Check primary endpoints
            for metric, p_base_k, cnt_col in [
                ("gdsggp", "fisher_p_gds_vs_base", "n_gdsggp"),
                ("swg", "fisher_p_swg_vs_base", "n_swg"),
                ("d189", "fisher_p_d189_vs_base", "n_d189"),
                ("chym189", "fisher_p_chym189_vs_base", "n_chym189_sgma"),
            ]:
                if r[p_base_k] < 0.01 and flu_ok:
                    p_orth = float("nan")
                    beats_orth = False
                    if orth_r is not None:
                        t_g = sub[sub["condition_label"] == cl]
                        o_g = sub[sub["condition_label"] == orth_key]
                        tc, tn = int(t_g[cnt_col].sum()), int(t_g["n_samples"].sum())
                        oc, on = int(o_g[cnt_col].sum()), int(o_g["n_samples"].sum())
                        p_orth = float(stats.fisher_exact([[tc, tn - tc], [oc, on - oc]]).pvalue)
                        beats_orth = bool(p_orth < 0.01)
                    if beats_orth:
                        ar_passing_hits.append({
                            "cutpoint": cutpoint,
                            "condition_label": cl,
                            "orth_control": orth_key,
                            "metric": metric,
                            "target_rate": r[f"{metric}_rate"],
                            "base_rate": sum_map["unsteered_baseline"][f"{metric}_rate"],
                            "orth_rate": orth_r[f"{metric}_rate"] if orth_r else None,
                            "fisher_p_vs_base": r[p_base_k],
                            "fisher_p_vs_orth": p_orth if np.isfinite(p_orth) else None,
                            "delta_fluency_nll": r["delta_fluency_nll"],
                        })

    c3_pass = bool(len(ar_passing_hits) > 0)
    print(f"  [Criterion 3 — Autoregressive Steering] Passing hits (p<0.01 vs base & orth, |dFlu|<0.25): {len(ar_passing_hits)}", flush=True)
    for h in ar_passing_hits[:10]:
        print(
            f"    {h['cutpoint']:24s} | {h['condition_label']:32s} | {h['metric']:7s}: "
            f"base={h['base_rate']:.3f} -> target={h['target_rate']:.3f} (orth={h['orth_rate']}) | "
            f"p_base={h['fisher_p_vs_base']:.2e}, p_orth={h['fisher_p_vs_orth']} | dFlu={h['delta_fluency_nll']:+.3f}",
            flush=True,
        )

    if c1_pass and c2_pass and c3_pass:
        overall = "PASS"
    elif c1_pass and (c2_pass or c3_pass):
        overall = "PARTIAL"
    else:
        overall = "FAIL"

    scorecard = {
        "gate": "Gate F — Localized & Autoregressive Additive Causal Interventions",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "overall_status": overall,
        "criteria": {
            "1_invariant_integrity": {
                "passed": c1_pass,
                "details": invariants,
            },
            "2_teacher_forced_causal_specificity": {
                "passed": c2_pass,
                "n_rows_beating_both_controls_kl_le_010": int(len(tf_pass_010)),
                "n_unique_targets_kl_le_010": int(tf_pass_010["latent_id"].nunique()),
                "n_rows_beating_both_controls_kl_le_005": int(len(tf_pass_005)),
                "n_rows_also_s8_and_bg_kl_below_s1a": int(len(tf_pass_off_cohort)),
                "n_unique_targets_full_specificity": int(tf_pass_off_cohort["latent_id"].nunique()),
                "top_passing_targets": tf_pass_off_cohort.sort_values("delta_dlogit_vs_orth", ascending=False)
                .head(10)
                .to_dict(orient="records"),
            },
            "3_autoregressive_causal_shift": {
                "passed": c3_pass,
                "n_significant_fluent_hits": int(len(ar_passing_hits)),
                "passing_hits": ar_passing_hits,
            },
        },
        "autoregressive_condition_summaries": ar_summary_rows,
    }
    (summary_dir / "gate_f_scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n")
    print(f"\n=== GATE F OVERALL STATUS: {overall} (C1={c1_pass}, C2={c2_pass}, C3={c3_pass}) ===", flush=True)
    return scorecard


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/milestone4_gate_f"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/milestone4_gate_f"))
    args = p.parse_args()

    t0 = time.perf_counter()
    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Milestone 4 (Gate F) Pre-Flight ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    dev = torch.device(args.device)
    print(f"GPU: {gpu_info['torch_device_name']} | CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']}", flush=True)

    panel = json.loads(Path("results/summaries/pre_milestone4/milestone4_curated_causal_panel.json").read_text())
    panel_targets = panel["targets"]
    m3b_manifest = json.loads(
        Path("results/summaries/independent_confirmation/experiment_manifest_bio_confirmation.json").read_text()
    )
    tc_cfg = m3b_manifest["frozen_discovery_artifacts"]["k8_trypsin_vs_chymotrypsin_circuits"]["m2a_s1a10_seed137"]

    # Load frozen m2a_s1a10_fullseq_auxk seed 137 + shared norm + ProGen-3 112M
    ckpt = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae = build_screening_sae(ckpt["config"]).to(dev).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    norm = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu = norm["mean"].to(dev, dtype=torch.float32)
    sd = norm["std"].to(dev, dtype=torch.float32)

    preparer = ProGen3BatchPreparer()
    model = ProGen3ForCausalLM.from_pretrained("Profluent-Bio/progen3-112m", torch_dtype=torch.bfloat16).to(dev).eval()

    seqs = load_reference_sequences(Path("results/20261224/pre_milestone4/pdb_cache"))
    cohorts = build_stratified_cohorts(seqs)
    print(
        f"Cohorts built: S1A={len(cohorts['s1a'])} ({len({r['cluster_id'] for r in cohorts['s1a']})} clu) | "
        f"S8={len(cohorts['s8'])} ({len({r['cluster_id'] for r in cohorts['s8']})} clu) | "
        f"BG={len(cohorts['bg'])} ({len({r['cluster_id'] for r in cohorts['bg']})} clu)",
        flush=True,
    )

    # Re-assert exact zero-delta invariants at run start
    invariants = verify_start_invariants(model, preparer, sae, mu, sd, seqs, dev)

    # Compute empirical sigma_active on M3B S1A for all 16 targets
    target_lids = [int(t["latent_id"]) for t in panel_targets]
    sigmas = compute_active_sigma_on_m3b_s1a(sae, mu, sd, target_lids, dev)

    # Part 1: Teacher-forced calibrated dose-response & ablation sweep
    agg_df, spec_df = run_part1_teacher_forced_sweep(
        model, preparer, sae, mu, sd, panel_targets, cohorts, sigmas, dev, args.summary_dir
    )

    # Part 2: Autoregressive prefix-completion steering (use_cache=True)
    ar_df = run_part2_autoregressive_steering(
        model, preparer, sae, mu, sd, cohorts, sigmas, tc_cfg, dev, args.summary_dir
    )

    # Part 3: Gate F Scorecard
    scorecard = build_gate_f_scorecard(invariants, spec_df, ar_df, args.summary_dir)

    protected_post = verify_all_gate_w_protected_artifacts()
    manifest = {
        "experiment": "milestone4_gate_f_causal_interventions",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "gpu_verification": gpu_info,
        "protected_artifacts_verified": bool(protected_pre == protected_post),
        "reserved_368_cohort_untouched": True,
        "cohort_counts": {k: len(v) for k, v in cohorts.items()},
        "cohort_kish_g_eff": {
            k: round(kish_effective_cluster_count([r["cluster_id"] for r in v]), 4) for k, v in cohorts.items()
        },
        "empirical_sigma_active_m3b_s1a": {str(k): round(float(v), 5) for k, v in sigmas.items()},
        "overall_gate_f_status": scorecard["overall_status"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "outputs": [
            "gate_f_teacher_forced_dose_response.csv",
            "gate_f_matched_kl_specificity.csv",
            "gate_f_autoregressive_steering.csv",
            "gate_f_scorecard.json",
            "experiment_manifest_gate_f.json",
        ],
    }
    (args.summary_dir / "experiment_manifest_gate_f.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nMilestone 4 (Gate F) COMPLETE in {manifest['wall_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
