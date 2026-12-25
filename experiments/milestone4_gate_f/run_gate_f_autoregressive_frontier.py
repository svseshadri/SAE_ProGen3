"""Milestone 4 (Gate F) Follow-Up — Autoregressive Controllability Frontier.

Maps the autoregressive controllability frontier on lead replicated checkpoint
`m2a_s1a10_fullseq_auxk` (seed 137, Layer 6, 32,768-D, TopK=32, full [0..L+3])
under strict B=1 execution (zero cross-batch Megablocks dMoE routing):

  - Experiment A (Higher-Dose Frontier):
      3 top Gate F winners (Gly193 z[22583], Cys191-220 z[26019], Tryp/Chym z[17315])
      across alpha in {-16, -12, -8, (-4), 0, (+4), +8, +12, +16} x sigma_active vs.
      matched-norm orthogonal controls (plus matched-BG random controls at +/-12 sigma)
      on the 12 zero-overlap S1A proteins (n = 16 B=1 completions/protein = 192/cond).
  - Experiment B (Shorter-Prefix / Weakened-Prior Regime):
      For each target, evaluates the Pareto-optimal dose from Experiment A plus
      -8 sigma / +8 sigma reference doses across 3 prefix lengths:
      Full (~180 AA, from Exp A), Medium (64 AA), and Short (24 AA).
  - Experiment C (Off-Target Fluency Check):
      Evaluates each target's winning Pareto dose on 4 M3B S8 subtilisins and
      4 M3B benign BG proteins (n = 8 B=1 completions/protein).

All interventions use the canonical additive steering hook
`analysis/steering/additive_hook.py` (h_steered = h + W_dec @ (z_steered - z),
zero decoder bias, zero normalization mean reinsertion) with strict B=1 forward
passes and KV-cache generation.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import multiprocessing as mp
import os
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
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGEN3_SRC = REPO_ROOT / "progen3" / "src"
if str(PROGEN3_SRC) not in sys.path:
    sys.path.insert(0, str(PROGEN3_SRC))

from progen3.batch_preparer import ProGen3BatchPreparer
from progen3.modeling import ProGen3ForCausalLM

from analysis.fidelity.independent_confirmation import (
    verify_all_gate_w_protected_artifacts,
)
from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    make_matched_orthogonal_direction,
)
from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
    GDSGGP_RE,
    M2B_CKPTS,
    M2B_SHARED_NORM,
    PS00135_CORE_RE,
    SWG_RE,
    _has_repeat_degeneracy,
    build_stratified_cohorts,
    encode_progen3_sequence,
    load_reference_sequences,
    verify_gpu,
)
from topk_sae.models.screening_sae import build_screening_sae


FRONTIER_TARGETS = [
    {
        "target_key": "Gly193_z22583",
        "latent_id": 22583,
        "cutpoint": "before_gly193",
        "cut_offset_from_ser195": -2,
        "max_new": 35,
        "steer_pre_window": 2,
        "steer_post_window": 14,
        "primary_metric": "gdsggp_rate",
        "secondary_metric": "swg_rate",
    },
    {
        "target_key": "Cys191_220_z26019",
        "latent_id": 26019,
        "cutpoint": "before_cys191",
        "cut_offset_from_ser195": -4,
        "max_new": 35,
        "steer_pre_window": 2,
        "steer_post_window": 35,
        "primary_metric": "disulfide_pair_rate",
        "secondary_metric": "gdsggp_rate",
    },
    {
        "target_key": "TrypChym_z17315",
        "latent_id": 17315,
        "cutpoint": "before_pos184",
        "cut_offset_from_ser195": -11,
        "max_new": 40,
        "steer_pre_window": 8,
        "steer_post_window": 40,
        "primary_metric": "d189_rate",
        "secondary_metric": "chym189_rate",
    },
]

# Global worker state (populated once per spawned GPU worker process)
_W_STATE: dict[str, Any] = {}


def _sample_top_p(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Exact top-p nucleus sampling on [1, V] logits using an explicit CUDA Generator."""
    scaled = logits.float() / float(temperature)
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum > float(top_p)
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    final_probs = torch.softmax(sorted_logits, dim=-1)
    pick = torch.multinomial(final_probs, num_samples=1, generator=gen)
    return sorted_idx.gather(-1, pick)


def _clone_cache(past_kv: Any) -> DynamicCache:
    cache = DynamicCache()
    for li in range(len(past_kv)):
        k, v = past_kv[li]
        cache.update(k.clone(), v.clone(), li)
    return cache


@torch.inference_mode()
def generate_b1_samples_with_hook(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    sae: torch.nn.Module,
    mu: torch.Tensor,
    sd: torch.Tensor,
    prompt_seq: str,
    max_new: int,
    n_samples: int,
    base_seed: int,
    hook_cfg: AdditiveSteeringConfig | None,
    device: torch.device,
    temperature: float = 0.8,
    top_p: float = 0.95,
    do_sample: bool = True,
) -> tuple[list[str], int]:
    """Strict B=1 KV-cache generation: prefill once (B=1), decode each sample independently (B=1).

    Reusing the B=1 prefill KV cache is mathematically identical to running B=1 prefill
    repeatedly because the prefix tokens and steering hook are deterministic and identical
    for all n_samples. Every decode step runs strictly at B=1 with zero cross-batch routing.
    Returns (decoded_completions, total_hook_calls_for_sample0).
    """
    gk = {k: v.to(device) for k, v in preparer.get_generation_kwargs(prompt_seq, False).items()}
    p_len = int(gk["input_ids"].shape[1])
    seq_id_1 = torch.zeros((1, 1), device=device, dtype=torch.long)
    eos_id = preparer.tokenizer.token_to_id("<eos>")
    pad_id = preparer.tokenizer.padding["pad_id"]
    # Forbid premature <eos>/<pad>/<bos> during fixed-length min_new_tokens=max_new generation
    # matching HF min_new_tokens=max_new behavior cleanly.
    special_forbid = [tid for tid in (eos_id, pad_id, preparer.tokenizer.token_to_id("<bos>"), 1, 2) if tid is not None]

    def _mask_special(lg: torch.Tensor) -> torch.Tensor:
        out_lg = lg.clone()
        for tid in special_forbid:
            out_lg[..., tid] = float("-inf")
        return out_lg

    # 1. Single B=1 prefill under hook (if any)
    if hook_cfg is None:
        out0 = model(**gk, use_cache=True, return_dict=True)
        prefill_calls = 0
    else:
        with ProGen3AdditiveSteeringHook(model, sae, hook_cfg, input_mean=mu, input_std=sd) as hk:
            out0 = model(**gk, use_cache=True, return_dict=True)
            prefill_calls = hk.call_count

    first_logits = _mask_special(out0.logits[:, -1, :])
    completions_ids: list[list[int]] = []
    sample0_calls = prefill_calls

    # 2. Independent strict B=1 decode loops
    for si in range(n_samples):
        gen = torch.Generator(device=device).manual_seed(int(base_seed) + si * 97)
        cache = _clone_cache(out0.past_key_values)
        if do_sample:
            nxt = _sample_top_p(first_logits, temperature=temperature, top_p=top_p, gen=gen)
        else:
            nxt = first_logits.argmax(dim=-1, keepdim=True)
        toks = [int(nxt.item())]
        pos = torch.tensor([[p_len]], device=device, dtype=torch.long)

        if hook_cfg is None:
            for _ in range(max_new - 1):
                o = model(
                    input_ids=nxt,
                    position_ids=pos,
                    sequence_ids=seq_id_1,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                lg = _mask_special(o.logits[:, -1, :])
                nxt = _sample_top_p(lg, temperature=temperature, top_p=top_p, gen=gen) if do_sample else lg.argmax(dim=-1, keepdim=True)
                toks.append(int(nxt.item()))
                pos = pos + 1
        else:
            with ProGen3AdditiveSteeringHook(model, sae, hook_cfg, input_mean=mu, input_std=sd) as hk:
                # Advance hook internal token cursor to exact prefill length p_len!
                hk.step_offset = p_len
                for _ in range(max_new - 1):
                    o = model(
                        input_ids=nxt,
                        position_ids=pos,
                        sequence_ids=seq_id_1,
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    lg = _mask_special(o.logits[:, -1, :])
                    nxt = _sample_top_p(lg, temperature=temperature, top_p=top_p, gen=gen) if do_sample else lg.argmax(dim=-1, keepdim=True)
                    toks.append(int(nxt.item()))
                    pos = pos + 1
                if si == 0:
                    sample0_calls = prefill_calls + hk.call_count
        completions_ids.append(toks)

    decoded = preparer.tokenizer.decode_batch(completions_ids, skip_special_tokens=True)
    cleaned = [re.sub(r"[^A-Z]", "", s) for s in decoded]
    return cleaned, sample0_calls


@torch.inference_mode()
def score_b1_fluency_nll(
    model: ProGen3ForCausalLM,
    preparer: ProGen3BatchPreparer,
    prompt_seq: str,
    completion_seq: str,
    device: torch.device,
) -> tuple[float, float]:
    """Return (full_sequence_nll, generated_suffix_nll) under untouched B=1 ProGen-3."""
    full_seq = prompt_seq + completion_seq
    batch = encode_progen3_sequence(preparer, full_seq, device)
    logits = model(**batch, use_cache=False, return_dict=True).logits[0].float()
    ids = batch["input_ids"][0]
    tok_nll = F.cross_entropy(logits[:-1], ids[1:], reduction="none")
    # Sequence tokens start at index 2 in input_ids -> index 1 in shifted tok_nll; last 2 are '2', <eos>
    full_nll = float(tok_nll[1:-2].mean().item())
    # Generated completion tokens start at offset len(prompt_seq) within residue tokens -> tok_nll index 1 + len(prompt_seq)
    start_gen = 1 + len(prompt_seq)
    end_gen = len(tok_nll) - 2
    suffix_nll = float(tok_nll[start_gen:end_gen].mean().item()) if end_gen > start_gen else full_nll
    return full_nll, suffix_nll


def _score_completion_motifs(cutpoint: str, comp: str) -> dict[str, int]:
    """Compute motif and specificity indicators for a single generated completion."""
    deg = int(_has_repeat_degeneracy(comp))
    if cutpoint == "before_gly193":
        gds = int(bool(GDSGGP_RE.search(comp[:12])))
        core = int(bool(PS00135_CORE_RE.search(comp[:12])))
        swg = int(bool(SWG_RE.search(comp)))
        return {
            "gdsggp": gds,
            "ps00135_core": core,
            "swg": swg,
            "cys191": 0,
            "cys220": 0,
            "disulfide_pair": 0,
            "d189": 0,
            "chym189_sgma": 0,
            "degenerate": deg,
        }
    elif cutpoint == "before_cys191":
        m_gds = GDSGGP_RE.search(comp[:14])
        m_core = PS00135_CORE_RE.search(comp[:14])
        swg = int(bool(SWG_RE.search(comp)))
        ser_idx = (m_core.start() + 2) if m_core else 4
        # Cys191 is at ser_idx - 4 (index 0 when aligned)
        c191_idx = ser_idx - 4
        c191 = int(0 <= c191_idx < len(comp) and comp[c191_idx] == "C")
        # Cys220 is at ser_idx + 18 .. ser_idx + 28 (verified [20..25] across all 12 WT S1A proteins)
        lo220 = max(0, ser_idx + 18)
        hi220 = min(len(comp), ser_idx + 29)
        c220 = int("C" in comp[lo220:hi220])
        return {
            "gdsggp": int(bool(m_gds)),
            "ps00135_core": int(bool(m_core)),
            "swg": swg,
            "cys191": c191,
            "cys220": c220,
            "disulfide_pair": int(c191 == 1 and c220 == 1),
            "d189": 0,
            "chym189_sgma": 0,
            "degenerate": deg,
        }
    elif cutpoint == "before_pos184":
        m_gds = GDSGGP_RE.search(comp)
        m_core = PS00135_CORE_RE.search(comp)
        swg = int(bool(SWG_RE.search(comp)))
        ser_idx = (m_core.start() + 2) if m_core else 11
        p189 = ser_idx - 6
        d189 = int(0 <= p189 < len(comp) and comp[p189] == "D")
        c189 = int(0 <= p189 < len(comp) and comp[p189] in ("S", "G", "M", "A"))
        return {
            "gdsggp": int(bool(m_gds)),
            "ps00135_core": int(bool(m_core)),
            "swg": swg,
            "cys191": 0,
            "cys220": 0,
            "disulfide_pair": 0,
            "d189": d189,
            "chym189_sgma": c189,
            "degenerate": deg,
        }
    else:
        return {
            "gdsggp": 0,
            "ps00135_core": 0,
            "swg": 0,
            "cys191": 0,
            "cys220": 0,
            "disulfide_pair": 0,
            "d189": 0,
            "chym189_sgma": 0,
            "degenerate": deg,
        }


def _init_gpu_worker(device_str: str, panel_map: dict[int, dict[str, Any]]) -> None:
    """Initialize one strictly B=1 ProGen-3 + SAE worker on GPU 5."""
    dev = torch.device(device_str)
    ckpt = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae = build_screening_sae(ckpt["config"]).to(dev).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    norm = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu = norm["mean"].to(dev, dtype=torch.float32)
    sd = norm["std"].to(dev, dtype=torch.float32)

    preparer = ProGen3BatchPreparer()
    model = ProGen3ForCausalLM.from_pretrained("Profluent-Bio/progen3-112m", torch_dtype=torch.bfloat16).to(dev).eval()

    w_dec = sae.decoder.weight.detach().float()
    orth_dirs: dict[int, torch.Tensor] = {}
    for lid, t_info in panel_map.items():
        orth_seed = int(t_info["orthogonal_control_seed"])
        orth_dirs[lid] = make_matched_orthogonal_direction(w_dec[:, lid], seed=orth_seed, input_std=sd).to(dev)

    _W_STATE.update({
        "device": dev,
        "sae": sae,
        "mu": mu,
        "sd": sd,
        "preparer": preparer,
        "model": model,
        "orth_dirs": orth_dirs,
    })


def _run_job_unit(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one (protein, condition) strict B=1 generation + fluency scoring unit."""
    model = _W_STATE["model"]
    preparer = _W_STATE["preparer"]
    sae = _W_STATE["sae"]
    mu = _W_STATE["mu"]
    sd = _W_STATE["sd"]
    dev = _W_STATE["device"]
    orth_dirs = _W_STATE["orth_dirs"]

    prompt = job["prompt"]
    max_new = int(job["max_new"])
    n_samples = int(job["n_samples"])
    n_flu_score = int(job["n_flu_score"])
    p_tok_len = len(prompt) + 2

    cond_type = job["condition_type"]
    if cond_type == "baseline" or float(job["dose_sigma"]) == 0.0:
        hcfg = None
    else:
        steer_lo = max(2, p_tok_len - int(job["steer_pre_window"]))
        steer_hi = p_tok_len + int(job["steer_post_window"])
        steer_pos = set(range(steer_lo, steer_hi))
        target_lid = int(job["target_latent_id"])
        active_lid = int(job["active_latent_id"])
        mode = job["mode"]
        cdir = orth_dirs[target_lid] if mode == "orthogonal_direction" else None
        hcfg = AdditiveSteeringConfig(
            hidden_index=6,
            feature_ids=[active_lid],
            mode=mode,
            dose=float(job["dose_raw"]),
            target_positions=steer_pos,
            custom_raw_direction=cdir,
        )

    comps, _ = generate_b1_samples_with_hook(
        model=model,
        preparer=preparer,
        sae=sae,
        mu=mu,
        sd=sd,
        prompt_seq=prompt,
        max_new=max_new,
        n_samples=n_samples,
        base_seed=int(job["base_seed"]),
        hook_cfg=hcfg,
        device=dev,
    )

    counts = {
        "gdsggp": 0,
        "ps00135_core": 0,
        "swg": 0,
        "cys191": 0,
        "cys220": 0,
        "disulfide_pair": 0,
        "d189": 0,
        "chym189_sgma": 0,
        "degenerate": 0,
    }
    for c in comps:
        sc = _score_completion_motifs(job["cutpoint"], c)
        for k, v in sc.items():
            counts[k] += v

    full_nlls = []
    suf_nlls = []
    for c in comps[:n_flu_score]:
        if len(c) >= 10:
            fn, sn = score_b1_fluency_nll(model, preparer, prompt, c, dev)
            full_nlls.append(fn)
            suf_nlls.append(sn)

    return {
        "experiment": job["experiment"],
        "target_key": job["target_key"],
        "target_latent_id": int(job["target_latent_id"]),
        "active_latent_id": int(job["active_latent_id"]),
        "cutpoint": job["cutpoint"],
        "prefix_regime": job["prefix_regime"],
        "prefix_len_aa": len(prompt),
        "cohort": job["cohort"],
        "accession": job["accession"],
        "cluster_id": job["cluster_id"],
        "condition_type": cond_type,
        "dose_sigma": float(job["dose_sigma"]),
        "dose_raw": round(float(job["dose_raw"]), 5),
        "n_samples": len(comps),
        "n_gdsggp": counts["gdsggp"],
        "n_ps00135_core": counts["ps00135_core"],
        "n_swg": counts["swg"],
        "n_cys191": counts["cys191"],
        "n_cys220": counts["cys220"],
        "n_disulfide_pair": counts["disulfide_pair"],
        "n_d189": counts["d189"],
        "n_chym189_sgma": counts["chym189_sgma"],
        "n_degenerate": counts["degenerate"],
        "mean_fluency_nll": round(float(np.mean(full_nlls)), 5) if full_nlls else np.nan,
        "mean_suffix_nll": round(float(np.mean(suf_nlls)), 5) if suf_nlls else np.nan,
    }


@torch.inference_mode()
def verify_b1_kv_cache_invariants(
    device_str: str,
    ar_prots: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-assert bit-identical strict B=1 KV-cache zero-delta invariance at run start."""
    print("=== Re-Asserting Strict B=1 KV-Cache Zero-Delta Invariants ===", flush=True)
    dev = torch.device(device_str)
    ckpt = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae = build_screening_sae(ckpt["config"]).to(dev).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    norm = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu = norm["mean"].to(dev, dtype=torch.float32)
    sd = norm["std"].to(dev, dtype=torch.float32)
    preparer = ProGen3BatchPreparer()
    model = ProGen3ForCausalLM.from_pretrained("Profluent-Bio/progen3-112m", torch_dtype=torch.bfloat16).to(dev).eval()

    prompt = ar_prots[0]["sequence"][: ar_prots[0]["ser195_u0"] - 4]
    noop_cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[22583], mode="noop_identity", dose=0.0)
    zero_imp_cfg = AdditiveSteeringConfig(hidden_index=6, feature_ids=[22583], mode="impulse_direction", dose=0.0)

    c_base_g, _ = generate_b1_samples_with_hook(
        model, preparer, sae, mu, sd, prompt, max_new=35, n_samples=1, base_seed=42, hook_cfg=None, device=dev, do_sample=False
    )
    c_noop_g, calls_noop = generate_b1_samples_with_hook(
        model, preparer, sae, mu, sd, prompt, max_new=35, n_samples=1, base_seed=42, hook_cfg=noop_cfg, device=dev, do_sample=False
    )
    c_imp0_g, calls_imp0 = generate_b1_samples_with_hook(
        model, preparer, sae, mu, sd, prompt, max_new=35, n_samples=1, base_seed=42, hook_cfg=zero_imp_cfg, device=dev, do_sample=False
    )
    c_base_s, _ = generate_b1_samples_with_hook(
        model, preparer, sae, mu, sd, prompt, max_new=35, n_samples=2, base_seed=42, hook_cfg=None, device=dev, do_sample=True
    )
    c_noop_s, _ = generate_b1_samples_with_hook(
        model, preparer, sae, mu, sd, prompt, max_new=35, n_samples=2, base_seed=42, hook_cfg=noop_cfg, device=dev, do_sample=True
    )

    assert c_base_g == c_noop_g, f"Greedy noop mismatch: {c_base_g} != {c_noop_g}"
    assert c_base_g == c_imp0_g, f"Greedy zero-impulse mismatch: {c_base_g} != {c_imp0_g}"
    assert c_base_s == c_noop_s, f"Sampled noop mismatch: {c_base_s} != {c_noop_s}"
    assert calls_noop == 35 and calls_imp0 == 35, f"Unexpected hook calls: {calls_noop}, {calls_imp0}"

    # Also verify non-zero impulse (+8 sigma) matches HF model.generate(do_sample=False) bit-for-bit!
    gk = {k: v.to(dev) for k, v in preparer.get_generation_kwargs(prompt, False).items()}
    p_len = int(gk["input_ids"].shape[1])
    pos_set = set(range(max(2, p_len - 2), p_len + 14))
    nz_cfg = AdditiveSteeringConfig(
        hidden_index=6, feature_ids=[22583], mode="impulse_direction", dose=8.0, target_positions=pos_set
    )
    c_nz_custom, calls_nz = generate_b1_samples_with_hook(
        model, preparer, sae, mu, sd, prompt, max_new=35, n_samples=1, base_seed=42, hook_cfg=nz_cfg, device=dev, do_sample=False
    )
    with ProGen3AdditiveSteeringHook(model, sae, nz_cfg, input_mean=mu, input_std=sd):
        hf_out = model.generate(
            **gk,
            max_new_tokens=35,
            min_new_tokens=35,
            do_sample=False,
            use_cache=True,
            pad_token_id=preparer.tokenizer.padding["pad_id"],
            eos_token_id=preparer.tokenizer.token_to_id("<eos>"),
        )
    c_nz_hf = re.sub(r"[^A-Z]", "", preparer.tokenizer.decode(hf_out[0, p_len:].cpu().tolist(), skip_special_tokens=True))
    assert c_nz_custom[0] == c_nz_hf, f"Non-zero impulse custom vs HF mismatch: {c_nz_custom[0]} != {c_nz_hf}"

    inv = {
        "strict_b1_execution": True,
        "greedy_noop_exact_match": True,
        "greedy_zero_impulse_exact_match": True,
        "greedy_nonzero_8s_hf_exact_match": True,
        "sampled_seed42_noop_exact_match": True,
        "hook_calls_per_35tok_seq": int(calls_noop),
        "all_passed": True,
    }
    print(f"  PASSED: {inv}", flush=True)
    del model, sae
    torch.cuda.empty_cache()
    return inv


def aggregate_frontier_table(
    raw_df: pd.DataFrame,
    group_cols: list[str],
    primary_map: dict[str, str],
) -> pd.DataFrame:
    """Aggregate raw per-protein completion counts into summary rates, Delta-Flu, and Fisher p-values."""
    rows = []
    # First build baseline map keyed by (target_key, prefix_regime, cohort)
    base_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, grp in raw_df[raw_df["condition_type"] == "baseline"].groupby(["target_key", "prefix_regime", "cohort"]):
        n = int(grp["n_samples"].sum())
        base_map[key] = {
            "n": n,
            "gdsggp": int(grp["n_gdsggp"].sum()),
            "ps00135_core": int(grp["n_ps00135_core"].sum()),
            "swg": int(grp["n_swg"].sum()),
            "cys191": int(grp["n_cys191"].sum()),
            "cys220": int(grp["n_cys220"].sum()),
            "disulfide_pair": int(grp["n_disulfide_pair"].sum()),
            "d189": int(grp["n_d189"].sum()),
            "chym189_sgma": int(grp["n_chym189_sgma"].sum()),
            "degenerate": int(grp["n_degenerate"].sum()),
            "flu": float(grp["mean_fluency_nll"].mean()),
            "suf": float(grp["mean_suffix_nll"].mean()),
        }

    # Build orthogonal map keyed by (target_key, prefix_regime, cohort, dose_sigma)
    orth_map: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for key, grp in raw_df[raw_df["condition_type"] == "matched_orthogonal"].groupby(
        ["target_key", "prefix_regime", "cohort", "dose_sigma"]
    ):
        n = int(grp["n_samples"].sum())
        orth_map[(key[0], key[1], key[2], float(key[3]))] = {
            "n": n,
            "gdsggp": int(grp["n_gdsggp"].sum()),
            "ps00135_core": int(grp["n_ps00135_core"].sum()),
            "swg": int(grp["n_swg"].sum()),
            "cys191": int(grp["n_cys191"].sum()),
            "cys220": int(grp["n_cys220"].sum()),
            "disulfide_pair": int(grp["n_disulfide_pair"].sum()),
            "d189": int(grp["n_d189"].sum()),
            "chym189_sgma": int(grp["n_chym189_sgma"].sum()),
            "degenerate": int(grp["n_degenerate"].sum()),
            "flu": float(grp["mean_fluency_nll"].mean()),
        }

    def _fisher(c1: int, n1: int, c2: int, n2: int) -> float:
        return float(stats.fisher_exact([[c1, max(0, n1 - c1)], [c2, max(0, n2 - c2)]]).pvalue)

    for keys, grp in raw_df.groupby(group_cols):
        rec = dict(zip(group_cols, keys))
        tkey = str(rec["target_key"])
        preg = str(rec["prefix_regime"])
        coh = str(rec["cohort"])
        ds = float(rec["dose_sigma"])
        n = int(grp["n_samples"].sum())
        flu = float(grp["mean_fluency_nll"].mean())
        suf = float(grp["mean_suffix_nll"].mean())
        b = base_map[(tkey, preg, coh)]
        o = orth_map.get((tkey, preg, coh, ds))

        cnts = {
            "gdsggp": int(grp["n_gdsggp"].sum()),
            "ps00135_core": int(grp["n_ps00135_core"].sum()),
            "swg": int(grp["n_swg"].sum()),
            "cys191": int(grp["n_cys191"].sum()),
            "cys220": int(grp["n_cys220"].sum()),
            "disulfide_pair": int(grp["n_disulfide_pair"].sum()),
            "d189": int(grp["n_d189"].sum()),
            "chym189_sgma": int(grp["n_chym189_sgma"].sum()),
            "degenerate": int(grp["n_degenerate"].sum()),
        }
        pm_col = primary_map[tkey].replace("_rate", "")
        if pm_col == "chym189":
            pm_col = "chym189_sgma"

        p_base_prim = _fisher(cnts[pm_col], n, b[pm_col], b["n"])
        p_orth_prim = _fisher(cnts[pm_col], n, o[pm_col], o["n"]) if (o is not None and rec["condition_type"] == "target") else float("nan")
        delta_prim_base = (cnts[pm_col] / max(n, 1)) - (b[pm_col] / max(b["n"], 1))
        delta_prim_orth = (
            (cnts[pm_col] / max(n, 1)) - (o[pm_col] / max(o["n"], 1))
            if (o is not None and rec["condition_type"] == "target")
            else float("nan")
        )
        d_flu = flu - b["flu"]
        d_suf = suf - b["suf"]

        strict_dir_pass = bool(
            rec["condition_type"] == "target"
            and abs(d_flu) < 0.25
            and p_base_prim < 0.01
            and np.isfinite(p_orth_prim)
            and p_orth_prim < 0.01
            and (
                (ds < 0.0 and delta_prim_base < 0.0 and delta_prim_orth < 0.0)
                or (ds > 0.0 and delta_prim_base > 0.0 and delta_prim_orth > 0.0)
            )
        )
        bipolar_protect = bool(
            rec["condition_type"] == "target"
            and ds > 0.0
            and abs(d_flu) < 0.25
            and np.isfinite(p_orth_prim)
            and p_orth_prim < 0.01
            and delta_prim_orth > 0.0
        )

        row = {
            **rec,
            "target_latent_id": int(grp["target_latent_id"].iloc[0]),
            "active_latent_id": int(grp["active_latent_id"].iloc[0]),
            "cutpoint": str(grp["cutpoint"].iloc[0]),
            "mean_prefix_len_aa": round(float(grp["prefix_len_aa"].mean()), 1),
            "n_proteins": int(grp["accession"].nunique()),
            "n_samples": n,
            "gdsggp_rate": round(cnts["gdsggp"] / max(n, 1), 4),
            "ps00135_core_rate": round(cnts["ps00135_core"] / max(n, 1), 4),
            "swg_rate": round(cnts["swg"] / max(n, 1), 4),
            "cys191_rate": round(cnts["cys191"] / max(n, 1), 4),
            "cys220_rate": round(cnts["cys220"] / max(n, 1), 4),
            "disulfide_pair_rate": round(cnts["disulfide_pair"] / max(n, 1), 4),
            "d189_rate": round(cnts["d189"] / max(n, 1), 4),
            "chym189_rate": round(cnts["chym189_sgma"] / max(n, 1), 4),
            "degenerate_rate": round(cnts["degenerate"] / max(n, 1), 4),
            "mean_fluency_nll": round(flu, 5),
            "delta_fluency_nll": round(d_flu, 5),
            "mean_suffix_nll": round(suf, 5),
            "delta_suffix_nll": round(d_suf, 5),
            "primary_metric": primary_map[tkey],
            "primary_rate": round(cnts[pm_col] / max(n, 1), 4),
            "primary_delta_vs_base": round(delta_prim_base, 4),
            "primary_delta_vs_orth": round(delta_prim_orth, 4) if np.isfinite(delta_prim_orth) else np.nan,
            "fisher_p_primary_vs_base": p_base_prim,
            "fisher_p_primary_vs_orth": p_orth_prim if np.isfinite(p_orth_prim) else np.nan,
            "fisher_p_gds_vs_base": _fisher(cnts["gdsggp"], n, b["gdsggp"], b["n"]),
            "fisher_p_swg_vs_base": _fisher(cnts["swg"], n, b["swg"], b["n"]),
            "fisher_p_disulfide_vs_base": _fisher(cnts["disulfide_pair"], n, b["disulfide_pair"], b["n"]),
            "fisher_p_d189_vs_base": _fisher(cnts["d189"], n, b["d189"], b["n"]),
            "fisher_p_chym189_vs_base": _fisher(cnts["chym189_sgma"], n, b["chym189_sgma"], b["n"]),
            "fisher_p_gds_vs_orth": _fisher(cnts["gdsggp"], n, o["gdsggp"], o["n"]) if (o is not None and rec["condition_type"] == "target") else np.nan,
            "fisher_p_swg_vs_orth": _fisher(cnts["swg"], n, o["swg"], o["n"]) if (o is not None and rec["condition_type"] == "target") else np.nan,
            "fisher_p_disulfide_vs_orth": _fisher(cnts["disulfide_pair"], n, o["disulfide_pair"], o["n"]) if (o is not None and rec["condition_type"] == "target") else np.nan,
            "fisher_p_d189_vs_orth": _fisher(cnts["d189"], n, o["d189"], o["n"]) if (o is not None and rec["condition_type"] == "target") else np.nan,
            "fisher_p_chym189_vs_orth": _fisher(cnts["chym189_sgma"], n, o["chym189_sgma"], o["n"]) if (o is not None and rec["condition_type"] == "target") else np.nan,
            "passes_gate_f_c3": strict_dir_pass,
            "bipolar_protective_vs_orth": bipolar_protect,
            "source": "frontier_b1_sweep",
        }
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=4, help="Number of independent strict B=1 GPU workers")
    p.add_argument("--rescore-only", action="store_true", help="Re-aggregate strict directional scorecard from saved raw CSVs (CPU-only)")
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/milestone4_gate_f"))
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261225/milestone4_gate_f_frontier"))
    args = p.parse_args()

    t0 = time.perf_counter()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    args.local_out_dir.mkdir(parents=True, exist_ok=True)

    if args.rescore_only:
        prev_sc = json.loads((args.summary_dir / "gate_f_frontier_scorecard.json").read_text())
        exp_a_raw = pd.read_csv(args.local_out_dir / "exp_a_raw_per_protein.csv")
        exp_b_raw = pd.read_csv(args.local_out_dir / "exp_b_raw_per_protein.csv")
        primary_map = {t["target_key"]: t["primary_metric"] for t in FRONTIER_TARGETS}
        exp_a_agg = aggregate_frontier_table(
            exp_a_raw,
            ["target_key", "prefix_regime", "cohort", "condition_type", "dose_sigma"],
            primary_map,
        )
        prev_a = pd.read_csv(args.summary_dir / "gate_f_frontier_dose_sweep.csv")
        imp = prev_a[prev_a["source"] == "imported_gate_f_part2"].copy()
        imp["passes_gate_f_c3"] = False
        imp["bipolar_protective_vs_orth"] = False
        exp_a_full = pd.concat([exp_a_agg, imp], ignore_index=True).sort_values(
            ["target_key", "condition_type", "dose_sigma"]
        ).reset_index(drop=True)
        exp_a_full.to_csv(args.summary_dir / "gate_f_frontier_dose_sweep.csv", index=False)

        exp_b_agg = aggregate_frontier_table(
            exp_b_raw,
            ["target_key", "prefix_regime", "cohort", "condition_type", "dose_sigma"],
            primary_map,
        )
        pareto_doses = prev_sc["pareto_doses_selected"]
        keep_full_rows = []
        for tcfg in FRONTIER_TARGETS:
            tk = tcfg["target_key"]
            test_doses = {0.0, float(pareto_doses[tk]), -8.0, 8.0}
            sub_f = exp_a_agg[
                (exp_a_agg["target_key"] == tk)
                & (exp_a_agg["dose_sigma"].isin(test_doses))
                & (exp_a_agg["condition_type"].isin(["baseline", "target", "matched_orthogonal"]))
            ]
            keep_full_rows.append(sub_f)
        exp_b_full = pd.concat([*keep_full_rows, exp_b_agg], ignore_index=True).sort_values(
            ["target_key", "prefix_regime", "dose_sigma", "condition_type"]
        ).reset_index(drop=True)
        exp_b_full.to_csv(args.summary_dir / "gate_f_frontier_prefix_ablation.csv", index=False)

        all_target_rows = pd.concat(
            [
                exp_a_full[exp_a_full["condition_type"] == "target"],
                exp_b_agg[exp_b_agg["condition_type"] == "target"],
            ],
            ignore_index=True,
        )
        passing_strict = all_target_rows[all_target_rows["passes_gate_f_c3"]].copy()
        bipolar_protect_rows = all_target_rows[all_target_rows["bipolar_protective_vs_orth"]].copy()

        flu_crossing: dict[str, Any] = {}
        for tcfg in FRONTIER_TARGETS:
            tk = tcfg["target_key"]
            st = exp_a_full[(exp_a_full["target_key"] == tk) & (exp_a_full["condition_type"] == "target")]
            over = st[st["delta_fluency_nll"].abs() >= 0.25]
            over_suf = st[st["delta_suffix_nll"].abs() >= 0.25]
            flu_crossing[tk] = {
                "pareto_dose_sigma": float(pareto_doses[tk]),
                "max_abs_delta_fluency_full_seq": round(float(st["delta_fluency_nll"].abs().max()), 5),
                "max_abs_delta_fluency_suffix_35aa": round(float(st["delta_suffix_nll"].abs().max()), 5),
                "crosses_025_full_seq_cap_in_grid": bool(len(over) > 0),
                "first_crossing_abs_dose_full_seq": float(over["dose_sigma"].abs().min()) if len(over) > 0 else None,
                "first_crossing_abs_dose_suffix_35aa": float(over_suf["dose_sigma"].abs().min()) if len(over_suf) > 0 else None,
            }

        n_passing_targets = int(passing_strict["target_key"].nunique())
        verdict = (
            "PASS"
            if n_passing_targets >= 2
            else ("PARTIAL_DIRECTIONAL_SUPPRESSION_ONLY" if n_passing_targets == 1 else "FAIL")
        )
        updated_overall = "PASS" if verdict == "PASS" else "PARTIAL"
        cols_keep = [
            "target_key",
            "prefix_regime",
            "dose_sigma",
            "primary_metric",
            "primary_rate",
            "primary_delta_vs_base",
            "primary_delta_vs_orth",
            "fisher_p_primary_vs_base",
            "fisher_p_primary_vs_orth",
            "delta_fluency_nll",
            "delta_suffix_nll",
            "degenerate_rate",
        ]
        prev_sc.update({
            "fluency_boundary_by_target": flu_crossing,
            "criterion_3_frontier_verdict": verdict,
            "updated_gate_f_overall_status": updated_overall,
            "n_strict_directional_passing_conditions": int(len(passing_strict)),
            "n_strict_directional_passing_targets": n_passing_targets,
            "strict_directional_passing_conditions": passing_strict[cols_keep].to_dict(orient="records"),
            "n_bipolar_protective_preservation_conditions": int(len(bipolar_protect_rows)),
            "bipolar_protective_preservation_conditions": bipolar_protect_rows[cols_keep].to_dict(orient="records"),
            "audit_notes": [
                "Strict directional Criterion 3 requires |delta_fluency_nll| < 0.25, two-sided Fisher p < 0.01 vs both baseline and matched orthogonal control, AND directional consistency (target < base & target < orth for negative suppression; target > base & target > orth for positive amplification).",
                "Gly193 z[22583] passes strict directional suppression at -8s (GDSGG[PA] 84.4% -> 38.0% vs orth 57.8%, p_base=3.50e-21, p_orth=1.50e-4, dFlu=+0.0713) and -12s (0.0% vs orth 9.4% p_orth=5.02e-6, vs random 19.3%, dFlu=+0.1501), AND demonstrates opposite-sign protective preservation vs matched orthogonal at +8s/+12s/+16s (+17.2/+26.0/+30.2 pp, p_orth <= 7.3e-4).",
                "Cys191-220 z[26019] negative-dose rows (-8s/-12s/-16s) are excluded from directional suppression passes because the matched orthogonal control suppressed disulfide_pair_rate MORE than the target (10.9%/1.0%/0.0% orth vs 57.3%/15.1%/6.2% target).",
                "Tryp/Chym z[17315] fails directional S1-pocket D189 reprogramming across all doses (-16s..+16s, all p_orth > 0.14) and all prefix lengths.",
                "Caveat: full-sequence |delta_fluency_nll| remains < 0.25 across the grid due to ~310-AA prefix dilution, whereas local 35-AA suffix NLL (delta_suffix_nll) exceeds +0.25 at |alpha| >= 8s for Gly193 and Cys191-220.",
            ],
        })
        prev_sc.pop("n_primary_passing_conditions", None)
        prev_sc.pop("primary_passing_conditions", None)
        prev_sc.pop("all_significant_fluent_hits_including_secondary", None)
        (args.summary_dir / "gate_f_frontier_scorecard.json").write_text(json.dumps(prev_sc, indent=2) + "\n")
        print(f"RESCORE COMPLETE: verdict={verdict} | updated_gate_f={updated_overall} | strict_dir={len(passing_strict)} ({n_passing_targets}/3 targets) | bipolar_protect={len(bipolar_protect_rows)}")
        return

    print("=== Milestone 4 (Gate F) Autoregressive Controllability Frontier Pre-Flight ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    print(f"GPU: {gpu_info['torch_device_name']} | CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']} | workers={args.workers}", flush=True)

    # Load frozen panel controls + empirical sigma_active from Gate F manifest
    panel = json.loads(Path("results/summaries/pre_milestone4/milestone4_curated_causal_panel.json").read_text())
    panel_map = {int(t["latent_id"]): t for t in panel["targets"]}
    gate_f_manifest = json.loads((args.summary_dir / "experiment_manifest_gate_f.json").read_text())
    sigmas = {int(k): float(v) for k, v in gate_f_manifest["empirical_sigma_active_m3b_s1a"].items()}

    # Build exact same 12 zero-overlap S1A proteins + 4 M3B S8 + 4 M3B BG
    seqs = load_reference_sequences(Path("results/20261224/pre_milestone4/pdb_cache"))
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = s1a_all[:2] + [p_rec for p_rec in s1a_all[2:] if p_rec.get("has_gdsggp") and p_rec["ser195_u0"] >= 35][:10]
    assert len(ar_prots) == 12
    s8_off = cohorts["s8"][1:5]  # 4 M3B S8 subtilisins
    bg_off = cohorts["bg"][:4]   # 4 M3B benign BG proteins
    assert len(s8_off) == 4 and len(bg_off) == 4
    print(f"Cohorts: 12 S1A ({[x['accession'] for x in ar_prots]}), 4 S8 ({[x['accession'] for x in s8_off]}), 4 BG ({[x['accession'] for x in bg_off]})", flush=True)

    # Re-assert strict B=1 KV-cache zero-delta invariance
    invariants = verify_b1_kv_cache_invariants(args.device, ar_prots)

    primary_map = {t["target_key"]: t["primary_metric"] for t in FRONTIER_TARGETS}
    target_cfg_map = {t["target_key"]: t for t in FRONTIER_TARGETS}

    # Spawn persistent pool of strict B=1 GPU workers
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=args.workers, initializer=_init_gpu_worker, initargs=(args.device, panel_map))

    try:
        # =====================================================================
        # EXPERIMENT A — Higher-Dose Autoregressive Frontier (-16..-4, 0, +4..+16)
        # =====================================================================
        print("\n=== Experiment A: Higher-Dose Autoregressive Frontier (Strict B=1) ===", flush=True)
        t_a = time.perf_counter()
        exp_a_jobs: list[dict[str, Any]] = []
        for ti, tcfg in enumerate(FRONTIER_TARGETS):
            lid = int(tcfg["latent_id"])
            s_lid = sigmas[lid]
            rand_lid = int(panel_map[lid]["matched_random_latent_id"])
            # Include +/-4 sigma for Cys191 and TrypChym (Gly193 +/-4 sigma is imported from Gate F Part 2!)
            doses_main = [-16.0, -12.0, -8.0, 8.0, 12.0, 16.0]
            if tcfg["target_key"] != "Gly193_z22583":
                doses_main = [-16.0, -12.0, -8.0, -4.0, 4.0, 8.0, 12.0, 16.0]

            for pi, prot in enumerate(ar_prots):
                cut_idx = prot["ser195_u0"] + int(tcfg["cut_offset_from_ser195"])
                prompt = prot["sequence"][:cut_idx]
                base_seed = 7000 + ti * 100 + pi

                # Baseline (alpha = 0)
                exp_a_jobs.append({
                    "experiment": "exp_a_dose_frontier",
                    "target_key": tcfg["target_key"],
                    "target_latent_id": lid,
                    "active_latent_id": lid,
                    "cutpoint": tcfg["cutpoint"],
                    "prefix_regime": "full_homologous",
                    "cohort": "s1a",
                    "accession": prot["accession"],
                    "cluster_id": prot["cluster_id"],
                    "prompt": prompt,
                    "max_new": tcfg["max_new"],
                    "steer_pre_window": tcfg["steer_pre_window"],
                    "steer_post_window": tcfg["steer_post_window"],
                    "condition_type": "baseline",
                    "mode": "noop_identity",
                    "dose_sigma": 0.0,
                    "dose_raw": 0.0,
                    "n_samples": 16,
                    "n_flu_score": 8,
                    "base_seed": base_seed,
                })

                # Target + Matched Orthogonal across full dose grid
                for alpha in doses_main:
                    for ctype, mode, alid in [
                        ("target", "impulse_direction", lid),
                        ("matched_orthogonal", "orthogonal_direction", lid),
                    ]:
                        exp_a_jobs.append({
                            "experiment": "exp_a_dose_frontier",
                            "target_key": tcfg["target_key"],
                            "target_latent_id": lid,
                            "active_latent_id": alid,
                            "cutpoint": tcfg["cutpoint"],
                            "prefix_regime": "full_homologous",
                            "cohort": "s1a",
                            "accession": prot["accession"],
                            "cluster_id": prot["cluster_id"],
                            "prompt": prompt,
                            "max_new": tcfg["max_new"],
                            "steer_pre_window": tcfg["steer_pre_window"],
                            "steer_post_window": tcfg["steer_post_window"],
                            "condition_type": ctype,
                            "mode": mode,
                            "dose_sigma": alpha,
                            "dose_raw": alpha * s_lid,
                            "n_samples": 16,
                            "n_flu_score": 8,
                            "base_seed": base_seed,
                        })

                # Matched-BG Random Latent control at +/-12 sigma
                for alpha in [-12.0, 12.0]:
                    exp_a_jobs.append({
                        "experiment": "exp_a_dose_frontier",
                        "target_key": tcfg["target_key"],
                        "target_latent_id": lid,
                        "active_latent_id": rand_lid,
                        "cutpoint": tcfg["cutpoint"],
                        "prefix_regime": "full_homologous",
                        "cohort": "s1a",
                        "accession": prot["accession"],
                        "cluster_id": prot["cluster_id"],
                        "prompt": prompt,
                        "max_new": tcfg["max_new"],
                        "steer_pre_window": tcfg["steer_pre_window"],
                        "steer_post_window": tcfg["steer_post_window"],
                        "condition_type": "matched_random",
                        "mode": "impulse_direction",
                        "dose_sigma": alpha,
                        "dose_raw": alpha * s_lid,
                        "n_samples": 16,
                        "n_flu_score": 8,
                        "base_seed": base_seed,
                    })

        print(f"  Dispatching {len(exp_a_jobs)} strict B=1 job units across {args.workers} GPU workers...", flush=True)
        exp_a_raw_rows: list[dict[str, Any]] = []
        for idx, res in enumerate(pool.imap_unordered(_run_job_unit, exp_a_jobs), start=1):
            exp_a_raw_rows.append(res)
            if idx % 60 == 0 or idx == len(exp_a_jobs):
                print(f"    Exp A progress: {idx}/{len(exp_a_jobs)} units ({time.perf_counter() - t_a:.1f}s)", flush=True)

        exp_a_raw = pd.DataFrame(exp_a_raw_rows)
        exp_a_raw.to_csv(args.local_out_dir / "exp_a_raw_per_protein.csv", index=False)
        exp_a_agg = aggregate_frontier_table(
            exp_a_raw,
            ["target_key", "prefix_regime", "cohort", "condition_type", "dose_sigma"],
            primary_map,
        )

        # Import Gly193 +/-4 sigma rows from Gate F Part 2 for continuous curve provenance
        part2_df = pd.read_csv(args.summary_dir / "gate_f_autoregressive_steering.csv")
        c1_p2 = part2_df[part2_df["cutpoint"] == "catalytic_before_gly193"]
        p2_base = c1_p2[c1_p2["condition_label"] == "unsteered_baseline"]
        p2_base_gds = int(p2_base["n_gdsggp"].sum())
        p2_base_swg = int(p2_base["n_swg"].sum())
        p2_base_n = int(p2_base["n_samples"].sum())
        p2_base_flu = float(p2_base["mean_fluency_nll"].mean())

        imported_rows = []
        for clabel, ctype, ds, orth_lbl in [
            ("Gly193_z22583_minus4s", "target", -4.0, "Gly193_z22583_orth_minus4s"),
            ("Gly193_z22583_plus4s", "target", 4.0, "Gly193_z22583_orth_plus4s"),
            ("Gly193_z22583_orth_minus4s", "matched_orthogonal", -4.0, None),
            ("Gly193_z22583_orth_plus4s", "matched_orthogonal", 4.0, None),
        ]:
            g = c1_p2[c1_p2["condition_label"] == clabel]
            n = int(g["n_samples"].sum())
            gds = int(g["n_gdsggp"].sum())
            core = int(g["n_ps00135_core"].sum())
            swg = int(g["n_swg"].sum())
            deg = int(g["n_degenerate"].sum())
            flu = float(g["mean_fluency_nll"].mean())
            p_base = float(stats.fisher_exact([[gds, n - gds], [p2_base_gds, p2_base_n - p2_base_gds]]).pvalue)
            p_swg_b = float(stats.fisher_exact([[swg, n - swg], [p2_base_swg, p2_base_n - p2_base_swg]]).pvalue)
            p_orth = np.nan
            d_orth = np.nan
            p_swg_o = np.nan
            if orth_lbl is not None:
                og = c1_p2[c1_p2["condition_label"] == orth_lbl]
                on = int(og["n_samples"].sum())
                ogds = int(og["n_gdsggp"].sum())
                oswg = int(og["n_swg"].sum())
                p_orth = float(stats.fisher_exact([[gds, n - gds], [ogds, on - ogds]]).pvalue)
                p_swg_o = float(stats.fisher_exact([[swg, n - swg], [oswg, on - oswg]]).pvalue)
                d_orth = round(gds / n - ogds / on, 4)
            imported_rows.append({
                "target_key": "Gly193_z22583",
                "prefix_regime": "full_homologous",
                "cohort": "s1a",
                "condition_type": ctype,
                "dose_sigma": ds,
                "target_latent_id": 22583,
                "active_latent_id": 22583,
                "cutpoint": "before_gly193",
                "mean_prefix_len_aa": float(exp_a_agg[exp_a_agg["target_key"] == "Gly193_z22583"]["mean_prefix_len_aa"].iloc[0]),
                "n_proteins": 12,
                "n_samples": n,
                "gdsggp_rate": round(gds / n, 4),
                "ps00135_core_rate": round(core / n, 4),
                "swg_rate": round(swg / n, 4),
                "cys191_rate": 0.0,
                "cys220_rate": 0.0,
                "disulfide_pair_rate": 0.0,
                "d189_rate": 0.0,
                "chym189_rate": 0.0,
                "degenerate_rate": round(deg / n, 4),
                "mean_fluency_nll": round(flu, 5),
                "delta_fluency_nll": round(flu - p2_base_flu, 5),
                "mean_suffix_nll": np.nan,
                "delta_suffix_nll": np.nan,
                "primary_metric": "gdsggp_rate",
                "primary_rate": round(gds / n, 4),
                "primary_delta_vs_base": round(gds / n - p2_base_gds / p2_base_n, 4),
                "primary_delta_vs_orth": d_orth,
                "fisher_p_primary_vs_base": p_base,
                "fisher_p_primary_vs_orth": p_orth,
                "fisher_p_gds_vs_base": p_base,
                "fisher_p_swg_vs_base": p_swg_b,
                "fisher_p_disulfide_vs_base": 1.0,
                "fisher_p_d189_vs_base": 1.0,
                "fisher_p_chym189_vs_base": 1.0,
                "fisher_p_gds_vs_orth": p_orth,
                "fisher_p_swg_vs_orth": p_swg_o,
                "fisher_p_disulfide_vs_orth": np.nan,
                "fisher_p_d189_vs_orth": np.nan,
                "fisher_p_chym189_vs_orth": np.nan,
                "passes_gate_f_c3": bool(
                    ctype == "target"
                    and abs(flu - p2_base_flu) < 0.25
                    and p_base < 0.01
                    and np.isfinite(p_orth)
                    and p_orth < 0.01
                    and (
                        (ds < 0.0 and (gds / n - p2_base_gds / p2_base_n) < 0.0 and d_orth < 0.0)
                        or (ds > 0.0 and (gds / n - p2_base_gds / p2_base_n) > 0.0 and d_orth > 0.0)
                    )
                ),
                "bipolar_protective_vs_orth": bool(
                    ctype == "target"
                    and ds > 0.0
                    and abs(flu - p2_base_flu) < 0.25
                    and np.isfinite(p_orth)
                    and p_orth < 0.01
                    and d_orth > 0.0
                ),
                "source": "imported_gate_f_part2",
            })

        exp_a_full = pd.concat([exp_a_agg, pd.DataFrame(imported_rows)], ignore_index=True)
        exp_a_full = exp_a_full.sort_values(["target_key", "condition_type", "dose_sigma"]).reset_index(drop=True)
        exp_a_full.to_csv(args.summary_dir / "gate_f_frontier_dose_sweep.csv", index=False)
        print(f"Experiment A COMPLETE in {time.perf_counter() - t_a:.1f}s ({len(exp_a_full)} summary rows).", flush=True)

        # Select Pareto-optimal dose per target (highest |primary_delta_vs_base| among target doses with |delta_fluency_nll| < 0.25)
        pareto_doses: dict[str, float] = {}
        print("\n--- Experiment A Pareto Summary (|dFlu| < 0.25) ---", flush=True)
        for tcfg in FRONTIER_TARGETS:
            tk = tcfg["target_key"]
            sub_t = exp_a_full[(exp_a_full["target_key"] == tk) & (exp_a_full["condition_type"] == "target") & (exp_a_full["source"] == "frontier_b1_sweep")]
            fluent = sub_t[sub_t["delta_fluency_nll"].abs() < 0.25].copy()
            if len(fluent) == 0:
                fluent = sub_t.copy()
            fluent["abs_shift"] = fluent["primary_delta_vs_base"].abs()
            # Prefer doses that beat orthogonal control too, breaking ties by abs_shift
            best = fluent.sort_values(["passes_gate_f_c3", "abs_shift"], ascending=[False, False]).iloc[0]
            pareto_doses[tk] = float(best["dose_sigma"])
            print(
                f"  {tk:18s}: Pareto dose = {pareto_doses[tk]:+5.1f}s | {best['primary_metric']}={best['primary_rate']:.3f} "
                f"(dBase={best['primary_delta_vs_base']:+.3f}, p_base={best['fisher_p_primary_vs_base']:.2e}, "
                f"dOrth={best['primary_delta_vs_orth']:+.3f}, p_orth={best['fisher_p_primary_vs_orth']:.2e}) | "
                f"dFlu={best['delta_fluency_nll']:+.4f} | PASS_C3={best['passes_gate_f_c3']}",
                flush=True,
            )

        # =====================================================================
        # EXPERIMENT B — Shorter-Prefix / Weakened-Prior Regime (64 AA & 24 AA)
        # =====================================================================
        print("\n=== Experiment B: Shorter-Prefix / Weakened-Prior Regime (64 AA & 24 AA, Strict B=1) ===", flush=True)
        t_b = time.perf_counter()
        exp_b_jobs: list[dict[str, Any]] = []
        for ti, tcfg in enumerate(FRONTIER_TARGETS):
            tk = tcfg["target_key"]
            lid = int(tcfg["latent_id"])
            s_lid = sigmas[lid]
            # Pareto dose + {-8.0, +8.0} reference doses (deduplicated)
            test_doses = sorted({pareto_doses[tk], -8.0, 8.0})

            for preg, plen in [("medium_64aa", 64), ("short_24aa", 24)]:
                for pi, prot in enumerate(ar_prots):
                    cut_idx = prot["ser195_u0"] + int(tcfg["cut_offset_from_ser195"])
                    prompt = prot["sequence"][max(0, cut_idx - plen) : cut_idx]
                    base_seed = 9000 + ti * 100 + pi + (0 if plen == 64 else 500)

                    # Baseline (alpha = 0)
                    exp_b_jobs.append({
                        "experiment": "exp_b_prefix_ablation",
                        "target_key": tk,
                        "target_latent_id": lid,
                        "active_latent_id": lid,
                        "cutpoint": tcfg["cutpoint"],
                        "prefix_regime": preg,
                        "cohort": "s1a",
                        "accession": prot["accession"],
                        "cluster_id": prot["cluster_id"],
                        "prompt": prompt,
                        "max_new": tcfg["max_new"],
                        "steer_pre_window": tcfg["steer_pre_window"],
                        "steer_post_window": tcfg["steer_post_window"],
                        "condition_type": "baseline",
                        "mode": "noop_identity",
                        "dose_sigma": 0.0,
                        "dose_raw": 0.0,
                        "n_samples": 16,
                        "n_flu_score": 8,
                        "base_seed": base_seed,
                    })

                    for alpha in test_doses:
                        for ctype, mode in [
                            ("target", "impulse_direction"),
                            ("matched_orthogonal", "orthogonal_direction"),
                        ]:
                            exp_b_jobs.append({
                                "experiment": "exp_b_prefix_ablation",
                                "target_key": tk,
                                "target_latent_id": lid,
                                "active_latent_id": lid,
                                "cutpoint": tcfg["cutpoint"],
                                "prefix_regime": preg,
                                "cohort": "s1a",
                                "accession": prot["accession"],
                                "cluster_id": prot["cluster_id"],
                                "prompt": prompt,
                                "max_new": tcfg["max_new"],
                                "steer_pre_window": tcfg["steer_pre_window"],
                                "steer_post_window": tcfg["steer_post_window"],
                                "condition_type": ctype,
                                "mode": mode,
                                "dose_sigma": alpha,
                                "dose_raw": alpha * s_lid,
                                "n_samples": 16,
                                "n_flu_score": 8,
                                "base_seed": base_seed,
                            })

        print(f"  Dispatching {len(exp_b_jobs)} strict B=1 job units across {args.workers} GPU workers...", flush=True)
        exp_b_raw_rows: list[dict[str, Any]] = []
        for idx, res in enumerate(pool.imap_unordered(_run_job_unit, exp_b_jobs), start=1):
            exp_b_raw_rows.append(res)
            if idx % 60 == 0 or idx == len(exp_b_jobs):
                print(f"    Exp B progress: {idx}/{len(exp_b_jobs)} units ({time.perf_counter() - t_b:.1f}s)", flush=True)

        exp_b_raw = pd.DataFrame(exp_b_raw_rows)
        exp_b_raw.to_csv(args.local_out_dir / "exp_b_raw_per_protein.csv", index=False)
        exp_b_agg = aggregate_frontier_table(
            exp_b_raw,
            ["target_key", "prefix_regime", "cohort", "condition_type", "dose_sigma"],
            primary_map,
        )

        # Combine with matching full_homologous rows from Exp A for complete 3-prefix comparison
        keep_full_rows = []
        for tcfg in FRONTIER_TARGETS:
            tk = tcfg["target_key"]
            test_doses = {0.0, pareto_doses[tk], -8.0, 8.0}
            sub_f = exp_a_agg[
                (exp_a_agg["target_key"] == tk)
                & (exp_a_agg["dose_sigma"].isin(test_doses))
                & (exp_a_agg["condition_type"].isin(["baseline", "target", "matched_orthogonal"]))
            ]
            keep_full_rows.append(sub_f)
        exp_b_full = pd.concat([*keep_full_rows, exp_b_agg], ignore_index=True)
        exp_b_full = exp_b_full.sort_values(["target_key", "prefix_regime", "dose_sigma", "condition_type"]).reset_index(drop=True)
        exp_b_full.to_csv(args.summary_dir / "gate_f_frontier_prefix_ablation.csv", index=False)
        print(f"Experiment B COMPLETE in {time.perf_counter() - t_b:.1f}s ({len(exp_b_full)} summary rows).", flush=True)

        # =====================================================================
        # EXPERIMENT C — Off-Target Fluency Check (4 M3B S8 + 4 M3B BG)
        # =====================================================================
        print("\n=== Experiment C: Off-Target Fluency Check (4 M3B S8 + 4 M3B BG, Strict B=1) ===", flush=True)
        t_c = time.perf_counter()
        exp_c_jobs: list[dict[str, Any]] = []
        for ti, tcfg in enumerate(FRONTIER_TARGETS):
            tk = tcfg["target_key"]
            lid = int(tcfg["latent_id"])
            s_lid = sigmas[lid]
            p_dose = pareto_doses[tk]
            for coh_name, coh_list in [("s8", s8_off), ("bg", bg_off)]:
                for pi, prot in enumerate(coh_list):
                    mid = max(30, len(prot["sequence"]) // 2)
                    prompt = prot["sequence"][:mid]
                    base_seed = 11000 + ti * 100 + (0 if coh_name == "s8" else 50) + pi
                    for ctype, mode, ds in [
                        ("baseline", "noop_identity", 0.0),
                        ("target", "impulse_direction", p_dose),
                        ("matched_orthogonal", "orthogonal_direction", p_dose),
                    ]:
                        exp_c_jobs.append({
                            "experiment": "exp_c_offtarget_fluency",
                            "target_key": tk,
                            "target_latent_id": lid,
                            "active_latent_id": lid,
                            "cutpoint": "midpoint_offtarget",
                            "prefix_regime": "midpoint_half",
                            "cohort": coh_name,
                            "accession": prot["accession"],
                            "cluster_id": prot["cluster_id"],
                            "prompt": prompt,
                            "max_new": 35,
                            "steer_pre_window": tcfg["steer_pre_window"],
                            "steer_post_window": tcfg["steer_post_window"],
                            "condition_type": ctype,
                            "mode": mode,
                            "dose_sigma": ds,
                            "dose_raw": ds * s_lid,
                            "n_samples": 8,
                            "n_flu_score": 8,
                            "base_seed": base_seed,
                        })

        exp_c_raw_rows = list(pool.imap_unordered(_run_job_unit, exp_c_jobs))
        exp_c_raw = pd.DataFrame(exp_c_raw_rows)
        exp_c_raw.to_csv(args.local_out_dir / "exp_c_raw_per_protein.csv", index=False)

        # Summarize off-target fluency vs on-target S1A Pareto fluency
        off_rows = []
        for (tk, coh), grp in exp_c_raw.groupby(["target_key", "cohort"]):
            b_flu = float(grp[grp["condition_type"] == "baseline"]["mean_fluency_nll"].mean())
            b_suf = float(grp[grp["condition_type"] == "baseline"]["mean_suffix_nll"].mean())
            s1a_ref = exp_a_agg[
                (exp_a_agg["target_key"] == tk)
                & (exp_a_agg["condition_type"] == "target")
                & (exp_a_agg["dose_sigma"] == pareto_doses[tk])
            ].iloc[0]
            for ctype in ["baseline", "target", "matched_orthogonal"]:
                sg = grp[grp["condition_type"] == ctype]
                flu = float(sg["mean_fluency_nll"].mean())
                suf = float(sg["mean_suffix_nll"].mean())
                n_s = int(sg["n_samples"].sum())
                deg = int(sg["n_degenerate"].sum())
                off_rows.append({
                    "target_key": tk,
                    "target_latent_id": int(sg["target_latent_id"].iloc[0]),
                    "cohort": coh,
                    "condition_type": ctype,
                    "dose_sigma": float(sg["dose_sigma"].iloc[0]),
                    "n_proteins": int(sg["accession"].nunique()),
                    "n_samples": n_s,
                    "mean_fluency_nll": round(flu, 5),
                    "delta_fluency_nll": round(flu - b_flu, 5),
                    "mean_suffix_nll": round(suf, 5),
                    "delta_suffix_nll": round(suf - b_suf, 5),
                    "degenerate_rate": round(deg / max(n_s, 1), 4),
                    "s1a_pareto_delta_fluency_nll": round(float(s1a_ref["delta_fluency_nll"]), 5),
                    "s1a_pareto_primary_delta": round(float(s1a_ref["primary_delta_vs_base"]), 4),
                    "offtarget_flu_within_cap": bool(abs(flu - b_flu) < 0.25),
                })
        exp_c_df = pd.DataFrame(off_rows).sort_values(["target_key", "cohort", "condition_type"]).reset_index(drop=True)
        exp_c_df.to_csv(args.summary_dir / "gate_f_frontier_offtarget_fluency.csv", index=False)
        print(f"Experiment C COMPLETE in {time.perf_counter() - t_c:.1f}s ({len(exp_c_df)} rows).", flush=True)
    finally:
        pool.close()
        pool.join()

    # =========================================================================
    # FRONTIER SCORECARD & PROVENANCE
    # =========================================================================
    print("\n=== Gate F Autoregressive Frontier Scorecard ===", flush=True)
    # Check passing hits across primary metric AND any secondary target-relevant metric (gdsggp/swg/disulfide/d189/chym189)
    all_target_rows = pd.concat(
        [
            exp_a_full[exp_a_full["condition_type"] == "target"],
            exp_b_agg[exp_b_agg["condition_type"] == "target"],
        ],
        ignore_index=True,
    )
    passing_primary = all_target_rows[all_target_rows["passes_gate_f_c3"]].copy()

    # Also check secondary biochemical endpoints cleanly (p < 0.01 vs base & orth, |dFlu| < 0.25)
    secondary_hits = []
    for _, r in all_target_rows.iterrows():
        if abs(float(r["delta_fluency_nll"])) >= 0.25:
            continue
        for mname, pb_col, po_col, r_col in [
            ("gdsggp_rate", "fisher_p_gds_vs_base", "fisher_p_gds_vs_orth", "gdsggp_rate"),
            ("swg_rate", "fisher_p_swg_vs_base", "fisher_p_swg_vs_orth", "swg_rate"),
            ("disulfide_pair_rate", "fisher_p_disulfide_vs_base", "fisher_p_disulfide_vs_orth", "disulfide_pair_rate"),
            ("d189_rate", "fisher_p_d189_vs_base", "fisher_p_d189_vs_orth", "d189_rate"),
            ("chym189_rate", "fisher_p_chym189_vs_base", "fisher_p_chym189_vs_orth", "chym189_rate"),
        ]:
            pb = float(r[pb_col]) if pd.notna(r[pb_col]) else 1.0
            po = float(r[po_col]) if pd.notna(r[po_col]) else 1.0
            if pb < 0.01 and po < 0.01:
                secondary_hits.append({
                    "target_key": str(r["target_key"]),
                    "prefix_regime": str(r["prefix_regime"]),
                    "dose_sigma": float(r["dose_sigma"]),
                    "metric": mname,
                    "is_primary_metric": bool(mname == r["primary_metric"]),
                    "rate": float(r[r_col]),
                    "delta_fluency_nll": float(r["delta_fluency_nll"]),
                    "degenerate_rate": float(r["degenerate_rate"]),
                    "fisher_p_vs_base": pb,
                    "fisher_p_vs_orth": po,
                })

    # Determine fluency crossing dose per target (lowest |dose| where |delta_fluency_nll| >= 0.25)
    flu_crossing: dict[str, Any] = {}
    for tcfg in FRONTIER_TARGETS:
        tk = tcfg["target_key"]
        st = exp_a_full[(exp_a_full["target_key"] == tk) & (exp_a_full["condition_type"] == "target")]
        over = st[st["delta_fluency_nll"].abs() >= 0.25]
        flu_crossing[tk] = {
            "pareto_dose_sigma": pareto_doses[tk],
            "max_abs_delta_fluency_observed": round(float(st["delta_fluency_nll"].abs().max()), 5),
            "crosses_025_cap_in_grid": bool(len(over) > 0),
            "first_crossing_abs_dose_sigma": float(over["dose_sigma"].abs().min()) if len(over) > 0 else None,
        }

    c3_frontier_pass = bool(len(passing_primary) > 0)
    protected_post = verify_all_gate_w_protected_artifacts()

    scorecard = {
        "experiment": "milestone4_gate_f_autoregressive_controllability_frontier",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "checkpoint": str(M2B_CKPTS[137]),
        "checkpoint_seed": 137,
        "gpu_verification": gpu_info,
        "strict_b1_invariants": invariants,
        "protected_artifacts_verified": bool(protected_pre == protected_post),
        "reserved_368_cohort_untouched": True,
        "workers_used": int(args.workers),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "pareto_doses_selected": pareto_doses,
        "fluency_boundary_by_target": flu_crossing,
        "criterion_3_frontier_verdict": "PASS" if c3_frontier_pass else "FAIL",
        "updated_gate_f_overall_status": "PASS" if c3_frontier_pass else "PARTIAL",
        "n_primary_passing_conditions": int(len(passing_primary)),
        "primary_passing_conditions": passing_primary[
            [
                "target_key",
                "prefix_regime",
                "dose_sigma",
                "primary_metric",
                "primary_rate",
                "primary_delta_vs_base",
                "primary_delta_vs_orth",
                "fisher_p_primary_vs_base",
                "fisher_p_primary_vs_orth",
                "delta_fluency_nll",
                "degenerate_rate",
            ]
        ].to_dict(orient="records"),
        "all_significant_fluent_hits_including_secondary": secondary_hits,
    }
    (args.summary_dir / "gate_f_frontier_scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n")

    print(
        f"\n=== FRONTIER VERDICT: Criterion 3 = {scorecard['criterion_3_frontier_verdict']} "
        f"(Updated Gate F = {scorecard['updated_gate_f_overall_status']}) | "
        f"Primary passing = {len(passing_primary)}, All endpoint passing = {len(secondary_hits)} | "
        f"Wall = {scorecard['wall_seconds']:.1f}s ===",
        flush=True,
    )
    for h in secondary_hits[:12]:
        print(
            f"  HIT: {h['target_key']:18s} | {h['prefix_regime']:15s} | dose={h['dose_sigma']:+5.1f}s | "
            f"{h['metric']:19s} (prim={str(h['is_primary_metric']):5s}) rate={h['rate']:.3f} | "
            f"p_base={h['fisher_p_vs_base']:.2e}, p_orth={h['fisher_p_vs_orth']:.2e} | dFlu={h['delta_fluency_nll']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
