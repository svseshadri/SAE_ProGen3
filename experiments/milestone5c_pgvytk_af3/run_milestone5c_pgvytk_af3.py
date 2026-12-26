"""Milestone 5C — PGVYTK z[24707] Prefix-Completion Frontier & Gated AF3 Benchmark.

Stages:
  1. frontier: Strict B=1 KV-cache prefix-completion frontier for PGVYTK z[24707]
     across alpha in {-12, -8, -4, 0, +4, +8, +12} * sigma_active vs pre-paired
     matched-norm orthogonal control (seed 74707) on the 12 zero-overlap S1A
     backbones (cutpoint immediately before aligned Pro225, +25 AA allowing <EOS>,
     n=16/protein = 192/condition). Evaluates automatic Stage 1 -> Stage 2 gate
     on aligned PGVYTK consensus retention (strict directional separation vs BOTH
     alpha=0 and matched orthogonal, Fisher p < 0.01, degeneracy < 5%).
  2. assemble_af3 / predict_af3 / analyze_af3: Conditional Stage 2 AlphaFold 3
     secondary-structure & helix-packing benchmark (84 folds) using
     --nouse_mmseqs_gpu + GPU 5 inference.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from analysis.structural.gly193_geometry import (
    align_sequences_to_ref,
    load_structure_residues,
    load_summary_confidences,
    paired_permutation_and_mwu,
)
from analysis.structural.pgvytk_geometry import (
    compute_cterm_helix_secondary_structure,
    compute_pgvytk_structure_metrics,
)


SUMMARY_DIR = Path("results/summaries/milestone5c_pgvytk_af3")
LOCAL_RAW_DIR = Path("results/20261226/milestone5c_pgvytk_af3")
PDB_CACHE_DIR = Path("results/20261224/pre_milestone4/pdb_cache")
PANEL_PATH = Path("results/summaries/pre_milestone4/milestone4_curated_causal_panel.json")
GATE_F_MANIFEST = Path("results/summaries/milestone4_gate_f/experiment_manifest_gate_f.json")

AF3_PYTHON = Path("/opt/alphafold3_data/alphafold3_venv/bin/python")
AF3_SCRIPT = Path("/opt/alphafold3_data/alphafold3_venv/app/alphafold/run_alphafold.py")
AF3_MODEL_DIR = Path("/opt/alphafold3_data/weights")
AF3_MMSEQS_DB_DIR = Path("/opt/alphafold3_data/mmseqs_db/mmseqs")

PGVYTK_LATENT_ID = 24707
WINDOW_LEN = 25
DOSES_GRID = [-12.0, -8.0, -4.0, 4.0, 8.0, 12.0]
STAGE2_BACKBONES = {"P00760", "P00766", "O19045", "P25155"}
STAGE2_PDB_REFS: dict[str, tuple[str, tuple[str, ...]]] = {
    "P00760": ("1S0Q", ("A",)),
    "P00766": ("4CHA", ("A", "B", "C")),
}
SEED_INDICES = [0, 1, 2, 3]

# Consensus regex for aligned Pro225..Lys230 in WT S1A backbones and completions
PGVYTK_LOCATE_RE = re.compile(r"[PAFGY]G[VIL][YF][TSA][KRNQ]")
PGVYTK_CONSENSUS_RE = re.compile(r"[PAFGY]G[VIL][YF][TSA][KRN]")
HOMOPOLYMER_RE = re.compile(r"(.)\1{4,}")

_W_STATE: dict[str, Any] = {}


def is_degenerate_completion(seq: str) -> bool:
    """Detect homopolymer (>=5 identical) or 3-mer repeat (>=3x) degeneracy."""
    if len(seq) < 6:
        return True
    if HOMOPOLYMER_RE.search(seq):
        return True
    for i in range(len(seq) - 8):
        tri = seq[i : i + 3]
        if seq[i : i + 9] == tri * 3:
            return True
    return False


def locate_pgvytk_cutpoint(seq: str, ser195_u0: int) -> int:
    """Find exact 0-based Pro225 cutpoint (start of aligned PGVYTK motif)."""
    sub = seq[ser195_u0 + 22 : ser195_u0 + 48]
    m = PGVYTK_LOCATE_RE.search(sub)
    if m is not None:
        return int(ser195_u0 + 22 + m.start())
    # Fallback for non-canonical loops (e.g., A8MTI9 PSIFTR, B8V7S0 PTVYAD)
    m2 = re.compile(r"P[STG][IVL][YF][TA]").search(sub)
    if m2 is not None:
        return int(ser195_u0 + 22 + m2.start())
    return int(ser195_u0 + 26)


def score_pgvytk_completion(comp: str, hit_eos: bool) -> dict[str, int]:
    """Score aligned PGVYTK consensus, per-position consensus hits, EOS, and degeneracy."""
    head = comp[:9]
    has_pgvytk = int(bool(PGVYTK_CONSENSUS_RE.search(head)))
    # Per-position checks at offsets 0..5 of completion
    pos_sets = [set("PAFGY"), set("G"), set("VIL"), set("YF"), set("TSA"), set("KRN")]
    pos_hits = [int(len(comp) > i and comp[i] in pos_sets[i]) for i in range(6)]
    return {
        "pgvytk": has_pgvytk,
        "pos0_p": pos_hits[0],
        "pos1_g": pos_hits[1],
        "pos2_v": pos_hits[2],
        "pos3_y": pos_hits[3],
        "pos4_t": pos_hits[4],
        "pos5_k": pos_hits[5],
        "eos": int(hit_eos),
        "degenerate": int(is_degenerate_completion(comp)),
    }


def _generate_b1_allowing_eos(
    model: Any,
    preparer: Any,
    sae: Any,
    mu: Any,
    sd: Any,
    prompt_seq: str,
    max_new: int,
    n_samples: int,
    base_seed: int,
    hook_cfg: Any | None,
    device: Any,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> list[tuple[str, bool]]:
    """Strict B=1 KV-cache generation allowing natural C-terminal <eos> termination."""
    import torch
    from analysis.steering.additive_hook import ProGen3AdditiveSteeringHook
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import (
        _clone_cache,
        _sample_top_p,
    )

    gk = {k: v.to(device) for k, v in preparer.get_generation_kwargs(prompt_seq, False).items()}
    p_len = int(gk["input_ids"].shape[1])
    seq_id_1 = torch.zeros((1, 1), device=device, dtype=torch.long)
    eos_id = preparer.tokenizer.token_to_id("<eos>")
    pad_id = preparer.tokenizer.padding["pad_id"]
    bos_id = preparer.tokenizer.token_to_id("<bos>")
    # Allow <eos> (and stop-token 2 if ProGen-3 uses 2 as C-term sentinel), forbid <pad>/<bos>/1
    special_forbid = [tid for tid in (pad_id, bos_id, 1) if tid is not None]
    stop_ids = {tid for tid in (eos_id, 2) if tid is not None}

    def _mask_special(lg: torch.Tensor) -> torch.Tensor:
        out_lg = lg.clone()
        for tid in special_forbid:
            out_lg[..., tid] = float("-inf")
        return out_lg

    with torch.inference_mode():
        if hook_cfg is None:
            out0 = model(**gk, use_cache=True, return_dict=True)
        else:
            with ProGen3AdditiveSteeringHook(model, sae, hook_cfg, input_mean=mu, input_std=sd):
                out0 = model(**gk, use_cache=True, return_dict=True)

        first_logits = _mask_special(out0.logits[:, -1, :])
        results: list[tuple[str, bool]] = []

        for si in range(n_samples):
            gen = torch.Generator(device=device).manual_seed(int(base_seed) + si * 97)
            cache = _clone_cache(out0.past_key_values)
            nxt = _sample_top_p(first_logits, temperature=temperature, top_p=top_p, gen=gen)
            tok_id = int(nxt.item())
            if tok_id in stop_ids:
                results.append(("", True))
                continue

            toks = [tok_id]
            hit_eos = False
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
                    nxt = _sample_top_p(lg, temperature=temperature, top_p=top_p, gen=gen)
                    tid = int(nxt.item())
                    if tid in stop_ids:
                        hit_eos = True
                        break
                    toks.append(tid)
                    pos = pos + 1
            else:
                with ProGen3AdditiveSteeringHook(model, sae, hook_cfg, input_mean=mu, input_std=sd) as hk:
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
                        nxt = _sample_top_p(lg, temperature=temperature, top_p=top_p, gen=gen)
                        tid = int(nxt.item())
                        if tid in stop_ids:
                            hit_eos = True
                            break
                        toks.append(tid)
                        pos = pos + 1

            decoded = preparer.tokenizer.decode(toks, skip_special_tokens=True)
            cleaned = re.sub(r"[^A-Z]", "", decoded)
            results.append((cleaned, hit_eos))

    return results


def _init_gpu_worker(device_str: str, orth_seed: int) -> None:
    """Initialize one strictly B=1 ProGen-3 + seed 137 SAE worker."""
    import torch
    from analysis.steering.additive_hook import make_matched_orthogonal_direction
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import M2B_CKPTS, M2B_SHARED_NORM
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM
    from topk_sae.models.screening_sae import build_screening_sae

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
    orth_dir = make_matched_orthogonal_direction(w_dec[:, PGVYTK_LATENT_ID], seed=orth_seed, input_std=sd).to(dev)

    _W_STATE.update({
        "device": dev,
        "sae": sae,
        "mu": mu,
        "sd": sd,
        "preparer": preparer,
        "model": model,
        "orth_dir": orth_dir,
    })


def _run_stage1_unit(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one (protein x condition) strict B=1 generation + fluency scoring unit."""
    from analysis.steering.additive_hook import AdditiveSteeringConfig
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import score_b1_fluency_nll

    model = _W_STATE["model"]
    preparer = _W_STATE["preparer"]
    sae = _W_STATE["sae"]
    mu = _W_STATE["mu"]
    sd = _W_STATE["sd"]
    dev = _W_STATE["device"]
    orth_dir = _W_STATE["orth_dir"]

    prompt = job["prompt"]
    p_tok_len = len(prompt) + 2
    cond_type = job["condition_type"]

    if cond_type == "baseline" or float(job["dose_sigma"]) == 0.0:
        hcfg = None
    else:
        steer_lo = max(2, p_tok_len - 2)
        steer_hi = p_tok_len + 14
        cdir = orth_dir if job["mode"] == "orthogonal_direction" else None
        hcfg = AdditiveSteeringConfig(
            hidden_index=6,
            feature_ids=[PGVYTK_LATENT_ID],
            mode=job["mode"],
            dose=float(job["dose_raw"]),
            target_positions=set(range(steer_lo, steer_hi)),
            custom_raw_direction=cdir,
        )

    pairs = _generate_b1_allowing_eos(
        model=model,
        preparer=preparer,
        sae=sae,
        mu=mu,
        sd=sd,
        prompt_seq=prompt,
        max_new=WINDOW_LEN,
        n_samples=int(job["n_samples"]),
        base_seed=int(job["base_seed"]),
        hook_cfg=hcfg,
        device=dev,
    )

    counts = {
        "pgvytk": 0,
        "pos0_p": 0,
        "pos1_g": 0,
        "pos2_v": 0,
        "pos3_y": 0,
        "pos4_t": 0,
        "pos5_k": 0,
        "eos": 0,
        "degenerate": 0,
    }
    for comp, hit_eos in pairs:
        sc = score_pgvytk_completion(comp, hit_eos)
        for k, v in sc.items():
            counts[k] += v

    full_nlls: list[float] = []
    suf_nlls: list[float] = []
    for comp, _ in pairs[: int(job["n_flu_score"])]:
        if len(comp) >= 6:
            fn, sn = score_b1_fluency_nll(model, preparer, prompt, comp, dev)
            full_nlls.append(fn)
            suf_nlls.append(sn)

    save_raw = job["accession"] in STAGE2_BACKBONES
    return {
        "accession": job["accession"],
        "cluster_id": job["cluster_id"],
        "prefix_len_aa": len(prompt),
        "p225_u0": int(job["p225_u0"]),
        "condition_type": cond_type,
        "dose_sigma": float(job["dose_sigma"]),
        "dose_raw": round(float(job["dose_raw"]), 5),
        "base_seed": int(job["base_seed"]),
        "n_samples": len(pairs),
        "n_pgvytk": counts["pgvytk"],
        "n_pos0_p": counts["pos0_p"],
        "n_pos1_g": counts["pos1_g"],
        "n_pos2_v": counts["pos2_v"],
        "n_pos3_y": counts["pos3_y"],
        "n_pos4_t": counts["pos4_t"],
        "n_pos5_k": counts["pos5_k"],
        "n_eos": counts["eos"],
        "n_degenerate": counts["degenerate"],
        "mean_comp_len_aa": round(float(np.mean([len(c) for c, _ in pairs])), 2),
        "mean_fluency_nll": round(float(np.mean(full_nlls)), 5) if full_nlls else float("nan"),
        "mean_suffix_nll": round(float(np.mean(suf_nlls)), 5) if suf_nlls else float("nan"),
        "raw_completions": [{"seq": c, "hit_eos": e} for c, e in pairs] if save_raw else None,
        "raw_full_nlls": [round(x, 5) for x in full_nlls] if save_raw else None,
        "raw_suffix_nlls": [round(x, 5) for x in suf_nlls] if save_raw else None,
    }


def evaluate_stage1_gate(agg_df: pd.DataFrame) -> dict[str, Any]:
    """Apply automatic Stage 1 -> Stage 2 gate on PGVYTK z[24707] frontier results."""
    passing = agg_df[
        (agg_df["condition_type"] == "target")
        & (agg_df["dose_sigma"].abs().isin([8.0, 12.0]))
        & (agg_df["passes_strict_directional_gate"] == True)  # noqa: E712
    ].copy()

    if len(passing) == 0:
        return {
            "gate_passed": False,
            "selected_pareto_alpha": None,
            "passing_doses": [],
            "verdict": "STAGE1_GATE_FAILED_NO_DIRECTIONAL_PASS",
            "reason": "No target dose in {+-8s, +-12s} achieved strict directional PGVYTK separation vs both alpha=0 and matched orthogonal (p < 0.01, degen < 5%).",
        }

    # Prefer +-8s if it clears p_orth < 0.01 with |delta_suffix_nll| < 0.25, otherwise +-12s
    p8 = passing[passing["dose_sigma"].abs() == 8.0]
    p8_fluent = p8[p8["delta_suffix_nll"].abs() < 0.25]
    if len(p8_fluent) > 0:
        chosen_alpha = 8.0
    elif len(p8) > 0 and len(passing[passing["dose_sigma"].abs() == 12.0]) == 0:
        chosen_alpha = 8.0
    else:
        chosen_alpha = 12.0

    # Determine polarity
    t_neg = agg_df[(agg_df["condition_type"] == "target") & (agg_df["dose_sigma"] < 0)]["pgvytk_delta_vs_base"].mean()
    t_pos = agg_df[(agg_df["condition_type"] == "target") & (agg_df["dose_sigma"] > 0)]["pgvytk_delta_vs_base"].mean()
    polarity = "standard (-alpha suppresses, +alpha enhances/protects)" if t_neg < t_pos else "inverted (-alpha enhances, +alpha suppresses)"

    return {
        "gate_passed": True,
        "selected_pareto_alpha": chosen_alpha,
        "passing_doses": [float(x) for x in sorted(passing["dose_sigma"].unique())],
        "observed_polarity": polarity,
        "verdict": "STAGE1_GATE_PASSED_PROCEED_TO_AF3",
        "reason": f"Strict directional PGVYTK separation cleared at doses {[float(x) for x in sorted(passing['dose_sigma'].unique())]}; selected Pareto dose |alpha*| = {chosen_alpha:.0f}s ({polarity}).",
    }


def stage_frontier(device: str, workers: int) -> dict[str, Any]:
    """Run Stage 1 PGVYTK z[24707] prefix-completion frontier on GPU 5."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import verify_b1_kv_cache_invariants
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_RAW_DIR.mkdir(parents=True, exist_ok=True)

    panel = json.loads(PANEL_PATH.read_text())
    p24_entry = [t for t in panel["targets"] if int(t["latent_id"]) == PGVYTK_LATENT_ID][0]
    orth_seed = int(p24_entry["orthogonal_control_seed"])
    gf_manifest = json.loads(GATE_F_MANIFEST.read_text())
    sigma_pgvy = float(gf_manifest["empirical_sigma_active_m3b_s1a"][str(PGVYTK_LATENT_ID)])

    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = s1a_all[:2] + [
        p_rec for p_rec in s1a_all[2:] if p_rec.get("has_gdsggp") and p_rec["ser195_u0"] >= 35
    ][:10]
    assert len(ar_prots) == 12

    print("=== Verifying Strict B=1 KV-Cache Zero-Delta Invariants ===", flush=True)
    invariants = verify_b1_kv_cache_invariants(device, ar_prots)

    jobs: list[dict[str, Any]] = []
    for pi, prot in enumerate(ar_prots):
        p225_u0 = locate_pgvytk_cutpoint(prot["sequence"], prot["ser195_u0"])
        prompt = prot["sequence"][:p225_u0]
        base_seed = 11000 + pi

        jobs.append({
            "accession": prot["accession"],
            "cluster_id": prot["cluster_id"],
            "prompt": prompt,
            "p225_u0": p225_u0,
            "condition_type": "baseline",
            "mode": "noop_identity",
            "dose_sigma": 0.0,
            "dose_raw": 0.0,
            "n_samples": 16,
            "n_flu_score": 8,
            "base_seed": base_seed,
        })

        for alpha in DOSES_GRID:
            for ctype, mode in [("target", "impulse_direction"), ("matched_orthogonal", "orthogonal_direction")]:
                jobs.append({
                    "accession": prot["accession"],
                    "cluster_id": prot["cluster_id"],
                    "prompt": prompt,
                    "p225_u0": p225_u0,
                    "condition_type": ctype,
                    "mode": mode,
                    "dose_sigma": alpha,
                    "dose_raw": alpha * sigma_pgvy,
                    "n_samples": 16,
                    "n_flu_score": 8,
                    "base_seed": base_seed,
                })

    print(f"Dispatching {len(jobs)} strict B=1 job units across {workers} GPU workers...", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    raw_rows: list[dict[str, Any]] = []
    saved_completions: dict[str, Any] = {}
    with ctx.Pool(processes=workers, initializer=_init_gpu_worker, initargs=(device, orth_seed)) as pool:
        for idx, res in enumerate(pool.imap_unordered(_run_stage1_unit, jobs), start=1):
            if res["raw_completions"] is not None:
                key = f"{res['accession']}::{res['condition_type']}::{res['dose_sigma']}"
                saved_completions[key] = {
                    "accession": res["accession"],
                    "condition_type": res["condition_type"],
                    "dose_sigma": res["dose_sigma"],
                    "base_seed": res["base_seed"],
                    "p225_u0": res["p225_u0"],
                    "completions": res["raw_completions"],
                    "full_nlls": res["raw_full_nlls"],
                    "suffix_nlls": res["raw_suffix_nlls"],
                }
            raw_rows.append({k: v for k, v in res.items() if not k.startswith("raw_")})
            if idx % 39 == 0 or idx == len(jobs):
                print(f"  Stage 1 progress: {idx}/{len(jobs)} units ({time.perf_counter() - t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(LOCAL_RAW_DIR / "stage1_raw_per_protein.csv", index=False)
    (LOCAL_RAW_DIR / "stage1_raw_completions_4backbones.json").write_text(json.dumps(saved_completions, indent=2))

    base_sub = raw_df[raw_df["condition_type"] == "baseline"]
    base_n = int(base_sub["n_samples"].sum())
    base_pgvy = int(base_sub["n_pgvytk"].sum())
    base_eos = int(base_sub["n_eos"].sum())
    base_flu = float(base_sub["mean_fluency_nll"].mean())
    base_suf = float(base_sub["mean_suffix_nll"].mean())

    orth_lookup: dict[float, dict[str, int]] = {}
    for alpha in DOSES_GRID:
        osub = raw_df[(raw_df["condition_type"] == "matched_orthogonal") & (np.isclose(raw_df["dose_sigma"], alpha))]
        orth_lookup[alpha] = {
            "n": int(osub["n_samples"].sum()),
            "pgvytk": int(osub["n_pgvytk"].sum()),
            "eos": int(osub["n_eos"].sum()),
        }

    agg_rows: list[dict[str, Any]] = []
    for (ctype, alpha), grp in raw_df.groupby(["condition_type", "dose_sigma"]):
        n_tot = int(grp["n_samples"].sum())
        n_pgvy = int(grp["n_pgvytk"].sum())
        n_eos = int(grp["n_eos"].sum())
        n_deg = int(grp["n_degenerate"].sum())
        pgvy_rate = n_pgvy / n_tot
        eos_rate = n_eos / n_tot
        deg_rate = n_deg / n_tot
        m_flu = float(grp["mean_fluency_nll"].mean())
        m_suf = float(grp["mean_suffix_nll"].mean())

        _, p_base = fisher_exact([[n_pgvy, n_tot - n_pgvy], [base_pgvy, base_n - base_pgvy]])
        p_orth = float("nan")
        delta_orth = float("nan")
        passes_gate = False

        if ctype == "target" and alpha in orth_lookup:
            od = orth_lookup[alpha]
            _, p_orth = fisher_exact([[n_pgvy, n_tot - n_pgvy], [od["pgvytk"], od["n"] - od["pgvytk"]]])
            orth_rate = od["pgvytk"] / od["n"]
            delta_orth = pgvy_rate - orth_rate
            base_rate = base_pgvy / base_n
            strict_higher = pgvy_rate > base_rate and pgvy_rate > orth_rate
            strict_lower = pgvy_rate < base_rate and pgvy_rate < orth_rate
            passes_gate = (strict_higher or strict_lower) and p_base < 0.01 and p_orth < 0.01 and deg_rate < 0.05

        agg_rows.append({
            "target_key": "PGVYTK_z24707",
            "target_latent_id": PGVYTK_LATENT_ID,
            "condition_type": ctype,
            "dose_sigma": float(alpha),
            "n_proteins": int(len(grp)),
            "n_samples": n_tot,
            "mean_prefix_len_aa": round(float(grp["prefix_len_aa"].mean()), 1),
            "mean_comp_len_aa": round(float(grp["mean_comp_len_aa"].mean()), 2),
            "pgvytk_rate": round(pgvy_rate, 4),
            "pos0_p_rate": round(float(grp["n_pos0_p"].sum() / n_tot), 4),
            "pos1_g_rate": round(float(grp["n_pos1_g"].sum() / n_tot), 4),
            "pos2_v_rate": round(float(grp["n_pos2_v"].sum() / n_tot), 4),
            "pos3_y_rate": round(float(grp["n_pos3_y"].sum() / n_tot), 4),
            "pos4_t_rate": round(float(grp["n_pos4_t"].sum() / n_tot), 4),
            "pos5_k_rate": round(float(grp["n_pos5_k"].sum() / n_tot), 4),
            "eos_rate": round(eos_rate, 4),
            "degenerate_rate": round(deg_rate, 4),
            "mean_fluency_nll": round(m_flu, 5),
            "delta_fluency_nll": round(m_flu - base_flu, 5),
            "mean_suffix_nll": round(m_suf, 5),
            "delta_suffix_nll": round(m_suf - base_suf, 5),
            "pgvytk_delta_vs_base": round(pgvy_rate - (base_pgvy / base_n), 4),
            "pgvytk_delta_vs_orth": round(delta_orth, 4) if np.isfinite(delta_orth) else float("nan"),
            "fisher_p_pgvytk_vs_base": float(p_base),
            "fisher_p_pgvytk_vs_orth": float(p_orth) if np.isfinite(p_orth) else float("nan"),
            "passes_strict_directional_gate": bool(passes_gate),
        })

    agg_df = pd.DataFrame(agg_rows).sort_values(["condition_type", "dose_sigma"]).reset_index(drop=True)
    agg_df.to_csv(SUMMARY_DIR / "pgvytk_frontier_dose_sweep.csv", index=False)

    gate_eval = evaluate_stage1_gate(agg_df)
    scorecard = {
        "milestone": "Milestone 5C — Stage 1: PGVYTK z[24707] Prefix-Completion Frontier",
        "target_latent": "PGVYTK z[24707] (m2a_s1a10_fullseq_auxk, seed 137, Layer 6)",
        "sigma_active": sigma_pgvy,
        "orthogonal_control_seed": orth_seed,
        "cutpoint": "before_pro225 (+25 AA allowing <EOS>, strict B=1 KV-cache)",
        "n_proteins": 12,
        "n_samples_per_condition": 192,
        "wall_seconds": wall_s,
        "b1_kv_cache_invariants": invariants,
        "automatic_stage1_gate": gate_eval,
        "baseline_rates": {
            "pgvytk_rate": round(base_pgvy / base_n, 4),
            "eos_rate": round(base_eos / base_n, 4),
            "mean_fluency_nll": round(base_flu, 5),
            "mean_suffix_nll": round(base_suf, 5),
        },
    }
    (SUMMARY_DIR / "pgvytk_frontier_scorecard.json").write_text(json.dumps(scorecard, indent=2))
    print(f"\n=== Stage 1 COMPLETE ({wall_s}s) ===", flush=True)
    print(
        agg_df[
            [
                "condition_type",
                "dose_sigma",
                "pgvytk_rate",
                "eos_rate",
                "delta_fluency_nll",
                "delta_suffix_nll",
                "degenerate_rate",
                "fisher_p_pgvytk_vs_base",
                "fisher_p_pgvytk_vs_orth",
                "passes_strict_directional_gate",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\nAutomatic Gate Decision:", json.dumps(gate_eval, indent=2), flush=True)
    return scorecard


def stage_assemble_af3(alpha_star: float) -> pd.DataFrame:
    """Assemble 84 full-length PGVYTK sequences from Stage 1 completions and emit AF3 JSONs."""
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )

    saved = json.loads((LOCAL_RAW_DIR / "stage1_raw_completions_4backbones.json").read_text())
    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = {
        p["accession"]: p
        for p in (s1a_all[:2] + [r for r in s1a_all[2:] if r.get("has_gdsggp") and r["ser195_u0"] >= 35][:10])
    }

    af3_in_dir = LOCAL_RAW_DIR / "af3_inputs"
    af3_in_dir.mkdir(parents=True, exist_ok=True)
    alpha_tag = int(round(alpha_star))

    cond_specs = [
        ("alpha_0", "baseline", 0.0),
        (f"target_minus{alpha_tag}s", "target", -float(alpha_star)),
        (f"target_plus{alpha_tag}s", "target", float(alpha_star)),
        (f"orth_minus{alpha_tag}s", "matched_orthogonal", -float(alpha_star)),
        (f"orth_plus{alpha_tag}s", "matched_orthogonal", float(alpha_star)),
    ]

    rows: list[dict[str, Any]] = []
    for acc in ["P00760", "P00766", "O19045", "P25155"]:
        prot = ar_prots[acc]
        wt_seq = prot["sequence"]
        cut_idx = locate_pgvytk_cutpoint(wt_seq, prot["ser195_u0"])
        prefix_seq = wt_seq[:cut_idx]
        wt_win = wt_seq[cut_idx : cut_idx + WINDOW_LEN]
        wt_tail = wt_seq[cut_idx + WINDOW_LEN :]
        wt_sc = score_pgvytk_completion(wt_win, len(wt_tail) == 0)
        bb_group = "canonical" if acc in {"P00760", "P00766"} else "m3b_reviewed"

        rows.append({
            "seq_id": f"{acc.lower()}_wt_ref",
            "accession": acc,
            "backbone_group": bb_group,
            "condition": "wt_ref",
            "condition_type": "wt_reference",
            "dose_sigma": 0.0,
            "seed_idx": -1,
            "sample_seed": -1,
            "prefix_len_aa": len(prefix_seq),
            "completion_len_aa": len(wt_win),
            "tail_len_aa": len(wt_tail),
            "full_len_aa": len(wt_seq),
            "cut_idx_u0": cut_idx,
            "hit_eos": bool(len(wt_tail) == 0),
            "has_pgvytk": wt_sc["pgvytk"],
            "completion_seq": wt_win,
            "full_sequence": wt_seq,
            "full_sequence_nll": float("nan"),
            "suffix_nll": float("nan"),
        })

        for cond_label, ctype, dose in cond_specs:
            rec = saved[f"{acc}::{ctype}::{dose}"]
            for si in SEED_INDICES:
                item = rec["completions"][si]
                comp = str(item["seq"])
                hit_eos = bool(item["hit_eos"])
                sc = score_pgvytk_completion(comp, hit_eos)
                # If completion reached <EOS>, use directly; otherwise append remaining WT tail
                tail_used = "" if hit_eos else wt_tail
                full_seq = prefix_seq + comp + tail_used
                rows.append({
                    "seq_id": f"{acc.lower()}_{cond_label}_s{si}",
                    "accession": acc,
                    "backbone_group": bb_group,
                    "condition": cond_label,
                    "condition_type": ctype,
                    "dose_sigma": dose,
                    "seed_idx": si,
                    "sample_seed": int(rec["base_seed"]) + si * 97,
                    "prefix_len_aa": len(prefix_seq),
                    "completion_len_aa": len(comp),
                    "tail_len_aa": len(tail_used),
                    "full_len_aa": len(full_seq),
                    "cut_idx_u0": cut_idx,
                    "hit_eos": hit_eos,
                    "has_pgvytk": sc["pgvytk"],
                    "completion_seq": comp,
                    "full_sequence": full_seq,
                    "full_sequence_nll": rec["full_nlls"][si] if si < len(rec["full_nlls"]) else float("nan"),
                    "suffix_nll": rec["suffix_nlls"][si] if si < len(rec["suffix_nlls"]) else float("nan"),
                })

    seq_df = pd.DataFrame(rows)
    out_csv = SUMMARY_DIR / "milestone5c_pgvytk_sequences.csv"
    seq_df.to_csv(out_csv, index=False)

    for _, r in seq_df.iterrows():
        payload = {
            "name": str(r["seq_id"]),
            "modelSeeds": [1],
            "sequences": [{"protein": {"id": "A", "sequence": str(r["full_sequence"]), "templates": []}}],
            "dialect": "alphafold3",
            "version": 2,
        }
        (af3_in_dir / f"{r['seq_id']}.json").write_text(json.dumps(payload, indent=2))
    print(f"Assembled {len(seq_df)} Stage 2 PGVYTK sequences -> {out_csv}", flush=True)
    return seq_df


def stage_predict_af3(gpu_index: int) -> None:
    """Run local AlphaFold 3 (--nouse_mmseqs_gpu CPU MSA + GPU 5 inference)."""
    af3_in_dir = LOCAL_RAW_DIR / "af3_inputs"
    af3_out_dir = LOCAL_RAW_DIR / "af3_outputs"
    empty_mmcif = LOCAL_RAW_DIR / "empty_mmcif"
    jax_cache = Path("results/20261225/milestone5_gly193_af3/jax_cache")
    af3_out_dir.mkdir(parents=True, exist_ok=True)
    empty_mmcif.mkdir(parents=True, exist_ok=True)
    jax_cache.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    cmd = [
        str(AF3_PYTHON),
        str(AF3_SCRIPT),
        f"--input_dir={af3_in_dir}",
        f"--model_dir={AF3_MODEL_DIR}",
        f"--mmseqs_db_dir={AF3_MMSEQS_DB_DIR}",
        f"--pdb_database_path={empty_mmcif}",
        f"--output_dir={af3_out_dir}",
        "--force_output_dir=true",
        "--batch_size=84",
        "--nouse_mmseqs_gpu",
        "--num_diffusion_samples=1",
        "--buckets=256,512",
        f"--jax_compilation_cache_dir={jax_cache}",
        "--write_timing_json=true",
    ]
    print("Launching Stage 2 AF3 batch prediction:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    print(f"Stage 2 AF3 batch prediction completed in {time.perf_counter() - t0:.1f}s.", flush=True)


def stage_analyze_af3(alpha_star: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute Stage 2 PGVYTK C-terminal alpha-helix & packing metrics + paired stats."""
    seq_df = pd.read_csv(SUMMARY_DIR / "milestone5c_pgvytk_sequences.csv")
    af3_out_dir = LOCAL_RAW_DIR / "af3_outputs"
    alpha_tag = int(round(alpha_star))

    pdb_refs: dict[str, dict[str, Any]] = {}
    pdb_ref_metrics: dict[str, dict[str, Any]] = {}
    for acc, (pdb_id, chains) in STAGE2_PDB_REFS.items():
        pdb_path = PDB_CACHE_DIR / f"{pdb_id}.pdb"
        st = load_structure_residues(pdb_path, chains)
        pdb_refs[acc] = st
        wt_row = seq_df[(seq_df["accession"] == acc) & (seq_df["condition"] == "wt_ref")].iloc[0]
        m = align_sequences_to_ref(str(wt_row["full_sequence"]), st["sequence"])
        cut = int(wt_row["cut_idx_u0"])
        hx_idx = [m[i] for i in range(cut + 6, cut + 19) if i in m]
        ss = compute_cterm_helix_secondary_structure(st["residues"], hx_idx)
        pdb_ref_metrics[pdb_id] = {"accession": acc, "pdb_path": str(pdb_path), **ss}

    wt_af3_refs: dict[str, dict[str, Any]] = {}
    for acc in ["P00760", "P00766", "O19045", "P25155"]:
        wt_id = f"{acc.lower()}_wt_ref"
        wt_af3_refs[acc] = load_structure_residues(af3_out_dir / wt_id / f"{wt_id}_model.cif")

    metric_rows: list[dict[str, Any]] = []
    for _, r in seq_df.iterrows():
        sid = str(r["seq_id"])
        acc = str(r["accession"])
        pred_st = load_structure_residues(af3_out_dir / sid / f"{sid}_model.cif")
        sconf = load_summary_confidences(af3_out_dir / sid / f"{sid}_summary_confidences.json")
        m = compute_pgvytk_structure_metrics(
            pred_struct=pred_st,
            wt_ref_struct=wt_af3_refs[acc],
            summary_conf=sconf,
            cut_idx_u0=int(r["cut_idx_u0"]),
            window_len=WINDOW_LEN,
            pdb_ref_struct=pdb_refs.get(acc),
        )
        metric_rows.append({
            "seq_id": sid,
            "accession": acc,
            "backbone_group": str(r["backbone_group"]),
            "condition": str(r["condition"]),
            "condition_type": str(r["condition_type"]),
            "dose_sigma": float(r["dose_sigma"]),
            "seed_idx": int(r["seed_idx"]),
            "sample_seed": int(r["sample_seed"]),
            "full_len_aa": int(r["full_len_aa"]),
            "hit_eos": bool(r["hit_eos"]),
            "has_pgvytk": int(r["has_pgvytk"]),
            "full_sequence_nll": r["full_sequence_nll"],
            "suffix_nll": r["suffix_nll"],
            **m,
        })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv = SUMMARY_DIR / "pgvytk_af3_structural_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    steered_df = metrics_df[metrics_df["condition"] != "wt_ref"].copy()
    key_metrics = [
        "global_plddt",
        "local_window_plddt",
        "ptm",
        "ranking_score",
        "scaffold_ca_rmsd_vs_wt",
        "local_window_ca_rmsd_vs_wt",
        "helix_packing_ca_rmsd_vs_wt",
        "helix_local_ca_rmsd_vs_wt",
        "helix_rama_alpha_frac",
        "helix_hbond_frac",
    ]
    tm = f"target_minus{alpha_tag}s"
    tp = f"target_plus{alpha_tag}s"
    om = f"orth_minus{alpha_tag}s"
    op = f"orth_plus{alpha_tag}s"
    cond_order = ["wt_ref", "alpha_0", tm, tp, om, op]

    cond_summary: dict[str, dict[str, Any]] = {}
    for cond in cond_order:
        sub = metrics_df[metrics_df["condition"] == cond]
        entry: dict[str, Any] = {
            "n_total": int(len(sub)),
            "pgvytk_rate": round(float(sub["has_pgvytk"].mean()), 4),
            "eos_rate": round(float(sub["hit_eos"].mean()), 4),
        }
        for col in key_metrics:
            vals = sub[col].dropna().to_numpy(dtype=np.float64)
            entry[col] = {
                "n": int(len(vals)),
                "median": round(float(np.median(vals)), 4) if len(vals) else None,
                "mean": round(float(np.mean(vals)), 4) if len(vals) else None,
                "iqr": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4) if len(vals) else None,
            }
        cond_summary[cond] = entry

    comp_pairs = [(tm, om), (tm, "alpha_0"), (tm, tp), (tp, op), (tp, "alpha_0"), (om, "alpha_0"), (op, "alpha_0")]
    stat_tests = [
        paired_permutation_and_mwu(steered_df, col, ca, cb, n_perm=10000, seed=42)
        for col in key_metrics
        for ca, cb in comp_pairs
    ]

    scorecard = {
        "milestone": "Milestone 5C — Stage 2: PGVYTK z[24707] AF3 C-Terminal Helix Benchmark",
        "target_latent": "PGVYTK z[24707] (m2a_s1a10_fullseq_auxk, seed 137, Layer 6)",
        "selected_pareto_alpha": alpha_star,
        "design": {
            "backbones": ["P00760", "P00766", "O19045", "P25155"],
            "conditions": ["alpha_0", tm, tp, om, op],
            "n_generated_sequences": int(len(steered_df)),
            "n_wt_references": int((metrics_df["condition"] == "wt_ref").sum()),
            "n_total_af3_structures": int(len(metrics_df)),
        },
        "experimental_pdb_references": pdb_ref_metrics,
        "condition_summary": cond_summary,
        "statistical_comparisons": stat_tests,
    }
    sc_path = SUMMARY_DIR / "pgvytk_af3_scorecard.json"
    sc_path.write_text(json.dumps(scorecard, indent=2))
    print(f"Wrote {metrics_csv} and {sc_path}", flush=True)
    return metrics_df, scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5C PGVYTK z[24707] gated frontier + AF3 benchmark.")
    parser.add_argument(
        "--stage",
        choices=["frontier", "assemble_af3", "predict_af3", "analyze_af3", "gated_all"],
        required=True,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-index", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--alpha-star", type=float, default=None)
    args = parser.parse_args()

    if args.stage == "frontier":
        stage_frontier(args.device, args.workers)
    elif args.stage == "gated_all":
        sc = stage_frontier(args.device, args.workers)
        gate = sc["automatic_stage1_gate"]
        if gate["gate_passed"]:
            alpha_star = float(gate["selected_pareto_alpha"])
            stage_assemble_af3(alpha_star)
            stage_predict_af3(args.gpu_index)
            stage_analyze_af3(alpha_star)
        else:
            print("Stage 1 automatic gate did NOT pass — halting cleanly without running AlphaFold 3.", flush=True)
    else:
        alpha_star = args.alpha_star
        if alpha_star is None:
            sc = json.loads((SUMMARY_DIR / "pgvytk_frontier_scorecard.json").read_text())
            alpha_star = float(sc["automatic_stage1_gate"]["selected_pareto_alpha"])
        if args.stage == "assemble_af3":
            stage_assemble_af3(alpha_star)
        elif args.stage == "predict_af3":
            stage_predict_af3(args.gpu_index)
        elif args.stage == "analyze_af3":
            stage_analyze_af3(alpha_star)


if __name__ == "__main__":
    main()
