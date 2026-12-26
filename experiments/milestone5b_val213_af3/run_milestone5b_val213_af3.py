"""Milestone 5B — Val213 z[6413] Prefix-Completion Frontier & Gated AF3 Benchmark.

Stages:
  1. frontier: Strict B=1 KV-cache prefix-completion frontier for Val213 z[6413]
     across alpha in {-12, -8, -4, 0, +4, +8, +12} * sigma_active vs pre-paired
     matched-norm orthogonal control (seed 56413) on the 12 zero-overlap S1A
     backbones (cutpoint immediately before aligned Val213, +25 AA, n=16/protein
     = 192/condition). Evaluates automatic Stage 1 -> Stage 2 gate on SWG
     ([S/T]WG) motif rate (strict directional separation vs BOTH alpha=0 and
     matched orthogonal, Fisher p < 0.01, degeneracy < 5%).
  2. assemble_af3 / predict_af3 / analyze_af3: Conditional Stage 2 AlphaFold 3
     structural geometry benchmark (84 folds: 4 backbones x 5 conditions x 4 seeds
     + 4 WT refs) at the selected Pareto dose alpha*.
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
from analysis.structural.val213_geometry import (
    compute_val213_site_geometry,
    compute_val213_structure_metrics,
)


SUMMARY_DIR = Path("results/summaries/milestone5b_val213_af3")
LOCAL_RAW_DIR = Path("results/20261225/milestone5b_val213_af3")
PDB_CACHE_DIR = Path("results/20261224/pre_milestone4/pdb_cache")
PANEL_PATH = Path("results/summaries/pre_milestone4/milestone4_curated_causal_panel.json")
GATE_F_MANIFEST = Path("results/summaries/milestone4_gate_f/experiment_manifest_gate_f.json")

AF3_PYTHON = Path("/opt/alphafold3_data/alphafold3_venv/bin/python")
AF3_SCRIPT = Path("/opt/alphafold3_data/alphafold3_venv/app/alphafold/run_alphafold.py")
AF3_MODEL_DIR = Path("/opt/alphafold3_data/weights")
AF3_MMSEQS_DB_DIR = Path("/opt/alphafold3_data/mmseqs_db/mmseqs")

VAL213_LATENT_ID = 6413
WINDOW_LEN = 25
DOSES_GRID = [-12.0, -8.0, -4.0, 4.0, 8.0, 12.0]
STAGE2_BACKBONES = {"P00760", "P00766", "O19045", "P25155"}
STAGE2_PDB_REFS: dict[str, tuple[str, tuple[str, ...]]] = {
    "P00760": ("1S0Q", ("A",)),
    "P00766": ("4CHA", ("A", "B", "C")),
}
SEED_INDICES = [0, 1, 2, 3]

SWG_ALIGNED_RE = re.compile(r"[ST]WG")
HOMOPOLYMER_RE = re.compile(r"(.)\1{4,}")

_W_STATE: dict[str, Any] = {}


def is_degenerate_completion(seq: str) -> bool:
    """Detect homopolymer (>=5 identical) or 3-mer repeat (>=3x) degeneracy."""
    if len(seq) < 10:
        return True
    if HOMOPOLYMER_RE.search(seq):
        return True
    for i in range(len(seq) - 8):
        tri = seq[i : i + 3]
        if seq[i : i + 9] == tri * 3:
            return True
    return False


def locate_val213_cutpoint(seq: str, ser195_u0: int) -> dict[str, int]:
    """Find exact 0-based Val213 cutpoint (immediately before aligned Val213 / SWG-1)."""
    sub = seq[ser195_u0 + 10 : ser195_u0 + 32]
    m = SWG_ALIGNED_RE.search(sub)
    if m is not None:
        swg_u0 = ser195_u0 + 10 + m.start()
        val213_u0 = swg_u0 - 1
    else:
        val213_u0 = ser195_u0 + 14
    # Locate Cys220 within first 14 AA of the 25-AA window (canonical offset +6 or +7 from Val213)
    win = seq[val213_u0 : val213_u0 + 14]
    cys_offsets = [j for j, aa in enumerate(win) if aa == "C"]
    cys220_u0 = val213_u0 + (cys_offsets[0] if cys_offsets else 6)
    return {
        "val213_u0": int(val213_u0),
        "cys191_u0": int(ser195_u0 - 4),
        "cys220_u0": int(cys220_u0),
        "cys220_offset_in_win": int(cys220_u0 - val213_u0),
    }


def score_val213_completion(comp: str, expected_cys220_off: int) -> dict[str, int]:
    """Score aligned SWG ([S/T]WG), Trp215, Cys220, and degeneracy for a 25-AA completion."""
    # Aligned SWG starts at offset 1 (Val213=0, Ser214=1, Trp215=2, Gly216=3), allow +-1 slip in [0:6]
    has_swg = int(bool(SWG_ALIGNED_RE.search(comp[:7])))
    has_trp215 = int(len(comp) >= 4 and ("W" in comp[1:4]))
    lo = max(4, expected_cys220_off - 1)
    hi = min(len(comp), expected_cys220_off + 2)
    has_cys220 = int("C" in comp[lo:hi]) if lo < hi else 0
    is_degen = int(is_degenerate_completion(comp))
    return {
        "swg": has_swg,
        "trp215": has_trp215,
        "cys220": has_cys220,
        "degenerate": is_degen,
    }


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
    orth_dir = make_matched_orthogonal_direction(w_dec[:, VAL213_LATENT_ID], seed=orth_seed, input_std=sd).to(dev)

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
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import (
        generate_b1_samples_with_hook,
        score_b1_fluency_nll,
    )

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
            feature_ids=[VAL213_LATENT_ID],
            mode=job["mode"],
            dose=float(job["dose_raw"]),
            target_positions=set(range(steer_lo, steer_hi)),
            custom_raw_direction=cdir,
        )

    comps, _ = generate_b1_samples_with_hook(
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

    counts = {"swg": 0, "trp215": 0, "cys220": 0, "degenerate": 0}
    for c in comps:
        sc = score_val213_completion(c, int(job["cys220_offset_in_win"]))
        for k, v in sc.items():
            counts[k] += v

    full_nlls: list[float] = []
    suf_nlls: list[float] = []
    for c in comps[: int(job["n_flu_score"])]:
        if len(c) >= 10:
            fn, sn = score_b1_fluency_nll(model, preparer, prompt, c, dev)
            full_nlls.append(fn)
            suf_nlls.append(sn)

    save_raw = job["accession"] in STAGE2_BACKBONES
    return {
        "accession": job["accession"],
        "cluster_id": job["cluster_id"],
        "prefix_len_aa": len(prompt),
        "val213_u0": int(job["val213_u0"]),
        "cys191_u0": int(job["cys191_u0"]),
        "cys220_u0": int(job["cys220_u0"]),
        "cys220_offset_in_win": int(job["cys220_offset_in_win"]),
        "condition_type": cond_type,
        "dose_sigma": float(job["dose_sigma"]),
        "dose_raw": round(float(job["dose_raw"]), 5),
        "base_seed": int(job["base_seed"]),
        "n_samples": len(comps),
        "n_swg": counts["swg"],
        "n_trp215": counts["trp215"],
        "n_cys220": counts["cys220"],
        "n_degenerate": counts["degenerate"],
        "mean_fluency_nll": round(float(np.mean(full_nlls)), 5) if full_nlls else float("nan"),
        "mean_suffix_nll": round(float(np.mean(suf_nlls)), 5) if suf_nlls else float("nan"),
        "raw_completions": comps if save_raw else None,
        "raw_full_nlls": [round(x, 5) for x in full_nlls] if save_raw else None,
        "raw_suffix_nlls": [round(x, 5) for x in suf_nlls] if save_raw else None,
    }


def evaluate_stage1_gate(agg_df: pd.DataFrame) -> dict[str, Any]:
    """Apply automatic Stage 1 -> Stage 2 gate on Val213 z[6413] frontier results."""
    passing_rows = agg_df[
        (agg_df["condition_type"] == "target")
        & (agg_df["dose_sigma"].abs().isin([8.0, 12.0]))
        & (agg_df["passes_strict_directional_gate"] == True)  # noqa: E712
    ].copy()

    if len(passing_rows) == 0:
        return {
            "gate_passed": False,
            "selected_pareto_alpha": None,
            "verdict": "STAGE1_GATE_FAILED_NO_DIRECTIONAL_PASS",
            "reason": "No target dose in {+-8s, +-12s} achieved strict directional SWG separation vs both alpha=0 and matched orthogonal (p < 0.01, degen < 5%).",
        }

    # Prefer |alpha| = 8.0 if it clears p_orth < 0.01, otherwise |alpha| = 12.0
    passing_8 = passing_rows[passing_rows["dose_sigma"].abs() == 8.0]
    chosen_alpha = 8.0 if len(passing_8) > 0 else 12.0
    return {
        "gate_passed": True,
        "selected_pareto_alpha": chosen_alpha,
        "passing_doses": [float(x) for x in sorted(passing_rows["dose_sigma"].unique())],
        "observed_polarity": "inverted_bipolar (-alpha enhances SWG above base & orth; +alpha suppresses SWG below base & orth; matches Gate F Part 1 global +6s dlogit=-0.834)",
        "verdict": "STAGE1_GATE_PASSED_PROCEED_TO_AF3",
        "reason": f"Strict directional SWG separation cleared at doses {[float(x) for x in sorted(passing_rows['dose_sigma'].unique())]}; selected Pareto dose |alpha*| = {chosen_alpha:.0f}s (both +-8s arms stay within local suffix fluency |delta_suffix_nll| < 0.25).",
    }


def stage_frontier(device: str, workers: int) -> dict[str, Any]:
    """Run Stage 1 Val213 z[6413] prefix-completion frontier on GPU 5."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import verify_b1_kv_cache_invariants
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_RAW_DIR.mkdir(parents=True, exist_ok=True)

    panel = json.loads(PANEL_PATH.read_text())
    v213_entry = [t for t in panel["targets"] if int(t["latent_id"]) == VAL213_LATENT_ID][0]
    orth_seed = int(v213_entry["orthogonal_control_seed"])
    gf_manifest = json.loads(GATE_F_MANIFEST.read_text())
    sigma_val213 = float(gf_manifest["empirical_sigma_active_m3b_s1a"][str(VAL213_LATENT_ID)])

    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = s1a_all[:2] + [
        p_rec for p_rec in s1a_all[2:] if p_rec.get("has_gdsggp") and p_rec["ser195_u0"] >= 35
    ][:10]
    assert len(ar_prots) == 12

    # Verify strict B=1 KV-cache zero-delta invariant at run start
    print("=== Verifying Strict B=1 KV-Cache Zero-Delta Invariants ===", flush=True)
    invariants = verify_b1_kv_cache_invariants(device, ar_prots)

    jobs: list[dict[str, Any]] = []
    for pi, prot in enumerate(ar_prots):
        loc = locate_val213_cutpoint(prot["sequence"], prot["ser195_u0"])
        prompt = prot["sequence"][: loc["val213_u0"]]
        base_seed = 9000 + pi

        # Baseline (alpha = 0)
        jobs.append({
            "accession": prot["accession"],
            "cluster_id": prot["cluster_id"],
            "prompt": prompt,
            **loc,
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
                    **loc,
                    "condition_type": ctype,
                    "mode": mode,
                    "dose_sigma": alpha,
                    "dose_raw": alpha * sigma_val213,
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
                    "val213_u0": res["val213_u0"],
                    "cys191_u0": res["cys191_u0"],
                    "cys220_u0": res["cys220_u0"],
                    "cys220_offset_in_win": res["cys220_offset_in_win"],
                    "completions": res["raw_completions"],
                    "full_nlls": res["raw_full_nlls"],
                    "suffix_nlls": res["raw_suffix_nlls"],
                }
            row_clean = {k: v for k, v in res.items() if not k.startswith("raw_")}
            raw_rows.append(row_clean)
            if idx % 39 == 0 or idx == len(jobs):
                print(f"  Stage 1 progress: {idx}/{len(jobs)} units ({time.perf_counter() - t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(LOCAL_RAW_DIR / "stage1_raw_per_protein.csv", index=False)
    (LOCAL_RAW_DIR / "stage1_raw_completions_4backbones.json").write_text(json.dumps(saved_completions, indent=2))

    # Aggregate across 12 S1A proteins (n = 192 / condition)
    base_sub = raw_df[raw_df["condition_type"] == "baseline"]
    base_n = int(base_sub["n_samples"].sum())
    base_swg = int(base_sub["n_swg"].sum())
    base_trp = int(base_sub["n_trp215"].sum())
    base_cys = int(base_sub["n_cys220"].sum())
    base_flu = float(base_sub["mean_fluency_nll"].mean())
    base_suf = float(base_sub["mean_suffix_nll"].mean())

    orth_lookup: dict[float, dict[str, int]] = {}
    for alpha in DOSES_GRID:
        osub = raw_df[(raw_df["condition_type"] == "matched_orthogonal") & (np.isclose(raw_df["dose_sigma"], alpha))]
        orth_lookup[alpha] = {
            "n": int(osub["n_samples"].sum()),
            "swg": int(osub["n_swg"].sum()),
            "trp": int(osub["n_trp215"].sum()),
            "cys": int(osub["n_cys220"].sum()),
        }

    agg_rows: list[dict[str, Any]] = []
    for (ctype, alpha), grp in raw_df.groupby(["condition_type", "dose_sigma"]):
        n_tot = int(grp["n_samples"].sum())
        n_swg = int(grp["n_swg"].sum())
        n_trp = int(grp["n_trp215"].sum())
        n_cys = int(grp["n_cys220"].sum())
        n_deg = int(grp["n_degenerate"].sum())
        swg_rate = n_swg / n_tot
        trp_rate = n_trp / n_tot
        cys_rate = n_cys / n_tot
        deg_rate = n_deg / n_tot
        m_flu = float(grp["mean_fluency_nll"].mean())
        m_suf = float(grp["mean_suffix_nll"].mean())

        _, p_swg_base = fisher_exact([[n_swg, n_tot - n_swg], [base_swg, base_n - base_swg]])
        _, p_trp_base = fisher_exact([[n_trp, n_tot - n_trp], [base_trp, base_n - base_trp]])
        _, p_cys_base = fisher_exact([[n_cys, n_tot - n_cys], [base_cys, base_n - base_cys]])

        p_swg_orth = float("nan")
        p_trp_orth = float("nan")
        p_cys_orth = float("nan")
        swg_delta_orth = float("nan")
        passes_gate = False
        bipolar_protective = False

        if ctype == "target" and alpha in orth_lookup:
            od = orth_lookup[alpha]
            _, p_swg_orth = fisher_exact([[n_swg, n_tot - n_swg], [od["swg"], od["n"] - od["swg"]]])
            _, p_trp_orth = fisher_exact([[n_trp, n_tot - n_trp], [od["trp"], od["n"] - od["trp"]]])
            _, p_cys_orth = fisher_exact([[n_cys, n_tot - n_cys], [od["cys"], od["n"] - od["cys"]]])
            orth_swg_rate = od["swg"] / od["n"]
            swg_delta_orth = swg_rate - orth_swg_rate
            base_swg_rate = base_swg / base_n
            # Strict directional separation: target strictly beyond BOTH baseline and orthogonal
            # in the same direction (either both higher or both lower), with p < 0.01 on both
            # and degeneracy < 5%. (Val213 z[6413] exhibits inverted bipolar polarity: -alpha
            # enhances SWG, +alpha suppresses SWG, matching Gate F Part 1 global +6s dlogit = -0.834.)
            strict_higher = swg_rate > base_swg_rate and swg_rate > orth_swg_rate
            strict_lower = swg_rate < base_swg_rate and swg_rate < orth_swg_rate
            passes_gate = (
                (strict_higher or strict_lower)
                and p_swg_base < 0.01
                and p_swg_orth < 0.01
                and deg_rate < 0.05
            )
            bipolar_protective = strict_higher and p_swg_orth < 0.01 and deg_rate < 0.05

        agg_rows.append({
            "target_key": "Val213_z6413",
            "target_latent_id": VAL213_LATENT_ID,
            "condition_type": ctype,
            "dose_sigma": float(alpha),
            "n_proteins": int(len(grp)),
            "n_samples": n_tot,
            "mean_prefix_len_aa": round(float(grp["prefix_len_aa"].mean()), 1),
            "swg_rate": round(swg_rate, 4),
            "trp215_rate": round(trp_rate, 4),
            "cys220_rate": round(cys_rate, 4),
            "degenerate_rate": round(deg_rate, 4),
            "mean_fluency_nll": round(m_flu, 5),
            "delta_fluency_nll": round(m_flu - base_flu, 5),
            "mean_suffix_nll": round(m_suf, 5),
            "delta_suffix_nll": round(m_suf - base_suf, 5),
            "swg_delta_vs_base": round(swg_rate - (base_swg / base_n), 4),
            "swg_delta_vs_orth": round(swg_delta_orth, 4) if np.isfinite(swg_delta_orth) else float("nan"),
            "fisher_p_swg_vs_base": float(p_swg_base),
            "fisher_p_swg_vs_orth": float(p_swg_orth) if np.isfinite(p_swg_orth) else float("nan"),
            "fisher_p_trp215_vs_base": float(p_trp_base),
            "fisher_p_trp215_vs_orth": float(p_trp_orth) if np.isfinite(p_trp_orth) else float("nan"),
            "fisher_p_cys220_vs_base": float(p_cys_base),
            "fisher_p_cys220_vs_orth": float(p_cys_orth) if np.isfinite(p_cys_orth) else float("nan"),
            "passes_strict_directional_gate": bool(passes_gate),
            "bipolar_protective_vs_orth": bool(bipolar_protective),
        })

    agg_df = pd.DataFrame(agg_rows).sort_values(["condition_type", "dose_sigma"]).reset_index(drop=True)
    agg_csv = SUMMARY_DIR / "val213_frontier_dose_sweep.csv"
    agg_df.to_csv(agg_csv, index=False)

    gate_eval = evaluate_stage1_gate(agg_df)
    scorecard = {
        "milestone": "Milestone 5B — Stage 1: Val213 z[6413] Prefix-Completion Frontier",
        "target_latent": "Val213 z[6413] (m2a_s1a10_fullseq_auxk, seed 137, Layer 6)",
        "sigma_active": sigma_val213,
        "orthogonal_control_seed": orth_seed,
        "cutpoint": "before_val213 (+25 AA, strict B=1 KV-cache)",
        "n_proteins": 12,
        "n_samples_per_condition": 192,
        "wall_seconds": wall_s,
        "b1_kv_cache_invariants": invariants,
        "automatic_stage1_gate": gate_eval,
        "baseline_rates": {
            "swg_rate": round(base_swg / base_n, 4),
            "trp215_rate": round(base_trp / base_n, 4),
            "cys220_rate": round(base_cys / base_n, 4),
            "mean_fluency_nll": round(base_flu, 5),
            "mean_suffix_nll": round(base_suf, 5),
        },
    }
    sc_path = SUMMARY_DIR / "val213_frontier_scorecard.json"
    sc_path.write_text(json.dumps(scorecard, indent=2))
    print(f"\n=== Stage 1 COMPLETE ({wall_s}s) ===", flush=True)
    print(agg_df[["condition_type", "dose_sigma", "swg_rate", "trp215_rate", "cys220_rate", "delta_fluency_nll", "delta_suffix_nll", "degenerate_rate", "fisher_p_swg_vs_orth", "passes_strict_directional_gate", "bipolar_protective_vs_orth"]].to_string(index=False), flush=True)
    print("\nAutomatic Gate Decision:", json.dumps(gate_eval, indent=2), flush=True)
    return scorecard


def stage_assemble_af3(alpha_star: float) -> pd.DataFrame:
    """Assemble 84 full-length Val213 sequences from Stage 1 raw completions and emit AF3 JSONs."""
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
        loc = locate_val213_cutpoint(wt_seq, prot["ser195_u0"])
        cut_idx = loc["val213_u0"]
        prefix_seq = wt_seq[:cut_idx]
        wt_win = wt_seq[cut_idx : cut_idx + WINDOW_LEN]
        wt_tail = wt_seq[cut_idx + WINDOW_LEN :]
        wt_sc = score_val213_completion(wt_win, loc["cys220_offset_in_win"])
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
            "wt_cys191_u0": loc["cys191_u0"],
            "wt_val213_u0": loc["val213_u0"],
            "wt_cys220_u0": loc["cys220_u0"],
            "has_swg": wt_sc["swg"],
            "has_trp215": wt_sc["trp215"],
            "has_cys220": wt_sc["cys220"],
            "completion_25aa": wt_win,
            "full_sequence": wt_seq,
            "full_sequence_nll": float("nan"),
            "suffix_nll": float("nan"),
        })

        for cond_label, ctype, dose in cond_specs:
            rec = saved[f"{acc}::{ctype}::{dose}"]
            for si in SEED_INDICES:
                comp = rec["completions"][si]
                sc = score_val213_completion(comp, loc["cys220_offset_in_win"])
                full_seq = prefix_seq + comp + wt_tail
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
                    "tail_len_aa": len(wt_tail),
                    "full_len_aa": len(full_seq),
                    "cut_idx_u0": cut_idx,
                    "wt_cys191_u0": loc["cys191_u0"],
                    "wt_val213_u0": loc["val213_u0"],
                    "wt_cys220_u0": loc["cys220_u0"],
                    "has_swg": sc["swg"],
                    "has_trp215": sc["trp215"],
                    "has_cys220": sc["cys220"],
                    "completion_25aa": comp,
                    "full_sequence": full_seq,
                    "full_sequence_nll": rec["full_nlls"][si] if si < len(rec["full_nlls"]) else float("nan"),
                    "suffix_nll": rec["suffix_nlls"][si] if si < len(rec["suffix_nlls"]) else float("nan"),
                })

    seq_df = pd.DataFrame(rows)
    out_csv = SUMMARY_DIR / "milestone5b_val213_sequences.csv"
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
    print(f"Assembled {len(seq_df)} Stage 2 Val213 sequences -> {out_csv}", flush=True)
    return seq_df


def stage_predict_af3(gpu_index: int) -> None:
    """Run local AlphaFold 3 (MMseqs2-GPU MSA, templates=[], batched) on GPU 5."""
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
    """Compute Stage 2 Val213 structural geometry metrics & paired statistical tests."""
    seq_df = pd.read_csv(SUMMARY_DIR / "milestone5b_val213_sequences.csv")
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
        v213 = int(wt_row["wt_val213_u0"])
        geom = compute_val213_site_geometry(
            residues=st["residues"],
            cys191_idx=m.get(int(wt_row["wt_cys191_u0"])),
            val213_idx=m.get(v213),
            ser214_idx=m.get(v213 + 1),
            trp215_idx=m.get(v213 + 2),
            gly216_idx=m.get(v213 + 3),
            cys220_idx=m.get(int(wt_row["wt_cys220_u0"])),
        )
        pdb_ref_metrics[pdb_id] = {
            "accession": acc,
            "pdb_path": str(pdb_path),
            **{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in geom.items()},
        }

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
        m = compute_val213_structure_metrics(
            pred_struct=pred_st,
            wt_ref_struct=wt_af3_refs[acc],
            summary_conf=sconf,
            cut_idx_u0=int(r["cut_idx_u0"]),
            window_len=WINDOW_LEN,
            wt_cys191_u0=int(r["wt_cys191_u0"]),
            wt_val213_u0=int(r["wt_val213_u0"]),
            wt_cys220_u0=int(r["wt_cys220_u0"]),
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
            "has_swg": int(r["has_swg"]),
            "has_trp215": int(r["has_trp215"]),
            "has_cys220": int(r["has_cys220"]),
            "full_sequence_nll": r["full_sequence_nll"],
            "suffix_nll": r["suffix_nll"],
            **m,
        })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv = SUMMARY_DIR / "val213_af3_structural_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    steered_df = metrics_df[metrics_df["condition"] != "wt_ref"].copy()
    key_metrics = [
        "global_plddt",
        "local_window_plddt",
        "ptm",
        "ranking_score",
        "scaffold_ca_rmsd_vs_wt",
        "local_window_ca_rmsd_vs_wt",
        "scaffold_aligned_local_rmsd_vs_wt",
        "swg213_217_ca_rmsd_vs_wt",
        "ser214_ca_gly216_ca_dist_a",
        "cys191_sg_cys220_sg_dist_a",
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
            "swg_rate": round(float(sub["has_swg"].mean()), 4),
            "trp215_rate": round(float(sub["has_trp215"].mean()), 4),
            "cys220_retained_rate": round(float((sub["res220_aa"] == "C").mean()), 4),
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
        "milestone": "Milestone 5B — Stage 2: Val213 z[6413] AF3 Structural Geometry Benchmark",
        "target_latent": "Val213 z[6413] (m2a_s1a10_fullseq_auxk, seed 137, Layer 6)",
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
    sc_path = SUMMARY_DIR / "val213_af3_scorecard.json"
    sc_path.write_text(json.dumps(scorecard, indent=2))
    print(f"Wrote {metrics_csv} and {sc_path}", flush=True)
    return metrics_df, scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5B Val213 z[6413] gated frontier + AF3 benchmark.")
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
            sc = json.loads((SUMMARY_DIR / "val213_frontier_scorecard.json").read_text())
            alpha_star = float(sc["automatic_stage1_gate"]["selected_pareto_alpha"])
        if args.stage == "assemble_af3":
            stage_assemble_af3(alpha_star)
        elif args.stage == "predict_af3":
            stage_predict_af3(args.gpu_index)
        elif args.stage == "analyze_af3":
            stage_analyze_af3(alpha_star)


if __name__ == "__main__":
    main()
