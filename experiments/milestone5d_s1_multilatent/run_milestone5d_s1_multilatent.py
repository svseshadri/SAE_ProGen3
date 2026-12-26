"""Milestone 5D — Norm-Budgeted, Decaying Multi-Latent Layer 6 S1-Pocket Diagnostic.

Tests whether a norm-budgeted, sign-aligned 4-latent S1-pocket composite vector
(Asp189 z[4021] + K188 z[13078] + Leu184 z[21821] + Tryp/Chym z[17315]) with
token-wise exponential decay (tau = 8 tokens) vs. constant steering (tau = inf)
can selectively shift aligned D189 vs. S/G/M/A189 residue distributions at
Cutpoint 2 (before pos 184, +40 AA) on the 12 zero-overlap M3B S1A backbones
under strict B=1 KV-cache execution.

Pre-Confirmation Gate:
  PASS if any multi-latent condition clears strict directional p_base < 0.01 AND
  p_orth < 0.01 on aligned D189 vs. S/G/M/A189 with |delta_suffix_nll| < 0.40 and
  degeneracy < 5%.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    make_composite_subspace_vectors,
)


SUMMARY_DIR = Path("results/summaries/milestone5d_s1_multilatent")
LOCAL_RAW_DIR = Path("results/20261226/milestone5d_s1_multilatent")
PDB_CACHE_DIR = Path("results/20261224/pre_milestone4/pdb_cache")
GATE_F_MANIFEST = Path("results/summaries/milestone4_gate_f/experiment_manifest_gate_f.json")

S1_CLUSTER_LIDS = [4021, 13078, 21821, 17315]
S1_CLUSTER_SIGNS = [1.0, 1.0, 1.0, 1.0]  # All 4 are Trypsin (D189)-positive per Pre-M4 circuit weights
S1_CLUSTER_WEIGHTS = [1.0, 1.0, 1.0, 1.0]
ORTH_SEED = 94021
MAX_NEW = 40

DECAY_DOSES = [-8.0, -6.0, -4.0, 4.0, 6.0, 8.0]
CONST_DOSES = [-6.0, 6.0]
DECAY_TAU = 8.0

_W_STATE: dict[str, Any] = {}


def _init_gpu_worker(device_str: str) -> None:
    """Initialize one strictly B=1 ProGen-3 + seed 137 SAE worker with composite S1 vectors."""
    import torch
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
    v_comp_raw, v_orth_raw = make_composite_subspace_vectors(
        w_dec=w_dec,
        feature_ids=S1_CLUSTER_LIDS,
        signs=S1_CLUSTER_SIGNS,
        weights=S1_CLUSTER_WEIGHTS,
        input_std=sd,
        orth_seed=ORTH_SEED,
    )

    _W_STATE.update({
        "device": dev,
        "sae": sae,
        "mu": mu,
        "sd": sd,
        "preparer": preparer,
        "model": model,
        "v_comp_raw": v_comp_raw.to(dev),
        "v_orth_raw": v_orth_raw.to(dev),
    })


def _run_unit(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one (protein x schedule x condition x dose) strict B=1 generation unit."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import (
        _score_completion_motifs,
        generate_b1_samples_with_hook,
        score_b1_fluency_nll,
    )

    model = _W_STATE["model"]
    preparer = _W_STATE["preparer"]
    sae = _W_STATE["sae"]
    mu = _W_STATE["mu"]
    sd = _W_STATE["sd"]
    dev = _W_STATE["device"]

    prompt = job["prompt"]
    p_tok_len = len(prompt) + 2
    cond_type = job["condition_type"]
    schedule = job["schedule"]

    if cond_type == "baseline" or float(job["dose_sigma"]) == 0.0:
        hcfg = None
    else:
        steer_pos = set(range(p_tok_len, p_tok_len + MAX_NEW))
        cdir = _W_STATE["v_comp_raw"] if cond_type == "target" else _W_STATE["v_orth_raw"]
        hcfg = AdditiveSteeringConfig(
            hidden_index=6,
            feature_ids=S1_CLUSTER_LIDS,
            mode="orthogonal_direction",  # canonical raw-direction impulse h_steered = h + dose(t) * cdir
            dose=float(job["dose_raw"]),
            target_positions=steer_pos,
            custom_raw_direction=cdir,
            decay_tau=DECAY_TAU if schedule == "decay_tau8" else None,
            decay_start_position=p_tok_len if schedule == "decay_tau8" else None,
        )

    comps, _ = generate_b1_samples_with_hook(
        model=model,
        preparer=preparer,
        sae=sae,
        mu=mu,
        sd=sd,
        prompt_seq=prompt,
        max_new=MAX_NEW,
        n_samples=int(job["n_samples"]),
        base_seed=int(job["base_seed"]),
        hook_cfg=hcfg,
        device=dev,
    )

    counts = {"d189": 0, "chym189_sgma": 0, "gdsggp": 0, "swg": 0, "degenerate": 0}
    for c in comps:
        sc = _score_completion_motifs("before_pos184", c)
        for k in counts:
            counts[k] += int(sc[k])

    full_nlls: list[float] = []
    suf_nlls: list[float] = []
    for c in comps[: int(job["n_flu_score"])]:
        if len(c) >= 10:
            fn, sn = score_b1_fluency_nll(model, preparer, prompt, c, dev)
            full_nlls.append(fn)
            suf_nlls.append(sn)

    return {
        "accession": job["accession"],
        "cluster_id": job["cluster_id"],
        "wt_aa189": job["wt_aa189"],
        "wt_is_d189": bool(job["wt_is_d189"]),
        "schedule": schedule,
        "condition_type": cond_type,
        "dose_sigma": float(job["dose_sigma"]),
        "dose_raw": round(float(job["dose_raw"]), 5),
        "n_samples": len(comps),
        "n_d189": counts["d189"],
        "n_chym189_sgma": counts["chym189_sgma"],
        "n_gdsggp": counts["gdsggp"],
        "n_swg": counts["swg"],
        "n_degenerate": counts["degenerate"],
        "mean_fluency_nll": round(float(np.mean(full_nlls)), 5) if full_nlls else float("nan"),
        "mean_suffix_nll": round(float(np.mean(suf_nlls)), 5) if suf_nlls else float("nan"),
    }


def evaluate_preconfirmation_gate(agg_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate Milestone 5D pre-confirmation gate on aligned D189 and S/G/M/A189 shifts."""
    passing = agg_df[
        (agg_df["condition_type"] == "target")
        & (agg_df["passes_preconfirmation_gate"] == True)  # noqa: E712
    ].copy()
    if len(passing) > 0:
        return {
            "gate_passed": True,
            "verdict": "PASS_ELIGIBLE_FOR_FINAL_COHORT",
            "n_passing_conditions": int(len(passing)),
            "passing_conditions": [
                {
                    "schedule": str(r["schedule"]),
                    "dose_sigma": float(r["dose_sigma"]),
                    "d189_rate": float(r["d189_rate"]),
                    "chym189_rate": float(r["chym189_rate"]),
                    "delta_suffix_nll": float(r["delta_suffix_nll"]),
                }
                for _, r in passing.iterrows()
            ],
        }
    return {
        "gate_passed": False,
        "verdict": "FAIL_CLOSE_SINGLE_LAYER_L6_S1_POCKET",
        "n_passing_conditions": 0,
        "passing_conditions": [],
        "recommendation": "Close single-layer Layer 6 S1-pocket D189/Chym189 testing; proceed to final_cohort.csv confirmation with Gly193 z[22583] and Val213 z[6413].",
    }


def run_milestone5d(device: str, workers: int) -> dict[str, Any]:
    """Run the full Milestone 5D norm-budgeted decaying vs. constant multi-latent sweep."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import verify_b1_kv_cache_invariants
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_RAW_DIR.mkdir(parents=True, exist_ok=True)

    gf_man = json.loads(GATE_F_MANIFEST.read_text())
    sigmas = [float(gf_man["empirical_sigma_active_m3b_s1a"][str(lid)]) for lid in S1_CLUSTER_LIDS]
    sigma_ref = float(np.median(sigmas))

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
        s195 = int(prot["ser195_u0"])
        cut_idx = s195 - 11
        wt_aa189 = prot["sequence"][s195 - 6]
        prompt = prot["sequence"][:cut_idx]
        base_seed = 13000 + pi

        # Unsteered baseline (alpha = 0)
        jobs.append({
            "accession": prot["accession"],
            "cluster_id": prot["cluster_id"],
            "wt_aa189": wt_aa189,
            "wt_is_d189": wt_aa189 == "D",
            "prompt": prompt,
            "schedule": "baseline",
            "condition_type": "baseline",
            "dose_sigma": 0.0,
            "dose_raw": 0.0,
            "n_samples": 16,
            "n_flu_score": 8,
            "base_seed": base_seed,
        })

        for schedule, dose_list in [("decay_tau8", DECAY_DOSES), ("constant", CONST_DOSES)]:
            for alpha in dose_list:
                for ctype in ("target", "matched_orthogonal"):
                    jobs.append({
                        "accession": prot["accession"],
                        "cluster_id": prot["cluster_id"],
                        "wt_aa189": wt_aa189,
                        "wt_is_d189": wt_aa189 == "D",
                        "prompt": prompt,
                        "schedule": schedule,
                        "condition_type": ctype,
                        "dose_sigma": alpha,
                        "dose_raw": alpha * sigma_ref,
                        "n_samples": 16,
                        "n_flu_score": 8,
                        "base_seed": base_seed,
                    })

    print(
        f"Dispatching {len(jobs)} strict B=1 job units (sigma_ref={sigma_ref:.5f}) across {workers} GPU workers...",
        flush=True,
    )
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    raw_rows: list[dict[str, Any]] = []
    with ctx.Pool(processes=workers, initializer=_init_gpu_worker, initargs=(device,)) as pool:
        for idx, res in enumerate(pool.imap_unordered(_run_unit, jobs), start=1):
            raw_rows.append(res)
            if idx % 51 == 0 or idx == len(jobs):
                print(f"  Milestone 5D progress: {idx}/{len(jobs)} units ({time.perf_counter() - t0:.1f}s)", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(LOCAL_RAW_DIR / "s1_multilatent_raw_per_protein.csv", index=False)

    # Aggregate overall & stratified by WT D189 vs WT non-D189
    base_sub = raw_df[raw_df["condition_type"] == "baseline"]
    base_n = int(base_sub["n_samples"].sum())
    base_d189 = int(base_sub["n_d189"].sum())
    base_chym = int(base_sub["n_chym189_sgma"].sum())
    base_flu = float(base_sub["mean_fluency_nll"].mean())
    base_suf = float(base_sub["mean_suffix_nll"].mean())

    orth_lookup: dict[tuple[str, float], dict[str, int]] = {}
    for (sched, alpha), osub in raw_df[raw_df["condition_type"] == "matched_orthogonal"].groupby(["schedule", "dose_sigma"]):
        orth_lookup[(str(sched), float(alpha))] = {
            "n": int(osub["n_samples"].sum()),
            "d189": int(osub["n_d189"].sum()),
            "chym": int(osub["n_chym189_sgma"].sum()),
        }

    agg_rows: list[dict[str, Any]] = []
    for (sched, ctype, alpha), grp in raw_df.groupby(["schedule", "condition_type", "dose_sigma"]):
        n_tot = int(grp["n_samples"].sum())
        n_d189 = int(grp["n_d189"].sum())
        n_chym = int(grp["n_chym189_sgma"].sum())
        n_gds = int(grp["n_gdsggp"].sum())
        n_swg = int(grp["n_swg"].sum())
        n_deg = int(grp["n_degenerate"].sum())

        d189_rate = n_d189 / n_tot
        chym_rate = n_chym / n_tot
        gds_rate = n_gds / n_tot
        swg_rate = n_swg / n_tot
        deg_rate = n_deg / n_tot
        m_flu = float(grp["mean_fluency_nll"].mean())
        m_suf = float(grp["mean_suffix_nll"].mean())
        d_suf = m_suf - base_suf

        # Stratified WT D189 vs WT non-D189
        g_d = grp[grp["wt_is_d189"] == True]  # noqa: E712
        g_nd = grp[grp["wt_is_d189"] == False]  # noqa: E712
        wt_d_d189_rate = float(g_d["n_d189"].sum() / g_d["n_samples"].sum()) if len(g_d) else float("nan")
        wt_d_chym_rate = float(g_d["n_chym189_sgma"].sum() / g_d["n_samples"].sum()) if len(g_d) else float("nan")
        wt_nd_d189_rate = float(g_nd["n_d189"].sum() / g_nd["n_samples"].sum()) if len(g_nd) else float("nan")
        wt_nd_chym_rate = float(g_nd["n_chym189_sgma"].sum() / g_nd["n_samples"].sum()) if len(g_nd) else float("nan")

        _, p_d189_base = fisher_exact([[n_d189, n_tot - n_d189], [base_d189, base_n - base_d189]])
        _, p_chym_base = fisher_exact([[n_chym, n_tot - n_chym], [base_chym, base_n - base_chym]])

        p_d189_orth = float("nan")
        p_chym_orth = float("nan")
        d189_delta_orth = float("nan")
        chym_delta_orth = float("nan")
        passes_gate = False

        if ctype == "target" and (str(sched), float(alpha)) in orth_lookup:
            od = orth_lookup[(str(sched), float(alpha))]
            _, p_d189_orth = fisher_exact([[n_d189, n_tot - n_d189], [od["d189"], od["n"] - od["d189"]]])
            _, p_chym_orth = fisher_exact([[n_chym, n_tot - n_chym], [od["chym"], od["n"] - od["chym"]]])
            o_d189 = od["d189"] / od["n"]
            o_chym = od["chym"] / od["n"]
            d189_delta_orth = d189_rate - o_d189
            chym_delta_orth = chym_rate - o_chym
            b_d189 = base_d189 / base_n
            b_chym = base_chym / base_n

            d189_strict = (
                ((d189_rate > b_d189 and d189_rate > o_d189) or (d189_rate < b_d189 and d189_rate < o_d189))
                and p_d189_base < 0.01
                and p_d189_orth < 0.01
            )
            chym_strict = (
                ((chym_rate > b_chym and chym_rate > o_chym) or (chym_rate < b_chym and chym_rate < o_chym))
                and p_chym_base < 0.01
                and p_chym_orth < 0.01
            )
            passes_gate = (d189_strict or chym_strict) and abs(d_suf) < 0.40 and deg_rate < 0.05

        agg_rows.append({
            "schedule": str(sched),
            "condition_type": str(ctype),
            "dose_sigma": float(alpha),
            "n_proteins": int(len(grp)),
            "n_samples": n_tot,
            "d189_rate": round(d189_rate, 4),
            "chym189_rate": round(chym_rate, 4),
            "gdsggp_rate": round(gds_rate, 4),
            "swg_rate": round(swg_rate, 4),
            "degenerate_rate": round(deg_rate, 4),
            "wt_d189_cohort_d189_rate": round(wt_d_d189_rate, 4),
            "wt_d189_cohort_chym189_rate": round(wt_d_chym_rate, 4),
            "wt_nond189_cohort_d189_rate": round(wt_nd_d189_rate, 4),
            "wt_nond189_cohort_chym189_rate": round(wt_nd_chym_rate, 4),
            "mean_fluency_nll": round(m_flu, 5),
            "delta_fluency_nll": round(m_flu - base_flu, 5),
            "mean_suffix_nll": round(m_suf, 5),
            "delta_suffix_nll": round(d_suf, 5),
            "d189_delta_vs_base": round(d189_rate - (base_d189 / base_n), 4),
            "d189_delta_vs_orth": round(d189_delta_orth, 4) if np.isfinite(d189_delta_orth) else float("nan"),
            "chym189_delta_vs_base": round(chym_rate - (base_chym / base_n), 4),
            "chym189_delta_vs_orth": round(chym_delta_orth, 4) if np.isfinite(chym_delta_orth) else float("nan"),
            "fisher_p_d189_vs_base": float(p_d189_base),
            "fisher_p_d189_vs_orth": float(p_d189_orth) if np.isfinite(p_d189_orth) else float("nan"),
            "fisher_p_chym189_vs_base": float(p_chym_base),
            "fisher_p_chym189_vs_orth": float(p_chym_orth) if np.isfinite(p_chym_orth) else float("nan"),
            "passes_preconfirmation_gate": bool(passes_gate),
        })

    agg_df = pd.DataFrame(agg_rows).sort_values(["schedule", "condition_type", "dose_sigma"]).reset_index(drop=True)
    agg_df.to_csv(SUMMARY_DIR / "s1_multilatent_dose_schedule_sweep.csv", index=False)

    gate_eval = evaluate_preconfirmation_gate(agg_df)
    n_wt_d = int(raw_df[raw_df["condition_type"] == "baseline"]["wt_is_d189"].sum())
    scorecard = {
        "milestone": "Milestone 5D — Norm-Budgeted Decaying Multi-Latent Layer 6 S1-Pocket Diagnostic",
        "cluster_latents": S1_CLUSTER_LIDS,
        "cluster_signs_tryp_positive": S1_CLUSTER_SIGNS,
        "sigma_ref_median": round(sigma_ref, 5),
        "orthogonal_control_seed": ORTH_SEED,
        "decay_tau": DECAY_TAU,
        "cutpoint": "before_pos184 (+40 AA, strict B=1 KV-cache)",
        "cohort": {
            "n_proteins": 12,
            "n_wt_d189_proteins": n_wt_d,
            "n_wt_non_d189_proteins": 12 - n_wt_d,
            "n_samples_per_condition": 192,
            "reserved_368_cohort_untouched": True,
        },
        "wall_seconds": wall_s,
        "b1_kv_cache_invariants": invariants,
        "preconfirmation_gate": gate_eval,
    }
    (SUMMARY_DIR / "s1_multilatent_scorecard.json").write_text(json.dumps(scorecard, indent=2))

    print(f"\n=== Milestone 5D COMPLETE ({wall_s}s) ===", flush=True)
    print(
        agg_df[
            [
                "schedule",
                "condition_type",
                "dose_sigma",
                "d189_rate",
                "chym189_rate",
                "gdsggp_rate",
                "delta_suffix_nll",
                "degenerate_rate",
                "fisher_p_d189_vs_orth",
                "fisher_p_chym189_vs_orth",
                "passes_preconfirmation_gate",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\nPre-Confirmation Gate Decision:", json.dumps(gate_eval, indent=2), flush=True)
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5D S1-pocket multi-latent decay diagnostic.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_milestone5d(args.device, args.workers)


if __name__ == "__main__":
    main()
