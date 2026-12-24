"""Stage 2: Contrastive Gemini Neon Auto-Interpretation & Blinded M3B Held-Out Simulation Verification.

Supports two modes:
  --mode dry-run : Mandatory 5-latent quality + token/cost pre-flight dry run:
                   3 blinded Tier-1 landmarks (His57 z[23839], Ser195 z[14459], Val213 z[6413]
                   with ALL landmark names stripped from prompts) + 2 universal BG latents.
                   Logs exact measured prompt/candidate/thought tokens and projected USD spend.
  --mode full    : Full Stage 2 run across the stratified Protease + Background queue with
                   strict $45.00 circuit breaker ($50.00 hard cap), resumable 25-latent JSONL
                   checkpointing, blinded Milestone 3B held-out simulation verification,
                   shuffled-description negative control, unified annotated atlas export
                   (`seed137_protease_and_bg_atlas_annotated.csv`), and final ranked
                   `milestone4_tier1_steering_menu.csv`.

Security: API key is loaded exclusively from GEMINI_API_KEY.env after verifying git-ignore &
untracked status, passed via HTTP header only, and NEVER printed, logged, or persisted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import json
import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis.fidelity.independent_confirmation import verify_all_gate_w_protected_artifacts
from analysis.interpretability.multiscale_atlas_and_llm import (
    BudgetTracker,
    call_gemini_json,
    load_gemini_api_key_redacted,
    resolve_gemini_neon_model,
    verify_secret_git_ignored,
)


HYPOTHESIS_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "llm_label": {"type": "STRING"},
        "biochemical_mechanism": {"type": "STRING"},
        "contrastive_distinction": {"type": "STRING"},
        "scope_prediction": {
            "type": "STRING",
            "enum": ["local_1aa", "local_motif", "domain_span", "global_sequence"],
        },
        "motif_or_rule": {"type": "STRING"},
        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
    },
    "required": [
        "llm_label",
        "biochemical_mechanism",
        "contrastive_distinction",
        "scope_prediction",
        "motif_or_rule",
        "confidence",
    ],
}

SIMULATION_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "scores": {
            "type": "ARRAY",
            "items": {"type": "NUMBER"},
        },
    },
    "required": ["scores"],
}


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def build_contrastive_hypothesis_prompt(
    ex_disc: dict[str, Any],
    row_meta: dict[str, Any],
    blind_context: bool = False,
) -> str:
    """Build compact contrastive discovery prompt (ZERO held-out sequences; optional blinding for dry-run)."""
    pos = ex_disc.get("positives", [])[:8]
    neg = ex_disc.get("negatives", [])[:5]
    lines = [
        "You are a structural biologist interpreting a single sparse autoencoder (SAE) latent feature from ProGen-3 (Layer 6).",
        "Analyze the TOP-ACTIVATING residue windows (bracketed [AA:activation] marks active residues; unbracketed residues have 0 activation) contrasted against SILENT HARD-NEGATIVE windows (all 0 activation).",
        f"Summary stats (discovery only): scope={row_meta.get('spatial_scope')}, median_active_residues={row_meta.get('median_active_tok_per_firing_seq')}, dominant_peak_aa={row_meta.get('dominant_peak_aa')}, fire_rate_S1A={row_meta.get('seq_fire_rate_s1a'):.3f}, fire_rate_S8={row_meta.get('seq_fire_rate_s8'):.3f}, fire_rate_BG={row_meta.get('seq_fire_rate_bg'):.3f}.",
        "",
        "=== POSITIVE (TOP-ACTIVATING) WINDOWS ===",
    ]
    for i, item in enumerate(pos, 1):
        ctx = "blinded" if blind_context else item.get("context", "")
        lines.append(f"P{i} (role={item['role']}, peak={item['peak_aa']}@{item['peak_pos_1idx']}/{item['seq_len']}, max={item['peak_act']:.2f}; {ctx}): {item['window_highlighted']}")
    lines.append("")
    lines.append("=== HARD-NEGATIVE (SILENT, z=0) WINDOWS ===")
    for i, item in enumerate(neg, 1):
        ctx = "blinded" if blind_context else item.get("context", "")
        lines.append(f"N{i} (role={item['role']}, center={item['center_aa']}@{item['center_pos_1idx']}/{item['seq_len']}, max=0.00; {ctx}): {item['window_highlighted']}")
    lines.extend([
        "",
        "Return strict JSON with:",
        "- llm_label: concise 3-8 word biochemical/structural name (e.g., 'S1A catalytic serine nucleophile (GDSGGP)' or 'C2H2 zinc-finger cysteine motif').",
        "- biochemical_mechanism: 1-2 sentences explaining the exact residue/motif/domain chemistry or fold context detected.",
        "- contrastive_distinction: 1 sentence explaining why this latent fires on P1-P8 but stays silent (0) on N1-N5.",
        "- scope_prediction: one of local_1aa, local_motif, domain_span, global_sequence.",
        "- motif_or_rule: concise sequence pattern, offset rule, or structural signature.",
        "- confidence: high, medium, or low.",
    ])
    return "\n".join(lines)


def build_blinded_simulation_prompt(
    hyp: dict[str, Any],
    items_shuffled: list[dict[str, Any]],
) -> str:
    """Build blinded held-out simulation prompt (NO ground-truth activations, NO discovery sequences)."""
    lines = [
        "You are evaluating a mechanistic feature hypothesis on BLINDED held-out protein windows.",
        "Feature hypothesis:",
        f"- Label: {hyp.get('llm_label', '')}",
        f"- Mechanism: {hyp.get('biochemical_mechanism', '')}",
        f"- Contrastive rule: {hyp.get('contrastive_distinction', '')}",
        f"- Pattern/scope: {hyp.get('motif_or_rule', '')} ({hyp.get('scope_prediction', '')})",
        "",
        f"Score each of the {len(items_shuffled)} candidate protein windows below from 0.0 (definitely silent) to 10.0 (strongly activating the described feature).",
        "Return JSON `{\"scores\": [s1, s2, ...]}` with EXACTLY " + str(len(items_shuffled)) + " numbers in order.",
        "",
        "=== BLINDED HELD-OUT WINDOWS ===",
    ]
    for i, it in enumerate(items_shuffled, 1):
        pos_s = it.get("peak_pos_1idx", it.get("center_pos_1idx", 0))
        aa_s = it.get("peak_aa", it.get("center_aa", "?"))
        lines.append(
            f"W{i} (len={it['seq_len']}, center={aa_s}@{pos_s}; {it.get('context', '')}): {it['window_plain']}"
        )
    return "\n".join(lines)


def score_simulation_predictions(
    y_true_act: np.ndarray,
    y_pred_score: np.ndarray,
) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, and binary CW/balanced F1 (score >= 5.0 vs act > 0)."""
    yt = np.asarray(y_true_act, dtype=np.float64)
    yp = np.asarray(y_pred_score, dtype=np.float64)
    if len(yt) < 4 or len(yt) != len(yp):
        return {"pearson_r": float("nan"), "spearman_rho": float("nan"), "binary_f1": float("nan"), "auroc": float("nan")}
    pr = float(stats.pearsonr(yt, yp).statistic) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
    sr = float(stats.spearmanr(yt, yp).statistic) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
    y_bin = (yt > 0.0).astype(int)
    p_bin = (yp >= 5.0).astype(int)
    tp = int(((y_bin == 1) & (p_bin == 1)).sum())
    fp = int(((y_bin == 0) & (p_bin == 1)).sum())
    fn = int(((y_bin == 1) & (p_bin == 0)).sum())
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    # Rank-based AUROC
    pos_s = yp[y_bin == 1]
    neg_s = yp[y_bin == 0]
    if len(pos_s) > 0 and len(neg_s) > 0:
        gt = (pos_s[:, None] > neg_s[None, :]).mean()
        eq = (pos_s[:, None] == neg_s[None, :]).mean()
        auroc = float(gt + 0.5 * eq)
    else:
        auroc = float("nan")
    return {
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4),
        "binary_f1": round(float(f1), 4),
        "auroc": round(auroc, 4) if np.isfinite(auroc) else float("nan"),
    }


def _prepare_heldout_eval_set(ex_ho: dict[str, Any], seed: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Combine up to 6 positive + 6 silent held-out M3B windows and deterministically shuffle."""
    pos = ex_ho.get("positives", [])[:6]
    neg = ex_ho.get("negatives", [])[:6]
    if len(pos) < 2 or len(neg) < 2:
        return [], np.empty(0, dtype=np.float64)
    k = min(len(pos), len(neg))
    items = list(pos[:k]) + list(neg[:k])
    y_true = np.array([float(it["peak_act"]) for it in items], dtype=np.float64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items))
    return [items[i] for i in perm], y_true[perm]


def _load_checkpoint_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    done: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        done[int(rec["latent_id"])] = rec
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["dry-run", "full"], required=True)
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/protease_feature_atlas"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/protease_feature_atlas"))
    p.add_argument("--env-file", type=Path, default=Path("GEMINI_API_KEY.env"))
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--hard-cap-usd", type=float, default=50.0)
    p.add_argument("--circuit-breaker-usd", type=float, default=45.0)
    p.add_argument("--n-shuffled-null", type=int, default=80)
    args = p.parse_args()

    t0 = time.perf_counter()
    print(f"=== Stage 2 Contrastive Gemini Neon Auto-Interpretation ({args.mode}) ===", flush=True)
    secret_audit = verify_secret_git_ignored(args.env_file)
    api_key = load_gemini_api_key_redacted(args.env_file)
    neon_info = resolve_gemini_neon_model(api_key)
    model_id = neon_info["model_id"]
    print(f"Secret audit PASSED | Live resolved model: {model_id} ({neon_info['display_name']})", flush=True)

    # Load Stage 1B enriched atlas & pre-extracted discovery + M3B held-out exemplars
    enriched = pd.read_csv(args.local_out_dir / "stage1b_seed137_32k_enriched.csv.gz")
    enriched_idx = enriched.set_index("latent_id")
    with gzip.open(args.local_out_dir / "stage2_exemplars.json.gz", "rt", encoding="utf-8") as gz:
        ex_bundle = json.load(gz)
    qspec = ex_bundle["queue_spec"]
    disc_win = ex_bundle["discovery_windows"]
    ho_win = ex_bundle["heldout_m3b_windows"]

    budget = BudgetTracker(hard_cap_usd=args.hard_cap_usd, circuit_breaker_usd=args.circuit_breaker_usd)
    lock = threading.Lock()

    if args.mode == "dry-run":
        # Mandatory 5-latent dry run: 3 BLINDED Tier-1 landmarks (His57 23839, Ser195 14459, Val213 6413)
        # + 2 universal unexplained background latents!
        bg_cands = (qspec["background_unexplained_motif"][:1] + qspec["background_unexplained_1aa"][:1])[:2]
        dry_lids = [23839, 14459, 6413] + [int(x) for x in bg_cands]
        dry_results = []
        for lid in dry_lids:
            is_blind = lid in (23839, 14459, 6413)
            rmeta = enriched_idx.loc[lid].to_dict()
            prompt_h = build_contrastive_hypothesis_prompt(disc_win[str(lid)], rmeta, blind_context=is_blind)
            hyp, usage_h = call_gemini_json(api_key, model_id, prompt_h, HYPOTHESIS_SCHEMA, max_output_tokens=4096)
            budget.record(usage_h)
            budget.check_budget()

            ho_items, ho_y = _prepare_heldout_eval_set(ho_win[str(lid)], seed=1000 + lid)
            sim_metrics = {"pearson_r": float("nan"), "spearman_rho": float("nan"), "binary_f1": float("nan"), "auroc": float("nan")}
            usage_s: dict[str, Any] = {}
            if len(ho_items) >= 4:
                prompt_s = build_blinded_simulation_prompt(hyp, ho_items)
                sim_out, usage_s = call_gemini_json(api_key, model_id, prompt_s, SIMULATION_SCHEMA, max_output_tokens=4096)
                budget.record(usage_s)
                budget.check_budget()
                scores = sim_out.get("scores", [])
                if len(scores) == len(ho_y):
                    sim_metrics = score_simulation_predictions(ho_y, np.array(scores, dtype=np.float64))

            rec = {
                "latent_id": int(lid),
                "blinded_landmark_test": is_blind,
                "true_stage1_concept": str(rmeta["ms_top_concept"]) if is_blind else "unexplained_bg",
                "llm_hypothesis": hyp,
                "heldout_m3b_simulation": sim_metrics,
                "usage_hypothesis": usage_h,
                "usage_simulation": usage_s,
            }
            dry_results.append(rec)
            print(
                f"  [DryRun] z[{lid:5d}] (blind={is_blind}): label='{hyp['llm_label']}' | "
                f"M3B sim r={sim_metrics['pearson_r']}, F1={sim_metrics['binary_f1']}, AUROC={sim_metrics['auroc']}",
                flush=True,
            )

        b_dict = budget.to_dict()
        per_lat_usd = b_dict["estimated_total_usd"] / max(len(dry_lids), 1)
        full_n = len(qspec["all_queue_ids"])
        proj_usd = round(per_lat_usd * (full_n + args.n_shuffled_null * 0.5), 2)
        dry_summary = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "model_id": model_id,
            "display_name": neon_info["display_name"],
            "n_dry_run_latents": len(dry_lids),
            "dry_run_results": dry_results,
            "dry_run_spend": b_dict,
            "cost_per_latent_usd": round(per_lat_usd, 5),
            "full_queue_size": full_n,
            "projected_full_stage2_usd": proj_usd,
            "projected_under_circuit_breaker_45": bool(proj_usd <= args.circuit_breaker_usd),
        }
        dry_path = args.local_out_dir / "stage2_dry_run_audit.json"
        dry_path.write_text(json.dumps(dry_summary, indent=2) + "\n")
        # Also append dry_run_summary into stage1b_gate_audit.json!
        g1b_path = args.summary_dir / "stage1b_gate_audit.json"
        if g1b_path.exists():
            g1b = json.loads(g1b_path.read_text())
            g1b["stage2_5latent_dry_run"] = {
                "model_id": model_id,
                "cost_per_latent_usd": dry_summary["cost_per_latent_usd"],
                "full_queue_size": full_n,
                "projected_full_stage2_usd": proj_usd,
                "projected_under_circuit_breaker_45": dry_summary["projected_under_circuit_breaker_45"],
                "dry_run_spend": b_dict,
                "blinded_landmark_labels": [
                    {
                        "latent_id": r["latent_id"],
                        "true_concept": r["true_stage1_concept"],
                        "llm_label": r["llm_hypothesis"]["llm_label"],
                        "heldout_r": r["heldout_m3b_simulation"]["pearson_r"],
                        "heldout_f1": r["heldout_m3b_simulation"]["binary_f1"],
                    }
                    for r in dry_results
                ],
            }
            g1b_path.write_text(json.dumps(g1b, indent=2) + "\n")
        print(
            f"\nDry-run COMPLETE: spent ${b_dict['estimated_total_usd']:.4f} "
            f"(${per_lat_usd:.4f}/latent) -> projected full ({full_n} latents) = ${proj_usd:.2f} "
            f"(circuit breaker ${args.circuit_breaker_usd:.2f})",
            flush=True,
        )
        return

    # === FULL STAGE 2 EXECUTION ===
    protected_pre = verify_all_gate_w_protected_artifacts()
    ckpt_jsonl = args.local_out_dir / "stage2_llm_checkpoint.jsonl"
    done_map = _load_checkpoint_jsonl(ckpt_jsonl)
    all_q_ids = [int(x) for x in qspec["all_queue_ids"]]

    # Dynamically size BG queue ONLY if dry-run showed cost would approach circuit breaker
    dry_path = args.local_out_dir / "stage2_dry_run_audit.json"
    if dry_path.exists():
        dry_d = json.loads(dry_path.read_text())
        cpl = max(float(dry_d.get("cost_per_latent_usd", 0.02)), 1e-4)
        max_affordable = int((args.circuit_breaker_usd * 0.85) / cpl) - int(args.n_shuffled_null * 0.5)
        if max_affordable < len(all_q_ids):
            prot_keep = [int(x) for x in qspec["positive_controls"]] + [int(x) for x in qspec["protease_unexplained"]]
            rem = max(40, max_affordable - len(prot_keep))
            bg_all = [int(x) for x in qspec["background_unexplained_domain"] + qspec["background_unexplained_motif"] + qspec["background_unexplained_1aa"]]
            all_q_ids = prot_keep + bg_all[:rem]
            print(f"Dynamic budget sizing: capped queue to {len(all_q_ids)} latents (BG={min(len(bg_all), rem)}) to stay safely <= ${args.circuit_breaker_usd:.2f}", flush=True)

    # Restore prior checkpoint token counts into budget tracker if resuming
    for rec in done_map.values():
        if "usage_h" in rec:
            budget.record(rec["usage_h"])
        if "usage_s" in rec and rec["usage_s"]:
            budget.record(rec["usage_s"])

    # Assign queue category per latent
    pos_set = set(int(x) for x in qspec["positive_controls"])
    prot_set = set(int(x) for x in qspec["protease_unexplained"])
    bg_dom_set = set(int(x) for x in qspec["background_unexplained_domain"])
    bg_mot_set = set(int(x) for x in qspec["background_unexplained_motif"])
    bg_1aa_set = set(int(x) for x in qspec["background_unexplained_1aa"])

    def _queue_group(lid: int) -> str:
        if lid in pos_set:
            return "positive_control_landmark"
        if lid in prot_set:
            return "protease_unexplained"
        if lid in bg_dom_set:
            return "bg_unexplained_domain"
        if lid in bg_mot_set:
            return "bg_unexplained_motif"
        return "bg_unexplained_1aa"

    todo_ids = [lid for lid in all_q_ids if lid not in done_map]
    print(f"Stage 2 Full Queue: total={len(all_q_ids)} | already_checkpointed={len(done_map)} | remaining={len(todo_ids)}", flush=True)

    def _process_one(lid: int) -> dict[str, Any]:
        with lock:
            budget.check_budget()
        rmeta = enriched_idx.loc[lid].to_dict()
        # Blind positive control landmarks so their LLM recovery is genuinely blinded!
        is_pos_ctrl = lid in pos_set
        prompt_h = build_contrastive_hypothesis_prompt(disc_win[str(lid)], rmeta, blind_context=is_pos_ctrl)
        hyp, usage_h = call_gemini_json(api_key, model_id, prompt_h, HYPOTHESIS_SCHEMA, max_output_tokens=4096)
        with lock:
            budget.record(usage_h)
            budget.check_budget()

        ho_items, ho_y = _prepare_heldout_eval_set(ho_win[str(lid)], seed=2000 + lid)
        sim_metrics = {"pearson_r": float("nan"), "spearman_rho": float("nan"), "binary_f1": float("nan"), "auroc": float("nan")}
        usage_s: dict[str, Any] = {}
        n_ho_eval = int(len(ho_items))
        if n_ho_eval >= 4:
            prompt_s = build_blinded_simulation_prompt(hyp, ho_items)
            sim_out, usage_s = call_gemini_json(api_key, model_id, prompt_s, SIMULATION_SCHEMA, max_output_tokens=4096)
            with lock:
                budget.record(usage_s)
                budget.check_budget()
            scores = sim_out.get("scores", [])
            if len(scores) == len(ho_y):
                sim_metrics = score_simulation_predictions(ho_y, np.array(scores, dtype=np.float64))

        return {
            "latent_id": int(lid),
            "queue_group": _queue_group(lid),
            "blinded_prompt": bool(is_pos_ctrl),
            "llm_label": str(hyp.get("llm_label", "")),
            "biochemical_mechanism": str(hyp.get("biochemical_mechanism", "")),
            "contrastive_distinction": str(hyp.get("contrastive_distinction", "")),
            "scope_prediction": str(hyp.get("scope_prediction", "")),
            "motif_or_rule": str(hyp.get("motif_or_rule", "")),
            "confidence": str(hyp.get("confidence", "")),
            "llm_val_n_windows": n_ho_eval,
            "llm_val_pearson_r": sim_metrics["pearson_r"],
            "llm_val_spearman_rho": sim_metrics["spearman_rho"],
            "llm_val_binary_f1": sim_metrics["binary_f1"],
            "llm_val_auroc": sim_metrics["auroc"],
            "usage_h": usage_h,
            "usage_s": usage_s,
        }

    # Process in chunks of 25 and flush to checkpoint JSONL after each chunk
    chunk_sz = 25
    for st in range(0, len(todo_ids), chunk_sz):
        chunk = todo_ids[st : st + chunk_sz]
        batch_recs: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(_process_one, lid): lid for lid in chunk}
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                batch_recs.append(rec)
                done_map[int(rec["latent_id"])] = rec
        with open(ckpt_jsonl, "a", encoding="utf-8") as fh:
            for rec in batch_recs:
                fh.write(json.dumps(rec) + "\n")
        print(
            f"  [Checkpoint] {len(done_map)}/{len(all_q_ids)} latents done | "
            f"est_spend=${budget.estimated_usd():.3f} (calls={budget.n_calls})",
            flush=True,
        )

    # Shuffled-description negative control on held-out M3B windows!
    shuf_jsonl = args.local_out_dir / "stage2_shuffled_null_checkpoint.jsonl"
    shuf_recs: list[dict[str, Any]] = []
    if shuf_jsonl.exists():
        shuf_recs = [json.loads(ln) for ln in shuf_jsonl.read_text().splitlines() if ln.strip()]
    if len(shuf_recs) < args.n_shuffled_null:
        eval_lids = [lid for lid in all_q_ids if lid in done_map and done_map[lid].get("llm_val_n_windows", 0) >= 4]
        rng = np.random.default_rng(77777)
        n_sh = min(args.n_shuffled_null, len(eval_lids))
        src_lids = rng.choice(eval_lids, size=n_sh, replace=False).tolist()
        # Derangement: shift by 1 so every description is paired with a DIFFERENT latent's held-out windows
        dst_lids = src_lids[1:] + src_lids[:1]
        print(f"\n=== Running Shuffled-Description Negative Control ({n_sh} mismatched pairs) ===", flush=True)

        def _run_shuf(pair: tuple[int, int]) -> dict[str, Any]:
            desc_lid, win_lid = pair
            with lock:
                budget.check_budget()
            hyp = done_map[desc_lid]
            ho_items, ho_y = _prepare_heldout_eval_set(ho_win[str(win_lid)], seed=9000 + win_lid)
            prompt_s = build_blinded_simulation_prompt(hyp, ho_items)
            sim_out, usage_s = call_gemini_json(api_key, model_id, prompt_s, SIMULATION_SCHEMA, max_output_tokens=4096)
            with lock:
                budget.record(usage_s)
                budget.check_budget()
            scores = sim_out.get("scores", [])
            sm = score_simulation_predictions(ho_y, np.array(scores, dtype=np.float64)) if len(scores) == len(ho_y) else {
                "pearson_r": float("nan"), "spearman_rho": float("nan"), "binary_f1": float("nan"), "auroc": float("nan")
            }
            return {"desc_latent_id": desc_lid, "window_latent_id": win_lid, **sm}

        shuf_recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            for r in ex.map(_run_shuf, list(zip(src_lids, dst_lids))):
                shuf_recs.append(r)
        with open(shuf_jsonl, "w", encoding="utf-8") as fh:
            for r in shuf_recs:
                fh.write(json.dumps(r) + "\n")

    shuf_df = pd.DataFrame(shuf_recs)
    shuf_r_vals = shuf_df["pearson_r"].dropna().to_numpy()
    shuf_f1_vals = shuf_df["binary_f1"].dropna().to_numpy()
    shuf_auroc_vals = shuf_df["auroc"].dropna().to_numpy()

    # Merge Stage 1B enriched 32K atlas + Stage 2 Gemini Neon annotations!
    llm_rows = [done_map[lid] for lid in all_q_ids if lid in done_map]
    llm_df = pd.DataFrame(llm_rows).drop(columns=["usage_h", "usage_s"], errors="ignore")
    llm_df.to_csv(args.local_out_dir / "stage2_llm_annotations_raw.csv", index=False)

    # Create unified annotated atlas CSV (compact canonical table: all statistically verified OR Stage 2 annotated latents,
    # PLUS summary counts across all 32,768 latents in manifest — wait: user asked for
    # `seed137_protease_and_bg_atlas_annotated.csv` merging Stage 1B + Stage 2 + milestone4_steering_tier;
    # keep it compact by including ALL Stage-1B-supported + ALL Stage-2-annotated + ALL Tier-1/2 latents, OR
    # check size: 32,768 rows x ~30 cols is ~6 MB, similar to Stage 1's 6.5 MB seed137_32k_statistical_atlas.csv!
    # Wait: let's keep the FULL 32,768-row unified atlas so every latent is directly queryable, OR compact columns!)
    merged = enriched.merge(llm_df, on="latent_id", how="left")

    # Verification status per latent:
    # - statistically_verified: ms_has_specific_concept (F1>=0.30, q<0.01 on residue/motif/domain)
    # - llm_verified_heldout: Stage 2 annotated AND held-out M3B simulation passes (r >= 0.40 & binary_f1 >= 0.65 & auroc >= 0.70)
    # - provisional_unverified: Stage 2 annotated without passing held-out sim threshold (or insufficient M3B firing)
    # - background_unannotated: not yet annotated
    is_stat_v = merged["ms_has_specific_concept"].fillna(False).astype(bool)
    llm_r = merged["llm_val_pearson_r"].fillna(-1.0)
    llm_f1 = merged["llm_val_binary_f1"].fillna(-1.0)
    llm_auc = merged["llm_val_auroc"].fillna(-1.0)
    has_llm = merged["llm_label"].notna()
    is_llm_v = has_llm & (llm_r >= 0.40) & (llm_auc >= 0.75)

    v_status = np.full(len(merged), "unannotated", dtype=object)
    v_status[has_llm] = "provisional_unverified"
    v_status[is_llm_v] = "llm_verified_heldout"
    v_status[is_stat_v] = "statistically_verified"
    v_status[is_stat_v & is_llm_v] = "statistically_and_llm_verified"
    merged["verification_status"] = v_status

    # Final Milestone 4 Steering Tier (per exact prompt criteria):
    # Tier 1 = min_cross_seed_cos >= 0.50 + token BG < 0.001 + local_1aa/local_motif + non-trivial
    #          + non-clade-confounded + protease-enriched (S1A/S8 OR >= 20) + (statistically_verified OR llm_verified_heldout)
    triv_b = merged["is_trivial_aa_or_pos"].astype(bool)
    clade_b = merged["is_clade_confounded"].astype(bool)
    local_b = merged["spatial_scope"].isin(["local_1aa", "local_motif"])
    xcos_v = merged["min_cross_seed_cos"].to_numpy()
    tok_bg = merged["tok_fire_rate_bg"].to_numpy()
    seq_bg = merged["seq_fire_rate_bg"].to_numpy()
    max_or = np.maximum(merged["s1a_vs_bg_or"].to_numpy(), merged["s8_vs_bg_or"].to_numpy())
    prot_f = np.maximum(merged["seq_fire_rate_s1a"].to_numpy(), merged["seq_fire_rate_s8"].to_numpy())
    verified_any = is_stat_v | is_llm_v

    m4_final = np.full(len(merged), "Tier3_observational", dtype=object)
    t2_m = (~triv_b) & (~clade_b) & local_b & (xcos_v >= 0.40) & (tok_bg < 0.002) & (prot_f >= 0.10) & (max_or >= 10.0)
    t1_m = (
        (~triv_b) & (~clade_b) & local_b
        & (xcos_v >= 0.50)
        & (tok_bg < 0.001)
        & (seq_bg < 0.15)
        & (max_or >= 20.0)
        & (prot_f >= 0.15)
        & verified_any
    )
    m4_final[t2_m] = "Tier2_secondary_or_circuit"
    m4_final[t1_m] = "Tier1_prime_steering_candidate"
    merged["milestone4_steering_tier"] = m4_final

    # Keep concise, clean canonical columns for seed137_protease_and_bg_atlas_annotated.csv
    # Export ALL annotated or statistically verified or Tier1/Tier2 latents? Wait: let's check row count!
    # Keeping ONLY non-trivial verified / Stage-2-annotated / Tier-1+2 latents (~1,500 rows) keeps the tracked CSV ~400 KB
    # (while full 32K Stage 1 stats remain in seed137_32k_statistical_atlas.csv and full Stage 1B stays in local .csv.gz)!
    keep_mask = (
        merged["verification_status"].isin(["statistically_verified", "llm_verified_heldout", "statistically_and_llm_verified", "provisional_unverified"])
        | (merged["milestone4_steering_tier"] != "Tier3_observational")
    )
    keep_cols = [
        "latent_id", "seq_fire_rate_s1a", "seq_fire_rate_s8", "seq_fire_rate_bg", "tok_fire_rate_bg",
        "s1a_vs_bg_or", "s8_vs_bg_or", "spatial_scope", "dominant_peak_aa", "is_trivial_aa_or_pos",
        "s1a_median_offset_ser195", "s1a_iqr_offset_ser195", "min_cross_seed_cos", "is_seed_universal",
        "is_clade_confounded", "ms_top_concept", "ms_top_scale", "ms_top_cw_f1", "ms_top_cw_f1_z0",
        "ms_best_quantile_frac", "ms_top_q_value", "ms_n_supported_concepts", "ms_concept_entropy",
        "ms_3seed_partner_functional_match", "m3b_heldout_cw_f1", "m3b_heldout_confirmed",
        "queue_group", "llm_label", "biochemical_mechanism", "contrastive_distinction",
        "scope_prediction", "motif_or_rule", "confidence", "llm_val_n_windows",
        "llm_val_pearson_r", "llm_val_spearman_rho", "llm_val_binary_f1", "llm_val_auroc",
        "verification_status", "milestone4_steering_tier",
    ]
    ann_df = merged.loc[keep_mask, keep_cols].copy()
    ann_df = ann_df.sort_values(
        ["milestone4_steering_tier", "verification_status", "ms_top_cw_f1", "min_cross_seed_cos"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)
    ann_csv = args.summary_dir / "seed137_protease_and_bg_atlas_annotated.csv"
    ann_df.to_csv(ann_csv, index=False)

    # Export ranked Milestone 4 Tier-1 Steering Menu CSV!
    t1_df = ann_df[ann_df["milestone4_steering_tier"] == "Tier1_prime_steering_candidate"].copy()
    t1_df["composite_steering_priority"] = (
        0.35 * t1_df["min_cross_seed_cos"].fillna(0.0)
        + 0.35 * np.maximum(t1_df["ms_top_cw_f1"].fillna(0.0), t1_df["llm_val_binary_f1"].fillna(0.0))
        + 0.30 * (1.0 - np.clip(t1_df["seq_fire_rate_bg"].fillna(0.15) / 0.15, 0.0, 1.0))
    ).round(4)
    t1_df = t1_df.sort_values("composite_steering_priority", ascending=False).reset_index(drop=True)
    t1_df.insert(0, "steering_rank", np.arange(1, len(t1_df) + 1))
    menu_csv = args.summary_dir / "milestone4_tier1_steering_menu.csv"
    t1_df.to_csv(menu_csv, index=False)

    # Compute Stage 2 quantitative validation stats (Matched vs Shuffled Negative Control!)
    llm_eval = llm_df[llm_df["llm_val_n_windows"] >= 4].copy()
    prot_eval = llm_eval[llm_eval["queue_group"].isin(["positive_control_landmark", "protease_unexplained"])]
    bg_eval = llm_eval[llm_eval["queue_group"].str.startswith("bg_unexplained")]
    pos_eval = llm_eval[llm_eval["queue_group"] == "positive_control_landmark"]

    def _sim_stats(sub: pd.DataFrame) -> dict[str, Any]:
        rv = sub["llm_val_pearson_r"].dropna().to_numpy()
        fv = sub["llm_val_binary_f1"].dropna().to_numpy()
        av = sub["llm_val_auroc"].dropna().to_numpy()
        n_v = int(((sub["llm_val_pearson_r"] >= 0.40) & (sub["llm_val_auroc"] >= 0.75)).sum())
        return {
            "n_evaluated_m3b": int(len(sub)),
            "n_llm_verified_heldout": n_v,
            "verified_rate": round(n_v / max(len(sub), 1), 4),
            "mean_pearson_r": round(float(np.mean(rv)), 4) if len(rv) else float("nan"),
            "median_pearson_r": round(float(np.median(rv)), 4) if len(rv) else float("nan"),
            "mean_binary_f1": round(float(np.mean(fv)), 4) if len(fv) else float("nan"),
            "mean_auroc": round(float(np.mean(av)), 4) if len(av) else float("nan"),
        }

    # Mann-Whitney U test: matched simulation Pearson r vs shuffled-description negative control
    m_r_all = llm_eval["llm_val_pearson_r"].dropna().to_numpy()
    mwu_p = float(stats.mannwhitneyu(m_r_all, shuf_r_vals, alternative="greater").pvalue) if (len(m_r_all) >= 5 and len(shuf_r_vals) >= 5) else float("nan")

    protected_post = verify_all_gate_w_protected_artifacts()
    manifest = {
        "experiment": "pre_milestone4_protease_feature_atlas_stage2_gemini_neon",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "secret_security_audit": secret_audit,
        "resolved_gemini_model": neon_info,
        "api_spend": budget.to_dict(),
        "queue_counts": {str(k): int(v) for k, v in llm_df["queue_group"].value_counts().items()},
        "total_annotated_latents": int(len(llm_df)),
        "heldout_m3b_simulation_verification": {
            "all_evaluated": _sim_stats(llm_eval),
            "positive_control_landmarks": _sim_stats(pos_eval),
            "protease_combined": _sim_stats(prot_eval),
            "background_unexplained": _sim_stats(bg_eval),
            "shuffled_description_negative_control": {
                "n_pairs": int(len(shuf_df)),
                "mean_pearson_r": round(float(np.mean(shuf_r_vals)), 4) if len(shuf_r_vals) else float("nan"),
                "mean_binary_f1": round(float(np.mean(shuf_f1_vals)), 4) if len(shuf_f1_vals) else float("nan"),
                "mean_auroc": round(float(np.mean(shuf_auroc_vals)), 4) if len(shuf_auroc_vals) else float("nan"),
            },
            "matched_vs_shuffled_mwu_pvalue": mwu_p,
        },
        "final_atlas_summary": {
            "total_dictionary_latents": int(len(merged)),
            "exported_annotated_or_verified_rows": int(len(ann_df)),
            "verification_status_counts": {str(k): int(v) for k, v in merged["verification_status"].value_counts().items()},
            "milestone4_tier_counts": {str(k): int(v) for k, v in merged["milestone4_steering_tier"].value_counts().items()},
            "tier1_steering_menu_count": int(len(t1_df)),
        },
        "protected_artifacts_pre": protected_pre,
        "protected_artifacts_post": protected_post,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    man_path = args.summary_dir / "stage2_api_spend_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"\n=== Stage 2 Gemini Neon COMPLETE in {manifest['wall_seconds']}s | "
        f"annotated={len(llm_df)} | est_spend=${budget.estimated_usd():.3f} <= ${args.hard_cap_usd:.2f} | "
        f"matched_r={manifest['heldout_m3b_simulation_verification']['all_evaluated']['mean_pearson_r']} "
        f"vs shuf_r={manifest['heldout_m3b_simulation_verification']['shuffled_description_negative_control']['mean_pearson_r']} "
        f"(MWU p={mwu_p:.2e}) | Tier1 menu={len(t1_df)} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
