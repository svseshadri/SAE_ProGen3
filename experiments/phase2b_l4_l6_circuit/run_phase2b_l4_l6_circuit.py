"""Phase 2B — Balanced L4 -> L6 Causal Attribution & Dual-Layer (L4 + L6) Cutpoint 2 Synergy Sweep.

Stage 1 (Balanced L4 -> L6 Causal Attribution):
  Constructs a class-balanced M3B S1A panel (12 D189 Trypsin vs. 12 S/G/M/A189 Chymotrypsin,
  zero overlap with s1a70_val / reserved final_cohort.csv) and runs teacher-forced Layer 4
  interventions (+/-4*sigma_active across Cutpoint 2 pos 184-195) on 40 balanced Phase 2A
  Layer 4 candidates to measure causal transfer onto the Layer 6 S1-pocket cluster
  (z[4021], z[13078], z[21821], z[17315]) and direct teacher-forced delta-logit at pos 189.
  Selects the top k=4 sign-consistent Layer 4 drivers to form `v_L4_pocket` + `v_orth_L4`.

Stage 2 (2 x 2 Dual-Layer L4 + L6 Synergy Sweep):
  Runs strict B=1 KV-cache generation at Cutpoint 2 (before pos 184, +40 AA, decay_tau=8)
  on the 12 zero-overlap M3B S1A backbones comparing:
    - Baseline (0, 0)
    - L4-only (+/-4, +/-6 * sigma_L4_ref) + Orth L4
    - L6-only (+/-6 * sigma_L6_ref) + Orth L6
    - L4 + L6 combined (+/-3, +/-4, +/-5 per layer) + Orth L4 + Orth L6

Decision Gate:
  PASS (eligible for final_cohort.csv confirmation) only if at least one dual-layer dose
  clears strict directional p_base < 0.01 AND p_orth < 0.01 on aligned D189 or S/G/M/A189
  with |delta_suffix_nll| < 0.40 and degeneracy < 5%.
"""
from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import fisher_exact

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    ProGen3MultiLayerSteeringHooks,
    make_composite_subspace_vectors,
    verify_hook_boundary_equivalence,
)
from experiments.phase2a_l4_sae.run_phase2a_l4_sae import (
    PROGEN3_MODEL_ID,
    PROGEN3_REVISION,
    PROSPECTIVE_DIR,
    S1A70_VAL_CSV,
    _align_p00760_anchors,
)
from topk_sae.models.in_distribution_training import verify_split_disjointness
from topk_sae.models.production_mix_training import verify_all_protected_artifacts_untouched


SUMMARY_DIR = Path("results/summaries/phase2b_l4_l6_circuit")
LOCAL_RAW_DIR = Path("results/20261226/phase2b_l4_l6_circuit")
PDB_CACHE_DIR = Path("results/20261224/pre_milestone4/pdb_cache")
GATE_F_MANIFEST = Path("results/summaries/milestone4_gate_f/experiment_manifest_gate_f.json")

L4_CKPT = Path("results/20261226/phase2a_l4_sae/l4_s1a10_fullseq_auxk_seed137/milestone_268435456.pt")
L4_NORM = Path("results/20261226/phase2a_l4_sae/l4_s1a10_fullseq_auxk_seed137/l4_norm_stats.pt")
L4_SIGMA = Path("results/20261226/phase2a_l4_sae/l4_s1a10_fullseq_auxk_seed137/l4_latent_sigma_active.pt")
L4_CANDS_CSV = Path("results/summaries/phase2a_l4_sae/l4_m3b_s1a_top_candidates.csv")
L4_SCREEN_NPZ = Path("results/20261226/phase2a_l4_sae/l4_m3b_screen_arrays.npz")

L6_CLUSTER_LIDS = [4021, 13078, 21821, 17315]
L6_CLUSTER_SIGNS = [1.0, 1.0, 1.0, 1.0]
L6_ORTH_SEED = 94021
L4_ORTH_SEED = 94024
MAX_NEW = 40
DECAY_TAU = 8.0

_W_STATE: dict[str, Any] = {}


def build_balanced_m3b_panel(seed: int = 137) -> list[dict[str, Any]]:
    """Build class-balanced 12 D189 vs. 12 S/G/M/A189 panel from zero-overlap M3B S1A."""
    df_s1a = pd.read_csv(PROSPECTIVE_DIR / "prospective_s1a.csv")
    val_accs = set(pd.read_csv(S1A70_VAL_CSV, usecols=["accession"])["accession"])
    if len(val_accs & set(df_s1a["accession"])) != 0:
        raise RuntimeError("prospective_s1a overlaps s1a70_val / reserved cohort!")

    d_list: list[dict[str, Any]] = []
    chym_list: list[dict[str, Any]] = []
    for _, row in df_s1a.iterrows():
        anc = _align_p00760_anchors(row["sequence"])
        if anc is None:
            continue
        rec = {
            "accession": str(row["accession"]),
            "sequence": str(row["sequence"]),
            "pos_184": int(anc["pos_184"]),
            "pos_189": int(anc["pos_189"]),
            "pos_195": int(anc["pos_195"]),
            "aa_189": str(anc["aa_189"]),
            "is_d189": bool(anc["aa_189"] == "D"),
        }
        if anc["aa_189"] == "D":
            d_list.append(rec)
        elif anc["aa_189"] in {"S", "G", "M", "A"}:
            chym_list.append(rec)

    n_chym = len(chym_list)
    if n_chym < 12 or len(d_list) < 12:
        raise RuntimeError(f"Insufficient balanced panel support: D189={len(d_list)}, Chym189={n_chym}")
    rng = np.random.default_rng(seed)
    d_idx = np.sort(rng.choice(len(d_list), size=n_chym, replace=False))
    panel = [d_list[int(i)] for i in d_idx] + chym_list
    return panel


def select_balanced_l4_candidates(n_total: int = 40) -> list[dict[str, Any]]:
    """Select 40 balanced Layer 4 candidates: S1A-selective + Chym-enriched + D189-enriched."""
    cands_df = pd.read_csv(L4_CANDS_CSV)
    arr = np.load(L4_SCREEN_NPZ)
    d189_r = arr["d189_r"]
    d189_q = arr["d189_q"]
    s1a_auroc = arr["s1a_auroc"]

    chosen: list[dict[str, Any]] = []
    seen: set[int] = set()

    # 1. Top 15 S1A-selective from Phase 2A CSV
    for _, row in cands_df[cands_df["selection_category"] == "top_s1a_selective"].head(15).iterrows():
        lid = int(row["latent_id"])
        if lid not in seen:
            chosen.append({"latent_id": lid, "pool_source": "top_s1a_selective"})
            seen.add(lid)

    # 2. Top 15 S/G/M/A189-enriched (negative r) from Phase 2A CSV
    for _, row in cands_df[cands_df["selection_category"] == "top_tryp_vs_chym_active_site"].head(15).iterrows():
        lid = int(row["latent_id"])
        if lid not in seen:
            chosen.append({"latent_id": lid, "pool_source": "top_sgma189_chym"})
            seen.add(lid)

    # 3. Top 10 D189-enriched (positive r > 0) from full M3B screen arrays
    pos_score = np.where(np.isfinite(d189_r) & (d189_r > 0), d189_r, -1.0)
    pos_order = np.argsort(-pos_score)
    for lid_np in pos_order:
        lid = int(lid_np)
        if lid not in seen and pos_score[lid] > 0:
            chosen.append({"latent_id": lid, "pool_source": "top_d189_trypsin"})
            seen.add(lid)
        if len(chosen) >= n_total:
            break

    # Annotate with screen stats
    for rec in chosen:
        lid = rec["latent_id"]
        rec["m3b_s1a_auroc"] = float(s1a_auroc[lid])
        rec["m3b_d189_r"] = float(d189_r[lid])
        rec["m3b_d189_q"] = float(d189_q[lid])
    return chosen


@torch.inference_mode()
def run_stage1_attribution(device: str, smoke_test: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 1: Balanced teacher-forced L4 -> L6 causal attribution across 40 Layer 4 candidates."""
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import M2B_CKPTS, M2B_SHARED_NORM
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM
    from topk_sae.models.screening_sae import build_screening_sae

    print("=== Phase 2B Stage 1: Balanced L4 -> L6 Causal Attribution ===", flush=True)
    dev = torch.device(device)
    model = ProGen3ForCausalLM.from_pretrained(
        PROGEN3_MODEL_ID, revision=PROGEN3_REVISION, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(dev).eval().requires_grad_(False)
    preparer = ProGen3BatchPreparer()

    # Load Layer 4 SAE, norm, sigma_active
    ck4 = torch.load(L4_CKPT, map_location="cpu", weights_only=False)
    sae4 = build_screening_sae(ck4["config"]).to(dev).eval()
    sae4.load_state_dict(ck4["model_state_dict"])
    norm4 = torch.load(L4_NORM, map_location="cpu", weights_only=False)
    mu4 = norm4["input_mean"].to(dev, dtype=torch.float32)
    sd4 = norm4["input_std"].to(dev, dtype=torch.float32)
    sig4_obj = torch.load(L4_SIGMA, map_location="cpu", weights_only=False)
    sig4_vec = sig4_obj["combined_val_512"]["sigma_active"].float().numpy()

    # Load Layer 6 SAE, norm, sigma_active
    ck6 = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae6 = build_screening_sae(ck6["config"]).to(dev).eval()
    sae6.load_state_dict(ck6["model_state_dict"])
    norm6 = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu6 = norm6["mean"].to(dev, dtype=torch.float32)
    sd6 = norm6["std"].to(dev, dtype=torch.float32)

    gf_man = json.loads(GATE_F_MANIFEST.read_text())
    l6_sigmas = np.array([float(gf_man["empirical_sigma_active_m3b_s1a"][str(lid)]) for lid in L6_CLUSTER_LIDS], dtype=np.float64)
    l6_signs = np.array(L6_CLUSTER_SIGNS, dtype=np.float64)

    panel = build_balanced_m3b_panel(seed=137)
    candidates = select_balanced_l4_candidates(n_total=40)
    if smoke_test:
        panel = panel[:2] + panel[12:14]
        candidates = candidates[:6]

    # Token IDs for D vs {S, G, M, A}
    tok = preparer.tokenizer
    id_d = int(tok.token_to_id("D"))
    ids_sgma = [int(tok.token_to_id(aa)) for aa in ("S", "G", "M", "A")]

    # Precompute baseline L6 activations and pos-189 logits for every protein in the balanced panel
    baselines: list[dict[str, Any]] = []
    for rec in panel:
        batch = preparer.get_batch_kwargs([rec["sequence"]], device=dev, reverse=False)
        out = model(**batch, return_dict=True, output_hidden_states=True, use_cache=False)
        h6 = out.hidden_states[6][0]  # [L+4, 384]
        win_lo, win_hi = rec["pos_184"] + 2, rec["pos_195"] + 2
        x6_win = (h6[win_lo : win_hi + 1].float() - mu6) / sd6
        z6_win = sae6(x6_win)["z"]  # [W, 32768]
        z6_base = z6_win[:, L6_CLUSTER_LIDS].mean(dim=0).cpu().numpy().astype(np.float64)

        # Logit predicting pos_189 (at token index pos_189 + 2, predicted by index pos_189 + 1)
        lg189 = out.logits[0, rec["pos_189"] + 1].float()
        logit_diff_base = float(lg189[id_d].item() - torch.mean(lg189[ids_sgma]).item())

        baselines.append(
            {
                "rec": rec,
                "batch": batch,
                "win_lo": win_lo,
                "win_hi": win_hi,
                "steer_pos": set(range(win_lo, win_hi + 1)),
                "z6_base": z6_base,
                "logit_diff_base": logit_diff_base,
            }
        )

    # Verify live boundary equivalence at both hidden_index=4 and hidden_index=6
    b4_diff = verify_hook_boundary_equivalence(model, baselines[0]["batch"], hidden_index=4)
    b6_diff = verify_hook_boundary_equivalence(model, baselines[0]["batch"], hidden_index=6)
    if b4_diff > 1e-6 or b6_diff > 1e-6:
        raise RuntimeError(f"Hook boundary equivalence failed: L4={b4_diff}, L6={b6_diff}")

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ci, cand in enumerate(candidates):
        lid = int(cand["latent_id"])
        sigma_j = float(sig4_vec[lid])
        if sigma_j <= 1e-6:
            sigma_j = 0.35

        dz6_pos_list, dz6_neg_list = [], []
        dlogit_pos_list, dlogit_neg_list = [], []

        for sign_val, dz_acc, dl_acc in [(+4.0, dz6_pos_list, dlogit_pos_list), (-4.0, dz6_neg_list, dlogit_neg_list)]:
            dose_raw = float(sign_val * sigma_j)
            for b in baselines:
                hcfg = AdditiveSteeringConfig(
                    hidden_index=4,
                    feature_ids=[lid],
                    mode="impulse_direction",
                    dose=dose_raw,
                    target_positions=b["steer_pos"],
                )
                with ProGen3AdditiveSteeringHook(model, sae4, hcfg, input_mean=mu4, input_std=sd4):
                    out = model(**b["batch"], return_dict=True, output_hidden_states=True, use_cache=False)
                h6 = out.hidden_states[6][0]
                x6_win = (h6[b["win_lo"] : b["win_hi"] + 1].float() - mu6) / sd6
                z6_win = sae6(x6_win)["z"]
                z6_val = z6_win[:, L6_CLUSTER_LIDS].mean(dim=0).cpu().numpy().astype(np.float64)
                dz_acc.append(z6_val - b["z6_base"])

                lg189 = out.logits[0, b["rec"]["pos_189"] + 1].float()
                ld = float(lg189[id_d].item() - torch.mean(lg189[ids_sgma]).item())
                dl_acc.append(ld - b["logit_diff_base"])

        dz6_pos = np.mean(dz6_pos_list, axis=0)  # [4]
        dz6_neg = np.mean(dz6_neg_list, axis=0)  # [4]
        comp_pos = float(np.mean(l6_signs * (dz6_pos / l6_sigmas)))
        comp_neg = float(np.mean(l6_signs * (dz6_neg / l6_sigmas)))
        transfer_antisym = 0.5 * (comp_pos - comp_neg)
        sign_consistent = bool((comp_pos * comp_neg) < 0.0)

        dl_pos = float(np.mean(dlogit_pos_list))
        dl_neg = float(np.mean(dlogit_neg_list))
        dl_antisym = 0.5 * (dl_pos - dl_neg)

        rows.append(
            {
                "latent_id": lid,
                "pool_source": cand["pool_source"],
                "m3b_s1a_auroc": cand["m3b_s1a_auroc"],
                "m3b_d189_r": cand["m3b_d189_r"],
                "m3b_d189_q": cand["m3b_d189_q"],
                "val512_sigma_active": sigma_j,
                "dz_l6_4021_pos4": float(dz6_pos[0]),
                "dz_l6_13078_pos4": float(dz6_pos[1]),
                "dz_l6_21821_pos4": float(dz6_pos[2]),
                "dz_l6_17315_pos4": float(dz6_pos[3]),
                "dz_l6_4021_neg4": float(dz6_neg[0]),
                "dz_l6_13078_neg4": float(dz6_neg[1]),
                "dz_l6_21821_neg4": float(dz6_neg[2]),
                "dz_l6_17315_neg4": float(dz6_neg[3]),
                "l6_composite_pos4_sigma": comp_pos,
                "l6_composite_neg4_sigma": comp_neg,
                "l4_to_l6_transfer_antisym": transfer_antisym,
                "abs_l4_to_l6_transfer": abs(transfer_antisym),
                "sign_consistent_pos_vs_neg": sign_consistent,
                "trypsin_aligned_sign": 1.0 if transfer_antisym >= 0 else -1.0,
                "dlogit_d189_minus_sgma_pos4": dl_pos,
                "dlogit_d189_minus_sgma_neg4": dl_neg,
                "dlogit_d189_minus_sgma_antisym": dl_antisym,
            }
        )
        if (ci + 1) % 10 == 0 or (ci + 1) == len(candidates):
            print(f"[Stage 1] {ci+1}/{len(candidates)} L4 candidates attributed ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_attr = pd.DataFrame(rows).sort_values("abs_l4_to_l6_transfer", ascending=False).reset_index(drop=True)
    df_attr["attribution_rank"] = np.arange(1, len(df_attr) + 1)

    # Select top k=4 sign-consistent drivers (fallback to top 4 overall if fewer than 4 sign-consistent)
    sc_df = df_attr[df_attr["sign_consistent_pos_vs_neg"]]
    top4 = sc_df.head(4) if len(sc_df) >= 4 else df_attr.head(4)
    selected_lids = [int(x) for x in top4["latent_id"].tolist()]
    selected_signs = [float(x) for x in top4["trypsin_aligned_sign"].tolist()]
    selected_sigmas = [float(x) for x in top4["val512_sigma_active"].tolist()]
    sigma_l4_ref = float(np.median(selected_sigmas))

    df_attr["selected_for_stage2"] = df_attr["latent_id"].isin(selected_lids)

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SUMMARY_DIR / "l4_to_l6_attribution.csv"
    df_attr.to_csv(out_csv, index=False)
    print(
        f"Stage 1 COMPLETE: selected top-4 L4 drivers={selected_lids}, signs={selected_signs}, "
        f"sigma_L4_ref={sigma_l4_ref:.4f} -> {out_csv}",
        flush=True,
    )

    meta = {
        "n_panel_total": int(len(panel)),
        "n_panel_d189": int(sum(1 for r in panel if r["is_d189"])),
        "n_panel_sgma189": int(sum(1 for r in panel if not r["is_d189"])),
        "n_candidates_evaluated": int(len(df_attr)),
        "selected_l4_drivers": selected_lids,
        "selected_l4_signs": selected_signs,
        "selected_l4_sigmas": selected_sigmas,
        "sigma_l4_ref": sigma_l4_ref,
        "hook_boundary_l4_max_abs_diff": b4_diff,
        "hook_boundary_l6_max_abs_diff": b6_diff,
    }
    del model, sae4, sae6
    torch.cuda.empty_cache()
    return df_attr, meta


@torch.inference_mode()
def generate_b1_samples_multilayer(
    model: Any,
    preparer: Any,
    prompt_seq: str,
    max_new: int,
    n_samples: int,
    base_seed: int,
    hooks: ProGen3MultiLayerSteeringHooks | None,
    device: torch.device,
    temperature: float = 0.8,
    top_p: float = 0.95,
    do_sample: bool = True,
) -> tuple[list[str], list[list[int]]]:
    """Strict B=1 KV-cache generation supporting simultaneous multi-layer hooks."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import _clone_cache, _sample_top_p

    gk = {k: v.to(device) for k, v in preparer.get_generation_kwargs(prompt_seq, False).items()}
    eos_id = int(preparer.tokenizer.token_to_id("<eos>"))
    p_len = int(gk["input_ids"].shape[1])

    if hooks is not None:
        with hooks:
            prefill = model(
                input_ids=gk["input_ids"],
                position_ids=gk["position_ids"],
                sequence_ids=gk["sequence_ids"],
                use_cache=True,
                return_dict=True,
            )
            base_kv = prefill.past_key_values
            first_logits = prefill.logits[:, -1, :]

            decoded: list[str] = []
            token_lists: list[list[int]] = []
            for s_idx in range(n_samples):
                gen = torch.Generator(device=device).manual_seed(int(base_seed + s_idx * 1009))
                kv = _clone_cache(base_kv)
                hooks.set_step_offset(p_len)
                logits_t = first_logits
                gen_ids: list[int] = []
                for step in range(max_new):
                    if do_sample:
                        nxt = _sample_top_p(logits_t, temperature, top_p, gen)
                    else:
                        nxt = logits_t.argmax(dim=-1, keepdim=True)
                    tid = int(nxt.item())
                    gen_ids.append(tid)
                    if tid == eos_id:
                        break
                    pos_t = torch.tensor([[p_len + step]], dtype=torch.long, device=device)
                    seq_t = torch.zeros((1, 1), dtype=torch.long, device=device)
                    out = model(
                        input_ids=nxt,
                        position_ids=pos_t,
                        sequence_ids=seq_t,
                        past_key_values=kv,
                        use_cache=True,
                        return_dict=True,
                    )
                    kv = out.past_key_values
                    logits_t = out.logits[:, -1, :]
                token_lists.append(gen_ids)
                decoded.append(preparer.tokenizer.decode(gen_ids, skip_special_tokens=True))
            return decoded, token_lists
    else:
        prefill = model(
            input_ids=gk["input_ids"],
            position_ids=gk["position_ids"],
            sequence_ids=gk["sequence_ids"],
            use_cache=True,
            return_dict=True,
        )
        base_kv = prefill.past_key_values
        first_logits = prefill.logits[:, -1, :]
        decoded = []
        token_lists = []
        for s_idx in range(n_samples):
            gen = torch.Generator(device=device).manual_seed(int(base_seed + s_idx * 1009))
            kv = _clone_cache(base_kv)
            logits_t = first_logits
            gen_ids = []
            for step in range(max_new):
                if do_sample:
                    nxt = _sample_top_p(logits_t, temperature, top_p, gen)
                else:
                    nxt = logits_t.argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                gen_ids.append(tid)
                if tid == eos_id:
                    break
                pos_t = torch.tensor([[p_len + step]], dtype=torch.long, device=device)
                seq_t = torch.zeros((1, 1), dtype=torch.long, device=device)
                out = model(
                    input_ids=nxt,
                    position_ids=pos_t,
                    sequence_ids=seq_t,
                    past_key_values=kv,
                    use_cache=True,
                    return_dict=True,
                )
                kv = out.past_key_values
                logits_t = out.logits[:, -1, :]
            token_lists.append(gen_ids)
            decoded.append(preparer.tokenizer.decode(gen_ids, skip_special_tokens=True))
        return decoded, token_lists


@torch.inference_mode()
def verify_dual_layer_zero_delta_invariants(
    device: str,
    prompt_seq: str,
    l4_lids: list[int],
) -> dict[str, Any]:
    """Verify bit-exact delta_z_L4 == 0 & delta_z_L6 == 0 invariance vs. model.generate."""
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import M2B_CKPTS, M2B_SHARED_NORM
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM
    from topk_sae.models.screening_sae import build_screening_sae

    dev = torch.device(device)
    model = ProGen3ForCausalLM.from_pretrained(
        PROGEN3_MODEL_ID, revision=PROGEN3_REVISION, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(dev).eval().requires_grad_(False)
    preparer = ProGen3BatchPreparer()

    ck4 = torch.load(L4_CKPT, map_location="cpu", weights_only=False)
    sae4 = build_screening_sae(ck4["config"]).to(dev).eval()
    sae4.load_state_dict(ck4["model_state_dict"])
    norm4 = torch.load(L4_NORM, map_location="cpu", weights_only=False)
    mu4, sd4 = norm4["input_mean"].to(dev, dtype=torch.float32), norm4["input_std"].to(dev, dtype=torch.float32)

    ck6 = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae6 = build_screening_sae(ck6["config"]).to(dev).eval()
    sae6.load_state_dict(ck6["model_state_dict"])
    norm6 = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu6, sd6 = norm6["mean"].to(dev, dtype=torch.float32), norm6["std"].to(dev, dtype=torch.float32)

    gk = {k: v.to(dev) for k, v in preparer.get_generation_kwargs(prompt_seq, False).items()}
    # 1. Reference greedy model.generate
    hf_out = model.generate(**gk, max_new_tokens=16, do_sample=False, use_cache=True)
    hf_new = hf_out[0, gk["input_ids"].shape[1] :].cpu().tolist()

    # 2. Greedy generation with simultaneous L4 + L6 noop_identity hooks
    h4 = ProGen3AdditiveSteeringHook(
        model, sae4, AdditiveSteeringConfig(hidden_index=4, feature_ids=l4_lids, mode="noop_identity", dose=0.0), mu4, sd4
    )
    h6 = ProGen3AdditiveSteeringHook(
        model, sae6, AdditiveSteeringConfig(hidden_index=6, feature_ids=L6_CLUSTER_LIDS, mode="noop_identity", dose=0.0), mu6, sd6
    )
    multi = ProGen3MultiLayerSteeringHooks([h4, h6])
    _, hook_toks = generate_b1_samples_multilayer(
        model, preparer, prompt_seq, max_new=16, n_samples=1, base_seed=42, hooks=multi, device=dev, do_sample=False
    )
    s_sum = multi.summary()
    if hook_toks[0] != hf_new:
        raise RuntimeError(f"Dual-layer zero-delta greedy mismatch vs model.generate: {hook_toks[0]} != {hf_new}")
    if s_sum["max_abs_delta_z"] != 0.0 or s_sum["max_abs_delta_h"] != 0.0:
        raise RuntimeError(f"Non-zero dual-layer delta in noop_identity: {s_sum}")

    del model, sae4, sae6
    torch.cuda.empty_cache()
    return {
        "dual_layer_zero_delta_exact_match_vs_hf_generate": True,
        "hidden_indices_verified": s_sum["hidden_indices"],
        "max_abs_delta_z": float(s_sum["max_abs_delta_z"]),
        "max_abs_delta_h": float(s_sum["max_abs_delta_h"]),
    }


def _init_stage2_worker(
    device_str: str,
    l4_lids: list[int],
    l4_signs: list[float],
) -> None:
    """Initialize one strictly B=1 ProGen-3 + L4/L6 SAE worker for Stage 2."""
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import M2B_CKPTS, M2B_SHARED_NORM
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM
    from topk_sae.models.screening_sae import build_screening_sae

    dev = torch.device(device_str)
    model = ProGen3ForCausalLM.from_pretrained(
        PROGEN3_MODEL_ID, revision=PROGEN3_REVISION, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(dev).eval().requires_grad_(False)
    preparer = ProGen3BatchPreparer()

    ck4 = torch.load(L4_CKPT, map_location="cpu", weights_only=False)
    sae4 = build_screening_sae(ck4["config"]).to(dev).eval()
    sae4.load_state_dict(ck4["model_state_dict"])
    norm4 = torch.load(L4_NORM, map_location="cpu", weights_only=False)
    mu4, sd4 = norm4["input_mean"].to(dev, dtype=torch.float32), norm4["input_std"].to(dev, dtype=torch.float32)

    ck6 = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
    sae6 = build_screening_sae(ck6["config"]).to(dev).eval()
    sae6.load_state_dict(ck6["model_state_dict"])
    norm6 = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    mu6, sd6 = norm6["mean"].to(dev, dtype=torch.float32), norm6["std"].to(dev, dtype=torch.float32)

    v_l4, v_orth_l4 = make_composite_subspace_vectors(
        w_dec=sae4.decoder.weight.detach().float(),
        feature_ids=l4_lids,
        signs=l4_signs,
        input_std=sd4,
        orth_seed=L4_ORTH_SEED,
    )
    v_l6, v_orth_l6 = make_composite_subspace_vectors(
        w_dec=sae6.decoder.weight.detach().float(),
        feature_ids=L6_CLUSTER_LIDS,
        signs=L6_CLUSTER_SIGNS,
        input_std=sd6,
        orth_seed=L6_ORTH_SEED,
    )

    _W_STATE.update(
        {
            "device": dev,
            "model": model,
            "preparer": preparer,
            "sae4": sae4,
            "mu4": mu4,
            "sd4": sd4,
            "sae6": sae6,
            "mu6": mu6,
            "sd6": sd6,
            "l4_lids": list(l4_lids),
            "v_l4": v_l4.to(dev),
            "v_orth_l4": v_orth_l4.to(dev),
            "v_l6": v_l6.to(dev),
            "v_orth_l6": v_orth_l6.to(dev),
        }
    )


def _run_stage2_unit(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one (protein x arm x condition_type x dose) strict B=1 generation unit."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import (
        _score_completion_motifs,
        score_b1_fluency_nll,
    )

    model = _W_STATE["model"]
    preparer = _W_STATE["preparer"]
    dev = _W_STATE["device"]
    prompt = job["prompt"]
    p_tok_len = len(prompt) + 2
    steer_pos = set(range(p_tok_len, p_tok_len + MAX_NEW))

    arm = job["arm"]
    ctype = job["condition_type"]
    d4_raw = float(job["dose_l4_raw"])
    d6_raw = float(job["dose_l6_raw"])

    hook_list: list[ProGen3AdditiveSteeringHook] = []
    if arm in {"l4_only", "l4_plus_l6"} and d4_raw != 0.0:
        cdir4 = _W_STATE["v_l4"] if ctype == "target" else _W_STATE["v_orth_l4"]
        cfg4 = AdditiveSteeringConfig(
            hidden_index=4,
            feature_ids=_W_STATE["l4_lids"],
            mode="orthogonal_direction",
            dose=d4_raw,
            target_positions=steer_pos,
            custom_raw_direction=cdir4,
            decay_tau=DECAY_TAU,
            decay_start_position=p_tok_len,
        )
        hook_list.append(ProGen3AdditiveSteeringHook(model, _W_STATE["sae4"], cfg4, _W_STATE["mu4"], _W_STATE["sd4"]))

    if arm in {"l6_only", "l4_plus_l6"} and d6_raw != 0.0:
        cdir6 = _W_STATE["v_l6"] if ctype == "target" else _W_STATE["v_orth_l6"]
        cfg6 = AdditiveSteeringConfig(
            hidden_index=6,
            feature_ids=L6_CLUSTER_LIDS,
            mode="orthogonal_direction",
            dose=d6_raw,
            target_positions=steer_pos,
            custom_raw_direction=cdir6,
            decay_tau=DECAY_TAU,
            decay_start_position=p_tok_len,
        )
        hook_list.append(ProGen3AdditiveSteeringHook(model, _W_STATE["sae6"], cfg6, _W_STATE["mu6"], _W_STATE["sd6"]))

    multi = ProGen3MultiLayerSteeringHooks(hook_list) if hook_list else None
    comps, _ = generate_b1_samples_multilayer(
        model=model,
        preparer=preparer,
        prompt_seq=prompt,
        max_new=MAX_NEW,
        n_samples=int(job["n_samples"]),
        base_seed=int(job["base_seed"]),
        hooks=multi,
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
        "arm": arm,
        "condition_type": ctype,
        "dose_l4_sigma": float(job["dose_l4_sigma"]),
        "dose_l6_sigma": float(job["dose_l6_sigma"]),
        "dose_l4_raw": round(d4_raw, 5),
        "dose_l6_raw": round(d6_raw, 5),
        "n_samples": len(comps),
        "n_d189": counts["d189"],
        "n_chym189_sgma": counts["chym189_sgma"],
        "n_gdsggp": counts["gdsggp"],
        "n_swg": counts["swg"],
        "n_degenerate": counts["degenerate"],
        "mean_fluency_nll": round(float(np.mean(full_nlls)), 5) if full_nlls else float("nan"),
        "mean_suffix_nll": round(float(np.mean(suf_nlls)), 5) if suf_nlls else float("nan"),
    }


def _fisher_2x2(k1: int, n1: int, k2: int, n2: int) -> float:
    _, p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return float(p)


def run_stage2_synergy_sweep(
    device: str,
    workers: int,
    stage1_meta: dict[str, Any],
    smoke_test: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 2: 2x2 dual-layer (L4 + L6) Cutpoint 2 synergy sweep on 12 M3B S1A backbones."""
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )

    print("=== Phase 2B Stage 2: 2x2 Dual-Layer (L4 + L6) Cutpoint 2 Synergy Sweep ===", flush=True)
    gf_man = json.loads(GATE_F_MANIFEST.read_text())
    l6_sigmas = [float(gf_man["empirical_sigma_active_m3b_s1a"][str(lid)]) for lid in L6_CLUSTER_LIDS]
    sigma_l6_ref = float(np.median(l6_sigmas))
    sigma_l4_ref = float(stage1_meta["sigma_l4_ref"])
    l4_lids = list(stage1_meta["selected_l4_drivers"])
    l4_signs = list(stage1_meta["selected_l4_signs"])

    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = s1a_all[:2] + [
        p_rec for p_rec in s1a_all[2:] if p_rec.get("has_gdsggp") and p_rec["ser195_u0"] >= 35
    ][:10]
    assert len(ar_prots) == 12

    # Verify bit-exact dual-layer zero-delta invariant vs model.generate
    p0_cut = int(ar_prots[0]["ser195_u0"]) - 11
    invariants = verify_dual_layer_zero_delta_invariants(device, ar_prots[0]["sequence"][:p0_cut], l4_lids)
    print(f"Verified dual-layer zero-delta invariant: {invariants}", flush=True)

    n_samples = 4 if smoke_test else 16
    n_flu = 2 if smoke_test else 4
    if smoke_test:
        ar_prots = ar_prots[:3]

    # Build 2x2 condition grid
    cond_specs: list[tuple[str, str, float, float]] = [
        ("baseline", "baseline", 0.0, 0.0),
    ]
    for d4 in (-6.0, -4.0, 4.0, 6.0):
        cond_specs.append(("l4_only", "target", d4, 0.0))
        cond_specs.append(("l4_only", "orthogonal", d4, 0.0))
    for d6 in (-6.0, 6.0):
        cond_specs.append(("l6_only", "target", 0.0, d6))
        cond_specs.append(("l6_only", "orthogonal", 0.0, d6))
    for d_both in (-5.0, -4.0, -3.0, 3.0, 4.0, 5.0):
        cond_specs.append(("l4_plus_l6", "target", d_both, d_both))
        cond_specs.append(("l4_plus_l6", "orthogonal", d_both, d_both))

    if smoke_test:
        cond_specs = [
            ("baseline", "baseline", 0.0, 0.0),
            ("l4_only", "target", -4.0, 0.0),
            ("l4_only", "orthogonal", -4.0, 0.0),
            ("l6_only", "target", 0.0, -6.0),
            ("l6_only", "orthogonal", 0.0, -6.0),
            ("l4_plus_l6", "target", -4.0, -4.0),
            ("l4_plus_l6", "orthogonal", -4.0, -4.0),
        ]

    jobs: list[dict[str, Any]] = []
    for pi, prot in enumerate(ar_prots):
        s195 = int(prot["ser195_u0"])
        cut_idx = s195 - 11
        wt_aa189 = prot["sequence"][s195 - 6]
        prompt = prot["sequence"][:cut_idx]
        base_seed = 24000 + pi
        for arm, ctype, d4_s, d6_s in cond_specs:
            jobs.append(
                {
                    "accession": prot["accession"],
                    "cluster_id": prot["cluster_id"],
                    "wt_aa189": wt_aa189,
                    "wt_is_d189": wt_aa189 == "D",
                    "prompt": prompt,
                    "arm": arm,
                    "condition_type": ctype,
                    "dose_l4_sigma": d4_s,
                    "dose_l6_sigma": d6_s,
                    "dose_l4_raw": d4_s * sigma_l4_ref,
                    "dose_l6_raw": d6_s * sigma_l6_ref,
                    "n_samples": n_samples,
                    "n_flu_score": n_flu,
                    "base_seed": base_seed,
                }
            )

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers <= 1:
        _init_stage2_worker(device, l4_lids, l4_signs)
        for idx, j in enumerate(jobs):
            results.append(_run_stage2_unit(j))
            if (idx + 1) % 30 == 0 or (idx + 1) == len(jobs):
                print(f"[Stage 2] {idx+1}/{len(jobs)} units ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=_init_stage2_worker, initargs=(device, l4_lids, l4_signs)) as pool:
            for idx, res in enumerate(pool.imap_unordered(_run_stage2_unit, jobs), start=1):
                results.append(res)
                if idx % 30 == 0 or idx == len(jobs):
                    print(f"[Stage 2] {idx}/{len(jobs)} units ({time.perf_counter()-t0:.1f}s)", flush=True)

    raw_df = pd.DataFrame(results)
    LOCAL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(LOCAL_RAW_DIR / "stage2_per_protein_raw.csv", index=False)

    # Aggregate by (arm, condition_type, dose_l4_sigma, dose_l6_sigma)
    agg_rows: list[dict[str, Any]] = []
    grouped = raw_df.groupby(["arm", "condition_type", "dose_l4_sigma", "dose_l6_sigma"], sort=True)
    for (arm, ctype, d4_s, d6_s), grp in grouped:
        n_tot = int(grp["n_samples"].sum())
        n_d = int(grp["n_d189"].sum())
        n_c = int(grp["n_chym189_sgma"].sum())
        n_g = int(grp["n_gdsggp"].sum())
        n_swg = int(grp["n_swg"].sum())
        n_deg = int(grp["n_degenerate"].sum())

        g_wt_d = grp[grp["wt_is_d189"]]
        g_wt_nd = grp[~grp["wt_is_d189"]]
        wt_d_n = int(g_wt_d["n_samples"].sum())
        wt_nd_n = int(g_wt_nd["n_samples"].sum())

        agg_rows.append(
            {
                "arm": str(arm),
                "condition_type": str(ctype),
                "dose_l4_sigma": float(d4_s),
                "dose_l6_sigma": float(d6_s),
                "n_completions": n_tot,
                "n_d189": n_d,
                "d189_rate": n_d / max(n_tot, 1),
                "n_chym189": n_c,
                "chym189_rate": n_c / max(n_tot, 1),
                "d189_rate_wt_d189": int(g_wt_d["n_d189"].sum()) / max(wt_d_n, 1) if wt_d_n > 0 else float("nan"),
                "chym189_rate_wt_d189": int(g_wt_d["n_chym189_sgma"].sum()) / max(wt_d_n, 1) if wt_d_n > 0 else float("nan"),
                "d189_rate_wt_non_d189": int(g_wt_nd["n_d189"].sum()) / max(wt_nd_n, 1) if wt_nd_n > 0 else float("nan"),
                "chym189_rate_wt_non_d189": int(g_wt_nd["n_chym189_sgma"].sum()) / max(wt_nd_n, 1) if wt_nd_n > 0 else float("nan"),
                "gdsggp_rate": n_g / max(n_tot, 1),
                "swg_rate": n_swg / max(n_tot, 1),
                "degeneracy_rate": n_deg / max(n_tot, 1),
                "mean_fluency_nll": float(grp["mean_fluency_nll"].mean()),
                "mean_suffix_nll": float(grp["mean_suffix_nll"].mean()),
            }
        )

    agg_df = pd.DataFrame(agg_rows)
    base_row = agg_df[agg_df["condition_type"] == "baseline"].iloc[0]
    base_n = int(base_row["n_completions"])
    base_d = int(base_row["n_d189"])
    base_c = int(base_row["n_chym189"])
    base_flu = float(base_row["mean_fluency_nll"])
    base_suf = float(base_row["mean_suffix_nll"])

    agg_df["delta_fluency_nll"] = agg_df["mean_fluency_nll"] - base_flu
    agg_df["delta_suffix_nll"] = agg_df["mean_suffix_nll"] - base_suf
    agg_df["d189_p_vs_base"] = [
        _fisher_2x2(int(r["n_d189"]), int(r["n_completions"]), base_d, base_n) for _, r in agg_df.iterrows()
    ]
    agg_df["chym189_p_vs_base"] = [
        _fisher_2x2(int(r["n_chym189"]), int(r["n_completions"]), base_c, base_n) for _, r in agg_df.iterrows()
    ]

    # Match each target row against its exact (arm, dose_l4_sigma, dose_l6_sigma) orthogonal control
    d189_p_orth, chym_p_orth, dir_d189_ok, dir_chym_ok, passes_gate = [], [], [], [], []
    for _, r in agg_df.iterrows():
        if r["condition_type"] != "target":
            d189_p_orth.append(float("nan"))
            chym_p_orth.append(float("nan"))
            dir_d189_ok.append(False)
            dir_chym_ok.append(False)
            passes_gate.append(False)
            continue

        om = agg_df[
            (agg_df["arm"] == r["arm"])
            & (agg_df["condition_type"] == "orthogonal")
            & (agg_df["dose_l4_sigma"] == r["dose_l4_sigma"])
            & (agg_df["dose_l6_sigma"] == r["dose_l6_sigma"])
        ]
        if len(om) != 1:
            d189_p_orth.append(float("nan"))
            chym_p_orth.append(float("nan"))
            dir_d189_ok.append(False)
            dir_chym_ok.append(False)
            passes_gate.append(False)
            continue
        orow = om.iloc[0]
        pd_o = _fisher_2x2(int(r["n_d189"]), int(r["n_completions"]), int(orow["n_d189"]), int(orow["n_completions"]))
        pc_o = _fisher_2x2(int(r["n_chym189"]), int(r["n_completions"]), int(orow["n_chym189"]), int(orow["n_completions"]))
        d189_p_orth.append(pd_o)
        chym_p_orth.append(pc_o)

        # Strict directional consistency: target must move in SAME direction vs BOTH base and orth
        d_vs_b = float(r["d189_rate"] - base_row["d189_rate"])
        d_vs_o = float(r["d189_rate"] - orow["d189_rate"])
        c_vs_b = float(r["chym189_rate"] - base_row["chym189_rate"])
        c_vs_o = float(r["chym189_rate"] - orow["chym189_rate"])
        d_ok = bool((d_vs_b * d_vs_o) > 0.0 and float(r["d189_p_vs_base"]) < 0.01 and pd_o < 0.01)
        c_ok = bool((c_vs_b * c_vs_o) > 0.0 and float(r["chym189_p_vs_base"]) < 0.01 and pc_o < 0.01)
        dir_d189_ok.append(d_ok)
        dir_chym_ok.append(c_ok)

        flu_ok = bool(abs(float(r["delta_suffix_nll"])) < 0.40 and float(r["degeneracy_rate"]) < 0.05)
        passes_gate.append(bool((d_ok or c_ok) and flu_ok))

    agg_df["d189_p_vs_orth"] = d189_p_orth
    agg_df["chym189_p_vs_orth"] = chym_p_orth
    agg_df["directional_d189_pass"] = dir_d189_ok
    agg_df["directional_chym189_pass"] = dir_chym_ok
    agg_df["passes_preconfirmation_gate"] = passes_gate

    out_csv = SUMMARY_DIR / "l4_l6_synergy_sweep.csv"
    agg_df.to_csv(out_csv, index=False)

    # Explicit synergy check: compare L4+L6 target arms against L4-only (+/-6) and L6-only (+/-6)
    synergy_checks: list[dict[str, Any]] = []
    for sign_label, sgn in [("negative", -1.0), ("positive", +1.0)]:
        l4_ref = agg_df[(agg_df["arm"] == "l4_only") & (agg_df["condition_type"] == "target") & (agg_df["dose_l4_sigma"] == sgn * 6.0)]
        l6_ref = agg_df[(agg_df["arm"] == "l6_only") & (agg_df["condition_type"] == "target") & (agg_df["dose_l6_sigma"] == sgn * 6.0)]
        dual_rows = agg_df[(agg_df["arm"] == "l4_plus_l6") & (agg_df["condition_type"] == "target") & (agg_df["dose_l4_sigma"] * sgn > 0)]
        for _, dr in dual_rows.iterrows():
            entry: dict[str, Any] = {
                "direction": sign_label,
                "dose_pair": [float(dr["dose_l4_sigma"]), float(dr["dose_l6_sigma"])],
                "dual_d189_rate": float(dr["d189_rate"]),
                "dual_chym189_rate": float(dr["chym189_rate"]),
                "dual_delta_suffix_nll": float(dr["delta_suffix_nll"]),
                "dual_d189_p_vs_orth": float(dr["d189_p_vs_orth"]),
                "dual_chym189_p_vs_orth": float(dr["chym189_p_vs_orth"]),
            }
            if len(l4_ref) == 1:
                r4 = l4_ref.iloc[0]
                entry["p_dual_vs_l4only6_d189"] = _fisher_2x2(int(dr["n_d189"]), int(dr["n_completions"]), int(r4["n_d189"]), int(r4["n_completions"]))
                entry["p_dual_vs_l4only6_chym189"] = _fisher_2x2(int(dr["n_chym189"]), int(dr["n_completions"]), int(r4["n_chym189"]), int(r4["n_completions"]))
            if len(l6_ref) == 1:
                r6 = l6_ref.iloc[0]
                entry["p_dual_vs_l6only6_d189"] = _fisher_2x2(int(dr["n_d189"]), int(dr["n_completions"]), int(r6["n_d189"]), int(r6["n_completions"]))
                entry["p_dual_vs_l6only6_chym189"] = _fisher_2x2(int(dr["n_chym189"]), int(dr["n_completions"]), int(r6["n_chym189"]), int(r6["n_completions"]))
            synergy_checks.append(entry)

    dual_passing = agg_df[(agg_df["arm"] == "l4_plus_l6") & (agg_df["passes_preconfirmation_gate"])]
    any_passing = agg_df[agg_df["passes_preconfirmation_gate"]]
    gate_passed = len(dual_passing) > 0

    scorecard = {
        "experiment": "phase2b_l4_l6_circuit_and_synergy",
        "date": datetime.date.today().isoformat(),
        "status": "SMOKE_TEST" if smoke_test else "COMPLETE",
        "reserved_cohort_opened": False,
        "stage1_attribution": stage1_meta,
        "stage2_config": {
            "n_backbones": int(len(ar_prots)),
            "n_samples_per_backbone": int(n_samples),
            "max_new_tokens": MAX_NEW,
            "decay_tau": DECAY_TAU,
            "sigma_l4_ref": sigma_l4_ref,
            "sigma_l6_ref": sigma_l6_ref,
            "l4_drivers": l4_lids,
            "l4_signs": l4_signs,
            "l6_cluster": L6_CLUSTER_LIDS,
            "l6_signs": L6_CLUSTER_SIGNS,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        },
        "invariants": invariants,
        "decision_gate": {
            "dual_layer_gate_passed": bool(gate_passed),
            "verdict": "PASS_L4_L6_ELIGIBLE_FOR_FINAL_COHORT" if gate_passed else "FAIL_CLOSE_L4_L6_S1_POCKET",
            "n_dual_layer_passing": int(len(dual_passing)),
            "n_any_arm_passing": int(len(any_passing)),
            "dual_passing_conditions": dual_passing[
                ["arm", "dose_l4_sigma", "dose_l6_sigma", "d189_rate", "chym189_rate", "d189_p_vs_orth", "chym189_p_vs_orth", "delta_suffix_nll"]
            ].to_dict(orient="records"),
            "any_arm_passing_conditions": any_passing[
                ["arm", "dose_l4_sigma", "dose_l6_sigma", "d189_rate", "chym189_rate", "d189_p_vs_orth", "chym189_p_vs_orth", "delta_suffix_nll"]
            ].to_dict(orient="records"),
        },
        "synergy_checks": synergy_checks,
    }
    (SUMMARY_DIR / "l4_l6_scorecard.json").write_text(json.dumps(scorecard, indent=2))
    print(f"Stage 2 COMPLETE: verdict={scorecard['decision_gate']['verdict']} -> {out_csv}", flush=True)
    return agg_df, scorecard


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import verify_gpu

    gpu_info = verify_gpu(args.device)
    verify_all_protected_artifacts_untouched()
    disjoint = verify_split_disjointness()
    print(
        f"GPU={gpu_info['torch_device_name']} | CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']} "
        f"| reserved_368_files_opened={disjoint['reserved_368_files_opened']}",
        flush=True,
    )

    if args.smoke_test:
        global SUMMARY_DIR, LOCAL_RAW_DIR
        SUMMARY_DIR = Path("/tmp/phase2b_smoke/summaries")
        LOCAL_RAW_DIR = Path("/tmp/phase2b_smoke/raw")
        args.workers = 1

    _, s1_meta = run_stage1_attribution(args.device, smoke_test=args.smoke_test)
    _, scorecard = run_stage2_synergy_sweep(args.device, args.workers, s1_meta, smoke_test=args.smoke_test)
    verify_all_protected_artifacts_untouched()
    scorecard["gpu_info"] = gpu_info
    scorecard["split_disjointness"] = disjoint
    (SUMMARY_DIR / "l4_l6_scorecard.json").write_text(json.dumps(scorecard, indent=2))
    print("All protected artifacts verified untouched post-run.", flush=True)


if __name__ == "__main__":
    main()
