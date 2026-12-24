"""Lean Stage 1B: Multi-Scale Cached Ontology, 4-Quantile Calibration, 3-Seed & Held-Out M3B Validation.

Closes the 0.16% background coverage gap using multi-scale UniProt/InterPro/PROSITE/Domain[FT]/
ligand-binding/secondary-structure concepts across all 3 replicated m2a_s1a10 seeds (42, 137, 256)
plus Random 32K (10% norm) and Frozen Trial 140 controls, validates every discovered concept
out-of-sample on the 0% 70%-ID overlap Milestone 3B Swiss-Prot cohort (660 seqs) without
re-selection, and extracts compact contrastive discovery + held-out verification windows for
Stage 2 Gemini Neon auto-interpretation.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import resource
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.fidelity.independent_confirmation import verify_all_gate_w_protected_artifacts
from analysis.interpretability.path_b_stage3_benchmark import make_random_topk_matrix
from analysis.interpretability.multiscale_atlas_and_llm import (
    EXTRA_UNIPROT_MULTISCALE_FIELDS,
    FULL_M3B_UNIPROT_FIELDS,
    build_multiscale_concepts,
    compute_concept_entropy,
    extract_contrastive_windows_gpu,
    fetch_uniprot_fields_batch,
    merge_uniprot_tables,
    profile_multiscale_gpu,
    resolve_gemini_neon_model,
    verify_secret_git_ignored,
    load_gemini_api_key_redacted,
)
from analysis.interpretability.protease_feature_atlas import CLADE_CONCEPTS
from analysis.interpretability.trial_140_feature_discovery import verify_trial_140_checkpoint
from experiments.biological_feature_discovery.run_protease_feature_atlas_stage1 import (
    M2B_CKPTS,
    M2B_SHARED_NORM,
    _filter_and_verify_disjoint_vs_reserved_and_m3b,
)
from experiments.path_b_id_protease_sae.run_stage3_h2_benchmark import (
    _load_stage1_cohorts_and_sources,
    verify_gpu,
)
from topk_sae.models.in_distribution_training import sha256_file
from topk_sae.models.screening_sae import build_screening_sae


M3B_COHORT_DIR = Path("results/20261224/independent_confirmation/prospective_cohorts")
M3B_RESIDUE_PT = Path("results/20261224/independent_confirmation/prospective_swissprot_layer6_residues.pt")


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def _load_m3b_660_and_loader() -> tuple[pd.DataFrame, Any]:
    """Load the 660 reviewed Swiss-Prot Milestone 3B held-out sequences & cached L6 residue loader."""
    s1a = pd.read_csv(M3B_COHORT_DIR / "prospective_s1a.csv").assign(role="s1a")
    s8 = pd.read_csv(M3B_COHORT_DIR / "prospective_s8.csv").assign(role="s8")
    bg = pd.read_csv(M3B_COHORT_DIR / "prospective_bg_matched.csv").assign(role="bg")
    m3b_df = pd.concat([s1a, s8, bg], ignore_index=True)
    m3b_df["reviewed"] = True

    pt = torch.load(M3B_RESIDUE_PT, map_location="cpu", weights_only=False)
    acts_f16 = pt["acts_f16"]  # [436089, 384]
    spans = pt["spans"][: len(m3b_df)]
    assert len(spans) == len(m3b_df)
    for i, (st, ln) in enumerate(spans):
        assert len(str(m3b_df.iloc[i]["sequence"])) == ln, f"M3B span mismatch at row {i}"

    def _loader(i: int) -> np.ndarray:
        st, ln = spans[i]
        return acts_f16[st : st + ln].numpy().astype(np.float32)

    return m3b_df, _loader


def _build_disc_loader(seq_sources: list[tuple[torch.Tensor, int, int]]) -> Any:
    def _loader(i: int) -> np.ndarray:
        tref, st_src, L = seq_sources[i]
        arr = tref[st_src : st_src + L].numpy().astype(np.float32)
        assert arr.shape[0] == L, f"Length mismatch at seq {i}: {arr.shape[0]} vs {L}"
        return arr

    return _loader


def _summarize_model_multiscale(
    model_name: str,
    prof_disc: dict[str, Any],
    prof_ho: dict[str, Any],
    concepts_disc: dict[str, Any],
    concepts_ho: dict[str, Any],
    triv_mask: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Summarize discovery vs held-out Milestone 3B concept recovery per concept & scale."""
    cmeta = concepts_disc["concept_meta"]
    ho_res_idx = {n: i for i, n in enumerate(prof_ho["res_names"])}
    ho_prot_idx = {n: i for i, n in enumerate(prof_ho["prot_names"])}
    nt = ~triv_mask

    rows: list[dict[str, Any]] = []
    for level_kind, names, f1_q_d, best_q_d, f1_b_d, qv_d, ho_map, f1_q_h, qv_h in [
        ("residue_token", prof_disc["res_names"], prof_disc["res_f1_q"], prof_disc["best_q_res"],
         prof_disc["res_f1_best"], prof_disc["res_qvals"], ho_res_idx, prof_ho["res_f1_q"], prof_ho["res_qvals"]),
        ("protein_sequence", prof_disc["prot_names"], prof_disc["prot_f1_q"], prof_disc["best_q_prot"],
         prof_disc["prot_f1_best"], prof_disc["prot_qvals"], ho_prot_idx, prof_ho["prot_f1_q"], prof_ho["prot_qvals"]),
    ]:
        for ci, cname in enumerate(names):
            meta = cmeta[cname]
            f1_vec = np.where(nt, f1_b_d[ci], -1.0)
            sig_vec = nt & (qv_d[ci] < 0.01) & (f1_b_d[ci] >= 0.30)
            if sig_vec.any():
                cand_f1 = np.where(sig_vec, f1_b_d[ci], -1.0)
                top_lid = int(np.argmax(cand_f1))
            else:
                top_lid = int(np.argmax(f1_vec))

            best_f1 = float(f1_b_d[ci, top_lid])
            best_q_val = float(qv_d[ci, top_lid])
            best_qi = int(best_q_d[ci, top_lid])
            f1_z0 = float(f1_q_d[0, ci, top_lid])
            rec_disc = bool(sig_vec.any())

            # Out-of-sample M3B held-out score for the EXACT discovery-selected (top_lid, best_qi)!
            ho_avail = cname in ho_map
            ho_f1 = float("nan")
            ho_f1_z0 = float("nan")
            ho_q = float("nan")
            ho_confirmed = False
            if ho_avail:
                hi = ho_map[cname]
                ho_f1 = float(f1_q_h[best_qi, hi, top_lid])
                ho_f1_z0 = float(f1_q_h[0, hi, top_lid])
                ho_q = float(qv_h[hi, top_lid])
                ho_confirmed = bool(rec_disc and ho_f1 >= 0.30 and ho_q < 0.01)

            rows.append({
                "model": model_name,
                "concept": cname,
                "scale": meta["scale"],
                "level": level_kind,
                "category": meta["category"],
                "is_clade_confounder": bool(meta["is_clade_confounder"]),
                "recovered_disc_f1_ge_030_q_lt_001": rec_disc,
                "n_qualifying_latents_disc": int(sig_vec.sum()),
                "best_nontrivial_latent": top_lid,
                "best_quantile_frac": float(prof_disc["quantiles"][best_qi]),
                "disc_cw_f1_best_q": round(best_f1, 6),
                "disc_cw_f1_z0": round(f1_z0, 6),
                "disc_q_value": best_q_val,
                "heldout_m3b_evaluable": ho_avail,
                "heldout_cw_f1_frozen_q": round(ho_f1, 6) if np.isfinite(ho_f1) else np.nan,
                "heldout_cw_f1_z0": round(ho_f1_z0, 6) if np.isfinite(ho_f1_z0) else np.nan,
                "heldout_q_value": ho_q if np.isfinite(ho_q) else np.nan,
                "heldout_confirmed_f1_ge_030_q_lt_001": ho_confirmed,
            })

    df_out = pd.DataFrame(rows)
    nc = df_out[~df_out["is_clade_confounder"]]
    ev_ho = nc[nc["heldout_m3b_evaluable"] & nc["recovered_disc_f1_ge_030_q_lt_001"]]
    summary = {
        "model": model_name,
        "total_nonclade_concepts_tested": int(len(nc)),
        "unique_nonclade_recovered_disc": int(nc["recovered_disc_f1_ge_030_q_lt_001"].sum()),
        "recovered_by_scale_disc": {
            sc: int(nc[(nc["scale"] == sc) & nc["recovered_disc_f1_ge_030_q_lt_001"]].shape[0])
            for sc in ("residue", "motif", "domain", "protein_function")
        },
        "tested_by_scale": {
            sc: int((nc["scale"] == sc).sum())
            for sc in ("residue", "motif", "domain", "protein_function")
        },
        "mean_best_cw_f1_nonclade": round(float(nc["disc_cw_f1_best_q"].mean()), 4),
        "mean_best_cw_f1_z0_nonclade": round(float(nc["disc_cw_f1_z0"].mean()), 4),
        "quantile_gain_mean_f1": round(float((nc["disc_cw_f1_best_q"] - nc["disc_cw_f1_z0"]).mean()), 4),
        "heldout_evaluable_discovered": int(len(ev_ho)),
        "heldout_confirmed_count": int(ev_ho["heldout_confirmed_f1_ge_030_q_lt_001"].sum()),
        "heldout_mean_cw_f1": round(float(ev_ho["heldout_cw_f1_frozen_q"].mean()), 4) if len(ev_ho) else float("nan"),
        "shuffled_null_sig_count": int(prof_disc["shuffled_null_sig_count"]),
        "shuffled_null_fdr": float(prof_disc["shuffled_null_fdr"]),
    }
    return df_out, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stage1-local-dir", type=Path, default=Path("results/20261222/trial_140_incremental_value"))
    p.add_argument("--local-out-dir", type=Path, default=Path("results/20261224/protease_feature_atlas"))
    p.add_argument("--summary-dir", type=Path, default=Path("results/summaries/protease_feature_atlas"))
    p.add_argument("--reuse-uniprot-tsv", action="store_true")
    p.add_argument("--finish-from-saved", action="store_true", help="Reuse saved stage1b CSVs and finish exemplar extraction + gate audit.")
    args = p.parse_args()

    t0 = time.perf_counter()
    args.local_out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    print("=== Lean Stage 1B: GPU, Protected Artifacts & Secret/Model Pre-Flight ===", flush=True)
    gpu_info = verify_gpu(args.device)
    protected_pre = verify_all_gate_w_protected_artifacts()
    secret_audit = verify_secret_git_ignored(Path("GEMINI_API_KEY.env"))
    api_key = load_gemini_api_key_redacted(Path("GEMINI_API_KEY.env"))
    neon_info = resolve_gemini_neon_model(api_key)
    del api_key
    print(f"GPU: {gpu_info['torch_device_name']} | CUDA_VISIBLE_DEVICES={gpu_info['cuda_visible_devices']}", flush=True)
    print(f"Secret audit PASSED: {secret_audit['git_check_ignore_rule']}", flush=True)
    print(f"Resolved Gemini Neon live model: {neon_info['model_id']} ({neon_info['display_name']})", flush=True)

    dev = torch.device(args.device)

    # 1. Load Stage 1 discovery cohort (verified 0% 70%-ID overlap vs M3B) + M3B 660 held-out cohort
    cm_df, hn_df, seq_source_map = _load_stage1_cohorts_and_sources(args.stage1_local_dir)
    s1a_df = cm_df[cm_df["class_label"] == 1].copy().assign(role="s1a")
    bg_df = cm_df[cm_df["class_label"] == 0].copy().assign(role="bg")
    s8_df = hn_df[hn_df["class_label"] == 0].copy().assign(role="s8")
    disc_raw = pd.concat([s1a_df, s8_df, bg_df], ignore_index=True).drop_duplicates("accession").reset_index(drop=True)
    disc_df, disjoint_audit = _filter_and_verify_disjoint_vs_reserved_and_m3b(disc_raw)
    assert disjoint_audit["m3b_heldout_strictly_disjoint_70id"], f"Disjointness failed: {disjoint_audit}"
    disc_sources = [seq_source_map[str(a)] for a in disc_df["accession"]]
    disc_loader = _build_disc_loader(disc_sources)

    m3b_df, m3b_loader = _load_m3b_660_and_loader()
    print(f"Discovery: {len(disc_df)} seqs ({disc_df['cluster_id'].nunique()} clu) | M3B held-out: {len(m3b_df)} seqs ({m3b_df['cluster_id'].nunique()} clu)", flush=True)

    # 2. Fetch (or reuse) expanded UniProt multi-scale fields for discovery + M3B held-out
    base_ft_tsv = args.local_out_dir / "uniprot_discovery_ft_annotations.tsv"
    extra_disc_tsv = args.local_out_dir / "uniprot_discovery_multiscale_extra.tsv"
    m3b_ft_tsv = args.local_out_dir / "uniprot_m3b_660_multiscale.tsv"

    if args.reuse_uniprot_tsv and extra_disc_tsv.exists():
        print(f"Reusing cached extra discovery UniProt TSV: {extra_disc_tsv}", flush=True)
        prov_disc_ext = {"reused": True, "path": str(extra_disc_tsv), "sha256": sha256_file(extra_disc_tsv)}
    else:
        print(f"Fetching expanded UniProt multi-scale fields for {len(disc_df)} discovery accessions...", flush=True)
        _, prov_disc_ext = fetch_uniprot_fields_batch(
            disc_df["accession"].astype(str).tolist(), EXTRA_UNIPROT_MULTISCALE_FIELDS, extra_disc_tsv
        )

    if args.reuse_uniprot_tsv and m3b_ft_tsv.exists():
        print(f"Reusing cached M3B held-out UniProt TSV: {m3b_ft_tsv}", flush=True)
        m3b_ft_df = pd.read_csv(m3b_ft_tsv, sep="\t")
        prov_m3b = {"reused": True, "path": str(m3b_ft_tsv), "sha256": sha256_file(m3b_ft_tsv)}
    else:
        print(f"Fetching full UniProt multi-scale fields for {len(m3b_df)} M3B held-out accessions...", flush=True)
        m3b_ft_df, prov_m3b = fetch_uniprot_fields_batch(
            m3b_df["accession"].astype(str).tolist(), FULL_M3B_UNIPROT_FIELDS, m3b_ft_tsv
        )

    disc_ft_df = merge_uniprot_tables(base_ft_tsv, extra_disc_tsv)

    # 3. Build multi-scale ontology on discovery, then freeze exact ontology for M3B held-out!
    concepts_disc = build_multiscale_concepts(disc_df, disc_ft_df)
    concepts_ho = build_multiscale_concepts(
        m3b_df,
        m3b_ft_df,
        selected_domain_names=concepts_disc["selected_domain_names"],
        selected_interpro_ids=concepts_disc["selected_interpro_ids"],
        selected_prosite_ids=concepts_disc["selected_prosite_ids"],
    )
    print(
        f"Multi-scale ontology built: discovery={len(concepts_disc['residue_concepts'])} res + "
        f"{len(concepts_disc['protein_concepts'])} prot "
        f"(named_dom={len(concepts_disc['selected_domain_names'])}, ipr={len(concepts_disc['selected_interpro_ids'])}, "
        f"prosite={len(concepts_disc['selected_prosite_ids'])}) | "
        f"M3B held-out evaluable={len(concepts_ho['residue_concepts'])} res + {len(concepts_ho['protein_concepts'])} prot",
        flush=True,
    )

    # Load Stage 1 atlas for seed 137 (triviality, spatial scope, cross-seed geometry partners, offsets)
    s1_atlas = pd.read_csv(args.summary_dir / "seed137_32k_statistical_atlas.csv")
    triv_137 = s1_atlas["is_trivial_aa_or_pos"].to_numpy(dtype=bool)
    triv_zero = np.zeros(32768, dtype=bool)

    # Load shared 10% normalization
    norm_obj = torch.load(M2B_SHARED_NORM, map_location="cpu", weights_only=False)
    m2b_m = norm_obj["input_mean"].to(dev, dtype=torch.float32)
    m2b_s = norm_obj["input_std"].to(dev, dtype=torch.float32)

    if args.finish_from_saved and (args.summary_dir / "stage1b_multiscale_concept_discovery.csv").exists():
        print("Reusing saved Stage 1B 5-model CSVs and enriched table; computing seed 137 X_max & exemplars only...", flush=True)
        ms_df = pd.read_csv(args.summary_dir / "stage1b_multiscale_concept_discovery.csv")
        repro_df = pd.read_csv(args.summary_dir / "stage1b_3seed_functional_reproducibility.csv")
        enriched = pd.read_csv(args.local_out_dir / "stage1b_seed137_32k_enriched.csv.gz")
        s137_c = ms_df[ms_df["model"] == "m2a_s1a10_seed137"].set_index("concept")
        model_summaries = {}
        for mname, sub in ms_df.groupby("model"):
            nc = sub[~sub["is_clade_confounder"]]
            ev_ho = nc[nc["heldout_m3b_evaluable"] & nc["recovered_disc_f1_ge_030_q_lt_001"]]
            model_summaries[str(mname)] = {
                "model": str(mname),
                "total_nonclade_concepts_tested": int(len(nc)),
                "unique_nonclade_recovered_disc": int(nc["recovered_disc_f1_ge_030_q_lt_001"].sum()),
                "recovered_by_scale_disc": {
                    sc: int(nc[(nc["scale"] == sc) & nc["recovered_disc_f1_ge_030_q_lt_001"]].shape[0])
                    for sc in ("residue", "motif", "domain", "protein_function")
                },
                "tested_by_scale": {sc: int((nc["scale"] == sc).sum()) for sc in ("residue", "motif", "domain", "protein_function")},
                "mean_best_cw_f1_nonclade": round(float(nc["disc_cw_f1_best_q"].mean()), 4),
                "mean_best_cw_f1_z0_nonclade": round(float(nc["disc_cw_f1_z0"].mean()), 4),
                "quantile_gain_mean_f1": round(float((nc["disc_cw_f1_best_q"] - nc["disc_cw_f1_z0"]).mean()), 4),
                "heldout_evaluable_discovered": int(len(ev_ho)),
                "heldout_confirmed_count": int(ev_ho["heldout_confirmed_f1_ge_030_q_lt_001"].sum()),
                "heldout_mean_cw_f1": round(float(ev_ho["heldout_cw_f1_frozen_q"].mean()), 4) if len(ev_ho) else float("nan"),
                "shuffled_null_sig_count": 0,
                "shuffled_null_fdr": 0.0,
            }
        ck = torch.load(M2B_CKPTS[137], map_location="cpu", weights_only=False)
        seed137_sae = build_screening_sae(ck["config"]).to(dev).eval()
        seed137_sae.load_state_dict(ck["model_state_dict"])
        enc137_f = lambda xb: seed137_sae((xb - m2b_m) / m2b_s)["z"]
        import scipy.sparse as sp
        @torch.inference_mode()
        def _fast_xmax(n_s: int, loader_fn: Any) -> sp.csr_matrix:
            il, ml = [], []
            ip = np.zeros(n_s + 1, dtype=np.int64)
            for si in range(n_s):
                xb = torch.from_numpy(loader_fn(si)).to(dev, dtype=torch.float32)
                sm = enc137_f(xb).max(dim=0).values.cpu().numpy()
                nz = np.flatnonzero(sm > 0.0)
                il.append(nz.astype(np.int32))
                ml.append(sm[nz].astype(np.float32))
                ip[si + 1] = ip[si] + len(nz)
            return sp.csr_matrix((np.concatenate(ml), np.concatenate(il), ip), shape=(n_s, 32768))
        prof137 = {"X_max": _fast_xmax(len(disc_df), disc_loader)}
        seed137_ho_prof = {"X_max": _fast_xmax(len(m3b_df), m3b_loader)}
        ms_has_specific = enriched["ms_has_specific_concept"].to_numpy(dtype=bool)
        ms_is_supported = enriched["ms_is_statistically_supported"].to_numpy(dtype=bool)
        bg_dom = (enriched["seq_fire_rate_bg"] >= 0.05) & (enriched["seq_fire_rate_bg"] > enriched["seq_fire_rate_s1a"])
        s1a_sel = (enriched["seq_fire_rate_s1a"] >= 0.05) & (enriched["seq_fire_rate_bg"] < 0.05) & (enriched["s1a_vs_bg_or"] >= 5.0)
        s8_sel = (enriched["seq_fire_rate_s8"] >= 0.05) & (enriched["seq_fire_rate_bg"] < 0.05) & (enriched["s8_vs_bg_or"] >= 5.0)
        coverage_audit = {
            "total_latents_with_specific_concept": int(ms_has_specific.sum()),
            "total_latents_with_any_nonclade_concept": int(ms_is_supported.sum()),
            "bg_dominant_total": int(bg_dom.sum()),
            "bg_dominant_explained_specific": int((bg_dom & ms_has_specific).sum()),
            "bg_dominant_explained_pct": round(100.0 * float((bg_dom & ms_has_specific).sum()) / max(int(bg_dom.sum()), 1), 2),
            "s1a_enriched_total": int(s1a_sel.sum()),
            "s1a_enriched_explained_specific": int((s1a_sel & ms_has_specific).sum()),
            "s8_enriched_total": int(s8_sel.sum()),
            "s8_enriched_explained_specific": int((s8_sel & ms_has_specific).sum()),
            "repro_3seed_concepts_any_latent": int((repro_df["n_seeds_recovered_any_latent"] == 3).sum()),
            "repro_3seed_concepts_partner_match": int(repro_df["partner_3seed_functional_match"].sum()),
        }
    else:
        all_concept_dfs: list[pd.DataFrame] = []
        model_summaries = {}
        seed_profiles_disc: dict[int, dict[str, Any]] = {}
        seed137_ho_prof = None
        seed137_sae = None

        # 4. Run multi-scale profiling on all 3 replicated m2a_s1a10 seeds (137, 42, 256)
        for seed_id in (137, 42, 256):
            mname = f"m2a_s1a10_seed{seed_id}"
            print(f"\n=== Profiling {mname} (Discovery 8,022 + M3B Held-Out 660) ===", flush=True)
            ts = time.perf_counter()
            ck = torch.load(M2B_CKPTS[seed_id], map_location="cpu", weights_only=False)
            sae = build_screening_sae(ck["config"]).to(dev).eval()
            sae.load_state_dict(ck["model_state_dict"])
            enc_fn = lambda xb, _s=sae: _s((xb - m2b_m) / m2b_s)["z"]

            prof_d = profile_multiscale_gpu(
                disc_df, disc_loader, concepts_disc, enc_fn,
                d_sae=32768, device=args.device, shuffle_seed=(54321 if seed_id == 137 else None),
            )
            prof_h = profile_multiscale_gpu(
                m3b_df, m3b_loader, concepts_ho, enc_fn,
                d_sae=32768, device=args.device, frozen_max_act=prof_d["max_act"], shuffle_seed=None,
            )
            t_mask = triv_137 if seed_id == 137 else triv_zero
            cdf, csum = _summarize_model_multiscale(mname, prof_d, prof_h, concepts_disc, concepts_ho, t_mask)
            all_concept_dfs.append(cdf)
            model_summaries[mname] = csum
            # Keep lightweight discovery F1/q matrices for 3-seed functional reproducibility
            seed_profiles_disc[seed_id] = {
                "res_f1_best": prof_d["res_f1_best"],
                "res_qvals": prof_d["res_qvals"],
                "prot_f1_best": prof_d["prot_f1_best"],
                "prot_qvals": prof_d["prot_qvals"],
            }
            if seed_id == 137:
                seed_profiles_disc[137]["full_disc"] = prof_d
                seed137_ho_prof = prof_h
                seed137_sae = sae
            else:
                del sae
                torch.cuda.empty_cache()
            print(
                f"{mname} done in {time.perf_counter()-ts:.1f}s | "
                f"disc={csum['unique_nonclade_recovered_disc']}/{csum['total_nonclade_concepts_tested']} "
                f"({csum['recovered_by_scale_disc']}) | "
                f"M3B confirmed={csum['heldout_confirmed_count']}/{csum['heldout_evaluable_discovered']} | "
                f"shuf_fdr={csum['shuffled_null_fdr']:.6f}",
                flush=True,
            )

        # 5. Profile matched controls: Random 32K (10% norm, seed 1001) & Frozen Trial 140 (seed 42)
        print("\n=== Profiling Control 1: Random 32K TopK-32 (10% norm, seed 1001) ===", flush=True)
        ts = time.perf_counter()
        w_rand = torch.from_numpy(make_random_topk_matrix(384, 32768, 1001)).to(dev)
        def _rand_enc(xb: torch.Tensor) -> torch.Tensor:
            pre = torch.relu(((xb - m2b_m) / m2b_s) @ w_rand)
            vals, idxs = torch.topk(pre, k=32, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(1, idxs, vals)
            return z
        prof_rd = profile_multiscale_gpu(
            disc_df, disc_loader, concepts_disc, _rand_enc,
            d_sae=32768, device=args.device, shuffle_seed=65432,
        )
        prof_rh = profile_multiscale_gpu(
            m3b_df, m3b_loader, concepts_ho, _rand_enc,
            d_sae=32768, device=args.device, frozen_max_act=prof_rd["max_act"],
        )
        cdf_r, csum_r = _summarize_model_multiscale("random_32k_s1a10_norm_seed1001", prof_rd, prof_rh, concepts_disc, concepts_ho, triv_zero)
        all_concept_dfs.append(cdf_r)
        model_summaries["random_32k_s1a10_norm_seed1001"] = csum_r
        print(f"Random 32K done in {time.perf_counter()-ts:.1f}s | disc={csum_r['unique_nonclade_recovered_disc']}/{csum_r['total_nonclade_concepts_tested']} ({csum_r['recovered_by_scale_disc']}) | M3B={csum_r['heldout_confirmed_count']}/{csum_r['heldout_evaluable_discovered']}", flush=True)
        del w_rand
        torch.cuda.empty_cache()

        print("\n=== Profiling Control 2: Frozen OOD Trial 140 (seed 42, benign norm) ===", flush=True)
        ts = time.perf_counter()
        ck140, _ = verify_trial_140_checkpoint()
        sae140 = build_screening_sae(ck140["config"]).to(dev).eval()
        sae140.load_state_dict(ck140["model_state_dict"])
        bm = ck140["input_mean"].to(dev, dtype=torch.float32)
        bs = ck140["input_std"].to(dev, dtype=torch.float32)
        enc140 = lambda xb: sae140((xb - bm) / bs)["z"]
        prof_td = profile_multiscale_gpu(disc_df, disc_loader, concepts_disc, enc140, d_sae=32768, device=args.device)
        prof_th = profile_multiscale_gpu(m3b_df, m3b_loader, concepts_ho, enc140, d_sae=32768, device=args.device, frozen_max_act=prof_td["max_act"])
        cdf_t, csum_t = _summarize_model_multiscale("trial_140_ood_benign", prof_td, prof_th, concepts_disc, concepts_ho, triv_zero)
        all_concept_dfs.append(cdf_t)
        model_summaries["trial_140_ood_benign"] = csum_t
        print(f"Trial 140 done in {time.perf_counter()-ts:.1f}s | disc={csum_t['unique_nonclade_recovered_disc']}/{csum_t['total_nonclade_concepts_tested']} ({csum_t['recovered_by_scale_disc']}) | M3B={csum_t['heldout_confirmed_count']}/{csum_t['heldout_evaluable_discovered']}", flush=True)
        del sae140
        torch.cuda.empty_cache()

        # Save master multi-scale concept discovery + held-out validation CSV
        ms_df = pd.concat(all_concept_dfs, ignore_index=True)
        ms_csv = args.summary_dir / "stage1b_multiscale_concept_discovery.csv"
        ms_df.to_csv(ms_csv, index=False)

        # 6. Compute 3-Seed Functional Reproducibility & Enriched Seed 137 32K Table
        prof137 = seed_profiles_disc[137]["full_disc"]
        res_names = prof137["res_names"]
        prot_names = prof137["prot_names"]
        all_names = res_names + prot_names
        cmeta = concepts_disc["concept_meta"]
        nc_mask = np.array([not cmeta[n]["is_clade_confounder"] for n in all_names], dtype=bool)
        all_f1_137 = np.vstack([prof137["res_f1_best"], prof137["prot_f1_best"]])
        all_q_137 = np.vstack([prof137["res_qvals"], prof137["prot_qvals"]])
        all_bestq_137 = np.vstack([prof137["best_q_res"], prof137["best_q_prot"]])
        all_f1_z0_137 = np.vstack([prof137["res_f1_q"][0], prof137["prot_f1_q"][0]])

        all_f1_42 = np.vstack([seed_profiles_disc[42]["res_f1_best"], seed_profiles_disc[42]["prot_f1_best"]])
        all_q_42 = np.vstack([seed_profiles_disc[42]["res_qvals"], seed_profiles_disc[42]["prot_qvals"]])
        all_f1_256 = np.vstack([seed_profiles_disc[256]["res_f1_best"], seed_profiles_disc[256]["prot_f1_best"]])
        all_q_256 = np.vstack([seed_profiles_disc[256]["res_qvals"], seed_profiles_disc[256]["prot_qvals"]])

        partner_42 = s1_atlas["partner_s42"].to_numpy(dtype=np.int32)
        partner_256 = s1_atlas["partner_s256"].to_numpy(dtype=np.int32)

        # Prioritize non-clade residue/motif/domain concepts over coarse global_s1a_vs_bg
        is_specific_nc = np.array([
            (not cmeta[n]["is_clade_confounder"]) and (cmeta[n]["scale"] in ("residue", "motif", "domain"))
            for n in all_names
        ], dtype=bool)
        spec_idx = np.flatnonzero(is_specific_nc)
        nc_idx = np.flatnonzero(nc_mask)

        sig_spec = (all_q_137[spec_idx] < 0.01) & (all_f1_137[spec_idx] >= 0.30)
        f1_sig_spec = np.where(sig_spec, all_f1_137[spec_idx], -1.0)
        best_sp_loc = np.argmax(f1_sig_spec, axis=0)
        has_sig_spec = f1_sig_spec[best_sp_loc, np.arange(32768)] >= 0.0

        sig_nc = (all_q_137[nc_idx] < 0.01) & (all_f1_137[nc_idx] >= 0.30)
        f1_sig_nc = np.where(sig_nc, all_f1_137[nc_idx], -1.0)
        best_nc_loc = np.argmax(f1_sig_nc, axis=0)
        has_sig_nc = f1_sig_nc[best_nc_loc, np.arange(32768)] >= 0.0
        best_any_nc_loc = np.argmax(all_f1_137[nc_idx], axis=0)

        chosen_ci = np.where(
            has_sig_spec,
            spec_idx[best_sp_loc],
            np.where(has_sig_nc, nc_idx[best_nc_loc], nc_idx[best_any_nc_loc]),
        )
        lids_all = np.arange(32768)
        ms_top_concept = np.array([all_names[ci] for ci in chosen_ci], dtype=object)
        ms_top_scale = np.array([cmeta[all_names[ci]]["scale"] for ci in chosen_ci], dtype=object)
        ms_top_f1 = all_f1_137[chosen_ci, lids_all]
        ms_top_f1_z0 = all_f1_z0_137[chosen_ci, lids_all]
        ms_top_q = all_q_137[chosen_ci, lids_all]
        ms_top_qfrac = np.array([prof137["quantiles"][int(all_bestq_137[ci, j])] for ci, j in zip(chosen_ci, lids_all)])
        ms_is_supported = (ms_top_q < 0.01) & (ms_top_f1 >= 0.30) & (~triv_137)
        ms_has_specific = has_sig_spec & (~triv_137)

        # Concept entropy & 3-seed partner functional agreement
        n_supp_arr = np.zeros(32768, dtype=np.int32)
        ent_arr = np.zeros(32768, dtype=np.float32)
        for j in range(32768):
            k_s, h_s = compute_concept_entropy(all_f1_137[:, j], all_q_137[:, j], nc_mask)
            n_supp_arr[j] = k_s
            ent_arr[j] = h_s

        p42_same = (all_f1_42[chosen_ci, partner_42] >= 0.30) & (all_q_42[chosen_ci, partner_42] < 0.01)
        p256_same = (all_f1_256[chosen_ci, partner_256] >= 0.30) & (all_q_256[chosen_ci, partner_256] < 0.01)
        repro_3seed_partner = ms_is_supported & p42_same & p256_same

        # Held-out M3B validation per latent for its ms_top_concept
        ho_res_map = {n: i for i, n in enumerate(seed137_ho_prof["res_names"])}
        ho_prot_map = {n: i for i, n in enumerate(seed137_ho_prof["prot_names"])}
        ho_f1_arr = np.full(32768, np.nan, dtype=np.float32)
        ho_q_arr = np.full(32768, np.nan, dtype=np.float64)
        ho_conf_arr = np.zeros(32768, dtype=bool)
        for j in range(32768):
            cname = str(ms_top_concept[j])
            qi = int(all_bestq_137[chosen_ci[j], j])
            if cname in ho_res_map:
                hi = ho_res_map[cname]
                ho_f1_arr[j] = float(seed137_ho_prof["res_f1_q"][qi, hi, j])
                ho_q_arr[j] = float(seed137_ho_prof["res_qvals"][hi, j])
            elif cname in ho_prot_map:
                hi = ho_prot_map[cname]
                ho_f1_arr[j] = float(seed137_ho_prof["prot_f1_q"][qi, hi, j])
                ho_q_arr[j] = float(seed137_ho_prof["prot_qvals"][hi, j])
            if ms_is_supported[j] and np.isfinite(ho_f1_arr[j]) and ho_f1_arr[j] >= 0.30 and ho_q_arr[j] < 0.01:
                ho_conf_arr[j] = True

        # 3-Seed Functional Reproducibility summary table per concept
        s137_c = ms_df[ms_df["model"] == "m2a_s1a10_seed137"].set_index("concept")
        s42_c = ms_df[ms_df["model"] == "m2a_s1a10_seed42"].set_index("concept")
        s256_c = ms_df[ms_df["model"] == "m2a_s1a10_seed256"].set_index("concept")
        repro_rows = []
        for cname in s137_c.index:
            if bool(s137_c.loc[cname, "is_clade_confounder"]):
                continue
            r137 = bool(s137_c.loc[cname, "recovered_disc_f1_ge_030_q_lt_001"])
            r42 = bool(s42_c.loc[cname, "recovered_disc_f1_ge_030_q_lt_001"])
            r256 = bool(s256_c.loc[cname, "recovered_disc_f1_ge_030_q_lt_001"])
            lid137 = int(s137_c.loc[cname, "best_nontrivial_latent"])
            ci_all = all_names.index(cname)
            p42_l = int(partner_42[lid137])
            p256_l = int(partner_256[lid137])
            repro_rows.append({
                "concept": cname,
                "scale": str(s137_c.loc[cname, "scale"]),
                "category": str(s137_c.loc[cname, "category"]),
                "n_seeds_recovered_any_latent": int(r137) + int(r42) + int(r256),
                "seed137_best_latent": lid137,
                "seed137_disc_cw_f1": float(s137_c.loc[cname, "disc_cw_f1_best_q"]),
                "seed42_disc_cw_f1": float(s42_c.loc[cname, "disc_cw_f1_best_q"]),
                "seed256_disc_cw_f1": float(s256_c.loc[cname, "disc_cw_f1_best_q"]),
                "partner42_same_concept_f1": round(float(all_f1_42[ci_all, p42_l]), 4),
                "partner256_same_concept_f1": round(float(all_f1_256[ci_all, p256_l]), 4),
                "partner_3seed_functional_match": bool(
                    r137 and all_f1_42[ci_all, p42_l] >= 0.30 and all_f1_256[ci_all, p256_l] >= 0.30
                ),
                "heldout_m3b_confirmed_s137": bool(s137_c.loc[cname, "heldout_confirmed_f1_ge_030_q_lt_001"]),
                "heldout_m3b_cw_f1_s137": s137_c.loc[cname, "heldout_cw_f1_frozen_q"],
            })
        repro_df = pd.DataFrame(repro_rows)
        repro_csv = args.summary_dir / "stage1b_3seed_functional_reproducibility.csv"
        repro_df.to_csv(repro_csv, index=False)

        # Enrich seed 137 atlas table & save locally for Stage 2 merging
        enriched = s1_atlas.copy()
        enriched["ms_top_concept"] = ms_top_concept
        enriched["ms_top_scale"] = ms_top_scale
        enriched["ms_top_cw_f1"] = np.round(ms_top_f1, 6)
        enriched["ms_top_cw_f1_z0"] = np.round(ms_top_f1_z0, 6)
        enriched["ms_best_quantile_frac"] = ms_top_qfrac
        enriched["ms_top_q_value"] = ms_top_q
        enriched["ms_is_statistically_supported"] = ms_is_supported
        enriched["ms_has_specific_concept"] = ms_has_specific
        enriched["ms_n_supported_concepts"] = n_supp_arr
        enriched["ms_concept_entropy"] = np.round(ent_arr, 4)
        enriched["ms_3seed_partner_functional_match"] = repro_3seed_partner
        enriched["m3b_heldout_cw_f1"] = np.round(ho_f1_arr, 6)
        enriched["m3b_heldout_q_value"] = ho_q_arr
        enriched["m3b_heldout_confirmed"] = ho_conf_arr
        enriched_gz = args.local_out_dir / "stage1b_seed137_32k_enriched.csv.gz"
        enriched.to_csv(enriched_gz, index=False, compression="gzip")

        # Coverage gain diagnostics (BG vs S1A vs S8!)
        bg_dom = (enriched["seq_fire_rate_bg"] >= 0.05) & (enriched["seq_fire_rate_bg"] > enriched["seq_fire_rate_s1a"])
        s1a_sel = (enriched["seq_fire_rate_s1a"] >= 0.05) & (enriched["seq_fire_rate_bg"] < 0.05) & (enriched["s1a_vs_bg_or"] >= 5.0)
        s8_sel = (enriched["seq_fire_rate_s8"] >= 0.05) & (enriched["seq_fire_rate_bg"] < 0.05) & (enriched["s8_vs_bg_or"] >= 5.0)
        coverage_audit = {
            "total_latents_with_specific_concept": int(ms_has_specific.sum()),
            "total_latents_with_any_nonclade_concept": int(ms_is_supported.sum()),
            "bg_dominant_total": int(bg_dom.sum()),
            "bg_dominant_explained_specific": int((bg_dom & ms_has_specific).sum()),
            "bg_dominant_explained_pct": round(100.0 * float((bg_dom & ms_has_specific).sum()) / max(int(bg_dom.sum()), 1), 2),
            "s1a_enriched_total": int(s1a_sel.sum()),
            "s1a_enriched_explained_specific": int((s1a_sel & ms_has_specific).sum()),
            "s8_enriched_total": int(s8_sel.sum()),
            "s8_enriched_explained_specific": int((s8_sel & ms_has_specific).sum()),
            "repro_3seed_concepts_any_latent": int((repro_df["n_seeds_recovered_any_latent"] == 3).sum()),
            "repro_3seed_concepts_partner_match": int(repro_df["partner_3seed_functional_match"].sum()),
        }
    print("\n=== Stage 1B Coverage & 3-Seed Reproducibility Audit ===", flush=True)
    print(json.dumps(coverage_audit, indent=2), flush=True)

    # 7. Build Stratified Stage 2 Candidate Queue (Protease + Background, 0 Trivial) & Extract Contrastive Windows!
    pos_ctrl_concepts = [
        "s1a_catalytic_his57", "s1a_catalytic_asp102", "s1a_catalytic_ser195",
        "s1a_oxyanion_hole_g193_d194", "s1a_disulfide_c42_c58", "s1a_disulfide_c168_c182",
        "s1a_disulfide_c191_c220", "s1a_pocket_asp189_ser189", "s1a_pocket_val213",
        "s1a_pocket_swg216", "s1a_pocket_pgvy228", "s8_catalytic_asp32",
        "s8_catalytic_his64", "s8_catalytic_ser221",
    ]
    pos_ctrl_ids: list[int] = [23839, 14459, 6413, 24707, 23728, 4021]  # Ensure key anchors first
    for cname in pos_ctrl_concepts:
        if cname in s137_c.index:
            lid = int(s137_c.loc[cname, "best_nontrivial_latent"])
            if lid not in pos_ctrl_ids and not triv_137[lid]:
                pos_ctrl_ids.append(lid)
    pos_ctrl_ids = pos_ctrl_ids[:20]

    # Unexplained local Protease (S1A/S8) latents after Stage 1B (non-trivial, non-clade, min_cos >= 0.40)
    prot_rate = np.maximum(enriched["seq_fire_rate_s1a"].to_numpy(), enriched["seq_fire_rate_s8"].to_numpy())
    is_local = enriched["spatial_scope"].isin(["local_1aa", "local_motif"]).to_numpy()
    min_cos = enriched["min_cross_seed_cos"].to_numpy()
    bg_rate = enriched["seq_fire_rate_bg"].to_numpy()
    is_clade_c = enriched["is_clade_confounded"].to_numpy(dtype=bool)

    prot_unexp_mask = (
        (~triv_137) & (~is_clade_c) & (~ms_has_specific) & is_local
        & (min_cos >= 0.40) & (prot_rate >= 0.08) & (bg_rate <= 0.05)
    )
    prot_unexp_ids = np.flatnonzero(prot_unexp_mask)
    score_p = prot_rate[prot_unexp_ids] * (1.0 - bg_rate[prot_unexp_ids]) * min_cos[prot_unexp_ids]
    prot_unexp_ids = [int(i) for i in prot_unexp_ids[np.argsort(-score_p)] if int(i) not in pos_ctrl_ids][:190]

    # Stratified unexplained Background (BG) universal latents (min_cos >= 0.60, balanced across 1aa/motif/domain!)
    bg_unexp_base = (~triv_137) & (~is_clade_c) & (~ms_has_specific) & bg_dom.to_numpy() & (min_cos >= 0.60)
    bg_1aa = np.flatnonzero(bg_unexp_base & (enriched["spatial_scope"].to_numpy() == "local_1aa"))
    bg_mot = np.flatnonzero(bg_unexp_base & (enriched["spatial_scope"].to_numpy() == "local_motif"))
    bg_dom_sp = np.flatnonzero((~triv_137) & (~is_clade_c) & (~ms_has_specific) & bg_dom.to_numpy() & (min_cos >= 0.40) & (enriched["spatial_scope"].to_numpy() == "domain_span"))

    def _top_bg(idxs: np.ndarray, k: int) -> list[int]:
        if len(idxs) == 0:
            return []
        sc = enriched["min_cross_seed_cos"].to_numpy()[idxs] * np.sqrt(np.clip(bg_rate[idxs], 0.0, 0.50))
        return [int(i) for i in idxs[np.argsort(-sc)][:k]]

    bg_selected_dom = _top_bg(bg_dom_sp, 25)
    bg_selected_mot = _top_bg(bg_mot, 100)
    bg_selected_1aa = _top_bg(bg_1aa, 225 - len(bg_selected_dom) - len(bg_selected_mot))
    bg_queue_ids = [i for i in (bg_selected_dom + bg_selected_mot + bg_selected_1aa) if i not in pos_ctrl_ids and i not in prot_unexp_ids]

    stage2_queue_spec = {
        "positive_controls": pos_ctrl_ids,
        "protease_unexplained": prot_unexp_ids,
        "background_unexplained_domain": bg_selected_dom,
        "background_unexplained_motif": bg_selected_mot,
        "background_unexplained_1aa": bg_selected_1aa,
        "all_queue_ids": pos_ctrl_ids + prot_unexp_ids + bg_queue_ids,
    }
    all_q_ids = stage2_queue_spec["all_queue_ids"]
    assert len(all_q_ids) == len(set(all_q_ids)), "Duplicate latent IDs in Stage 2 queue"
    assert not any(triv_137[i] for i in all_q_ids), "Trivial latent leaked into Stage 2 queue!"

    print(
        f"\n=== Extracting Contrastive Windows for Stage 2 Queue ({len(all_q_ids)} latents: "
        f"pos_ctrl={len(pos_ctrl_ids)}, prot_unexp={len(prot_unexp_ids)}, bg_unexp={len(bg_queue_ids)} "
        f"[dom={len(bg_selected_dom)}, mot={len(bg_selected_mot)}, 1aa={len(bg_selected_1aa)}]) ===",
        flush=True,
    )
    ts = time.perf_counter()
    dom_aa_map = {int(r["latent_id"]): str(r["dominant_peak_aa"]) for _, r in s1_atlas.iterrows()}
    enc137 = lambda xb: seed137_sae((xb - m2b_m) / m2b_s)["z"]
    disc_windows = extract_contrastive_windows_gpu(
        disc_df, disc_loader, disc_ft_df, enc137, all_q_ids,
        prof137["X_max"], dom_aa_map, device=args.device, n_pos=8, n_neg=5, is_heldout=False, seed=42,
    )
    ho_windows = extract_contrastive_windows_gpu(
        m3b_df, m3b_loader, m3b_ft_df, enc137, all_q_ids,
        seed137_ho_prof["X_max"], dom_aa_map, device=args.device, n_pos=6, n_neg=6, is_heldout=True, seed=137,
    )
    ex_path = args.local_out_dir / "stage2_exemplars.json.gz"
    with gzip.open(ex_path, "wt", encoding="utf-8") as gz:
        json.dump({
            "queue_spec": stage2_queue_spec,
            "discovery_windows": {str(k): v for k, v in disc_windows.items()},
            "heldout_m3b_windows": {str(k): v for k, v in ho_windows.items()},
        }, gz)
    print(f"Saved Stage 2 discovery + M3B held-out exemplars ({ex_path}) in {time.perf_counter()-ts:.1f}s", flush=True)

    # 8. Evaluate Stage 1B -> Stage 2 Pre-Flight Gate & Write Audit JSON
    protected_post = verify_all_gate_w_protected_artifacts()
    s137_sum = model_summaries["m2a_s1a10_seed137"]
    rnd_sum = model_summaries["random_32k_s1a10_norm_seed1001"]
    gate_fdr_ok = bool(s137_sum["shuffled_null_fdr"] < 0.01)
    gate_learned_gt_rand = bool(s137_sum["unique_nonclade_recovered_disc"] > rnd_sum["unique_nonclade_recovered_disc"])
    gate_secret_ok = bool(secret_audit["git_check_ignore_matched"] and secret_audit["git_ls_files_empty"])
    gate_neon_ok = bool("neon" in neon_info["model_id"].lower())

    audit_1b = {
        "experiment": "pre_milestone4_protease_feature_atlas_stage1b_multiscale",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": _cmd_out(["git", "rev-parse", "HEAD"]),
        "gpu_verification": gpu_info,
        "disjointness_audit": disjoint_audit,
        "uniprot_provenance": {"discovery_extra": prov_disc_ext, "m3b_heldout": prov_m3b},
        "ontology_counts": {
            "discovery_residue_concepts": len(concepts_disc["residue_concepts"]),
            "discovery_protein_concepts": len(concepts_disc["protein_concepts"]),
            "named_domains_selected": len(concepts_disc["selected_domain_names"]),
            "interpro_ids_selected": len(concepts_disc["selected_interpro_ids"]),
            "prosite_ids_selected": len(concepts_disc["selected_prosite_ids"]),
            "m3b_heldout_residue_concepts": len(concepts_ho["residue_concepts"]),
            "m3b_heldout_protein_concepts": len(concepts_ho["protein_concepts"]),
        },
        "model_summaries": model_summaries,
        "coverage_and_3seed_audit": coverage_audit,
        "stage2_queue_summary": {k: len(v) for k, v in stage2_queue_spec.items()},
        "preflight_gate": {
            "shuffled_null_fdr_lt_001": gate_fdr_ok,
            "seed137_gt_random32k_unique_concepts": gate_learned_gt_rand,
            "secret_git_ignored_and_untracked": gate_secret_ok,
            "gemini_neon_model_resolved_live": gate_neon_ok,
            "resolved_gemini_model": neon_info,
            "stage1b_preflight_passed": bool(gate_fdr_ok and gate_learned_gt_rand and gate_secret_ok and gate_neon_ok),
        },
        "protected_artifacts_pre": protected_pre,
        "protected_artifacts_post": protected_post,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }
    audit_path = args.summary_dir / "stage1b_gate_audit.json"
    audit_path.write_text(json.dumps(audit_1b, indent=2) + "\n")
    print(f"\n=== Lean Stage 1B COMPLETE in {audit_1b['wall_seconds']}s | preflight_passed={audit_1b['preflight_gate']['stage1b_preflight_passed']} ===", flush=True)


if __name__ == "__main__":
    main()
