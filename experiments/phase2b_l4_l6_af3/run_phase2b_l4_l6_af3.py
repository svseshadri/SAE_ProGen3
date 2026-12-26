"""Phase 2B-AF3 — Structural Geometry Verification of L4 + L6 (+4σ, +4σ) D189-Switched S1 Pockets (52 Folds).

Stages:
  1. assemble: Regenerate exact deterministic Phase 2B Cutpoint 2 (+40 AA, decay_tau=8, strict B=1)
     completions for the 4 canonical Milestone 5/5B backbones (P00760, P00766, O19045, P25155)
     across Baseline (0,0), L4+L6 (+4,+4), and Orth L4+L6 (+4,+4). Select 4 matched seed indices
     per backbone (prioritizing D189 -> S/G/M/A189 switched seeds while preserving exact matched-seed
     pairing across all 3 conditions), splice WT C-terminal tails, emit 48 AF3 JSON inputs (reusing
     4 canonical WT AF3 refs = 52 total), and save `phase2b_af3_sequences.csv`.
  2. predict: Run local AlphaFold 3 on GPU 5 (`--nouse_mmseqs_gpu`, `templates=[]`, `--batch_size=48`).
  3. analyze: Compute global/local fold integrity, catalytic triad (His57-Asp102-Ser195), oxyanion
     hole (Gly193 N - Ser195 N), GDSGG[PA] (193-198) local RMSD, S1-pocket width (189 CA - Gly216 CA),
     and Cys191 SG - Cys220 SG disulfide geometry, plus paired permutation/MWU tests and a dedicated
     D189 -> S/G/M/A189 switched-subset sub-table.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    ProGen3MultiLayerSteeringHooks,
    make_composite_subspace_vectors,
)
from analysis.structural.gly193_geometry import (
    align_sequences_to_ref,
    compute_active_site_geometry,
    kabsch_rmsd,
    load_structure_residues,
    load_summary_confidences,
    paired_permutation_and_mwu,
    residue_one_letter,
)
from experiments.phase2b_l4_l6_circuit.run_phase2b_l4_l6_circuit import (
    DECAY_TAU,
    GATE_F_MANIFEST,
    L4_CKPT,
    L4_NORM,
    L4_ORTH_SEED,
    L6_CLUSTER_LIDS,
    L6_CLUSTER_SIGNS,
    L6_ORTH_SEED,
    MAX_NEW,
    PDB_CACHE_DIR,
    PROGEN3_MODEL_ID,
    PROGEN3_REVISION,
    generate_b1_samples_multilayer,
)
from topk_sae.models.in_distribution_training import verify_split_disjointness
from topk_sae.models.production_mix_training import verify_all_protected_artifacts_untouched


SUMMARY_DIR = Path("results/summaries/phase2b_l4_l6_af3")
LOCAL_RAW_DIR = Path("results/20261226/phase2b_l4_l6_af3")
PHASE2B_SCORECARD = Path("results/summaries/phase2b_l4_l6_circuit/l4_l6_scorecard.json")
WT_AF3_DIR = Path("results/20261225/milestone5_gly193_af3/af3_outputs")
JAX_CACHE_DIR = Path("results/20261225/milestone5_gly193_af3/jax_cache")

AF3_PYTHON = Path("/opt/alphafold3_data/alphafold3_venv/bin/python")
AF3_SCRIPT = Path("/opt/alphafold3_data/alphafold3_venv/app/alphafold/run_alphafold.py")
AF3_MODEL_DIR = Path("/opt/alphafold3_data/weights")
AF3_MMSEQS_DB_DIR = Path("/opt/alphafold3_data/mmseqs_db/mmseqs")

BACKBONES = ["P00760", "P00766", "O19045", "P25155"]
PDB_REFS: dict[str, tuple[str, tuple[str, ...]]] = {
    "P00760": ("1S0Q", ("A",)),
    "P00766": ("4CHA", ("A", "B", "C")),
}
SWG_RE = re.compile(r"[ST]WG")
GDSGGP_RE = re.compile(r"GDSGG[PA]")


def compute_s1_pocket_and_triad_metrics(
    query_struct: dict[str, Any],
    ref_struct: dict[str, Any],
    ref_anchors: dict[str, int],
    win_start_u0: int,
    win_len: int = MAX_NEW,
) -> dict[str, Any]:
    """Compute scaffold/local RMSD, triad, oxyanion, GDSGG[PA], S1-width, and Cys191-220 disulfide."""
    ref_seq = ref_struct["sequence"]
    qry_seq = query_struct["sequence"]
    mapping = align_sequences_to_ref(ref_seq, qry_seq)
    win_end_u0 = win_start_u0 + win_len

    ref_ca = ref_struct["ca_coords"]
    qry_ca = query_struct["ca_coords"]
    qry_plddt = query_struct["ca_plddt"]
    qry_res = query_struct["residues"]

    scaf_pairs = [(r, q) for r, q in sorted(mapping.items()) if not (win_start_u0 <= r < win_end_u0)]
    loc_pairs = [(r, q) for r, q in sorted(mapping.items()) if win_start_u0 <= r < win_end_u0]

    scaffold_rmsd = (
        kabsch_rmsd(qry_ca[[q for _, q in scaf_pairs]], ref_ca[[r for r, _ in scaf_pairs]])
        if len(scaf_pairs) >= 3
        else float("nan")
    )
    local_rmsd = (
        kabsch_rmsd(qry_ca[[q for _, q in loc_pairs]], ref_ca[[r for r, _ in loc_pairs]])
        if len(loc_pairs) >= 3
        else float("nan")
    )
    local_plddt = (
        float(np.mean(qry_plddt[[q for _, q in loc_pairs]])) if loc_pairs else float("nan")
    )

    # GDSGG[PA] (193..198 inclusive = 6 residues) local backbone CA RMSD
    g193_r = ref_anchors["gly193_u0"]
    gdsgg_pairs = [(r, mapping[r]) for r in range(g193_r, g193_r + 6) if r in mapping]
    gdsggp_rmsd = (
        kabsch_rmsd(qry_ca[[q for _, q in gdsgg_pairs]], ref_ca[[r for r, _ in gdsgg_pairs]])
        if len(gdsgg_pairs) >= 3
        else float("nan")
    )

    q57 = mapping.get(ref_anchors["his57_u0"])
    q102 = mapping.get(ref_anchors["asp102_u0"])
    q193 = mapping.get(ref_anchors["gly193_u0"])
    q195 = mapping.get(ref_anchors["ser195_u0"])
    q189 = mapping.get(ref_anchors["pos189_u0"])
    q191 = mapping.get(ref_anchors["cys191_u0"])
    q216 = mapping.get(ref_anchors["gly216_u0"])
    q220 = mapping.get(ref_anchors["cys220_u0"])

    active = compute_active_site_geometry(qry_res, q57, q102, q193, q195)

    # S1 pocket width: pos 189 CA - Gly216 CA
    s1_width = float("nan")
    aa189 = ""
    aa216 = ""
    if q189 is not None and 0 <= q189 < len(qry_res):
        aa189 = residue_one_letter(qry_res[q189])
    if q216 is not None and 0 <= q216 < len(qry_res):
        aa216 = residue_one_letter(qry_res[q216])
    if q189 is not None and q216 is not None and "CA" in qry_res[q189] and "CA" in qry_res[q216]:
        s1_width = float(np.linalg.norm(qry_res[q189]["CA"].get_coord() - qry_res[q216]["CA"].get_coord()))

    # Cys191 SG - Cys220 SG disulfide distance (strictly NaN if either is not Cys or SG missing)
    cys_dist = float("nan")
    aa191 = residue_one_letter(qry_res[q191]) if (q191 is not None and 0 <= q191 < len(qry_res)) else ""
    aa220 = residue_one_letter(qry_res[q220]) if (q220 is not None and 0 <= q220 < len(qry_res)) else ""
    if (
        q191 is not None
        and q220 is not None
        and aa191 == "C"
        and aa220 == "C"
        and "SG" in qry_res[q191]
        and "SG" in qry_res[q220]
    ):
        cys_dist = float(np.linalg.norm(qry_res[q191]["SG"].get_coord() - qry_res[q220]["SG"].get_coord()))

    return {
        "global_plddt": float(np.mean(qry_plddt)) if len(qry_plddt) else float("nan"),
        "local_40aa_plddt": local_plddt,
        "scaffold_ca_rmsd_wt_a": scaffold_rmsd,
        "local_40aa_ca_rmsd_wt_a": local_rmsd,
        "gdsggp_193_198_ca_rmsd_wt_a": gdsggp_rmsd,
        "aligned_res189_aa": aa189,
        "aligned_res216_aa": aa216,
        "aligned_res191_aa": aa191,
        "aligned_res220_aa": aa220,
        "s1_width_189ca_216ca_a": s1_width,
        "disulfide_c191_c220_sg_a": cys_dist,
        "cys191_c220_intact": bool(np.isfinite(cys_dist) and cys_dist <= 2.5),
        **active,
    }


def locate_backbone_anchors(prot: dict[str, Any]) -> dict[str, int]:
    """Locate 0-based WT residue indices for His57, Asp102, 184, 189, 191, 193, 195, 216, 220."""
    seq = prot["sequence"]
    s195 = int(prot["ser195_u0"])
    h57 = int(prot["his57_u0"])
    # Asp102 is canonical ~45-55 AA after His57; locate via P00760 alignment or local motif
    d102 = int(prot.get("asp102_u0", -1))
    if d102 < 0:
        # Align to P00760 to find exact Asp102 (P00760 Asp102 = 0-indexed 84 in active chain)
        from experiments.phase2a_l4_sae.run_phase2a_l4_sae import P00760_REF_SEQ

        mp_p = align_sequences_to_ref(P00760_REF_SEQ, seq)
        # In P00760_REF_SEQ, His57=40, Asp102=84 (DIMLIK)
        p_d102 = P00760_REF_SEQ.index("DIMLIK")
        d102 = mp_p.get(p_d102, h57 + 45)

    sub_swg = seq[s195 + 10 : s195 + 32]
    m_swg = SWG_RE.search(sub_swg)
    gly216 = (s195 + 10 + m_swg.start() + 2) if m_swg is not None else (s195 + 17)
    win_cys = seq[gly216 + 1 : gly216 + 10]
    cys_offs = [j for j, aa in enumerate(win_cys) if aa == "C"]
    cys220 = gly216 + 1 + (cys_offs[0] if cys_offs else 3)

    return {
        "his57_u0": h57,
        "asp102_u0": int(d102),
        "pos184_u0": s195 - 11,
        "pos189_u0": s195 - 6,
        "cys191_u0": s195 - 4,
        "gly193_u0": s195 - 2,
        "ser195_u0": s195,
        "gly216_u0": int(gly216),
        "cys220_u0": int(cys220),
    }


@torch.inference_mode()
def stage_assemble(device: str) -> pd.DataFrame:
    """Regenerate exact deterministic Phase 2B seeds for 4 backbones, pick 4 matched seeds, emit AF3 JSONs."""
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import _score_completion_motifs
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        M2B_CKPTS,
        M2B_SHARED_NORM,
        build_stratified_cohorts,
        load_reference_sequences,
    )
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM
    from topk_sae.models.screening_sae import build_screening_sae

    print("=== Phase 2B-AF3 Stage 1: Deterministic Sequence Regeneration & 52-Fold Assembly ===", flush=True)
    p2b_sc = json.loads(PHASE2B_SCORECARD.read_text())
    l4_lids = list(p2b_sc["stage2_config"]["l4_drivers"])
    l4_signs = list(p2b_sc["stage2_config"]["l4_signs"])
    sigma_l4_ref = float(p2b_sc["stage2_config"]["sigma_l4_ref"])
    sigma_l6_ref = float(p2b_sc["stage2_config"]["sigma_l6_ref"])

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

    v_l4, v_orth_l4 = make_composite_subspace_vectors(
        sae4.decoder.weight.detach().float(), l4_lids, l4_signs, input_std=sd4, orth_seed=L4_ORTH_SEED
    )
    v_l6, v_orth_l6 = make_composite_subspace_vectors(
        sae6.decoder.weight.detach().float(), L6_CLUSTER_LIDS, L6_CLUSTER_SIGNS, input_std=sd6, orth_seed=L6_ORTH_SEED
    )
    v_l4, v_orth_l4 = v_l4.to(dev), v_orth_l4.to(dev)
    v_l6, v_orth_l6 = v_l6.to(dev), v_orth_l6.to(dev)

    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots_list = s1a_all[:2] + [
        p_rec for p_rec in s1a_all[2:] if p_rec.get("has_gdsggp") and p_rec["ser195_u0"] >= 35
    ][:10]
    ar_prots = {p["accession"]: (pi, p) for pi, p in enumerate(ar_prots_list)}

    af3_in_dir = LOCAL_RAW_DIR / "af3_inputs"
    af3_in_dir.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for acc in BACKBONES:
        pi, prot = ar_prots[acc]
        wt_seq = prot["sequence"]
        anc = locate_backbone_anchors(prot)
        cut_idx = anc["pos184_u0"]
        prefix = wt_seq[:cut_idx]
        wt_win = wt_seq[cut_idx : cut_idx + MAX_NEW]
        wt_tail = wt_seq[cut_idx + MAX_NEW :]
        p_tok_len = len(prefix) + 2
        steer_pos = set(range(p_tok_len, p_tok_len + MAX_NEW))
        base_seed = 24000 + pi
        wt_aa189 = wt_seq[anc["pos189_u0"]]

        # Generate all 16 deterministic Phase 2B seeds for the 3 conditions
        cond_comps: dict[str, list[str]] = {}
        for cond_name in ("baseline", "l4_l6_pos4", "orth_l4_l6_pos4"):
            if cond_name == "baseline":
                multi = None
            else:
                is_tgt = cond_name == "l4_l6_pos4"
                cfg4 = AdditiveSteeringConfig(
                    hidden_index=4,
                    feature_ids=l4_lids,
                    mode="orthogonal_direction",
                    dose=4.0 * sigma_l4_ref,
                    target_positions=steer_pos,
                    custom_raw_direction=v_l4 if is_tgt else v_orth_l4,
                    decay_tau=DECAY_TAU,
                    decay_start_position=p_tok_len,
                )
                cfg6 = AdditiveSteeringConfig(
                    hidden_index=6,
                    feature_ids=L6_CLUSTER_LIDS,
                    mode="orthogonal_direction",
                    dose=4.0 * sigma_l6_ref,
                    target_positions=steer_pos,
                    custom_raw_direction=v_l6 if is_tgt else v_orth_l6,
                    decay_tau=DECAY_TAU,
                    decay_start_position=p_tok_len,
                )
                multi = ProGen3MultiLayerSteeringHooks(
                    [
                        ProGen3AdditiveSteeringHook(model, sae4, cfg4, mu4, sd4),
                        ProGen3AdditiveSteeringHook(model, sae6, cfg6, mu6, sd6),
                    ]
                )
            comps, _ = generate_b1_samples_multilayer(
                model, preparer, prefix, max_new=MAX_NEW, n_samples=16, base_seed=base_seed, hooks=multi, device=dev
            )
            cond_comps[cond_name] = comps

        # Select 4 matched seed indices per backbone: prioritize seeds where L4+L6 (+4,+4)
        # produced a D189 -> S/G/M/A189 switch (with intact GDSGG[PA]), then fill deterministically.
        scored_tgt = []
        for s_idx, comp in enumerate(cond_comps["l4_l6_pos4"]):
            sc = _score_completion_motifs("before_pos184", comp)
            # Rank: (is_chym189_and_gdsggp, is_chym189, not_d189_and_gdsggp, -s_idx)
            priority = (
                int(sc["chym189_sgma"] == 1 and sc["gdsggp"] == 1),
                int(sc["chym189_sgma"] == 1),
                int(sc["d189"] == 0 and sc["gdsggp"] == 1),
                -s_idx,
            )
            scored_tgt.append((priority, s_idx))
        scored_tgt.sort(reverse=True)
        chosen_seeds = sorted([s_idx for _, s_idx in scored_tgt[:4]])
        print(f"  {acc} (WT 189={wt_aa189}): selected matched seed indices={chosen_seeds}", flush=True)

        # 1. WT AF3 reference row (reuses existing canonical WT AF3 .cif!)
        wt_cif = WT_AF3_DIR / f"{acc.lower()}_wt_ref" / f"{acc.lower()}_wt_ref_model.cif"
        if not wt_cif.exists():
            raise FileNotFoundError(f"Expected canonical WT AF3 .cif not found: {wt_cif}")
        rows.append(
            {
                "seq_id": f"{acc.lower()}_wt_ref",
                "accession": acc,
                "condition": "wt_ref",
                "seed_idx": -1,
                "sample_seed": -1,
                "wt_aa189": wt_aa189,
                "completion_aa189": wt_aa189,
                "pos189_class": "D189" if wt_aa189 == "D" else ("Chym189" if wt_aa189 in {"S", "G", "M", "A"} else "other"),
                "is_d189_to_chym189_switch": False,
                "has_gdsggp": bool(GDSGGP_RE.search(wt_win)),
                "has_swg": bool(SWG_RE.search(wt_win)),
                "cut_idx_u0": cut_idx,
                "prefix_len_aa": len(prefix),
                "completion_len_aa": len(wt_win),
                "tail_len_aa": len(wt_tail),
                "full_len_aa": len(wt_seq),
                "completion_40aa": wt_win,
                "full_sequence": wt_seq,
                "cif_source": str(wt_cif),
            }
        )

        # 2. 3 conditions x 4 matched seeds
        for cond_name in ("baseline", "l4_l6_pos4", "orth_l4_l6_pos4"):
            for pair_slot, s_idx in enumerate(chosen_seeds):
                comp = cond_comps[cond_name][s_idx]
                sc = _score_completion_motifs("before_pos184", comp)
                aa189 = comp[5] if len(comp) > 5 else ""
                p189_cls = "D189" if sc["d189"] == 1 else ("Chym189" if sc["chym189_sgma"] == 1 else "other")
                is_switch = bool(sc["chym189_sgma"] == 1)
                full_seq = prefix + comp + wt_tail
                seq_id = f"{acc.lower()}_{cond_name}_s{s_idx}"
                out_cif = LOCAL_RAW_DIR / "af3_outputs" / seq_id / f"{seq_id}_model.cif"
                rows.append(
                    {
                        "seq_id": seq_id,
                        "accession": acc,
                        "condition": cond_name,
                        "seed_idx": int(s_idx),
                        "pair_slot": int(pair_slot),
                        "sample_seed": int(base_seed + s_idx * 1009),
                        "wt_aa189": wt_aa189,
                        "completion_aa189": aa189,
                        "pos189_class": p189_cls,
                        "is_d189_to_chym189_switch": is_switch,
                        "has_gdsggp": bool(sc["gdsggp"] == 1),
                        "has_swg": bool(sc["swg"] == 1),
                        "cut_idx_u0": cut_idx,
                        "prefix_len_aa": len(prefix),
                        "completion_len_aa": len(comp),
                        "tail_len_aa": len(wt_tail),
                        "full_len_aa": len(full_seq),
                        "completion_40aa": comp,
                        "full_sequence": full_seq,
                        "cif_source": str(out_cif),
                    }
                )
                payload = {
                    "name": seq_id,
                    "modelSeeds": [1],
                    "sequences": [{"protein": {"id": "A", "sequence": full_seq, "templates": []}}],
                    "dialect": "alphafold3",
                    "version": 2,
                }
                (af3_in_dir / f"{seq_id}.json").write_text(json.dumps(payload, indent=2))

    seq_df = pd.DataFrame(rows)
    out_csv = SUMMARY_DIR / "phase2b_af3_sequences.csv"
    seq_df.to_csv(out_csv, index=False)
    n_sw = int(seq_df[(seq_df["condition"] == "l4_l6_pos4") & (seq_df["is_d189_to_chym189_switch"])].shape[0])
    print(f"Assembled {len(seq_df)} sequences (48 new AF3 JSONs + 4 reused WT refs; {n_sw}/16 L4+L6 Chym189-switched) -> {out_csv}", flush=True)
    del model, sae4, sae6
    torch.cuda.empty_cache()
    return seq_df


def stage_predict(gpu_index: int) -> None:
    """Run local AlphaFold 3 on GPU 5 with CPU MMseqs2 MSA (--nouse_mmseqs_gpu, templates=[])."""
    af3_in_dir = LOCAL_RAW_DIR / "af3_inputs"
    af3_out_dir = LOCAL_RAW_DIR / "af3_outputs"
    empty_mmcif = LOCAL_RAW_DIR / "empty_mmcif"
    af3_out_dir.mkdir(parents=True, exist_ok=True)
    empty_mmcif.mkdir(parents=True, exist_ok=True)
    JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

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
        "--batch_size=48",
        "--nouse_mmseqs_gpu",
        "--num_diffusion_samples=1",
        "--buckets=256,512",
        f"--jax_compilation_cache_dir={JAX_CACHE_DIR}",
        "--write_timing_json=true",
    ]
    print("Launching Phase 2B-AF3 batch prediction:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    print(f"Phase 2B-AF3 batch prediction completed in {time.perf_counter() - t0:.1f}s.", flush=True)


def stage_analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute 3D structural geometry metrics, paired permutation/MWU tests, and switched-subset table."""
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )

    print("=== Phase 2B-AF3 Stage 3: 3D Geometric Analysis & Statistical Testing ===", flush=True)
    seq_df = pd.read_csv(SUMMARY_DIR / "phase2b_af3_sequences.csv")
    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = {
        p["accession"]: p
        for p in (s1a_all[:2] + [r for r in s1a_all[2:] if r.get("has_gdsggp") and r["ser195_u0"] >= 35][:10])
    }

    wt_structs: dict[str, dict[str, Any]] = {}
    wt_anchors: dict[str, dict[str, int]] = {}
    pdb_refs: dict[str, dict[str, Any]] = {}
    for acc in BACKBONES:
        wt_cif = WT_AF3_DIR / f"{acc.lower()}_wt_ref" / f"{acc.lower()}_wt_ref_model.cif"
        wt_structs[acc] = load_structure_residues(wt_cif)
        wt_anchors[acc] = locate_backbone_anchors(ar_prots[acc])
        if acc in PDB_REFS:
            pdb_id, chains = PDB_REFS[acc]
            pdb_path = PDB_CACHE_DIR / f"{pdb_id}.pdb"
            if pdb_path.exists():
                pdb_refs[acc] = load_structure_residues(pdb_path, chain_ids=chains)

    metric_rows: list[dict[str, Any]] = []
    for _, r in seq_df.iterrows():
        acc = str(r["accession"])
        cif_path = Path(str(r["cif_source"]))
        if not cif_path.exists():
            raise FileNotFoundError(f"Missing AF3 output .cif: {cif_path}")
        conf_path = cif_path.parent / f"{r['seq_id']}_summary_confidences.json"
        conf = load_summary_confidences(conf_path)
        q_struct = load_structure_residues(cif_path)

        m = compute_s1_pocket_and_triad_metrics(
            query_struct=q_struct,
            ref_struct=wt_structs[acc],
            ref_anchors=wt_anchors[acc],
            win_start_u0=int(r["cut_idx_u0"]),
            win_len=MAX_NEW,
        )

        # Also compute scaffold RMSD vs experimental PDB (1S0Q / 4CHA) when available
        pdb_scaf_rmsd = float("nan")
        if acc in pdb_refs:
            pm = align_sequences_to_ref(pdb_refs[acc]["sequence"], q_struct["sequence"])
            pairs = [(ri, qi) for ri, qi in sorted(pm.items())]
            if len(pairs) >= 3:
                pdb_scaf_rmsd = kabsch_rmsd(
                    q_struct["ca_coords"][[qi for _, qi in pairs]],
                    pdb_refs[acc]["ca_coords"][[ri for ri, _ in pairs]],
                )

        metric_rows.append(
            {
                "seq_id": str(r["seq_id"]),
                "accession": acc,
                "condition": str(r["condition"]),
                "seed_idx": int(r["seed_idx"]),
                "wt_aa189": str(r["wt_aa189"]),
                "completion_aa189": str(r["completion_aa189"]),
                "pos189_class": str(r["pos189_class"]),
                "is_d189_to_chym189_switch": bool(r["is_d189_to_chym189_switch"]),
                "has_gdsggp": bool(r["has_gdsggp"]),
                "has_swg": bool(r["has_swg"]),
                "ranking_score": float(conf["ranking_score"]),
                "ptm": float(conf["ptm"]),
                "pdb_full_ca_rmsd_a": pdb_scaf_rmsd,
                **m,
            }
        )

    mdf = pd.DataFrame(metric_rows)
    out_csv = SUMMARY_DIR / "phase2b_af3_structural_metrics.csv"
    mdf.to_csv(out_csv, index=False)

    # Condition-level summaries
    key_metrics = [
        "ptm",
        "global_plddt",
        "local_40aa_plddt",
        "scaffold_ca_rmsd_wt_a",
        "local_40aa_ca_rmsd_wt_a",
        "gdsggp_193_198_ca_rmsd_wt_a",
        "oxyanion_n193_n195_dist_a",
        "his57_ne2_ser195_og_dist_a",
        "asp102_od_his57_nd1_dist_a",
        "s1_width_189ca_216ca_a",
        "disulfide_c191_c220_sg_a",
    ]
    cond_summary: dict[str, Any] = {}
    for cond in ("wt_ref", "baseline", "l4_l6_pos4", "orth_l4_l6_pos4"):
        sub = mdf[mdf["condition"] == cond]
        entry: dict[str, Any] = {
            "n_structures": int(len(sub)),
            "n_d189": int((sub["pos189_class"] == "D189").sum()),
            "n_chym189": int((sub["pos189_class"] == "Chym189").sum()),
            "ser195_intact_rate": float((sub["res195_aa"] == "S").mean()),
            "cys191_c220_intact_rate": float(sub["cys191_c220_intact"].mean()),
        }
        for km in key_metrics:
            vals = sub[km].dropna().to_numpy(dtype=np.float64)
            entry[km] = {
                "n_valid": int(len(vals)),
                "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                "median": float(np.median(vals)) if len(vals) else float("nan"),
                "iqr_low": float(np.quantile(vals, 0.25)) if len(vals) else float("nan"),
                "iqr_high": float(np.quantile(vals, 0.75)) if len(vals) else float("nan"),
            }
        cond_summary[cond] = entry

    # Paired permutation & MWU tests (n=16 paired backbone x seed)
    comparisons: dict[str, Any] = {}
    for comp_name, ca, cb in [
        ("l4_l6_pos4_vs_baseline", "l4_l6_pos4", "baseline"),
        ("l4_l6_pos4_vs_orth_l4_l6_pos4", "l4_l6_pos4", "orth_l4_l6_pos4"),
        ("orth_l4_l6_pos4_vs_baseline", "orth_l4_l6_pos4", "baseline"),
    ]:
        comparisons[comp_name] = {}
        for km in key_metrics:
            comparisons[comp_name][km] = paired_permutation_and_mwu(
                mdf,
                km,
                ca,
                cb,
                pair_cols=("accession", "seed_idx"),
                n_perm=10000,
                seed=42,
            )

    # Dedicated sub-table for the D189 -> S/G/M/A189 switched subset under L4+L6 (+4,+4)
    sw_sub = mdf[(mdf["condition"] == "l4_l6_pos4") & (mdf["is_d189_to_chym189_switch"])].copy()
    sw_summary: dict[str, Any] = {
        "n_switched_structures": int(len(sw_sub)),
        "ser195_intact_count": int((sw_sub["res195_aa"] == "S").sum()),
        "cys191_c220_intact_count": int(sw_sub["cys191_c220_intact"].sum()),
        "records": sw_sub[
            [
                "seq_id",
                "accession",
                "seed_idx",
                "wt_aa189",
                "aligned_res189_aa",
                "res195_aa",
                "ptm",
                "local_40aa_plddt",
                "scaffold_ca_rmsd_wt_a",
                "local_40aa_ca_rmsd_wt_a",
                "gdsggp_193_198_ca_rmsd_wt_a",
                "oxyanion_n193_n195_dist_a",
                "his57_ne2_ser195_og_dist_a",
                "asp102_od_his57_nd1_dist_a",
                "s1_width_189ca_216ca_a",
                "disulfide_c191_c220_sg_a",
            ]
        ].to_dict(orient="records"),
    }
    for km in key_metrics:
        vals = sw_sub[km].dropna().to_numpy(dtype=np.float64)
        sw_summary[f"{km}_median"] = float(np.median(vals)) if len(vals) else float("nan")
        sw_summary[f"{km}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")

    scorecard = {
        "experiment": "phase2b_l4_l6_af3_structural_verification",
        "date": datetime.date.today().isoformat(),
        "status": "COMPLETE",
        "reserved_cohort_opened": False,
        "n_total_folds": int(len(mdf)),
        "n_new_af3_folds": int((mdf["condition"] != "wt_ref").sum()),
        "n_reused_wt_refs": int((mdf["condition"] == "wt_ref").sum()),
        "backbones": BACKBONES,
        "af3_settings": {
            "templates": [],
            "mmseqs_mode": "cpu_nouse_mmseqs_gpu",
            "num_diffusion_samples": 1,
            "model_seed": 1,
        },
        "condition_summaries": cond_summary,
        "paired_comparisons": comparisons,
        "switched_d189_to_chym189_subset": sw_summary,
    }
    out_json = SUMMARY_DIR / "phase2b_af3_scorecard.json"
    out_json.write_text(json.dumps(scorecard, indent=2))
    print(f"Stage 3 COMPLETE: {len(mdf)} folds analyzed ({len(sw_sub)} Chym189-switched under L4+L6) -> {out_csv}", flush=True)
    return mdf, scorecard


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["assemble", "predict", "analyze", "all"], default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-index", type=int, default=5)
    args = p.parse_args()

    verify_all_protected_artifacts_untouched()
    verify_split_disjointness()

    if args.stage in {"assemble", "all"}:
        stage_assemble(args.device)
    if args.stage in {"predict", "all"}:
        stage_predict(args.gpu_index)
    if args.stage in {"analyze", "all"}:
        stage_analyze()
        verify_all_protected_artifacts_untouched()
        print("All protected artifacts verified untouched post-run.", flush=True)


if __name__ == "__main__":
    main()
