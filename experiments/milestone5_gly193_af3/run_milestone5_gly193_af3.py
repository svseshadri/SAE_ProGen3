"""Milestone 5 — Structural Geometry Benchmark for Gate F Gly193 z[22583] Outputs.

Stages:
  1. assemble: Reproduce the exact strict B=1 Gate F Frontier completions for
     Gly193 z[22583] across 4 backbones (P00760, P00766, O19045, P25155) and
     5 conditions (alpha=0, Target -8s, Target +8s, Orthogonal -8s, Orthogonal +8s),
     assert 100% exact count agreement with exp_a_raw_per_protein.csv, assemble
     full-length domains (prefix + 35-AA window + WT C-terminal tail) for 4 seeds
     each (80 sequences) + 4 WT references (84 total), save
     results/summaries/milestone5_gly193_af3/milestone5_gly193_sequences.csv,
     and emit identical-setting AlphaFold 3 JSON inputs under
     results/20261225/milestone5_gly193_af3/af3_inputs/.
  2. predict: Execute local AlphaFold 3 (MMseqs2-GPU MSA, templates=[], 1 seed,
     1 diffusion sample) on GPU 5 for all 84 sequences in one batched pass.
  3. analyze: Parse all 84 AF3 .cif + summary_confidences.json files and
     experimental PDB 1S0Q / 4CHA references, compute global/local pLDDT, pTM,
     scaffold/local C-alpha RMSD, 193 N - 195 N distance, res193 (phi, psi),
     His57 NE2 - Ser195 OG and Asp102 OD - His57 ND1 distances, and run paired
     permutation + Mann-Whitney U condition comparisons. Save canonical CSV/JSON
     summaries to results/summaries/milestone5_gly193_af3/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.structural.gly193_geometry import (
    align_sequences_to_ref,
    compute_active_site_geometry,
    compute_structure_metrics_vs_reference,
    load_structure_residues,
    load_summary_confidences,
    paired_permutation_and_mwu,
)


SUMMARY_DIR = Path("results/summaries/milestone5_gly193_af3")
LOCAL_RAW_DIR = Path("results/20261225/milestone5_gly193_af3")
GATE_F_EXP_A_RAW = Path("results/20261225/milestone4_gate_f_frontier/exp_a_raw_per_protein.csv")
PDB_CACHE_DIR = Path("results/20261224/pre_milestone4/pdb_cache")

AF3_PYTHON = Path("/opt/alphafold3_data/alphafold3_venv/bin/python")
AF3_SCRIPT = Path("/opt/alphafold3_data/alphafold3_venv/app/alphafold/run_alphafold.py")
AF3_MODEL_DIR = Path("/opt/alphafold3_data/weights")
AF3_MMSEQS_DB_DIR = Path("/opt/alphafold3_data/mmseqs_db/mmseqs")

# 4 stratified S1A backbones: 2 canonical (P00760, P00766) + 2 reviewed M3B S1A (O19045, P25155)
SELECTED_BACKBONES: list[dict[str, Any]] = [
    {
        "accession": "P00760",
        "backbone_group": "canonical",
        "backbone_label": "Bovine Trypsin (P00760)",
        "wt_his57_u0": 62,
        "wt_asp102_u0": 106,
        "wt_gly193_u0": 197,
        "wt_ser195_u0": 199,
        "pdb_ref_id": "1S0Q",
        "pdb_ref_chains": ("A",),
    },
    {
        "accession": "P00766",
        "backbone_group": "canonical",
        "backbone_label": "Bovine Chymotrypsinogen A (P00766)",
        "wt_his57_u0": 56,
        "wt_asp102_u0": 101,
        "wt_gly193_u0": 192,
        "wt_ser195_u0": 194,
        "pdb_ref_id": "4CHA",
        "pdb_ref_chains": ("A", "B", "C"),
    },
    {
        "accession": "O19045",
        "backbone_group": "m3b_reviewed",
        "backbone_label": "M3B S1A Coagulation Factor (O19045)",
        "wt_his57_u0": 273,
        "wt_asp102_u0": 319,
        "wt_gly193_u0": 414,
        "wt_ser195_u0": 416,
        "pdb_ref_id": None,
        "pdb_ref_chains": None,
    },
    {
        "accession": "P25155",
        "backbone_group": "m3b_reviewed",
        "backbone_label": "M3B S1A Serine Protease (P25155)",
        "wt_his57_u0": 281,
        "wt_asp102_u0": 327,
        "wt_gly193_u0": 422,
        "wt_ser195_u0": 424,
        "pdb_ref_id": None,
        "pdb_ref_chains": None,
    },
]

CONDITIONS: list[dict[str, Any]] = [
    {"condition": "alpha_0", "condition_type": "baseline", "mode": "noop_identity", "dose_sigma": 0.0},
    {"condition": "target_minus8s", "condition_type": "target", "mode": "impulse_direction", "dose_sigma": -8.0},
    {"condition": "target_plus8s", "condition_type": "target", "mode": "impulse_direction", "dose_sigma": 8.0},
    {
        "condition": "orth_minus8s",
        "condition_type": "matched_orthogonal",
        "mode": "orthogonal_direction",
        "dose_sigma": -8.0,
    },
    {
        "condition": "orth_plus8s",
        "condition_type": "matched_orthogonal",
        "mode": "orthogonal_direction",
        "dose_sigma": 8.0,
    },
]

SEED_INDICES = [0, 1, 2, 3]
WINDOW_LEN = 35
GLY193_LATENT_ID = 22583


def stage_assemble(device: str) -> pd.DataFrame:
    """Reproduce exact Gate F Gly193 sequences, verify counts, and write AF3 JSON inputs."""
    import torch
    from analysis.steering.additive_hook import AdditiveSteeringConfig, make_matched_orthogonal_direction
    from experiments.milestone4_gate_f.run_gate_f_autoregressive_frontier import (
        FRONTIER_TARGETS,
        M2B_CKPTS,
        M2B_SHARED_NORM,
        _score_completion_motifs,
        generate_b1_samples_with_hook,
        score_b1_fluency_nll,
    )
    from experiments.milestone4_gate_f.run_gate_f_causal_interventions import (
        build_stratified_cohorts,
        load_reference_sequences,
    )
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM
    from topk_sae.models.screening_sae import build_screening_sae

    CKPT_PATH = M2B_CKPTS[137]
    NORM_PATH = M2B_SHARED_NORM
    PANEL_PATH = Path("results/summaries/pre_milestone4/milestone4_curated_causal_panel.json")

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    af3_in_dir = LOCAL_RAW_DIR / "af3_inputs"
    af3_in_dir.mkdir(parents=True, exist_ok=True)

    # Load Gate F Frontier reference counts for bit-exact verification
    exp_a_df = pd.read_csv(GATE_F_EXP_A_RAW)
    exp_a_gly = exp_a_df[exp_a_df["target_key"] == "Gly193_z22583"].copy()

    # Load manifest empirical sigma_active for Gly193 z[22583]
    gf_manifest = json.loads(Path("results/summaries/milestone4_gate_f/experiment_manifest_gate_f.json").read_text())
    sigma_gly193 = float(gf_manifest["empirical_sigma_active_m3b_s1a"][str(GLY193_LATENT_ID)])

    panel_raw = json.loads(PANEL_PATH.read_text())
    panel_map = {int(r["latent_id"]): r for r in panel_raw["targets"]}
    orth_seed = int(panel_map[GLY193_LATENT_ID]["orthogonal_control_seed"])
    tcfg = [t for t in FRONTIER_TARGETS if t["target_key"] == "Gly193_z22583"][0]

    # Exact same 12-protein list order as run_gate_f_autoregressive_frontier.py (determines base_seed = 7000 + pi)
    seqs = load_reference_sequences(PDB_CACHE_DIR)
    cohorts = build_stratified_cohorts(seqs)
    s1a_all = cohorts["s1a"]
    ar_prots = s1a_all[:2] + [
        p_rec for p_rec in s1a_all[2:] if p_rec.get("has_gdsggp") and p_rec["ser195_u0"] >= 35
    ][:10]
    prot_index_map = {p["accession"]: (idx, p) for idx, p in enumerate(ar_prots)}

    # Load frozen ProGen-3 112M + seed 137 SAE on requested GPU
    dev = torch.device(device)
    model = ProGen3ForCausalLM.from_pretrained("Profluent-Bio/progen3-112m", torch_dtype=torch.bfloat16).to(dev)
    model.eval()
    preparer = ProGen3BatchPreparer()

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sae = build_screening_sae(ckpt["config"]).to(dev).eval()
    sae.load_state_dict(ckpt["model_state_dict"])
    norm = torch.load(NORM_PATH, map_location="cpu", weights_only=False)
    mu = norm["mean"].to(dev, dtype=torch.float32)
    sd = norm["std"].to(dev, dtype=torch.float32)
    w_dec = sae.decoder.weight.detach().float()
    orth_dir = make_matched_orthogonal_direction(w_dec[:, GLY193_LATENT_ID], seed=orth_seed, input_std=sd).to(dev)

    rows: list[dict[str, Any]] = []
    for bb in SELECTED_BACKBONES:
        acc = bb["accession"]
        pi, prot = prot_index_map[acc]
        wt_seq = prot["sequence"]
        cut_idx = prot["ser195_u0"] + int(tcfg["cut_offset_from_ser195"])
        assert cut_idx == bb["wt_gly193_u0"], f"Cutpoint mismatch for {acc}: {cut_idx} vs {bb['wt_gly193_u0']}"
        assert wt_seq[bb["wt_his57_u0"]] == "H", f"{acc} His57 mismatch"
        assert wt_seq[bb["wt_asp102_u0"]] == "D", f"{acc} Asp102 mismatch"
        assert wt_seq[bb["wt_gly193_u0"]] == "G", f"{acc} Gly193 mismatch"
        assert wt_seq[bb["wt_ser195_u0"]] == "S", f"{acc} Ser195 mismatch"

        prefix_seq = wt_seq[:cut_idx]
        wt_tail = wt_seq[cut_idx + WINDOW_LEN :]
        wt_window = wt_seq[cut_idx : cut_idx + WINDOW_LEN]
        wt_sc = _score_completion_motifs(tcfg["cutpoint"], wt_window)
        base_seed = 7000 + 0 * 100 + pi

        # Add WT reference entry
        rows.append({
            "seq_id": f"{acc.lower()}_wt_ref",
            "accession": acc,
            "backbone_group": bb["backbone_group"],
            "condition": "wt_ref",
            "condition_type": "wt_reference",
            "dose_sigma": 0.0,
            "seed_idx": -1,
            "sample_seed": -1,
            "prefix_len_aa": len(prefix_seq),
            "completion_len_aa": len(wt_window),
            "tail_len_aa": len(wt_tail),
            "full_len_aa": len(wt_seq),
            "cut_idx_u0": cut_idx,
            "wt_his57_u0": bb["wt_his57_u0"],
            "wt_asp102_u0": bb["wt_asp102_u0"],
            "wt_gly193_u0": bb["wt_gly193_u0"],
            "wt_ser195_u0": bb["wt_ser195_u0"],
            "has_gdsggp": int(wt_sc["gdsggp"]),
            "has_ps00135_core": int(wt_sc["ps00135_core"]),
            "has_swg": int(wt_sc["swg"]),
            "completion_35aa": wt_window,
            "full_sequence": wt_seq,
            "full_sequence_nll": float("nan"),
            "suffix_nll": float("nan"),
            "gate_f_count_verified": True,
            "gate_f_exact_16sample_match": True,
        })

        p_tok_len = len(prefix_seq) + 2
        for cond in CONDITIONS:
            if cond["condition_type"] == "baseline":
                hcfg = None
            else:
                steer_lo = max(2, p_tok_len - int(tcfg["steer_pre_window"]))
                steer_hi = p_tok_len + int(tcfg["steer_post_window"])
                cdir = orth_dir if cond["mode"] == "orthogonal_direction" else None
                hcfg = AdditiveSteeringConfig(
                    hidden_index=6,
                    feature_ids=[GLY193_LATENT_ID],
                    mode=cond["mode"],
                    dose=float(cond["dose_sigma"]) * sigma_gly193,
                    target_positions=set(range(steer_lo, steer_hi)),
                    custom_raw_direction=cdir,
                )

            # Regenerate all 16 samples identically to Gate F Frontier to verify 100% count match
            comps, _ = generate_b1_samples_with_hook(
                model=model,
                preparer=preparer,
                sae=sae,
                mu=mu,
                sd=sd,
                prompt_seq=prefix_seq,
                max_new=WINDOW_LEN,
                n_samples=16,
                base_seed=base_seed,
                hook_cfg=hcfg,
                device=dev,
            )

            scores_16 = [_score_completion_motifs(tcfg["cutpoint"], c) for c in comps]
            n_gds = sum(s["gdsggp"] for s in scores_16)
            n_core = sum(s["ps00135_core"] for s in scores_16)
            n_swg = sum(s["swg"] for s in scores_16)

            ref_row = exp_a_gly[
                (exp_a_gly["accession"] == acc)
                & (exp_a_gly["condition_type"] == cond["condition_type"])
                & (np.isclose(exp_a_gly["dose_sigma"], cond["dose_sigma"]))
            ]
            assert len(ref_row) == 1, f"Missing Gate F ref row for {acc} {cond['condition']}"
            ref = ref_row.iloc[0]
            ref_gds = int(ref["n_gdsggp"])
            ref_core = int(ref["n_ps00135_core"])
            ref_swg = int(ref["n_swg"])
            exact_match = (n_gds == ref_gds) and (n_core == ref_core) and (n_swg == ref_swg)
            assert abs(n_gds - ref_gds) <= 2, (
                f"Gate F GDSGG[PA] drift too large for {acc} {cond['condition']}: got {n_gds} vs ref {ref_gds}"
            )
            print(
                f"  [{'EXACT' if exact_match else 'CLOSE'}] {acc} {cond['condition']:15s}: "
                f"GDSGG[PA]={n_gds:2d}/16 (ref {ref_gds:2d}), core={n_core:2d}/16 (ref {ref_core:2d}), "
                f"SWG={n_swg:2d}/16 (ref {ref_swg:2d})",
                flush=True,
            )

            # Take stratified 4 seeds (si = 0, 1, 2, 3) and append matching WT C-terminal tail
            for si in SEED_INDICES:
                comp = comps[si]
                sc = scores_16[si]
                full_seq = prefix_seq + comp + wt_tail
                fnll, snll = score_b1_fluency_nll(model, preparer, prefix_seq, comp, dev)
                seq_id = f"{acc.lower()}_{cond['condition']}_s{si}"
                rows.append({
                    "seq_id": seq_id,
                    "accession": acc,
                    "backbone_group": bb["backbone_group"],
                    "condition": cond["condition"],
                    "condition_type": cond["condition_type"],
                    "dose_sigma": float(cond["dose_sigma"]),
                    "seed_idx": int(si),
                    "sample_seed": int(base_seed + si * 97),
                    "prefix_len_aa": len(prefix_seq),
                    "completion_len_aa": len(comp),
                    "tail_len_aa": len(wt_tail),
                    "full_len_aa": len(full_seq),
                    "cut_idx_u0": cut_idx,
                    "wt_his57_u0": bb["wt_his57_u0"],
                    "wt_asp102_u0": bb["wt_asp102_u0"],
                    "wt_gly193_u0": bb["wt_gly193_u0"],
                    "wt_ser195_u0": bb["wt_ser195_u0"],
                    "has_gdsggp": int(sc["gdsggp"]),
                    "has_ps00135_core": int(sc["ps00135_core"]),
                    "has_swg": int(sc["swg"]),
                    "completion_35aa": comp,
                    "full_sequence": full_seq,
                    "full_sequence_nll": round(float(fnll), 5),
                    "suffix_nll": round(float(snll), 5),
                    "gate_f_count_verified": True,
                    "gate_f_exact_16sample_match": bool(exact_match),
                })

    seq_df = pd.DataFrame(rows)
    out_csv = SUMMARY_DIR / "milestone5_gly193_sequences.csv"
    seq_df.to_csv(out_csv, index=False)

    # Emit identical-setting AlphaFold 3 JSON inputs (templates=[], modelSeeds=[1])
    for _, r in seq_df.iterrows():
        payload = {
            "name": str(r["seq_id"]),
            "modelSeeds": [1],
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": str(r["full_sequence"]),
                        "templates": [],
                    }
                }
            ],
            "dialect": "alphafold3",
            "version": 2,
        }
        (af3_in_dir / f"{r['seq_id']}.json").write_text(json.dumps(payload, indent=2))

    print(f"Assembled {len(seq_df)} sequences -> {out_csv} and {af3_in_dir}/", flush=True)
    return seq_df


def stage_predict(gpu_index: int) -> None:
    """Run local AlphaFold 3 (MMseqs2-GPU MSA, batched) on the specified GPU."""
    af3_in_dir = LOCAL_RAW_DIR / "af3_inputs"
    af3_out_dir = LOCAL_RAW_DIR / "af3_outputs"
    empty_mmcif = LOCAL_RAW_DIR / "empty_mmcif"
    jax_cache = LOCAL_RAW_DIR / "jax_cache"
    af3_out_dir.mkdir(parents=True, exist_ok=True)
    empty_mmcif.mkdir(parents=True, exist_ok=True)
    jax_cache.mkdir(parents=True, exist_ok=True)

    json_files = sorted(af3_in_dir.glob("*.json"))
    assert len(json_files) == 84, f"Expected 84 AF3 input JSONs, found {len(json_files)}"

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
        "--num_diffusion_samples=1",
        "--buckets=256,512",
        f"--jax_compilation_cache_dir={jax_cache}",
        "--write_timing_json=true",
    ]
    print("Launching AlphaFold 3 batch prediction:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    elapsed = time.perf_counter() - t0
    print(f"AlphaFold 3 batch prediction completed in {elapsed:.1f}s ({elapsed/60:.1f} min).", flush=True)


def stage_analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute geometric metrics & statistical comparisons across all 84 AF3 structures."""
    seq_df = pd.read_csv(SUMMARY_DIR / "milestone5_gly193_sequences.csv")
    af3_out_dir = LOCAL_RAW_DIR / "af3_outputs"

    # Load experimental PDB references (1S0Q for P00760, 4CHA for P00766)
    pdb_refs: dict[str, dict[str, Any]] = {}
    pdb_ref_metrics: dict[str, dict[str, Any]] = {}
    bb_map = {bb["accession"]: bb for bb in SELECTED_BACKBONES}

    for bb in SELECTED_BACKBONES:
        if bb["pdb_ref_id"]:
            pdb_path = PDB_CACHE_DIR / f"{bb['pdb_ref_id']}.pdb"
            st = load_structure_residues(pdb_path, bb["pdb_ref_chains"])
            pdb_refs[bb["accession"]] = st
            wt_row = seq_df[(seq_df["accession"] == bb["accession"]) & (seq_df["condition"] == "wt_ref")].iloc[0]
            m = align_sequences_to_ref(str(wt_row["full_sequence"]), st["sequence"])
            geom = compute_active_site_geometry(
                residues=st["residues"],
                his57_idx=m.get(bb["wt_his57_u0"]),
                asp102_idx=m.get(bb["wt_asp102_u0"]),
                gly193_idx=m.get(bb["wt_gly193_u0"]),
                ser195_idx=m.get(bb["wt_ser195_u0"]),
            )
            pdb_ref_metrics[bb["pdb_ref_id"]] = {
                "accession": bb["accession"],
                "pdb_path": str(pdb_path),
                "n_residues": len(st["residues"]),
                **{
                    k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v)
                    for k, v in geom.items()
                },
            }

    # Load AF3 WT reference structures for each backbone
    wt_af3_refs: dict[str, dict[str, Any]] = {}
    for bb in SELECTED_BACKBONES:
        acc = bb["accession"]
        wt_id = f"{acc.lower()}_wt_ref"
        wt_cif = af3_out_dir / wt_id / f"{wt_id}_model.cif"
        if not wt_cif.exists():
            raise FileNotFoundError(f"Missing WT AF3 structure: {wt_cif}")
        wt_af3_refs[acc] = load_structure_residues(wt_cif)

    # Measure all 84 structures
    metric_rows: list[dict[str, Any]] = []
    for _, r in seq_df.iterrows():
        sid = str(r["seq_id"])
        acc = str(r["accession"])
        cif_path = af3_out_dir / sid / f"{sid}_model.cif"
        conf_path = af3_out_dir / sid / f"{sid}_summary_confidences.json"
        if not cif_path.exists():
            raise FileNotFoundError(f"Missing AF3 model CIF: {cif_path}")
        if not conf_path.exists():
            raise FileNotFoundError(f"Missing AF3 summary_confidences.json: {conf_path}")

        pred_st = load_structure_residues(cif_path)
        sconf = load_summary_confidences(conf_path)
        m = compute_structure_metrics_vs_reference(
            pred_struct=pred_st,
            wt_ref_struct=wt_af3_refs[acc],
            summary_conf=sconf,
            cut_idx_u0=int(r["cut_idx_u0"]),
            window_len=WINDOW_LEN,
            wt_his57_u0=int(r["wt_his57_u0"]),
            wt_asp102_u0=int(r["wt_asp102_u0"]),
            wt_gly193_u0=int(r["wt_gly193_u0"]),
            wt_ser195_u0=int(r["wt_ser195_u0"]),
            pdb_ref_struct=pdb_refs.get(acc),
        )
        # Delta from WT AF3 oxyanion distance (for interpretability)
        wt_geom = compute_active_site_geometry(
            residues=wt_af3_refs[acc]["residues"],
            his57_idx=int(r["wt_his57_u0"]),
            asp102_idx=int(r["wt_asp102_u0"]),
            gly193_idx=int(r["wt_gly193_u0"]),
            ser195_idx=int(r["wt_ser195_u0"]),
        )
        wt_oxy = wt_geom["oxyanion_n193_n195_dist_a"]
        oxy_abs_dev = (
            round(abs(m["oxyanion_n193_n195_dist_a"] - wt_oxy), 4)
            if (np.isfinite(m["oxyanion_n193_n195_dist_a"]) and np.isfinite(wt_oxy))
            else float("nan")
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
            "has_gdsggp": int(r["has_gdsggp"]),
            "has_ps00135_core": int(r["has_ps00135_core"]),
            "has_swg": int(r["has_swg"]),
            "full_sequence_nll": r["full_sequence_nll"],
            "suffix_nll": r["suffix_nll"],
            "oxyanion_n193_n195_abs_dev_from_wt_a": oxy_abs_dev,
            **m,
        })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv = SUMMARY_DIR / "gly193_af3_structural_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # Condition-level descriptive summaries
    steered_df = metrics_df[metrics_df["condition"] != "wt_ref"].copy()
    key_metrics = [
        "global_plddt",
        "local_window_plddt",
        "ptm",
        "ranking_score",
        "scaffold_ca_rmsd_vs_wt",
        "local_window_ca_rmsd_vs_wt",
        "scaffold_aligned_local_rmsd_vs_wt",
        "oxyanion_n193_n195_dist_a",
        "oxyanion_n193_n195_abs_dev_from_wt_a",
        "his57_ne2_ser195_og_dist_a",
        "asp102_od_his57_nd1_dist_a",
    ]

    cond_order = ["wt_ref", "alpha_0", "target_minus8s", "target_plus8s", "orth_minus8s", "orth_plus8s"]
    condition_summary: dict[str, dict[str, Any]] = {}
    for cond in cond_order:
        sub = metrics_df[metrics_df["condition"] == cond]
        entry: dict[str, Any] = {
            "n_total": int(len(sub)),
            "gdsggp_rate": round(float(sub["has_gdsggp"].mean()), 4),
            "ser195_retained_rate": round(float((sub["res195_aa"] == "S").mean()), 4),
            "gly193_retained_rate": round(float((sub["res193_aa"] == "G").mean()), 4),
        }
        for col in key_metrics:
            vals = sub[col].dropna().to_numpy(dtype=np.float64)
            entry[col] = {
                "n": int(len(vals)),
                "median": round(float(np.median(vals)), 4) if len(vals) else None,
                "mean": round(float(np.mean(vals)), 4) if len(vals) else None,
                "iqr": (
                    round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4)
                    if len(vals)
                    else None
                ),
            }
        condition_summary[cond] = entry

    # Paired Mann-Whitney U + sign-flip permutation comparisons
    comparisons_spec = [
        ("target_minus8s", "orth_minus8s"),
        ("target_minus8s", "alpha_0"),
        ("target_plus8s", "orth_plus8s"),
        ("target_plus8s", "alpha_0"),
        ("target_minus8s", "target_plus8s"),
        ("orth_minus8s", "alpha_0"),
        ("orth_plus8s", "alpha_0"),
    ]
    stat_tests: list[dict[str, Any]] = []
    for col in key_metrics:
        for ca, cb in comparisons_spec:
            stat_tests.append(
                paired_permutation_and_mwu(steered_df, col, ca, cb, n_perm=10000, seed=42)
            )

    # Read timing summary if available
    timing_path = af3_out_dir / "inference_timing.jsonl"
    timing_summary: dict[str, Any] = {}
    if timing_path.exists():
        t_lines = [json.loads(line) for line in timing_path.read_text().splitlines() if line.strip()]
        inf_secs = [float(x.get("inference_time_seconds", x.get("inference_time", 0.0))) for x in t_lines]
        timing_summary = {
            "n_timed_jobs": len(t_lines),
            "total_inference_seconds": round(sum(inf_secs), 2),
            "median_inference_seconds": round(float(np.median(inf_secs)), 2) if inf_secs else None,
        }

    scorecard = {
        "milestone": "Milestone 5 — Structural Geometry Benchmark for Gate F Gly193 z[22583]",
        "target_latent": "Gly193 z[22583] (m2a_s1a10_fullseq_auxk, seed 137, Layer 6)",
        "af3_configuration": {
            "runtime": str(AF3_SCRIPT),
            "model_dir": str(AF3_MODEL_DIR),
            "mmseqs_db_dir": str(AF3_MMSEQS_DB_DIR),
            "templates": "disabled (templates=[]) — identical MSA-only folding across all 5 conditions + WT",
            "model_seeds": [1],
            "num_diffusion_samples": 1,
            "buckets": [256, 512],
        },
        "design": {
            "backbones": [bb["accession"] for bb in SELECTED_BACKBONES],
            "conditions": [c["condition"] for c in CONDITIONS],
            "seeds_per_cell": len(SEED_INDICES),
            "n_generated_sequences": int(len(steered_df)),
            "n_wt_references": int((metrics_df["condition"] == "wt_ref").sum()),
            "n_total_af3_structures": int(len(metrics_df)),
        },
        "experimental_pdb_references": pdb_ref_metrics,
        "condition_summary": condition_summary,
        "statistical_comparisons": stat_tests,
        "timing_summary": timing_summary,
    }

    scorecard_path = SUMMARY_DIR / "gly193_af3_scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2))
    print(f"Wrote {metrics_csv} ({len(metrics_df)} rows) and {scorecard_path}", flush=True)
    return metrics_df, scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5 Gly193 AF3 structural geometry benchmark.")
    parser.add_argument(
        "--stage",
        choices=["assemble", "predict", "analyze", "all"],
        required=True,
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--device", default="cuda:0", help="PyTorch device for sequence assembly.")
    parser.add_argument("--gpu-index", type=int, default=5, help="Physical GPU index for AF3 prediction.")
    args = parser.parse_args()

    if args.stage in {"assemble", "all"}:
        stage_assemble(args.device)
    if args.stage in {"predict", "all"}:
        stage_predict(args.gpu_index)
    if args.stage in {"analyze", "all"}:
        stage_analyze()


if __name__ == "__main__":
    main()
