"""Reusable AlphaFold 3 / PDB structural geometry and statistical utilities.

Computes pairwise-aligned scaffold and local-window C-alpha RMSD, per-residue
pLDDT, oxyanion-hole backbone amide distance (193 N - 195 N), residue-193
(phi, psi) backbone torsion angles, catalytic triad heavy-atom distances
(His57 NE2 - Ser195 OG; Asp102 OD1/OD2 - His57 ND1), and paired permutation /
Mann-Whitney U condition comparisons.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Polypeptide import is_aa, protein_letters_3to1
from scipy import stats


THREE_TO_ONE: dict[str, str] = {k.upper(): v for k, v in protein_letters_3to1.items()}


def residue_one_letter(res: Any) -> str:
    """Return 1-letter amino acid code for a Bio.PDB Residue (or 'X')."""
    return THREE_TO_ONE.get(str(res.get_resname()).upper(), "X")


def load_structure_residues(
    structure_path: Path,
    chain_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Parse a .cif or .pdb structure into ordered standard amino-acid residues."""
    path = Path(structure_path)
    suffix = path.suffix.lower()
    if suffix == ".cif":
        parser = MMCIFParser(QUIET=True)
    elif suffix in {".pdb", ".ent"}:
        parser = PDBParser(QUIET=True)
    else:
        raise ValueError(f"Unsupported structure extension: {path}")

    structure = parser.get_structure(path.stem, str(path))
    model = next(structure.get_models())

    selected_chains = []
    if chain_ids is None:
        selected_chains = [next(model.get_chains())]
    else:
        chain_map = {c.id: c for c in model.get_chains()}
        for cid in chain_ids:
            if cid not in chain_map:
                raise KeyError(f"Chain {cid!r} not found in {path}; available={list(chain_map)}")
            selected_chains.append(chain_map[cid])

    residues = []
    for chain in selected_chains:
        for res in chain.get_residues():
            if res.id[0] == " " and is_aa(res, standard=True) and "CA" in res:
                residues.append(res)

    seq = "".join(residue_one_letter(r) for r in residues)
    ca_coords = np.asarray([r["CA"].get_coord() for r in residues], dtype=np.float64)
    ca_plddt = np.asarray([float(r["CA"].get_bfactor()) for r in residues], dtype=np.float64)
    return {
        "path": str(path),
        "residues": residues,
        "sequence": seq,
        "ca_coords": ca_coords,
        "ca_plddt": ca_plddt,
    }


def align_sequences_to_ref(ref_seq: str, query_seq: str) -> dict[int, int]:
    """Globally align query_seq to ref_seq and return {ref_idx: query_idx}."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    aln = aligner.align(ref_seq, query_seq)[0]
    ref_blocks, qry_blocks = aln.aligned
    mapping: dict[int, int] = {}
    for (r_start, r_end), (q_start, q_end) in zip(ref_blocks, qry_blocks):
        span = min(int(r_end - r_start), int(q_end - q_start))
        for k in range(span):
            mapping[int(r_start + k)] = int(q_start + k)
    return mapping


def kabsch_superpose(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute optimal rigid-body transform (R, t) aligning mobile onto target.

    Returns (R, t, rmsd) such that mobile_aligned = (mobile - mobile_mean) @ R + target_mean.
    """
    P = np.asarray(mobile, dtype=np.float64)
    Q = np.asarray(target, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {P.shape} and {Q.shape}")
    if P.shape[0] < 3:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), float("nan")

    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    P0 = P - p_mean
    Q0 = Q - q_mean

    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = U @ Vt

    P_aligned = P0 @ R + q_mean
    diff = P_aligned - Q
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    t = q_mean - p_mean @ R
    return R, t, rmsd


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Return optimal Kabsch C-alpha RMSD in Angstroms."""
    _, _, rmsd = kabsch_superpose(mobile, target)
    return rmsd


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute IUPAC signed dihedral angle in degrees in [-180, 180]."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-8:
        return float("nan")
    b1_u = b1 / b1_norm
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    v_norm = np.linalg.norm(v)
    w_norm = np.linalg.norm(w)
    if v_norm < 1e-8 or w_norm < 1e-8:
        return float("nan")
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return float(math.degrees(math.atan2(y, x)))


def compute_phi_psi_deg(residues: list[Any], idx: int) -> tuple[float, float]:
    """Compute backbone (phi, psi) torsion angles in degrees for residues[idx]."""
    n_res = len(residues)
    if idx < 0 or idx >= n_res:
        return float("nan"), float("nan")

    res = residues[idx]
    if not all(a in res for a in ("N", "CA", "C")):
        return float("nan"), float("nan")

    n_xyz = res["N"].get_coord().astype(np.float64)
    ca_xyz = res["CA"].get_coord().astype(np.float64)
    c_xyz = res["C"].get_coord().astype(np.float64)

    phi = float("nan")
    if idx > 0 and "C" in residues[idx - 1]:
        prev_c = residues[idx - 1]["C"].get_coord().astype(np.float64)
        # Ensure consecutive polypeptide connectivity (peptide bond C-N < 2.2 A)
        if float(np.linalg.norm(prev_c - n_xyz)) < 2.2:
            phi = _dihedral_deg(prev_c, n_xyz, ca_xyz, c_xyz)

    psi = float("nan")
    if idx + 1 < n_res and "N" in residues[idx + 1]:
        next_n = residues[idx + 1]["N"].get_coord().astype(np.float64)
        if float(np.linalg.norm(c_xyz - next_n)) < 2.2:
            psi = _dihedral_deg(n_xyz, ca_xyz, c_xyz, next_n)

    return phi, psi


def compute_active_site_geometry(
    residues: list[Any],
    his57_idx: int | None,
    asp102_idx: int | None,
    gly193_idx: int | None,
    ser195_idx: int | None,
) -> dict[str, Any]:
    """Measure oxyanion-hole and catalytic-triad geometry at aligned 0-based indices."""
    out: dict[str, Any] = {
        "res193_aa": "",
        "res195_aa": "",
        "res57_aa": "",
        "res102_aa": "",
        "oxyanion_n193_n195_dist_a": float("nan"),
        "res193_phi_deg": float("nan"),
        "res193_psi_deg": float("nan"),
        "his57_ne2_ser195_og_dist_a": float("nan"),
        "asp102_od_his57_nd1_dist_a": float("nan"),
    }

    r57 = residues[his57_idx] if (his57_idx is not None and 0 <= his57_idx < len(residues)) else None
    r102 = residues[asp102_idx] if (asp102_idx is not None and 0 <= asp102_idx < len(residues)) else None
    r193 = residues[gly193_idx] if (gly193_idx is not None and 0 <= gly193_idx < len(residues)) else None
    r195 = residues[ser195_idx] if (ser195_idx is not None and 0 <= ser195_idx < len(residues)) else None

    if r57 is not None:
        out["res57_aa"] = residue_one_letter(r57)
    if r102 is not None:
        out["res102_aa"] = residue_one_letter(r102)
    if r193 is not None:
        out["res193_aa"] = residue_one_letter(r193)
        phi, psi = compute_phi_psi_deg(residues, gly193_idx)
        out["res193_phi_deg"] = phi
        out["res193_psi_deg"] = psi
    if r195 is not None:
        out["res195_aa"] = residue_one_letter(r195)

    # Backbone amide distance: 193 N - 195 N
    if r193 is not None and r195 is not None and "N" in r193 and "N" in r195:
        out["oxyanion_n193_n195_dist_a"] = float(
            np.linalg.norm(r193["N"].get_coord() - r195["N"].get_coord())
        )

    # Heavy-atom distance: His57 NE2 - Ser195 OG (strictly NaN if res 195 is not Ser or res 57 is not His)
    if (
        r57 is not None
        and r195 is not None
        and out["res57_aa"] == "H"
        and out["res195_aa"] == "S"
        and "NE2" in r57
        and "OG" in r195
    ):
        out["his57_ne2_ser195_og_dist_a"] = float(
            np.linalg.norm(r57["NE2"].get_coord() - r195["OG"].get_coord())
        )

    # Heavy-atom distance: min(Asp102 OD1/OD2 - His57 ND1) (strictly NaN if res 102 != Asp or res 57 != His)
    if (
        r102 is not None
        and r57 is not None
        and out["res102_aa"] == "D"
        and out["res57_aa"] == "H"
        and "ND1" in r57
    ):
        od_dists = [
            float(np.linalg.norm(r102[atom].get_coord() - r57["ND1"].get_coord()))
            for atom in ("OD1", "OD2")
            if atom in r102
        ]
        if od_dists:
            out["asp102_od_his57_nd1_dist_a"] = float(min(od_dists))

    return out


def compute_structure_metrics_vs_reference(
    pred_struct: dict[str, Any],
    wt_ref_struct: dict[str, Any],
    summary_conf: dict[str, Any] | None,
    cut_idx_u0: int,
    window_len: int,
    wt_his57_u0: int,
    wt_asp102_u0: int,
    wt_gly193_u0: int,
    wt_ser195_u0: int,
    pdb_ref_struct: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute full geometric and confidence metrics for a predicted structure."""
    ref_to_pred = align_sequences_to_ref(wt_ref_struct["sequence"], pred_struct["sequence"])
    win_start = int(cut_idx_u0)
    win_end = int(cut_idx_u0 + window_len)

    scaffold_ref_idx = [i for i in sorted(ref_to_pred) if not (win_start <= i < win_end)]
    local_ref_idx = [i for i in sorted(ref_to_pred) if (win_start <= i < win_end)]

    scaffold_pred_idx = [ref_to_pred[i] for i in scaffold_ref_idx]
    local_pred_idx = [ref_to_pred[i] for i in local_ref_idx]

    # Global & local pLDDT
    global_plddt = float(np.mean(pred_struct["ca_plddt"])) if len(pred_struct["ca_plddt"]) else float("nan")
    local_plddt = (
        float(np.mean(pred_struct["ca_plddt"][local_pred_idx]))
        if local_pred_idx
        else float("nan")
    )

    # Scaffold C-alpha RMSD (excluding 35-AA window) and scaffold-aligned local loop RMSD
    if len(scaffold_ref_idx) >= 3:
        P_scaf = pred_struct["ca_coords"][scaffold_pred_idx]
        Q_scaf = wt_ref_struct["ca_coords"][scaffold_ref_idx]
        R_scaf, t_scaf, scaffold_rmsd = kabsch_superpose(P_scaf, Q_scaf)
    else:
        R_scaf, t_scaf, scaffold_rmsd = np.eye(3), np.zeros(3), float("nan")

    if len(local_ref_idx) >= 3:
        P_loc = pred_struct["ca_coords"][local_pred_idx]
        Q_loc = wt_ref_struct["ca_coords"][local_ref_idx]
        local_rmsd = kabsch_rmsd(P_loc, Q_loc)
        if np.isfinite(scaffold_rmsd):
            P_loc_on_scaf = P_loc @ R_scaf + t_scaf
            diff_loc = P_loc_on_scaf - Q_loc
            scaffold_aligned_local_rmsd = float(np.sqrt(np.mean(np.sum(diff_loc * diff_loc, axis=1))))
        else:
            scaffold_aligned_local_rmsd = float("nan")
    else:
        local_rmsd = float("nan")
        scaffold_aligned_local_rmsd = float("nan")

    # Active-site geometry at WT-aligned catalytic & oxyanion indices
    geom = compute_active_site_geometry(
        residues=pred_struct["residues"],
        his57_idx=ref_to_pred.get(wt_his57_u0),
        asp102_idx=ref_to_pred.get(wt_asp102_u0),
        gly193_idx=ref_to_pred.get(wt_gly193_u0),
        ser195_idx=ref_to_pred.get(wt_ser195_u0),
    )

    # Optional experimental PDB (1S0Q / 4CHA) scaffold & local RMSD
    pdb_scaffold_rmsd = float("nan")
    pdb_local_rmsd = float("nan")
    if pdb_ref_struct is not None:
        wt_to_pdb = align_sequences_to_ref(wt_ref_struct["sequence"], pdb_ref_struct["sequence"])
        scaf_both = [i for i in scaffold_ref_idx if i in wt_to_pdb]
        loc_both = [i for i in local_ref_idx if i in wt_to_pdb]
        if len(scaf_both) >= 3:
            pdb_scaffold_rmsd = kabsch_rmsd(
                pred_struct["ca_coords"][[ref_to_pred[i] for i in scaf_both]],
                pdb_ref_struct["ca_coords"][[wt_to_pdb[i] for i in scaf_both]],
            )
        if len(loc_both) >= 3:
            pdb_local_rmsd = kabsch_rmsd(
                pred_struct["ca_coords"][[ref_to_pred[i] for i in loc_both]],
                pdb_ref_struct["ca_coords"][[wt_to_pdb[i] for i in loc_both]],
            )

    sc = summary_conf or {}
    return {
        "ranking_score": float(sc.get("ranking_score", float("nan"))),
        "ptm": float(sc.get("ptm", float("nan"))),
        "fraction_disordered": float(sc.get("fraction_disordered", float("nan"))),
        "has_clash": float(sc.get("has_clash", float("nan"))),
        "global_plddt": round(global_plddt, 4) if np.isfinite(global_plddt) else float("nan"),
        "local_window_plddt": round(local_plddt, 4) if np.isfinite(local_plddt) else float("nan"),
        "scaffold_ca_rmsd_vs_wt": round(scaffold_rmsd, 4) if np.isfinite(scaffold_rmsd) else float("nan"),
        "local_window_ca_rmsd_vs_wt": round(local_rmsd, 4) if np.isfinite(local_rmsd) else float("nan"),
        "scaffold_aligned_local_rmsd_vs_wt": (
            round(scaffold_aligned_local_rmsd, 4) if np.isfinite(scaffold_aligned_local_rmsd) else float("nan")
        ),
        "scaffold_ca_rmsd_vs_pdb": round(pdb_scaffold_rmsd, 4) if np.isfinite(pdb_scaffold_rmsd) else float("nan"),
        "local_window_ca_rmsd_vs_pdb": round(pdb_local_rmsd, 4) if np.isfinite(pdb_local_rmsd) else float("nan"),
        "n_aligned_scaffold": len(scaffold_ref_idx),
        "n_aligned_local": len(local_ref_idx),
        "res57_aa": geom["res57_aa"],
        "res102_aa": geom["res102_aa"],
        "res193_aa": geom["res193_aa"],
        "res195_aa": geom["res195_aa"],
        "oxyanion_n193_n195_dist_a": (
            round(geom["oxyanion_n193_n195_dist_a"], 4)
            if np.isfinite(geom["oxyanion_n193_n195_dist_a"])
            else float("nan")
        ),
        "res193_phi_deg": round(geom["res193_phi_deg"], 3) if np.isfinite(geom["res193_phi_deg"]) else float("nan"),
        "res193_psi_deg": round(geom["res193_psi_deg"], 3) if np.isfinite(geom["res193_psi_deg"]) else float("nan"),
        "his57_ne2_ser195_og_dist_a": (
            round(geom["his57_ne2_ser195_og_dist_a"], 4)
            if np.isfinite(geom["his57_ne2_ser195_og_dist_a"])
            else float("nan")
        ),
        "asp102_od_his57_nd1_dist_a": (
            round(geom["asp102_od_his57_nd1_dist_a"], 4)
            if np.isfinite(geom["asp102_od_his57_nd1_dist_a"])
            else float("nan")
        ),
    }


def paired_permutation_and_mwu(
    df: pd.DataFrame,
    metric_col: str,
    cond_a: str,
    cond_b: str,
    pair_cols: tuple[str, ...] = ("accession", "seed_idx"),
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run unpaired Mann-Whitney U and paired sign-flip permutation test between cond_a and cond_b."""
    a_df = df[df["condition"] == cond_a].copy()
    b_df = df[df["condition"] == cond_b].copy()

    vals_a = a_df[metric_col].dropna().to_numpy(dtype=np.float64)
    vals_b = b_df[metric_col].dropna().to_numpy(dtype=np.float64)

    if len(vals_a) >= 2 and len(vals_b) >= 2:
        mwu = stats.mannwhitneyu(vals_a, vals_b, alternative="two-sided")
        mwu_u = float(mwu.statistic)
        mwu_p = float(mwu.pvalue)
    else:
        mwu_u = float("nan")
        mwu_p = float("nan")

    merged = pd.merge(
        a_df[list(pair_cols) + [metric_col]],
        b_df[list(pair_cols) + [metric_col]],
        on=list(pair_cols),
        suffixes=("_a", "_b"),
    ).dropna()

    n_pairs = len(merged)
    if n_pairs >= 2:
        diffs = (merged[f"{metric_col}_a"] - merged[f"{metric_col}_b"]).to_numpy(dtype=np.float64)
        obs_mean = float(np.mean(diffs))
        obs_median = float(np.median(diffs))
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_pairs))
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        perm_p = float((np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12) + 1) / (n_perm + 1))
    else:
        obs_mean = float("nan")
        obs_median = float("nan")
        perm_p = float("nan")

    return {
        "metric": metric_col,
        "cond_a": cond_a,
        "cond_b": cond_b,
        "n_a": int(len(vals_a)),
        "n_b": int(len(vals_b)),
        "median_a": round(float(np.median(vals_a)), 4) if len(vals_a) else float("nan"),
        "median_b": round(float(np.median(vals_b)), 4) if len(vals_b) else float("nan"),
        "mean_a": round(float(np.mean(vals_a)), 4) if len(vals_a) else float("nan"),
        "mean_b": round(float(np.mean(vals_b)), 4) if len(vals_b) else float("nan"),
        "n_pairs": int(n_pairs),
        "paired_mean_diff_a_minus_b": round(obs_mean, 4) if np.isfinite(obs_mean) else float("nan"),
        "paired_median_diff_a_minus_b": round(obs_median, 4) if np.isfinite(obs_median) else float("nan"),
        "mwu_u": round(mwu_u, 2) if np.isfinite(mwu_u) else float("nan"),
        "mwu_p": mwu_p,
        "paired_perm_p": perm_p,
        "n_perm": int(n_perm),
    }


def load_summary_confidences(path: Path) -> dict[str, Any]:
    """Load an AlphaFold 3 summary_confidences.json file."""
    return json.loads(Path(path).read_text())
