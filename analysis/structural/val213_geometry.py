"""Reusable structural geometry utilities for Milestone 5B (Val213 z[6413] / SWG216).

Reuses alignment, Kabsch superposition, IUPAC torsion, and paired statistical
primitives from analysis/structural/gly193_geometry.py to measure:
  - Global pLDDT, pTM, ranking_score, and scaffold C-alpha RMSD (excl. 25-AA window)
  - Local 25-AA window pLDDT and C-alpha RMSD (local & scaffold-aligned)
  - SWG216 beta-strand geometry: 213-217 C-alpha RMSD, Ser214 CA - Gly216 CA
    distance, and Trp215 (phi, psi) backbone torsion angles
  - Downstream Cys191 SG - Cys220 SG disulfide distance (NaN if Cys191/Cys220 mutated)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.structural.gly193_geometry import (
    align_sequences_to_ref,
    compute_phi_psi_deg,
    kabsch_rmsd,
    kabsch_superpose,
    residue_one_letter,
)


def compute_val213_site_geometry(
    residues: list[Any],
    cys191_idx: int | None,
    val213_idx: int | None,
    ser214_idx: int | None,
    trp215_idx: int | None,
    gly216_idx: int | None,
    cys220_idx: int | None,
) -> dict[str, Any]:
    """Measure SWG216 beta-strand and Cys191-Cys220 disulfide geometry at aligned 0-based indices."""
    out: dict[str, Any] = {
        "res191_aa": "",
        "res213_aa": "",
        "res214_aa": "",
        "res215_aa": "",
        "res216_aa": "",
        "res220_aa": "",
        "ser214_ca_gly216_ca_dist_a": float("nan"),
        "trp215_phi_deg": float("nan"),
        "trp215_psi_deg": float("nan"),
        "cys191_sg_cys220_sg_dist_a": float("nan"),
    }

    def _get(idx: int | None) -> Any | None:
        if idx is not None and 0 <= idx < len(residues):
            return residues[idx]
        return None

    r191 = _get(cys191_idx)
    r213 = _get(val213_idx)
    r214 = _get(ser214_idx)
    r215 = _get(trp215_idx)
    r216 = _get(gly216_idx)
    r220 = _get(cys220_idx)

    if r191 is not None:
        out["res191_aa"] = residue_one_letter(r191)
    if r213 is not None:
        out["res213_aa"] = residue_one_letter(r213)
    if r214 is not None:
        out["res214_aa"] = residue_one_letter(r214)
    if r215 is not None:
        out["res215_aa"] = residue_one_letter(r215)
        phi, psi = compute_phi_psi_deg(residues, int(trp215_idx))
        out["trp215_phi_deg"] = phi
        out["trp215_psi_deg"] = psi
    if r216 is not None:
        out["res216_aa"] = residue_one_letter(r216)
    if r220 is not None:
        out["res220_aa"] = residue_one_letter(r220)

    # Ser214 CA - Gly216 CA span across Trp215 beta-strand
    if r214 is not None and r216 is not None and "CA" in r214 and "CA" in r216:
        out["ser214_ca_gly216_ca_dist_a"] = float(
            np.linalg.norm(r214["CA"].get_coord() - r216["CA"].get_coord())
        )

    # Cys191 SG - Cys220 SG disulfide distance (strictly NaN if either is not Cys)
    if (
        r191 is not None
        and r220 is not None
        and out["res191_aa"] == "C"
        and out["res220_aa"] == "C"
        and "SG" in r191
        and "SG" in r220
    ):
        out["cys191_sg_cys220_sg_dist_a"] = float(
            np.linalg.norm(r191["SG"].get_coord() - r220["SG"].get_coord())
        )

    return out


def compute_val213_structure_metrics(
    pred_struct: dict[str, Any],
    wt_ref_struct: dict[str, Any],
    summary_conf: dict[str, Any] | None,
    cut_idx_u0: int,
    window_len: int,
    wt_cys191_u0: int,
    wt_val213_u0: int,
    wt_cys220_u0: int,
    pdb_ref_struct: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute full Milestone 5B structural geometry metrics for a predicted structure."""
    ref_to_pred = align_sequences_to_ref(wt_ref_struct["sequence"], pred_struct["sequence"])
    win_start = int(cut_idx_u0)
    win_end = int(cut_idx_u0 + window_len)

    scaffold_ref_idx = [i for i in sorted(ref_to_pred) if not (win_start <= i < win_end)]
    local_ref_idx = [i for i in sorted(ref_to_pred) if (win_start <= i < win_end)]
    swg_strand_ref_idx = [i for i in range(wt_val213_u0, wt_val213_u0 + 5) if i in ref_to_pred]

    scaffold_pred_idx = [ref_to_pred[i] for i in scaffold_ref_idx]
    local_pred_idx = [ref_to_pred[i] for i in local_ref_idx]

    global_plddt = float(np.mean(pred_struct["ca_plddt"])) if len(pred_struct["ca_plddt"]) else float("nan")
    local_plddt = (
        float(np.mean(pred_struct["ca_plddt"][local_pred_idx])) if local_pred_idx else float("nan")
    )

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

    if len(swg_strand_ref_idx) >= 3:
        swg_rmsd = kabsch_rmsd(
            pred_struct["ca_coords"][[ref_to_pred[i] for i in swg_strand_ref_idx]],
            wt_ref_struct["ca_coords"][swg_strand_ref_idx],
        )
    else:
        swg_rmsd = float("nan")

    geom = compute_val213_site_geometry(
        residues=pred_struct["residues"],
        cys191_idx=ref_to_pred.get(wt_cys191_u0),
        val213_idx=ref_to_pred.get(wt_val213_u0),
        ser214_idx=ref_to_pred.get(wt_val213_u0 + 1),
        trp215_idx=ref_to_pred.get(wt_val213_u0 + 2),
        gly216_idx=ref_to_pred.get(wt_val213_u0 + 3),
        cys220_idx=ref_to_pred.get(wt_cys220_u0),
    )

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
        "swg213_217_ca_rmsd_vs_wt": round(swg_rmsd, 4) if np.isfinite(swg_rmsd) else float("nan"),
        "scaffold_ca_rmsd_vs_pdb": round(pdb_scaffold_rmsd, 4) if np.isfinite(pdb_scaffold_rmsd) else float("nan"),
        "local_window_ca_rmsd_vs_pdb": round(pdb_local_rmsd, 4) if np.isfinite(pdb_local_rmsd) else float("nan"),
        "n_aligned_scaffold": len(scaffold_ref_idx),
        "n_aligned_local": len(local_ref_idx),
        "res191_aa": geom["res191_aa"],
        "res213_aa": geom["res213_aa"],
        "res214_aa": geom["res214_aa"],
        "res215_aa": geom["res215_aa"],
        "res216_aa": geom["res216_aa"],
        "res220_aa": geom["res220_aa"],
        "ser214_ca_gly216_ca_dist_a": (
            round(geom["ser214_ca_gly216_ca_dist_a"], 4)
            if np.isfinite(geom["ser214_ca_gly216_ca_dist_a"])
            else float("nan")
        ),
        "trp215_phi_deg": round(geom["trp215_phi_deg"], 3) if np.isfinite(geom["trp215_phi_deg"]) else float("nan"),
        "trp215_psi_deg": round(geom["trp215_psi_deg"], 3) if np.isfinite(geom["trp215_psi_deg"]) else float("nan"),
        "cys191_sg_cys220_sg_dist_a": (
            round(geom["cys191_sg_cys220_sg_dist_a"], 4)
            if np.isfinite(geom["cys191_sg_cys220_sg_dist_a"])
            else float("nan")
        ),
    }
