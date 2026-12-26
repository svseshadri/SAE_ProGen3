"""Reusable structural geometry utilities for Milestone 5C (PGVYTK z[24707] / C-term alpha-helix).

Measures:
  - Global pLDDT, pTM, ranking_score, scaffold C-alpha RMSD (excl. 25-AA C-term window)
  - Local 25-AA C-terminal window pLDDT and C-alpha RMSD
  - C-terminal alpha-helix secondary structure (~231-243, offsets +6..+18 from Pro225):
      * helix_rama_alpha_frac: fraction with -100 <= phi <= -30 and -70 <= psi <= -10
      * helix_hbond_frac: fraction of (i, i+4) pairs with O_i - N_{i+4} <= 3.5 A
  - Helix-to-barrel packing: C-alpha RMSD (A) of the C-terminal alpha-helix
    after Kabsch superposition on the untouched beta-barrel scaffold.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.structural.gly193_geometry import (
    align_sequences_to_ref,
    compute_phi_psi_deg,
    kabsch_rmsd,
    kabsch_superpose,
)


def compute_cterm_helix_secondary_structure(
    residues: list[Any],
    helix_indices: list[int],
) -> dict[str, float]:
    """Compute canonical alpha-helical Ramachandran fraction and i->i+4 O-N H-bond fraction."""
    n_res = len(residues)
    valid = [i for i in helix_indices if 0 <= i < n_res]
    if not valid:
        return {
            "n_helix_residues": 0.0,
            "helix_rama_alpha_frac": float("nan"),
            "helix_hbond_frac": float("nan"),
            "helix_mean_hbond_dist_a": float("nan"),
        }

    rama_hits = 0
    rama_total = 0
    for idx in valid:
        phi, psi = compute_phi_psi_deg(residues, idx)
        if np.isfinite(phi) and np.isfinite(psi):
            rama_total += 1
            if -100.0 <= phi <= -30.0 and -70.0 <= psi <= -10.0:
                rama_hits += 1

    hbond_dists: list[float] = []
    valid_set = set(valid)
    for idx in valid:
        j = idx + 4
        if j in valid_set and j < n_res and "O" in residues[idx] and "N" in residues[j]:
            d = float(np.linalg.norm(residues[idx]["O"].get_coord() - residues[j]["N"].get_coord()))
            hbond_dists.append(d)

    rama_frac = (rama_hits / rama_total) if rama_total > 0 else float("nan")
    hbond_frac = (
        sum(1 for d in hbond_dists if d <= 3.5) / len(hbond_dists)
        if hbond_dists
        else float("nan")
    )
    mean_hb = float(np.mean(hbond_dists)) if hbond_dists else float("nan")

    return {
        "n_helix_residues": float(len(valid)),
        "helix_rama_alpha_frac": round(rama_frac, 4) if np.isfinite(rama_frac) else float("nan"),
        "helix_hbond_frac": round(hbond_frac, 4) if np.isfinite(hbond_frac) else float("nan"),
        "helix_mean_hbond_dist_a": round(mean_hb, 4) if np.isfinite(mean_hb) else float("nan"),
    }


def compute_pgvytk_structure_metrics(
    pred_struct: dict[str, Any],
    wt_ref_struct: dict[str, Any],
    summary_conf: dict[str, Any] | None,
    cut_idx_u0: int,
    window_len: int = 25,
    helix_offset_start: int = 6,
    helix_offset_end: int = 19,
    pdb_ref_struct: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute full Milestone 5C structural geometry metrics for a predicted structure."""
    ref_to_pred = align_sequences_to_ref(wt_ref_struct["sequence"], pred_struct["sequence"])
    win_start = int(cut_idx_u0)
    win_end = int(cut_idx_u0 + window_len)
    hx_start = int(cut_idx_u0 + helix_offset_start)
    hx_end = int(cut_idx_u0 + helix_offset_end)

    scaffold_ref_idx = [i for i in sorted(ref_to_pred) if not (win_start <= i < win_end)]
    local_ref_idx = [i for i in sorted(ref_to_pred) if (win_start <= i < win_end)]
    helix_ref_idx = [i for i in sorted(ref_to_pred) if (hx_start <= i < hx_end)]

    scaffold_pred_idx = [ref_to_pred[i] for i in scaffold_ref_idx]
    local_pred_idx = [ref_to_pred[i] for i in local_ref_idx]
    helix_pred_idx = [ref_to_pred[i] for i in helix_ref_idx]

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
        local_rmsd = kabsch_rmsd(
            pred_struct["ca_coords"][local_pred_idx],
            wt_ref_struct["ca_coords"][local_ref_idx],
        )
    else:
        local_rmsd = float("nan")

    # Helix-to-barrel packing RMSD: superimpose on untouched scaffold, measure C-alpha RMSD on C-term helix
    if len(helix_ref_idx) >= 3 and np.isfinite(scaffold_rmsd):
        P_hx = pred_struct["ca_coords"][helix_pred_idx]
        Q_hx = wt_ref_struct["ca_coords"][helix_ref_idx]
        P_hx_on_scaf = P_hx @ R_scaf + t_scaf
        diff_hx = P_hx_on_scaf - Q_hx
        helix_packing_rmsd = float(np.sqrt(np.mean(np.sum(diff_hx * diff_hx, axis=1))))
        helix_local_rmsd = kabsch_rmsd(P_hx, Q_hx)
    else:
        helix_packing_rmsd = float("nan")
        helix_local_rmsd = float("nan")

    ss = compute_cterm_helix_secondary_structure(pred_struct["residues"], helix_pred_idx)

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
        "helix_packing_ca_rmsd_vs_wt": (
            round(helix_packing_rmsd, 4) if np.isfinite(helix_packing_rmsd) else float("nan")
        ),
        "helix_local_ca_rmsd_vs_wt": (
            round(helix_local_rmsd, 4) if np.isfinite(helix_local_rmsd) else float("nan")
        ),
        "scaffold_ca_rmsd_vs_pdb": round(pdb_scaffold_rmsd, 4) if np.isfinite(pdb_scaffold_rmsd) else float("nan"),
        "local_window_ca_rmsd_vs_pdb": round(pdb_local_rmsd, 4) if np.isfinite(pdb_local_rmsd) else float("nan"),
        "n_aligned_scaffold": len(scaffold_ref_idx),
        "n_aligned_local": len(local_ref_idx),
        "n_aligned_helix": len(helix_ref_idx),
        "helix_rama_alpha_frac": ss["helix_rama_alpha_frac"],
        "helix_hbond_frac": ss["helix_hbond_frac"],
        "helix_mean_hbond_dist_a": ss["helix_mean_hbond_dist_a"],
    }
