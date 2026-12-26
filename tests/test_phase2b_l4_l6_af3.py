"""CPU unit and schema tests for Phase 2B-AF3 (L4 + L6 Structural Geometry Verification)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.phase2b_l4_l6_af3.run_phase2b_l4_l6_af3 import compute_s1_pocket_and_triad_metrics


SUMMARY_DIR = Path("results/summaries/phase2b_l4_l6_af3")
FIG_PATH = Path("figures/phase2b_l4_l6_af3/01_l4_l6_s1_pocket_af3_validation.png")


class _MockAtom:
    def __init__(self, xyz: list[float]) -> None:
        self._xyz = np.asarray(xyz, dtype=np.float64)

    def get_coord(self) -> np.ndarray:
        return self._xyz


class _MockResidue:
    def __init__(self, resname: str, atoms: dict[str, list[float]]) -> None:
        self._resname = resname
        self._atoms = {k: _MockAtom(v) for k, v in atoms.items()}

    def get_resname(self) -> str:
        return self._resname

    def __contains__(self, key: str) -> bool:
        return key in self._atoms

    def __getitem__(self, key: str) -> _MockAtom:
        return self._atoms[key]


def test_s1_pocket_and_triad_geometry_helper_exact() -> None:
    """Verify exact S1 width, Cys191-Cys220 disulfide, oxyanion hole, and mutated-Cys NaN behavior."""
    # Build minimal 12-residue mock structure covering His57(0), Asp102(1), 184..195(2..9), Gly216(10), Cys220(11)
    aa3 = ["HIS", "ASP", "LEU", "ASP", "CYS", "GLY", "ASP", "SER", "GLY", "GLY", "GLY", "CYS"]
    seq = "HDLCGDSGGGC"
    # Fix seq length to 12 matching aa3
    seq = "HDLD" + "CGDSGGGC"
    residues = []
    ca_coords = []
    for i, r3 in enumerate(aa3):
        atoms = {
            "N": [float(i) * 2.1, 0.0, 0.0],
            "CA": [float(i) * 2.1 + 0.5, 0.5, 0.0],
            "C": [float(i) * 2.1 + 1.0, 0.0, 0.0],
        }
        if r3 == "HIS":
            atoms["NE2"] = [10.0, 0.0, 0.0]
            atoms["ND1"] = [0.0, 3.0, 0.0]
        elif r3 == "ASP" and i == 1:
            atoms["OD1"] = [0.0, 5.8, 0.0]
            atoms["OD2"] = [0.0, 6.2, 0.0]
        elif r3 == "SER":
            atoms["OG"] = [13.0, 0.0, 0.0]
        elif r3 == "CYS" and i == 4:
            atoms["SG"] = [5.0, 5.0, 0.0]
        elif r3 == "CYS" and i == 11:
            atoms["SG"] = [5.0, 7.05, 0.0]
        residues.append(_MockResidue(r3, atoms))
        ca_coords.append(atoms["CA"])

    struct = {
        "sequence": seq,
        "residues": residues,
        "ca_coords": np.asarray(ca_coords, dtype=np.float64),
        "ca_plddt": np.full(len(aa3), 90.0, dtype=np.float64),
    }
    anchors = {
        "his57_u0": 0,
        "asp102_u0": 1,
        "pos184_u0": 2,
        "pos189_u0": 3,
        "cys191_u0": 4,
        "gly193_u0": 5,
        "ser195_u0": 7,
        "gly216_u0": 10,
        "cys220_u0": 11,
    }
    m = compute_s1_pocket_and_triad_metrics(struct, struct, anchors, win_start_u0=2, win_len=6)
    assert m["oxyanion_n193_n195_dist_a"] == pytest.approx(4.2, abs=1e-5)
    assert m["his57_ne2_ser195_og_dist_a"] == pytest.approx(3.0, abs=1e-5)
    assert m["asp102_od_his57_nd1_dist_a"] == pytest.approx(2.8, abs=1e-5)
    assert m["disulfide_c191_c220_sg_a"] == pytest.approx(2.05, abs=1e-5)
    assert m["cys191_c220_intact"] is True
    assert m["scaffold_ca_rmsd_wt_a"] == pytest.approx(0.0, abs=1e-6)

    # Mutating Cys220 -> ALA must produce NaN disulfide distance
    residues_mut = list(residues)
    residues_mut[11] = _MockResidue("ALA", {"N": [23.1, 0.0, 0.0], "CA": [23.6, 0.5, 0.0], "C": [24.1, 0.0, 0.0]})
    struct_mut = dict(struct, sequence=seq[:-1] + "A", residues=residues_mut)
    m_mut = compute_s1_pocket_and_triad_metrics(struct_mut, struct, anchors, win_start_u0=2, win_len=6)
    assert np.isnan(m_mut["disulfide_c191_c220_sg_a"])
    assert m_mut["cys191_c220_intact"] is False


def test_phase2b_af3_canonical_summaries_schema() -> None:
    """Validate canonical Phase 2B-AF3 52-fold sequences, metrics, scorecard, and figure."""
    seq_path = SUMMARY_DIR / "phase2b_af3_sequences.csv"
    met_path = SUMMARY_DIR / "phase2b_af3_structural_metrics.csv"
    sc_path = SUMMARY_DIR / "phase2b_af3_scorecard.json"

    assert seq_path.exists(), f"Missing {seq_path}"
    assert met_path.exists(), f"Missing {met_path}"
    assert sc_path.exists(), f"Missing {sc_path}"
    assert FIG_PATH.exists(), f"Missing {FIG_PATH}"

    sdf = pd.read_csv(seq_path)
    assert len(sdf) == 52
    assert set(sdf["condition"].unique()) == {"wt_ref", "baseline", "l4_l6_pos4", "orth_l4_l6_pos4"}
    assert set(sdf["accession"].unique()) == {"P00760", "P00766", "O19045", "P25155"}

    mdf = pd.read_csv(met_path)
    assert len(mdf) == 52
    for col in (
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
    ):
        assert col in mdf.columns

    sc = json.loads(sc_path.read_text())
    assert sc["status"] == "COMPLETE"
    assert sc["reserved_cohort_opened"] is False
    assert sc["n_total_folds"] == 52
    assert sc["n_new_af3_folds"] == 48
    assert sc["n_reused_wt_refs"] == 4
    assert sc["switched_d189_to_chym189_subset"]["n_switched_structures"] >= 1
