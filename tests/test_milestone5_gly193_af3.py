"""CPU unit and canonical-schema tests for Milestone 5 Gly193 AF3 structural benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.structural.gly193_geometry import (
    align_sequences_to_ref,
    compute_active_site_geometry,
    compute_phi_psi_deg,
    kabsch_rmsd,
    paired_permutation_and_mwu,
)


SUMMARY_DIR = Path("results/summaries/milestone5_gly193_af3")
FIG_PATH = Path("figures/milestone5_gly193_af3/01_gly193_af3_bipolar_structural_validation.png")


class _FakeAtom:
    def __init__(self, xyz: list[float]):
        self._coord = np.asarray(xyz, dtype=np.float64)

    def get_coord(self) -> np.ndarray:
        return self._coord


class _FakeResidue:
    def __init__(self, resname: str, atoms: dict[str, list[float]]):
        self._resname = resname
        self._atoms = {k: _FakeAtom(v) for k, v in atoms.items()}

    def get_resname(self) -> str:
        return self._resname

    def __contains__(self, key: str) -> bool:
        return key in self._atoms

    def __getitem__(self, key: str) -> _FakeAtom:
        return self._atoms[key]


def test_kabsch_rmsd_identity_and_rigid_motion_invariance() -> None:
    rng = np.random.default_rng(7)
    coords = rng.normal(size=(40, 3)) * 10.0
    assert kabsch_rmsd(coords, coords) == pytest.approx(0.0, abs=1e-10)

    # Apply pure rotation + translation -> RMSD must remain 0
    theta = 0.73
    rot = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    moved = coords @ rot + np.array([12.5, -3.2, 8.1])
    assert kabsch_rmsd(moved, coords) == pytest.approx(0.0, abs=1e-10)


def test_align_sequences_to_ref_handles_mutation() -> None:
    ref = "ACDEFGHIKLMNPQRSTVWY"
    qry = "ACDEFWHIKLMNPQRATVW"  # 2 substitutions + 1 C-term deletion
    mapping = align_sequences_to_ref(ref, qry)
    assert mapping[0] == 0
    assert mapping[5] == 5
    assert len(mapping) == len(qry)


def test_compute_active_site_geometry_nan_when_ser195_mutated() -> None:
    residues = [
        _FakeResidue("HIS", {"N": [0, 0, 0], "CA": [1, 0, 0], "C": [2, 0, 0], "NE2": [0, 0, 0], "ND1": [3, 0, 0]}),
        _FakeResidue("ASP", {"N": [3, 0, 0], "CA": [4, 0, 0], "C": [5, 0, 0], "OD1": [3, 2.8, 0], "OD2": [3, 4.1, 0]}),
        _FakeResidue("GLY", {"N": [0, 0, 0], "CA": [1, 1, 0], "C": [2, 1, 0]}),
        _FakeResidue("ALA", {"N": [4.5, 0, 0], "CA": [5.5, 1, 0], "C": [6.5, 1, 0]}),  # Mutated Ser195 -> Ala!
    ]
    geom = compute_active_site_geometry(residues, his57_idx=0, asp102_idx=1, gly193_idx=2, ser195_idx=3)
    assert geom["res195_aa"] == "A"
    assert geom["oxyanion_n193_n195_dist_a"] == pytest.approx(4.5, abs=1e-6)
    assert math.isnan(geom["his57_ne2_ser195_og_dist_a"])
    assert geom["asp102_od_his57_nd1_dist_a"] == pytest.approx(2.8, abs=1e-6)


def test_compute_active_site_geometry_present_when_ser195_retained() -> None:
    residues = [
        _FakeResidue("HIS", {"N": [0, 0, 0], "CA": [1, 0, 0], "C": [2, 0, 0], "NE2": [0, 0, 0], "ND1": [3, 0, 0]}),
        _FakeResidue("ASP", {"N": [3, 0, 0], "CA": [4, 0, 0], "C": [5, 0, 0], "OD1": [3, 2.7, 0]}),
        _FakeResidue("GLY", {"N": [0, 0, 0], "CA": [1, 1, 0], "C": [2, 1, 0]}),
        _FakeResidue("SER", {"N": [4.6, 0, 0], "CA": [5.6, 1, 0], "C": [6.6, 1, 0], "OG": [0, 3.0, 0]}),
    ]
    geom = compute_active_site_geometry(residues, his57_idx=0, asp102_idx=1, gly193_idx=2, ser195_idx=3)
    assert geom["res195_aa"] == "S"
    assert geom["his57_ne2_ser195_og_dist_a"] == pytest.approx(3.0, abs=1e-6)
    assert geom["asp102_od_his57_nd1_dist_a"] == pytest.approx(2.7, abs=1e-6)


def test_compute_phi_psi_deg_bounds() -> None:
    residues = [
        _FakeResidue("ALA", {"N": [-1.4, 0.0, 0.0], "CA": [-0.7, 0.7, 0.0], "C": [0.0, 0.0, 0.0]}),
        _FakeResidue("GLY", {"N": [1.32, 0.0, 0.0], "CA": [2.0, 1.2, 0.0], "C": [3.4, 1.2, 0.5]}),
        _FakeResidue("SER", {"N": [4.1, 0.2, 0.8], "CA": [5.5, 0.2, 1.0], "C": [6.2, 1.2, 1.0]}),
    ]
    phi, psi = compute_phi_psi_deg(residues, 1)
    assert -180.0 <= phi <= 180.0
    assert -180.0 <= psi <= 180.0


def test_paired_permutation_and_mwu_detects_clear_shift() -> None:
    rows = []
    for acc in ["A", "B", "C", "D"]:
        for s in range(4):
            rows.append({"accession": acc, "seed_idx": s, "condition": "target_minus8s", "val": 3.0 + 0.1 * s})
            rows.append({"accession": acc, "seed_idx": s, "condition": "orth_minus8s", "val": 1.0 + 0.1 * s})
    df = pd.DataFrame(rows)
    res = paired_permutation_and_mwu(df, "val", "target_minus8s", "orth_minus8s", n_perm=2000, seed=42)
    assert res["n_pairs"] == 16
    assert res["paired_mean_diff_a_minus_b"] == pytest.approx(2.0, abs=1e-4)
    assert res["paired_perm_p"] < 0.005
    assert res["mwu_p"] < 0.005


def test_canonical_milestone5_artifacts_schema() -> None:
    seq_csv = SUMMARY_DIR / "milestone5_gly193_sequences.csv"
    metrics_csv = SUMMARY_DIR / "gly193_af3_structural_metrics.csv"
    scorecard_json = SUMMARY_DIR / "gly193_af3_scorecard.json"

    assert seq_csv.exists(), f"Missing {seq_csv}"
    assert metrics_csv.exists(), f"Missing {metrics_csv}"
    assert scorecard_json.exists(), f"Missing {scorecard_json}"
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 20_000, f"Missing or empty figure {FIG_PATH}"

    seq_df = pd.read_csv(seq_csv)
    met_df = pd.read_csv(metrics_csv)
    sc = json.loads(scorecard_json.read_text())

    # 4 backbones * (5 conditions * 4 seeds + 1 WT) = 84 total
    assert len(seq_df) == 84
    assert len(met_df) == 84
    assert set(seq_df["accession"].unique()) == {"P00760", "P00766", "O19045", "P25155"}
    assert set(met_df["condition"].unique()) == {
        "wt_ref",
        "alpha_0",
        "target_minus8s",
        "target_plus8s",
        "orth_minus8s",
        "orth_plus8s",
    }

    required_metric_cols = {
        "seq_id",
        "accession",
        "condition",
        "ranking_score",
        "ptm",
        "global_plddt",
        "local_window_plddt",
        "scaffold_ca_rmsd_vs_wt",
        "local_window_ca_rmsd_vs_wt",
        "oxyanion_n193_n195_dist_a",
        "res193_phi_deg",
        "res193_psi_deg",
        "his57_ne2_ser195_og_dist_a",
        "asp102_od_his57_nd1_dist_a",
    }
    assert required_metric_cols.issubset(set(met_df.columns))

    # Invariant: whenever aligned residue 195 is not Ser, His57-Ser195 distance must be NaN
    non_ser = met_df[met_df["res195_aa"] != "S"]
    if len(non_ser):
        assert non_ser["his57_ne2_ser195_og_dist_a"].isna().all()

    # WT references must have exact 0.0 scaffold & local RMSD vs themselves
    wt_rows = met_df[met_df["condition"] == "wt_ref"]
    assert len(wt_rows) == 4
    assert (wt_rows["scaffold_ca_rmsd_vs_wt"].abs() < 1e-6).all()
    assert (wt_rows["local_window_ca_rmsd_vs_wt"].abs() < 1e-6).all()

    # Scorecard completeness
    assert sc["design"]["n_generated_sequences"] == 80
    assert sc["design"]["n_wt_references"] == 4
    assert "1S0Q" in sc["experimental_pdb_references"]
    assert "4CHA" in sc["experimental_pdb_references"]
    assert len(sc["statistical_comparisons"]) > 0
