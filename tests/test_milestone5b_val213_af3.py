"""CPU unit and canonical-schema tests for Milestone 5B (Val213 z[6413] Frontier + AF3)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.structural.val213_geometry import compute_val213_site_geometry
from experiments.milestone5b_val213_af3.run_milestone5b_val213_af3 import (
    evaluate_stage1_gate,
    is_degenerate_completion,
    locate_val213_cutpoint,
    score_val213_completion,
)


SUMMARY_DIR = Path("results/summaries/milestone5b_val213_af3")
FIG_PATH = Path("figures/milestone5b_val213_af3/01_val213_frontier_and_af3_validation.png")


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


def test_val213_site_geometry_disulfide_and_nan_when_mutated() -> None:
    # Intact Cys191-Cys220 disulfide + Ser214-Trp215-Gly216
    residues = [
        _FakeResidue("CYS", {"N": [0, 0, 0], "CA": [1, 0, 0], "C": [2, 0, 0], "SG": [0.0, 0.0, 0.0]}),
        _FakeResidue("VAL", {"N": [3, 0, 0], "CA": [4, 0, 0], "C": [5, 0, 0]}),
        _FakeResidue("SER", {"N": [6, 0, 0], "CA": [7, 0, 0], "C": [8, 0, 0]}),
        _FakeResidue("TRP", {"N": [9, 0, 0], "CA": [10, 1, 0], "C": [11, 1, 0]}),
        _FakeResidue("GLY", {"N": [12, 0, 0], "CA": [13.5, 0, 0], "C": [14.5, 0, 0]}),
        _FakeResidue("CYS", {"N": [15, 0, 0], "CA": [16, 0, 0], "C": [17, 0, 0], "SG": [2.05, 0.0, 0.0]}),
    ]
    g_intact = compute_val213_site_geometry(residues, 0, 1, 2, 3, 4, 5)
    assert g_intact["res191_aa"] == "C"
    assert g_intact["res220_aa"] == "C"
    assert g_intact["cys191_sg_cys220_sg_dist_a"] == pytest.approx(2.05, abs=1e-6)
    assert g_intact["ser214_ca_gly216_ca_dist_a"] == pytest.approx(6.5, abs=1e-6)

    # Mutated Cys220 -> Ala220 must yield NaN disulfide distance
    residues[5] = _FakeResidue("ALA", {"N": [15, 0, 0], "CA": [16, 0, 0], "C": [17, 0, 0]})
    g_mut = compute_val213_site_geometry(residues, 0, 1, 2, 3, 4, 5)
    assert g_mut["res220_aa"] == "A"
    assert math.isnan(g_mut["cys191_sg_cys220_sg_dist_a"])


def test_val213_cutpoint_and_completion_scoring() -> None:
    seq = "A" * 190 + "CQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVYTK"
    ser195_u0 = seq.index("GDSGGP") + 2
    loc = locate_val213_cutpoint(seq, ser195_u0)
    assert seq[loc["val213_u0"] : loc["val213_u0"] + 4] == "VSWG"
    assert seq[loc["cys191_u0"]] == "C"
    assert seq[loc["cys220_u0"]] == "C"

    sc = score_val213_completion("VSWGSGCAQKNKPGVYTKVCNYVSW", loc["cys220_offset_in_win"])
    assert sc == {"swg": 1, "trp215": 1, "cys220": 1, "degenerate": 0}
    assert is_degenerate_completion("AAAAA" + "G" * 20) is True
    assert is_degenerate_completion("ABCABCABC" + "D" * 16) is True


def test_stage1_gate_selects_8s_over_12s_when_both_pass() -> None:
    df = pd.DataFrame([
        {"condition_type": "target", "dose_sigma": -8.0, "passes_strict_directional_gate": True},
        {"condition_type": "target", "dose_sigma": -12.0, "passes_strict_directional_gate": True},
        {"condition_type": "target", "dose_sigma": 12.0, "passes_strict_directional_gate": True},
    ])
    res = evaluate_stage1_gate(df)
    assert res["gate_passed"] is True
    assert res["selected_pareto_alpha"] == 8.0


def test_canonical_milestone5b_artifacts_schema() -> None:
    sweep_csv = SUMMARY_DIR / "val213_frontier_dose_sweep.csv"
    sc1_json = SUMMARY_DIR / "val213_frontier_scorecard.json"
    assert sweep_csv.exists()
    assert sc1_json.exists()
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 20_000

    sweep_df = pd.read_csv(sweep_csv)
    sc1 = json.loads(sc1_json.read_text())
    assert len(sweep_df) == 13  # baseline + 6 target + 6 matched_orthogonal
    assert sc1["b1_kv_cache_invariants"]["all_passed"] is True

    if sc1["automatic_stage1_gate"]["gate_passed"]:
        seq_csv = SUMMARY_DIR / "milestone5b_val213_sequences.csv"
        met_csv = SUMMARY_DIR / "val213_af3_structural_metrics.csv"
        sc2_json = SUMMARY_DIR / "val213_af3_scorecard.json"
        assert seq_csv.exists() and met_csv.exists() and sc2_json.exists()

        seq_df = pd.read_csv(seq_csv)
        met_df = pd.read_csv(met_csv)
        sc2 = json.loads(sc2_json.read_text())
        assert len(seq_df) == 84
        assert len(met_df) == 84
        assert set(met_df["accession"].unique()) == {"P00760", "P00766", "O19045", "P25155"}

        # Invariant: NaN disulfide distance whenever aligned Cys220 is not Cys
        non_cys = met_df[met_df["res220_aa"] != "C"]
        if len(non_cys):
            assert non_cys["cys191_sg_cys220_sg_dist_a"].isna().all()

        # WT refs must have exact 0.0 scaffold & local RMSD vs themselves
        wt_rows = met_df[met_df["condition"] == "wt_ref"]
        assert len(wt_rows) == 4
        assert (wt_rows["scaffold_ca_rmsd_vs_wt"].abs() < 1e-6).all()
        assert (wt_rows["swg213_217_ca_rmsd_vs_wt"].abs() < 1e-6).all()
        assert sc2["design"]["n_total_af3_structures"] == 84
