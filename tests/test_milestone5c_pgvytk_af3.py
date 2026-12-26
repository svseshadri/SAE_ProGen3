"""CPU unit and canonical-schema tests for Milestone 5C (PGVYTK z[24707] Gated Frontier)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.structural.pgvytk_geometry import compute_cterm_helix_secondary_structure
from experiments.milestone5c_pgvytk_af3.run_milestone5c_pgvytk_af3 import (
    evaluate_stage1_gate,
    is_degenerate_completion,
    locate_pgvytk_cutpoint,
    score_pgvytk_completion,
)


SUMMARY_DIR = Path("results/summaries/milestone5c_pgvytk_af3")
FIG_PATH = Path("figures/milestone5c_pgvytk_af3/01_pgvytk_frontier_and_af3_validation.png")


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


def test_locate_pgvytk_cutpoint_and_scoring() -> None:
    seq = "A" * 199 + "S" + "G" * 25 + "PGVYTKVCNYVSWIKQTIASN"
    ser195_u0 = 199
    cut = locate_pgvytk_cutpoint(seq, ser195_u0)
    assert seq[cut : cut + 6] == "PGVYTK"

    sc_ok = score_pgvytk_completion("PGVYTKVCNYVSWIKQTIASN", hit_eos=True)
    assert sc_ok["pgvytk"] == 1
    assert sc_ok["eos"] == 1
    assert sc_ok["degenerate"] == 0

    sc_bad = score_pgvytk_completion("AAAAAAGGGGGGTTTTTT", hit_eos=False)
    assert sc_bad["pgvytk"] == 0
    assert sc_bad["degenerate"] == 1
    assert is_degenerate_completion("ABCABCABCXYZ") is True


def test_cterm_helix_hbond_fraction() -> None:
    # Synthetic 6-residue chain where O_i - N_{i+4} = 2.9 A (canonical alpha-helix H-bond <= 3.5 A)
    residues = []
    for i in range(6):
        residues.append(
            _FakeResidue(
                "ALA",
                {
                    "N": [float(i) * 1.5, 0.0, 0.0],
                    "CA": [float(i) * 1.5 + 0.5, 1.0, 0.0],
                    "C": [float(i) * 1.5 + 1.0, 0.0, 0.0],
                    "O": [float(i + 4) * 1.5, 2.9, 0.0],
                },
            )
        )
    ss = compute_cterm_helix_secondary_structure(residues, list(range(6)))
    assert ss["n_helix_residues"] == 6.0
    assert ss["helix_hbond_frac"] == pytest.approx(1.0, abs=1e-6)
    assert ss["helix_mean_hbond_dist_a"] == pytest.approx(2.9, abs=1e-6)


def test_stage1_gate_fails_cleanly_when_no_dose_passes() -> None:
    df = pd.DataFrame([
        {
            "condition_type": "target",
            "dose_sigma": 12.0,
            "delta_suffix_nll": 0.27,
            "pgvytk_delta_vs_base": -0.16,
            "passes_strict_directional_gate": False,
        }
    ])
    res = evaluate_stage1_gate(df)
    assert res["gate_passed"] is False
    assert res["selected_pareto_alpha"] is None


def test_canonical_milestone5c_artifacts_schema() -> None:
    sweep_csv = SUMMARY_DIR / "pgvytk_frontier_dose_sweep.csv"
    sc1_json = SUMMARY_DIR / "pgvytk_frontier_scorecard.json"
    assert sweep_csv.exists()
    assert sc1_json.exists()
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 20_000

    sweep_df = pd.read_csv(sweep_csv)
    sc1 = json.loads(sc1_json.read_text())
    assert len(sweep_df) == 13
    assert sc1["b1_kv_cache_invariants"]["all_passed"] is True
    assert sc1["automatic_stage1_gate"]["gate_passed"] is False
    assert sc1["automatic_stage1_gate"]["verdict"] == "STAGE1_GATE_FAILED_NO_DIRECTIONAL_PASS"
    assert math.isclose(float(sweep_df.loc[sweep_df["condition_type"] == "baseline", "pgvytk_rate"].iloc[0]), 0.7448, abs_tol=1e-4)
