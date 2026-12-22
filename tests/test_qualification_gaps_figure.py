from __future__ import annotations

from pathlib import Path
import pandas as pd

from analysis.visualization.qualification_gaps_figure import (
    build_qualification_gaps_figure,
    load_canonical_inputs,
)


def test_load_canonical_inputs_matches_expected_schema_and_targets():
    final_df, dense, targets, gates = load_canonical_inputs()
    assert len(final_df) == 6
    assert set(final_df["trial"]) == {40, 140}
    assert set(final_df["init_seed"]) == {42, 43, 44}
    assert int(dense["trial_number"]) == 150
    assert targets["mean_relative_nll"] == 5.0
    assert targets["KL"] == 0.05
    assert targets["top1"] == 0.85
    assert targets["l0_lower"] == 16.0
    assert targets["l0_upper"] == 32.0
    assert targets["final_utilization"] == 0.95
    assert targets["explained_variance"] == 0.95
    assert gates["W"] == "NOT RUN"
    assert gates["Q"] == "BLOCKED"
    assert gates["F"] == "BLOCKED"


def test_build_qualification_gaps_figure_exports_png_only_and_manifest(tmp_path: Path):
    fig_dir = tmp_path / "figures"
    manifest_path = tmp_path / "manifests" / "figure_manifest.csv"
    outputs = build_qualification_gaps_figure(fig_dir=fig_dir, manifest_path=manifest_path)

    assert "pdf" not in outputs
    assert len(list(fig_dir.rglob("*.pdf"))) == 0
    assert len(list(fig_dir.rglob("*.svg"))) == 0
    assert outputs["png"].exists() and outputs["png"].stat().st_size > 50_000
    assert outputs["manifest"].exists()

    manifest = pd.read_csv(outputs["manifest"])
    assert len(manifest) == 1
    assert manifest.loc[0, "status"] == "COMPLETE"
    assert "final_seed_metrics.csv" in manifest.loc[0, "source_tables"]
    assert "scientific_validation_gates.csv" in manifest.loc[0, "source_tables"]
