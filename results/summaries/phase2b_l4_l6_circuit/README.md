# Phase 2B — Balanced `L4 → L6` Causal Attribution & Dual-Layer (`L4 + L6`) Cutpoint 2 Synergy Sweep

## Verdict

**`PASS_L4_L6_ELIGIBLE_FOR_FINAL_COHORT`** — Geometrically aligned dual-layer (`L4 + L6`) circuit steering at **`(+4σ, +4σ)`** (`decay_tau = 8`, strict `B = 1`) overcomes the single-layer Layer 6 depth bottleneck (Milestone 5D) to selectively shift aligned `D189` (Trypsin) vs. `S/G/M/A189` (Chymotrypsin) specificity at Cutpoint 2 (`pos 184`, `+40 AA`), clearing the pre-confirmation gate against both baseline and matched-norm `Orth L4 + Orth L6` (`p_base = 6.44e-6`, `p_orth = 6.44e-6`, `ΔNLL_suffix = +0.255 < 0.40`, degeneracy `0.5% < 5%`).

## Canonical Files

| File | Description |
|---|---|
| `l4_to_l6_attribution.csv` | Stage 1 balanced (`12` `D189` vs. `12` `S/G/M/A189`) teacher-forced `L4 → L6` causal attribution table across `40` Layer 4 candidates (`±4σ` across Cutpoint 2 `pos 184–195`), identifying the top `k = 4` sign-consistent drivers (`z[16476]`, `z[5251]`, `z[12607]`, `z[16557]`; signs `[-1, -1, -1, +1]`; `σ_L4_ref = 1.1454`). |
| `l4_l6_synergy_sweep.csv` | Stage 2 `2 × 2` synergy sweep (`25` conditions × `192` strict `B = 1` completions = `4,800` completions across `12` zero-overlap M3B S1A backbones): `Baseline`, `L4-only`, `L6-only`, `L4 + L6`, and full-subspace QR orthogonal controls. |
| `l4_l6_scorecard.json` | Machine-readable scorecard, bit-exact dual-layer zero-delta invariants (`max_abs_delta_z == 0.0`, `max_abs_delta_h == 0.0`), explicit synergy tests (`L4 + L6` vs. `L4-only ±6σ` and `L6-only ±6σ`), and decision-gate verdict (`reserved_cohort_opened: false`). |

## Key Quantitative Results

- **Baseline (`0, 0`):** `D189 = 60.4%` (`116/192`), `Chym189 = 9.9%` (`19/192`), `GDSGG[PA] = 80.2%`, `ΔNLL_suffix = 0.000`, degeneracy `0.5%`.
- **`L6-only` (`+6σ`):** `D189 = 54.2%` vs. `Orth 58.9%` (`p_base = 0.256`, `p_orth = 0.410`) — **FAILS** (reproducing Milestone 5D).
- **`L4-only` (`+6σ`):** `D189 = 41.7%` vs. `Orth 57.3%` (`p_base = 3.41e-4`, `p_orth = 3.03e-3`), `Chym189 = 23.4%` (`p_base = 5.43e-4`, `p_orth = 0.207`), `ΔNLL_suffix = +0.333`, `GDSGG[PA] = 57.3%`, degeneracy `0.5%` — **PASSES**.
- **`L4 + L6` (`+4σ, +4σ` — Pareto Winner):** **`D189 = 37.0%`** (`71/192`, `-23.4 pp`) vs. `Orth (+4,+4) 60.4%` (`p_base = 6.44e-6`, **`p_orth = 6.44e-6`**), **`Chym189 = 25.0%`** (`48/192`, `2.5×` baseline, `p_base = 1.39e-4`, `p_orth = 0.0590`), **`ΔNLL_suffix = +0.255`**, **`GDSGG[PA] = 68.8%`**, degeneracy `0.5%`. Significantly beats `L6-only +6σ` on both `D189` (`p = 0.00102`) and `Chym189` (`p = 0.00973`), and improves fluency (`+0.255` vs. `+0.333`) and `GDSGG[PA]` (`68.8%` vs. `57.3%`) over `L4-only +6σ` (`D189` `p = 0.403`).
- **`L4 + L6` (`+5σ, +5σ`):** `D189 = 35.9%` (`p_orth = 9.51e-5`), `Chym189 = 24.5%`, but `ΔNLL_suffix = +0.447` exceeds the `< 0.40` fluency gate.

## Producing Code & Figure

- Script: [`experiments/phase2b_l4_l6_circuit/run_phase2b_l4_l6_circuit.py`](../../../experiments/phase2b_l4_l6_circuit/run_phase2b_l4_l6_circuit.py)
- Dual-layer hook harness: [`analysis/steering/additive_hook.py`](../../../analysis/steering/additive_hook.py) (`ProGen3MultiLayerSteeringHooks`)
- Publication figure: [`figures/phase2b_l4_l6_circuit/01_l4_l6_circuit_and_synergy.png`](../../../figures/phase2b_l4_l6_circuit/01_l4_l6_circuit_and_synergy.png)
