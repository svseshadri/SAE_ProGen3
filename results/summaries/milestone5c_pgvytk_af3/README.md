# Milestone 5C — `PGVYTK z[24707]` Gated Prefix-Completion Frontier (Stage 2 AF3 `NOT RUN`)

Canonical numerical summaries for Milestone 5C testing whether end-to-end prefix-completion steering and secondary-structure modulation replicate on a third, independent C-terminal S1A module: **`PGVYTK z[24707]`** (`m2a_s1a10_fullseq_auxk`, `seed 137`, Layer 6, `σ_active = 0.7399`, `llm_val_pearson_r = 0.9571`, immediately upstream of the C-terminal α-helix).

## Automatic Stage 1 → Stage 2 Gate Verdict: `STAGE1_GATE_FAILED_NO_DIRECTIONAL_PASS`

- **Cohort & Cutpoint:** Exact `12` zero-overlap S1A backbones (`P00760`, `P00766`, + `10` M3B S1A), truncated immediately before aligned `Pro225` (`+25 AA` allowing natural `<EOS>`, `n = 16`/protein = `192`/condition, `T = 0.8, top_p = 0.95`, strict `B = 1` KV-cache, `delta_z == 0` startup invariants `all_passed = True`).
- **Why the Automatic Gate Did Not Pass:**
  - **Baseline (`α = 0`):** `PGVYTK = 74.5%`, `<EOS> = 44.3%`, `degen = 0.0%`.
  - **Negative arm (`−8σ / −12σ`):** Shows **protective preservation** relative to matched orthogonal (`74.0%` vs `50.5%` `Orth −8σ`, `p_orth = 3.19e-6`; `64.6%` vs `36.5%` `Orth −12σ`, `p_orth = 5.22e-8`), but does **not** exceed baseline (`p_base = 1.00 / 0.046`).
  - **Positive arm (`+8σ / +12σ`):** Mild inverted suppression (`+8σ`: `65.6%` vs `74.5%` base/orth, `p = 0.074`; `+12σ`: `57.8%` vs `74.5%` base `p_base = 7.96e-4` and `68.8%` `Orth +12σ`, **`p_orth = 0.0341 > 0.01`**), missing the preregistered `p_orth < 0.01` threshold.
- **Stage 2 AlphaFold 3 (`84` Folds):** **`NOT RUN`** per the preregistered automatic gate (zero wasted GPU hours).

## Canonical Files

- `pgvytk_frontier_dose_sweep.csv` — `13` aggregated condition rows (`n = 192` completions/condition, consensus & per-position rates, `<EOS>` rate, `ΔFlu`, `ΔNLL_suffix`, degeneracy, Fisher's exact `p_base`/`p_orth`).
- `pgvytk_frontier_scorecard.json` — Strict `B = 1` invariants, baseline rates, and automatic Stage 1 gate decision (`gate_passed: false`).
- **Producing Script:** [run_milestone5c_pgvytk_af3.py](file:///home/svs25/SAE/experiments/milestone5c_pgvytk_af3/run_milestone5c_pgvytk_af3.py)
- **Figure:** [01_pgvytk_frontier_and_af3_validation.png](file:///home/svs25/SAE/figures/milestone5c_pgvytk_af3/01_pgvytk_frontier_and_af3_validation.png)
