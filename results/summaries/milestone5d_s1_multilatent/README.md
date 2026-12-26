# Milestone 5D — Norm-Budgeted, Decaying Multi-Latent Layer 6 S1-Pocket Diagnostic

Canonical numerical summaries for Milestone 5D testing whether a sign-aligned, norm-budgeted 4-latent S1-pocket composite direction (**`Asp189 z[4021]` + `K188 z[13078]` + `Leu184 z[21821]` + `Tryp/Chym z[17315]`**, `σ_ref = 0.54606`) with token-wise exponential decay (`τ = 8`) vs. constant steering (`τ = ∞`) shifts aligned `D189` vs. `S/G/M/A189` at Cutpoint 2 (`before_pos184`, `+40 AA`) on the `12` zero-overlap M3B S1A backbones under strict `B = 1` KV-cache execution.

## Pre-Confirmation Decision Gate Verdict: `FAIL_CLOSE_SINGLE_LAYER_L6_S1_POCKET`

- **Result (`0/8` target conditions pass):** Across all `6` decaying doses (`-8σ..+8σ`) and both constant doses (`±6σ`), the composite S1-pocket direction tracked its full-subspace matched-norm orthogonal control (`all D189 p_orth >= 0.307`, `all Chym189 p_orth >= 0.106`), cleanly closing single-layer Layer 6 S1-pocket `D189 ↔ Chym189` reprogramming.
- **Schedule Effect (`τ = 8` vs. `τ = ∞`):** Exponential decay (`τ = 8`) reduced local `40-AA` `ΔNLL_suffix` by `0.088–0.091` nats relative to constant steering at `±6σ` (`-0.104 / -0.026` vs. `-0.013 / +0.062`) and raised downstream `GDSGG[PA]` preservation (`79.2–80.7%` vs. `76.0–77.1%`), confirming that decaying schedules improve generation stability even when single-layer specificity steering is null.
- **Next Gate:** Proceed to `final_cohort.csv` (`368`-protein reserved cohort, still completely untouched) confirmation with the two independently verified bipolar targets: **`Gly193 z[22583]`** and **`Val213 z[6413]`**.

## Canonical Files

- `s1_multilatent_dose_schedule_sweep.csv` — `17` aggregated rows (`baseline`, `decay_tau8` at `±4/6/8σ`, `constant` at `±6σ`, target & full-subspace orthogonal; overall and WT-`D189` vs. WT-non-`D189` stratified rates, `GDSGG[PA]`/`SWG`, `ΔFlu`, `ΔNLL_suffix`, Fisher's exact `p_base`/`p_orth`).
- `s1_multilatent_scorecard.json` — Strict `B = 1` invariants, cohort breakdown (`reserved_368_cohort_untouched: true`), and pre-confirmation gate verdict.
- **Producing Script:** [run_milestone5d_s1_multilatent.py](file:///home/svs25/SAE/experiments/milestone5d_s1_multilatent/run_milestone5d_s1_multilatent.py)
- **Figure:** [01_s1_multilatent_decay_vs_constant.png](file:///home/svs25/SAE/figures/milestone5d_s1_multilatent/01_s1_multilatent_decay_vs_constant.png)
