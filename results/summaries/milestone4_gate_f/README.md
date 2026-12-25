# Milestone 4 (`Gate F`) — Localized & Autoregressive Additive Causal Interventions

Canonical numerical summaries for Milestone 4 (`Gate F`) evaluating canonical additive SAE interventions (`h_steered = h + W_dec @ (z_steered - z)`, zero decoder bias, zero normalization mean reinsertion) on the lead replicated Layer 6 checkpoint **`m2a_s1a10_fullseq_auxk` (`seed 137`)**.

## Frozen Reference Checkpoint & Integrity

- **Checkpoint:** `results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed137/milestone_268435456.pt`
- **SHA-256:** `0fb1535d3accf2827c942607554b140dc884f7bd297582d64946c19b9b15f72f`
- **Normalization:** `results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed42/normalization_s1a10_fullseq.pt`
- **Reserved 368-Protein Confirmation Cohort (`final_cohort.csv`):** Completely untouched (`0` overlap).
- **Producing Script:** [run_gate_f_causal_interventions.py](file:///home/svs25/SAE/experiments/milestone4_gate_f/run_gate_f_causal_interventions.py)
- **Steering Hook:** [additive_hook.py](file:///home/svs25/SAE/analysis/steering/additive_hook.py)

## Overall `Gate F` Outcome: `PARTIAL`

| Criterion | Status | Quantitative Summary |
|---|---|---|
| **1. Invariant Integrity** | **PASS** | `0.0` hook boundary diff; `0.0` teacher-forced zero-delta max abs diff (`P00760`, `P00766`, `P00780`, `O15318`); `0.0` Layer-6 suffix equivalence diff; exact bit-identical autoregressive KV-cache (`use_cache=True`) token-ID match (`greedy` & `sampled_seed42`, `32` hook calls). |
| **2. Teacher-Forced Causal Specificity** | **PASS** | `72` `(target × spatial_mode × dose)` rows (`14` unique targets; `65` strictly positive-effect rows across `13` targets) beat **both** matched-BG random latent and matched-norm orthogonal decoder direction (`95%` paired cluster-bootstrap CI `> 0`, `B = 1,000`, `n = 34` S1A clusters) at `KL_off <= 0.10` (`68` rows at `KL_off <= 0.05`). `39` rows (`12` unique targets; `38` positive-effect across `11` targets) additionally satisfy `S8 KL < S1A KL` and `BG KL < S1A KL`. Lead localized knockout: `Gly193 z[22583]` `+0.637` signed Δlogit (`95% CI +0.423..+0.635` vs. orth), `KL_off = 3.9e-5`, `152×` lower BG KL (`1.0e-6`). |
| **3. Autoregressive Causal Shift** | **FAIL** | `0` conditions crossed the preregistered `Fisher's exact p < 0.01` threshold against **both** unsteered baseline and matched orthogonal control (`n = 192` completions/condition across `12` cluster-diverse S1A proteins). Fluency remained completely intact (`|ΔFluency NLL| <= 0.022 << 0.25`, degeneracy `<= 1.04%`). Strongest sub-threshold directional signal: `Gly193 z[22583] -4σ` reduced `GDSGG[PA]` from `84.4%` (`162/192`) to `74.0%` (`142/192`; `p = 0.0166` vs. unsteered, `p = 0.111` vs. orth `81.2%`). |

## Canonical Files

- `gate_f_teacher_forced_dose_response.csv` — `2,304` aggregated rows (`3` cohorts × `16` curated targets × `3` conditions [`target`, `matched_random`, `matched_orthogonal`] × `2` spatial modes [`localized`, `global`] × `8` non-zero/zero doses including explicit `knockout`).
- `gate_f_matched_kl_specificity.csv` — `192` paired cluster-bootstrap (`B = 1,000`, `n = 34` S1A clusters) specificity comparisons against matched random and matched orthogonal controls plus S8 (`n = 17` clusters) and BG (`n = 16` clusters) off-target KL.
- `gate_f_autoregressive_steering.csv` — `480` per-protein autoregressive prefix-completion rows across Cutpoint 1 (before `Gly193`, `+25 AA`, `19` conditions × `12` proteins × `16` samples) and Cutpoint 2 (before pos `184`, `+40 AA`, `21` conditions × `12` proteins × `16` samples).
- `gate_f_scorecard.json` — Preregistered 3-criterion `Gate F` pass/fail scorecard and full autoregressive condition summary table.
- `experiment_manifest_gate_f.json` — Full provenance, GPU 5 verification, protected-artifact SHA-256 verification, cohort counts/Kish $G_{\text{eff}}$, empirical `σ_active` table, and wall-clock runtime (`760.7s`).
