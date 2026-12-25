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
| **3. Autoregressive Causal Shift (Part 2 `±4σ` + Dec 25 Frontier `±8σ..±16σ`)** | **PARTIAL (1/3 targets, suppression only)** | At `±4σ` (`Part 2`), `0/40` conditions cleared `p < 0.01` (`|ΔFlu| <= 0.022`). Extending strictly at `B = 1` across `±8σ..±16σ` (`Experiments A–C`): **`Gly193 z[22583]`** clears strict directional suppression at **`-8σ`** (`GDSGG[PA] 84.4% → 38.0%` vs. orth `57.8%`, `p_base = 3.50e-21`, `p_orth = 1.50e-4`, full-seq `ΔFlu = +0.0713`, `0.0%` degen) and **`-12σ`** (`0.0%` vs. orth `9.4%`, `p_orth = 5.02e-6`, vs. random `19.3%`, `ΔFlu = +0.1501`, `3.6×` lower BG `ΔFlu = +0.0413`), and shows opposite-sign protective preservation at `+8/+12/+16σ` (`+17.2/+26.0/+30.2 pp` above orth, `p_orth <= 7.3e-4`). However, local 35-AA suffix `ΔNLL_suffix` exceeds `+0.25` at `|α| >= 8σ` (`+0.666` / `+1.411`), **`Cys191–220 z[26019]`** fails directional suppression (orthogonal suppressed *more* than target at `-8σ/-12σ/-16σ`), **`Tryp/Chym z[17315]`** fails S1-pocket `D189` rewriting (`all p_orth > 0.14`), and shortening the N-terminal prefix (`64 AA` / `24 AA`) collapses ProGen-3's unsteered S1A fold prior (`0.0%` `GDSGG[PA]`). |

## Canonical Files

- `gate_f_teacher_forced_dose_response.csv` — `2,304` aggregated rows (`3` cohorts × `16` curated targets × `3` conditions [`target`, `matched_random`, `matched_orthogonal`] × `2` spatial modes [`localized`, `global`] × `8` non-zero/zero doses including explicit `knockout`).
- `gate_f_matched_kl_specificity.csv` — `192` paired cluster-bootstrap (`B = 1,000`, `n = 34` S1A clusters) specificity comparisons against matched random and matched orthogonal controls plus S8 (`n = 17` clusters) and BG (`n = 16` clusters) off-target KL.
- `gate_f_autoregressive_steering.csv` — `480` per-protein autoregressive prefix-completion rows across Cutpoint 1 (before `Gly193`, `+25 AA`, `19` conditions × `12` proteins × `16` samples) and Cutpoint 2 (before pos `184`, `+40 AA`, `21` conditions × `12` proteins × `16` samples).
- `gate_f_scorecard.json` — Initial preregistered 3-criterion `Gate F` pass/fail scorecard (`PARTIAL`: C1 `PASS`, C2 `PASS`, C3 `FAIL` at `±4σ`).
- `experiment_manifest_gate_f.json` — Full provenance, GPU 5 verification, protected-artifact SHA-256 verification, cohort counts/Kish $G_{\text{eff}}$, empirical `σ_active` table, and wall-clock runtime (`760.7s`).
- `gate_f_frontier_dose_sweep.csv` — Dec 25 Experiment A strict `B = 1` higher-dose autoregressive frontier (`57` rows across `Gly193 z[22583]`, `Cys191–220 z[26019]`, `Tryp/Chym z[17315]` from `-16σ` to `+16σ`, plus matched orthogonal and `±12σ` matched random controls; `192` completions/condition).
- `gate_f_frontier_prefix_ablation.csv` — Dec 25 Experiment B shorter-prefix / weakened-prior ablation (`63` rows comparing `full_homologous ~310 AA` vs. `medium_64aa` vs. `short_24aa` across `192` completions/condition).
- `gate_f_frontier_offtarget_fluency.csv` — Dec 25 Experiment C off-target fluency check (`18` rows across `4` M3B S8 subtilisins and `4` M3B benign BG proteins, `32` completions/condition).
- `gate_f_frontier_scorecard.json` — Dec 25 strict directional frontier scorecard (`criterion_3_frontier_verdict: PARTIAL_DIRECTIONAL_SUPPRESSION_ONLY`, `updated_gate_f_overall_status: PARTIAL`, full-seq vs. 35-AA suffix fluency boundaries, audit notes, GPU 5 & strict `B = 1` invariant verification; wall time `3,154.9s`).
- **Frontier Producing Script:** [run_gate_f_autoregressive_frontier.py](file:///home/svs25/SAE/experiments/milestone4_gate_f/run_gate_f_autoregressive_frontier.py)
