# Pre-Milestone 4 Package — Canonical Numerical Summaries

Frozen reference checkpoint: **`m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK=32`, full `[0..L+3]` tokens, `268,435,456` tokens)** (`SHA-256: 0fb1535d3accf2827c942607554b140dc884f7bd297582d64946c19b9b15f72f`), shared `10%` S1A / `90%` benign normalization (`42704da0...`).

All 6 Pre-Milestone 4 deliverables were executed on `coltrane.egr.duke.edu` (GPU 5, NVIDIA L40S) with zero access to the 368-protein reserved confirmation cohort (`final_cohort.csv`).

## Files

| File | Task | Description |
|---|---|---|
| [`circuit_deep_dive_annotations.csv`](circuit_deep_dive_annotations.csv) | Task 1 | Contrastive `gemini-4-neon` auto-interpretations and blinded Milestone 3B held-out simulation verification for all `16` unique circuit + rescued landmark latents (`8` Tryp/Chym, `8` Basic/Hyd, `Gly193 z[22583]`, `SWG216 W z[28803]`). `10/16` held-out verified, mean M3B `r = 0.7234`, total spend `\$0.8334`. |
| [`task1_circuit_deep_dive_manifest.json`](task1_circuit_deep_dive_manifest.json) | Task 1 | Full API spend breakdown, `IPR000209` resolution audit (`z[6045]` N-terminal `PxG` loop glycine vs. `z[9406]` ubiquitous fold/loop feature), disjointness check, and protected-artifact SHA-256 verification. |
| [`milestone4_curated_causal_panel.json`](milestone4_curated_causal_panel.json) & [`milestone4_curated_causal_panel.csv`](milestone4_curated_causal_panel.csv) | Task 2 | Preregistered `16`-latent Milestone 4 causal steering panel rescuing `Asp189 z[4021]`, `Asp102 z[23728]`, and `Oxyanion Asp194 z[31870]`, explicitly excluding S8 confounders `z[24678]` and `z[30789]`, and pre-pairing every target with a matched-firing-rate random latent, a deterministic matched-norm orthogonal decoder control (`\|cos\| ≤ 2e-8`), and `P00780 + M3B_S8(183) + M3B_BG(318)` off-target cohorts. |
| [`autoregressive_hook_invariants.json`](autoregressive_hook_invariants.json) | Task 3 | Exact zero-delta (`delta_z == 0`) verification for `analysis/steering/additive_hook.py`: hook boundary diff `0.0`, teacher-forced `max_abs_logit_diff = 0.0` across `P00760`, `P00766`, `P00780`, and benign `O15318`, plus bit-identical KV-cache autoregressive generation (`use_cache=True`, `64` steps) for greedy and fixed-seed (`seed=42`) sampling. |
| [`impulse_logit_lens_attribution.csv`](impulse_logit_lens_attribution.csv) | Task 4 | Causal-LM-indexed Layer 6 → 11 impulse logit-lens (`ε ∈ {+1σ, +2σ}`, target decoder vs. matched-norm orthogonal control) recording exact `Δlogit(AA)` at `t+1, t+2, t+3` and downstream KL across the curated panel + `k = 8` Tryp/Chym circuit on `P00760` and `P00766`. |
| [`insilico_dms_sensitivity.csv`](insilico_dms_sensitivity.csv) | Task 5 | In-silico DMS (`19` substitutions × `8` active-site/pocket positions + distant solvent-exposed surface negative control `N120` at `27.3 Å` / `N204` at `28.8 Å`) on `P00760` & `P00766`, plus the Hedstrom/Craik specificity swap (`D189S` alone vs. `D189S + Loop 1 [185–195] & Loop 2 [217–223]`). |
| [`s1a_3d_structural_mapping.csv`](s1a_3d_structural_mapping.csv) | Task 6 | Pairwise-aligned 3D structural mapping onto `PDB 1S0Q` (`P00760`) and `PDB 4CHA` (`P00766`) with minimum heavy-atom and Cα distances to `Ser195 Oγ`, `Asp189 Cγ`/`Ser189 Oγ`, `Asp194 Cγ`, and `Ile16 N`. |
| [`pre_milestone4_manifest.json`](pre_milestone4_manifest.json) | Tasks 2–6 | Execution metadata, GPU 5 verification, protected-artifact hashes, and row counts. |

## Producing Scripts

- `experiments/pre_milestone4/run_task1_circuit_deep_dive.py`
- `experiments/pre_milestone4/run_tasks2_to_6_pre_milestone4.py`
- `analysis/steering/additive_hook.py`
- `analysis/visualization/pre_milestone4_figures.py`
