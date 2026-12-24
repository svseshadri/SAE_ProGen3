# Milestones 3A & 3B: Independent Behavioral (`Gate W`) & Prospective Biological Confirmation

Canonical compact numerical summaries, pre-registered protocol, anti-leakage audits, and provenance manifests for **Milestone 3A** (pre-registered one-shot `Gate W` independent behavioral confirmation on the untouched 368-protein reserved cohort / 726-sequence cluster expansion) and **Milestone 3B** (prospective independent biological confirmation of frozen Milestone 2B latents and discovery-frozen `k = 8` circuits on newly fetched, `0%` 70%-ID overlap UniProtKB/Swiss-Prot & segregated UniProtKB `IPR001314` EC protease cohorts).

## Milestone 3A — One-Shot `Gate W` Behavioral Confirmation (`COMPLETE`)

| File | Description |
|---|---|
| `gate_w_preregistered_spec.json` | Pre-registered confirmation protocol locked *before* opening `final_cohort.csv` (SHA-256 `e8f3ed027dc4361d199d8c395e21ece8a51476cb785b76dd5891974aee16a9d0`), freezing the 4 checkpoints, primary/secondary patch policies, `B = 2,000` cluster-level bootstrap spec, and pre-specified decision criteria. |
| `gate_w_behavioral_confirmation.csv` | One-shot paired behavioral confirmation (`24` data rows) across `reserved_final_cohort_368` (`368` clusters / `368` reps) and `reserved_clusters_726` (`368` clusters / `726` seqs) under both `full_sequence_patch [0..L+3]` and `residue_only_patch [2:-2]`, reporting CW & SW metrics, `B = 2,000` cluster-bootstrap paired `ID − OOD` 95% CIs, held-out utilization (`99.993–100.00%`), and 3-seed mean ± SD. |
| `experiment_manifest_gate_w.json` | Complete provenance manifest verifying spec SHA-256, `one_shot_execution_confirmed = true`, `0` train/test overlap, exact `0.0` identity & additive zero-delta invariants, live hook equivalence, pre/post SHA-256 of all 9 protected artifacts, scorecard, GPU 5 metadata, and wall time (`150.04s`). |

## Milestone 3B — Prospective Independent Biological Confirmation (`COMPLETE`)

| File | Description |
|---|---|
| `prospective_cohort_audit.json` | Full UniProtKB `Release 2026_04` cryptographic provenance, MMseqs2 70%-ID anti-leakage proof (`0` hits vs `54,635` prior accessions across `s1a70_{train,val,test}` + `final_cohort.csv`), 30%-ID S1A anti-contamination on S8/BG controls, nearest-neighbor BG length balance (`|SMD_length| = 0.0313 < 0.10`), reviewed Swiss-Prot support (`159` S1A / `92` clu / `G_eff = 43.4`; `183` S8 / `88` clu; `318` BG / `313` clu), transparent documentation of `0` surviving reviewed-only Swiss-Prot `EC 3.4.21.4/35/1/36` entries at `<70%` ID, and segregated `IPR001314`-verified UniProtKB EC panel (`384–400` seqs, `302–313` clusters, `G_eff = 190.5–197.0`). |
| `prospective_bio_confirmation.csv` | Strictly out-of-sample frozen-latent evaluation (`52` data rows; ZERO feature re-selection or probe refitting) covering Tier-1 1-AA catalytic `His`/`Ser`, Tier-1/2 structural pocket anchors (`Val213`, `PGVY`), frozen discovery `k = 8` Trypsin/Chymotrypsin & Basic/Hydrophobic circuits, and frozen `<1%` BG natural `z > 0` sparse specificity vs Trial 140 and 5-seed Random 32K (`10%` norm), with `B = 1,000` paired cluster bootstraps and 3-seed mean ± SD. |
| `experiment_manifest_bio_confirmation.json` | Complete provenance manifest recording exact frozen discovery circuits, scalers, logistic weights, `<1%` BG latent IDs, `zero_feature_reselection_on_prospective_confirmed = true`, pre/post SHA-256 of all 9 protected artifacts, GPU 5 metadata, and wall time (`457.00s`). |

## Producing Code, Tests & Figures

- Reusable analytical libraries:
  - [`analysis/fidelity/independent_confirmation.py`](../../../analysis/fidelity/independent_confirmation.py)
  - [`analysis/interpretability/prospective_bio_confirmation.py`](../../../analysis/interpretability/prospective_bio_confirmation.py)
- Experiment runners:
  - [`experiments/behavioral_fidelity/run_gate_w_confirmation.py`](../../../experiments/behavioral_fidelity/run_gate_w_confirmation.py)
  - [`experiments/incremental_interpretability/run_prospective_bio_confirmation.py`](../../../experiments/incremental_interpretability/run_prospective_bio_confirmation.py)
- Figure generator: [`analysis/visualization/independent_confirmation_figures.py`](../../../analysis/visualization/independent_confirmation_figures.py)
- Unit & invariant tests: [`tests/test_independent_confirmation.py`](../../../tests/test_independent_confirmation.py)
- Figures (`300-DPI PNG only`):
  - [`figures/independent_confirmation/01_gate_w_behavioral_confirmation.png`](../../../figures/independent_confirmation/01_gate_w_behavioral_confirmation.png)
  - [`figures/independent_confirmation/02_prospective_bio_confirmation_frozen_latents.png`](../../../figures/independent_confirmation/02_prospective_bio_confirmation_frozen_latents.png)
