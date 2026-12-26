# SAE for ProGen-3 — Project Update (December 26, 2026)

## Milestone 5C — `PGVYTK z[24707]` Gated Prefix-Completion Frontier (Stage 1 `COMPLETE`, Stage 2 AF3 `NOT RUN`)

**Status:** Stage 1 Prefix-Completion Frontier **`COMPLETE`**; Automatic Stage 1 → Stage 2 Gate **`FAILED (STAGE1_GATE_FAILED_NO_DIRECTIONAL_PASS)`**; Stage 2 AlphaFold 3 (`84` folds) **`NOT RUN`** (halted cleanly per preregistered gate).

---

### 1. Scientific Motivation & Hypothesis
Following Milestone 5 (`Gly193 z[22583]`, selective `+1.85 Å` oxyanion-hole distortion, `p = 0.0014`) and Milestone 5B (`Val213 z[6413]`, strong inverted bipolar `SWG` control `p = 1.52e-10` with sub-Ångström `0.120 vs 0.187 Å` β-strand tightening), Milestone 5C tested a third independent S1A module: **`PGVYTK z[24707]`** (`m2a_s1a10_fullseq_auxk`, `seed 137`, Layer 6, `σ_active = 0.7399`, `llm_val_pearson_r = 0.9571`, `seq_fire_rate_s1a = 94.7%`), located immediately upstream of the C-terminal α-helix (`Pro225–Lys230`).

**Gated Protocol:** Advance to Stage 2 AlphaFold 3 (`84` folds) only if at least one dose (`±8σ` or `±12σ`) achieves strict directional separation on aligned `PGVYTK` consensus retention against **both** `α = 0` baseline and pre-paired matched orthogonal control (`Fisher's exact p < 0.01`, degeneracy `< 5%`).

---

### 2. Experimental Methodology, Controls & Resources
- **Cohort & Cutpoint:** Exact `12` zero-overlap S1A backbones (`P00760`, `P00766`, + `10` M3B S1A), truncated immediately before aligned `Pro225` (`+25 AA` allowing natural C-terminal `<EOS>` termination, `n = 16`/protein = `192`/condition, `T = 0.8, top_p = 0.95`, strict `B = 1` KV-cache).
- **Invariants & Controls:** Startup `delta_z == 0` bit-exact KV-cache invariants verified (`all_passed = True`); pre-paired matched-norm orthogonal control (`seed 74707`) evaluated across `α ∈ {-12, -8, -4, +4, +8, +12} × σ_active`.
- **Computational Resources:** `coltrane.egr.duke.edu`, idle `NVIDIA L40S` (`CUDA_VISIBLE_DEVICES=5`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `0 / 46,068 MiB` pre-launch), `6` spawned strict `B = 1` workers, wall time **`288.9s`** (`4m 49s`). `final_cohort.csv` and all frozen checkpoints/historical reports remained untouched.
- **Commands Executed:**
  - `CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -u experiments/milestone5c_pgvytk_af3/run_milestone5c_pgvytk_af3.py --stage frontier --device cuda:0 --workers 6`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.milestone5c_pgvytk_af3_figures`

---

### 3. Quantitative Results — Stage 1 Frontier (`n = 192` / condition)

| Condition | Dose (`α`) | `PGVYTK` Rate | `<EOS>` Rate | `Δ` vs Base | `Δ` vs Orth | `p_base` | `p_orth` | `ΔFlu` | `ΔNLL_suffix` | Degen. | Gate Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | `0σ` | `74.5%` | `44.3%` | `0.0 pp` | — | `1.00` | — | `0.000` | `0.000` | `0.0%` | — |
| Target | `-12σ` | `64.6%` | `22.4%` | `-9.9 pp` | `+28.1 pp` | `0.0457` | `5.22e-8` | `+0.022` | `+0.331` | `0.0%` | `False` (protective vs orth only) |
| Target | `-8σ` | `74.0%` | `30.2%` | `-0.5 pp` | `+23.4 pp` | `1.00` | `3.19e-6` | `+0.008` | `+0.113` | `0.0%` | `False` (protective vs orth only) |
| Target | `-4σ` | `72.4%` | `41.7%` | `-2.1 pp` | `+5.2 pp` | `0.729` | `0.317` | `+0.003` | `+0.029` | `0.0%` | `False` |
| Target | `+4σ` | `68.2%` | `47.9%` | `-6.2 pp` | `-7.3 pp` | `0.214` | `0.140` | `+0.002` | `+0.008` | `0.0%` | `False` |
| Target | `+8σ` | `65.6%` | `47.9%` | `-8.9 pp` | `-8.9 pp` | `0.0744` | `0.0744` | `+0.007` | `+0.085` | `0.0%` | `False` |
| Target | `+12σ` | `57.8%` | `43.8%` | `-16.7 pp` | `-10.9 pp` | `7.96e-4` | **`0.0341`** | `+0.018` | `+0.268` | `0.0%` | **`False`** (`p_orth > 0.01`) |
| Orth (ref) | `-8 / +8σ` | `50.5% / 74.5%` | `27.1% / 53.1%` | `-24.0 / 0.0 pp` | — | `1.8e-6 / 1.00` | — | `+0.011 / +0.005` | `+0.194 / +0.058` | `0.0% / 0.5%` | — |
| Orth (ref) | `-12 / +12σ` | `36.5% / 68.8%` | `18.8% / 45.3%` | `-38.0 / -5.7 pp` | — | `7.0e-14 / 0.258` | — | `+0.027 / +0.016` | `+0.417 / +0.218` | `0.5% / 0.0%` | — |

---

### 4. Scientific Interpretation & Conclusions
1. **Honest Negative / Sub-Threshold Gate Outcome:** Despite `PGVYTK z[24707]` having the highest observational held-out simulation correlation in the panel (`llm_val_pearson_r = 0.9571`), single-latent Layer 6 steering did **not** clear the preregistered `p_base < 0.01` AND `p_orth < 0.01` directional gate (`+12σ` reached `p_base = 7.96e-4` but `p_orth = 0.0341 > 0.01`; `-8σ/-12σ` showed strong protective preservation relative to orthogonal [`+23.4 / +28.1 pp`, `p <= 3.19e-6`] without exceeding unsteered baseline `74.5%`).
2. **Observational Interpretability ≠ Autoregressive Controllability:** Across our three Milestone 5 benchmarks (`Gly193 z[22583]`, `Val213 z[6413]`, `PGVYTK z[24707]`), observational correlation (`r = 0.957` on `PGVYTK` vs `r = 0.313` on `Val213`) did not predict autoregressive steering strength — reinforcing `AGENTS.md` Invariant 7 that observational detection and causal generative control are distinct scientific properties.
3. **Zero Wasted Compute:** Per the automatic gate, Stage 2 AlphaFold 3 (`84` folds) was cleanly skipped (`NOT RUN`).

---

### 5. Generated Artifacts & Verification
- **Code:** [`analysis/structural/pgvytk_geometry.py`](../analysis/structural/pgvytk_geometry.py), [`experiments/milestone5c_pgvytk_af3/run_milestone5c_pgvytk_af3.py`](../experiments/milestone5c_pgvytk_af3/run_milestone5c_pgvytk_af3.py), [`analysis/visualization/milestone5c_pgvytk_af3_figures.py`](../analysis/visualization/milestone5c_pgvytk_af3_figures.py), [`tests/test_milestone5c_pgvytk_af3.py`](../tests/test_milestone5c_pgvytk_af3.py).
- **Canonical Summaries (`results/summaries/milestone5c_pgvytk_af3/`):** `pgvytk_frontier_dose_sweep.csv`, `pgvytk_frontier_scorecard.json`, `README.md`.
- **300-DPI PNG Figure (`figures/milestone5c_pgvytk_af3/`, visually inspected, registered in `figures/figure_manifest.csv` -> `126` total):** `01_pgvytk_frontier_and_af3_validation.png`.
- **Local Git-Ignored Stage 1 Raw Outputs:** `results/20261226/milestone5c_pgvytk_af3/` (`0` `.cif`/`.pdb` files generated or tracked).


---

## Milestone 5D (Pre-Confirmation Diagnostic) — Norm-Budgeted, Decaying Multi-Latent Layer 6 Benchmark on the S1-Pocket Cluster

**Status:** `COMPLETE` (Execution `COMPLETE`; Pre-Confirmation Decision Gate Verdict: **`FAIL_CLOSE_SINGLE_LAYER_L6_S1_POCKET`** [`0/8` target conditions pass]; single-layer Layer 6 S1-pocket `D189 ↔ S/G/M/A189` testing cleanly closed).

---

### 1. Scientific Motivation & Hypothesis
In Gate F (`±4σ..±16σ`), single-latent Layer 6 steering on `Tryp/Chym z[17315]` tracked its matched orthogonal control on aligned `D189` vs. `S/G/M/A189`. Before unsealing the 368-protein reserved confirmation cohort (`final_cohort.csv`), Milestone 5D tested whether combining the co-localized 4-latent S1-pocket cluster (**`Asp189 z[4021]` + `K188 z[13078]` + `Leu184 z[21821]` + `Tryp/Chym z[17315]`**) into a single norm-budgeted composite decoder vector with a token-wise exponential decay schedule (`τ = 8` tokens) could selectively shift aligned `D189` vs. `S/G/M/A189` while keeping downstream `GDSGG[PA]` intact and local `|ΔNLL_suffix| < 0.40`.

---

### 2. Experimental Methodology, Controls & Resources
- **Composite Vector & Full-Subspace Orthogonal Control:** Extended [`analysis/steering/additive_hook.py`](../analysis/steering/additive_hook.py) with `make_composite_subspace_vectors` and optional `decay_tau` / `decay_start_position`. All 4 latents are Trypsin (`D189`)-positive (`s_i = +1`, equal weights `w_i = 1`), combined in normalized SAE space, decoded via `input_std` (no decoder bias, no `input_mean`), and scaled to the exact mean single-latent raw-space L2 norm (`σ_ref = median(σ_active) = 0.54606`). The control vector `v_orth` (`seed 94021`) was QR-orthogonalized against the **entire 4-latent raw-space subspace** and matched to the exact same L2 norm at every token step `t`.
- **Cohort, Cutpoint & Schedules:** Exact `12` zero-overlap M3B S1A backbones (`9` WT `D189`, `3` WT non-`D189`) at Cutpoint 2 (`before_pos184`, `+40 AA`, `n = 16`/protein = `192`/condition, `T = 0.8, top_p = 0.95`, strict `B = 1` KV-cache, startup `delta_z == 0` invariants `all_passed = True`):
  1. **Exponential Decay (`τ = 8`):** `α(t) = α_0 * exp(-t / 8)` at `α_0 ∈ {-8, -6, -4, +4, +6, +8} × σ_ref` + matched orthogonal.
  2. **Constant Reference (`τ = ∞`):** `α(t) = α_0` at `α_0 ∈ {-6, +6} × σ_ref` + matched orthogonal + `α = 0` baseline (`17` conditions total).
- **Computational Resources:** `coltrane.egr.duke.edu`, idle `NVIDIA L40S` (`CUDA_VISIBLE_DEVICES=5`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `0 / 46,068 MiB` pre-launch), `6` strict `B = 1` workers, wall time **`646.5s`** (`10m 47s`). `final_cohort.csv` remained completely untouched (`reserved_368_cohort_untouched: true`).

---

### 3. Quantitative Results (`n = 192` / condition)

| Schedule | Condition | Dose (`α₀`) | `D189` Rate | `Chym189` Rate | `GDSGG[PA]` | `ΔNLL_suffix` | Degen. | `p_orth (D189)` | `p_orth (Chym189)` | Gate Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | Baseline | `0σ` | `59.9%` | `18.2%` | `75.5%` | `0.000` | `0.0%` | — | — | — |
| Decay (`τ=8`) | Target | `-8σ` | `63.5%` | `19.3%` | `80.7%` | `-0.074` | `0.5%` | `1.000` | `0.344` | `False` |
| Decay (`τ=8`) | Target | `-6σ` | `65.1%` | `10.9%` | `80.7%` | **`-0.104`** | `0.0%` | `0.671` | `0.138` | `False` |
| Decay (`τ=8`) | Target | `-4σ` | `62.5%` | `14.1%` | `81.2%` | `-0.094` | `0.0%` | `0.832` | `0.774` | `False` |
| Decay (`τ=8`) | Target | `+4σ` | `55.7%` | `16.1%` | `77.6%` | `-0.058` | `0.0%` | `0.408` | `0.777` | `False` |
| Decay (`τ=8`) | Target | `+6σ` | `55.7%` | `19.3%` | `79.2%` | **`-0.026`** | `0.5%` | `1.000` | `0.127` | `False` |
| Decay (`τ=8`) | Target | `+8σ` | `54.2%` | `20.8%` | `76.0%` | `-0.003` | `0.0%` | `1.000` | `0.106` | `False` |
| Constant (`τ=∞`) | Target | `-6σ` | `64.1%` | `13.5%` | `77.1%` | `-0.013` | `0.5%` | `0.598` | `0.883` | `False` |
| Constant (`τ=∞`) | Target | `+6σ` | `49.5%` | `20.8%` | `76.0%` | `+0.062` | `0.0%` | `0.307` | `0.360` | `False` |

---

### 4. Conclusions & Pre-Confirmation Gate Decision
1. **Decay Improves Stability & Fluency:** Relative to constant steering (`τ = ∞`) at `±6σ`, exponential decay (`τ = 8`) lowered local `40-AA` `ΔNLL_suffix` by `0.088–0.091` nats (`-0.104 / -0.026` vs. `-0.013 / +0.062`) and improved downstream `GDSGG[PA]` preservation (`79.2–80.7%` vs. `76.0–77.1%`).
2. **Single-Layer Layer 6 S1-Pocket Reprogramming Is Conclusively Null (`0/8` pass):** Even combining all 4 co-localized S1-pocket latents under a clean norm budget and decaying schedule failed to separate from the full-subspace orthogonal control (`all D189 p_orth >= 0.307`, `all Chym189 p_orth >= 0.106`).
3. **Decision Gate Action:** **Close single-layer Layer 6 S1-pocket `D189 ↔ Chym189` testing** and proceed to the upcoming `final_cohort.csv` confirmation pass with the two independently verified bipolar autoregressive + AF3 targets: **`Gly193 z[22583]`** and **`Val213 z[6413]`**.

---

### 5. Generated Artifacts & Verification
- **Code:** [`analysis/steering/additive_hook.py`](../analysis/steering/additive_hook.py), [`experiments/milestone5d_s1_multilatent/run_milestone5d_s1_multilatent.py`](../experiments/milestone5d_s1_multilatent/run_milestone5d_s1_multilatent.py), [`analysis/visualization/milestone5d_s1_multilatent_figures.py`](../analysis/visualization/milestone5d_s1_multilatent_figures.py), [`tests/test_milestone5d_s1_multilatent.py`](../tests/test_milestone5d_s1_multilatent.py).
- **Canonical Summaries (`results/summaries/milestone5d_s1_multilatent/`):** `s1_multilatent_dose_schedule_sweep.csv` (`17` rows), `s1_multilatent_scorecard.json`, `README.md`.
- **300-DPI PNG Figure (`figures/milestone5d_s1_multilatent/`, visually inspected, registered in `figures/figure_manifest.csv` -> `127` total):** `01_s1_multilatent_decay_vs_constant.png`.


---

## Phase 2A — ProGen-3 Layer 4 Activation Extraction & Matched `seed 137` TopKSAE Training (`COMPLETE`)

### 1. Scientific Motivation & Hypothesis
- **Motivation:** Path B Stage 1 11-layer probing showed that within-S1A S1-pocket linear-probe specificity peaks at **Layer 4** (`AUROC = 0.807` Tryp/Chym) before Layer 6 (`0.769`), while Milestone 5D closed single-layer Layer 6 S1-pocket steering (`0/8` pass). Training a matched **Layer 4 TopKSAE (`seed 137`)** enables `L4 + L6` multi-layer circuit mapping and cross-layer causal attribution in Phase 2B.
- **Hypothesis:** Applying the identical `m2a_s1a10_fullseq_auxk` recipe (`90%` benign / `10%` S1A, full `[0..L+3]` tokens, `32,768-D`, `TopK = 32`, `AuxK`, `268.4M` tokens, `seed = 137`) at `hidden_index = 4` (`model.model.layers[3]` output) will achieve `< 1%` dead-latent rate, high downstream CE loss recovery, and surface S1A-selective and `D189`-vs-`S/G/M/A189` active-site candidates directly at Layer 4.

### 2. Experimental Methodology, Models, Datasets & Guardrails
- **Hardware & Environment:** `coltrane.egr.duke.edu`, GPU 5 (`NVIDIA L40S`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `CUDA_VISIBLE_DEVICES=5`), `/home/svs25/.conda/envs/sae/bin/python` (`torch 2.5.1+cu124`). Disk free pre-run: `1.9 TB`.
- **Strict `B = 1` Extraction Verification:** Preflight verified that batched `ProGen3BatchPreparer` (`B > 1`) introduces up to `2.00` absolute hidden-state drift vs. `B = 1` at `hidden_index = 4`. All Layer 4 pools were therefore extracted strictly at **`B = 1`** (`bfloat16`), matching evaluation and steering.
- **Datasets & Pools:**
  - Benign train pool: exact `5,136` sequences (`1,381,750` full `[0..L+3]` tokens) from `results/20261210/sprint4/data/train_index.csv`.
  - S1A train pool: exact `13,586` sequences (`3,598,224` full `[0..L+3]` tokens) from `data/processed/s1a70/s1a70_train.csv` (`class_label == 1`).
  - Val monitor pool: `512` non-reserved validation proteins (`benign_val_256` + `s1a_val_256`, `136,048` residue tokens). Total extracted: `5,116,022` tokens (`3.66 GB` float16 in gitignored `results/20261226/phase2a_l4_sae/pools/`).
  - Exact float64 mixture normalization (`s1a_fraction = 0.10`, `variance_floor = 1e-6`) computed strictly on training pools.
- **Anti-Leakage & Protected Artifacts:** `reserved_cohort_opened = false` (`final_cohort.csv` never opened); zero accession/sequence/cluster overlap across `s1a70_train`/`val`/`test` and M3B prospective cohorts; all protected Layer 6 checkpoints and normalizations verified SHA-256 unchanged pre- and post-run.
- **Scientific Invariants:** Live `hidden_index = 4` hook boundary equivalence passed; exact **`0.0`** identity-patch max-abs logit diff; exact **`0.0`** additive zero-delta hidden diff and logit diff; backbone fingerprint preserved (`88fa87ffbca6a5da...`).

### 3. Actual Quantitative Results

#### A. Training & Dictionary Health (`268,435,456` tokens, `65,536` steps, `56.6 min` on GPU 5)
- Final batch normalized MSE: `0.02773`, `AuxK = 0.00000`, `dead = 0`, `training_dictionary_utilization = 1.0000` (`100.0%`).
- Combined `val_512` utilization: **`99.957%`** (`32,754 / 32,768`; `0.043%` dead — well below the `< 1%` target).
- Calibrated `val_512` per-latent `σ_active`: median `0.3521`, p95 `1.5603`.

#### B. Downstream Fidelity Audit (Layer 4 `seed 137` vs. Layer 6 `seed 137`, Full-Sequence Patch)

| Cohort (`n = 256` each) | Layer | Explained Variance (`R²`) | Cosine | Clean NLL | Patched NLL (`ΔCE`) | Rel. `ΔNLL %` [95% CI] | Zero-Abl NLL | **CE Recovered** | KL | Top-1 | Val Util |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s1a_val_256`** | **L4 (`seed 137`)** | **0.9681** | 0.9470 | 2.4597 | 2.4532 (`-0.0065`) | **-0.263%** [-0.355, -0.175] | 4.8978 | **100.26%** | **0.0277** | **77.63%** | **97.73%** |
| **`s1a_val_256`** | L6 (`seed 137` ref) | 0.9543 | 0.9793 | 2.4597 | 2.4525 (`-0.0072`) | -0.298% | — | — | 0.0287 | 77.43% | 84.86% |
| **`benign_val_256`** | **L4 (`seed 137`)** | **0.9882** | 0.9583 | 1.6397 | 1.7343 (`+0.0946`) | **+7.057%** [+5.670, +8.623] | 4.8978 | **97.10%** | **0.1320** | **77.55%** | 99.81% |
| **`benign_val_256`** | L6 (`seed 137` ref) | 0.9577 | 0.9748 | 1.6397 | 1.7141 (`+0.0744`) | +5.445% | — | — | 0.1325 | 77.23% | 99.96% |

*(Residue-only patching matches full-sequence patching within `0.002 pp` on both cohorts, confirming zero special-token fragility at Layer 4.)*

#### C. Fast M3B S1A & Tryp-vs-Chym (`D189` vs. `S/G/M/A189`, Cutpoint 2 `pos 184–195`) Screen
- **Cohort:** `159` reviewed S1A, `183` S8, `318` matched BG (`0` overlap with `s1a70_val` / `final_cohort.csv`); `117` aligned S1A (`105` `D189` Trypsin-like vs. `12` `S/G/M/A189` Chymotrypsin/Elastase-like).
- **S1A Selectivity:** `3,300` latents at `BH q < 0.01` (`r > 0`), including **`25` latents with `AUROC >= 0.90`**: lead `z[24770]` (`AUROC = 0.9859`, `r = 0.9277`, `q = 3.59e-279`), `z[19003]` (`AUROC = 0.9797`, `r = 0.8556`, also `r_d189 = -0.4469`, `q = 9.10e-5`), `z[28716]` (`AUROC = 0.9765`), `z[29280]` (`AUROC = 0.9689`).
- **Active-Site `D189` vs. `S/G/M/A189` (Cutpoint 2 `184–195`):** `412` latents at `BH q < 0.05` (`358` at `q < 0.01`): lead `z[20308]` (`r = -0.6625`, `q = 1.35e-11`, peak `190`), `z[17897]` (`r = -0.6148`, `q = 2.73e-9`, peak `191`, `S1A AUROC = 0.682`), `z[24540]` (`r = -0.6104`, `q = 2.98e-9`, peak `194`), `z[13016]` (`r = -0.5765`, peak `184`), `z[31919]` (`r = -0.5713`, peak `193`).

### 4. Limitations & Nuances
- Benign relative `ΔNLL` is slightly higher at Layer 4 (`+7.06%`) than Layer 6 (`+5.44%`), even though Layer 4 achieves higher explained variance (`0.9882` vs. `0.9577`), lower KL (`0.1320` vs. `0.1325`), and higher Top-1 (`77.55%` vs. `77.23%`) — likely reflecting earlier-layer sensitivity on low-native-NLL tail proteins.
- Because `prospective_s1a.csv` is heavily imbalanced (`105` `D189` vs. `12` `S/G/M/A189`), top `|r|` Cutpoint 2 hits are predominantly `S/G/M/A189`-enriched (negative `r`); Phase 2B should combine this fast screen with balanced EC-panel attribution when mapping `L4 → L6` S1-pocket circuits.
- Full 32K LLM annotation was intentionally skipped per scope.

### 5. Artifacts, Verification & Next Gate
- **Code:** `experiments/phase2a_l4_sae/run_phase2a_l4_sae.py`, `analysis/visualization/phase2a_l4_sae_figures.py`, `tests/test_phase2a_l4_sae.py`.
- **Canonical Summaries (`results/summaries/phase2a_l4_sae/`):** `l4_sae_training_metrics.csv`, `l4_sae_fidelity_scorecard.json`, `l4_m3b_s1a_top_candidates.csv`, `README.md`.
- **Local Git-Ignored Artifacts (`results/20261226/phase2a_l4_sae/`):** `pools/l4_{benign_train,s1a_train,val_monitor}*.f16.bin`, `l4_s1a10_fullseq_auxk_seed137/milestone_268435456.pt` (SHA-256 `45c3ae8fc5784381d314c8e7d36ce6ba4175e0bcc672c7336105d75bf1e99a4e`), `l4_norm_stats.pt`, `l4_latent_sigma_active.pt`, `l4_m3b_screen_arrays.npz`.
- **300-DPI PNG Figure (`figures/phase2a_l4_sae/`, visually inspected, registered in `figures/figure_manifest.csv` -> `128` total):** `01_l4_sae_training_and_m3b_screen.png`.
- **Next Gate:** Pause for review of the Layer 4 fidelity scorecard and top M3B S1A candidates before launching Phase 2B (`L4 → L6` multi-layer circuit mapping).
