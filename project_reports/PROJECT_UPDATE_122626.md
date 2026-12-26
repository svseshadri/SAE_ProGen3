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


---

## Phase 2B — Balanced `L4 → L6` Causal Attribution & Dual-Layer (`L4 + L6`) Cutpoint 2 Synergy Sweep (`PASS_L4_L6_ELIGIBLE_FOR_FINAL_COHORT`)

### 1. Scientific Motivation & Hypothesis
- **Motivation:** Milestone 5D showed that single-layer Layer 6 multi-latent S1-pocket steering fails to separate aligned `D189` vs. `S/G/M/A189` from its full-subspace orthogonal control (`0/8` pass, `all p_orth >= 0.106`), whereas Path B Stage 1 probing showed S1-pocket linear separability peaks earlier at Layer 4 (`0.807` vs. `0.769`).
- **Hypothesis:** Mapping upstream Layer 4 drivers of the Layer 6 S1-pocket cluster (`z[4021]`, `z[13078]`, `z[21821]`, `z[17315]`) via balanced teacher-forced attribution and applying simultaneous, geometrically aligned `L4 + L6` decaying interventions (`decay_tau = 8`) will overcome the single-layer `L6` bottleneck.

### 2. Experimental Methodology, Models & Guardrails
- **Hardware & Environment:** `coltrane.egr.duke.edu`, GPU 5 (`NVIDIA L40S`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `CUDA_VISIBLE_DEVICES=5`), `/home/svs25/.conda/envs/sae/bin/python` (`torch 2.5.1+cu124`).
- **Dual-Layer Hook Harness:** Extended `analysis/steering/additive_hook.py` with `ProGen3MultiLayerSteeringHooks` for simultaneous `hidden_index = 4` (`model.model.layers[3]`) and `hidden_index = 6` (`model.model.layers[5]`) hooks under strict `B = 1` KV-cache execution.
- **Scientific Invariants:** Live hook boundary equivalence `0.0` at both `L4` and `L6`; simultaneous dual-layer zero-delta (`delta_z_L4 == 0, delta_z_L6 == 0`) verified **bit-exact** against unhooked `model.generate` (`max_abs_delta_z == 0.0`, `max_abs_delta_h == 0.0`); `reserved_cohort_opened = false` (`final_cohort.csv` untouched); all protected Layer 4 and Layer 6 artifacts SHA-256 unchanged pre- and post-run.

### 3. Actual Quantitative Results

#### Stage 1 — Balanced `L4 → L6` Causal Attribution (`12` `D189` vs. `12` `S/G/M/A189`, `40` L4 candidates, `41.6s`)
- Top `k = 4` sign-consistent upstream Layer 4 drivers of the Layer 6 S1-pocket cluster (`z[4021, 13078, 21821, 17315]`):
  1. **`L4 z[16476]`** (`S1A AUROC = 0.960`, antisym transfer `-0.0825`, `sign = -1`, `σ_active = 1.104`)
  2. **`L4 z[5251]`** (`D189 r = +0.382`, `q = 0.0022`, antisym transfer `-0.0824`, `sign = -1`, `σ_active = 1.789`)
  3. **`L4 z[12607]`** (`D189 r = +0.385`, `q = 0.0020`, antisym transfer `-0.0625`, `sign = -1`, `σ_active = 1.075`)
  4. **`L4 z[16557]`** (`S1A AUROC = 0.854`, `D189 r = +0.331`, `q = 0.023`, antisym transfer `+0.0495`, `sign = +1`, `σ_active = 1.187`)
- Median `σ_L4_ref = 1.1454`, `σ_L6_ref = 0.5461`; full-subspace QR orthogonal controls constructed independently at each layer (`v_orth_L4`, `v_orth_L6`).

#### Stage 2 — `2 × 2` Dual-Layer (`L4 + L6`) Synergy Sweep (`12` M3B S1A × `16` seeds = `192`/cond, `decay_tau = 8`, `20.5 min`)

| Condition (`n = 192` each) | `D189` Rate | `Chym189` (`S/G/M/A`) | `D189` `p_base` / `p_orth` | `Chym189` `p_base` / `p_orth` | `GDSGG[PA]` | `ΔNLL_suffix` | Deg. | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Baseline `(0, 0)`** | `60.4%` (`116`) | `9.9%` (`19`) | `1.000` / — | `1.000` / — | `80.2%` | `0.000` | `0.5%` | — |
| `L6-only +6σ` (Target / Orth) | `54.2%` / `58.9%` | `14.1%` / `16.7%` | `0.256` / `0.410` | `0.271` / `0.572` | `77.1%` | `+0.151` | `0.5%` | FAIL |
| `L4-only +6σ` (Target / Orth) | `41.7%` / `57.3%` | `23.4%` / `17.7%` | `3.41e-4` / `3.03e-3` | `5.43e-4` / `0.207` | `57.3%` | `+0.333` | `0.5%` | **PASS** |
| **`L4 + L6 (+4σ, +4σ)` (Target / Orth)** | **`37.0%`** / `60.4%` | **`25.0%`** / `16.7%` | **`6.44e-6` / `6.44e-6`** | **`1.39e-4`** / `0.059` | **`68.8%`** | **`+0.255`** | **`0.5%`** | **PASS** |
| `L4 + L6 (+5σ, +5σ)` (Target / Orth) | `35.9%` / `56.2%` | `24.5%` / `18.2%` | `2.36e-6` / `9.51e-5` | `2.21e-4` / `0.171` | `62.5%` | `+0.447` | `0.5%` | FAIL (`ΔNLL>0.40`) |
| `L4 + L6 (-4σ, -4σ)` (Target / Orth) | `60.4%` / `60.9%` | `11.5%` / `15.1%` | `1.000` / `1.000` | `0.741` / `0.367` | `73.4%` | `+0.135` | `0.5%` | FAIL |

- **Backbone Stratification at `L4 + L6 (+4σ, +4σ)`:** Shifts occur consistently on **both** WT `D189` backbones (`D189: 63.9% → 41.0%`, `Chym189: 9.7% → 23.6%`) and WT non-`D189` backbones (`D189: 50.0% → 25.0%`, `Chym189: 10.4% → 29.2%`).
- **Explicit Synergy Audit:** `L4 + L6 (+4σ, +4σ)` significantly outperforms `L6-only +6σ` on **both** `D189` (`37.0% vs. 54.2%`, `p = 0.00102`) and `Chym189` (`25.0% vs. 14.1%`, `p = 0.00973`), and improves fluency (`+0.255 vs. +0.333`), downstream `GDSGG[PA]` retention (`68.8% vs. 57.3%`), and point-estimate `D189` shift (`37.0% vs. 41.7%`, `p = 0.403`) over `L4-only +6σ`.

### 4. Limitations & Nuances
- **Inverted Autoregressive Polarity & One-Sided Shift:** Positive `(+4σ, +4σ)` selectively suppresses `D189` and elevates `Chym189` (`S/G/M/A189`), whereas negative `(-3σ..-5σ)` does not significantly boost `D189` above baseline (`64.6%` at `(-3,-3)` vs. `60.4%`, `p_orth = 0.750`). Also, `Chym189` at `(+4σ, +4σ)` clears `p_base = 1.39e-4` strongly while `p_orth = 0.059` is borderline (the strict gate pass is driven by `D189`, `p_base = p_orth = 6.44e-6`).
- `L4-only +6σ` also clears the gate on `D189` (`p_orth = 3.03e-3`), showing that Layer 4 carries substantial causal leverage on its own, while adding Layer 6 at `(+4σ, +4σ)` yields a cleaner Pareto operating point (`+11.5 pp` higher `GDSGG[PA]`, `-0.078` lower `ΔNLL_suffix`, stronger `D189` shift).

### 5. Artifacts, Verification & Next Gate
- **Code:** `analysis/steering/additive_hook.py` (`ProGen3MultiLayerSteeringHooks`), `experiments/phase2b_l4_l6_circuit/run_phase2b_l4_l6_circuit.py`, `analysis/visualization/phase2b_l4_l6_figures.py`, `tests/test_phase2b_l4_l6_circuit.py`.
- **Canonical Summaries (`results/summaries/phase2b_l4_l6_circuit/`):** `l4_to_l6_attribution.csv`, `l4_l6_synergy_sweep.csv`, `l4_l6_scorecard.json`, `README.md`.
- **300-DPI PNG Figure (`figures/phase2b_l4_l6_circuit/`, visually inspected, registered in `figures/figure_manifest.csv` -> `129` total):** `01_l4_l6_circuit_and_synergy.png`.
- **Next Gate:** `L4 + L6 (+4σ, +4σ)` (`decay_tau = 8`) is **ELIGIBLE** for the upcoming reserved `final_cohort.csv` confirmation pass alongside `Gly193 z[22583]` and `Val213 z[6413]`.


---

## Phase 2B-AF3 — Structural Geometry Verification of `L4 + L6 (+4σ, +4σ)` `D189`-Switched S1 Pockets (`52` Folds, `COMPLETE`)

### 1. Scientific Motivation & Experimental Protocol
- **Motivation:** Before unsealing `final_cohort.csv`, verify via local AlphaFold 3 whether Phase 2B's gate-passing **`L4 + L6 (+4σ, +4σ)`** (`decay_tau = 8`) `D189 → S/G/M/A189` specificity-switched designs fold with an intact catalytic triad (`His57–Asp102–Ser195`), oxyanion hole (`Gly193 N – Ser195 N`), and `Cys191–Cys220` disulfide without global scaffold collapse.
- **52-Fold Design:** `4` canonical Milestone 5/5B backbones (`P00760`, `P00766`, `O19045`, `P25155`) × `3` conditions (`Baseline (0,0)`, `L4 + L6 (+4σ, +4σ)`, `Orth L4 + Orth L6 (+4σ, +4σ)`) × `4` matched seed indices (selected prioritizing `Chym189`-switched `L4 + L6` seeds while keeping exact matched-seed pairing across all 3 conditions: `13/16` `L4 + L6` folds are `Chym189`-switched) + `4` reused canonical WT AF3 `.cif` references.
- **Local AF3 Settings (GPU 5, `4,254.6s`):** `--nouse_mmseqs_gpu` (64-thread CPU MMseqs2 MSA search), `templates = []`, `--batch_size=48`, `--num_diffusion_samples=1`, `modelSeeds = [1]`, cached JAX kernels. Raw `.cif`/JSON outputs stored strictly in gitignored `results/20261226/phase2b_l4_l6_af3/`; `reserved_cohort_opened = false` (`final_cohort.csv` untouched).

### 2. Actual Quantitative Results (`n = 52` Folds; `n = 16` Paired `backbone × seed` Comparisons)

| Metric (Median [IQR]) | `WT Ref` (`n = 4`) | `Baseline (0,0)` (`n = 16`) | `L4 + L6 (+4,+4)` (`n = 16`) | `Orth L4+L6 (+4,+4)` (`n = 16`) | `L4+L6` vs. `Base` / `Orth` (`perm p`) | `Chym189`-Switched Subset (`n = 13`) |
|---|---:|---:|---:|---:|---:|---:|
| **Global `pTM`** | `0.755` | `0.725` | `0.715` | `0.750` | `0.427` / `0.098` | **`0.820`** |
| **Local `40-AA` `pLDDT`** | `82.53` | `76.64` | `76.15` | `74.60` | `0.289` / `0.111` | **`76.96`** |
| **Scaffold Cα RMSD (`Å`)** | `0.00` | `9.97` | `10.55` | `5.91` | `0.668` / `0.149` | `2.84` |
| **Local `40-AA` Cα RMSD (`Å`)** | `0.00` | `2.73` | `3.12` | `2.68` | `0.295` / `0.282` | `3.73` |
| **`GDSGG[PA]` (`193–198`) RMSD (`Å`)** | `0.00` | `0.074` | `0.130` | `0.075` | `0.419` / `0.031` | **`0.116`** |
| **Oxyanion `193 N – 195 N` (`Å`)** | `4.25` | `4.26` | `4.41` | `4.24` | `0.128` / `0.084` | **`4.41`** |
| **`His57 Nε2 – Ser195 Oγ` (`Å`)** | `3.19` | `3.24` (`15/16`) | `3.09` (`12/16`) | `3.12` (`16/16`) | `0.207` / `0.25+` | **`3.08`** (`10/13`) |
| **`Asp102 Oδ – His57 Nδ1` (`Å`)** | `2.68` | `2.63` | `2.60` | `2.63` | `0.703` / `0.45+` | **`2.59`** |
| **S1 Width `189 Cα – 216 Cα` (`Å`)** | `8.99` | `8.91` | `9.71` | `9.14` | `0.204` / `0.216` | `10.34` |
| **`Cys191–Cys220` Disulfide Intact** | `4/4` (`1.96 Å`) | `8/16` (`1.95 Å`) | `3/16` (`1.87 Å`) | `7/16` (`1.98 Å`) | — | `2/13` (`1.84 Å`) |

- **Standout Cleanly Switched `D189 → S189 / G189` Designs on Bovine Trypsin (`P00760`):**
  - `p00760_l4_l6_pos4_s2` (`D189 → S189`): `pTM = 0.82`, `Ser195` intact, `GDSGG[PA]` RMSD `0.089 Å`, oxyanion `4.23 Å`, `His57–Ser195` `3.09 Å`, `Asp102–His57` `2.62 Å`, S1 width `9.27 Å`, `Cys191–Cys220` intact (`1.81 Å`).
  - `p00760_l4_l6_pos4_s11` (`D189 → G189`): `pTM = 0.84`, local `pLDDT = 77.0`, `Ser195` intact, `GDSGG[PA]` RMSD `0.046 Å`, oxyanion `4.24 Å`, `His57–Ser195` `3.09 Å`, `Asp102–His57` `2.63 Å`, S1 width `9.98 Å`, `Cys191–Cys220` intact (`1.87 Å`).
  - All `4/4` `P00766` switched seeds (`S189 → A/G189`) achieve `pTM = 0.91–0.93`, scaffold RMSD `0.33–1.27 Å`, local `pLDDT = 78.4–85.9`, `GDSGG[PA]` RMSD `0.038–0.116 Å`, oxyanion `4.33–4.59 Å`, and `His57–Ser195` `2.92–2.99 Å`.

### 3. Honest Limitations & Trade-Offs
- **Disulfide retention (`Cys191–Cys220`)** drops to `3/16` (`18.8%`; `2/13` switched) under `L4 + L6 (+4σ, +4σ)` vs. `8/16` (`50.0%`) Baseline and `7/16` (`43.8%`) Orth because `Cys220` lies near the distal end of the `40-AA` steered window.
- **`3/13` switched seeds mutate `Ser195` (`A/Q/E`)**, dropping local `40-AA` `pLDDT` to `37–40` and driving a modest overall `GDSGG[PA]` RMSD difference vs. Orth (`0.130 vs. 0.075 Å`, `perm p = 0.031`), whereas the `10/13` `Ser195`-intact switched folds preserve canonical sub-`0.15 Å` catalytic geometry.

### 4. Artifacts & Verification
- **Code:** `experiments/phase2b_l4_l6_af3/run_phase2b_l4_l6_af3.py`, `analysis/visualization/phase2b_l4_l6_af3_figures.py`, `tests/test_phase2b_l4_l6_af3.py`.
- **Canonical Summaries (`results/summaries/phase2b_l4_l6_af3/`):** `phase2b_af3_sequences.csv`, `phase2b_af3_structural_metrics.csv`, `phase2b_af3_scorecard.json`, `README.md`.
- **300-DPI PNG Figure (`figures/phase2b_l4_l6_af3/`, visually inspected, registered in `figures/figure_manifest.csv` -> `130` total):** `01_l4_l6_s1_pocket_af3_validation.png`.
