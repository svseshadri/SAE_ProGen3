# Sparse Autoencoders for Mechanistic Interpretability of ProGen-3

## Overview

We investigate sparse autoencoder (SAE) representations of frozen autoregressive protein-language-model activations (**ProGen-3 112M**, Layer 6, `384-D → 32,768-D`, `TopK = 32`), spanning predictive behavioral fidelity, dictionary formation, cross-seed mechanistic correspondence, equalized observational interpretability benchmarks, multi-layer probing, in-distribution protease SAE discovery, one-shot independent behavioral confirmation (`Gate W`), prospective `0%`-overlap biological confirmation (`Gate AA`), and an interactive **ProGen-3 Feature Atlas** web application ([`dashboard/`](dashboard/)).

Strict absolute benign production thresholds (`Gate Q`) remain unmet, and Milestone 4 additive causal interventions (`Gate F`) achieved **`PARTIAL`** (passing exact zero-delta invariants and localized teacher-forced causal specificity, while failing single-layer `±4σ` autoregressive prefix-completion motif rewriting).

---

## Key Results at a Glance

Lead replicated reference: **`m2a_s1a10_fullseq_auxk`** (Layer 6, `32,768-D`, `TopK = 32`, AuxK `k_aux = 512`, `α = 1/32`, `90%` benign CLM / `10%` S1A full-sequence `[0..L+3]` tokens, `268,435,456` tokens, `3` independent seeds `42, 137, 256`; primary atlas checkpoint `seed 137`).

| Scientific Dimension | Headline Finding | Status / Gate |
|---|---|---|
| **One-Shot Reserved Behavioral Fidelity** (`368` clusters / `726` seqs) | **`5.954% ± 0.187 pp`** CW Rel. ΔNLL vs. Frozen Trial 140 `6.293%` (`-0.339 pp`; `3/3` non-inferiority, `2/3` strict CI superiority); special-token drift `≤ 0.0081 pp`; `99.99–100.00%` utilization | **`Gate W` PASS** (`Gate Q` `<5%` BLOCKED) |
| **In-Distribution S1A Protease Fidelity** (`s1a70_test`, `[0..L+3]`) | **`-0.316% ± 0.016 pp`** Rel. ΔNLL, **`KL = 0.0288 ± 0.0001`** (`13.25×` drop from OOD Trial 140's `0.3816`), **`100.00%`** held-out utilization (`0.00%` dead) | **COMPLETE** |
| **Prospective 1-AA Catalytic Localization** (`0%` 70%-ID overlap Swiss-Prot, frozen latents) | Single latents achieve **`0.989 ± 0.015`** (His57, `99.3%` exact peak AA) and **`0.816 ± 0.012`** (Ser195) CW-AUPRC — crushing Trial 140 (`0.618 / 0.306`) and 5-seed Random (`0.563 / 0.387`) | **`Gate AA` PASS** |
| **Prospective S1-Pocket Specificity** (`0%` overlap EC panel, frozen `k = 8` circuit) | **`0.741 ± 0.058`** CW-AUROC on Trypsin vs. Chymotrypsin (`seed 137 = 0.756`, `seed 256 = 0.788`) and **`0.739 ± 0.023`** on Basic vs. Hydrophobic S1 (`3/3` seeds beat Trial 140 `0.580 / 0.549`) | **`Gate AA` PASS** |
| **Multi-Scale Feature Atlas** (Stages 1, 1B & 2; `32,768` latents) | **`9,175 / 32,768` (`28.0%`)** verified features; `126/172` non-clade concepts recovered (vs. `100/172` Random 32K, `0.000000` shuffled-null FDR); `251/431` Gemini Neon held-out verified (`r = 0.4955` vs. `-0.0033` shuffled null, `MWU p = 1.54e-18`); `447` Tier-1 steering candidates | **COMPLETE** |
| **Localized Additive Causal Interventions** (`h_steered = h + W_dec Δz`, `16` targets + `±8σ..±16σ` frontier) | **C1 PASS** (`0.0` TF & strict `B = 1` KV-cache zero-delta); **C2 PASS** (`14/16` targets beat random & orthogonal `95% CI > 0` at `KL_off ≤ 0.10`, `12/16` with `S8 & BG KL < S1A KL`; `Gly193 z[22583]` knockout `+0.637` Δlogit at `KL_off = 3.9e-5`); **C3 PARTIAL** (`Gly193 -8σ/-12σ` passes strict directional `GDSGG[PA]` suppression `84.4% → 38.0% / 0.0%` vs. orth `57.8% / 9.4%` with bipolar `+8..+16σ` protection and `3.6×` BG selectivity, but suffix `ΔNLL > 0.25`, `Cys191–220` & `D189` rewriting fail, and `64/24 AA` prefixes lose fold prior) | **`Gate F` PARTIAL** |
| **Milestone 5: AlphaFold 3 Structural Validation** (`Gly193 z[22583]`, `n = 84` structures) | `Target -8σ` selectively blows up oxyanion-hole `193 N – 195 N` distance (**`6.10 Å`** vs. `4.23 Å` `Orth -8σ` [`perm p = 0.0014`], `4.22 Å` `α = 0` [`p = 0.0003`], `4.25 Å` `Target +8σ` [`p = 0.0016`]) and drops local `35-AA` `pLDDT` (**`45.4`** vs. `71.9` `Orth -8σ` [`p = 0.0008`]) while preserving global S1A scaffold fold (`all scaffold RMSD p >= 0.14`) | **COMPLETE** |
| **Milestone 5B: Gated Second-Module Replication** (`Val213 z[6413]`, `SWG216`, `n = 84` AF3 folds) | Stage 1 **PASS** with inverted bipolar `SWG` control (`Target −8σ` `75.5%` vs `43.2%` orth [`p = 1.52e-10`], `ΔNLL_suffix = +0.006`; `Target +12σ` `39.6%` vs `62.0%` orth [`p = 1.68e-5`]); Stage 2 (`±8σ`) shows modest sub-Ångström `SWG216` strand stabilization (`0.120 vs 0.187 Å`, `p = 0.0288`) with preserved β-barrel & `Cys191–Cys220` disulfide (`1.94–1.95 Å`) | **COMPLETE** |
| **Milestone 5C: Gated Third-Module Frontier** (`PGVYTK z[24707]`, C-term α-helix) | Stage 1 **GATE FAILED** (`+12σ` `57.8%` vs `68.8%` orth, `p_orth = 0.0341 > 0.01`; `−8σ/−12σ` protective vs orth only, not above baseline); Stage 2 AF3 **`NOT RUN`** per preregistered gate | **COMPLETE (Gated)** |
| **Milestone 5D: S1-Pocket 4-Latent Decay Diagnostic** (`4021+13078+21821+17315`) | Exponential decay (`τ = 8`) improves fluency (`ΔNLL_suffix -0.104` vs `-0.013` constant) & `GDSGG[PA]` (`80.7%`), but aligned `D189`/`Chym189` tracks full-subspace orthogonal (`all p_orth >= 0.106`; `0/8` pass) — closes single-layer L6 S1-pocket testing | **COMPLETE (Null)** |
| **Phase 2A: Layer 4 Matched TopKSAE** (`seed 137`, `32K-D`, `TopK=32`, `AuxK`) | Matched `hidden_index = 4` SAE (`268.4M` tokens, strict `B = 1`) achieves **`100.0%`** train / **`99.96%`** `val_512` util (`0.043%` dead), **`S1A R² = 0.968`** (`CE rec = 100.3%`, `KL = 0.0277`), **`Benign R² = 0.988`** (`CE rec = 97.1%`, `KL = 0.1320`), and surfaces `25` S1A (`AUROC ≥ 0.90`) + `412` Tryp/Chym (`q < 0.05`) Layer 4 candidates | **COMPLETE** |
| **Phase 2B: Dual-Layer `L4 + L6` Circuit Synergy** (`L4 z[16476,5251,12607,16557]` + `L6` S1-pocket) | **`L4 + L6 (+4σ, +4σ)`** (`decay_tau = 8`, strict `B = 1`) breaks the single-layer `L6` bottleneck: **`D189 60.4% → 37.0%`** vs. `Orth (+4,+4) 60.4%` (**`p = 6.44e-6`**), **`Chym189 9.9% → 25.0%`**, `ΔNLL_suffix = +0.255`, `GDSGG[PA] = 68.8%`, significantly outperforming `L6-only +6σ` (`p = 0.0010` / `0.0097`) | **PASS (Eligible for `final_cohort.csv`)** |
| **Phase 2B-AF3: `L4 + L6` S1-Pocket Structural Verification** (`52` AF3 folds) | No global scaffold collapse (`pTM` med `0.715` vs `0.725` base [`p = 0.427`]); `10/13` `Chym189`-switched folds keep intact `Ser195`, oxyanion (`4.41 Å`), triad (`3.08 / 2.59 Å`), and `GDSGG[PA]` (`0.116 Å`); trade-off: `Cys191–Cys220` disulfide drops to `18.8%` vs `50.0%` base | **COMPLETE** |

![S1A and S8 biochemical landmark map](figures/protease_feature_atlas/02_s1a_and_s8_biochemical_landmark_map.png)

![Stage 2 Gemini Neon held-out verification and steering menu](figures/protease_feature_atlas/04_stage2_llm_heldout_verification_and_steering_menu.png)

---

## Interactive Dashboard — ProGen-3 Feature Atlas

The [`dashboard/`](dashboard/) application is a locally hosted Next.js 16 + React 19 read-only scientific interface for exploring all `32,768` features, interactive 3D protein structures with per-feature SAE activation overlays, sequence activation heatmaps, fidelity diagnostics, biological validation benchmarks, and a 3-level scientific glossary.

### Highlights
- **3D Protein & Feature Activation Explorer (`/proteins/[accession]`, `/features/[id]`):** Zero-disk `/api/structures/[accession]` server proxy dynamically resolves live AlphaFold DB models (with RCSB PDB fallback and bounded 50-entry in-memory LRU caching) and colors active residues (`z = 0` neutral gray → `#635BFF`–`#F59E0B` peak sticks) with instant latent switching and click-to-load exemplar structures.
- **32,768-Feature Interactive Atlas (`/atlas`):** 60-fps `256×128` HTML5 Canvas dictionary map with 12 color modes, virtualized table, 4 one-click presets (`Gemini Neon Verified`, `Milestone 4 Steering Candidates`, `S1A Landmarks`, `Cross-Seed Universal`), and filtered CSV export.
- **Comparison, Fidelity, Validation & Provenance (`/compare`, `/fidelity`, `/validation`, `/methods`):** Side-by-side 2–4 feature comparisons, cohort-separated fidelity & validation ECharts (with 3× PNG and CSV export), 33-term 3-level glossary, and full SHA-256 provenance manifest (`reserved_cohort_opened: false`).

### How to Activate the Dashboard

#### On the Compute Host (`coltrane`) + View in Your Local Computer Browser
1. **Start the dashboard server on `coltrane`** (bound strictly to `127.0.0.1:3000`):
   ```bash
   cd /home/svs25/SAE/dashboard
   npm install                 # first time only
   npm run data:prepare        # builds compact git-ignored JSON indexes in dashboard/.generated/
   npm run build               # first time or after code updates
   npm run start               # serves http://127.0.0.1:3000
   ```
2. **Forward port `3000` from a terminal on your own computer:**
   ```bash
   ssh -N -L 3000:127.0.0.1:3000 svs25@coltrane.egr.duke.edu
   ```
3. **Open in your browser:**
   - `http://localhost:3000` — Overview & hero 3D protease (`Q5U405`)
   - `http://localhost:3000/atlas` — Interactive 32,768-feature Atlas
   - `http://localhost:3000/features/14459` — Catalytic `Ser195` (`z[14459]`) 3D & exemplar view
   - `http://localhost:3000/proteins/Q5U405` — Evaluated S1A protease 3D & multi-latent heatmap
   - `http://localhost:3000/compare?ids=14459,23839,4021` — Catalytic triad / S1-pocket comparison

#### Running Directly on a Local Machine (Fresh Clone)
```bash
cd dashboard
npm install
python3 scripts/prepare_data.py
npm run build && npm run start
```
*(Note: Tracked `results/summaries/` power the full 32K Atlas, Fidelity, Validation, Compare, and Methods pages on any machine; per-residue Stage 2 exemplar heatmaps additionally read local Git-ignored caches under `results/20261224/` on `coltrane`. See [`dashboard/README.md`](dashboard/README.md) for full details and troubleshooting.)*

---

## Detailed Scientific Findings

### 1. Reproducible benign behavioral fidelity — and tail concentration

Across three tested initialization seeds (`42`, `43`, `44`) trained through `268,435,456` benign CLM activation tokens at fixed data-order seed `42` on the internal 256-protein benign validation cohort, Trial 140 reaches **5.618% mean relative NLL degradation** (sample SD `0.055 pp`) versus **6.612%** (SD `0.037 pp`) for Trial 40. Degradation is strongly right-skewed: Trial 140's mean is more than `2.2×` its median (`2.37–2.57%`), **`18.8–19.1%`** of proteins improve, and the **top 10% of proteins (`26/256`) account for `51.6–53.2%`** of all positive degradation (driven by ~`10×` larger absolute `delta_nll` on lower-native-NLL proteins). Per-protein error profiles are highly reproducible across seeds (`r = 0.974–0.987`, `ICC = 0.978–0.985`), yet all six replicated benign sparse models remain outside production behavioral targets (`<5%` NLL, `<=0.05` KL, `>=85%` Top-1).

![Reproducible behavioral convergence](figures/behavioral_fidelity/01_reproducible_behavioral_convergence.png)

### 2. Nonmonotonic dictionary recovery diverges from effective diversity

All six sparse benign trajectories show an early decline in measured dictionary utilization through `67M` tokens followed by strong recovery through `268M` tokens (`+17.5–19.5 pp` in Trial 140; `+5.1–6.4 pp` in Trial 40). Despite rising raw slot utilization, **inverse-Simpson effective dictionary size declines `-12.9% to -18.2%`** across all six trajectories (settling near `~1,238` effective mass features in 32K Trial 140 and `~1,190` in 16K Trial 40) while top-1% activation-mass concentration rises to `35.5–36.0%` and `30.3–30.7%`.

![Dictionary utilization vs effective diversity](figures/dictionary_quality/03_dictionary_utilization_vs_effective_diversity.png)

### 3. Fidelity–dictionary trade-off and cross-seed coverage limits

Trial 140 consistently preserves predictions better (`5.618%` vs `6.612%` NLL degradation; KL `0.1335` vs `0.1405`), whereas Trial 40 achieves higher final training-corpus utilization (`99.13%` vs `91.44%`). Cross-seed geometric alignment strongly predicts held-out activation correlation among assessable features (`r ≈ 0.91` for `cos >= 0.9` vs `~0.002` prevalence controls), **but `70.8–87.2%` of dictionary slots are unassessable** (`<10` firings) on the bounded 32-protein internal assessment panel.

![Fidelity and dictionary-quality trade-off](figures/dictionary_quality/02_fidelity_dictionary_tradeoff.png)

### 4. Standalone non-biological behavior-preservation evidence

In isolated synthetic non-biological benchmarks (zero ProGen-3 or protein data), high Euclidean explained variance (`~95.8%`) coexists with severe predictive KL loss (`0.719` nats), and gradient-balanced `MSE + 0.05·KL` reproduces a **`28.8%` mean KL reduction across `8/8` independent datasets** (`24/24` seeds, `p = 0.00027`). However, on an independent public benchmark (`sklearn load_digits`), unconstrained dev fallback selected an imbalanced `λ = 1.0` (`8.1×` KL-to-MSE gradient ratio) and **failed to generalize** (`2/5` splits, `p = 0.994`), demonstrating that explicit gradient-ratio bounds are required before evaluating behavior-aware objectives on ProGen-3.

### 5. Out-of-distribution Trial 140 incremental interpretability (Stages 1–3)

In equalized 5-fold cluster-stratified benchmarks on curation-matched (`6,170` seqs, `3,003` clusters) and convergent-triad S8 subtilisin hard-negative (`5,021` seqs, `2,357` clusters) cohorts comparing frozen benign-trained Trial 140 against 5-seed Random 32K TopK-32, corpus-matched benign PCA-384, and Native ProGen-3 (384):
- **OOD strengths:** Trial 140 outperformed baselines on threshold-free (`z > 0`) sparse specificity at `<1%` background FPR (`+0.307` CW-F1 over Random 32K on `curation_matched`) and functional dimensionality (`~1.5×` Random 32K).
- **OOD limitations:** Untrained 5-seed Random 32K TopK-32 **outperformed** OOD Trial 140 on exact 1-AA UniProtKB `ACT_SITE` catalytic localization (`0.759` vs `0.688` CW-AUPRC on His; `0.560` vs `0.428` on Ser), and single-direction within-S1A S1-pocket specificity (Trypsin vs. Chymotrypsin) was weak across all Layer 6 representations (`0.49–0.70` CW-AUROC).

### 6. Path B: Multi-layer probing, in-distribution Layer 6 retraining, confirmation & Feature Atlas

- **11-layer ProGen-3 scan (Stage 1):** Scanning all layers `L0–L10` showed within-S1A S1-pocket linear-probe specificity peaks at **mid-layers `L4–L6`** (`L4 = 0.807`, `L6 = 0.769` Trypsin vs. Chymotrypsin; `L6 = 0.794` Basic vs. Hydrophobic S1) rather than deeper layers (`L8–L10`), while exact 1-AA catalytic His/Ser probes saturate at `0.993` CW-AUPRC at `L6` (far above single native neurons at `0.373` / `0.167`).
- **In-distribution mixed-corpus SAE training & Stage 3 benchmark (Stages 2–3):** Training `id_mixed_s1a70_l6_32k_k32` (`[2:-2]` residues only) eliminated S1A degradation (`KL 0.3816 → 0.0233`) and unlocked single-latent 1-AA catalytic detectors (`0.9536` His, `0.8716` Ser) and an 8-latent S1-pocket wall circuit (`0.8214` CW-AUROC), but regressed benign fidelity (`+11.63%` ΔNLL) and failed full-sequence `[0..L+3]` patching (`+33.66%` ΔNLL).
- **Production full-sequence AuxK retraining & 3-seed replication (Milestones 2A–2B — `COMPLETE`):** Mixing **`10%` S1A + `90%` Trial 140 benign CLM** over full `[0..L+3]` tokens with AuxK (`m2a_s1a10_fullseq_auxk`, `seeds 42, 137, 256`) fixed both blockers: benign ΔNLL dropped to **`5.439% ± 0.139 pp`** (`≤0.005 pp` special-token drift), S1A KL dropped **`13.25×`** (`0.0288`), held-out utilization reached **`100.00%`**, single-latent His/Ser localization sharpened to **`0.9723 / 0.9715` CW-AUPRC** (`98–99%` cross-seed peak-AA agreement, `cos = 0.86–0.88`), and `k = 8` Tryp/Chym reached **`0.8006 ± 0.0059` CW-AUROC**.
- **Independent Behavioral (`Gate W`) & Prospective Biological Confirmation (Milestones 3A–3B — `COMPLETE`):** Confirmed **`5.954% ± 0.187 pp`** CW Rel. ΔNLL on the untouched 368-protein reserved cohort (vs. Trial 140 `6.293%`) and confirmed frozen-latent catalytic localization (**`0.989` His / `0.816` Ser**), `<1%` BG specificity (**`0.930` vs. BG / `0.939` vs. S8**), and frozen `k = 8` Tryp/Chym circuits (**`0.741`**) on `0%`-overlap prospective Swiss-Prot/UniProtKB cohorts.
- **Pre-Milestone 4 Feature Atlas & Mechanistic Package (COMPLETE):** Multi-scale statistical ontology (`178` concepts, 4-quantile calibration, `0.000000` shuffled-null FDR) + contrastive Gemini Neon auto-interpretation (`431` latents, `\$25.51` spend, blinded M3B simulation `r = 0.4955` vs. `-0.0033` shuffled null, `MWU p = 1.54e-18`) verified **`9,175 / 32,768` (`28.0%`)** dictionary features, followed by circuit deep-dive (`10/16` verified, `r = 0.7234`), `1S0Q`/`4CHA` 3D structural mapping, in-silico DMS + Hedstrom/Craik `D189S`/loop swap, causal-LM impulse logit-lens, and a locked `16`-latent causal panel.
- **Milestone 4 (`Gate F` — `PARTIAL`):** Canonical additive interventions (`h_steered = h + W_dec Δz`) passed exact zero-delta invariants (`0.0` TF & bit-identical KV-cache AR) and localized teacher-forced causal specificity (`72` passing rows / `14` targets at `KL_off ≤ 0.10`; `39` rows / `12` targets with `S8 & BG KL < S1A KL`; lead `Gly193 z[22583]` knockout `+0.637` Δlogit at `KL_off = 3.9e-5`, `152×` BG selectivity; bidirectional `Tryp/Chym z[17315]` `+0.312` knockout / `+0.549` at `+6σ`), while single-layer `±4σ` autoregressive prefix-completion steering failed preregistered Criterion 3 (`0/40` hits at `p < 0.01` vs. base & orth; fluency intact `|ΔFlu| ≤ 0.022`, strongest sub-threshold shift `Gly193 -4σ` `GDSGG[PA] 84.4% → 74.0%`, `p = 0.0166` vs. base, `p = 0.111` vs. orth).

![Milestone 4 Gate F teacher-forced dose-response and matched-KL specificity](figures/milestone4_gate_f/01_gate_f_dose_response_and_matched_kl_specificity.png)

![Milestone 3B prospective bio confirmation](figures/independent_confirmation/02_prospective_bio_confirmation_frozen_latents.png)

---

## Current Reference Models

Original seed `42` checkpoint identities remain the locked benign representatives; the lowest-NLL seed is never substituted. The 3-seed **`m2a_s1a10_fullseq_auxk`** suite (`seeds 42, 137, 256`) is the `Gate W`-confirmed full-sequence `[0..L+3]` protease-capable Layer 6 reference (the strict `<5%` benign ΔNLL / `<=0.05` KL / `>=85%` Top-1 production gate remains unmet).

| Reference Role | Model / Trial | Width | Realized L0 | Benign Rel. ΔNLL (`[0..L+3]`) | Benign KL (`[0..L+3]`) | S1A Rel. ΔNLL (`[0..L+3]`) | S1A KL (`[0..L+3]`) | Held-Out / Val Util. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen sparse benign reference (3-seed) | Trial 140 (seed 42) | 32,768 | 31.93 | 5.630% | 0.1335 | 16.070% | 0.3816 | 92.91% / 90.86% |
| Frozen sparse balanced reference (3-seed) | Trial 40 (seed 42) | 16,384 | 31.94 | 6.612% | 0.1405 | — | — | 99.11% |
| Frozen dense diagnostic (1-seed) | Trial 150 (seed 42) | 32,768 | 63.83 | 4.527% | 0.1058 | — | — | 95.06% |
| Exploratory ID protease SAE (`[2:-2]`, 1-seed) | `id_mixed_s1a70_l6_32k_k32` | 32,768 | 32.00 | 33.66%* (`11.63%` `[2:-2]`) | 0.477* (`0.1892`) | **-0.376%** (`[2:-2]`) | **0.0233** (`[2:-2]`) | 85.47% / 67.53% |
| **Replicated full-seq ID+benign reference (3-seed)** | **`m2a_s1a10_fullseq_auxk`** | **32,768** | **31.94** | **`5.439% ± 0.139 pp`** | **`0.1329 ± 0.0025`** | **`-0.316% ± 0.016 pp`** | **`0.0288 ± 0.0001`** | **`100.00%` / `99.96%`** |

*\*`id_mixed_s1a70_l6_32k_k32` was trained on `[2:-2]` residues only; full-sequence `[0..L+3]` patching degrades benign ΔNLL to `33.66%` (`KL = 0.477`), whereas `m2a_s1a10_fullseq_auxk` is natively full-sequence safe (`|full − residue| ≤ 0.005 pp`).*

Exact paths, SHA-256 hashes, and manifests are recorded in [`replicated_reference_manifest.json`](results/summaries/independent_replication/replicated_reference_manifest.json), [`final_seed_metrics.csv`](results/summaries/independent_replication/final_seed_metrics.csv), [`experiment_manifest_stage2.json`](results/summaries/path_b_id_protease_sae/experiment_manifest_stage2.json), and [`experiment_manifest_m2b.json`](results/summaries/path_b_production_retraining/experiment_manifest_m2b.json).

---

## Repository Navigation

- [`dashboard/`](dashboard/): Interactive **ProGen-3 Feature Atlas** web application (Next.js App Router, 3Dmol.js zero-disk structure proxy, 32K HTML5 Canvas map, ECharts, 16 Vitest unit tests).
- [`analysis/`](analysis/): Reusable analytical library organized by function (`fidelity/`, `dictionary/`, `interpretability/`, `statistics/`, `steering/`, `visualization/`).
- [`experiments/`](experiments/): Experiment orchestration pipelines organized by scientific purpose (`architecture_screening/`, `training_convergence/`, `behavioral_fidelity/`, `independent_replication/`, `biological_feature_discovery/`, `incremental_interpretability/`, `path_b_id_protease_sae/`, `pre_milestone4/`, `milestone4_gate_f/`, `standalone_benchmarks/`, `exploratory_notebooks/`).
- [`topk_sae/`](topk_sae/): Top-K, BatchTopK, and JumpReLU SAE models, in-distribution training utilities, indexed activation cache, and frozen sweep runners.
- [`scripts/`](scripts/): Standalone evaluation, reconstruction, and launch scripts.
- [`figures/`](figures/): `123` 300-DPI PNG-only research figures organized by topic, indexed in [`figures/figure_manifest.csv`](figures/figure_manifest.csv).
- [`results/summaries/`](results/summaries/): Compact canonical CSV/JSON summaries organized by scientific topic.
- [`tests/`](tests/): CPU regression and scientific-invariant test suite (`231` tests).
- [`project_reports/`](project_reports/): Immutable chronological research log.

---

## Reproducibility

From the repository root using the verified Python environment:

```bash
# Run full CPU regression & scientific-invariant suite (231 tests locally)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" \
    /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra

# Run dashboard typecheck, lint, and Vitest unit tests (16 tests)
cd dashboard && npm run typecheck && npm run lint && npm test

# Regenerate primary 300-DPI PNG figures from canonical summaries (CPU-only, no checkpoints required)
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.replication_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.qualification_gaps_figure
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.behavioral_fidelity_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.standalone_benchmark_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_stage1_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_stage2_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_stage3_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_milestone2a_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_milestone2b_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.independent_confirmation_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.protease_feature_atlas_figures
CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.stage1b_stage2_atlas_figures
```

Model checkpoints, activation memmaps, raw per-feature arrays, and SQLite sweep databases remain local and Git-ignored. See [`docs/reproducibility.md`](docs/reproducibility.md).

---

## Current Limitations

- **Strict production qualification (`Gate Q`) remains BLOCKED:** `0/6` replicated benign sparse references and `0/3` `m2a_s1a10_fullseq_auxk` seeds (`5.95%` reserved `Gate W` / `5.44%` internal benign ΔNLL, `KL = 0.139` / `0.133`, `Top-1 = 76.3%` / `77.1%`) satisfy the original strict absolute benign targets (`<5%` NLL, `<=0.05` KL, `>=85%` Top-1), although `m2a_s1a10_fullseq_auxk` passes one-shot `Gate W` non-inferiority (`3/3` seeds) and superiority (`2/3` strict CI) vs Trial 140 while eliminating S1A degradation (`-0.316%` ΔNLL, `KL = 0.0288`).
- **Prospective EC review-status caveat & loop-shifted pocket offsets:** `100%` of reviewed Swiss-Prot `EC 3.4.21.4/35/1/36` entries (`150–600` AA) fell within `>=70%` ID of `s1a70_{train,val,test}`, so the `0%`-overlap prospective EC confirmation (`G_eff = 190.5–197.0`) relies on explicitly segregated `IPR001314`-verified UniProtKB/TrEMBL entries; additionally, longer Swiss-Prot S1A enzymes (`396 AA` mean) shift `Val213`/`PGVY` peak offsets from `+14/+31` to `+15/+35` due to loop insertions.
- **Causal promotion (`Gate F`) is `PARTIAL`:** Localized teacher-forced specificity (`C2`) and zero-delta invariants (`C1`) pass, and `Gly193 z[22583]` achieves verified bipolar autoregressive + AlphaFold 3 structural oxyanion-hole control (`Milestone 5`), but single-layer `Tryp/Chym` S1-pocket (`D189 ↔ S189`) and `Cys191–220` autoregressive steering remain unachieved.

---

## Detailed Documentation

- [`dashboard/README.md`](dashboard/README.md) — ProGen-3 Feature Atlas setup, routes, zero-disk 3D proxy, and SSH access
- [`docs/research_status.md`](docs/research_status.md) — Scientific gate statuses and chronological report index
- [`docs/methodology.md`](docs/methodology.md) — Backbone, intervention, metric, and statistical definitions
- [`docs/results_index.md`](docs/results_index.md) — Topic-organized figure and canonical summary index (`118` PNGs)
- [`docs/reproducibility.md`](docs/reproducibility.md) — Environment, reproduction commands, and provenance limits
- [`docs/repository_layout.md`](docs/repository_layout.md) — Module map, file taxonomy, and compatibility exceptions

Sri Seshadri / Romero Lab
