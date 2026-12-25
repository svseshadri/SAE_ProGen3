# Project Update — December 24, 2026

## Milestone 2A — Controlled Layer 6 Production Retraining Screen (`5%` vs `10%` S1A, Full `[0..L+3]`, AuxK) (`COMPLETE`)

### 1. Scientific Motivation & Hypothesis

- **Motivation:** Path B Stages 2–3 (`PROJECT_UPDATE_122326.md`) demonstrated that Layer 6 in-distribution training (`id_mixed_s1a70_l6_32k_k32`, `35%` S1A, `[2:-2]` residue-only) eliminated S1A behavioral degradation (`-0.38%` ΔNLL, `KL = 0.0233`) and unlocked major mechanistic interpretability breakthroughs (`0.954`/`0.872` 1-AA catalytic His/Ser CW-AUPRC; `0.821` `k=8` Trypsin vs Chymotrypsin CW-AUROC), **but** left two production blockers: (1) benign behavioral fidelity regressed sharply (`+5.64% → +11.63%` ΔNLL, val utilization `67.5%`), and (2) full-sequence `[0..L+3]` patching exploded (`+33.66%` benign ΔNLL) because `[BOS, 1, 2, EOS]` tokens were excluded during training.
- **Hypothesis:** Training Layer 6 (`hidden_index = 6`), `32,768-D`, `TopK = 32` SAEs (`seed = 42`) natively on **full-sequence `[0..L+3]` CLM tokens** with a controlled **`5%` or `10%` S1A mixture** (paired with Trial 140's exact benign CLM training pool to eliminate epoch-dilution confounding) and **AuxK dead-latent revival** (`k_aux = 512`, `alpha_aux = 1/32`, implemented strictly outside SHA-256-frozen `ScreeningSAE`) will simultaneously:
  1. Eliminate `[BOS, 1, 2, EOS]` full-sequence fragility;
  2. Recover or improve upon Trial 140's benign behavioral fidelity (`+5.63%` ΔNLL) and push held-out utilization `≥90%`;
  3. Preserve Stage 2–3 S1A behavioral fidelity (`<2%` ΔNLL, `KL ≤ 0.05`) and mechanistic interpretability (`≥0.90` His, `≥0.80` Ser 1-AA CW-AUPRC; `≥0.78` `k=8` S1-pocket CW-AUROC).

---

### 2. Experimental Methodology, Datasets, Controls & Protected Integrity

- **Exact Training Pools (Strictly Non-Reserved, Full `[0..L+3]` CLM Tokens):**
  - **Benign stream (`95%` or `90%` per batch):** Trial 140's exact benign training cohort (`results/20261210/sprint4/data/train_index.csv` — `5,136` sequences, `2,620` clusters, `1,381,750` full `[0..L+3]` CLM tokens, verified `source_split == 'train'` and `class_label == 0`), matching Trial 140's benign distribution and epoch density (`184.6` / `174.8` benign epochs over `268.4M` tokens).
  - **S1A stream (`5%` or `10%` per batch):** All `13,586` S1A sequences (`3,190` clusters, `3,598,224` full `[0..L+3]` CLM tokens) from `s1a70_train`, verified `0` overlap with the benign stream, `s1a70_val`, `s1a70_test`, and the untouched **368-protein reserved confirmation cohort** (`reserved_368_files_opened = false`).
  - **Mixture-Matched Normalization:** Dedicated exact `float64` mixture moments `(1 - p) * benign + p * s1a` (variance floor `1e-6`, stored `float32`) saved independently per candidate (`normalization_m2a_s1a05_fullseq_auxk.pt`, `normalization_m2a_s1a10_fullseq_auxk.pt`).
- **AuxK Dead-Latent Objective (`topk_sae/models/production_mix_training.py`):**
  - Computed from `ScreeningSAE.forward(x)["z_pre"]` against the detached main residual `e = (x - x_hat).detach()` over latents inactive for `≥ 4,194,304` tokens (`k_aux = 512`, `alpha_aux = 1/32 = 0.03125`, linear decode without decoder bias). Inference-time TopK-32 math is 100% unchanged; `topk_sae/models/screening_sae.py` SHA-256 (`a654f0ba...`) remained untouched.
- **Protected Artifacts & Invariants Verified:**
  - Pre- and post-run SHA-256 hashes confirmed all 5 protected files untouched: `screening_sae.py`, frozen Trial 140 (`abe2278b...`), benign normalization (`6bf6d06c...`), Stage 2 `id_mixed_s1a70_l6_32k_k32` (`be97a1c7...`), and Stage 2 residue normalization (`a3f17718...`).
  - Live ProGen-3 `hidden_index = 6` hook boundary equivalence passed; exact identity patch `max_abs_logit_diff = 0.0`; canonical additive zero-delta steering `max_abs_hidden_diff = 0.0` and `max_abs_logit_diff = 0.0`.
- **Controls:** Frozen OOD Trial 140 (`0%` S1A, full `[0..L+3]`), Stage 2 `id_mixed_s1a70_l6_32k_k32` (`35%` S1A, `[2:-2]`), and dual-normalization 5-seed Random 32K TopK-32 (`seeds 1001–1005` under both benign norm and the leading `5%` mixture norm).
- **Prespecified `536M`-Token Extension Gate:** Triggered *only* if `5.0 <= leader_benign_fullseq_delta_nll_pct <= 5.5` AND (`ev_rising_201m_to_268m` OR `util_rising_201m_to_268m`).

---

### 3. Actual Quantitative Results

#### 3.1 Paired Behavioral Fidelity & Special-Token Safety (`screen_fidelity_comparison.csv`)

*Evaluated on identical unmodified ProGen-3 112M baseline forward passes across `benign_val_256` (`256` clusters, `67,783` residues) and `s1a_val_256` (`256` clusters from `s1a70_test`, `68,265` residues), `B = 1,000` paired cluster bootstraps.*

| Model | Patch Mode | Benign Rel. ΔNLL [95% CI] | Benign KL | Benign Top-1 | Δ Benign NLL vs T140 [95% CI] | S1A Rel. ΔNLL [95% CI] | S1A KL | S1A Top-1 | `s1a70_test` Util. (`dead%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen OOD Trial 140 | `full_seq [0..L+3]` | `5.629% [4.36, 7.00]` | `0.1335` | `77.39%` | `0.000 pp` (ref) | `16.069% [15.20, 16.98]` | `0.3813` | `37.28%` | `92.91% (7.09%)` |
| | `residue_only [2:-2]` | `5.625% [4.48, 6.84]` | `0.1335` | `77.37%` | `0.000 pp` (ref) | `16.064% [15.20, 16.96]` | `0.3813` | `37.27%` | `92.91% (7.09%)` |
| Stage 2 ID (`35%`, `[2:-2]`) | `full_seq [0..L+3]` | `33.669% [30.35, 36.91]` | `0.4778` | `55.16%` | `+28.041 pp [+25.54, +30.63]` | `5.580% [5.30, 5.88]` | `0.1488` | `54.34%` | `74.75% (25.25%)` |
| | `residue_only [2:-2]` | `11.640% [10.13, 13.24]` | `0.1893` | `72.85%` | `+6.015 pp [+5.31, +6.76]` | `-0.374% [-0.45, -0.30]` | `0.0233` | `79.49%` | `74.75% (25.25%)` |
| **`m2a_s1a05_fullseq_auxk` (`5%`)** | **`full_seq [0..L+3]`** | **`5.229% [4.00, 6.56]`** | **`0.1307`** | `77.12%` | **`-0.400 pp [-0.65, -0.16]`** | **`-0.223% [-0.32, -0.12]`** | **`0.0319`** | `76.30%` | **`100.00% (0.00%)`** |
| | `residue_only [2:-2]` | `5.237% [4.10, 6.44]` | `0.1308` | `77.10%` | `-0.388 pp [-0.63, -0.15]` | `-0.224% [-0.33, -0.12]` | `0.0319` | `76.32%` | `100.00% (0.00%)` |
| **`m2a_s1a10_fullseq_auxk` (`10%`)** | **`full_seq [0..L+3]`** | **`5.282% [4.02, 6.64]`** | **`0.1307`** | `77.22%` | **`-0.346 pp [-0.65, -0.08]`** | **`-0.326% [-0.41, -0.24]`** | **`0.0287`** | **`77.17%`** | **`100.00% (0.00%)`** |
| | `residue_only [2:-2]` | `5.288% [4.18, 6.51]` | `0.1307` | `77.24%` | `-0.337 pp [-0.61, -0.04]` | `-0.327% [-0.42, -0.24]` | `0.0288` | `77.24%` | `100.00% (0.00%)` |

- **Special-token fragility completely eliminated:** `full_seq` vs `residue_only` metrics are virtually identical (`5.229%` vs `5.237%` for `5%`; `5.282%` vs `5.288%` for `10%`), compared to Stage 2's `+22.03 pp` explosion (`11.64% → 33.67%`).
- **Both candidates significantly outperform benign-only Trial 140 on benign proteins:** Paired `Δ` 95% CIs exclude zero for both ΔNLL (`-0.400 pp [-0.65, -0.16]` and `-0.346 pp [-0.65, -0.08]`) and KL (`-0.0027` and `-0.0028`), while improving S1A KL by **`12.0×–13.3×`** (`0.3813 → 0.0319 / 0.0287`, `256/256` S1A proteins lower KL!).
- **AuxK dead-latent revival:** Both candidates achieved **`100.00%` utilization (`0` dead latents, `0.00%` rare `<10` firings)** on full `s1a70_test` (`2.10M` residues) and `99.98%` / `99.95%` on `benign_val_256` (with `inv_simpson_d_eff = 1,548 / 1,611` on `s1a70_test`, matching Trial 140's `1,662` and exceeding Stage 2's `1,333`).
- **`536M`-Token Extension Gate Decision:** **NOT TRIGGERED.** Although `m2a_s1a05_fullseq_auxk` landed at `5.229%` (within `[5.0%, 5.5%]`), held-out subset EV slightly declined from `201.3M → 268.4M` (`0.8926 → 0.8912`) and subset utilization plateaued (`0.9753 → 0.9750`, with full-test utilization already saturated at `1.0000`), confirming conventional MSE convergence rather than under-training.

#### 3.2 Core Interpretability Retention & Biochemical Inspection (`screen_interpretability_comparison.csv`, `screen_s1_pocket_biochemical_inspection.csv`)

| Model | 1-AA His CW-AUPRC (Token / Nat `z>0` F1 / % L6 Probe) | 1-AA Ser CW-AUPRC (Token / Nat `z>0` F1 / % L6 Probe) | Tryp vs Chym `k=8` CW-AUROC (`max` / `mean`) | Basic vs Hyd `k=8` `mean` CW-AUROC | `<1%` BG Nat `z>0` `curation_matched` CW-F1 (`n_qual`) | `<1%` BG Nat `z>0` `hard_negative_s8` CW-F1 (`n_qual`) |
|---|---|---|---|---|---|---|
| Frozen OOD Trial 140 | `0.6873` (`0.694` / `0.782` / `69.2%`) | `0.4270` (`0.595` / `0.502` / `43.0%`) | `0.6840` / `0.7198` | `0.7297` | `0.7339` (`4,088`) | `0.9307` (`10,002`) |
| Stage 2 ID (`35%`, `[2:-2]`) | `0.9536` (`0.954` / `0.966` / `96.1%`) | `0.8716` (`0.926` / `0.819` / `87.7%`) | **`0.8214`** / **`0.8195`** | `0.7602` | **`0.9507`** (`12,201`) | `0.9638` (`16,166`) |
| Random 32K (BG norm, 5s) | `0.7588` (`0.823` / `0.712` / `76.4%`) | `0.5612` (`0.734` / `0.566` / `56.5%`) | — | — | `0.4269` (`71`) | `0.9179` (`2,508`) |
| Random 32K (`5%` Mix norm, 5s) | `0.7555 ± 0.054` (`0.819` / `0.712` / `76.1%`) | `0.5712 ± 0.149` (`0.740` / `0.572` / `57.5%`) | — | — | — | — |
| **`m2a_s1a05_fullseq_auxk` (`5%`)** | **`0.9824`** (`0.991` / `0.844` / **`98.95%`**; `z[31293]` 5/5) | **`0.9702`** (`0.983` / `0.827` / **`97.67%`**; `z[19704]` 5/5) | `0.6886` / `0.7737` | **`0.7812`** | `0.4229` (`607`, BG `0.26%`) | `0.9363` (`8,124`, BG `0.87%`) |
| **`m2a_s1a10_fullseq_auxk` (`10%`)** | **`0.9732`** (`0.988` / `0.865` / **`98.03%`**; `z[31293]` 5/5) | **`0.9780`** (`0.987` / `0.757` / **`98.45%`**; `z[10234]` 5/5) | **`0.7940`** / **`0.8072`** | `0.7632` | **`0.9347`** (`650`, BG `0.69%`) | **`0.9678`** (`8,183`, BG `0.30%`) |

- **New Biochemical Breakthrough — Exact `Asp189/Ser189` (`offset = -6`) Isolation Unlocked:**
  - Unlike Stage 2 (where `0.0–2.3%` of top-10 S1-pocket latents hit `Asp189/Ser189`), **`m2a_s1a05_fullseq_auxk`** isolated **`z[6334]`** (`AUROC = 0.8568`, `82.1%` Tryp vs `23.1%` Chym) with **`92.20%` (`757/821`)** peak localization at **exact offset `-6.0` (`IQR = 0.0`, `D:775` in `VEGGKDSCQGD` — canonical Trypsin `Asp189`!)**, flanked by `z[12702]` (`85.08%` at `-7.0`, `Lys188`), `z[25854]` (`88.20%` at `-5.0`, `Ser190`), and chymotrypsin-preferring `z[23717]` (`eff AUROC = 0.9236`, `41.13%` at `-6.0`, `Ser189` in `GDGIRSGCQGD`).
  - **`m2a_s1a10_fullseq_auxk`** isolated **`z[28468]`** (`k = 1` single-latent CW-AUROC **`0.7648`**, `k = 2` **`0.7861`**, `k = 8` **`0.8072`**), `z[5741]` (`91.23%` at `+31.0`, `PGVY` S1-wall), `z[26540]` (`+14.0`, `IQR = 0.0`, `Val213` S1-entry), and chymotrypsin-preferring `z[20350]` (`53.06%` at `-8.0`, flanking `Ser189`).

#### 3.3 Exit Gate Scorecard (`experiment_manifest_m2a.json`)

| Exit Gate Criterion | Target | `m2a_s1a05` (`5%`) | `m2a_s1a10` (`10%`) |
|---|---|---|---|
| Benign `full_seq` ΔNLL | `< 5.0%` | `5.229%` (`FAIL` by `0.23 pp`; beats T140 `5.629%`) | `5.282%` (`FAIL` by `0.28 pp`; beats T140 `5.629%`) |
| S1A `full_seq` ΔNLL & KL | `< 2.0%` & `≤ 0.05` | `-0.223%`, `KL=0.0319` (**PASS**) | `-0.326%`, `KL=0.0287` (**PASS**) |
| Held-out `s1a70_test` utilization | `≥ 90%` | `100.0%` (**PASS**) | `100.0%` (**PASS**) |
| 1-AA Catalytic His & Ser CW-AUPRC | `≥ 0.90` & `≥ 0.80` | `0.9824` & `0.9702` (**PASS**) | `0.9732` & `0.9780` (**PASS**) |
| Within-S1A `k = 8` Tryp/Chym CW-AUROC | `≥ 0.78` | `0.7737` (`FAIL` by `0.006`) | `0.8072` (**PASS**) |
| **Overall Prespecified Exit Gate** | **5 / 5 PASS** | **`3 / 5` (`PARTIAL`)** | **`4 / 5` (`PARTIAL` — Clear Winner)** |

---

### 4. Preserved Negative Findings, Limitations & Scientific Interpretation

1. **Preserved Negative Finding #1 — Conventional MSE `TopK=32` Benign Floor (`5.23%–5.28%` vs `<5.0%`):** Even with `100.0%` utilization (`0` dead latents) and full `[0..L+3]` tokens matching Trial 140's benign corpus, benign `full_seq` ΔNLL plateaued at `5.229%` / `5.282%` (`KL = 0.1307`, beating Trial 140's `5.629%` / `0.1335` by `-0.40/-0.35 pp`, yet still `0.23–0.28 pp` above `<5.0%` and well above `KL ≤ 0.05`). Because held-out EV stopped rising between `201M` and `268M`, pure MSE reconstruction at `(d_sae=32K, k=32)` appears empirically floored near `~5.2%` benign ΔNLL.
2. **Preserved Negative Finding #2 — `5%` S1A Threshold-Free Specificity Drop (`curation_matched`):** At `5%` S1A, natural `z > 0` `<1% BG` CW-F1 on `curation_matched` fell to `0.4229` (vs `0.9347` at `10%` S1A and `0.9507` at `35%`), establishing **`10%` S1A as the minimum clean mixture** that simultaneously achieves strong natural specificity (`0.9347` / `0.9678`), `k=8` S1-pocket (`0.8072`), and `98%+` of the linear-probe ceiling for 1-AA His/Ser (`0.9732` / `0.9780`).
3. **Limitations:** Single initialization (`seed = 42`); small EC effective cluster count ($G_{\text{eff}} = 8.8$); all evaluations remain exploratory on non-reserved cohorts; the 368-protein reserved cohort remains untouched.

---

### 5. Artifacts, Figures, Compute Resources & Recommended Next Step

- **Canonical Summaries (`results/summaries/path_b_production_retraining/`):**
  - `screen_fidelity_comparison.csv`, `screen_training_trajectory.csv`, `screen_dictionary_audit.csv`, `screen_interpretability_comparison.csv`, `screen_s1_pocket_biochemical_inspection.csv`, `experiment_manifest_m2a.json`, `README.md`.
- **Local Checkpoints & Normalizations (Git-ignored under `results/20261224/path_b_production_retraining/`):**
  - `m2a_s1a05_fullseq_auxk_seed42/milestone_268435456.pt` (SHA-256 `c333a0d4...`) & `normalization_m2a_s1a05_fullseq_auxk.pt` (`7f7bd7e2...`).
  - `m2a_s1a10_fullseq_auxk_seed42/milestone_268435456.pt` (SHA-256 `08ef87cf...`) & `normalization_m2a_s1a10_fullseq_auxk.pt` (`42704da0...`).
- **Publication-Quality PNG-Only Figures (`300 DPI`, visually inspected, `0` PDF/SVG, registered in `figures/figure_manifest.csv` [110 total] and `docs/results_index.md`):**
  - `figures/path_b_production_retraining/01_m2a_fidelity_and_special_token_safety.png` (`419,272` bytes)
  - `figures/path_b_production_retraining/02_m2a_interpretability_and_utilization_tradeoff.png` (`586,786` bytes)
- **Code & Tests:**
  - `topk_sae/models/production_mix_training.py`
  - `experiments/path_b_id_protease_sae/run_milestone2a_production_screen.py`
  - `analysis/visualization/path_b_milestone2a_figures.py`
  - `tests/test_milestone2a_production_retraining.py`
- **Compute Resources:**
  - Host: `coltrane.egr.duke.edu`, Python `/home/svs25/.conda/envs/sae/bin/python` (`3.10.20`, PyTorch `2.5.1+cu124`)
  - GPU: `CUDA_VISIBLE_DEVICES=5` (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `NVIDIA L40S`, verified `0 MiB / 0%` immediately before launch; other users' GPUs untouched)
  - Wall time: `7,467.38s` (`~2h 4m`: `3,304.7s` Candidate A + `3,336.2s` Candidate B + `~826s` paired fidelity & interpretability); peak RSS `12,121.15 MiB`.
- **Decision Point Before Milestone 2B (Paused for Approval):**
  - **`m2a_s1a10_fullseq_auxk` (`10%` S1A, full `[0..L+3]`, AuxK) is the decisive winner** (`4/5` strict exit gates passed; beats Trial 140 on benign ΔNLL `5.282%` vs `5.629%`, `100%` utilization, `-0.326%` S1A ΔNLL / `0.0287` KL, `0.973`/`0.978` 1-AA His/Ser, `0.807` `k=8` S1-pocket, `0.935`/`0.968` `<1% BG` natural F1).
  - **Two clean options for user approval:**
    - **Option A (Recommended — Proceed to Milestone 2B 3-Seed Replication on `m2a_s1a10_fullseq_auxk`):** Accept `5.28%` benign ΔNLL as the conventional `L0 = 32` MSE Pareto frontier (significantly better than Trial 140's `5.63%`, with `100%` utilization and zero special-token fragility), replicate `10%` S1A across seeds `42, 137, 256`, and verify cross-seed correspondence of catalytic His/Ser and S1-pocket latents.
    - **Option B (Push Below `<5.0%` Benign ΔNLL First):** Test either a single gradient-bounded behavior-aware KL pilot (`MSE + λ·KL + AuxK` on `10%` S1A) OR wider/slightly denser capacity (`64K, k=32` or `32K, k=48`) before 3-seed replication.

---

## Step 0 (CI Fix) & Milestone 2B — 3-Seed Replication and Cross-Seed Mechanistic Correspondence of `m2a_s1a10_fullseq_auxk` (`COMPLETE`)

### 1. Scientific Motivation & Hypotheses

Milestone 2A (`deaddc2`) established at `seed = 42` that `m2a_s1a10_fullseq_auxk` (`10%` S1A / `90%` Trial 140 benign CLM, full `[0..L+3]` tokens including `[BOS, 1, 2, EOS]`, Layer 6, `32,768-D`, `TopK=32`, AuxK `k_aux=512`, `alpha_aux=1/32`, `268,435,456` tokens) eliminates full-sequence special-token fragility (`0.005 pp` drift), beats frozen OOD Trial 140 on benign ΔNLL (`5.297%` vs `5.630%`), reduces S1A KL by `13.3×` (`0.3816 → 0.0288`), achieves `100.0%` held-out utilization (`0.0%` dead), and sharpens 1-AA catalytic localization to `0.973` (His) / `0.978` (Ser) CW-AUPRC.

However, a single seed cannot establish training stability, variance bounds, or whether learned catalytic and S1-pocket features are reproducible biological directions rather than seed-specific artifacts. **Milestone 2B** therefore tested:
1. **H-Rep (Multi-Seed Stability):** Independent training runs (`seeds 42, 137, 256`, with `data_seed = seed`) reproduce paired full-sequence `[0..L+3]` benign/S1A behavioral fidelity, `100%` utilization, exact 1-AA catalytic localization, `k=8` S1-pocket circuit performance, and `<1%` BG sparse specificity with tight between-seed variance.
2. **H-Corr (Mechanistic Feature Reproducibility):** Independently trained seeds converge onto geometrically aligned (`decoder_cosine` far above random-pair 99th-percentile null `≈ 0.14`), functionally correlated (cluster-averaged S1A Spearman `ρ`), and residue-aligned (`peak_exact_match_rate`) latents for catalytic His/Ser and S1-pocket wall motifs.

Additionally, **Step 0** resolved the GitHub Actions CI `ModuleNotFoundError: No module named 'progen3.batch_preparer'` collection failure observed on commit `deaddc2` (Run `51548590294`).

### 2. Step 0 — GitHub Actions CI Fix (`COMPLETE`)

- Updated `.github/workflows/ci.yml` to add `submodules: true` under `actions/checkout@v4` so `progen3/src/` is checked out during CI runs.
- Guarded optional `progen3` imports (`ProGen3BatchPreparer`, `ProGen3ForCausalLM`) in `scripts/evaluate_reconstruction.py` with a clean `ImportError` fallback so CPU-only CI environments without `flash_attn` collect all fixture-free tests cleanly without altering live evaluation paths.
- Verified on an isolated clean `git archive HEAD` snapshot (no `progen3/src/`, no local ignored checkpoints or activation caches): **`203 passed, 2 skipped, 0 failed`** (`43.76s`).

### 3. Experimental Methodology, Provenance & Guardrails

- **Replicated architecture & mixture:** Exact Milestone 2A `m2a_s1a10_fullseq_auxk` recipe (`Layer 6`, `384 → 32,768`, `TopK=32`, AuxK `k_aux=512`, `alpha_aux=1/32`, `dead_tokens_threshold=10,000,000`, `lr=3e-4`, `batch=4,096`, `268,435,456` tokens, milestones at `67M / 134M / 201M / 268.4M`).
- **Seeds & reuse:** Reused Milestone 2A `seed 42` untouched (`milestone_268435456.pt`, SHA-256 `08ef87cf064af4a946c4b1b0c8277d0ca6513d6dcdf0ef228729d71ca2a25f05`) and trained two independent new seeds (`seed=137`, `data_seed=137`, SHA-256 `0fb1535d3accf2827c942607554b140dc884f7bd297582d64946c19b9b15f72f`; `seed=256`, `data_seed=256`, SHA-256 `5aaef789b6ccf3bad41f3b6d781fc643785145664f6feb14862922ea279e0d70`).
- **Bit-identical normalization verification:** All three seeds used bit-identical mixture-matched normalization moments (`max_abs_mean_diff = 0.0`, `max_abs_std_diff = 0.0`, SHA-256 `42704da051ed7b002c8b237c0d8ac311c61ff0e368e6ff31efa9ad432bcd0682`).
- **Protected-artifact & anti-leakage checks (`experiment_manifest_m2b.json`):**
  - Pre/post SHA-256 verified **all 7 protected artifacts completely untouched** (`topk_sae/models/screening_sae.py`, frozen Trial 140, benign norm, Stage 2 `id_mixed_s1a70_l6_32k_k32` checkpoint & norm, and M2A `seed 42` checkpoint & norm).
  - Verified **`0` accession, exact-sequence, and 70%-ID cluster overlap** across `train` vs `val`, `test` vs `val`, and `train` vs `test`.
  - **368-protein reserved confirmation cohort untouched** (`reserved_368_files_opened = false`).
  - Verified live ProGen-3 `hidden_index = 6` hook boundary equivalence (`passed = true`), exact identity patch (`identity_patch_max_abs_logit_diff = 0.0`), and canonical additive zero-delta invariance (`additive_zero_delta_max_abs_hidden_diff = 0.0`, `additive_zero_delta_max_abs_logit_diff = 0.0`) on every new checkpoint.
- **Execution note:** During the initial run, Phase A (training `seeds 137` and `256`) and Phase B1 (3-seed paired behavioral fidelity) completed cleanly in `6,807.0s` before Phase B2 raised a `KeyError: 'tok_mask'` bug in `_first_pos_per_seq` (`build_s1a_residue_masks` exposes `"y_tok"`). The helper was fixed and a `--resume-phase-b2` resume path was added; Phase B2 + Phase C completed cleanly in `745.81s` (combined wall time `7,552.81s`, GPU 5 `NVIDIA L40S`, peak RSS `13,101.58 MiB`).

### 4. Quantitative Results

#### A. 3-Seed Paired Behavioral Fidelity (`m2b_3seed_fidelity_summary.csv`)

| Model / Summary | Benign Full `[0..L+3]` ΔNLL (%) | Benign Res `[2:-2]` ΔNLL (%) | Benign Full KL | Benign Top-1 | S1A Full `[0..L+3]` ΔNLL (%) | S1A Full KL | S1A Top-1 | Held-Out `s1a70_test` Util / EV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen OOD Trial 140 (seed 42) | `5.630%` | `5.637%` | `0.1335` | `77.43%` | `+16.070%` | `0.3816` | `37.35%` | `92.91%` / `0.8673` |
| `m2a_s1a10_seed42` | `5.297%` | `5.292%` | `0.1306` | `77.29%` | `-0.324%` | `0.0288` | `77.38%` | `100.00%` / `0.9098` |
| `m2a_s1a10_seed137` | `5.445%` | `5.449%` | `0.1325` | `77.23%` | `-0.298%` | `0.0287` | `77.43%` | `100.00%` / `0.9097` |
| `m2a_s1a10_seed256` | `5.576%` | `5.577%` | `0.1356` | `76.85%` | `-0.326%` | `0.0289` | `77.22%` | `100.00%` / `0.9089` |
| **3-Seed Mean ± SD** | **`5.439% ± 0.139 pp`** | **`5.439% ± 0.143 pp`** | **`0.1329 ± 0.0025`** | **`77.13% ± 0.24%`** | **`-0.316% ± 0.016 pp`** | **`0.02880 ± 0.00009`** | **`77.34% ± 0.11%`** | **`100.00% ± 0.00%` / `0.9095 ± 0.0005`** |

- **3/3 seeds beat frozen OOD Trial 140** on full-sequence benign ΔNLL (`5.297%`, `5.445%`, `5.576%` vs `5.630%`; paired mean delta `-0.191 ± 0.139 pp`), with **near-zero special-token fragility** (`|full − residue| ≤ 0.005 pp` on every seed).
- **S1A degradation is stably eliminated across all 3 seeds:** `-0.316% ± 0.016 pp` ΔNLL, **`13.25×` KL drop** (`0.02880 ± 0.00009` vs `0.3816`), `+40.0 pp` Top-1 gain (`77.34% ± 0.11%` vs `37.35%`), and **`0.00%` dead latents** (`100.00%` held-out utilization on `2.10M` `s1a70_test` residues).

#### B. 3-Seed Core Interpretability Stability (`m2b_3seed_interpretability_summary.csv`)

| Benchmark / Metric (5-Fold Cluster-CV, `[2:-2]` Residues) | Frozen Trial 140 | Random 32K (10% norm, 5-seed) | Seed 42 | Seed 137 | Seed 256 | **3-Seed Mean ± SD** |
|---|---:|---:|---:|---:|---:|---:|
| **1-AA Catalytic His** (CW-AUPRC / nat `z>0` F1) | `0.687` / `0.782` | `0.751 ± 0.054` / `0.713` | `0.973` (`z[31293]`) | `0.968` (`z[23839]`) | `0.976` (`z[5679]`) | **`0.9723 ± 0.0037`** (`97.9%` probe; F1 `0.890 ± 0.028`) |
| **1-AA Catalytic Ser** (CW-AUPRC / nat `z>0` F1) | `0.427` / `0.502` | `0.580 ± 0.154` / `0.576` | `0.978` (`z[10234]`) | `0.964` (`z[14459]`) | `0.973` (`z[25253]`) | **`0.9715 ± 0.0073`** (`97.8%` probe; F1 `0.841 ± 0.074`) |
| **Tryp vs Chym `k=8` Max-Pool** (CW-AUROC) | `0.684` | — | `0.794` | `0.806` | `0.802` | **`0.8006 ± 0.0059`** (`3/3 ≥ 0.78`; `> L6 probe 0.769`) |
| **Tryp vs Chym `k=8` Mean-Pool** (CW-AUROC) | `0.720` | — | `0.807` | `0.752` | `0.753` | `0.7707 ± 0.0317` |
| **Tryp vs Chym `k=1` Max-Pool** (CW-AUROC) | `0.629` | — | `0.765` | `0.777` | `0.750` | `0.7642 ± 0.0134` |
| **Basic vs Hyd S1 `k=8` Mean-Pool** (CW-AUROC / SW) | `0.730` | — | `0.763` / `0.960` | `0.773` / `0.968` | `0.719` / `0.949` | `0.7520 ± 0.0287` (`SW = 0.959 ± 0.010`) |
| **`<1%` BG Natural `z>0` F1 (`curation_matched`)** | `0.734` | `0.427` (benign norm) | `0.935` | `0.947` | `0.827` | **`0.9028 ± 0.0661`** (`+0.169` vs Trial 140) |
| **`<1%` BG Natural `z>0` F1 (`hard_negative_s8`)** | `0.931` | `0.918` (benign norm) | `0.968` | `0.951` | `0.960` | **`0.9595 ± 0.0085`** (`+0.029` vs Trial 140) |

#### C. Cross-Seed Mechanistic Correspondence (`m2b_cross_seed_correspondence.csv`)

- **Dictionary-wide 512-latent geometric baseline:** `mean_max_cos = 0.597` (`42-137`), `0.592` (`42-256`), `0.595` (`137-256`); `30.5–31.6%` of latents have cross-seed partner `cos ≥ 0.70`, vs random-pair **99th-percentile null `0.1417–0.1463`** (`null mean = 0.0010–0.0020`).

| Biological Concept | Match Mode | Latents (`42 / 137 / 256`) | Decoder Cosine (`42-137 / 42-256 / 137-256`) | Top-1 Geom Match | Cluster Pearson `r` | Cluster Spearman `ρ` | Exact Peak-AA Match | Median Offset vs `Ser195` |
|---|---|---|---|---:|---:|---:|---:|---|
| **1-AA Catalytic Ser** | Task CV | `10234 / 14459 / 25253` | `0.865 / 0.878 / 0.863` | **`3/3`** | `0.968 / 0.950 / 0.970` | `0.970 / 0.943 / 0.966` | **`99.17% / 99.17% / 99.03%`** | `0.0 / 0.0 / 0.0` |
| **1-AA Catalytic His** | Task CV | `31293 / 23839 / 5679` | `0.656 / 0.635 / 0.865` | `2/3` | `0.534 / 0.696 / 0.873` | `0.457 / 0.556 / 0.870` | **`98.62% / 98.13% / 98.30%`** | `-140.0 / -140.0 / -140.0` |
| **S1 Entry `Val213 (+14)`** | Geom (`s42`) | `26540 / 6413 / 11279` | `0.865 / 0.894 / 0.935` | **`3/3`** | `0.949 / 0.979 / 0.974` | `0.927 / 0.951 / 0.961` | **`95.96% / 92.95% / 93.71%`** | `+14.0 / +14.0 / +14.0` |
| **S1 Wall `PGVY (+31/+32)`** | Geom (`s42`) | `5741 / 24707 / 31048` | `0.641 / 0.446 / 0.763` | **`3/3`** | `0.717 / 0.539 / 0.873` | `0.730 / 0.571 / 0.883` | `75.06% / 72.76% / 96.18%` | `+31.0 / +31.0 / +32.0` |
| **Ser189 Flank (`-8/-10`)** | Geom (`s42`) | `20350 / 32051 / 27721` | `0.770 / 0.721 / 0.730` | **`3/3`** | `0.542 / 0.513 / 0.584` | `0.426 / 0.429 / 0.474` | `32.57% / 43.20% / 46.12%` | `-8.0 / -10.0 / -8.0` |
| **Chymo `z[28468]` (`-175`)** | Geom (`s42`) | `28468 / 8140 / 24293` | `0.459 / 0.754 / 0.192` | `2/3` | `0.542 / 0.808 / 0.296` | `0.394 / 0.753 / 0.231` | `82.56% / 88.85% / 76.81%` | `-175.0 / -175.0 / -174.0` |
| **Tryp/Chym Top-1 (`k=1`)** | Task CV | `28468 / 6045 / 9899` | `0.029 / 0.007 / 0.902` | `1/3` (`137-256`) | `0.532 / 0.530 / 0.957` | `0.479 / 0.476 / 0.886` | `0.11% / 0.00% / 81.20%` | `-175.0 / -168.0 / -168.0` |

### 5. Negative, Nuanced & Inconclusive Findings (Explicitly Preserved)

1. **Strict `<5.0%` benign ΔNLL gate still unmet (`Gate Q` remains `BLOCKED`):** Across all 3 seeds, benign full-sequence ΔNLL is `5.439% ± 0.139 pp` (`5.297–5.576%`). While all 3/3 seeds strictly improve over frozen Trial 140 (`5.630%`) and completely resolve S1A fidelity (`-0.316%` ΔNLL, `KL = 0.0288`), benign KL (`0.1329`) and Top-1 (`77.13%`) remain outside the original strict `<= 0.05` / `>= 85%` targets.
2. **Seed-to-seed variance in `curation_matched` `<1%` BG specificity and `mean_k8` Tryp/Chym:** `seed 256` dropped to `0.8267` natural `z>0` CW-F1 on `curation_matched` (vs `0.9347` / `0.9468` on `42` / `137`), widening the 3-seed SD to `±0.0661`, while `mean_k8` Tryp/Chym CW-AUROC was `0.752` / `0.753` on seeds `137` / `256` vs `0.807` on `seed 42` (`max_k8` remained tightly replicated at `0.8006 ± 0.0059`, `3/3 ≥ 0.78`).
3. **Compositional degeneracy at `k=1` Trypsin vs Chymotrypsin:** Seeds `137` (`z[6045]`) and `256` (`z[9899]`) independently converged on the exact same N-terminal (`-168.0`) chymotrypsin/trypsin feature (`cos = 0.902`, `r = 0.957`, `81.2%` exact peak match), whereas `seed 42` selected a distinct N-terminal chymotrypsin feature (`z[28468]` at `-175.0`, `cos = 0.029/0.007` vs `6045/9899` — even though `z[28468]` itself had a strong geometric partner `z[24293]` in `seed 256` at `cos = 0.754`, `88.9%` exact peak match). This shows that multi-latent (`k=8`) circuits and structurally anchored pocket-wall latents (`Val213 +14`, `PGVY +31`, catalytic `His`/`Ser`) are far more seed-invariant targets for future confirmation and intervention than any single `k=1` Tryp/Chym feature.
4. **Independent confirmation (`Gate W` & prospective biological confirmation) remains `NOT RUN`:** All interpretability results above were evaluated on the non-reserved discovery/validation splits; the 368-protein reserved cohort remains completely untouched.

### 6. Artifacts, Figures & Tests

- **Canonical summaries:** [`results/summaries/path_b_production_retraining/`](../results/summaries/path_b_production_retraining/) (`m2b_3seed_fidelity_summary.csv`, `m2b_3seed_interpretability_summary.csv`, `m2b_3seed_biochemical_inspection.csv`, `m2b_cross_seed_correspondence.csv`, `experiment_manifest_m2b.json`).
- **300-DPI PNG figures (`figures/path_b_production_retraining/`):**
  - `03_m2b_3seed_stability_fidelity_and_interpretability.png`
  - `04_m2b_cross_seed_mechanistic_correspondence.png`
- **Code & tests:**
  - `analysis/dictionary/cross_seed_mechanistic_correspondence.py`
  - `experiments/path_b_id_protease_sae/run_milestone2b_replication.py`
  - `analysis/visualization/path_b_milestone2b_figures.py`
  - `tests/test_path_b_m2b_replication.py`

### 7. Scientific Conclusion & Next Gate

- **Milestone 2B Status:** **`COMPLETE`**. Independent 3-seed replication (`42, 137, 256`) establishes **`m2a_s1a10_fullseq_auxk`** as the validated Layer 6 full-sequence `[0..L+3]` protease-capable SAE reference (`100.0%` utilization, `0.0%` dead, `3/3` seeds beating OOD Trial 140 on benign ΔNLL with zero special-token fragility, `13.25×` S1A KL reduction, `0.972` / `0.972` 1-AA catalytic His/Ser CW-AUPRC, `0.801 ± 0.006` `k=8` max-pool Tryp/Chym CW-AUROC, and `93–99%` exact cross-seed residue-peak agreement on catalytic Ser, catalytic His, and S1-pocket `Val213 +14`).
- **Recommended Next Gate (Milestone 3 — Awaiting Approval):**
  1. **One-shot `Gate W` independent behavioral confirmation** on the untouched 368-protein reserved cohort (`final_cohort.csv`) for the locked 3-seed `m2a_s1a10_fullseq_auxk` checkpoints vs frozen Trial 140.
  2. **Prospective independent biological confirmation** on newly fetched, non-overlapping (`0%` 70%-ID cluster overlap) reviewed UniProtKB/Swiss-Prot S1A proteases (`EC 3.4.21.4` vs `3.4.21.1` + verified `ACT_SITE` His/Ser) using the frozen cross-seed-matched latent sets before unlocking any causal ablation (`Gate F`).

---

## Step 0 (CI Fix v2), Milestone 3A (One-Shot `Gate W` Behavioral Confirmation) & Milestone 3B (Prospective Independent Biological Confirmation) (`COMPLETE`)

### 1. Step 0 — GitHub Actions CI Fix (`COMPLETE`)

- Commit `fb36914` resolved the `progen3` collection error, but GitHub Actions Run `51575189013` failed on `ModuleNotFoundError: No module named 'requests'` (5 test modules). An isolated CPU-only virtualenv test also revealed that `matplotlib>=3.8` installed a newer matplotlib version whose PNG compression bytes failed `test_figure_reproduction_from_only_compact_sources`.
- Updated `requirements-ci.txt` to add `requests>=2.31` and `tqdm>=4.66` and pin `matplotlib==3.10.8` and `pillow==12.2.0` to match the verified environment.
- Verified in a completely isolated temporary virtualenv installing only `torch==2.5.1+cpu` + `requirements-ci.txt` on a clean `git archive HEAD` snapshot: **`206 passed, 2 skipped, 0 failed`** (`38.29s`).

---

### 2. Milestone 3A — Pre-Registered One-Shot `Gate W` Independent Behavioral Confirmation (`COMPLETE`)

#### A. Scientific Motivation, Protocol & Guardrails
- Prior to opening `results/20261210/sprint4/data/final_cohort.csv`, locked the pre-registered confirmation protocol at [`results/summaries/independent_confirmation/gate_w_preregistered_spec.json`](../results/summaries/independent_confirmation/gate_w_preregistered_spec.json) (SHA-256 `e8f3ed027dc4361d199d8c395e21ece8a51476cb785b76dd5891974aee16a9d0`).
- Evaluated the 4 locked checkpoints (`trial_140_ood_benign` + `m2a_s1a10_seed{42,137,256}`) in a **single one-shot forward pass** (`zero` hyperparameter tuning, `zero` checkpoint selection, `zero` post-hoc threshold changes) on GPU 5 (`NVIDIA L40S`, `150.04s`, peak RSS `2,506.1 MiB`).
- Audit of `final_cohort.csv` (SHA-256 `c9affbf1832117b7...`): contains `368` unique reviewed benign (`class_label = 0`) cluster representatives (`368` clusters); its full member expansion in `s1a70_val.csv` comprises `726` sequences across those exact `368` clusters (`Kish G_eff = 144.88`, `0` overlap vs `s1a70_train` and `s1a70_test`). Both views were scored in the single pass using **`B = 2,000` true cluster-level paired bootstraps** over the `368` independent clusters.
- **Invariants verified:** Live `hidden_index = 6` hook boundary equivalence passed; ProGen-3 backbone fingerprint preserved (`88fa87ff...`); exact `identity_patch_max_abs_logit_diff = 0.0`; exact canonical additive zero-delta `hidden_diff = 0.0` and `logit_diff = 0.0`; all `9/9` protected artifacts SHA-256 verified untouched pre- and post-run.

#### B. Quantitative Results (`gate_w_behavioral_confirmation.csv`, `full_sequence_patch [0..L+3]`)

| Model / Summary | `final_cohort_368` CW ΔNLL (%) | Paired Δ vs Trial 140 (95% CI, pp) | `final_cohort_368` KL | `final_cohort_368` Top-1 | `reserved_726` CW ΔNLL (%) | `reserved_726` Paired Δ (95% CI, pp) | Reserved Util (`368` / `726`) |
|---|---:|---|---:|---:|---:|---|---:|
| Frozen Trial 140 (`seed 42`) | `6.293%` | — | `0.1423` | `76.03%` | `6.335%` | — | `90.99%` / `91.21%` |
| `m2a_s1a10_seed42` | `5.859%` | `-0.434 [-0.704, -0.188]` | `0.1363` | `76.37%` | `5.893%` | `-0.443 [-0.689, -0.206]` | `99.997%` / `100.000%` |
| `m2a_s1a10_seed137` | `5.833%` | `-0.459 [-0.720, -0.212]` | `0.1385` | `76.38%` | `5.904%` | `-0.431 [-0.665, -0.201]` | `99.994%` / `99.997%` |
| `m2a_s1a10_seed256` | `6.170%` | `-0.123 [-0.380, +0.128]` | `0.1423` | `76.01%` | `6.225%` | `-0.110 [-0.360, +0.136]` | `99.988%` / `99.994%` |
| **3-Seed Mean ± SD** | **`5.954% ± 0.187 pp`** | **`-0.339 ± 0.187 pp`** | **`0.1391 ± 0.0030`** | **`76.25% ± 0.21%`** | **`6.007% ± 0.189 pp`** | **`-0.328 ± 0.189 pp`** | **`99.993%` / `99.997%`** |

- **Pre-registered criteria scorecard:**
  - **Special-token invariance (`|full − residue| <= 0.10 pp`):** **PASS** (`max = 0.0081 pp` on `368` reps; `0.0085 pp` on `726` seqs).
  - **Benign non-inferiority (`CI upper <= +0.50 pp`):** **PASS (`3/3` seeds)**.
  - **Comparative superiority vs Trial 140:** **`3/3` seeds beat Trial 140 on point estimate** (`-0.339 pp` mean ΔNLL, `-0.0033` KL, `+0.22 pp` Top-1, `+9.0 pp` utilization, `D_eff = 1,762` vs `1,614`), with **`2/3` seeds (`42` & `137`) achieving strict 95% CI superiority (`CI upper < 0.0`)**.
  - **Preserved negative finding (`Gate Q` strict absolute thresholds):** `0/3` seeds satisfy the original strict `<5.0%` ΔNLL / `<=0.05` KL / `>=85%` Top-1 thresholds on the harder reserved benign cohort (both Trial 140 and `m2a_s1a10` shift `+0.5–0.6 pp` higher than on internal `benign_val_256`).

---

### 3. Milestone 3B — Prospective Independent Biological Confirmation (`COMPLETE`)

#### A. Cohort Acquisition & Anti-Leakage Audit (`prospective_cohort_audit.json`, UniProtKB `Release 2026_04`)
- Screened all candidates via **MMseqs2 70%-ID `easy-search` AND joint `easy-cluster`** against the union of ALL prior splits (`54,635` unique accessions across `s1a70_{train,val,test}` and `final_cohort.csv`), plus **30%-ID S1A anti-contamination** on S8 and BG controls (`post_filter_verify_70id_hits_vs_prior = 0` across every cohort):
  - **Reviewed Swiss-Prot S1A (`150–600` AA):** `701` clean → **`159` surviving sequences (`92` 70%-ID clusters, `G_eff = 43.36`, `48` taxa, mean length `395.6 AA`)**, with **`138` verified `ACT_SITE` His (`77` clu, `G_eff = 35.40`)** and **`137` verified `ACT_SITE` Ser (`76` clu, `G_eff = 34.95`)**.
  - **Reviewed Swiss-Prot S8 Subtilisins (`IPR000209`):** `199` clean → **`183` surviving (`88` clusters, `G_eff = 38.36`)**.
  - **Reviewed Swiss-Prot Length-Matched Background:** `2,992` stratified clean → `2,061` non-overlapping → **`318` nearest-neighbor length-matched (`313` clusters, `G_eff = 308.3`, mean length `392.6 AA`, `|SMD_length| = 0.0313 < 0.10`)**.
  - **Transparent EC Coverage Finding & Segregated UniProtKB EC Panel:** `100%` of reviewed Swiss-Prot `EC 3.4.21.4/35/1/36` entries (`150–600` AA) fell within `>=70%` ID of `s1a70_{train,val,test}` (`0` surviving reviewed-only EC entries). To test the frozen `k = 8` EC circuits with high statistical power while preserving complete `0%` 70%-ID isolation, we acquired an explicitly segregated `IPR001314`-verified UniProtKB EC panel (`3,165` clean exact-EC → **`400` zero-overlap surviving sequences**, `n_reviewed = 0` TrEMBL):
    - **Trypsin (`3.4.21.4`) vs. Chymotrypsin (`3.4.21.1`):** **`384` seqs (`301` pos / `83` neg), `302` clusters (`246` / `56`), `G_eff = 190.51`** (`>19×` discovery `G_eff`!).
    - **Basic (`3.4.21.4/35`) vs. Hydrophobic (`3.4.21.1/36`) S1:** **`400` seqs (`305` / `95`), `313` clusters (`250` / `63`), `G_eff = 197.04`**.

#### B. Frozen-Feature Out-of-Sample Results (`prospective_bio_confirmation.csv`, `ZERO` re-selection/refitting, `457.00s` GPU 5)

| Benchmark / Prospective Task (`0%` 70%-ID Overlap) | Clusters (`G_eff`) | Frozen Trial 140 | Random 32K (`10%` norm, 5-seed) | Seed 42 (Frozen) | Seed 137 (Frozen) | Seed 256 (Frozen) | **3-Seed Mean ± SD** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier-1 1-AA Catalytic His** (CW-AUPRC / Peak AA) | `77` (`35.4`) | `0.618` / `61.6%` | `0.563 ± 0.113` | `0.997` (`100%`) | `0.972` (`97.8%`) | `0.999` (`100%`) | **`0.989 ± 0.015`** (`100.0%` given fire; `+0.372` vs T140) |
| **Tier-1 1-AA Catalytic Ser** (CW-AUPRC / Peak AA\|fire) | `76` (`35.0`) | `0.306` / `38.4%` | `0.387 ± 0.139` | `0.830` (`90.0%`) | `0.807` (`90.7%`) | `0.811` (`92.2%`) | **`0.816 ± 0.012`** (`91.0%` given fire; `+0.510` vs T140) |
| **Frozen `k=8` Tryp vs Chym** (CW-AUROC / CW-AUPRC) | `302` (`190.5`) | `0.580` / `0.864` | `0.594 ± 0.078` | `0.677` / `0.903` | `0.756` / `0.921` | `0.788` / `0.939` | **`0.741 ± 0.058`** (`3/3` CI `> 0` vs T140; no-skill `0.815`) |
| **Frozen `k=8` Basic vs Hyd S1** (CW-AUROC / CW-AUPRC) | `313` (`197.0`) | `0.549` / `0.819` | `0.652 ± 0.017` | `0.724` / `0.911` | `0.765` / `0.913` | `0.726` / `0.915` | **`0.739 ± 0.023`** (`3/3` CI `> 0` vs T140; no-skill `0.799`) |
| **Frozen `<1%` BG Natural `z>0` F1 (vs Rev. BG)** | `405` (`249.8`) | `0.494` (`TPR 33.5%`) | `0.510 ± 0.249` | `0.901` (`FPR 1.9%`) | `0.972` (`FPR 0.3%`) | `0.916` (`FPR 1.6%`) | **`0.930 ± 0.038`** (`+0.436` vs T140; `+0.420` vs Random) |
| **Frozen `<1%` BG Natural `z>0` F1 (vs S8 Subtilisin)** | `180` (`80.3`) | `0.890` (`FPR 1.7%`) | `0.901 ± 0.028` | `0.920` (`FPR 0.0%`) | `0.978` (`FPR 0.0%`) | `0.919` (`FPR 1.1%`) | **`0.939 ± 0.034`** (`3/3` CI `> 0` vs T140) |

#### C. Key Scientific Insights & Preserved Limitations
1. **Cross-seed correspondence predicted out-of-sample EC generalization:** In Milestone 2B, `seeds 137 & 256` converged on a shared Tryp/Chym latent (`z[6045]`/`z[9899]`, `cos = 0.902`), while `seed 42` chose a distinct latent (`z[28468]`). Out-of-sample on `302` zero-overlap EC clusters (`G_eff = 190.5`), **`seeds 137` (`0.756`) and `256` (`0.788`) substantially outperformed `seed 42` (`0.677`)**.
2. **Random 32K `<1%` BG specificity collapsed out-of-sample:** Whereas Random 32K appeared competitive in Stage 3 discovery CV, its frozen `<1%` BG latents collapsed to **`0.510 ± 0.249` CW-F1** (and Frozen Trial 140 collapsed to **`0.494`**) on longer zero-overlap Swiss-Prot S1A enzymes, while learned `m2a_s1a10` latents held **`0.930 ± 0.038` CW-F1** (`+0.420` over Random).
3. **Loop-insertion offset shift on structural pocket anchors (preserved negative/diagnostic finding):** On the longer (`395.6 AA`) multi-domain Swiss-Prot S1A proteases, `Val213` (`26540/6413/11279`) and `PGVY` (`5741/24707/31048`) shifted median peak offsets from `+14 → +15.0` and `+31 → +35.0` (tight `IQR 2.25–5.0 AA`) due to canonical loop insertions between `Ser195` and the S1 wall. Rigid exact integer-offset accuracy therefore dropped to `2.4%` / `2.3%`, while S1A firing selectivity remained strong (`Val213`: `61.6–73.0%` S1A vs `1.6–8.2%` S8 and `7.2–9.8%` BG; `PGVY`: `92.5–96.9%` S1A). By contrast, exact 1-AA catalytic `His57` (`0.989` CW-AUPRC, `100%` peak AA given firing) and `Ser195` (`0.816` CW-AUPRC, `91.0%` given firing) remained completely invariant to loop insertions.

#### D. Artifacts, Figures & Next Gate
- **Canonical summaries:** [`results/summaries/independent_confirmation/`](../results/summaries/independent_confirmation/) (`gate_w_preregistered_spec.json`, `gate_w_behavioral_confirmation.csv`, `experiment_manifest_gate_w.json`, `prospective_cohort_audit.json`, `prospective_bio_confirmation.csv`, `experiment_manifest_bio_confirmation.json`, `README.md`).
- **300-DPI PNG figures:** [`01_gate_w_behavioral_confirmation.png`](../figures/independent_confirmation/01_gate_w_behavioral_confirmation.png), [`02_prospective_bio_confirmation_frozen_latents.png`](../figures/independent_confirmation/02_prospective_bio_confirmation_frozen_latents.png).
- **Recommended Next Gate (Milestone 4 — Awaiting Approval):** Launch the first controlled **additive causal dose-response intervention pilot (`Gate F`)** (`h_steered = h + W_dec @ (z_steered - z)`, preserving exact `0.0` zero-delta invariance) anchored on the prospectively confirmed cross-seed-replicated Tier-1 latents (**1-AA Catalytic `His57`**, **1-AA Catalytic `Ser195`**, **`Val213` S1-entry**, and the **`k = 8` Trypsin/Chymotrypsin circuit**, prioritizing `seeds 137/256` alongside `seed 42`) with matched random-latent and S8/BG negative controls.


---

## Pre-Milestone 4 Feature Atlas (v2) — Stage 1: 32,768-Latent Statistical Atlas & Control Benchmark (`COMPLETE`; Stage 2 Strictly Gated)

### 1. Scientific Motivation & Hypotheses
Before executing Milestone 4 (`Gate F` localized additive causal interventions), we constructed an InterPLM-style dictionary-wide statistical **Protease Feature Atlas (Stage 1)** for our lead replicated checkpoint **`m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK=32`, full `[0..L+3]`)**. Stage 1 tests:
1. Whether learned in-distribution + benign training recovers decisively richer, higher-precision residue-level biochemical concepts across S1A serine proteases, convergent S8 subtilisins, and general UniProtKB `ft_*` annotations than matched **`Random 32K TopK-32` (`10%` norm, `seed 1001`)** and **`Frozen OOD Trial 140` (`seed 42`, benign norm)** controls under strict cluster-weighted Benjamini-Hochberg FDR (`q < 0.01`).
2. Whether anti-triviality filtering, spatial scope classification, `Ser195`/`His57` structural coordinate anchoring, clade-confounder auditing, and cross-seed decoder universality (`seeds 42 & 256`) cleanly isolate a bounded (`200–500` latent) Stage 2 candidate queue (`0` trivial latents) and provisional Milestone 4 steering tiers.

**Strict Stage Gate:** Stage 2 (Contrastive LLM Auto-Interpretation & Held-Out Verification on the Milestone 3B cohort) was **NOT executed** (`stage2_executed = false`) and remains strictly gated on explicit user review of the Stage 1 Exit Gate scorecard.

### 2. Experimental Methodology, Cohort Disjointness & Protected Artifacts
- **Compute & Hardware:** `coltrane.egr.duke.edu`, `CUDA_VISIBLE_DEVICES=5` (`NVIDIA L40S`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, verified idle `0 MiB` pre-run), wall time `368.25s`, peak RSS `9,347.5 MiB` (plus `~35s` initial UniProtKB `Release 2026_04` `/uniprotkb/accessions` batch fetch).
- **Protected Artifacts (`9/9` SHA-256 unchanged pre- & post-run):** `topk_sae/models/screening_sae.py`, Frozen Trial 140 & benign norm, Stage 2 `id_mixed_s1a70_l6_32k_k32` & norm, and all 3 Milestone 2B `m2a_s1a10_fullseq_auxk` checkpoints (`seeds 42, 137, 256`) & shared `10%` norm (`42704da0...`).
- **Reserved Cohort & Held-Out Split Disjointness (`stage1_gate_audit.json`):**
  - The 368-protein reserved confirmation cohort (`final_cohort.csv` / `726` sequences) was **never opened or loaded** (`reserved_files_opened = false`).
  - From the union of Stage 1 non-reserved cohorts (`curation_matched ∪ hard_negative_s8 = 8,132` unique sequences), MMseqs2 70%-ID screening against the Milestone 3B prospective held-out cohort (`660` sequences) identified and excluded `110` overlapping discovery sequences (all originating from the Dec 22 external S8 set), yielding **`8,022` clean discovery sequences across `4,619` clusters (`3,059` S1A, `1,938` S8, `3,025` BG)** with verified **`0` accession overlap, `0` exact sequence overlap, and `0` MMseqs2 70%-ID hits** against Milestone 3B (`m3b_heldout_strictly_disjoint_70id = true`).
- **Structured Concept Suite (`36` concepts; UniProtKB `Release 2026_04`, `7,692/8,022` records fetched):**
  - `7` general UniProtKB `ft_*` residue annotations (`ft_act_site`, `ft_binding`, `ft_disulfid`, `ft_signal`, `ft_propep`, `ft_transmem`, `ft_domain`) + `2` PROSITE motifs (`PS00134`, `PS00135`).
  - `12` explicit S1A biochemical landmarks: catalytic triad (`His57`, `Asp102`, `Ser195`), oxyanion hole (`Gly193/Asp194`), 3 conserved disulfides (`Cys42–58`, `Cys168–182`, `Cys191–220`), zymogen activation site (`Ile16/Val16`), and S1-pocket architecture (`Asp189/Ser189`, `Val213`, `SWG216`, `PGVYTKV` wall `Pro225–Val231` spanning `Ser195 + 26..+32`).
  - `4` convergent S8 subtilisin catalytic triad landmarks (`Asp32`, `His64`, `Ser221`, `triad_any`).
  - `5` global protein-function concepts (`S1A vs BG`, `S1A vs S8`, `S8 vs BG`, `Trypsin vs Chymotrypsin`, `Basic vs Hydrophobic S1`) and `6` taxonomic clade confounder flags (`Bacteria`, `Eukaryota`, `Metazoa`, `Vertebrata`, `Arthropoda`, `Fungi`).
- **Statistical Rigor & Calibration:** Cluster-weighted (CW) firing rates, CW-F1, exact CW-AUPRC, paired cluster-level `t`-tests (for residue concepts) and Welch cluster-level `t`-tests (for protein concepts) with Benjamini-Hochberg FDR across all `32,768 × 36 = 1,179,648` tests (`q < 0.01`), plus cluster-level shuffled-label negative-control calibration.

### 3. Quantitative Results

#### A. Dictionary-Wide Overview (`seed137_32k_statistical_atlas.csv`)
- **Activity & Spatial Scope (`32,768` latents; `0` dead, `0` NaN firing rates):** `30,687` `local_1aa` (`≤2` active residues/firing protein), `2,001` `local_motif` (`3–15` residues), `79` `domain_span` (`16–80` residues), `1` `global_sequence`.
- **Anti-Triviality & Clade Confounders:** `53` latents flagged `is_trivial_aa_or_pos = true` (raw single-AA proteome detectors or `0–2` AA terminal-offset spikes; context-specific catalytic 1-AA latents such as `His57` and `Ser195` cleanly preserved with `dominant_aa_cw_f1 <= 0.063`). `66` latents flagged `is_clade_confounded = true`.
- **Cross-Seed Decoder Universality (exact `32,768 × 32,768` vs `seeds 42 & 256`):** Mean `min_cross_seed_cos = 0.5522`; **`18,293 / 32,768` (`55.8%`)** latents achieve `min_cos >= 0.50` across all 3 seeds.
- **Statistical Support & Shuffled-Label Null Calibration:** `590` latents statistically supported at `CW-F1 >= 0.30, q < 0.01` (non-clade). Cluster-level shuffled-label negative control produced **`0 / 1,179,648` false positives (`FDR = 0.000000 < 0.01`)**.

#### B. Learned vs. Matched Control Concept Discovery (`stage1_learned_vs_random_concept_count.csv`)

| Dictionary (`32,768-D, TopK=32`) | Unique Non-Clade Bio Concepts (`F1 ≥ 0.30, q < 0.01`) | Unique Residue Concepts (`/25`) | Residue Concepts at `F1 ≥ 0.50` (`/25`) | Mean Best Residue CW-F1 | **Mean Best Residue CW-AUPRC** | Shuffled Null FDR |
|---|---:|---:|---:|---:|---:|---:|
| **`m2a_s1a10_seed137` (Learned ID)** | **`23 / 30`** | **`19 / 25`** | **`9 / 25`** | **`0.4789`** | **`0.4299`** (`+53.9%` vs Rand) | `0.000000` |
| `trial_140_ood_benign` (OOD Benign) | `22 / 30` | `18 / 25` | `6 / 25` | `0.4062` | `0.2963` | `0.000000` |
| `random_32k_s1a10_norm_seed1001` (Control) | `20 / 30` | `15 / 25` | `4 / 25` | `0.3636` | `0.2793` | `0.000000` |

#### C. Key Biochemical Landmark Recovery (`m2a_s1a10_seed137` vs Controls)

| Biochemical Landmark (`[2:-2]` Residues) | Top `seed 137` Latent | Offset vs Ser195 (AA) | `seed 137` CW-F1 / **CW-AUPRC** | `Random 32K` CW-F1 / AUPRC | `Trial 140` CW-F1 / AUPRC | `seed 137` `min_cos` (`s42/256`) |
|---|---|---:|---:|---:|---:|---:|
| **S1A Catalytic `His57`** | `z[26068]` / `z[23839]` | `-140.0` | `0.931` / `0.887` (`z[23839]`: `0.919` / **`0.968`**) | `0.829` / `0.795` | `0.801` / `0.708` | `0.655` / `0.700` |
| **S1A Catalytic `Asp102`** *(new discovery)* | `z[23728]` | `-94.0` | **`0.491` / `0.786`** | `0.420` / `0.261` | `0.301` / `0.107` | `0.873` |
| **S1A Catalytic `Ser195`** | `z[14459]` | `0.0` | **`0.869` / `0.960`** | `0.746` / `0.668` | `0.519` / `0.460` | `0.863` |
| **S1A Oxyanion Hole (`Gly193/Asp194`)** | `z[31870]` / `z[22583]` | `-1.0` / `-2.0` | **`0.575` / `0.454`** (`z[22583]`: `0.508`) | `0.375` / `0.235` | `0.313` / `0.120` | `0.514` / `0.933` |
| **S1A Disulfide `Cys42–58`** | `z[1001]` / `z[6761]` / `z[16590]` | `-139.0` | **`0.661` / `0.501`** (`z[6761]` `OR=794×`) | `0.664` / `0.502` | `0.657` / `0.494` | `0.594` / `0.683` / `0.994` |
| **S1A Disulfide `Cys168–182`** | `z[11083]` / `z[28597]` | `-29.0` / `-38.0` | **`0.618` / `0.612`** | `0.495` / `0.294` | `0.475` / `0.266` | `0.816` / `0.709` |
| **S1A Disulfide `Cys191–220`** | `z[26019]` | `-4.0` | **`0.618` / `0.500`** | `0.447` / `0.354` | `0.434` / `0.301` | `0.682` |
| **S1-Pocket `Asp189/Ser189`** *(recovered only by ID SAE!)* | `z[4021]` | `-6.0` | **`0.453` / `0.342`** (`RECOVERED`) | `0.255` / `0.089` (missed) | `0.175` / `0.074` (missed) | `0.410` |
| **S1-Pocket `Val213`** | `z[6413]` | `+14.0` | **`0.553` / `0.721`** | `0.456` / `0.329` | `0.340` / `0.183` | `0.865` |
| **S1-Pocket `SWG216`** | `z[24678]` / `z[28803]` | `+17.0` / `+16.0` | **`0.638` / `0.518`** | `0.403` / `0.290` | `0.412` / `0.215` | `0.378` / `0.886` |
| **S1-Pocket `PGVYTKV` Wall (`+26–32`)** | `z[30789]` / `z[24707]` | `+30.0` / `+31.0` | `0.440` (`z[24707]`: `0.254`, `q=1.4e-72`) | `0.331` / `0.228` | `0.370` / `0.228` | `0.382` / `0.641` |
| **S8 Convergent Triad `Asp32`** *(Trial 140 advantage)* | `z[10801]` | — (S8 only) | `0.655` / `0.495` | `0.593` / `0.437` | **`0.864` / `0.819`** | `0.849` |
| **S8 Convergent Triad `His64`** | `z[31266]` | — (S8 only) | **`0.491` / `0.481`** | `0.363` / `0.235` | `0.389` / `0.427` | `0.484` |
| **S8 Convergent Triad `Ser221`** | `z[31731]` | — (S8 only) | `0.478` / **`0.393`** | `0.441` / `0.364` | **`0.494`** / `0.352` | `0.340` |
| **General UniProt `ft_signal` / `ft_transmem`** | `z[29646]` / `z[16200]` | — | `0.462` / **`0.319`** (`RECOVERED`) | `0.263` / `0.131` (missed) | **`0.551`** / `0.253` | — |

#### D. Stage 2 Queue Discipline & Provisional Milestone 4 Steering Tiers
- **Bounded Stage 2 LLM Queue (`protease_highlight_candidates.csv`):** **`361` latents** (strictly within `[200, 500]`; **`0` trivial latents**): **`146`** `stage2_tierA_verified_landmark` + **`215`** `stage2_tierB_unexplained_local_protease` (including highly cross-seed-universal unexplained S1A `local_1aa` latents such as `z[26071]` at `Ser195 - 50` [`S`, `min_cos = 0.904`, `96.6%` S1A vs `2.1%` BG], `z[2390]` at `Ser195 - 27` [`S`, `IQR = 2`, `min_cos = 0.846`], `z[13091]` at `-121` [`D`, `min_cos = 0.877`], and `z[19307]` at `-57` [`G`, `min_cos = 0.763`]).
- **Provisional Milestone 4 Steering Tiers:** **`18`** `Tier1_prime_steering_candidate` (all `local_1aa`/`local_motif`, `min_cos >= 0.63`, `tok_fire_rate_bg < 0.0006`, `OR = 69–794×`, verified residue landmark `F1 >= 0.45, q < 10^-25`, spanning `His57`, `Ser195`, `Gly193` oxyanion hole, all 3 S1A disulfides, `Val213`, and `SWG216`), **`885`** `Tier2_secondary_or_circuit`, and `31,865` `Tier3_observational`.

### 4. Stage 1 → Stage 2 Exit Gate Audit (`stage1_gate_audit.json`)

| Exit Gate Criterion | Requirement | Observed Result | Status |
|---|---|---|---|
| **1. Full-Dictionary Integrity** | `32,768` rows, `0` NaN firing rates, `0` reserved leakage, `4/4` known `seed 137` Tier-1 anchors recovered at expected `Ser195` offsets & `q < 0.01` | `32,768` rows, `0` NaN, `reserved_files_opened = false`; `Ser195 z[14459]` (`0.0`, `q=0`), `His57 z[23839]` (`-140.0`, `q=0`), `Val213 z[6413]` (`+14.0`, `q=8.6e-116`), `PGVYTKV z[24707]` (`+31.0`, `q=1.4e-72`) | **PASS** |
| **2. Positive-Control & Learned-Over-Random Calibration** | `His57 z[23839]` & `Ser195 z[14459]` rank top-5 on `ft_act_site` (`q < 0.01`), shuffled-label null FDR `< 1%`, `seed 137` > `Random 32K` unique bio concepts | `His57` rank **#1** (`q=2.0e-106`), `Ser195` rank **#4** (`q=1.2e-104`); shuffled null FDR = **`0.000000`** (`0/1.18M`); `23` vs `20` unique bio concepts (`19` vs `15` residue; `+53.9%` mean residue CW-AUPRC) | **PASS** |
| **3. Anti-Triviality Funnel Discipline** | `0` `is_trivial_aa_or_pos` latents in Stage 2 queue; queue size in `[200, 500]` | **`0`** trivial in queue; queue size = **`361`** (`146` verified + `215` unexplained local) | **PASS** |
| **4. Held-Out Split Readiness** | Milestone 3B prospective cohort (`660` seqs) strictly disjoint (`0%` 70%-ID MMseqs2 overlap) from Stage 1 discovery / Stage 2 prompt pool | **`0`** accession, **`0`** exact-seq, **`0`** MMseqs2 70%-ID hits (`110` overlapping Dec 22 external S8 seqs excluded pre-profiling) | **PASS** |
| **5. Verification & Explicit Approval** | Focused + full CPU regression suite pass, `git diff --check` clean, explicit user approval before Stage 2 | `214 passed, 0 failed, 0 skipped`, `git diff --check` clean; **Stage 2 NOT RUN — awaiting explicit user approval** | **PASS (Gated)** |

### 5. Preserved Negative Findings & Limitations
1. **OOD Trial 140 outperforms `m2a_s1a10_seed137` on S8 `Asp32` and `ft_signal`:** Because `Trial 140` was trained on `100%` benign non-S1A sequences (giving slightly higher S8 subtilisin and general signal-peptide share than `90%` benign in `m2a_s1a10`), `Trial 140` achieves higher best CW-F1/AUPRC on `s8_catalytic_asp32` (`0.864 / 0.819` vs `0.655 / 0.495`) and `ft_signal` (`0.551 / 0.428` vs `0.462 / 0.356`). Conversely, `m2a_s1a10_seed137` achieves massive gains across every S1A catalytic, oxyanion, disulfide, and S1-pocket landmark (`+0.30` to `+0.68` CW-AUPRC).
2. **Audit correction on `PGVY228` span (`z[24707]`):** On the initial run using a strict 4-AA `PGVY` core (`+26..+29`), `z[24707]` (which peaks at `+31.0`, `dominant_peak_aa = K`, i.e., `PGVYT[K]`, 2 residues C-terminal to `Y228`) failed the `q < 0.01` check (`CW-F1 = 0.027`) while `z[31322]`/`z[25706]` hit the 4-AA `PGVY` core directly. Extending the `s1a_pocket_pgvy228` concept mask to the canonical 7-AA `PGVYTKV` β12 S1-pocket wall (`Pro225–Val231`, `+26..+32`) resolved the span truncation cleanly (`z[24707]` `q = 1.39e-72`, `z[30789]` `F1 = 0.440`), while documenting that `z[24707]` specifically anchors the `PGVY+2` (`Lys230`) C-terminal flank.
3. **Unexplained local protease latents remain unlabelled until Stage 2:** `215` highly selective, cross-seed-universal local protease latents (`e.g., z[26071]` at `-50`, `z[2390]` at `-27`, `z[13091]` at `-121`, `z[19307]` at `-57`) do not match any of the `25` structured UniProt/landmark masks and require Stage 2 contrastive sequence/structure inspection or LLM auto-interpretation to determine whether they encode conserved β-barrel structural scaffolds, surface loops, calcium/substrate exosites, or proenzyme motifs.

### 6. Code, Artifacts, Figures & Tests
- **Code:** [`analysis/interpretability/protease_feature_atlas.py`](../analysis/interpretability/protease_feature_atlas.py), [`experiments/biological_feature_discovery/run_protease_feature_atlas_stage1.py`](../experiments/biological_feature_discovery/run_protease_feature_atlas_stage1.py), [`analysis/visualization/protease_feature_atlas_figures.py`](../analysis/visualization/protease_feature_atlas_figures.py), [`tests/test_protease_feature_atlas.py`](../tests/test_protease_feature_atlas.py).
- **Canonical summaries:** [`results/summaries/protease_feature_atlas/`](../results/summaries/protease_feature_atlas/) (`seed137_32k_statistical_atlas.csv`, `stage1_learned_vs_random_concept_count.csv`, `protease_highlight_candidates.csv`, `stage1_gate_audit.json`, `README.md`).
- **300-DPI PNG figures:** [`01_seed137_32k_atlas_and_control_discovery.png`](../figures/protease_feature_atlas/01_seed137_32k_atlas_and_control_discovery.png), [`02_s1a_and_s8_biochemical_landmark_map.png`](../figures/protease_feature_atlas/02_s1a_and_s8_biochemical_landmark_map.png) (registered in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv), `116` total PNGs).
- **Recommended Next Step (Awaiting Explicit User Approval):** Approve **Stage 2** (Contrastive LLM Auto-Interpretation on the bounded `361`-latent queue with strict held-out verification on the zero-overlap Milestone 3B cohort) OR proceed directly to **Milestone 4 (`Gate F`)** localized additive causal interventions using the `18` statistically verified Tier-1 landmarks.


---

## Step 0 (Secret/CI Hardening), Lean Stage 1B (Multi-Scale BG + S1A Ontology & 3-Seed Held-Out Validation) & Stage 2 (Contrastive Gemini Neon Auto-Interpretation) — `COMPLETE`

### 1. Step 0 — Secret Hardening & GitHub Actions CI Fix (`COMPLETE`)
- **Secret Hardening:** Added `.env.*`, `*.env`, and `GEMINI_API_KEY.env` to [`.gitignore`](../.gitignore). Verified `git check-ignore -v GEMINI_API_KEY.env` matches `.gitignore:32` and `git ls-files GEMINI_API_KEY.env` is empty. All Gemini API calls load the key exclusively into memory via `x-goog-api-key` HTTP headers and never print, echo, or persist key material.
- **GitHub Actions CI Fix:** Added the local-fixture skip guard (`topk_sae/sweeps/optuna_20261209/data/data_manifest.json`) to `tests/test_multiobjective_sweep.py::test_initialize_exports_frozen_input_manifest` (the single failing test on CI run `51593702049` of `f11692d`). Verified `17 passed` locally and clean skip on fixture-free CI.

### 2. Lean Stage 1B — Multi-Scale Ontology, 4-Quantile Calibration, 3-Seed & Held-Out M3B Validation (`COMPLETE`)

#### A. Methodology & Compute
- **Hardware & Provenance:** `coltrane.egr.duke.edu`, `CUDA_VISIBLE_DEVICES=5` (`NVIDIA L40S`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, verified idle `0 MiB` pre-run), ~`10m 57s` GPU 5 profiling across all `5` 32K dictionaries (`m2a_s1a10` seeds `137, 42, 256`, `Random 32K 10% norm`, `Frozen Trial 140`) + `45s` UniProtKB `Release 2026_04` batch fetch for the `13` expanded multi-scale fields (`ft_carbohyd`, `ft_mod_res`, `ft_zn_fing`, `ft_dna_bind`, `ft_motif`, `ft_repeat`, `ft_coiled`, `ft_compbias`, `ft_helix`, `ft_strand`, `ft_turn`, `xref_interpro`, `xref_prosite`) across `8,022` discovery and `660` Milestone 3B held-out accessions.
- **Expanded Multi-Scale Concept Matrix (`178` total concepts = `172` non-clade + `6` clades; `76` residue/span + `102` protein):**
  - **Residue (`32` concepts):** S1A/S8 catalytic/oxyanion/disulfide/pocket landmarks, ligand-typed UniProt binding (`ATP`, `Ca2+`, `Zn2+`, `Mg2+`, `SAM`, `GTP/AMP`, `NAD/FAD`, `Fe/heme`, `metal_any`, `nucleotide_any`), PTMs (`ft_carbohyd`, `ft_mod_res`), and UniProt secondary structure (`ft_helix`, `ft_strand`, `ft_turn`).
  - **Motif (`45` concepts):** UniProt `ft_motif`, `ft_repeat`, `ft_compbias`, `ft_zn_fing`, `ft_dna_bind`, `ft_signal`, `ft_propep`, `s1a_motif_gdsggp`, `SWG216`, `PGVYTKV`, and `35` individual PROSITE IDs (`>= 10` clusters).
  - **Domain (`90` concepts):** `29` individual named `Domain [FT]` residue spans (`>= 10` clusters, e.g., `GPCR`, `RRM`, `Ig-like`, `RING-type`, `Homeobox`, `bHLH`, `Nuclear receptor`, `TNFR-Cys`, `Nudix hydrolase`, `Peptidase S1/S8`), `58` individual `InterPro` IDs (`>= 20` clusters), `ft_transmem`, `ft_coiled`, `ft_domain`.
  - **Protein Function (`5` concepts):** `S1A vs BG`, `S1A vs S8`, `S8 vs BG`, `Trypsin vs Chymotrypsin`, `Basic vs Hydrophobic S1`.
- **4-Quantile Activation Calibration & Zero-Overlap M3B Validation:** Every `(latent, concept)` pair was calibrated across `z > 0`, `z >= 0.25 * max`, `z >= 0.50 * max`, and `z >= 0.75 * max` on discovery (`8,022` seqs), tested under full-family cluster-level BH-FDR (`178 × 32,768 = 5,832,704` tests, `q < 0.01`), and then re-scored **with zero re-selection or threshold re-tuning** on the `0%` 70%-ID overlap Milestone 3B Swiss-Prot cohort (`660` seqs, `493` clusters; `118` evaluable concepts).

#### B. Quantitative Results (`stage1b_multiscale_concept_discovery.csv`, `stage1b_3seed_functional_reproducibility.csv`, `stage1b_gate_audit.json`)

| Dictionary (`32,768-D, TopK=32`) | Unique Non-Clade Discovered (`/172`) | Residue (`/32`) | Motif (`/45`) | **Domain (`/90`)** | Global (`/5`) | Mean Best F1 (vs `z>0` Gain) | **M3B Held-Out Confirmed** (Mean F1) | Shuffled Null FDR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m2a_s1a10_seed137` (Lead ID)** | **`126`** | `13` | `35` | **`73`** | `5` | `0.562` (`+0.256`) | **`52 / 83`** (`0.693`) | `0.000000` |
| **`m2a_s1a10_seed42` (ID)** | **`127`** | `15` | `36` | **`71`** | `5` | `0.564` (`+0.258`) | **`51 / 83`** (`0.691`) | `0.000000` |
| **`m2a_s1a10_seed256` (ID)** | **`125`** | `15` | `34` | **`71`** | `5` | `0.562` (`+0.256`) | **`60 / 85`** (`0.708`) | `0.000000` |
| `trial_140_ood_benign` (OOD) | `120` | `14` | `33` | `68` | `5` | `0.538` (`+0.241`) | `53 / 83` (`0.671`) | `0.000000` |
| `random_32k_s1a10_norm_seed1001` | `100` | `12` | `31` | **`52`** | `5` | `0.415` (`+0.193`) | **`41 / 71`** (`0.625`) | `0.000000` |

- **Background Coverage Breakthrough (186× jump):** Explaining individual named domains, InterPro/PROSITE IDs, ligands, and secondary structure lifted **background-dominant specific coverage from `0.16%` (`24`) to `29.75%` (`4,397 / 14,780`)**, **S1A-enriched coverage to `89.7%` (`157 / 175`)**, **S8-enriched coverage to `84.2%` (`945 / 1,122`)**, and **total specific dictionary coverage to `8,936 / 32,768` (`27.3%`)** (including `100%` of universal BG `domain_span` latents!).
- **Non-Protease Background Domains Crushed Random 32K:** `GPCR` (`0.81` vs `0.35`), `P/Homo B` (`0.72` vs `0.14`), `RRM` (`0.70` vs `0.29`), `Ig-like` (`0.66` vs `0.27`), `TNFR-Cys` (`0.62` vs `0.23`), `Nuclear receptor` (`0.60` vs `0.23`), `RING-type` (`0.53` vs `0.20`), `bHLH` (`0.49` vs `0.18`), `Homeobox` (`0.36` vs `0.11`).
- **3-Seed Functional Reproducibility:** **`119 / 126` (`94.4%`)** of concepts recovered by `seed 137` replicate across **all 3 independent seeds (`42, 137, 256`)**, and **`75`** concepts match across **exact 3-seed geometric decoder partners**!
- **Stage 1B Pre-Flight Gate:** **PASSED (`stage1b_preflight_passed = true`)** — `0.000000` shuffled-null FDR, `seed 137` (`126`) > `Random 32K` (`100`), `GEMINI_API_KEY.env` git-ignored/untracked, live model resolved to `models/gemini-4-neon`.

### 3. Stage 2 — Contrastive Gemini Neon Auto-Interpretation & Blinded M3B Held-Out Simulation (`COMPLETE`)

#### A. Mandatory 5-Latent Blinded Dry Run (`stage2_dry_run_audit.json`)
- Stripped ALL UniProt/landmark context from `His57 z[23839]`, `Ser195 z[14459]`, and `Val213 z[6413]`, plus tested `2` universal unexplained BG latents (`z[20560]`, `z[16332]`):
  - Blinded `z[23839]` → `'S1A catalytic triad histidine (VLTAAHC)'` (M3B sim `r = 0.9958, F1 = 1.0, AUROC = 1.0`)
  - Blinded `z[14459]` → `'S1A catalytic serine nucleophile (GDSGGP)'` (M3B sim `r = 0.9985, F1 = 1.0, AUROC = 1.0`)
  - Blinded `z[6413]` → `'S1A protease S1-pocket Val213 (G[I/V]VSWG)'` (recovered exact `Val213` blinded; M3B sim `r = 0.240, AUROC = 0.667` reflecting the Milestone 3B loop-shift effect)
  - Unexplained BG `z[20560]` → `'Beta-strand C-terminal polar exit residue'` (`r = 0.9824, F1 = 1.0, AUROC = 1.0`)
  - Unexplained BG `z[16332]` → `'TPR helix B conserved alanine (A20)'` (`r = 0.9049, rho = 0.935, AUROC = 1.0`)
- Dry-run spend: **`\$0.2182`** (`\$0.04364/latent`) → projected full run **`\$20.55`** (`<< \$45.00` circuit breaker).

#### B. Full Stage 2 Results & Blinded M3B Verification (`stage2_api_spend_manifest.json`, `seed137_protease_and_bg_atlas_annotated.csv`)
- **Model, Throughput & API Spend:** `models/gemini-4-neon` (`thinkingLevel: "LOW"`, `maxOutputTokens: 4096`, strict JSON schema, checkpointed every `25` latents, `0` failed latents), `1,554.33s` wall time, **`942` API calls** (`1,267,113` prompt tokens, `151,917` output tokens, `1,337,709` thought tokens), conservative estimated spend **`\$25.5122`** (plus `\$0.2182` dry run = `\$25.73`, safely under `\$45.00` circuit breaker and `\$50.00` hard cap; zero key material anywhere).

| Stage 2 Evaluation Cohort (`0%` 70%-ID Overlap M3B Held-Out) | Evaluated (`n`) | Held-Out Verified (`r ≥ 0.40, AUROC ≥ 0.75`) | Mean Pearson `r` (Median) | Mean Binary F1 | Mean AUROC |
|---|---:|---:|---:|---:|---:|
| **Blinded Positive-Control Landmarks** | `16` | **`12 / 16` (`75.0%`)** | **`0.7251`** (`0.8638`) | `0.8116` | **`0.8845`** |
| **Background Unexplained Universal (`135` 1-AA + `90` Motif)** | `225` | **`166 / 225` (`73.8%`)** | **`0.6163`** (`0.7208`) | `0.7120` | **`0.8190`** |
| **Protease Combined (`16` Pos Ctrl + `190` Unexplained Local)** | `206` | **`85 / 206` (`41.3%`)** | **`0.3634`** (`0.4323`) | `0.5227` | **`0.6695`** |
| **All Matched Stage 2 Latents** | **`431`** | **`251 / 431` (`58.2%`)** | **`0.4955`** (`0.6149`) | `0.6215` | **`0.7476`** |
| **Shuffled-Description Negative Control (Mismatched Pairs)** | `80` | — | **`-0.0033`** | `0.1267` | **`0.4887`** |
| **Matched vs. Shuffled Mann-Whitney U `p`-value** | — | — | **`1.54 × 10⁻¹⁸`** | — | — |

- **Notable Newly Discovered LLM-Verified Mechanisms (`r > 0.96, AUROC = 1.0`):**
  - *Protease:* `z[20723]` `'Peptidase S8 catalytic histidine (HGT) motif'` (`r = 0.996`), `z[25566]` `'S8 peptidase catalytic Asp motif glycine (DTG)'` (`r = 0.993`), `z[6752]` `'S8 subtilisin catalytic-loop conserved aspartate (D[ST]G[ILV]D)'` (`r = 0.982`), `z[14513]` `'Beta-strand-to-turn cap residue (P/CT-preceded)'` (`r = 0.994`), `z[29635]` `'Small GTPase G3 and caspase catalytic motifs'` (`r = 0.969, min_cos = 0.873`).
  - *Background:* `'Transmembrane helix hydrophobic aliphatic core'` (`r = 0.989`), `z[2583]` `'Acidic residues in coiled-coil alpha-helices'` (`r = 0.988`), `z[20560]` `'Beta-strand C-terminal polar exit residue'` (`r = 0.982`), `z[16332]` `'TPR helix B conserved alanine (A20)'` (`r = 0.905`), `z[14410]` `'Polysemantic metal-binding and metazoan functional motifs'` (`r = 0.984, min_cos = 0.947`).
- **Final Unified Atlas & Milestone 4 Tier-1 Steering Menu:** **`9,175 / 32,768` (`28.0%`)** of dictionary latents are now verified (`8,924` `statistically_verified`, `239` `llm_verified_heldout`, `12` `statistically_and_llm_verified`; `176` `provisional_unverified`), producing **`447` ranked `Tier1_prime_steering_candidate`** latents in [`milestone4_tier1_steering_menu.csv`](../results/summaries/protease_feature_atlas/milestone4_tier1_steering_menu.csv) (all `local_1aa`/`local_motif`, non-trivial, non-clade, `tok_fire_rate_bg < 0.001`, `min_cross_seed_cos >= 0.50`, verified).

### 4. Preserved Limitations & Negative Findings
1. **Unexplained Protease Latents Verified at Lower Rate (`41.3%`) than Unexplained BG (`73.8%`):** Because Stage 1B already explained `89.7%` (`157/175`) of S1A-enriched latents statistically, the remaining `190` unexplained local protease latents included subtler, harder-to-verbalize protease fold/loop features and longer-Swiss-Prot loop-shifted anchors (consistent with Milestone 3B's `Val213`/`PGVY` finding), whereas unexplained universal BG latents captured crisp universal structural motifs (`73.8%` held-out verified).
2. **Remaining Unannotated Tail (`23,417 / 32,768`):** The remaining `71.5%` of dictionary slots are mostly low-frequency or fine-grained local 1-AA/motif background features outside our `178` structured concepts and `431`-latent LLM budget; full 32K LLM coverage is unnecessary for Milestone 4 protease steering.
3. **Protected Artifacts & Guardrails:** All `9/9` protected artifacts verified SHA-256 unchanged pre/post-run; `368`-protein reserved confirmation cohort never opened; no causal interventions executed (`Gate F` remains `NOT RUN`).

### 5. Artifacts, Figures, Tests & Next Gate
- **New/Updated Code:** [`analysis/interpretability/multiscale_atlas_and_llm.py`](../analysis/interpretability/multiscale_atlas_and_llm.py), [`experiments/biological_feature_discovery/run_protease_feature_atlas_stage1b.py`](../experiments/biological_feature_discovery/run_protease_feature_atlas_stage1b.py), [`experiments/biological_feature_discovery/run_protease_feature_atlas_stage2_llm.py`](../experiments/biological_feature_discovery/run_protease_feature_atlas_stage2_llm.py), [`analysis/visualization/stage1b_stage2_atlas_figures.py`](../analysis/visualization/stage1b_stage2_atlas_figures.py), [`tests/test_protease_feature_atlas.py`](../tests/test_protease_feature_atlas.py), [`tests/test_multiobjective_sweep.py`](../tests/test_multiobjective_sweep.py).
- **Canonical Summaries:** [`results/summaries/protease_feature_atlas/`](../results/summaries/protease_feature_atlas/) (`stage1b_multiscale_concept_discovery.csv`, `stage1b_3seed_functional_reproducibility.csv`, `stage1b_gate_audit.json`, `seed137_protease_and_bg_atlas_annotated.csv`, `milestone4_tier1_steering_menu.csv`, `stage2_api_spend_manifest.json`, `README.md`).
- **300-DPI PNG Figures:** [`03_stage1b_multiscale_bg_and_s1a_ontology.png`](../figures/protease_feature_atlas/03_stage1b_multiscale_bg_and_s1a_ontology.png), [`04_stage2_llm_heldout_verification_and_steering_menu.png`](../figures/protease_feature_atlas/04_stage2_llm_heldout_verification_and_steering_menu.png) (`118` total PNGs in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv)).
- **Tests & Hygiene:** `217 passed, 0 failed, 0 skipped` local CPU regression suite (`6/6` in `tests/test_protease_feature_atlas.py`), `0` broken Markdown links, `GEMINI_API_KEY.env` git-ignored and untracked, `git diff --check` clean.
- **Recommended Next Gate (Milestone 4 — Awaiting Explicit Approval):** Launch controlled **additive causal dose-response interventions (`Gate F`)** (`h_steered = h + W_dec @ (z_steered - z)`, preserving exact `0.0` zero-delta invariance) anchored on the top verified Tier-1 steering targets (`Ser195 z[14459]`, `His57 z[23839]`/`z[26068]`, `Asp102 z[23728]`, `Val213 z[6413]`, `PGVYTK z[24707]`, `Cys191–220 z[26019]`, and `k = 8` Trypsin/Chymotrypsin circuit) with matched random-latent and S8/BG negative controls.

---

## Pre-Milestone 4 High-Priority Package — Circuit Deep-Dive, Curated 16-Latent Panel, Autoregressive Hook Harness, Impulse Logit-Lens, In-Silico DMS & 3D PDB Mapping

**Status:** **COMPLETE** (Tasks 1–6 executed on `coltrane.egr.duke.edu`, GPU 5 NVIDIA L40S `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`; `Gate F` dose-response causal steering remains **NOT RUN** pending review).

### 1. Scientific Motivation & Hypotheses
Before executing Milestone 4 (`Gate F` localized additive causal interventions), six mechanistic and engineering prerequisites remained:
1. All `14` unique `seed 137` Trypsin/Chymotrypsin & Basic/Hydrophobic S1 circuit latents plus `Gly193 z[22583]` and `SWG216 W z[28803]` had been skipped in Stage 2 LLM annotation (including two `IPR000209`-flagged circuit members, `z[6045]` and `z[9406]`).
2. The raw Tier-1 menu excluded `Asp189 z[4021]`, `Asp102 z[23728]`, and `Oxyanion Asp194 z[31870]` due to `tok_fire_rate_bg > 0.001` while admitting S8 cross-family confounders (`z[24678]`, `z[30789]`).
3. Canonical additive steering (`h_steered = h + W_dec @ (z_steered - z)`, zero decoder bias, zero normalization mean reinsertion) required a verified reusable hook harness supporting ProGen-3's KV-cache autoregressive generation loop with exact zero-delta invariance (`AGENTS.md` Invariant #5).
4. Both downstream causal sensitivity (`Layer 6 → 11` impulse logit-lens at `t+1, t+2, t+3`), upstream sequence-to-latent mutational sensitivity (in-silico DMS + Hedstrom/Craik `D189S`/S1-loop swap), and exact 3D structural proximity (`PDB 1S0Q` / `PDB 4CHA`) needed empirical characterization to guide Milestone 4 dosing and target prioritization.

### 2. Models, Provenance & Computational Resources
- **Frozen Reference Checkpoint:** `m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK=32`, full `[0..L+3]`), `results/20261224/path_b_production_retraining/m2a_s1a10_fullseq_auxk_seed137/milestone_268435456.pt` (`SHA-256: 0fb1535d3accf2827c942607554b140dc884f7bd297582d64946c19b9b15f72f`) + shared `10%` S1A / `90%` benign normalization (`42704da0...`); all `9/9` protected artifacts verified SHA-256 unchanged pre/post-run.
- **Backbone:** `Profluent-Bio/progen3-112m` (`bfloat16`, frozen).
- **Reserved Cohort Protection:** `final_cohort.csv` / `368`-protein reserved confirmation cohort never opened (`reserved_368_cohort_untouched: true`).
- **Compute & API Resources:** `CUDA_VISIBLE_DEVICES=5` (NVIDIA L40S, `0 MiB` pre-run). Task 1 wall time: `412.0s`, `gemini-4-neon` (`31` calls), conservative spend **`\$0.8334`** (`<< \$5.00` hard cap, `GEMINI_API_KEY.env` verified git-ignored/untracked). Tasks 2–6 GPU wall time: **`24.1s`**.

### 3. Quantitative Findings by Task

#### Task 1 — Circuit Deep-Dive (`circuit_deep_dive_annotations.csv`, `task1_circuit_deep_dive_manifest.json`)
- Evaluated all **`16`** unique targets (`8` Tryp/Chym + `8` Basic/Hyd = `14` unique + `Gly193 z[22583]` + `SWG216 W z[28803]`) with discovery-only contrastive prompts and blinded Milestone 3B held-out simulation (`0` leakage): **`10/16` held-out verified**, mean M3B **`r = 0.7234`**, mean **AUROC = `0.8920`**.
- **Headline verified latents:** `SWG216 W z[28803]` (`'S1A substrate-binding pocket Trp215 (SWG motif)'`, `r = 0.9973, F1 = 1.0, AUROC = 1.0`), `z[20077]` (`'S1A protease CAG[G/S][D/E/S/T] S1-flanking loop'`, `r = 0.9940, F1 = 1.0, AUROC = 1.0`), `Gly193 z[22583]` (`'GxxxCxG glycine in S1A and P450 loops'`, `r = 0.9753, F1 = 1.0, AUROC = 1.0`), `K188 z[13078]` (`'S1A pre-catalytic GGKDxC loop lysine (K188)'`, in BOTH circuits, `r = 0.9564, F1 = 1.0, AUROC = 1.0`), `z[29608]` (`'S1A peptidase conserved VxGWG motif valine'`, `r = 0.8274, F1 = 0.80, AUROC = 0.8889`), `z[21821]` (`'S1A protease CAG[Y/F]LEGGKD motif leucine'`, `r = 0.8096, F1 = 0.80, AUROC = 0.9028`), `z[17315]` (`'S1A NMFC motif and buried hydrophobic-aromatic sites'`, `r = 0.4364, F1 = 0.60, AUROC = 0.8333`).
- **`IPR000209` Resolution Audit:**
  - `z[6045]` (`off195 = -168`, `r = 0.8324, AUROC = 0.9583`) detects an **`S1A N-terminal PxG loop glycine`** (`s1a = 0.555, s8 = 0.552`); it matched `IPR000209` at protein level because `PxG` loops also occur in S8 subtilisins — a cross-family local loop glycine rather than an S8-specific catalytic feature.
  - `z[9406]` (`s1a = 1.000, s8 = 1.000, bg = 0.998, tok_bg = 0.0527`) is a **`Broad globular fold and loop-boundary feature`** with zero silent negatives on Milestone 3B (`M3B r = NaN`), explaining its spurious protein-level `IPR000209` correlation.

#### Task 2 — Locked Preregistered 16-Latent Causal Panel (`milestone4_curated_causal_panel.json`, `.csv`)
- **16 primary targets locked:** Core anchors (`Ser195 z[14459]`, `His57 z[23839]`, `His57-selective z[26068]`, `Gly193 z[22583]`, `Val213 z[6413]`, `SWG216 W z[28803]`, `PGVYTK z[24707]`, `Cys42–58 z[6761]`, `Cys191–220 z[26019]`) + **3 rescued targets** (`Asp102 z[23728]`, `Asp189 z[4021]`, `Oxyanion Asp194 z[31870]`) + **top 4 verified Tryp/Chym circuit latents** (`K188 z[13078]`, `VxGWG z[29608]`, `Leu184 z[21821]`, `NMFC z[17315]`).
- **Explicitly excluded S8 confounders:** `z[24678]` (`S8 subtilisin S1-binding strand`) and `z[30789]` (`S8 post-histidine hydrophobic/aromatic motif`).
- **Pre-paired controls:** Every target paired with (1) a distinct matched-BG-rate non-S1A random latent from `seed 137` (`|cos| = 0.0005–0.1301`), (2) a deterministic norm-matched orthogonal raw-space decoder direction (`|cos| ≤ 2 × 10⁻⁸`), and (3) `P00780 + M3B S8 (183) + M3B BG (318)` off-target cohorts.

#### Task 3 — Autoregressive Zero-Delta Steering Hook Harness (`analysis/steering/additive_hook.py`, `autoregressive_hook_invariants.json`)
- **Hook boundary equivalence (`layers[5]` output vs. `hidden_states[6]`):** `max_abs_diff = 0.0`.
- **Teacher-forced zero-delta (`delta_z == 0`, full `[0..L+3]`):** exact **`0.0`** max absolute logit diff on `P00760`, `P00766`, `P00780`, and reviewed benign control `O15318`.
- **KV-cache autoregressive zero-delta (`use_cache=True`, prompt `P00760[:40]`, `64` new tokens, `64` hook calls, `step_offset = 105`):** **bit-identical token IDs (`exact_token_id_match = True`)** for BOTH greedy (`do_sample=False`) AND fixed-seed sampling (`do_sample=True, seed=42, T=0.8, top_p=0.95`).

#### Task 4 — Causal-LM-Indexed Impulse Logit-Lens (`impulse_logit_lens_attribution.csv`)
- Injected `ε ∈ {+1σ, +2σ}` at firing position `t` (or aligned S1A offset when silent on `P00766`) and measured exact next-token `Δlogit(AA)` at `t+1, t+2, t+3` vs. matched-norm orthogonal control.
- **Positive upstream motif-initiator findings (`+2σ`, target vs. matched orthogonal cumulative WT `t+1 + t+2 + t+3` Δlogit):**
  - **`Gly193 z[22583]` (`P00766` at `G193`):** causally upweights **`D-S-G`** (`t+1(D) = +0.750` [top #1], `t+2(S) = +0.438`, `t+3(G) = +0.500`, sum **`+1.688`**) vs. matched orthogonal **`-2.250`** (`-0.125 / -1.281 / -0.844`).
  - **`Oxyanion Asp194 z[31870]` (`P00766` at `D194` & `P00760` at `D199`):** upweights **`S-G-G`** (`+0.281 / +0.062 / +0.062`, sum **`+0.406`** on `P00766`; **`+0.312`** on `P00760`) vs. orthogonal (`+0.156` / `-0.062`).
  - **`Val213 z[6413]` (`P00760` at `V214`):** upweights **`S-W-G`** (`+0.062 / +0.188 / +0.188`, sum **`+0.438`**) vs. orthogonal (`+0.062`).
  - **`Leu184 z[21821]` (`P00760` at `L189`):** upweights **`E-G-G`** (`+0.082 / +0.141 / +0.016`, sum **`+0.239`**) vs. orthogonal (`-0.028`).
- **Important negative / boundary finding:** On already-saturated WT trypsin (`P00760`), single-token `+2σ` impulses on **`Ser195 z[14459]`** (`t+1(G) = -0.125, t+2(G) = -0.062, t+3(P) = 0.000`, `KL_t1 = 0.0000`), **`Asp189 z[4021]`** (`t+1(S) = +0.062` vs. orthogonal `+0.250`, `KL_t1 = 0.0075`), and **`K188 z[13078]`** (`t+1(D) = 0.000`, `t+2(S) = +0.156`, `KL_t1 = 0.0000`) are weak and comparable in overall magnitude to matched orthogonal impulses (aggregate `+2σ` median `KL_t1 = 0.00033` target vs. `0.00038` orthogonal). Additionally, in `bfloat16` ProGen-3 `dMoE`, impulses that flip MoE expert routing can introduce small grouped-GEMM rounding differences (`pre_t` mean `< 0.025`, logged transparently in CSV). **Design implication for Milestone 4:** single-token `+1σ/+2σ` kicks on saturated WT prompts are too gentle; Milestone 4 must sweep calibrated multi-`σ` doses, ablation/suppression, and multi-token/autoregressive steering—and include upstream motif initiators (`Gly193`, `Asp194`, `Val213`, `Leu184`) alongside `Ser195`/`Asp189`.

#### Task 5 — In-Silico DMS + Hedstrom/Craik Specificity Swap (`insilico_dms_sensitivity.csv`)
- **Razor-sharp diagonal site-to-latent sensitivity (`P00760`, 19 mutations/site):**
  - `His57` → `z[23839]` mean `|Δz| = 1.067` (vs. `0.001–0.006` at other sites).
  - `Asp102` → `z[23728]` mean `|Δz| = 1.995` (vs. `0.0004–0.107`).
  - `Asp189` → `z[4021]` mean `|Δz| = 3.506` + causal downstream `Gly193 z[22583]` (`1.221`).
  - `Gly193` → `z[22583]` mean `|Δz| = 3.516` + causal downstream cascade `Ser195 z[14459]` (`2.087`) → `Val213 z[6413]` (`1.221`) → `SWG216 z[28803]` (`1.341`).
  - `Ser195` → `z[14459]` mean `|Δz| = 1.794` + downstream `Val213` (`1.061`) / `SWG216` (`1.227`), while upstream sites remain `≤ 0.0022`.
  - `Val213` → `z[6413]` mean `|Δz| = 2.434` + `SWG216` (`1.269`), while upstream sites remain `≤ 0.0066`.
  - **Distant solvent-exposed surface negative controls (`P00760 N120` at `27.25 Å`, `P00766 N204` at `28.84 Å`):** near-zero response (`panel_mean_abs_dz = 0.0327` on `P00760`, `0.0154` on `P00766`, **`10×–50×` below** active-site mutations).
- **Hedstrom/Craik Specificity Swap on `P00760`:**
  - `WT P00760` (`k=8` logit `+5.305`, `Asp189 z[4021] = 4.996`) → **`D189S` alone** drops `z[4021]` by `-2.418` (`2.578`) while leaving the **`k=8` Tryp/Chym circuit completely unchanged (`+5.305`, `Δ = 0.000`)**.
  - **`D189S + Loop 1 (185–195)`** (`k=8` logit `+4.468`, `Δ = -0.837`; `z[4021] = 1.515`, `Δ = -3.481`) and **`D189S + Loops 1 & 2 (full Hedstrom/Craik swap)`** (`k=8` logit `+4.479`, `Δ = -0.826`; `z[4021] = 1.544`, `Δ = -3.452`) shift the circuit ~`17%` of the way toward `WT P00766` (`+0.334`), showing both local Loop-1 mechanistic coupling AND substantial dependence of the `k=8` linear probe on distal scaffold/clade latents.

#### Task 6 — 3D Structural Mapping (`s1a_3d_structural_mapping.csv`)
- Pairwise sequence-to-PDB alignment (`P00760 ↔ PDB 1S0Q` chain A `660..882`; `P00766 ↔ PDB 4CHA` chains A/B/C) confirmed tight 3D active-site concentration for the curated `16`-latent panel: median minimum heavy-atom distance **`5.90 Å`** to `Ser195 Oγ` (`10/16 < 10 Å`) and **`9.46 Å`** to `Asp189 Cγ` (`8/16 < 10 Å`) on `1S0Q`; **`5.38 Å`** to `Ser195 Oγ` (`9/13 < 10 Å`) on `4CHA`.
- **3D Contact Audit of Sequence-Distant Circuit Latents (Honest Negative Finding):**
  - `z[13078]` (`K188`, `seq_off = -7`) sits in direct S1-pocket contact at **`4.04 Å`** from `Asp189 Cγ`, and `z[21821]` (`L184`, `seq_off = -11`) sits at **`8.76 Å`** from `Asp189 Cγ`.
  - In contrast, sequence-distant `k=8` latents **`z[6045]`** (`G44/G25`, `seq_off = -156/-170`) and **`z[16928]`** (`P36/P28`, `seq_off = -164/-167`) do **NOT** contact the S1 pocket or `Ile16–Asp194` activation salt bridge in 3D: `d(Ser195 Oγ) = 15.9–21.8 Å`, `d(pos 189) = 21.4–25.3 Å`, `d(Asp194 Cγ) = 15.3–17.4 Å`, and `d(Ile16 N) = 16.7–16.8 Å` on `4CHA`. Thus, the `k = 8` Tryp/Chym probe combines genuine S1-pocket contacts with distal N-terminal scaffold features — directly explaining why Task 5's Loop 1+2 swap shifted `k=8` by `-0.83` of `-4.97` logits.

### 4. Artifacts, Figures, Tests & Next Gate
- **New Code:** [`analysis/steering/additive_hook.py`](../analysis/steering/additive_hook.py), [`experiments/pre_milestone4/run_task1_circuit_deep_dive.py`](../experiments/pre_milestone4/run_task1_circuit_deep_dive.py), [`experiments/pre_milestone4/run_tasks2_to_6_pre_milestone4.py`](../experiments/pre_milestone4/run_tasks2_to_6_pre_milestone4.py), [`analysis/visualization/pre_milestone4_figures.py`](../analysis/visualization/pre_milestone4_figures.py), [`tests/test_pre_milestone4_package.py`](../tests/test_pre_milestone4_package.py).
- **Canonical Summaries:** [`results/summaries/pre_milestone4/`](../results/summaries/pre_milestone4/) (`circuit_deep_dive_annotations.csv`, `task1_circuit_deep_dive_manifest.json`, `milestone4_curated_causal_panel.json`/`.csv`, `autoregressive_hook_invariants.json`, `impulse_logit_lens_attribution.csv`, `insilico_dms_sensitivity.csv`, `s1a_3d_structural_mapping.csv`, `pre_milestone4_manifest.json`, `README.md`).
- **300-DPI PNG Figures:** [`01_s1a_3d_shell_and_circuit_mapping.png`](../figures/pre_milestone4/01_s1a_3d_shell_and_circuit_mapping.png), [`02_insilico_dms_and_impulse_logit_lens.png`](../figures/pre_milestone4/02_insilico_dms_and_impulse_logit_lens.png) (`120` total PNGs in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv)).
- **Next Gate (Milestone 4 `Gate F` — Awaiting Approval):** Launch localized additive dose-response causal steering and autoregressive continuation benchmarks on the locked 16-latent panel using `ProGen3AdditiveSteeringHook`, incorporating wider calibrated doses, multi-token/autoregressive steering, and upstream motif-initiator targets (`Gly193 z[22583]`, `Asp194 z[31870]`, `Val213 z[6413]`, `Leu184 z[21821]`, `K188 z[13078]`) alongside `Ser195`/`Asp189` and their pre-paired random, orthogonal, S8, and BG controls.


---

## Milestone 4 (`Gate F`) — Localized & Autoregressive Additive Causal Interventions (`PARTIAL`: C1 `PASS`, C2 `PASS`, C3 `FAIL`)

**Status:** `PARTIAL` (Execution `COMPLETE`; Criterion 1 `PASS`, Criterion 2 `PASS`, Criterion 3 `FAIL`).

### 1. Scientific Motivation & Hypothesis
Pre-Milestone 4 (`Tasks 1–6`) demonstrated that single-token `+2σ` impulses on saturated wild-type catalytic anchors (`Ser195`, `Asp189`) produce near-zero KL while upstream motif initiators (`Gly193 z[22583]`, `Asp194 z[31870]`, `Val213 z[6413]`, `Leu184 z[21821]`) shift downstream logits cleanly. Milestone 4 (`Gate F`) rigorously tests three preregistered causal regimes on the lead replicated checkpoint **`m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK = 32`, full `[0..L+3]`)** using exclusively the canonical additive steering hook ([`analysis/steering/additive_hook.py`](../analysis/steering/additive_hook.py), `h_steered = h + W_dec @ (z_steered - z)`, zero decoder bias, zero normalization mean reinsertion):
1. **Criterion 1 (Invariant Integrity):** Exact `0.0` teacher-forced zero-delta, `0.0` Layer-6 suffix equivalence (`layers[6:] -> norm -> lm_head`), and exact bit-identical KV-cache autoregressive (`use_cache=True`) token-ID reproduction.
2. **Criterion 2 (Teacher-Forced Calibrated Dose-Response & Knockout Specificity):** Sweeping explicit knockout (`z_j → 0`) and calibrated doses `α ∈ {-4, -2, -1, 0, +1, +2, +4, +6} × σ_active` (localized `[t−2..t+2]` and global `[2..L+1]`) across all `16` preregistered targets on `n = 34` cluster-independent S1A proteases (`P00760`, `P00766`, and `32` Milestone 3B reviewed S1A clusters; `Kish G_eff = 34.0`), benchmarked against pre-paired matched-BG-rate random latents, matched-norm orthogonal decoder directions, and off-target S8 subtilisin (`n = 17` clusters) and benign BG (`n = 16` clusters) cohorts via `B = 1,000` paired cluster bootstraps.
3. **Criterion 3 (Autoregressive Prefix-Completion Steering):** Truncating `12` cluster-diverse S1A proteins (`P00760`, `P00766`, `10` M3B S1A; `16` seeded completions each, `n = 192` completions/condition, `T = 0.8, top_p = 0.95, use_cache = True`) before `Gly193` (`+25 AA`, Cutpoint 1) and before pos `184` (`+40 AA`, Cutpoint 2) to test whether single-layer `±4σ` / knockout steering shifts generated `GDSGG[PA]`, `SWG`, or `D189` vs. `S/G/M/A189` rates (`Fisher's exact p < 0.01` vs. **both** unsteered baseline and matched orthogonal control) while keeping fluency intact (`|ΔFluency NLL| < 0.25`).

### 2. Provenance, Guardrails & Computational Resources
- **Hardware:** `coltrane.egr.duke.edu`, `NVIDIA L40S` (`CUDA_VISIBLE_DEVICES=5`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `36.7 GiB` free VRAM pre-launch), total wall time **`760.7s`** (`Part 1 = 410.9s` across `53,136` `B = 1` teacher-forced evaluations; `Part 2 = 321.3s` across `40` conditions × `12` proteins × `16` completions = `7,680` generated sequences + `1,920` fluency-scored sequences).
- **Batching Guardrail:** A pre-run smoke check confirmed that Megablocks `dMoE` routes across `(B * T)`, causing padded `B > 1` forward passes to diverge from `B = 1` (`max_abs_diff = 1.25–2.69`), whereas `B = 1` Layer-6 suffix execution (`forward_from_layer6`) matches full `ProGen3ForCausalLM` to **exact `0.0`**. Part 1 therefore executed strictly at `B = 1` with zero cross-protein leakage.
- **Protected Assets & Reserved Cohort:** All `9/9` protected checkpoints/normalizations passed identical SHA-256 verification pre- and post-run (`protected_artifacts_verified: true`). The 368-protein reserved confirmation cohort (`final_cohort.csv`) remained completely untouched (`0` overlap).
- **Command Executed:** `CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -u experiments/milestone4_gate_f/run_gate_f_causal_interventions.py --device cuda:0`

### 3. Quantitative Results

#### A. Criterion 1 — Invariant Integrity (`PASS`)
- Hook boundary diff: **`0.0`**.
- Teacher-forced zero-delta max abs diff: **`0.0`** on `P00760`, `P00766`, `P00780`, `O15318`.
- Layer-6 suffix vs. full model equivalence: **`0.0`** on all `4` reference proteins.
- Autoregressive KV-cache (`use_cache=True`) zero-delta: **exact token-ID match (`True`, `32` hook calls)** for both greedy and sampled (`seed = 42`) generation.

#### B. Criterion 2 — Teacher-Forced Causal Specificity (`PASS`)
Across `192` `(target × spatial_mode × dose)` matched-KL comparisons (`B = 1,000` paired cluster bootstraps across `34` S1A clusters):
- **`72` rows (`14` unique targets; `65` strictly positive-effect rows across `13` unique targets)** beat **both** matched random and matched orthogonal controls (`95% CI > 0`) at `KL_off <= 0.10` (`68` rows at `KL_off <= 0.05`).
- **`39` rows (`12` unique targets; `38` strictly positive-effect rows across `11` unique targets)** additionally satisfy **`S8 KL < S1A KL` AND `BG KL < S1A KL`**.

| Latent (`seed 137`) | Role | Mode & Dose | Target Signed Δlogit | Random Ctrl | Orth Ctrl | 95% CI Lo vs. Orth | `KL_off` (S1A) | Global KL (S1A / S8 / BG) | S8 & BG `<` S1A |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **`z[22583]`** | Oxyanion `Gly193`* | Loc. knockout | **`+0.6367`** | `0.0000` | `+0.1095` | **`+0.4230`** | `3.9e-5` | `1.52e-4 / 8.0e-5 / 1.0e-6` | **Yes (`152×` BG)** |
| **`z[26019]`** | Disulfide `Cys191–220` | Loc. knockout | **`+0.3243`** | `0.0000` | `+0.0346` | **`+0.2239`** | `3.6e-5` | `1.71e-4 / 9.0e-6 / 9.0e-6` | **Yes (`19×` both)** |
| **`z[17315]`** | Tryp/Chym circuit | Loc. knockout | **`+0.3119`** | `0.0000` | `-0.0599` | **`+0.2562`** | `2.8e-5` | `1.60e-4 / 1.3e-5 / 7.0e-6` | **Yes (`12–23×`)** |
| **`z[17315]`** | Tryp/Chym circuit | Loc. `+6σ` amp. | **`+0.5491`** | `+0.0821` | `-0.1180` | **`+0.4896`** | `1.5e-4` | `9.30e-4 / 4.98e-4 / 2.06e-4` | **Yes (bidirectional)** |
| **`z[23839]`** | Catalytic `His57` | Loc. knockout | **`+0.1684`** | `-0.0001` | `+0.0545` | **`+0.0471`** | `1.4e-4` | `2.90e-4 / 4.0e-5 / 0.0` | **Yes** |
| **`z[31870]`** | Oxyanion `Asp194`* | Loc. knockout | **`+0.1681`** | `0.0000` | `+0.1017` | **`+0.0300`** | `3.2e-5` | `4.2e-5 / 8.9e-5 / 7.0e-6` | No (`S8 > S1A`) |
| **`z[23728]`** | Catalytic `Asp102` | Loc. knockout | **`+0.1243`** | `0.0000` | `-0.0426` | **`+0.1208`** | `7.7e-5` | `1.08e-4 / 6.2e-5 / 1.4e-5` | **Yes** |
| **`z[26068]`** | Catalytic `His57` (sel.) | Loc. `+6σ` amp. | **`+0.2273`** | `-0.2927` | `-0.5472` | **`+0.5632`** | `3.4e-3` | `4.33e-3 / 3.19e-3 / 9.57e-4` | **Yes** |
| `z[4021]` | S1-Pocket `Asp189` | Loc. knockout | `+0.0686` | `0.0000` | `+0.0798` | `-0.0437` | `3.2e-5` | `7.4e-5 / 2.1e-5 / 4.0e-6` | Yes (fails orth CI) |
| `z[14459]` | Catalytic `Ser195` | Loc. knockout | `+0.0094` | `0.0000` | `+0.0106` | `-0.0359` | `2.9e-5` | `4.2e-5 / 4.5e-5 / 0.0` | No (saturated anchor) |
| `z[28803]` | S1-Pocket `SWG216` W | Loc. knockout | `+0.0050` | `0.0000` | `+0.0715` | `-0.1004` | `3.1e-5` | `4.3e-5 / 5.0e-6 / 0.0` | Yes (saturated anchor) |

#### C. Criterion 3 — Autoregressive Prefix-Completion Steering (`FAIL` — `0` Passing Hits)
- **Fluency & Safety:** Across all `40` autoregressive conditions (`7,680` completions), fluency remained completely intact (`max |ΔFluency NLL| = 0.0217 << 0.25`, `max degenerate_rate = 1.04%`).
- **Cutpoint 1 (before `Gly193`, `+25 AA`, `n = 192`/condition):** Baseline `GDSGG[PA] = 84.4% (162/192)`, downstream `SWG = 57.3% (110/192)`. The strongest sub-threshold directional shift was **`Gly193 z[22583] -4σ`**, which reduced `GDSGG[PA]` to **`74.0% (142/192)`** (`Fisher's exact p = 0.0166` vs. baseline, `p = 0.111` vs. matched orthogonal `81.2%`) and `SWG` to `45.8% (88/192)` (`p = 0.0319` vs. baseline; exploratory `+2σ` vs. `-4σ` `SWG`: `63.0%` vs. `45.8%`, `p = 0.0010`). No condition crossed the preregistered `p < 0.01` threshold against both baseline and orthogonal control.
- **Cutpoint 2 (before pos `184`, `+40 AA`, `n = 192`/condition):** Baseline `D189 = 61.5% (118/192)`, `S/G/M/A189 = 17.2% (33/192)`, `GDSGG[PA] = 78.6%`, `SWG = 46.9%`. Every single-latent (`Asp189 z[4021]`, `K188 z[13078]`, `Leu184 z[21821]`) and composite `Tryp/Chym` circuit condition (`±2σ`, `±4σ`, knockout) remained non-significant (`all p > 0.07` vs. baseline; e.g., `Circuit +4σ Tryp` `D189 = 54.7%`, `p = 0.215`; `Circuit -4σ Chym` `D189 = 66.7%`, `p = 0.338`). Notably, even on unsteered Chymotrypsin (`P00766`, WT `S189`), ProGen-3 generated `D189` in `13/16` (`81.2%`) completions (and `16/16` on `P00760`), evidencing a dominant ~`180`-AA N-terminal evolutionary prefix prior that a single-layer `±4σ` perturbation (`|ΔFlu| <= 0.022`) is too weak to override.

### 4. Negative Findings, Limitations & Scientific Conclusions
1. **Honest Negative Result on Single-Layer `±4σ` Autoregressive Reprogramming:** While Layer 6 SAE features are **causally necessary** for local next-token motif readout (Criterion 2 `PASS` under teacher-forced knockout with up to `152×` S1A-vs-BG KL selectivity), single-layer `±4σ` steering during long-prefix autoregressive completion (`~180`-AA homologous S1A prefix) is **insufficient** to reliably rewrite `GDSGGP` or flip `D189 ↔ S189` (`Criterion 3 = FAIL`).
2. **Saturated Anchor vs. Upstream Initiator Asymmetry Confirmed:** Teacher-forced knockout directly separated causally active upstream/structural latents (`Gly193 z[22583]`, `Cys191–220 z[26019]`, `Tryp/Chym z[17315]`, `His57 z[23839]`, `Asp102 z[23728]`) from saturated downstream anchors (`Ser195 z[14459]`, `SWG216 z[28803]`) and anomalous high-`σ` `Cys42–58 z[6761]` (`σ_active = 7.09`, reversed knockout sign `-0.213`).
3. **Positive-Overshoot Artifact Identified:** `7/72` nominal Criterion 2 passing rows occurred at high positive dose (`+6σ`) where target Δlogit became mildly negative (`-0.12` to `-0.44`) while orthogonal/random controls collapsed much further (`-1.01` to `-2.88`); excluding these leaves **`65` strictly positive-effect rows (`13` targets)** and **`38` cohort-selective positive-effect rows (`11` targets)**.

### 5. Generated Artifacts & Verification
- **Code:** [`analysis/steering/additive_hook.py`](../analysis/steering/additive_hook.py) (`mode="knockout"` + composite raw-direction support), [`experiments/milestone4_gate_f/run_gate_f_causal_interventions.py`](../experiments/milestone4_gate_f/run_gate_f_causal_interventions.py), [`analysis/visualization/milestone4_gate_f_figures.py`](../analysis/visualization/milestone4_gate_f_figures.py), [`tests/test_milestone4_gate_f.py`](../tests/test_milestone4_gate_f.py).
- **Canonical Summaries (`results/summaries/milestone4_gate_f/`):** `gate_f_teacher_forced_dose_response.csv`, `gate_f_matched_kl_specificity.csv`, `gate_f_autoregressive_steering.csv`, `gate_f_scorecard.json`, `experiment_manifest_gate_f.json`, `README.md`.
- **300-DPI PNG Figures (`figures/milestone4_gate_f/`, visually inspected, registered in `figures/figure_manifest.csv` -> `122` total):**
  - `01_gate_f_dose_response_and_matched_kl_specificity.png`
  - `02_gate_f_autoregressive_motif_and_pocket_steering.png`
- **Recommended Next Steps (Awaiting Review):**
  1. **Higher-Dose / Shorter-Prefix / Multi-Token Autoregressive Sweep (`Gate F-AR2`):** Since `±4σ` stayed at `|ΔFlu| <= 0.022` (`<10%` of the `0.25` fluency budget), sweep calibrated higher doses (`±8σ`, `±12σ`, `±16σ`) and test shorter/ambiguous S1A prefixes (or unconditioned/minimal-prefix motif induction) to map the exact fluency-vs-controllability frontier of Layer 6 SAE steering.
  2. **Multi-Layer Steering Exploration (`L4 + L6`):** If single-layer Layer 6 hits a fluency ceiling before flipping `D189 ↔ S189`, evaluate co-steering at ProGen-3's Stage 1 S1-pocket peak (`Layer 4`, `0.807` CW-AUROC) alongside Layer 6.
