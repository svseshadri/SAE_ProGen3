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
