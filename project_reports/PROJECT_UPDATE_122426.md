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
