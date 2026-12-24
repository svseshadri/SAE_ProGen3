# Sparse Autoencoders for Mechanistic Interpretability of ProGen-3

## Overview

We investigate sparse autoencoder (SAE) representations of frozen autoregressive protein-language-model activations (ProGen-3 112M, primarily hidden tuple index 6), spanning predictive behavioral fidelity, dictionary formation, cross-seed stability, equalized observational interpretability benchmarks, multi-layer probing, in-distribution protease SAE discovery, and independent behavioral (`Gate W`) and prospective biological confirmation. Strict absolute production thresholds (`Gate Q`) remain unmet on benign proteins, and causal control / functional protein generation (`Gate F`) have **not** yet been executed.

## Main Scientific Findings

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

### 6. Path B: Multi-layer probing & in-distribution Layer 6 protease SAE (Stages 1–3)

- **11-layer ProGen-3 scan (Stage 1):** Scanning all layers `L0–L10` showed within-S1A S1-pocket linear-probe specificity peaks at **mid-layers `L4–L6`** (`L4 = 0.807`, `L6 = 0.769` Trypsin vs. Chymotrypsin; `L6 = 0.794` Basic vs. Hydrophobic S1) rather than deeper layers (`L8–L10`), while exact 1-AA catalytic His/Ser probes saturate at `0.993` CW-AUPRC at `L6` (far above single native neurons at `0.373` / `0.167`).
- **In-distribution mixed-corpus SAE training (Stage 2):** Training `id_mixed_s1a70_l6_32k_k32` (`L6`, `32K`, `TopK=32`, `seed=42`, `268.4M` `[2:-2]` residue tokens from `s1a70_train`) **eliminated S1A behavioral degradation** under `[2:-2]` patching (`+16.07% → -0.38%` relative ΔNLL, `KL 0.3816 → 0.0233` [`16.3×` drop], `Top-1 37.4% → 79.6%`, `EV 82.8% → 96.2%`). However, it introduced two production blockers: **benign fidelity regressed** (`+5.64% → +11.63%` ΔNLL, `KL 0.1335 → 0.1892`, val utilization `67.5%`) and **full-sequence `[0..L+3]` patching exploded** (`+33.66%` benign ΔNLL) because `[BOS, 1, 2, EOS]` tokens were excluded during training.
- **Head-to-head H2 interpretability breakthrough (Stage 3 — `PARTIALLY SUPPORTED`):**
  - **Exact 1-AA catalytic localization:** Single ID SAE latents (`z[5959]` for His; `z[16301]` for Ser, `5/5` folds) achieve **`0.9536` CW-AUPRC** (`96.1%` of L6 probe ceiling, `0.966` natural `z > 0` F1) and **`0.8716` CW-AUPRC** (`87.7%` of L6 probe ceiling, `0.819` natural F1), crushing dual-normalization 5-seed Random 32K by `+0.195` to `+0.310` CW-AUPRC.
  - **Compositional S1-pocket wall circuits:** While single (`k = 1`) S1-pocket separation remains modest, an **`8`-latent ID SAE circuit reaches `0.8214` CW-AUROC** (`SW = 0.911`) on Trypsin vs. Chymotrypsin — exceeding Stage 1's full 384-D Layer 6 linear probe (`0.7685`) — driven by sharp **S1-pocket wall latents** (`z[14657]`, `98.6%` peak at `SWG216 +19`; `z[2024]`, `97.5%` peak at `PGVY228 +29`). Only `0.0–2.3%` of top-10 peaks hit `Asp189/Ser189` (`-6`), and broad 6-/12-AA PROSITE spans still favor Native/PCA.
  - **Sparse specificity & functional dimensionality:** Dual-normalization 5-seed Random 32K revealed that most of the `<1%` BG natural `z > 0` F1 increase over Trial 140 (`0.734 → 0.951`) is normalization-driven (`Random` jumped `0.427 → 0.928`), while ID learning expanded the qualifying `<1%` BG repertoire by **`30×–870×`** (`12,201` vs `14` latents) and boosted high-specificity functional `eRank` by **`4.25×`** (`67.99` across `127` latents vs `15.99` / `17` in Trial 140).
- **Production full-sequence AuxK retraining & 3-seed replication (Milestones 2A–2B — `COMPLETE`):**
  - Mixing **`10%` S1A + `90%` Trial 140 benign CLM** over full `[0..L+3]` tokens (including `[BOS, 1, 2, EOS]`) with AuxK dead-latent loss (`m2a_s1a10_fullseq_auxk`, Layer 6, `32K`, `TopK=32`, `268.4M` tokens) across **3 independent seeds (`42, 137, 256`)** eliminated both Stage 2 production blockers: full-sequence benign ΔNLL dropped to **`5.439% ± 0.139 pp`** (`3/3` seeds beating frozen Trial 140's `5.630%`, with `≤0.005 pp` special-token drift), S1A KL dropped **`13.25×`** (`0.3816 → 0.02880 ± 0.00009`, ΔNLL `-0.316% ± 0.016 pp`), and held-out `s1a70_test` utilization reached **`100.00% ± 0.00%`** (`0.00%` dead).
  - Across all 3 seeds, single latents sharpen exact 1-AA catalytic localization to **`0.9723 ± 0.0037` CW-AUPRC (His)** and **`0.9715 ± 0.0073` CW-AUPRC (Ser)** (`97.9%` / `97.8%` of L6 384-D probe ceiling), `k = 8` max-pool Trypsin vs Chymotrypsin reaches **`0.8006 ± 0.0059` CW-AUROC** (`3/3` seeds `≥ 0.78`), and cross-seed mechanistic correspondence confirms **`99.0–99.2%`** exact peak-AA agreement on catalytic Ser (`cos = 0.86–0.88`, `ρ = 0.94–0.97`), **`98.1–98.6%`** on catalytic His, and **`93.0–96.0%`** on S1-pocket `Val213 (+14)` (`cos = 0.87–0.93`, `ρ = 0.93–0.96`; random-pair `p99 ≈ 0.14`), while single-latent (`k = 1`) Tryp/Chym selection exhibits compositional degeneracy across seeds (`seed 42` vs `137/256`).
- **Independent Behavioral (`Gate W`) & Prospective Biological Confirmation (Milestones 3A–3B — `COMPLETE`):**
  - **One-shot `Gate W` (`368` reserved clusters / `726` sequences, `B = 2,000` cluster bootstraps):** `m2a_s1a10_fullseq_auxk` confirms **`5.954% ± 0.187 pp`** CW Rel ΔNLL (`6.007%` on `726` seqs) vs Frozen Trial 140's `6.293%` (`6.335%`), passing `3/3` pre-registered non-inferiority, `3/3` point-estimate superiority (`-0.339 pp`), `2/3` strict paired CI superiority (`seeds 42, 137`), special-token invariance (`max |full − res| = 0.0081 pp`), `99.993–100.00%` reserved utilization, and exact `0.0` identity/zero-delta invariants (strict `<5.0%` Gate Q target remains unmet).
  - **Prospective `0%` 70%-ID overlap biological confirmation (`ZERO` feature re-selection or probe refitting):** On newly fetched reviewed Swiss-Prot proteases (`159` S1A / `92` clu, `183` S8 / `88` clu, `318` length-matched BG / `|SMD_len| = 0.031`), frozen Milestone 2B latents confirm **`0.989 ± 0.015`** (His, `99.3%` exact peak AA, `100%` given firing) and **`0.816 ± 0.012`** (Ser, `91.0%` given firing) CW-AUPRC (crushing Trial 140 `0.618/0.306` and 5-seed Random `0.563/0.387`) and **`0.930 ± 0.038`** (vs BG) / **`0.939 ± 0.034`** (vs S8) `<1%` BG natural `z>0` CW-F1 (where Trial 140 and Random collapsed to `0.494`/`0.510` vs BG). On the segregated `IPR001314`-verified UniProtKB EC panel (`0%` 70%-ID overlap, `G_eff = 190.5–197.0`), discovery-frozen `k = 8` circuits reach **`0.741 ± 0.058`** (Tryp/Chym, `seed 137 = 0.756`, `seed 256 = 0.788`) and **`0.739 ± 0.023`** (Basic/Hyd), beating Trial 140 (`0.580`/`0.549`) on `3/3` seeds (`95%` CI `> 0`).

- **Pre-Milestone 4 Protease & Background Feature Atlas — Stages 1, 1B & 2 (`COMPLETE`):**
  - **Multi-Scale BG + S1A Statistical Atlas (Stages 1 & 1B):** Expanding from `36` protease-focused concepts to `178` multi-scale concepts (named `Domain [FT]`, `InterPro`, `PROSITE`, ligand-typed binding, secondary structure, PTMs, S1A/S8 landmarks) with 4-quantile activation calibration (`+0.256` mean F1 gain) across all `3` seeds (`42, 137, 256`) and controls jumped background-dominant specific coverage from `0.16%` to **`29.75%`** (`4,397/14,780`), S1A to **`89.7%`** (`157/175`), and S8 to **`84.2%`** (`945/1,122`) at **`0.000000`** shuffled-null FDR (`5.83M` tests). `seed 137` recovers **`126/172`** unique non-clade concepts (`119` in `3/3` seeds, `75` exact 3-seed partner matches; `52/83` confirmed out-of-sample on Milestone 3B) vs **`100/172`** (`41/71` confirmed) for `Random 32K (10% norm)`.
  - **Contrastive Gemini Neon Auto-Interpretation & Blinded M3B Verification (Stage 2):** Annotated `431` non-trivial cross-seed-universal latents (`16` blinded positive-control landmarks, `190` unexplained local protease, `225` unexplained BG) using `gemini-4-neon` (`942` API calls, conservative spend `\$25.51 <= \$50.00`). Blinded Milestone 3B held-out simulation achieved mean **`r = 0.4955`** (blinded positive controls **`0.7251`**, unexplained BG **`0.6163`** [`73.8%` verified], protease **`0.3634`**) vs **`r = -0.0033`** for the `80`-pair shuffled-description negative control (**`MWU p = 1.54e-18`**), bringing total verified dictionary coverage to **`9,175 / 32,768` (`28.0%`)** and exporting a ranked **`447`-latent `milestone4_tier1_steering_menu.csv`**.

![Milestone 3B prospective bio confirmation](figures/independent_confirmation/02_prospective_bio_confirmation_frozen_latents.png)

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

## Repository Navigation

- [`analysis/`](analysis/): Reusable analytical library organized by function (`fidelity/`, `dictionary/`, `interpretability/`, `statistics/`, `visualization/`).
- [`experiments/`](experiments/): Experiment orchestration pipelines organized by scientific purpose (`architecture_screening/`, `training_convergence/`, `behavioral_fidelity/`, `independent_replication/`, `biological_feature_discovery/`, `incremental_interpretability/`, `path_b_id_protease_sae/`, `standalone_benchmarks/`, `exploratory_notebooks/`).
- [`topk_sae/`](topk_sae/): Top-K, BatchTopK, and JumpReLU SAE models, in-distribution training utilities, indexed activation cache, and frozen sweep runners.
- [`scripts/`](scripts/): Standalone evaluation, reconstruction, and launch scripts.
- [`figures/`](figures/): `118` 300-DPI PNG-only research figures organized by topic (`behavioral_fidelity/`, `dictionary_quality/`, `feature_reproducibility/`, `architecture_screening/`, `training_convergence/`, `standalone_benchmarks/`, `biological_feature_discovery/`, `trial_140_incremental_value/`, `path_b_id_protease_sae/`, `path_b_production_retraining/`, `independent_confirmation/`, `protease_feature_atlas/`), indexed in [`figures/figure_manifest.csv`](figures/figure_manifest.csv).
- [`results/summaries/`](results/summaries/): Compact canonical CSV/JSON summaries organized by scientific topic.
- [`tests/`](tests/): CPU regression and scientific-invariant test suite (`217` tests).
- [`project_reports/`](project_reports/): Immutable chronological research log.

## Reproducibility

From the repository root using the verified Python environment:

```bash
# Run full CPU regression & scientific-invariant suite (217 tests locally)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" \
    /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra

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

## Current Limitations

- **Strict production qualification (`Gate Q`) remains BLOCKED:** `0/6` replicated benign sparse references and `0/3` `m2a_s1a10_fullseq_auxk` seeds (`5.95%` reserved `Gate W` / `5.44%` internal benign ΔNLL, `KL = 0.139` / `0.133`, `Top-1 = 76.3%` / `77.1%`) satisfy the original strict absolute benign targets (`<5%` NLL, `<=0.05` KL, `>=85%` Top-1), although `m2a_s1a10_fullseq_auxk` passes one-shot `Gate W` non-inferiority (`3/3` seeds) and superiority (`2/3` strict CI) vs Trial 140 while eliminating S1A degradation (`-0.316%` ΔNLL, `KL = 0.0288`).
- **Prospective EC review-status caveat & loop-shifted pocket offsets:** `100%` of reviewed Swiss-Prot `EC 3.4.21.4/35/1/36` entries (`150–600` AA) fell within `>=70%` ID of `s1a70_{train,val,test}`, so the `0%`-overlap prospective EC confirmation (`G_eff = 190.5–197.0`) relies on explicitly segregated `IPR001314`-verified UniProtKB/TrEMBL entries; additionally, longer Swiss-Prot S1A enzymes (`396 AA` mean) shift `Val213`/`PGVY` peak offsets from `+14/+31` to `+15/+35` due to loop insertions.
- **Causal promotion (`Gate F`) is NOT RUN:** No causal ablation, inference-time steering, or functional protein generation claims are yet supported.

## Detailed Documentation

- [`docs/research_status.md`](docs/research_status.md) — Scientific gate statuses and chronological report index
- [`docs/methodology.md`](docs/methodology.md) — Backbone, intervention, metric, and statistical definitions
- [`docs/results_index.md`](docs/results_index.md) — Topic-organized figure and canonical summary index (`118` PNGs)
- [`docs/reproducibility.md`](docs/reproducibility.md) — Environment, reproduction commands, and provenance limits
- [`docs/repository_layout.md`](docs/repository_layout.md) — Module map, file taxonomy, and compatibility exceptions

Sri Seshadri / Romero Lab
