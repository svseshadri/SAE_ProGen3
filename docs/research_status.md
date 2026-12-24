# Current Research Status

## Scientific Validation Gate Summary

| Area / Gate | Status | Scope & Key Evidence |
|---|---|---|
| Architecture screening & 268.4M benign convergence | **COMPLETE** | 300 screening trials; 5 extended conventional finalists through 268.4M tokens |
| Independent initialization replication (`Gate V`) | **PASS** (completion/integrity) | 6 primary benign sparse runs (Trials 140 & 40, seeds 42/43/44, 28 milestones audited) plus 3 independent full-sequence `m2a_s1a10_fullseq_auxk` seeds (`42/137/256`, independent `data_seed = seed`, bit-identical normalization, `0` clipped steps, `100.0%` held-out utilization) |
| Reference checkpoint lock (`Gate Y`) | **PASS** | 14 locked benign checkpoints (Trials 140/40/150) verified 14/14 SHA-256 match; original seed 42 representatives preserved; pre/post SHA-256 verified untouched across Path B Stages 1–3 and Milestones 2A–2B (`7/7` protected artifacts) |
| Behavioral error & diversity characterization | **COMPLETE** | Top-10% proteins drive 51.6–53.2% of positive degradation (~10× absolute `delta_nll`); ~98% exploratory variance is protein-level; inverse-Simpson effective size declines `-13% to -18%` during recovery |
| Cross-seed correspondence (`Gate AB`) | **PARTIAL** (strong mechanistic match in M2B) | Benign Trials 140/40 validated geometrically with bounded 32-protein activation coverage (70.8–87.2% unassessable). In Milestone 2B (`m2a_s1a10_fullseq_auxk`, seeds `42/137/256`), dictionary-wide 512-latent mean max cos is `0.592–0.597` vs null `p99 = 0.142–0.146`; catalytic Ser (`cos = 0.86–0.88`, `ρ = 0.94–0.97`, `99.0–99.2%` exact peak AA), catalytic His (`98.1–98.6%` exact peak AA), and `Val213 (+14)` (`cos = 0.87–0.93`, `ρ = 0.93–0.96`, `93.0–96.0%` exact peak AA) replicate strongly across all 3 seeds, while `k=1` Tryp/Chym shows compositional degeneracy (`seed 42` vs `137/256`) |
| Behavior-aware methodology (`Gate Z`) | **PARTIAL** | Special-token MSE asymmetry, post-step/tangent projection, bf16 layout drift, and gradient-ratio bounds identified; standalone synthetic benchmark reproduces `-28.8%` KL (`8/8` datasets), while public `load_digits` fails under imbalanced `8.1×` fallback (`2/5` splits); no ProGen-3 behavior-aware training yet |
| OOD Trial 140 observational interpretability (Stages 1–3) | **COMPLETE** | Equalized 5-fold cluster-CV benchmarks across curation-matched (`6,170` seqs) and S8 hard-negative (`5,021` seqs) cohorts vs 5-seed Random 32K, benign PCA-384, and Native ProGen-3; OOD Trial 140 wins `<1%` BG natural `z > 0` F1 (`+0.307`) and dimensionality (`~1.5×` Random), but loses to Random 32K on 1-AA catalytic His/Ser (`0.688/0.428` vs `0.759/0.560`) and fails S1-pocket specificity (`0.49–0.70`) |
| Path B Stage 1: Multi-layer ProGen-3 probing (`L0–L10`) | **COMPLETE** | 11-layer scan shows S1-pocket linear-probe specificity peaks at mid-layers `L4–L6` (`L4 = 0.807`, `L6 = 0.769` Tryp/Chym; `L6 = 0.794` Basic/Hyd), refuting deeper-layer emergence; 1-AA catalytic His/Ser saturates at `0.993` CW-AUPRC at `L6` (single native neurons only `0.373`/`0.167`) |
| Path B Stage 2: In-distribution Layer 6 SAE training | **COMPLETE** (exploratory, 1-seed) | `id_mixed_s1a70_l6_32k_k32` (`L6`, `32K`, `TopK=32`, `seed=42`, `[2:-2]` residues, `268.4M` tokens) eliminates S1A degradation (`-0.38%` ΔNLL, `KL = 0.0233`, `Top-1 = 79.6%`, `EV = 96.2%`), but regresses benign fidelity (`+11.63%` ΔNLL, val util `67.5%`) and exhibits severe `[BOS, 1, 2, EOS]` full-sequence fragility (`+33.66%` benign ΔNLL) |
| Path B Stage 3: Head-to-head H2 interpretability (`Gate AA`) | **PARTIAL** (replicated across 3 seeds in M2B; independent bio confirmation pending) | Single ID SAE latents isolate 1-AA catalytic His (`0.954` Stage 2 → `0.972 ± 0.004` M2B 3-seed) and Ser (`0.872` Stage 2 → `0.972 ± 0.007` M2B 3-seed), decisively beating dual-norm 5-seed Random 32K (`0.751` / `0.580`); `k = 8` Tryp/Chym max-pool reaches `0.801 ± 0.006` CW-AUROC (`3/3 ≥ 0.78`, `> L6 probe 0.769`) via S1-wall latents. Independent prospective biological confirmation still pending (`EC G_eff = 8.8–9.9`) |
| Path B Milestones 2A–2B: Full-sequence `[0..L+3]` AuxK retraining & 3-seed replication | **COMPLETE** | `m2a_s1a10_fullseq_auxk` (`10%` S1A / `90%` benign CLM, full `[0..L+3]`, Layer 6, `32K`, `TopK=32`, AuxK, `268.4M` tokens) across `seeds 42, 137, 256` achieves `5.439% ± 0.139 pp` benign ΔNLL (`3/3` beating Trial 140 `5.630%`, `≤0.005 pp` special-token drift), `-0.316% ± 0.016 pp` S1A ΔNLL (`KL = 0.02880 ± 0.00009`, `13.25×` drop), and `100.00% ± 0.00%` held-out utilization (`0.00%` dead) |
| Independent confirmation (`Gate W`) | **NOT RUN** (ready for Milestone 3) | Reserved 368-protein behavioral confirmation cohort (`726` sequences) remains completely untouched (`reserved_368_files_opened = false`) |
| Production qualification (`Gate Q`) | **BLOCKED** | `0/6` benign sparse references and `0/3` `m2a_s1a10_fullseq_auxk` seeds (`5.44%` benign ΔNLL, `KL = 0.133`, `Top-1 = 77.1%`) pass the original strict benign targets (`<5%` NLL / `<=0.05` KL / `>=85%` Top-1), though `m2a_s1a10_fullseq_auxk` resolves S1A fidelity, full-sequence safety, utilization, and 3-seed stability |
| Causal promotion (`Gate F`) | **BLOCKED** | No causal ablation, inference-time steering, or functional protein-generation claims established; gated on `Gate W` and prospective biological confirmation |

## Source-of-Truth Authority Order

1. Canonical generated numerical artifacts in [`results/summaries/`](../results/summaries/).
2. Producing code in [`analysis/`](../analysis/), [`experiments/`](../experiments/), [`topk_sae/`](../topk_sae/), and [`scripts/`](../scripts/).
3. Immutable daily reports in [`project_reports/`](../project_reports/) (most recent first, then historical [`PROJECT_STATUS.md`](../project_reports/PROJECT_STATUS.md)).

## Chronological Research Reports (Immutable Archive)

- [`PROJECT_STATUS.md`](../project_reports/PROJECT_STATUS.md) — Initial project baseline
- [`PROJECT_UPDATE_120926.md`](../project_reports/PROJECT_UPDATE_120926.md) — Layer-index/scoring corrections, baseline fidelity, and feature atlas
- [`PROJECT_UPDATE_121016.md`](../project_reports/PROJECT_UPDATE_121016.md) — Benign corpus preparation and architecture-screening preflight (filename preserved verbatim)
- [`PROJECT_UPDATE_121126.md`](../project_reports/PROJECT_UPDATE_121126.md) — Finalist convergence trajectories (`67M` / `134M`) and stopping criteria
- [`PROJECT_UPDATE_121326.md`](../project_reports/PROJECT_UPDATE_121326.md) — `268M` conventional finalists, independent initialization replication, and cross-seed geometry/activation pilot
- [`PROJECT_UPDATE_122226.md`](../project_reports/PROJECT_UPDATE_122226.md) — Reproducibility audit, behavioral error concentration, effective diversity, standalone non-biological benchmarks, Trial 140 observational feature discovery, and OOD incremental interpretability Stages 1–3
- [`PROJECT_UPDATE_122326.md`](../project_reports/PROJECT_UPDATE_122326.md) — Path B Stage 1 (11-layer ProGen-3 probing), Stage 2 (Layer 6 in-distribution mixed-corpus SAE training & paired fidelity), and Stage 3 (head-to-head H2 interpretability benchmark & biochemical S1-pocket wall inspection)
- [`PROJECT_UPDATE_122426.md`](../project_reports/PROJECT_UPDATE_122426.md) — Path B Milestone 2A (`5%` vs `10%` S1A full-sequence `[0..L+3]` AuxK screen), Step 0 CI fix, and Milestone 2B (3-seed replication `42/137/256` & cross-seed mechanistic correspondence)

Historical `repo_layout.txt` is retained byte-for-byte for provenance. See [`docs/consolidation_handoff.md`](consolidation_handoff.md) for the separate unmerged December 13 documentation worktree.
