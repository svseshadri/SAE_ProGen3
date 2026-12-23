# Project Update — December 22, 2026
## Sprint 7: Behavior-Aware Training and Biological Interpretability

### Retrospective evidence review — PARTIAL

Host timestamp 2026-12-22T14:00:27.710630-05:00. At entry, main and local origin/main both pointed to 43297025e47a08d485726a553783a7168391c9b5. Git status was clean. The documentation worktree remains separate. Git diff --check passed.

### Executive summary

The internal validation results show a reproducible trade-off across the three tested initializations. Trial 140 reduced mean relative NLL degradation by 0.994 percentage points compared with trial 40. Its final training-corpus utilization was 7.69 percentage points lower. Neither sparse configuration met the strict below-5% target in any run.

### Evidence and limitations

Recomputed with Python csv and statistics.mean and statistics.stdev from [per-seed results](../results/summaries/sprint6b_independent_replication/final_seed_metrics.csv), grouping relative_delta_nll_pct and final_training_corpus_dictionary_utilization by trial. Each row represents 268,435,456 activation exposures and 256 validation proteins. Seeds 42, 43 and 44 share data order and validation data. SD measures initialization variability only.

| Trial | Mean relative NLL increase | Sample SD (percentage points) | Mean utilization | Production qualified |
|---|---:|---:|---:|---:|
| 140 | 5.618% | 0.055 | 91.44% | 0/3 |
| 40 | 6.612% | 0.037 | 99.13% | 0/3 |

### [Inherited validation gates](../results/summaries/sprint6b_independent_replication/scientific_validation_gates.csv)

| Gates | Status | Scope |
|---|---|---|
| V, Y | PASS | Historical replication audit and reference lock |
| Z, AA | PARTIAL | Execution differences and incomplete annotation evidence |
| W | NOT RUN | Independent confirmation |
| Q, F | BLOCKED | Production qualification and causal promotion |

### Execution record

Milestone 1 PARTIAL. Repository and aggregate checks only. Checkpoint hashes, resources and dataset fingerprints were not reverified. Milestones 2–4 and cross-seed biological assessment NOT RUN. No new training, tests, figures or experimental measurements. Reserved outcomes were untouched. This review supplies no new evidence on objective efficacy or biological interpretation. For lab presentation retain the internal-validation designation and report the three-seed spread alongside the means.

### Historical reference integrity follow-up

Recorded 2026-12-22T14:04:31.396570-05:00. The resubmitted brief matched the previous text after normalizing line endings. Local main and origin/main both resolved to `43297025e47a08d485726a553783a7168391c9b5`. The only visible change at entry was this report.

Streamed SHA-256 over the available historical reference files. 14 matched, 0 were missing and 0 differed across 14 expected files. This covers latest and evaluation checkpoints for trials 140 and 40 at seeds 42, 43 and 44, and both files for the dense trial 150 diagnostic. [Reference integrity audit](../results/20261222/sprint7a/manifests/reference_integrity.json)

The saved dense diagnostic measured 4.527% sequence-weighted NLL degradation with an exploratory bootstrap interval of 3.590–5.546% and mean L0 of 63.83. Production qualification remains blocked.

The existing environment reported Python 3.10.20, PyTorch 2.5.1+cu124, NumPy 2.2.6 and pytest 9.1.1. The workspace filesystem reported 2.0 TiB available. The hardware query enumerated eight L40S GPUs. This review used no GPU allocation.

Milestone 1 remains PARTIAL. The stored checkpoint identities were checked at the file level. Live activation equivalence and dataset fingerprints were outside this review. The methodology pilot, efficacy comparison, annotation benchmark and feature atlas were not run. Scientific gates retain their inherited status. The reserved confirmation data remained untouched.

### Dataset manifest and normalization integrity

Both local files, `data_manifest.json` and `normalization.pt`, match the SHA-256 values recorded for all six locked sparse references. This check covers the manifest and normalization file bytes. It did not rehash every underlying cache payload, load the model, or access the reserved confirmation cohort. The prior checkpoint audit and scientific gate statuses remain in effect.


---

## Sprint 7A CPU-Only Reproducibility Audit, Methodological Reviews, and Qualification-Gaps Figure

Recorded 2026-12-22T15:01-05:00 (session window ~14:51–15:02 EST, ~11 minutes wall time). At entry, `main` and `origin/main` both pointed to `77367c7` (`initial project report 12/22`, one commit after `4329702` `12/22 diagnostics`), working tree was clean, and the `progen3/` submodule was clean at `5c8c88c10b369a8c3044e11d586266f68dfca0bf`. All work in this session executed strictly on **CPU** (`CUDA_VISIBLE_DEVICES=""`) in `/home/svs25/.conda/envs/sae/bin/python` (Python 3.10.20, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, pytest `9.1.1`) with `PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages"`. No locked checkpoints, historical hardware configs, historical reports, or reserved confirmation outcomes (`final`, 368 proteins) were modified or evaluated.

### Activity Status Summary

| Activity | Status | Scope / Reason |
|---|---|---|
| Milestone 1 — CPU read-only reproducibility, manifest, cache-metadata & test audit | **COMPLETE** (CPU portion) / **PARTIAL** (overall Milestone 1) | All file hashes, partition metadata, cache stat/meta checks, normalization tensors, source reconciliation, historical metric cross-checks, and 163 CPU tests pass. Live GPU ProGen-3 backbone fingerprint and cached-vs-live activation equivalence remain **PARTIAL** pending explicit GPU UUID authorization. |
| Milestone 2 — General behavior-aware SAE numerical correctness audit & standalone benchmark proposal | **COMPLETE** (audit & proposal) / **NOT RUN** (benchmark execution) | Five concrete numerical correctness issues identified from code and Sprint 6A artifacts; standalone unrelated-benign benchmark designed and awaiting authorization before any GPU compute. |
| Milestone 3 — Observational interpretability readiness audit | **COMPLETE** (readiness audit) / **BLOCKED** (feature-concept association & localization) | Supported vs unsupported claims mapped quantitatively; zero InterPro families reach >=10 clusters in both selection and internal evaluation; no vetted explicit-negative or residue-localization contract exists; matched native/PCA/random baselines not run. |
| Milestone 4 — Lab-meeting figure verification & Qualification Gaps figure | **COMPLETE** | All 6 Sprint 6B figures verified bit-identically (PNG) on CPU; new vector PDF + 300-DPI PNG Qualification Gaps figure generated directly from canonical CSVs and visually verified. |
| Independent confirmation (Gate W) / Production (Gate Q) / Causal promotion (Gate F) | **NOT RUN** (W) / **BLOCKED** (Q, F) | Reserved 368-protein confirmation outcomes remain untouched; 0/6 sparse references pass behavioral production targets; no causal/functional claims authorized. |

---

### 1. Milestone 1 — Remaining CPU Reproducibility Audit (`PARTIAL` overall; CPU portion `COMPLETE`)

**Research motivation:** Complete every non-GPU verification item in Milestone 1 without repeating the already-completed 14-checkpoint SHA-256 audit (`results/20261222/sprint7a/manifests/reference_integrity.json`) or top-level `data_manifest.json`/`normalization.pt` hash checks.

**Methodology & Provenance:** Executed read-only Python verification (`0.21s` wall time) against `results/20261210/sprint4/data/data_manifest.json`, `results/summaries/sprint6b_independent_replication/replicated_reference_manifest.json`, canonical Sprint 6B/6A summary CSVs, and `IndexedActivationCache` (non-final partitions only). Output saved to [`results/20261222/sprint7a/manifests/reproducibility_audit.json`](../results/20261222/sprint7a/manifests/reproducibility_audit.json).

**Actual results:**
- **Partition cohort & index hashes (`data_manifest.json`):** 4/4 partitions (`train`: 5,136 seqs / 2,620 clusters / 1,361,206 residues; `development`: 183 / 183 / 47,947; `validation`: 256 / 256 / 67,783; `final`: 368 / 368 / 96,996) match their recorded `cohort_sha256`, `index_sha256`, sequence counts, cluster counts, and residue sums. (`final` was audited at the CSV hash and metadata-count level only; zero activations or model outcomes were loaded.)
- **Policy & catalog provenance:** `policy_sha256` matches `results/20261210/sprint4/data/eligibility_policy.json` (`8026ac64...`); `eligibility_catalog_sha256` matches `results/20261210/sprint4/interpro_entry_list.tsv` (`5b01a290...`).
- **Cached activation fingerprints (`cache_fingerprints`, 9/9 MATCH):**
  - All 6 large binary/tensor files (`s1a70_{train,val,test}_layer6_raw.pt` and `s1a70_{train,val,test}_acts.f16.bin`) match recorded byte sizes and `mtime_ns` exactly per the manifest contract.
  - All 3 memmap metadata files (`s1a70_{train,val,test}_acts.meta.json`) match recorded SHA-256 hashes, byte sizes, and `mtime_ns`, confirming `hidden_index=6`, `model_name="Profluent-Bio/progen3-112m"`, `dtype="float16"`, `d=384` (shapes `[10271296, 384]`, `[2238702, 384]`, `[2134528, 384]`).
  - CPU `IndexedActivationCache` spot-checks on `train`, `development`, and `validation` confirm exact indexed token counts (`1,381,750` / `48,679` / `68,807`) and finite residue activation slices.
- **Normalization provenance (`normalization.pt`):** Loaded on CPU: `input_mean` and `input_std` have shape `[384]`, dtype `torch.float32`, 100% finite, `fit_partition="train"`, `n_tokens=1,381,750`, and `index_sha256` matching `train_index.csv` (`18d7eaab...`).
- **Frozen source & replication manifest reconciliation (`replicated_reference_manifest.json`):**
  - `frozen_replication_manifest_sha256` (`311c7cb7...`) matches both `results/20261213/sprint6a/replication_preparation/replication_manifest.json` and `results/summaries/sprint6a_conventional_final/replication_manifest.json`.
  - Across all 22 files in `original_frozen_source_sha256`: **21/22 MATCH** byte-for-byte; **1/22 DIFFERS** (`topk_sae/sweeps/independent_replication.py`: expected `790de88d...`, actual `468d92cb...`), which matches the documented post-campaign `source_accounting_correction` adding cumulative inactivity accounting.
- **Historical evaluation cross-consistency:** Max absolute difference = `0.0` across `relative_delta_nll_pct`, `kl_base_to_patched`, `top1_agreement`, `explained_variance`, `mean_l0`, and `final_training_corpus_dictionary_utilization` between (a) `final_seed_metrics.csv` and `seed_checkpoint_metrics.csv` at 268,435,456 tokens, (b) `replicated_reference_manifest.json` dense Trial 150 metrics and `results/summaries/sprint6a_conventional_final/checkpoint_metrics.csv`, (c) `production_qualification.csv` (0 mismatches), and (d) `between_seed_summary.csv` at 268.4M (0 mismatches).

**GPU Availability & Authorization Discrepancy (Documented Without Modifying Historical Configs):**
- Host: `coltrane.egr.duke.edu`; no active Slurm/PBS/LSF scheduler environment variables (`direct execution`).
- Observed `nvidia-smi` occupancy at 2026-12-22 14:52 EST:
  - GPUs 0–3: **occupied** by other users (`VLLM::EngineCore` 42,334 MiB on GPU 0; `VLLM::Worker_TP0/TP1` 41,030 MiB each on GPUs 1–2; `devant/bin/python` 15,610 MiB on GPU 3).
  - GPUs 4, 5, 6, 7 (NVIDIA L40S, 46,068 MiB each): **idle** (0 MiB used, 0% utilization, zero compute processes).
- **Explicit configuration discrepancy:**
  1. Currently exposed shell environment: `CUDA_VISIBLE_DEVICES=5` → physical **GPU 5** (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, idle).
  2. Historical hardware helper default (`topk_sae/sweeps/hardware.py`, unmodified): `APPROVED_UUID` → physical **GPU 4** (`GPU-b7d60129-3c7c-be12-1d8b-000380b07136`, idle).
  3. Sprint 6A/6B scripts (`analysis/sprint6a_methodology.py`, `analysis/sprint6a_batching.py`, `analysis/sprint6b_geometry.py`, unmodified): explicit `authorized_uuid` → physical **GPU 7** (`GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c`, idle).
- **Outstanding GPU-dependent Milestone 1 prerequisites (reason Milestone 1 stays `PARTIAL`):**
  1. Authorize a specific idle physical GPU UUID for Sprint 7A.
  2. Load frozen ProGen-3 112M (`revision=006a4f9bde532c0813d7b7d52838b24f9f3adfb1`, `local_files_only=True`, bf16) and verify `backbone_fingerprint == 88fa87ffbca6a5da6975f0dc424da661d4251733339f6b247711617437a02162`.
  3. Verify live tuple-index-6 activation equivalence against cached memmaps on a bounded non-final probe cohort (`cache_probe_cohort.csv` / development subset) and confirm live identity-patch logit diff == `0.0` for a locked checkpoint.

---

### 2. General Behavior-Aware SAE Methodology Review & Standalone Benchmark Proposal (`COMPLETE` audit/proposal; execution `NOT RUN`)

**Research motivation:** Gate Z remains `PARTIAL` after Sprint 6A/6B, while all 6 conventional MSE-only sparse references fail every behavioral production target (NLL 5.56–6.65% vs `<5%`, KL 0.133–0.141 vs `<=0.05`, Top-1 76.5–77.4% vs `>=85%`) despite passing explained variance (`95.47–95.70% >= 95%`). Before authorizing any behavior-aware (KL-augmented) training, every numerical correctness confound in the existing implementation must be isolated.

**Code & Validation Artifacts Audited:** `analysis/sprint5_behavior_aware.py`, `topk_sae/sweeps/methodology.py`, `analysis/sprint6a_methodology.py`, `analysis/sprint6a_batching.py`, `topk_sae/models/train_topk_sae.py`, `topk_sae/models/screening_sae.py`, `scripts/evaluate_reconstruction.py`, `results/20261211/sprint5/behavior_aware_feasibility/feasibility.json`, and `results/summaries/sprint6a_methodological_validation/{methodology_validation.json,methodology_steps.csv,fixed_weight_batching_result.json,fixed_weight_layout_differences.csv}`.

**Substantive Unresolved Numerical Correctness Issues Identified:**
1. **Execution-layout non-invariance without padding (bf16 + Top-K amplification):** In `fixed_weight_layout_differences.csv`, duplicating a single 181-residue protein into batch size 2 (`equal_length_duplicate`, zero padding, fixed weights, `0.0` same-layout repeat drift) produces `native_hidden_max_abs = 8.0` (relative L2 `0.00928`), which Top-K support flips amplify to `reconstructed_hidden_relative_L2 = 0.1540` (15.4%) and `patched_logits_max_abs = 48.75` (vs `0.5234` native). Batched and serial (`batch_size=1`) passes are therefore **not** numerically interchangeable; layout must remain fixed (`serial` single-sequence with exact residue-weighted gradient accumulation) across all compared conditions.
2. **Special-token supervision asymmetry in `objective_components()` (newly identified confound):** In `analysis/sprint6a_methodology.py:42`, `rec = out['x_hat'] * std + mean` replaces **all** CLM positions `0 .. L+3` (`<bos>`, `1`, residues `2..L+1`, `2`, `<eos>`). However, `topk_sae/sweeps/methodology.py:23` computes `mse` exclusively on `mask` (`2..L+1`), providing **zero MSE gradient** on `<bos>` (`0`) and `term1` (`1`). Meanwhile, `aligned_kl()` slices `logits[:, :-1]` at `mask[:, 1:]` (logit indices `1..L`), so `KL` directly depends on the reconstructed hidden states at positions `0` and `1` (both predicting residue 1 at index 1 and feeding causal self-attention keys/values for all downstream residues). Under `MSE-only`, positions `0` and `1` receive zero supervision yet are SAE-patched at evaluation, artificially handicapping `MSE-only` relative to `MSE + λ·KL` (which *does* backpropagate KL gradients into positions `0` and `1`). Any fair matched comparison must either (a) compute MSE over all non-padding CLM tokens (`0..L+3`, matching conventional cached training) while scoring KL/NLL on valid residues (`mask[:, 1:]`), or (b) leave special tokens unpatched (`where(mask, rec, h)`) identically in both conditions.
3. **Decoder normalization timing, non-orthogonal gradients, and unnormalized checkpoints:**
   - `TopKSAE.forward()` mutates `decoder.weight.data` in-place prior to decoding; calling `decoder_step_projection(sae)` repeatedly inside evaluation loops caused `3.05e-5`–`6.10e-5` repeat drift in `sprint6a_methodology.py`.
   - `decoder_step_projection` projects columns **before** `forward`/`backward`, does **not** project radial gradient components out of `decoder.weight.grad` (`g_⊥ = g - <g, d> d`) before `AdamW` updates `m_t`/`v_t`, and interacts with `AdamW` weight decay (`wd=0.01` default in `sprint6a_methodology.py:62`) which radially shrinks unit columns prior to next-step renormalization.
   - Because projection occurs at the start of the next step rather than after `opt.step()`, saved checkpoints (`step4.pt`) store slightly off-unit-sphere decoder weights unless re-projected after `opt.step()`.
4. **Asymmetric gradient clipping and bf16 backward quantization:**
   - In `methodology_steps.csv`, `MSE_plus_KL` (`λ=0.1`) produces step-1 gradient norm `2.203` vs `0.191` for `MSE_only` (**11.5× larger**), triggering `clip_grad_norm_(1.0)` on 3/8 steps (`2.203`, `1.254`, `1.056`) vs 0/8 steps for `MSE_only` (`0.130–0.191`). Global norm clipping therefore throttles the MSE gradient whenever KL spikes, confounding objective attribution unless gradient norms per component are logged and `λ`/clipping policies are controlled.
   - `scripts/evaluate_reconstruction.py:280` casts float32 `replacement_hidden` to `bfloat16` inside `forward_with_replaced_hidden_state()`, quantizing KL-path gradients to 7-bit mantissa precision while MSE gradients remain float32, and redundantly recomputes blocks `0..5` on every patched forward despite overwriting their output at `layer_idx == 5`.
5. **Checkpoint & cross-process recovery limitations:** Exact 8 vs 4+restore+4 parity (`0.0` diff) was verified only within a single GPU session over 2 sequences and relies on runtime mutation of `module.args.memory_optimized_mlp = False`. Cross-process bf16 repeatability (Gate G) and post-step normalized checkpoint invariants remain unverified.

#### Proposal: Standalone Behavior-Preservation Benchmark on Unrelated Benign Data (`PREPARED / AWAITING APPROVAL — NOT RUN`)

- **Domain separation:** Kept completely separate from any protein-design, protease, or causal-steering workflow. Uses a standalone, public, non-biological autoregressive text/sequence benchmark: **frozen GPT-2 Small (124M, fp32/bf16 toggleable) residual-stream layer 6 (`d_in=768`)** on a fixed, deterministic slice of **unrelated benign public text (WikiText-2 / TinyStories-style benign prose, locally frozen with SHA-256 manifest)**—*OR*, if staying strictly offline with zero external downloads, a **synthetic benign Markov/grammar transformer benchmark (small 6-layer causal Transformer, `d_in=256`, trained/frozen once on deterministic synthetic formal-language sequences with exact ground-truth next-token distributions)**. *(Recommendation: **synthetic formal-language Transformer** if strictly offline/zero-download is preferred, or **locally cached GPT-2 Small on benign public text** if realistic natural-language LM statistics are desired; both remain 100% independent of protein data and ProGen-3.)*
- **Experimental hypothesis ($H_1$):** Under identical architecture (TopK SAE, fixed expansion ratio and `k`), identical initialization seed, identical token-exposure schedule, identical non-padding reconstruction token scope (eliminating the special-token asymmetry above), canonical serial/fixed-batch layout, and post-step unit-norm + tangent-space decoder gradient projection, augmenting reconstruction MSE with aligned next-token KL divergence ($\mathcal{L} = \mathcal{L}_{\text{MSE}} + \lambda \mathcal{L}_{\text{KL}}$, with $\lambda$ chosen from a prespecified development-only grid $\{0, 0.03, 0.1, 0.3\}$) reduces held-out relative NLL degradation and predictive KL divergence relative to matched MSE-only ($\lambda=0$) **without** degrading final dictionary utilization below 95% or causing gradient instability.
- **Matched controls:**
  1. **Untouched native model** and **exact identity patch** (`max_abs_logit_diff == 0.0`).
  2. **Matched MSE-only control ($\lambda=0$)** sharing exact initialization, token order, optimizer (`AdamW`, `wd=0` on unit-norm decoder or orthogonalized gradient projection), layout, and exposure budget.
  3. **Precision & projection ablation (bounded preflight):** fp32 vs bf16 backbone cast check, and unprojected vs tangent-projected decoder gradients, to isolate numerical artifacts before running the main comparison.
  4. **Disjoint splits:** Training set, development set (for $\lambda$ selection only), and untouched held-out assessment set (cluster/document-disjoint; evaluated once after freezing $\lambda$).
- **Primary outcome & secondary diagnostics:**
  - *Primary:* Paired held-out relative NLL degradation (%) and `KL(native || reconstructed)` (nats/token) at matched realized `L0`, with document-level paired bootstrap 95% CIs across $\ge 3$ independent initialization seeds.
  - *Secondary:* Top-1 agreement, explained variance, NMSE, final-corpus dictionary utilization, effective activation-mass feature count ($1/\sum p_j^2$), component-wise gradient norms (`||g_MSE||`, `||g_KL||`), and clipping fraction.
- **Implementation requirements:**
  - Standalone module (e.g. `benchmarks/behavior_aware_standalone/`) isolated from `topk_sae/sweeps/` and `progen3/`.
  - Forward hook starting **after** the target layer (caching prefix states once, avoiding redundant layer `0..L-1` recomputation during patched forward).
  - Explicit post-step decoder unit-norm projection + optional tangent-space gradient projection (`g_dec -= (g_dec * w_dec).sum(0, keepdim=True) * w_dec`).
  - Full deterministic checkpoint/optimizer/RNG/data-order resume test (`N` vs `N/2 + restore + N/2 == 0.0`).
- **Estimated computational budget:** On 1 authorized idle L40S GPU (46 GiB):
  - Preflight numerical invariants + resume check: `< 3 minutes`, `< 4 GiB` VRAM.
  - Development $\lambda$-grid (4 values × 1 seed, ~2M tokens): `~15–25 minutes`, `< 8 GiB` VRAM.
  - Held-out 3-seed confirmation (MSE-only vs best $\lambda$, 3 seeds × 2 conditions = 6 runs): `~45–90 minutes` total wall time, `< 8 GiB` VRAM.
- **Prespecified stopping criteria:**
  1. Abort immediately if identity patch `max_abs_logit_diff > 0` (fp32) or `> 1e-6` (bf16), or if any parameter gradient is non-finite.
  2. Abort a $\lambda$ arm if `||g_KL|| / ||g_MSE|| > 20` persistently (>25% of steps after warmup) or if held-out dictionary utilization drops below 80% or explained variance drops below 90% on development.
  3. Do **not** escalate to ProGen-3 training unless the standalone benchmark demonstrates reproducible held-out KL/NLL improvement across all 3 seeds without dictionary collapse or numerical drift.
- **Limitations:** Results on an unrelated benign LM validate *algorithmic and numerical behavior-preservation properties* only; they do not establish ProGen-3 production readiness or biological interpretability, which still require separate authorization and ProGen-3-specific validation.

---

### 3. Observational Interpretability Readiness Audit (`COMPLETE` audit; association/localization `BLOCKED`)

**Research motivation:** Audit Gate AA and Gate AB readiness from actual code (`analysis/sprint6a_benchmark.py`, `analysis/sprint6b_geometry.py`, `analysis/sprint6b_activation.py`, `analysis/ps00134_annotation_provenance.py`) and canonical outputs (`annotation_support.csv`, `data_roles.csv`, `benchmark_protocol.json`, `annotation_states.csv`, `correspondence_categories.csv`, `activation_correspondence_summary.csv`, `cross_seed_geometry_summary.csv`, `dataset_support_and_shortfall.json`).

**Quantitative Claim-Support Audit:**

| Claim / Evidence Level | Status | Quantitative Evidence / Blocking Gap |
|---|---|---|
| Aggregate behavioral fidelity reproducibility across 3 tested seeds (fixed data order 42, internal 256-protein validation) | **SUPPORTED** (internal descriptive) | Trial 140: `5.618% ± 0.055 pp` SD, KL `0.1335`; Trial 40: `6.612% ± 0.037 pp` SD, KL `0.1405`; conditional paired advantage `-0.994 pp` (95% cluster CI `[-1.214, -0.787]`). Not external confirmation. |
| Reproducible nonmonotonic dictionary utilization recovery accompanied by activation-mass concentration | **SUPPORTED** (internal descriptive) | Gross 67M→268M reactivations: `6,593–7,088` (Trial 140, `>97%` supported `>=10` firings) and `907–1,115` (Trial 40), while inverse-Simpson effective mass falls and top-1% share rises. Activity recovery ≠ semantic recovery. |
| Cross-seed decoder geometric recurrence above isotropic/rotated/exploratory Gaussian nulls | **SUPPORTED** (geometric only) | Mean signed NN cosine `~0.538` (140) and `~0.589` (40) vs `0.20–0.21` (primary nulls) and `0.233–0.240` (exploratory coordinate-moment null); only `13.0–13.2%` (140) and `17.3–17.7%` (40) reach `cos >= 0.8`. |
| Bounded internal held-out activation correspondence on common-eligible geometric matches | **PARTIALLY SUPPORTED** (sparse support, internal only) | On 32 dev / 32 assessment reused internal proteins (`8,502`/`8,471` residues): common-eligible mean Pearson `r = 0.525–0.539` (140) and `0.511–0.527` (40) vs `0.0024–0.0034` / `0.0017–0.0025` for prevalence controls. **However**, `87.0–87.3%` of Trial 140 matches (`28,502–28,600 / 32,768`) and `70.5–70.9%` of Trial 40 matches (`11,543–11,624 / 16,384`)—including `85.2–85.4%` (140) and `77.2–77.3%` (40) of strong `cos >= 0.8` matches—are **unassessable** (`<10` firings or constant). |
| Per-InterPro-family observational feature–concept enrichment on current benign splits | **BLOCKED** | Under `data_roles.csv` (`selection`: 151 seqs / 59 families; `internal_eval`: 256 seqs / 79 families), only **1** family (`IPR001406`, n=11) reaches `>=10` clusters in selection, and **3** (`IPR006130`: 11, `IPR023940`: 11, `IPR003721`: 10) reach `>=10` in internal evaluation—yielding **0 InterPro families** with `>=10` positives in *both* selection and internal evaluation. |
| Coarser functional-group (8 regex groups) observational association | **BLOCKED** (missing negative contract & reused internal split) | 7/8 functional groups reach `>=10` positives in both selection (10–38) and internal eval (16–83; `cellular_redox` has 4 and 1). However, groups are regex-mapped from InterPro names (`eligibility_policy.json`), lack an **independently vetted explicit-negative catalog** (missing cross-ref remains `UNKNOWN`/`NaN` per `annotation_states.csv` and `explicit_labels()`), and reuse internal partitions that influenced SAE selection. |
| Residue-level localization claims | **BLOCKED** | Zero verified residue-coordinate provenance exists in the benign cohort (and `ps00134_annotation_provenance.py` confirmed zero position-level provenance in historical S1A artifacts). Sequence-level family labels must never be expanded to residue labels. |
| Representation-baseline superiority (SAE vs native 384-D / PCA / random) | **NOT RUN / BLOCKED** | `benchmark_protocol.json` requires train-only normalized native 384-D, PCA, and seeded random-projection baselines on identical cohorts/masks; historical 39-reference baselines used a different corpus/normalization and cannot be reused. |
| Independent external confirmation / causal control / functional generation | **NOT RUN** (Gate W) / **BLOCKED** (Gate F) | Preferred corpus shortfall remains `14,864` proteins / `3.62M` tokens (`dataset_support_and_shortfall.json`); no external acquisition, causal intervention, or generative steering performed. |

**Statistical & Annotation Prerequisites Required Before Advancing Gate AA:**
1. Establish an explicit-negative annotation contract separating `VERIFIED_NEGATIVE` from `UNKNOWN`/`MISSING`/`AMBIGUOUS` (enforcing `>=10` verified positives and `>=10` verified negatives per concept in both selection and evaluation roles).
2. Either acquire an externally clustered, independently annotated benign cohort with verified residue-coordinate spans (for localization and family-level `>=10` support), or restrict any exploratory internal benchmark to clearly labeled descriptive support without claiming external confirmation.
3. Implement matched train-only native 384-D, PCA, and seeded random-projection baselines with selection-only threshold calibration, whole-cluster bootstrap CIs, and `bh_preserving_missing()` FDR across all prespecified estimable feature × concept tests.

---

### 4. Presentation-Quality Figures (`COMPLETE`)

- **Verification of the 6 canonical Sprint 6B figures (`figures/20261213/sprint6b/01_*.{pdf,png}` .. `06_*.{pdf,png}`):**
  - All 6 PDFs and 6 300-DPI PNGs exist, have non-zero sizes (`235–726 KB` PNGs; `3561–4163 × 2068–2069 px`, 300 DPI), and all source tables exist.
  - `tests/test_sprint6b.py::test_figure_reproduction_from_only_compact_sources` passed on CPU, confirming **bit-identical SHA-256 PNG reproduction** from compact canonical tables alone.
- **New Sprint 7A Figure — Remaining Scientific Qualification Gaps (`COMPLETE`):**
  - Script: [`analysis/sprint7a_qualification_figure.py`](../analysis/sprint7a_qualification_figure.py) (reads canonical Sprint 6B `final_seed_metrics.csv`, `production_qualification.csv`, `scientific_validation_gates.csv`, and Sprint 6A `checkpoint_metrics.csv` directly—zero hardcoded metrics).
  - Exports:
    - Vector PDF: [`figures/20261222/sprint7a/01_remaining_scientific_qualification_gaps.pdf`](../figures/20261222/sprint7a/01_remaining_scientific_qualification_gaps.pdf) (`44.8 KB`, Type 42 fonts)
    - 300-DPI PNG: [`figures/20261222/sprint7a/01_remaining_scientific_qualification_gaps.png`](../figures/20261222/sprint7a/01_remaining_scientific_qualification_gaps.png) (`946.9 KB`, `4560×3120 px`, 300 DPI)
    - Manifest: [`results/20261222/sprint7a/manifests/figure_manifest.csv`](../results/20261222/sprint7a/manifests/figure_manifest.csv)
  - Visual review: Visually inspected the rendered PNG, resolved initial label collisions across Panels A/B/D/F/G, and re-verified zero overlaps. Clearly separates the 3-seed sparse references (Trial 140 blue, Trial 40 green) from the single-seed dense diagnostic (Trial 150* hatched amber, `L0 = 63.8`), showing all six quantitative criteria (NLL with 95% cluster CI, KL with 95% cluster CI, Top-1 agreement, L0, utilization, explained variance) alongside the 11-gate readiness strip (explicitly highlighting Gate W `NOT RUN` with 368 reserved proteins untouched and Gates Q/F `BLOCKED`).
  - Reproduction command: `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.sprint7a_qualification_figure`

---

### 5. Executed Tests, Resources Used, Artifacts, and Next Steps

**Tests Executed (CPU-Only, Verified SAE Environment):**
1. Initial full baseline suite (`CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -v --tb=short -ra`): **161 passed, 0 failed, 0 skipped, 23 unsuppressed warnings in 19.95s**.
2. Focused Sprint 7A figure test (`tests/test_sprint7a_qualification_figure.py`): **2 passed, 0 failed, 0 skipped, 0 warnings in 2.03s**.
3. Final full regression suite (`CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`): **163 passed, 0 failed, 0 skipped, 23 unsuppressed warnings in 20.38s** (all 23 warnings are upstream `flash_attn` AMP deprecation `FutureWarning`s and `optuna` experimental/heartbeat warnings).
4. **CPU vs GPU distinction:** All 163 tests in `tests/` execute entirely on CPU (no live GPU backbone execution in `tests/`). Live GPU checks (`analysis/sprint5_behavior_aware.py`, `analysis/sprint6a_methodology.py`, `analysis/sprint6a_batching.py`, `analysis/sprint6b_geometry.py`, `analysis/sprint6b_activation.py`, and Milestone 1 live ProGen-3 activation equivalence) were **NOT RUN** in this CPU-only phase.

**Computational Resources Used:**
- CPU-only on `coltrane.egr.duke.edu`; total compute wall time `< 1 minute` across audit (`0.21s`), figure generation (`~2s`), and pytest runs (`~42s` total); **0 GPU allocations, 0 MiB GPU memory used**.

**Artifact Manifest (Created / Updated This Session):**
- `results/20261222/sprint7a/manifests/reproducibility_audit.json` (new, CPU audit manifest)
- `results/20261222/sprint7a/manifests/figure_manifest.csv` (new, Sprint 7A figure manifest)
- `analysis/sprint7a_qualification_figure.py` (new, canonical figure generator)
- `tests/test_sprint7a_qualification_figure.py` (new, 2 focused regression tests)
- `figures/20261222/sprint7a/01_remaining_scientific_qualification_gaps.pdf` (new, vector PDF)
- `figures/20261222/sprint7a/01_remaining_scientific_qualification_gaps.png` (new, 300-DPI PNG)
- `project_reports/PROJECT_UPDATE_122226.md` (append-only update; prior entries and all historical reports untouched)
- Unchanged: all 14 locked checkpoints, `topk_sae/sweeps/hardware.py`, `results/20261222/sprint7a/manifests/reference_integrity.json`, `figures/20261213/sprint6b/*`, `progen3/`, and all reserved `final` (368-protein) outcomes. No git commit, merge, or push performed.

**Unresolved Scientific Blockers:**
1. **Milestone 1 GPU authorization:** Live ProGen-3 backbone fingerprint and cached-vs-live tuple-6 activation equivalence require explicit authorization of one idle GPU UUID (reconciling GPU 5 vs GPU 4 vs GPU 7 without altering historical scripts).
2. **Gate Z (Behavior-aware methodology):** Special-token MSE supervision asymmetry, post-step/tangent decoder normalization policy, asymmetric KL/MSE gradient clipping, and bf16 layout/cast sensitivity must be resolved before any controlled behavior-aware comparison.
3. **Gate Q (Production fidelity):** All 6 sparse seeds fail NLL (`<5%`), KL (`<=0.05`), and Top-1 (`>=85%`); Trial 140 also fails utilization (`>=95%`); dense Trial 150 fails L0 (`<=32`), KL, Top-1, and NLL upper CI (`5.55%`).
4. **Gate AA (Observational interpretability):** Zero InterPro families have `>=10` clusters in both selection and internal evaluation; no explicit-negative or verified residue-coordinate annotation contract; no matched native/PCA/random baselines; `70.5–87.3%` of cross-seed matches are unassessable on the 32-protein activation panel.
5. **Gate W & Gate F:** Independent external confirmation (`NOT RUN`, 368 reserved proteins untouched) and causal/functional control (`BLOCKED`).

**Recommended Next Steps (Prioritized):**
1. **Single highest-priority next experiment (requires approval + 1 authorized idle GPU UUID):** Execute the **bounded standalone behavior-preservation benchmark on unrelated benign data** (with the special-token supervision symmetry fix, post-step + tangent-projected decoder normalization, component-wise gradient norm logging, and exact resume check) *preceded by* a `<60s` read-only Milestone 1 live ProGen-3 backbone/cache equivalence check on the same explicitly authorized GPU. This closes Milestone 1 to `COMPLETE` and directly tests whether KL-augmented training can close the 2.1–2.8× behavioral KL gap without dictionary collapse before committing any ProGen-3 training budget.
2. **Parallel non-GPU work:** Define and freeze an explicit-negative and residue-coordinate annotation contract (plus external acquisition plan) and implement matched train-only native 384-D / PCA / random-projection baselines to unblock Gate AA.
3. **Hold strictly blocked:** No 536M continuation, no reserved-368 evaluation (Gate W), and no causal/functional steering (Gate F) until a candidate passes sparse behavioral targets on development/internal validation.


---

## Sprint 7B — Behavioral Fidelity, Representation Stability, and Quantitative Characterization

Recorded 2026-12-22T15:21-05:00 (session window ~15:08–15:23 EST, ~15 minutes total wall time). Entry repository state: `main` and `origin/main` at `77367c7` (`initial project report 12/22`) with Sprint 7A's uncommitted artifacts preserved intact. All Sprint 7B investigations executed strictly on **CPU** (`CUDA_VISIBLE_DEVICES=""`) using `/home/svs25/.conda/envs/sae/bin/python` (Python 3.10.20, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, pytest `9.1.1`) with `PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages"`. **0 GPUs allocated; 0 MiB GPU memory used.** No historical checkpoints, hardware configs, historical reports, or reserved 368-protein confirmation outcomes were modified or evaluated.

### Sprint 7B Activity Status Overview

| Investigation | Status | Scope / Label |
|---|---|---|
| Experiment 1 — Behavioral error distribution, tail concentration & relative-vs-absolute sensitivity | **COMPLETE** | Internal 256-protein validation cohort at 268.4M tokens (6 sparse seeds + Dense 150) |
| Experiment 2 — Error reproducibility, preference consistency & variance decomposition | **COMPLETE** (variance decomposition **EXPLORATORY**) | Matched `256 × 2 × 3` balanced table; fixed data order 42, common training corpus |
| Experiment 3 — Dictionary utilization vs effective feature diversity across 7 milestones | **COMPLETE** | Exact full-corpus `final_dictionary.npz` firing counts & activation sums (5,136 proteins, 1,361,206 residues) |
| Experiment 4 — Cross-seed correspondence coverage & support-threshold sensitivity | **COMPLETE** | Bounded internal 32-dev / 32-assessment cached correspondence pilot (8,471 assessment residues) |
| Section 8 — Standalone non-biological CPU behavior-preservation benchmark | **COMPLETE** | Isolated 64-D synthetic sparse-factor MLP task (5 seeds, zero ProGen-3 or protein data) |
| Sprint 7B Figures 1–5 (vector PDF + 300-DPI PNG + manifest) | **COMPLETE** | All 5 figures generated from canonical CSVs and visually verified |
| Production qualification (Gate Q), Independent confirmation (Gate W), Causal promotion (Gate F) | **BLOCKED** (Q, F) / **NOT RUN** (W) | Inherited gate statuses unchanged |

---

### Experiment 1 — Characterize the Distribution of Behavioral Errors (`COMPLETE`)

1. **Scientific question:** Does the observed ~5.62% mean relative NLL degradation (Trial 140) represent a uniform loss of predictive fidelity across proteins, or is it disproportionately concentrated in a small upper tail of high-error observations—and is that tail an artifact of small native-NLL denominators?
2. **Motivation:** Previous aggregate summaries reported mean degradation (`5.618%` for Trial 140, `6.612%` for Trial 40) alongside a severe upper tail (`max 70–86%`), making aggregate interpretation incomplete without full distributional and denominator analysis.
3. **Hypothesis:** Mean degradation is heavily right-skewed relative to the median and concentrated in the top 5–10% of proteins; comparing relative NLL against absolute `delta_nll` and native `base_nll` will separate genuine absolute prediction loss from small-denominator inflation.
4. **Experimental design:** CPU-only secondary statistical analysis of all 7 aligned 268,435,456-token validation sequence tables (`Trial 140` seeds 42/43/44, `Trial 40` seeds 42/43/44, `Dense 150` seed 42; 256 proteins, 256 clusters, 67,783 target residues). All 256 proteins retained in primary evaluation; trimming and winsorization strictly labeled descriptive sensitivity only.
5. **Existing data sources:** `results/20261211/sprint5/convergence/trial_{0140,0040,0150}/evaluation_268435456/validation_sequence_metrics.csv` and `results/20261213/independent_replications/trial{0140,0040}_seed{43,44}/evaluation_268435456/validation_sequences.csv`.
6. **Statistical methods:** Per-seed quantiles (`q05`–`q99`, min/max, IQR, SD), improvement/exceedance fractions, Lorenz-like positive-degradation concentration shares ($d_i^+ = \max(d_i, 0)$), upper-tail trimming (`top 1%/5%/10%`) and winsorization (`q99/q95/q90`), 2,000-draw whole-cluster bootstrap 95% CIs (seed 42), and Pearson/Spearman/top-10% overlap analysis between `relative_nll_degradation_pct`, `delta_nll`, and `base_nll`. Exact reconciliation against Sprint 6B `final_seed_metrics.csv`: max abs diff = `0.0`.
7. **Quantitative results:**
   - **Full-cohort skew (Relative NLL %):**
     - **Trial 140 (s42/s43/s44):** mean `5.629% / 5.667% / 5.558%` (95% CIs `[4.44, 6.86]`, `[4.48, 6.97]`, `[4.36, 6.82]`) vs median **`2.570% / 2.503% / 2.371%`** (`mean/median = 2.19–2.34×`); SD `10.29–10.51%`, IQR `5.39–5.88%`, `q95 = 22.17–22.76%`, `q99 = 52.98–56.49%`, `max = 70.26–73.02%`. **`18.75–19.14%`** (48–49/256) of proteins *improve* (`<0%`), `28.5–30.1%` exceed `5%`, `14.8–18.0%` exceed `10%`, `6.3–7.4%` exceed `20%`, and `1.6–2.0%` exceed `50%`.
     - **Trial 40 (s42/s43/s44):** mean `6.612% / 6.649% / 6.576%` vs median **`3.316% / 3.215% / 3.399%`**; improved (`<0%`) `11.7–12.5%`; `max = 77.61–86.40%`.
     - **Dense 150 (s42 diagnostic):** mean `4.527%` vs median **`2.094%`**; improved `18.75%`; `max = 67.19%`.
   - **Upper-tail concentration of total positive degradation:**
     - **Top 1% (3/256 proteins):** `12.89–13.09%` (Trial 140), `11.81–12.33%` (Trial 40), `12.63%` (Dense 150).
     - **Top 5% (13/256):** **`35.81–37.19%`** (Trial 140; 95% cluster CIs `[28.6%, 41.7%]` to `[29.9%, 42.5%]`), `32.85–34.59%` (Trial 40), `35.19%` (Dense 150).
     - **Top 10% (26/256):** **`51.57–53.24%`** (Trial 140), `48.37–49.70%` (Trial 40), `51.96%` (Dense 150).
     - **Top 20% (51/256):** `70.45–71.81%` (Trial 140), `67.07–67.99%` (Trial 40).
   - **Descriptive mean sensitivity (original qualification unchanged):** Trimming the top 1% (3 proteins) lowers Trial 140's descriptive mean to `4.875–4.958%`; upper-`q95` winsorization lowers it to `4.577–4.661%`; trimming top 5% (`-13` seqs) lowers it to `3.604–3.725%` (`4.480–4.664%` for Trial 40); trimming top 10% lowers it to `2.781–2.910%`.
   - **Relative vs Absolute NLL denominator analysis:** `relative_nll_degradation_pct` and absolute `delta_nll` correlate strongly (**Pearson `r = 0.949–0.951`**, **Spearman `ρ = 0.977–0.986`** across all 7 runs), sharing **`21–22 / 26`** top-10% proteins (`Jaccard 0.677–0.733`) and **`10 / 13`** top-5% proteins (for both 140 and 40). In Trial 140, the top-10% relative-error proteins suffer **~10× larger median absolute `delta_nll`** (`0.321–0.332` vs `0.032–0.033` nats) AND have moderately lower native `base_nll` (`median 1.19–1.27` vs `1.60–1.61` nats; `Spearman ρ(rel, base_nll) = -0.445 to -0.496`).
8. **Effect sizes and uncertainty:** Top-5% concentration (`~36.7%`, 95% CI `~29–43%`) is ~7.3× higher than uniform expectation (`5%`). Mean-minus-median gap is `~3.14 pp` (Trial 140) and `~3.30 pp` (Trial 40).
9. **Limitations & alternative explanations:** Internal reused 256-protein validation cohort; trimming/winsorization cannot justify relaxing Gate Q; biological causes of high-error proteins (e.g., family, length, low entropy) are not inferred here.
10. **Visualizations & outputs:** [`01_behavioral_error_distribution_and_concentration.{pdf,png}`](../figures/20261222/sprint7b/01_behavioral_error_distribution_and_concentration.png); `exp1_{behavioral_error_distribution,tail_contribution,mean_sensitivity,cumulative_positive_contribution,relative_vs_absolute_sensitivity,matched_per_protein_observations}.csv`; `results/20261222/sprint7b/manifests/exp1_manifest.json`.
11. **Scientific interpretation:** Aggregate degradation is **not** uniform: >50% of all positive degradation arises from the worst 10% of proteins, and ~70% of proteins remain below 5%. Crucially, this upper tail reflects genuine ~10× larger absolute NLL loss on low-native-NLL (high-confidence) proteins—not merely a division-by-small-denominator artifact.
12. **Recommended next steps:** Profile whether behavior-aware (KL-weighted) training selectively reduces these high-confidence/high-error tail failures without sacrificing median fidelity.

---

### Experiment 2 — Quantify the Reproducibility of Behavioral Errors (`COMPLETE`; variance decomposition `EXPLORATORY`)

1. **Scientific question:** How reproducible are per-protein behavioral errors across independent initialization seeds and configurations, how consistently does Trial 140 beat Trial 40 at the individual-protein level, and what fraction of total error variance is protein-level vs configuration-level vs initialization-level?
2. **Motivation:** High cross-seed rank correlations were noted previously, but individual-seed preference consistency and an explicit variance partition had not been quantified.
3. **Hypothesis:** Observation-level heterogeneity dominates total variance across seeds and configurations, while initialization noise may rival the ~1 pp mean configuration gap on individual proteins.
4. **Experimental design:** Matched balanced `256 proteins × 2 configurations (140, 40) × 3 initialization seeds (42, 43, 44)` = `1,536` evaluations for `relative_nll_degradation_pct`, `delta_nll`, and `kl_base_to_patched`. Exact protein/cluster ordering verified before pairing.
5. **Existing data sources:** Same aligned 268.4M validation sequence tables as Experiment 1 (`analysis/sprint7b_error_reproducibility.py`).
6. **Statistical methods:** Paired 2,000-draw whole-cluster bootstrap 95% CIs (seed 42) for pairwise Pearson `r`, Spearman `ρ`, mean/median paired differences, and top-5%/10% Jaccard overlap; preference consistency checked both across matched seed labels (`3/3`) and strictly across all `3×3 = 9` cross-configuration seed pairs (`max_s(140) < min_s(40)`); **exploratory** exact orthogonal balanced nested ANOVA sum-of-squares decomposition ($y_{p,c,s} = \mu + \alpha_p + \beta_c + (\alpha\beta)_{pc} + \gamma_{s(c)} + \epsilon_{p,c,s}$, since seeds 42/43/44 are independent initializations nested within each configuration) with 2,000-draw whole-protein bootstrap 95% CIs, plus within-configuration single-seed `ICC(C,1)`.
7. **Quantitative results:**
   - **Within-configuration pairwise seed reproducibility (Relative NLL):**
     - **Trial 140:** Pearson `r = 0.974–0.981` (95% CIs `[0.948, 0.989]`), Spearman `ρ = 0.892–0.909`, top-10% Jaccard `0.793–0.857` (**`23/26 = 88.5%`** of top-10% proteins appear in the top 10% across *all 3 seeds*; **`10/13 = 76.9%`** for top 5%). Single-seed `ICC = 0.978`; mean within-protein between-seed SD = `1.139 pp` (vs between-protein SD `10.30 pp`).
     - **Trial 40:** Pearson `r = 0.984–0.987` (95% CIs `[0.972, 0.992]`), Spearman `ρ = 0.895–0.918`, top-10% Jaccard `0.793–0.857` (**`23/26`** in all 3 seeds; **`12/13 = 92.3%`** for top 5%). Single-seed `ICC = 0.985`; mean within-protein SD = `1.091 pp`.
   - **Cross-configuration agreement (Trial 140 vs Trial 40, 3-seed mean):** Pearson **`r = 0.988`** (`[0.982, 0.992]`), Spearman **`ρ = 0.955`**, mean paired diff **`-0.994 pp`**, median paired diff **`-0.734 pp`**, top-5% Jaccard **`1.000`** (`13/13`), top-10% Jaccard **`0.857`** (`24/26`).
   - **Configuration preference consistency (key nuanced finding):**
     - Using 3-seed means: Trial 140 beats Trial 40 on `192/256 (75.0%)` proteins (Relative NLL) and `171/256 (66.8%)` (KL).
     - Across **all 3 matched seeds**: Trial 140 wins all 3 on only **`91/256 (35.5%)`** (`32.4%` for KL), Trial 40 wins all 3 on **`10/256 (3.9%)`** (`6.2%` for KL), and **`155/256 (60.5%)` flip preference across seeds** (`61.3%` for KL)!
     - Under **strict all-9 cross-seed dominance**: Trial 140 dominates on **`59/256 (23.0%)`**, Trial 40 on **`2/256 (0.8%)`**, and **`195/256 (76.2%)` overlap across seeds**.
   - **Exploratory nested variance decomposition (share of total SS, 95% protein-bootstrap CI):**
     - **Relative NLL:** Protein **`97.86%`** `[96.49%, 98.46%]`, Residual Protein×Seed `1.23%`, Protein×Config `0.70%`, Config main `0.22%`, Seed(Config) `0.0013%`.
     - **Absolute `delta_nll`:** Protein **`97.59%`** `[95.86%, 98.35%]`, Residual `1.47%`, Protein×Config `0.68%`, Config `0.26%`, Seed `0.0023%`.
     - **KL divergence:** Protein **`98.51%`** `[97.64%, 98.93%]`, Residual `0.87%`, Protein×Config `0.53%`, Config `0.09%`, Seed `0.0013%`.
8. **Effect sizes and uncertainty:** Protein heterogeneity exceeds configuration variance by ~450× (Relative NLL) to ~1,100× (KL); yet because within-protein between-seed SD (`~1.09–1.14 pp`) matches the mean configuration advantage (`-0.994 pp`), individual-protein preference flips in 60.5% of sequences.
9. **Limitations & alternative explanations:** Only 3 initialization seeds per configuration, common training corpus, and fixed data-order seed 42; variance decomposition is explicitly **EXPLORATORY**; Trial 140 and Trial 40 differ in batch size, learning rate, weight decay, and width, so configuration effects cannot be causally attributed to width alone.
10. **Visualizations & outputs:** [`02_behavioral_error_reproducibility.{pdf,png}`](../figures/20261222/sprint7b/02_behavioral_error_reproducibility.png); `exp2_{error_reproducibility_pairwise,configuration_preference_consistency,variance_decomposition_exploratory,within_config_variance_summary,upper_tail_membership_consistency}.csv`; `results/20261222/sprint7b/manifests/exp2_manifest.json`.
11. **Scientific interpretation:** *Which* proteins suffer behavioral reconstruction failure is an extraordinarily reproducible property of the frozen ProGen-3 activations under Top-K compression (`~98%` of error variance, `ICC ~0.98`, `23/26` top-10% proteins identical across all 3 seeds). Meanwhile, the ~1 pp average advantage of Trial 140 over Trial 40 is consistent in aggregate but sits near the scale of single-seed protein-level noise (`~1.1 pp`).
12. **Recommended next steps:** Test whether changing the *training objective* (e.g., KL-augmented SAE training) shifts the ~98% protein-level error floor rather than merely nudging the ~0.2% configuration share.

---

### Experiment 3 — Dictionary Utilization Versus Effective Diversity (`COMPLETE`)

1. **Scientific question:** Does the reproducible dictionary utilization recovery between 67M and 268M tokens correspond to increased effective representation diversity, or do raw slot activity and effective diversity diverge?
2. **Motivation:** Raw utilization rises strongly after 67M tokens, but prior snapshots suggested growing activation concentration. Full per-feature count and activation-sum arrays allow exact multi-metric diversity quantification.
3. **Hypothesis:** Raw and supported slot fractions increase during recovery while concentration-sensitive effective diversity (inverse Simpson) declines and activation mass concentrates into a small hub subset.
4. **Experimental design:** CPU computation across all 7 recorded milestones (`33.6M` to `268.4M` tokens) for all 6 sparse runs (`140` & `40`, seeds 42–44) plus `Dense 150` (seed 42; 49 total milestone snapshots).
5. **Existing data sources:** Full `final_dictionary.npz` / `final_dictionary_diagnostics.npz` arrays (`final_training_feature_firing_counts` and `final_training_feature_activation_sum`, evaluated over 5,136 training proteins / 1,361,206 residues). Reconciled against Sprint 6B `dictionary_utilization_summary.csv` (max diff: utilization `0.0`, top-1% share `8.3e-17`, inverse Simpson `2.3e-13`).
6. **Statistical methods:** Explicitly distinguished four concepts: (i) raw active fraction (`>0`), (ii) supported fraction (`>=10`), (iii) firing-frequency-weighted diversity, and (iv) activation-mass-weighted diversity—computing inverse-Simpson effective size ($1/\sum p_j^2$), width-normalized effective size ($N_{\text{eff}}/d_{\text{sae}}$), Shannon entropy ($H$) & perplexity ($\exp(H)$), top-1%/5%/10% shares, and exact Gini across all slots vs active slots only.
7. **Quantitative results:**
   - **67M → 268M Recovery Window Divergence (ALL 6 sparse trajectories):**
     - **Raw utilization RISES:** Trial 140 `+17.51 to +19.53 pp` (supported `+26.91 to +27.45 pp`); Trial 40 `+5.13 to +6.42 pp` (supported `+11.13 to +11.29 pp`).
     - **Inverse-Simpson effective size FALLS sharply:** Activation-mass $N_{\text{eff}}$ drops **`-12.91% to -13.60%`** in Trial 140 (`~1,430 → 1,231–1,250`) and **`-15.71% to -18.19%`** in Trial 40 (`~1,430 → 1,179–1,197`). Firing-frequency $N_{\text{eff}}$ drops even more steeply: **`-28.65% to -28.94%`** (Trial 140) and **`-32.34% to -33.48%`** (Trial 40).
     - **Top-1% activation-mass share RISES:** `+2.72 to +2.89 pp` in Trial 140 (reaching **`35.53–35.96%`**) and `+3.58 to +3.86 pp` in Trial 40 (reaching **`30.29–30.70%`**).
   - **Width invariance of effective size at 268.4M:** Despite doubling width (`16,384 → 32,768`), Trial 140's absolute activation-mass effective size (`1,231–1,250`, mean `1,238`) is almost identical to Trial 40's (`1,179–1,197`, mean `1,190`, only `+4.0%`), cutting width-normalized effective diversity nearly in half (**`3.76–3.82%`** vs **`7.19–7.31%`**). Dense 150 (`k=64`, 32K) reaches `1,813` (`5.53%` of width; frequency-weighted `3,071`).
   - **Bimodal head-vs-tail nuance (Shannon perplexity & active-slot Gini):** While head-sensitive inverse Simpson ($q=2$) falls `-13% to -18%`, tail-sensitive Shannon perplexity ($q=1$) *rises* `+13.1% to +15.6%` in Trial 140 (dipping `-2.0% to -3.6%` in Trial 40), and active-slot Gini decreases slightly (`-0.021 to -0.048`, ending at `0.590–0.593` in 140 and `0.548–0.550` in 40) as revived features populate the low-mass tail.
8. **Effect sizes and uncertainty:** All 3 seeds per configuration agree tightly (268M mass $N_{\text{eff}}$ SD = `10.4` features for Trial 140, `10.2` for Trial 40; top-1% share SD `<0.22 pp`).
9. **Limitations & alternative explanations:** Firing and activation-mass diversity are measured on the fixed 5,136-protein training corpus and do **not** establish semantic diversity or monosemanticity.
10. **Visualizations & outputs:** [`03_dictionary_utilization_vs_effective_diversity.{pdf,png}`](../figures/20261222/sprint7b/03_dictionary_utilization_vs_effective_diversity.png); `exp3_{dictionary_diversity_trajectories,dictionary_diversity_seed_summary,utilization_vs_diversity_deltas}.csv`; `results/20261222/sprint7b/manifests/exp3_manifest.json`.
11. **Scientific interpretation:** Raw utilization and head-weighted effective diversity **diverge sharply** during recovery: reviving thousands of inactive slots expands the low-mass tail without preventing a ~328-feature (top-1%) core from absorbing >35% of total activation mass, leaving effective dictionary size pinned at ~1,200 features (~3.8% of 32K width).
12. **Recommended next steps:** Investigate whether high-prevalence hub features drive or mitigate the high-error protein tail in Experiment 1, and track effective diversity alongside utilization in any future behavior-aware objective.

---

### Experiment 4 — Cross-Seed Correspondence and Statistical Support (`COMPLETE`)

1. **Scientific question:** How sensitive are Sprint 6B's cross-seed correspondence conclusions to feature support and assessment coverage?
2. **Motivation:** Conditional activation correlations among eligible matches are strong (`r ≈ 0.52–0.54` vs `~0.002` controls), yet most dictionary features never reach the `>=10` firing threshold on the 32-protein assessment panel.
3. **Hypothesis:** Dictionary-wide verified correspondence is substantially narrower than conditional correspondence, coverage remains low even in the highest geometric-cosine bins, and raising minimum support monotonically raises conditional correlation while shrinking dictionary coverage.
4. **Experimental design:** CPU reanalysis of all 6 within-configuration seed pairs (`140` & `40`; `42–43`, `42–44`, `43–44`) across full per-feature correspondence arrays (`32,768` / `16,384` rows per pair), stratifying by 8 signed-cosine bins and 9 minimum-support thresholds (`1` to `100` firings in both seeds).
5. **Existing data sources:** `results/summaries/sprint6b_independent_replication/{cross_seed_geometry_summary,activation_correspondence_summary,correspondence_categories}.csv` and `results/20261213/sprint6b/activation_correspondence/trial{140,40}_{sa}_{sb}_{geometric_match,development_prevalence_control}_per_feature.csv`. Exact reconciliation max abs diff = `0.0`.
6. **Statistical methods:** Exact coverage fractions, common-eligible comparisons, dictionary-wide verified lower-bound fractions (`assessable & r >= 0.5`, `r >= 0.7`, `cos >= 0.8 & r >= 0.5`), cosine-bin stratified coverage vs conditional Pearson `r`, and support-threshold sweeps (`min_support >= 10` for exact saved correlations; `1, 3, 5` for coverage only). No extrapolation to unassessable features; unassessable features never called failed matches.
7. **Quantitative results:**
   - **Dictionary-wide coverage gap (mean across 3 seed pairs):**
     - **Trial 140 (32K):** Mean NN cosine `0.538` (vs `0.209` isotropic / `0.208` rotated / `0.240` exploratory moment null), reciprocal `61.7%`, `cos >= 0.8`: `13.1%`. **Assessable (`>=10` firings):** only **`12.8%`** (`4,168–4,266`); **Unassessable:** **`87.2%`** (`28,502–28,600`). Common-eligible with prevalence control: **`5.8%`** (`1,897–1,917`). Conditional common-eligible Pearson `r = 0.533` vs `0.0029` control. **Verified dictionary-wide coverage (`assessable & r >= 0.5`):** **`7.6%`** of the 32K dictionary (`4.9%` at `r >= 0.7`; only `1.9%` simultaneously `cos >= 0.8 & r >= 0.5`).
     - **Trial 40 (16K):** Mean NN cosine `0.589`, reciprocal `68.0%`, `cos >= 0.8`: `17.6%`. **Assessable:** **`29.2%`** (`4,760–4,841`); **Unassessable:** **`70.8%`**. Common-eligible: **`14.0%`**. Conditional common-eligible `r = 0.519` vs `0.0021` control. **Verified dictionary-wide (`r >= 0.5`):** **`16.8%`** (`10.7%` at `r >= 0.7`).
   - **Cosine-bin stratification (coverage vs conditional correlation):** Conditional Pearson `r` rises almost linearly with decoder cosine across all bins—from **`0.127 / 0.137`** (`<0.3` bin) to **`0.529 / 0.538`** (`0.5–0.6`) to **`0.826 / 0.818`** (`0.8–0.9`) and **`0.906 / 0.911`** (`>=0.9`, vs `0.0001–0.0006` prevalence control!). **Yet assessment coverage remains low even in the strongest bins:** `0.8–0.9` is only **`12.1%`** assessable in Trial 140 (`20.2%` in 40), and `>=0.9` is only **`20.3%`** assessable in Trial 140 (`27.2%` in 40).
   - **Support-threshold sensitivity (`min_support_both` = 1 → 100):** Relaxing support to `>=1` covers `71.4%` (140) and `90.9%` (40), `>=5` covers `28.4%` / `50.4%` (correlations uncomputed below historical `min_support=10`). Tightening support from `10 → 20 → 30 → 50 → 100` shrinks coverage from **`12.8% → 4.4% → 2.3% → 1.1% → 0.55%`** (Trial 140) and **`29.2% → 12.6% → 6.7% → 3.2% → 1.3%`** (Trial 40), while common-eligible activation Pearson **climbs monotonically** from **`0.533 → 0.630 → 0.709 → 0.804 → 0.904`** (Trial 140) and **`0.519 → 0.567 → 0.640 → 0.730 → 0.865`** (Trial 40; controls stay `<= 0.017`).
8. **Effect sizes and uncertainty:** Across all 3 seed pairs per configuration, coverage fractions vary by `<0.5 pp` and conditional `r` varies by `<0.017`, showing tight seed stability within the bounded 32-protein panel.
9. **Limitations & alternative explanations:** Reused internal 32-protein panel (8,471 residues); `70.8–87.2%` unassessable features cannot be treated as either confirmed or failed matches; activation correspondence is internal representation stability, not biological semantic equivalence.
10. **Visualizations & outputs:** [`04_cross_seed_correspondence_and_coverage.{pdf,png}`](../figures/20261222/sprint7b/04_cross_seed_correspondence_and_coverage.png); `exp4_{coverage_adjusted_correspondence,correspondence_by_configuration,cosine_bin_coverage_and_correspondence,support_threshold_sensitivity}.csv`; `results/20261222/sprint7b/manifests/exp4_manifest.json`.
11. **Scientific interpretation:** Geometric alignment strongly predicts activation correspondence *among assessable features* (`r ≈ 0.91` for `cos >= 0.9`), and high-frequency features are highly reproducible (`r ≈ 0.87–0.90` at `>=100` firings). However, because `71–87%` of the dictionary fires `<10` times on 32 proteins—including `73–88%` of `cos >= 0.8` matches—only `7.6%` (Trial 140) and `16.8%` (Trial 40) of the full dictionary is empirically verified at `r >= 0.5`.
12. **Recommended next steps:** Expand cached activation assessment to a substantially larger disjoint benign residue pool (without touching reserved 368 outcomes) before making dictionary-wide feature-universality claims.

---

### Section 8 — Independent Standalone Non-Biological CPU Benchmark (`COMPLETE`)

1. **Scientific question:** In an isolated general-purpose ML setting with zero biological data, can high numerical reconstruction accuracy (Explained Variance `~96%`) diverge sharply from downstream predictive fidelity (KL / NLL / Top-1), and does gradient-balanced `MSE + λ·KL` training reduce behavioral loss at matched sparsity?
2. **Motivation:** All ProGen-3 sparse models achieve `95.5–95.7%` EV while failing KL (`0.133–0.141` vs `<=0.05`) and NLL (`5.6–6.6%` vs `<5%`). Testing the underlying mechanism on a fast, controlled CPU benchmark isolates general optimization/numerical behavior before authorizing any ProGen-3 GPU pilot.
3. **Hypothesis (stated before execution):** (H1) When high-variance nuisance factors dominate Euclidean variance while lower-variance factors drive downstream class logits, an MSE-only TopK SAE achieves high EV (`>90%`) alongside severe KL/NLL degradation. (H2) Adding aligned downstream KL with post-step unit-norm + tangent-space decoder gradient projection reduces held-out KL and relative NLL degradation across 5 seeds at matched `L0`.
4. **Experimental design:** `analysis/sprint7b_standalone_benchmark.py` (CPU-only, `37.7s` total wall time, zero `progen3/` or protein imports). Synthetic 64-D sparse-factor dataset (`n_train=8,192`, `n_dev=2,048`, `n_assess=4,096`; 28 nuisance factors carrying `95.26%` of variance, 16 predictive factors carrying `4.51%` of variance driving a frozen 2-layer GELU MLP 16-class head). TopK SAE (`d_in=64, d_sae=256, k=8`, train-only standardization, `AdamW lr=1e-3, wd=0`, post-step unit-norm + tangent gradient projection). Prespecified dev-only `λ` grid `{0.0, 0.05, 0.2, 0.5, 1.0}` (seed 42); frozen best `λ` evaluated once on untouched `assessment` across 5 seeds (`42–46`) vs matched MSE-only (`k=8`) and Dense MSE-only (`k=16`).
5. **Existing data sources:** None (100% synthetic deterministic generation, seed `2026`).
6. **Statistical methods:** 5-seed means/SDs, paired seed differences, exact invariant verification (`frozen_head_preserved=True`, `resume_max_state_diff=0.0`, `max_identity_logit_diff=0.0`, `max_decoder_unit_norm_err=2.38e-7`).
7. **Quantitative results:**
   - **Dev `λ`-sweep (non-monotonic gradient-balance finding):**
     - `λ=0.00`: EV `95.74%`, KL `0.663`, rel NLL `37.17%`, `||g_MSE||=0.093`, `||g_KL||=0.000`.
     - **`λ=0.05` (selected):** EV `94.67%`, KL **`0.473`**, rel NLL **`25.63%`**, `||g_MSE||=0.102`, `||g_KL||=0.144` (ratio `1.4×`).
     - **`λ=0.20 / 0.50 / 1.00` (negative/destabilization finding):** `||g_KL||/||g_MSE||` surges to **`3.9× / 6.8× / 11.6×`**, collapsing EV (`87.68% → 73.47% → 50.24%`) and *worsening* KL (`0.642 / 0.666 / 0.588`)!
   - **Held-out untouched assessment (5 seeds, `n=4,096`):**
     - **MSE-only (`k=8`):** EV **`95.84% ± 0.10%`**, KL **`0.719 ± 0.042`**, rel NLL **`45.91% ± 3.56%`**, Top-1 `50.83%`, util `98.67%`, eff. mass `42.6`.
     - **MSE + `0.05·KL` (`k=8`):** EV **`94.43% ± 0.35%`** (`-1.41 pp`), KL **`0.507 ± 0.021`** (**`-29.5%`**, `-0.212 ± 0.028` nats), rel NLL **`30.94% ± 1.61%`** (**`-14.97 ± 2.63 pp`**), Top-1 **`56.11%`** (`+5.28 pp`), util `98.13%`, eff. mass **`49.4`** (`+16.0%`). Improved KL and rel NLL in **5/5 seeds**.
     - **Dense MSE-only (`k=16`):** EV `97.44% ± 0.16%`, KL `0.355 ± 0.016`, rel NLL `21.11% ± 0.95%`, Top-1 `64.22%`, util `100.0%`.
8. **Effect sizes and uncertainty:** Paired 5-seed KL reduction = `-0.212 ± 0.028` nats (`-29.5%`, 5/5 seeds); relative NLL reduction = `-14.97 ± 2.63 pp` (5/5 seeds), at `-1.41 pp` EV cost.
9. **Limitations & alternative explanations:** Synthetic 64-D non-biological MLP classification task; explicitly does **not** establish efficacy on ProGen-3 or biological sequences, and was not transferred into the protein workflow.
10. **Visualizations & outputs:** [`05_standalone_nonbio_behavior_benchmark.{pdf,png}`](../figures/20261222/sprint7b/05_standalone_nonbio_behavior_benchmark.png); `exp5_standalone_{dev_lambda_grid,assessment_seeds,assessment_summary}.csv`; `results/20261222/sprint7b/manifests/exp5_standalone_benchmark_manifest.json`.
11. **Scientific interpretation:** Demonstrates in a controlled non-biological system both (a) how `~96%` Euclidean EV can coexist with severe predictive degradation when predictive features occupy a low-variance subspace, and (b) that moderate, gradient-balanced `MSE + λ·KL` recovers substantial behavioral fidelity (`-29.5%` KL) across all 5 seeds while excessive `λ` (`||g_KL|| >> ||g_MSE||`) degrades *both* EV and KL—directly illuminating the 11.5× gradient imbalance identified in Sprint 6A's ProGen-3 fixture.
12. **Recommended next steps:** When an idle GPU UUID is explicitly authorized, evaluate a bounded, gradient-balanced behavior-aware pilot on ProGen-3 (fixing the Sprint 7A special-token supervision asymmetry and decoder tangent/post-step projection).

---

### Sprint 7B Verification, Tests, Resources, and Artifact Manifest

- **Tests executed (CPU-only, `CUDA_VISIBLE_DEVICES=""`):**
  - Focused Sprint 7B tests (`tests/test_sprint7b_analysis.py`): **7 passed, 0 failed, 0 skipped, 2 upstream `flash_attn` warnings in 11.64s**.
  - Full CPU regression suite (`CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`): **170 passed, 0 failed, 0 skipped, 23 unsuppressed warnings in 28.06s**.
- **Computational resources consumed:** Strictly CPU-only on `coltrane.egr.duke.edu` (`exp1` `28.9s`, `exp2` `31.2s`, `exp3` `0.25s`, `exp4` `0.21s`, `exp5` `37.7s`, figure rendering `~12s`, pytest `~40s`; **~2.5 minutes active CPU compute total; 0 GPUs used**).
- **New Sprint 7B files created:**
  - Code: `analysis/sprint7b_{behavioral_errors,error_reproducibility,dictionary_diversity,correspondence_coverage,standalone_benchmark,figures}.py`
  - Tests: `tests/test_sprint7b_analysis.py`
  - Canonical summaries (21 CSVs + README): `results/summaries/sprint7b_quantitative_characterization/`
  - Manifests (6 files): `results/20261222/sprint7b/manifests/{exp1_manifest,exp2_manifest,exp3_manifest,exp4_manifest,exp5_standalone_benchmark_manifest}.json`, `figure_manifest.csv`
  - Figures (5 vector PDFs + 5 300-DPI PNGs): `figures/20261222/sprint7b/01_behavioral_error_distribution_and_concentration.{pdf,png}` through `05_standalone_nonbio_behavior_benchmark.{pdf,png}`
- **Historical & Sprint 7A preservation:** All 14 locked checkpoints, `topk_sae/sweeps/hardware.py`, historical reports, Sprint 6B/7A figures, and reserved 368-protein confirmation outcomes remain completely untouched. No git commit, merge, or push performed.


---

## Sprint 7C — Experimental SAE Development and Production Reliability

Recorded 2026-12-22T15:41-05:00 (session window ~15:31–15:43 EST, ~12 minutes wall time). At entry, `main` and `origin/main` pointed to `e7edffd` (`sprint 7b analysis`) with a clean working tree. All Sprint 7C experiments executed strictly on **CPU** (`CUDA_VISIBLE_DEVICES=""`) in `/home/svs25/.conda/envs/sae/bin/python` (Python 3.10.20, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, scikit-learn `1.7.2`, pytest `9.1.1`) on `coltrane.egr.duke.edu` (64 CPUs, 4 Torch threads per run, `torch.use_deterministic_algorithms(True)`). **0 GPUs allocated; 0 MiB GPU memory used.** All experiments remained strictly isolated from ProGen-3, protein data, feature steering, and biological design. No historical checkpoints, hardware configs, historical reports, or reserved 368-protein confirmation outcomes were modified.

### Sprint 7C Execution Summary

| Investigation | Status | New Models Trained | Independent Datasets / Splits | Wall Time (CPU) | Outcome |
|---|---|---:|---:|---:|---|
| Experiment 1 — Independent Synthetic Dataset Replication | **COMPLETE** | 72 SAEs + 8 frozen heads | 8 datasets (`3001–3008`) × 3 init seeds | `134.7s` | **REPRODUCED** (`8/8` datasets, `24/24` seeds; `-28.8%` KL, `p = 2.66e-4`) |
| Experiment 2 — Public Non-Biological Benchmark (`sklearn load_digits`) | **COMPLETE** | 52 SAEs + 5 frozen classifiers | 5 stratified splits (`501–505`) × 3 init seeds | `56.3s` | **DID NOT GENERALIZE** (`2/5` splits; `+0.0006` nats KL, `p = 0.994`, `λ=1.0` fallback `8.1×` grad ratio) |
| Experiment 3 — Production Software Reliability | **COMPLETE** (GPU scope `UNTESTED`) | 6 SAE runs + 1 head (incl. fresh subprocess) | 1 synthetic dataset (`4001`) | `9.6s` | `3/3` exact-zero (`0.0`) recovery; `3/4` Sprint 7B prototype defects found & fixed (`12/12` hardened PASS) |
| Figures 1–3 (`figures/20261222/sprint7c/`) | **COMPLETE** | — | — | `~6s` | Vector PDF + 300-DPI PNG, visually verified |
| Regression Tests (`tests/test_sprint7c_standalone.py` & full CPU suite) | **COMPLETE** | — | — | `7.3s` / `32.9s` | Focused `4/4 PASS`; full CPU suite **`174 passed, 0 failed, 0 skipped, 23 warnings`** |

---

### Experiment 1 — Independent Replication Across 8 Synthetic Datasets (`COMPLETE`)

- **Hypothesis:** Sprint 7B's standalone behavior-aware KL reduction (`-29.5%` on 1 dataset) reproduces across 8 independently generated synthetic datasets (new subspaces, readout maps, frozen heads, and data orders) using locked `λ = 0.05` without retuning.
- **Experimental conditions:** Locked conditions from Sprint 7B: `MSE_only_k8` (`d_sae=256, k=8, λ=0.0`), `MSE_plus_KL_k8_lam0.05` (`k=8, λ=0.05`), and `Dense_MSE_only_k16` (`k=16, λ=0.0`). Post-step decoder unit-norm + tangent gradient projection; `AdamW lr=1e-3, wd=0`, `600` steps (`batch_size=256`).
- **Training and assessment data:** 8 independent previously unused dataset seeds (`3001–3008`), each generating `8,192` train / `2,048` dev / `4,096` untouched assessment samples (`d_in=64`, 16 classes), distinct head seed (`dataset_seed + 1000`), distinct training-order seed (`dataset_seed + 500`), and 3 matched init seeds (`101, 102, 103`). Zero pooling of init seeds as independent datasets.
- **Primary & secondary outcomes:** Primary = within-dataset paired held-out `KL(native || recon)` (`MSE+0.05·KL − MSE-only`), averaged over the 3 init seeds per dataset before computing across-dataset (`n=8`) statistics. Secondary = relative NLL degradation (%), Top-1 agreement, EV, NMSE, L0, utilization, effective mass features, training time, and numerical failure rate.
- **Prespecified success criteria:** `REPRODUCED` if `>=7/8` datasets improve (`KL diff < 0`), across-dataset 95% t-CI `< 0`, mean relative KL reduction `>= 10%`, and `0` numerical failures.
- **Computational budget & actual time:** CPU-only (4 threads); actual wall time **`134.71s`** (`~1.87s` per SAE run; **72 new SAEs + 8 new frozen heads**; 0 numerical failures).
- **Results and uncertainty (across `n = 8` independent datasets):**
  - **Primary paired KL change:** mean **`-0.1976 nats`**, median `-0.1986`, SD `0.0829`, range `[-0.2886, -0.0899]`, 95% t-CI **`[-0.2669, -0.1283]`**, 5,000-draw bootstrap 95% CI **`[-0.2503, -0.1446]`**, paired `t-test p = 0.000266`, exact Wilcoxon `p = 0.00781`. Improved in **`8/8` independent datasets** and **`24/24` individual initialization pairs**.
  - **Relative KL reduction:** mean **`28.83% ± 8.79%`** (median `29.74%`, range `15.85%–38.83%`, 95% t-CI `[21.48%, 36.18%]`), closely matching Sprint 7B (`29.50%`).
  - **Secondary paired outcomes (8/8 datasets consistent in direction):** Relative NLL degradation **`-13.96 ± 6.39 pp`** (`p = 4.55e-4`), Top-1 agreement **`+6.42 ± 3.26 pp`** (`p = 8.41e-4`), effective mass features **`+5.87 ± 1.43`** (`p = 8.0e-6`), and Explained Variance trade-off **`-1.24 ± 0.31 pp`** (`p = 1.0e-5`). Dense `k=16` averaged `KL = 0.362` (vs `0.466` for `MSE+0.05·KL k=8` and `0.663` for `MSE-only k=8`).
- **Decision:** **`REPRODUCED_ACROSS_INDEPENDENT_SYNTHETIC_DATASETS`**.
- **Negative findings & limitations:** Every dataset still pays a consistent `-0.78 to -1.72 pp` Euclidean EV cost, and `MSE+0.05·KL` at `k=8` remains behind Dense `k=16` (`KL 0.466 vs 0.362`). All 8 datasets share the synthetic nuisance-vs-predictive family structure and do **not** establish ProGen-3 qualification.
- **Artifacts & visualization:** `analysis/sprint7c_standalone_replication.py`; `results/20261222/sprint7c/manifests/{exp1_replication_protocol,exp1_replication_manifest}.json`; `results/summaries/sprint7c_standalone_experiments/exp1_synthetic_{dataset_metadata,replication_runs,dataset_paired_summary,aggregate_summary}.csv`; [`01_independent_replication_behavioral_fidelity.{pdf,png}`](../figures/20261222/sprint7c/01_independent_replication_behavioral_fidelity.png).

---

### Experiment 2 — Independent Public Non-Biological Benchmark (`sklearn load_digits`) (`COMPLETE` — Negative Generalization Preserved)

- **Hypothesis:** On a real public classification task without synthetic nuisance-factor separation, sparse TopK SAE reconstruction of an intermediate MLP hidden layer (`d=64 → d_sae=256, k=6`) exhibits measurable predictive KL degradation relative to dense `k=16`, and dev-selected `MSE + λ·KL` improves held-out KL and accuracy at `k=6`.
- **Experimental conditions:** Standalone `DigitsMLP` (`64 → 128 → 64 [SAE layer] → 64 → 10`, frozen after training). Train-only hidden-state standardization. Dev-only `λ` sweep on split `501` (`λ ∈ {0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0}`, `500` steps, `bs=128`) selecting min dev KL subject to `EV >= 0.80` and `util >= 0.85` (fallback: min dev KL). Frozen `λ` evaluated on 5 independent stratified 60/20/20 splits (`501–505`) × 3 init seeds (`201–203`) comparing `Sparse_MSE_only_k6`, `Sparse_MSE_plus_KL_k6`, and `Dense_MSE_only_k16`.
- **Training and assessment data:** `sklearn.datasets.load_digits` (`1,797` images, 64 pixels, 10 classes; `1,078` train / `359` dev / `360` untouched assessment per split).
- **Computational budget & actual time:** CPU-only; actual wall time **`56.27s`** (**52 new SAEs + 5 new frozen classifiers**).
- **Results and uncertainty (across `n = 5` stratified splits):**
  - **Native frozen classifier baseline:** mean held-out accuracy **`97.44%`** (`96.39–97.78%`).
  - **Dev `λ`-selection (split 501):** All 7 dev runs had low dictionary utilization (`23.0%–28.9% < 85%` gate, reflecting low intrinsic dimensionality of 1,078 digit images in a 256-slot SAE), triggering the fallback to minimum dev KL (`0.0150` at **`λ = 1.0`**), where **`||λ·g_KL|| / ||g_MSE|| = 8.1×`** (`1.197` vs `0.148`).
  - **Held-out untouched assessment (5 splits × 3 seeds):**
    - `Sparse_MSE_only_k6`: acc `96.76%`, KL `0.392`, EV `73.76%`.
    - `Sparse_MSE_plus_KL_k6_lam1.0`: acc **`96.59%`** (`-0.17 pp`, 95% CI `[-0.83, +0.50]`), KL **`0.393`** (paired diff **`+0.00057 nats`**, 95% t-CI **`[-0.1959, +0.1971]`**, `p = 0.994`, only **`2/5` splits improved**), EV **`71.00%`** (`-2.76 pp`).
    - `Dense_MSE_only_k16`: acc **`97.07%`**, KL **`0.109`** (**`-72.2%`** vs sparse `k=6`), EV **`81.69%`**.
- **Negative finding (preserved without post-hoc retuning):** The behavior-aware KL advantage **did NOT generalize** to `sklearn load_digits` under the prespecified protocol. Two measurable mechanisms drove this failure: (1) unconstrained dev-KL fallback selected an imbalanced `λ = 1.0` (`8.1×` KL-to-MSE gradient ratio, reproducing the Sprint 7B high-`λ` destabilization regime) on an overparameterized 256-slot SAE (`23–29%` utilization), and (2) severe split-to-split outlier sensitivity on small 360-image assessment splits (`KL = 0.025–0.042` on clean splits 501/504 vs `0.885–0.915` on outlier splits 502/505 despite `96.0–96.9%` accuracy). Notably, numerical EV and predictive KL still decoupled sharply across splits (e.g., split 502 `EV=0.594, KL=0.885` vs split 503 `EV=0.650, KL=0.093`).
- **Limitations:** Small dataset (`1,797` samples); low utilization on 256 slots; single dev-split `λ` selection without a gradient-ratio guard. Does not inform ProGen-3 directly except as a concrete cautionary rule: **never select `λ` without an explicit `||λ·g_KL|| / ||g_MSE||` ceiling**.
- **Artifacts & visualization:** `analysis/sprint7c_public_benchmark.py`; `results/20261222/sprint7c/manifests/{exp2_public_benchmark_protocol,exp2_public_benchmark_manifest}.json`; `results/summaries/sprint7c_standalone_experiments/exp2_digits_{dev_lambda_grid,classifiers,assessment_runs,split_paired_summary,aggregate_summary}.csv`; [`02_reconstruction_vs_predictive_fidelity_across_tasks.{pdf,png}`](../figures/20261222/sprint7c/02_reconstruction_vs_predictive_fidelity_across_tasks.png).

---

### Experiment 3 — Production Software Reliability (`COMPLETE` on CPU; GPU scope `UNTESTED`)

- **Hypothesis:** Hardening the standalone SAE runtime with explicit input/config/schema validation and atomic checkpointing enables bit-exact restoration across fresh Python processes and fail-closed rejection of all malformed inputs/checkpoints while quantifying real layout/precision drift.
- **Experimental conditions & actual time:** `analysis/sprint7c_reliability.py` on CPU (`9.59s` total wall time, including `3.75s` for fresh-subprocess spawn + 60-step resume).
- **Results:**
  - **6.1 Checkpoint & Restoration (`3/3 EXACT ZERO`):** Uninterrupted (`120` steps) vs in-process restore (`60+60`), **fresh Python subprocess restore** (`60+60` in new OS process with scrambled initial RNGs), and serialization round-trip all yielded **`model_max_abs_diff = 0.0`**, **`optimizer_max_abs_diff = 0.0`**, exact Python/NumPy/Torch RNG restoration, `120/120` exact batch-index SHA-256 hashes, and `0.0` KL/EV/NLL diffs.
  - **6.2 Inference Consistency (4,096 assessment samples vs FP32 full-batch reference):**
    - `5× repeat (fp32, bs=4096)`: exact `0.0` across all tensors and metrics (`11.4 ms`, `359,973` samples/s).
    - `fp32 bs=16` & `bs=256`: exact `0.0` vs `bs=4096`.
    - `fp32 serial bs=1`: `xhat_diff = 1.91e-6`, `logit_diff = 7.63e-6` (`8.1e-6`), `kl_diff = 1.19e-7`, `nll_diff = 0.0` (expected BLAS GEMV vs GEMM rounding).
    - `fp64 bs=4096`: `xhat_diff = 9.54e-7`, `logit_diff = 6.68e-6`, `kl_diff = 3.58e-7`.
    - **`bf16 bs=4096` & `bf16 serial bs=1`:** `native_logit_diff = 0.128`, **amplified ~29× through Top-K support flips to `xhat_diff = 1.030` and `patched_logit_diff = 3.719`** (aggregate `kl_diff = 4.13e-4`, `nll_diff = 1.25e-3`, `top1_diff = 7.3e-4`)—independently reproducing the bf16 Top-K amplification mechanism observed in ProGen-3!
  - **6.3 Operational Performance (CPU, 4 threads, `d=64, d_sae=256`):**
    - Training: `MSE-only = 110,863 samples/s (433 steps/s)`; `MSE+KL = 66,955 samples/s (262 steps/s)` (`1.66×` KL overhead).
    - Inference: `4.1k/s` (`bs=1`) → `43.3k/s` (`bs=16`) → `196.0k/s` (`bs=256`) → `360.0k/s` (`bs=4096`); `bf16 bs=4096` = `19.4k/s` on CPU.
    - Memory & I/O: Process max RSS `629 MiB`; peak traced Python heap `0.064 MiB`. Checkpoint `d_sae=256` = `421 KB` (`save 8.4 ms, load 1.6 ms`); scaled `d_sae=4096` = `6.36 MB` (`save 13.8 ms, load 4.6 ms`).
  - **6.4 Failure-Handling Audit (Genuine Defects Found & Fixed):**
    - **3 defects found in Sprint 7B prototype (`StandaloneTopKSAE`):** silently accepted `NaN` inputs, `k = 0`, and `k = 300 > d_sae = 256` without raising.
    - **Hardened Sprint 7C runtime (`HardenedStandaloneTopKSAE` + `load_validated_checkpoint` + `atomic_save_checkpoint` + `validate_normalization`):** **`12/12 PASS`** (fail-closed `ValueError` on NaN/Inf inputs, `k=0`, `k>d_sae`, wrong dim, wrong rank, missing checkpoint keys, truncated/corrupt file, bad norm shape, zero norm std, incompatible `d_in`; simulated crash during atomic write preserved prior valid file byte-for-byte with 0 leftover temp files).
    - **Untested condition (explicit):** GPU CUDA & ProGen-3 bf16 cross-process recovery (`UNTESTED` in this CPU session).
- **Artifacts & visualization:** `analysis/sprint7c_reliability.py`; `results/20261222/sprint7c/manifests/exp3_reliability_manifest.json`; `results/summaries/sprint7c_standalone_experiments/exp3_{checkpoint_recovery,inference_consistency,operational_performance,failure_handling_audit,reliability_matrix}.csv`; [`03_operational_reliability_and_repeatability.{pdf,png}`](../figures/20261222/sprint7c/03_operational_reliability_and_repeatability.png).

---

### Sprint 7C Verification, Git Ignore Accounting & Artifact Manifest

- **Tests executed (CPU-only, `CUDA_VISIBLE_DEVICES=""`):**
  - Focused Sprint 7C tests (`tests/test_sprint7c_standalone.py`): **4 passed, 0 failed, 0 skipped, 0 warnings in 7.27s**.
  - Full CPU regression suite (`CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`): **174 passed, 0 failed, 0 skipped, 23 unsuppressed warnings in 32.93s**.
- **Git tracking vs ignore status (verified via `git check-ignore`, no commit/force-add performed):**
  - Trackable (not ignored): `analysis/sprint7c_{standalone_replication,public_benchmark,reliability,figures}.py`, `tests/test_sprint7c_standalone.py`, `figures/20261222/sprint7c/*.{pdf,png}`, `project_reports/PROJECT_UPDATE_122226.md`.
  - Ignored by `.gitignore` (preserved locally on disk, not force-added): `results/20261222/sprint7c/manifests/*` (`.gitignore:27`) and `results/summaries/sprint7c_standalone_experiments/*` (`.gitignore:29`).
- **ProGen-3 qualification boundary:** All Sprint 7C evidence is from isolated non-biological CPU benchmarks. ProGen-3 production qualification (Gate Q), independent confirmation (Gate W, 368 reserved proteins untouched), and causal promotion (Gate F) remain unchanged (`BLOCKED` / `NOT RUN` / `BLOCKED`).

---

## Dictionary-Wide Observational Biological Feature Discovery on Frozen Trial 140 SAE

**Status:** `COMPLETE` (Observational Discovery; Independent Confirmation `NOT RUN`, Causal Validation `BLOCKED`)

### 1. Scientific Motivation & Hypothesis
Following repository consolidation and locking of the 268.4M-token Trial 140 reference SAE (`d_sae=32,768`, `k=32`, seed `42`), we conducted the first comprehensive dictionary-wide observational biological feature discovery screen on frozen Trial 140 without retraining or modifying checkpoints. Because Trial 140 was trained exclusively on benign non-S1A proteins (`train_cohort.csv`, `0` S1A sequences), screening `s1a70_val` tests whether an out-of-distribution benign-trained sparse dictionary organizes S1A serine-protease family, motif, subfamily, and reviewed non-S1A domain structure.

### 2. Models, Datasets, Provenance, and Preflight Validation
- **Frozen checkpoint:** `results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt` (verified SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`; `ScreeningSAE`, `architecture=topk`, `d_in=384`, `d_sae=32,768`, `k=32`, `tokens_processed=268,435,456`, `normalization_sha256=6bf6d06cbb50db4d98c10e817ffb5ed2c7ff4870023abf690e64c1eccf078fc5`).
- **Historical 4K separation:** Legacy 4,096-D candidate IDs (`1, 727, 1644, 2942, 3228, 3256`) were strictly excluded from Trial 140 candidate pathways.
- **Validation cohort & alignment:** `data/processed/s1a70/s1a70_val.csv` (`8,354` sequences, `3,800` 70%-identity MMseqs2 clusters) aligned 100% with `data/embeddings/s1a70_val_layer6_raw.pt` (`lengths == AA + 4`, `0` boundary errors across all `8,354` sequences, byte-identical to `data/embeddings_memmap/layer6/s1a70_val_acts.f16.bin`). Four special tokens (`BOS, 1, 2, EOS`) per sequence were excluded via `clm_residue_mask`.
- **Reserved Gate W confirmation exclusion:** Preflight revealed all `368` reserved confirmation proteins (`results/20261210/sprint4/data/final_cohort.csv`) lie inside `s1a70_val` across `368` clusters (`726` total sequences). All `726` sequences sharing accession, sequence, or `cluster_id` with `final_cohort.csv` were strictly excluded (`0` leakage), leaving **`7,628` eligible sequences (`3,432` clusters; `2,010,985` residue tokens)**: `3,059` S1A (`686` clusters) vs `4,569` reviewed non-S1A background (`2,746` clusters). `s1a70_test` remained untouched.
- **Streaming validation:** Sparse top-k streaming aggregation matched an independent dense forward pass on `8` sequences (`atol <= 1e-5`, exact argmax and global counts).
- **Cached-vs-live caveat:** `s1a70_val_layer6_raw.pt` belongs to the same ProGen-3 112M layer-6 cached extraction family used without re-extraction to train Trial 140 (`BG all-token mean cosine = 0.9961`, `max_std = 524.40 vs 525.74`), while live GPU re-extraction verification remains `PARTIAL` pending explicit GPU authorization.

### 3. Annotation Contract & Confounder Audit
- **Co-extensive primary labels:** `class_label == 1` and `has_ipr001314 == True` are 100% identical (`3,059` S1A vs `4,569` verified reviewed non-S1A background queried `NOT IPR001314 / PS00134 / PS00135 / PF00089`).
- **Swiss-Prot vs TrEMBL confounder:** Background is `100%` reviewed Swiss-Prot (`4,569/4,569`), whereas S1A is `4.6%` reviewed (`140/3,059` across `27` clusters) and `95.4%` unreviewed TrEMBL (`2,919/3,059`). Added dedicated `s1a_reviewed_only` confounder-control screen (`140` reviewed S1A vs `4,569` reviewed BG; unreviewed S1A coded `UNKNOWN`).
- **PF00089:** Unavailable (`0` independently annotated positives in `s1a70_val`).
- **Strict negative contract vs exploratory screens:** Cross-cohort `ps00134_vs_verified_bg`, `ps00135_vs_verified_bg`, and `both_prosite_motifs_vs_verified_bg` code unannotated S1A sequences as `UNKNOWN` (excluded). Within-S1A motif/subfamily screens (`within_s1a_ps00134`, `within_s1a_ps00135`, `within_s1a_both_motifs`, `within_s1a_ipr050127`, `within_s1a_ipr050430`, `within_s1a_ipr051487`) and within-BG reviewed InterPro screens (`bg_ipr027417`, `bg_ipr036291`, `bg_ipr029063`, `bg_ipr013785`) are explicitly labeled `EXPLORATORY` because absence of a cross-reference is not verified biological absence.

### 4. Methodology & Controls
- **Dictionary-wide streaming extraction:** All `32,768` latents streamed on CPU (32 threads, batch size `16,384` tokens, zero dense `[T, 32768]` allocation), accumulating sparse sequence-level `max_act`, `mean_act_incl_zeros`, `mean_nonzero_act`, `active_count`, `frac_active_tokens`, `binary_firing`, `top3_mean_act`, and 0-based `argmax_pos` (no automatic `+1` shift).
- **Cluster-aware statistical inference:** Vectorized Liang-Zeger CR1 cluster-robust sandwich `t`-test (`df = G - 1`, verified identical to `statsmodels` `OLS(..., cov_type='cluster', use_t=True)` to `1e-10`) paired with `B=1,000` two-sided cluster-block permutations on cluster-averaged activations, with Benjamini-Hochberg FDR within each concept's estimable family (`bh_preserving_missing`) and globally across concepts.
- **Preliminary representation baselines:** 5-fold cluster-stratified CV out-of-fold single-best-direction AUROC & AUPRC (training-fold z-score calibrated) with `B=1,000` paired cluster-level bootstrap 95% CIs (no DeLong for AUPRC), comparing Trial 140 (`32,768`) against width-matched untrained Random TopK-32 (`32,768`), Historical 4K SAE (`4,096`, trained on S1A+BG), Random ReLU (`4,096`), Native ProGen-3 (`384`), train-only PCA (`384`/`32`), and Random Projection (`384`).

### 5. Quantitative Results
- **Dictionary activity (`2,010,985` residue tokens):** `30,319` active latents (`92.53%`), `2,449` dead/constant latents (`7.47%`), `24,575,298` sequence-latent nonzeros; extraction completed in `137.1s` (`14,665 tokens/s`, peak RSS `10.0 GB`; total pipeline `948.3s`).
- **Primary S1A family (`s1a_class_label`, `3,059` vs `4,569`; `686` vs `2,746` clusters):** `23,855` latents pass `q_CR1 < 0.01 & p_perm < 0.05`, including `488` broad family (`AUROC >= 0.85`, `>=20` pos clusters), `157` high-specificity, `363` low-prevalence specialized, and `5,292` negative-association latents. Full-cohort vs reviewed-only AUROC correlates at **Pearson `r = 0.9405`** (`580` latents achieve `AUROC >= 0.85, q < 0.01` on `s1a_reviewed_only`).
- **Leading verified S1A candidates vs confounder finding:**
  - `L25203` has highest raw S1A AUROC (`0.9894`, `AUPRC 0.9741`) **but fires on `92.4%` of background proteins** (`2,542` BG clusters) on conserved cysteines (`C`) — demonstrating why AUROC alone does not prove family specificity.
  - High-specificity broad S1A candidates: `L31106` (`AUROC 0.9882`, `AUPRC 0.9867`, `pos=97.9%` / `neg=7.8%`, reviewed `0.9914`, `663` S1A clusters; peaks on `WVLTA[A/R]HC`), `L29877` (`AUROC 0.9881`, `AUPRC 0.9872`, `pos=97.9%` / `neg=11.4%`, reviewed `0.9960`, `PS00134 vs BG AUROC = 0.9998`), `L20623` (`0.9873`, reviewed `0.9960`), `L15855` (`0.9829`, `neg=3.6%`), `L1809` (`0.9810`, `neg=3.1%`), `L16688` (`0.9797`, reviewed `0.9968`).
- **Exploratory within-S1A motif & subfamily discovery (independent of S1A family AUROC):**
  - `within_s1a_ps00134`: `1,466` latents (`q < 0.01 & p_perm < 0.05`), led by `L10625` (`AUROC 0.9264`, `AUPRC 0.9818`, `q = 5.5e-67`, `488` pos clusters) and `L2971` (`0.9116`).
  - `within_s1a_ps00135`: `447` latents (`15` with `AUROC >= 0.85`), led by `L417` (`AUROC 0.9025`, `AUPRC 0.9600`, `q = 5.6e-31`, `438` pos clusters; single-residue peak on `GDSGGP` at `mean_rel_pos = 0.766`), `L11518` (`0.9004`), `L25191` (`0.9001`); `77/130` (`59%`) of latents with within-S1A `PS00135 AUROC >= 0.70, q < 0.01` do NOT reach S1A family `AUROC >= 0.85`.
  - `within_s1a_ipr050127`: `L5437` (`AUROC 0.9104`, `q = 1.1e-20`, `s1a_reviewed_only AUROC = 0.5083`).
- **Exploratory reviewed background domains:** `L5480` (`IPR027417` P-loop NTPase: `AUROC 0.9734`, `AUPRC 0.9127`, `152` clusters; peak on Walker-A `GSGKST`), `L13693` (`IPR036291` NAD(P): `AUROC 0.9738`, `88` clusters), `L18364` (`IPR029063` SAM-MT: `AUROC 0.9889`, `81` clusters), `L28986` (`IPR013785` TIM barrel: `AUROC 0.9765`, `58` clusters).
- **Negative S1A associations:** `L10636` (`AUROC 0.1274`, `q = 7.5e-123`, reviewed `0.1227`; background ABC-transporter `LSGG` motif).
- **Preliminary representation baselines (negative superiority finding preserved):** On full S1A vs BG 5-fold cluster-CV OOF, `trial_140_sae_max` (`AUROC 0.9890 [0.9833, 0.9933]`, `AUPRC 0.9774 [0.9619, 0.9881]`) did **not** exceed width-matched untrained `random_32768_topk32_max` (`0.9915`, `Δ = +0.0025 [-0.0016, +0.0071]`), `native_progen3_384_max` (`0.9947`, `Δ = +0.0057 [+0.0024, +0.0098]`), `pca_384_train_only_mean` (`0.9971`, `Δ = +0.0081 [+0.0045, +0.0128]`), or S1A-trained `historical_4k_sae_max` (`0.9976`, `Δ = +0.0085 [+0.0046, +0.0136]`).

### 6. Artifacts, Tests, Limitations, and Next Steps
- **Code & tests:** `analysis/interpretability/trial_140_feature_discovery.py`, `analysis/visualization/trial_140_feature_discovery_figures.py`, `experiments/biological_feature_discovery/run_trial_140_feature_discovery.py`, `tests/test_trial_140_feature_discovery.py`.
- **Canonical summaries:** `results/summaries/trial_140_feature_discovery/` (full sparse matrices & `feature_associations.csv.gz` in local git-ignored `results/20261222/trial_140_feature_discovery/`).
- **Publication figures (300-DPI PNG tracked + PDF/SVG local):** `figures/biological_feature_discovery/{dictionary_biological_association_landscape,biological_feature_atlas,representative_latent_activation_profiles,representation_baseline_comparison}.png` (indexed in `figures/figure_manifest.csv`, captions in `figures/biological_feature_discovery/README.md`).
- **Limitations:** Observational only (no causal or biochemical claims); within-S1A motif comparators lack verified biological negatives; exact catalytic residue localization cannot be inferred from sequence-level cross-references; single-direction S1A family AUROC is already saturated in ProGen-3 layer 6; live GPU re-extraction check remains `PARTIAL`.
- **Recommended next experiment:** Coordinate-level PROSITE/Walker-A motif scanning on eligible `s1a70_val` to establish explicit residue-level positive/negative contracts, followed by cross-seed correspondence (seeds 42/43/44) and out-of-sample replication on `s1a70_test`.

---

## Trial 140 Incremental Interpretability — Phase 0: Repository and Evidence Readiness

### Research question
Does the existing repository state, canonical summary inventory, baseline comparison design, annotation metadata, and statistical methodology support a scientifically valid assessment of whether the frozen Trial 140 SAE (`32,768` latents, `TopK=32`) provides measurable incremental interpretability, representational specificity, or explanatory value beyond native ProGen-3 hidden representations, PCA, and untrained random Top-K projections?

### Motivation
Preceding observational discovery on non-reserved `s1a70_val` identified `488` broad S1A-associated latents (`AUROC >= 0.85`, cluster-robust `q < 0.01`), yet preliminary single-direction 5-fold cluster-CV baselines showed Trial 140 (`AUROC 0.9890`, `AUPRC 0.9774`) trailing untrained width-matched Random 32K TopK-32 (`0.9915 / 0.9913`), native ProGen-3 max (`0.9947 / 0.9943`), and PCA-384 mean (`0.9971 / 0.9963`). Before conducting deeper multi-phase evaluation of incremental SAE value (Phases 1–4), a bounded readiness audit is required to verify repository integrity, identify baseline fairness asymmetries, audit annotation/ascertainment confounding, and bound the validity of existing uncertainty estimates.

### Experimental or analytical methodology
- **Scope:** Strictly read-only CPU inspection of committed Git state, documentation (`AGENTS.md`, `README.md`, `docs/*.md`), chronological logs (`project_reports/PROJECT_UPDATE_121326.md`, `project_reports/PROJECT_UPDATE_122226.md`), and canonical summaries under `results/summaries/independent_replication/`, `results/summaries/behavioral_error_and_diversity/`, and `results/summaries/trial_140_feature_discovery/`. No new model forwards, retraining, GPU workloads, external downloads, or reserved-data reads were executed.
- **Model provenance:** Frozen Trial 140 reference (`results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt`, SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`; ProGen-3 112M tuple index 6, `d_in=384`, `d_sae=32,768`, `k=32`, seed `42`, `268,435,456` benign training tokens).
- **Protected-data boundary:** Exclusion of the 368-protein reserved Gate W confirmation cohort (`726` sequences / `368` clusters excluded from `s1a70_val`) was verified exclusively via committed manifests (`preflight_report.json`, `annotation_support.csv`) without opening reserved outcome-bearing files.
- **Audit dimensions:** (1) Git/documentation state, (2) aggregate evidence reconciliation against canonical CSVs, (3) 10-axis baseline fairness audit, (4) annotation/ascertainment metadata audit on non-reserved `eligible_sequences.csv`, (5) statistical validity and post-selection CI audit, and (6) 9-claim evidence-standard table.

### Results
- **Repository state (newly verified):** Branch `main`, local `HEAD` and remote `origin/main` both match expected starting commit `c339c2b0c7a3f306eebcc6622cb213c212509d05` (`0` intervening commits), `progen3` submodule clean at `5c8c88c`, working tree clean prior to this log update. Minor doc drift noted: `README.md`, `docs/results_index.md`, and `docs/research_status.md` still cite pre-`c339c2b` counts (89 figures, 174 tests) versus current `93` PNG figures and `180` CPU tests; two local git-ignored legacy summary folders (`sprint7b_quantitative_characterization/`, `sprint7c_standalone_experiments/`) remain on disk.
- **Reconciliation of previously reported metrics against canonical summaries (verified exact):**
  - Replication (`results/summaries/independent_replication/final_seed_metrics.csv`, `exp3_dictionary_diversity_seed_summary.csv`, `n=3` seeds `42/43/44` at `268.4M` tokens): Trial 140 mean relative NLL degradation `5.618%` (SD `0.055 pp`), KL `0.13350`, training utilization `91.44%` (validation utilization `90.76%`), inverse-Simpson effective size `1,238.0` mass / `1,506.3` freq, top-1% mass share `35.74%`; Trial 40 `6.612%` (SD `0.037 pp`), KL `0.14048`, training utilization `99.13%`.
  - Cross-seed coverage (`exp4_coverage_adjusted_correspondence.csv`, 32-protein internal assessment panel): `87.2–87.3%` of Trial 140 slots (`28,598–28,600/32,768`) unassessable (`<10` firings); assessable mean activation `r ≈ 0.546` vs `0.002–0.003` controls.
  - Observational discovery (`results/summaries/trial_140_feature_discovery/`): `7,628` non-reserved sequences across `3,432` clusters (`3,059` S1A / `686` clusters; `4,569` verified reviewed BG / `2,746` clusters; `340` BG seqs / `183` clusters overlapping `development_cohort.csv`; `726` seqs / `368` reserved Gate W clusters excluded). Preliminary 5-fold cluster-CV OOF AUROC / AUPRC verified exact: Trial 140 `0.9890 / 0.9774`, Random 32K TopK-32 `0.9915 / 0.9913`, Native ProGen-3 max `0.9947 / 0.9943`, PCA-384 mean `0.9971 / 0.9963`.
- **Newly identified baseline fairness asymmetries (critical):**
  1. *Training-corpus S1A exposure asymmetry:* PCA (`384`/`32`) and Historical 4K SAE were fit on `s1a70_train` (which **included S1A proteases**; PCA PC #1 alone separates S1A at `0.9971`), whereas Trial 140 was trained strictly on benign non-S1A proteins (`train_cohort.csv`, `0` S1A sequences).
  2. *Pooling asymmetry:* Native and PCA-384 were evaluated under both `max` and `mean` pooling in `preliminary_baseline_comparison.csv`, whereas Trial 140 and Random 32K TopK-32 were evaluated under `max` pooling only (despite `multi_summary_sensitivity.csv` showing Trial 140 `mean_act_incl_zeros` descriptive AUROC `0.9941` vs `0.9894` for `max_act`).
  3. *Signed vs non-negative search & pre-filtering:* Native/PCA/Random-384 allowed signed directions (`±1`, 2× effective directions) and used top-64 `|r|` pre-filtering before exact AUROC, whereas SAE/Random-TopK used non-negative `+1` exact full-width search across `32,768` or `4,096` directions.
  4. *Single-seed variance:* Only 1 seed per model (Trial 140 seed `42`; 1 draw per random projection) was evaluated in baselines.
- **Annotation/ascertainment audit (newly quantified on eligible `7,628` sequences):**
  - Background: `4,569/4,569` (`100.00%`) reviewed Swiss-Prot, `2,746` clusters (`1.66` seq/cluster), length mean `265.2` / median `267.0` (IQR `240–295`), `1,178` taxa.
  - S1A positive: `140/3,059` (`4.58%`) reviewed Swiss-Prot across **only `27` clusters** (`2,919` unreviewed TrEMBL across `677` clusters), `686` total clusters (`4.46` seq/cluster, max `322`), length mean `261.4` / median `259.0` (IQR `247–273`), `773` taxa.
  - Missing metadata: No Pfam column (`PF00089` = `0` positives), no ScanProsite/InterProScan residue coordinates, and no explicit negative catalog for within-S1A unannotated entries.
- **Statistical validity audit (newly identified):** Paired cluster-level bootstrap CIs (`B=1,000`) in `preliminary_baseline_comparison.csv` resample **already-selected OOF score vectors** rather than re-running inner fold selection inside each bootstrap replicate; they therefore capture evaluation-cluster variance conditional on fixed selected directions and omit selection/initialization variance and multiple-baseline multiplicity.

### Interpretation
The repository IS ready for structured aggregate evaluation of incremental SAE value (Phases 1–4), **provided** that existing predictive baseline comparisons are explicitly treated as confounded and incomplete rather than definitive. Specifically, while the existing evidence clearly does **not** demonstrate incremental predictive benefit for Trial 140 over simpler representations, it also cannot yet conclude a clean negative without accounting for the `s1a70_train` S1A-exposure advantage given to PCA/4K-SAE, the omitted `mean`-pooling Trial 140 baseline, the severe reviewed-vs-unreviewed ascertainment imbalance (`27` reviewed S1A clusters), and post-selection CI conditioning.

### Limitations and potential confounders
- Bounded read-only readiness audit (no new computational experiments or re-fitted baselines executed in Phase 0).
- Live GPU cached-vs-live ProGen-3 activation equivalence remains `PARTIAL`.
- `340` eligible background sequences (`183` clusters) overlap `development_cohort.csv` used during Trial 140 Optuna screening.
- Repeated exploratory use of `s1a70_val` precludes treating any `s1a70_val` result as independent confirmation.

### Generated artifacts
- No new code, CSVs, or figures were generated during Phase 0 (bounded readiness assessment only).
- Canonical references verified:
  - [`results/summaries/trial_140_feature_discovery/preflight_report.json`](../results/summaries/trial_140_feature_discovery/preflight_report.json)
  - [`results/summaries/trial_140_feature_discovery/experiment_manifest.json`](../results/summaries/trial_140_feature_discovery/experiment_manifest.json)
  - [`results/summaries/trial_140_feature_discovery/preliminary_baseline_comparison.csv`](../results/summaries/trial_140_feature_discovery/preliminary_baseline_comparison.csv)
  - [`results/summaries/trial_140_feature_discovery/annotation_support.csv`](../results/summaries/trial_140_feature_discovery/annotation_support.csv)
  - [`results/summaries/trial_140_feature_discovery/statistical_analysis_report.md`](../results/summaries/trial_140_feature_discovery/statistical_analysis_report.md)
  - [`results/summaries/independent_replication/final_seed_metrics.csv`](../results/summaries/independent_replication/final_seed_metrics.csv)
  - [`results/summaries/behavioral_error_and_diversity/exp3_dictionary_diversity_seed_summary.csv`](../results/summaries/behavioral_error_and_diversity/exp3_dictionary_diversity_seed_summary.csv)
  - [`results/summaries/behavioral_error_and_diversity/exp4_coverage_adjusted_correspondence.csv`](../results/summaries/behavioral_error_and_diversity/exp4_coverage_adjusted_correspondence.csv)

### Computational resources
- **Host:** `coltrane.egr.duke.edu`
- **Python environment:** `/home/svs25/.conda/envs/sae/bin/python` (Python `3.10.20`)
- **Compute:** CPU-only read-only inspection (`0` GPU usage; `<5s` total runtime; negligible RAM).
- **Commands executed:** `git branch --show-current`, `git rev-parse HEAD`, `git rev-parse origin/main`, `git log -n 8 --oneline --decorate`, `git submodule status`, `git status -sb`, read-only Python pandas verification of committed canonical CSVs, and `git diff --check`.

### Scientific status
`COMPLETE` (Phase 0 bounded repository and evidence readiness assessment).

### Recommended next step
Proceed to **Phase 1 (Evaluate the Robustness of Existing Predictive Claims)** upon user approval, focusing on quantifying effective cluster sample sizes, review-status/length/cluster-size imbalance, paired aggregate AUROC/AUPRC differences, and baseline comparability limits before assessing non-AUROC representational quality in Phase 2.


---

## Comparative Representation Interpretability and Specificity

### Stage 1 — Resolve Common-Support Confounding and Equalize Baseline Fairness

#### 1. Scientific Question & Hypothesis
- **Research question:** Does the apparent single-direction predictive parity or advantage of simpler representations (native ProGen-3 layer-6 activations, PCA, and untrained random Top-K projections) over the frozen Trial 140 SAE (`32,768` latents, `TopK=32`, seed `42`, `268,435,456` benign tokens) persist once (a) review-status ascertainment confounding (`100%` reviewed Swiss-Prot background vs `4.58%` reviewed S1A) is quantified and controlled via a curation-matched TrEMBL background cohort, (b) a convergent-triad hard-negative cohort of non-S1A serine proteases (S8 subtilisins, `IPR000209`) is evaluated, and (c) baseline fairness is equalized across training-corpus exposure (benign-only PCA fit on Trial 140's exact non-S1A training corpus), pooling modes (`max` and `mean`), sequence- vs cluster-level weighting, and multi-seed random projection initialization variance (`5` independent seeds)?
- **Hypotheses (kept open to positive, negative, and inconclusive outcomes):**
  - *H1 (Ascertainment sensitivity):* Removing the severe Swiss-Prot-vs-TrEMBL curation contrast (`SMD = -6.46`) will test whether S1A separation reflects biological fold/family structure or curation artifacts, while Kish effective cluster analysis will reveal how severely cluster-size skew inflates nominal precision.
  - *H2 (Baseline fairness equalization):* Refitting PCA on Trial 140's benign-only training corpus (`0` S1A sequences) and adding `mean`-pooled Trial 140 will eliminate the artificial advantage of `s1a70_train`-fit PCA, exposing the true relative standing of learned Trial 140 vs native ProGen-3, corpus-matched PCA, and multi-seed untrained Random 32K TopK-32.
  - *H3 (Hard-negative discrimination):* Separating S1A chymotrypsin-fold serine proteases from convergent-triad S8 subtilisins (`IPR000209`) will test whether Trial 140's learned sparse dictionary improves fold-specific single-direction discrimination over simpler representations.

#### 2. Experimental Population, External Data Provenance, and Anti-Leakage Verification
- **Frozen models (untouched):** ProGen-3 112M (`revision 006a4f9bde532c0813d7b7d52838b24f9f3adfb1`, verified `backbone_fingerprint = 88fa87ffbca6a5da6975f0dc424da661d4251733339f6b247711617437a02162`, hidden tuple index `6`, `d_in=384`); Trial 140 SAE (`results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt`, SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`; normalization SHA-256 `6bf6d06cbb50db4d98c10e817ffb5ed2c7ff4870023abf690e64c1eccf078fc5`).
- **Protected reserved confirmation cohort:** Completely untouched (`reserved_368_confirmation_untouched: true`). The 726 excluded sequences across 368 reserved Gate W clusters were never loaded or opened. Anti-leakage screening was performed against the complete `s1a70_{train,val,test}.csv` superset (`54,635` reference sequences), which strictly covers both Trial 140's training corpus (`train_cohort.csv`) and the 368-protein reserved cohort (`final_cohort.csv`) without opening any reserved file.
- **Live-vs-cached ProGen-3 activation equivalence (newly verified on GPU 5):** Evaluated on `8` non-reserved `s1a70_val` proteins (`P49863`, `Q9UNI1`, `Q9Y337`, `P24158`, `P00758`, `P07146`, `P07647`, `Q28153`), passing with `max relative L2 error = 0.002253` and `min mean cosine = 0.999855` (resolving the prior `PARTIAL` live-vs-cached equivalence check for ProGen-3 layer-6 extraction).
- **Strictly vetted external UniProtKB fetches (`release 2026_04`, `04-November-2026`; logged in [`external_data_provenance.json`](../results/summaries/trial_140_incremental_value/external_data_provenance.json)):**
  1. *Unreviewed TrEMBL background:* Fetched across 7 length bins (`[180, 320]` AA, `reviewed:false AND xref:InterPro-*` excluding S1A/trypsin InterPro/PROSITE/Pfam IDs `IPR001314`, `IPR001254`, `IPR009003`, `IPR043504`, `PS00134`, `PS00135`, `PF00089`), yielding `5,935` deduplicated candidates (`2026-12-22T23:29:32Z–23:30:52Z`). MMseqs2 screening removed `264` exact accession/sequence duplicates, `0` remote S1A homologs (`min_seq_id=0.30, cov=0.50, e=1e-3`), and `2,702` sequences at `>=70%` identity / `>=80%` coverage against `s1a70_{train,val,test}`, retaining **`2,969` clean TrEMBL background sequences across `2,183` 70%-ID clusters** with verified **`0` post-filter 70%-ID hits** against `s1a70_{train,val,test}`. Combined with `142` reviewed Swiss-Prot background sequences (`seed=42`) and all `3,059` S1A sequences to form the curation-matched cohort (`4.58%` vs `4.56%` reviewed).
  2. *S8 subtilisin convergent-triad hard negatives:* Fetched from UniProtKB (`xref:InterPro-IPR000209 AND length:[180 TO 320]` excluding all S1A/trypsin xrefs; `5,988` total matching in UniProt, `2,000` fetched at `2026-12-22T23:31:26Z`, `1,975` unique canonical sequences). MMseqs2 removed `6` exact duplicates, `0` remote S1A homologs, and `7` 70%-ID hits against `s1a70_{train,val,test}`, retaining **`1,962` clean S8 subtilisin sequences across `1,671` 70%-ID clusters** (`1,174` taxa; verified **`0` post-filter 70%-ID hits** against `s1a70_{train,val,test}`).
  3. ProGen-3 112M layer-6 hidden states were extracted for all `4,931` newly fetched sequences (`1,242,677` residue tokens) in `89.25s` on verified idle GPU 5 (`NVIDIA L40S`, `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`).

#### 3. Statistical Methodology & Equalized Baseline Design
- **Corpus-matched PCA (`pca_384_corpus_matched`, `pca_32_corpus_matched`):** Fit exclusively on `400,000` residue tokens sampled (`seed=42`) from `1,506` sequences in Trial 140's exact benign-only training corpus (`results/20261210/sprint4/data/train_index.csv`, `5,136` total sequences, **`0` S1A sequences**; top-32 EVR `43.22%`). Non-equivalent `s1a70_train` PCA (`pca_384_s1a70_train_non_equiv`, which included S1A proteases during PCA fitting) was explicitly segregated as a non-equivalent contrast.
- **Multi-seed width-matched Random 32K TopK-32:** `5` independent random seeds (`1001, 1002, 1003, 1004, 1005`), reporting initialization `mean ± SD` across seeds alongside conditional cluster-bootstrap CIs.
- **Equalized pooling, weighting, and CV:** All representations evaluated under **both `max` and `mean` residue pooling** using 5-fold cluster-stratified CV (`seed=42`, full inner-fold direction search, training-fold z-score calibration across folds) with `B=1,000` paired cluster-level bootstrap 95% CIs (explicitly tagged `conditional_on_fixed_5fold_oof_predictions`). Every cohort reports both **sequence-weighted** and **cluster-weighted** (`w_i = 1 / cluster_size`) OOF AUROC, OOF AUPRC, paired `Δ` vs pooling-matched Trial 140, and exact **no-skill AUPRC reference levels** (positive prevalence under each weighting).

#### 4. Quantitative Results

##### 4.1 Population Composition, Ascertainment Imbalance, and Kish Effective Sample Size
From [`population_composition.csv`](../results/summaries/trial_140_incremental_value/population_composition.csv) and [`effective_sample_size.csv`](../results/summaries/trial_140_incremental_value/effective_sample_size.csv):

| Cohort | Seq ($N_{\text{pos}} / N_{\text{neg}}$) | Clusters ($G_{\text{pos}} / G_{\text{neg}}$) | Pos / Neg Reviewed (%) | `SMD_rev` | Pos / Neg Mean Len (`SMD_len`) | Pos / Neg Kish $G_{\text{eff}}$ | No-Skill AUPRC (Seq / CW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_eligible` | `7,628` (`3,059 / 4,569`) | `3,432` (`686 / 2,746`) | `4.58% / 100.0%` | `-6.457` | `261.4 / 265.2` (`-0.128`) | `31.5 / 1,158.2` | `0.401 / 0.200` |
| `reviewed_only_original` | `4,709` (`140 / 4,569`) | `2,773` (`27 / 2,746`) | `100.0% / 100.0%` | `0.000` | `257.7 / 265.2` (`-0.275`) | **`2.74`** `/ 1,158.2` | `0.030 / 0.010` |
| `curation_matched` | `6,170` (`3,059 / 3,111`) | `3,003` (`686 / 2,317`) | `4.58% / 4.56%` | `+0.001` | `261.4 / 246.8` (`+0.435`) | `31.5 / 1,430.7` | `0.496 / 0.228` |
| `hard_negative_s8` | `5,021` (`3,059 / 1,962`) | `2,357` (`686 / 1,671`) | `4.58% / 0.10%` | `+0.299` | `261.4 / 260.9` (`+0.015`) | `31.5 / 1,187.4` | `0.609 / 0.291` |

- **Critical effective sample-size finding:** Under sequence weighting, the `3,059` S1A sequences (`686` clusters, max cluster `322`, top-10 clusters `45.1%` of S1A sequences) yield only **`31.46` Kish effective clusters** (`design effect = 97.25`), while `reviewed_only_original` (`140` S1A seqs / `27` clusters, max cluster `83` = `59.3%`) yields only **`2.74` Kish effective positive clusters** (`design effect = 51.03`), explaining the massive uncertainty of reviewed-only AUPRC estimates.

##### 4.2 Equalized Single-Direction Baselines Across Cohorts
From [`curation_matched_baselines.csv`](../results/summaries/trial_140_incremental_value/curation_matched_baselines.csv), [`hard_negative_baselines.csv`](../results/summaries/trial_140_incremental_value/hard_negative_baselines.csv), and [`multi_seed_random_variance.csv`](../results/summaries/trial_140_incremental_value/multi_seed_random_variance.csv) (all `Δ` are `Representation − Trial 140` matched by pooling):

| Cohort | Representation | Pool | Seq AUROC [95% CI] | Seq AUPRC | CW AUROC [95% CI] | CW AUPRC | CW ΔAUROC vs T140 [95% CI] | CW ΔAUPRC vs T140 [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `original_eligible` | **Trial 140 SAE (32K)** | `max` | `0.9890` [`0.9833, 0.9933`] | `0.9774` | `0.9812` [`0.9762, 0.9858`] | `0.9255` | `ref` | `ref` |
| `original_eligible` | Native ProGen-3 (384) | `max` | `0.9947` [`0.9916, 0.9970`] | `0.9943` | `0.9876` [`0.9818, 0.9923`] | `0.9757` | `+0.0064` [`+0.0015, +0.0113`] | `+0.0502` [`+0.0256, +0.0738`] |
| `original_eligible` | Corpus-Matched PCA-384 | `max` | `0.9902` [`0.9852, 0.9938`] | `0.9768` | `0.9791` [`0.9717, 0.9860`] | `0.9414` | `-0.0021` [`-0.0082, +0.0040`] | `+0.0159` [`-0.0182, +0.0461`] |
| `original_eligible` | Random 32K TopK (5-seed) | `max` | `0.9903 ± 0.0032` | `0.9906` | `0.9788 ± 0.0059` | `0.9646` | `-0.0024` (`2/5` > T140) | `+0.0390` (`5/5` > T140) |
| `original_eligible` | **Trial 140 SAE (32K)** | `mean` | `0.9923` [`0.9874, 0.9958`] | `0.9921` | `0.9810` [`0.9728, 0.9888`] | `0.9707` | `ref` | `ref` |
| `original_eligible` | Native ProGen-3 (384) | `mean` | `0.9830` [`0.9759, 0.9888`] | `0.9431` | `0.9770` [`0.9719, 0.9816`] | `0.8748` | `-0.0040` [`-0.0111, +0.0030`] | `-0.0958` [`-0.1274, -0.0622`] |
| `original_eligible` | Corpus-Matched PCA-384 | `mean` | `0.9902` [`0.9865, 0.9931`] | `0.9689` | `0.9812` [`0.9767, 0.9853`] | `0.8822` | `+0.0002` [`-0.0072, +0.0071`] | `-0.0885` [`-0.1194, -0.0546`] |
| `original_eligible` | Random 32K TopK (5-seed) | `mean` | `0.9963 ± 0.0018` | `0.9946` | `0.9915 ± 0.0036` | `0.9762` | `+0.0106` (`5/5` > T140) | `+0.0056` (`4/5` > T140) |
| `original_eligible` | *Non-equiv `s1a70_train` PCA-384** | `mean` | `0.9971` [`0.9955, 0.9982`] | `0.9963` | `0.9936` [`0.9914, 0.9957`] | `0.9822` | `+0.0126` [`+0.0060, +0.0195`] | `+0.0116` [`+0.0025, +0.0213`] |
| `curation_matched` | **Trial 140 SAE (32K)** | `max` | `0.9914` [`0.9872, 0.9946`] | `0.9890` | `0.9846` [`0.9775, 0.9909`] | `0.9578` | `ref` | `ref` |
| `curation_matched` | Native ProGen-3 (384) | `max` | `0.9938` [`0.9903, 0.9961`] | `0.9942` | `0.9874` [`0.9820, 0.9919`] | `0.9721` | `+0.0028` [`-0.0020, +0.0083`] | `+0.0142` [`-0.0047, +0.0365`] |
| `curation_matched` | Corpus-Matched PCA-384 | `max` | `0.9916` [`0.9877, 0.9944`] | `0.9931` | `0.9795` [`0.9718, 0.9864`] | `0.9655` | `-0.0051` [`-0.0120, +0.0017`] | `+0.0077` [`-0.0122, +0.0293`] |
| `curation_matched` | Random 32K TopK (5-seed) | `max` | `0.9897 ± 0.0040` | `0.9895` | `0.9790 ± 0.0059` | `0.9623` | `-0.0056` (`1/5` > T140) | `+0.0044` (`3/5` > T140) |
| `curation_matched` | **Trial 140 SAE (32K)** | `mean` | `0.9907` [`0.9851, 0.9948`] | `0.9909` | `0.9795` [`0.9714, 0.9874`] | `0.9653` | `ref` | `ref` |
| `curation_matched` | Native ProGen-3 (384) | `mean` | `0.9839` [`0.9782, 0.9880`] | `0.9657` | `0.9760` [`0.9704, 0.9812`] | `0.8868` | `-0.0036` [`-0.0110, +0.0044`] | `-0.0785` [`-0.1146, -0.0455`] |
| `curation_matched` | Corpus-Matched PCA-384 | `mean` | `0.9878` [`0.9814, 0.9924`] | `0.9739` | `0.9815` [`0.9760, 0.9864`] | `0.9221` | `+0.0020` [`-0.0052, +0.0085`] | `-0.0433` [`-0.0753, -0.0118`] |
| `curation_matched` | Random 32K TopK (5-seed) | `mean` | `0.9943 ± 0.0016` | `0.9941` | `0.9883 ± 0.0041` | `0.9767` | `+0.0088` (`5/5` > T140) | `+0.0113` (`5/5` > T140) |
| `hard_negative_s8` | **Trial 140 SAE (32K)** | `max` | `0.9931` [`0.9889, 0.9958`] | `0.9963` | `0.9834` [`0.9779, 0.9885`] | `0.9764` | `ref` | `ref` |
| `hard_negative_s8` | Native ProGen-3 (384) | `max` | `0.9976` [`0.9957, 0.9989`] | `0.9987` | `0.9937` [`0.9888, 0.9975`] | `0.9914` | `+0.0103` [`+0.0037, +0.0166`] | `+0.0150` [`+0.0072, +0.0224`] |
| `hard_negative_s8` | Corpus-Matched PCA-384 | `max` | `0.9957` [`0.9923, 0.9979`] | `0.9955` | `0.9915` [`0.9870, 0.9955`] | `0.9797` | `+0.0082` [`+0.0024, +0.0136`] | `+0.0032` [`-0.0139, +0.0176`] |
| `hard_negative_s8` | Random 32K TopK (5-seed) | `max` | `0.9904 ± 0.0036` | `0.9914` | `0.9814 ± 0.0059` | `0.9607` | `-0.0020` (`2/5` > T140) | `-0.0157` (`1/5` > T140) |
| `hard_negative_s8` | **Trial 140 SAE (32K)** | `mean` | `0.9918` [`0.9874, 0.9949`] | `0.9951` | `0.9782` [`0.9700, 0.9855`] | `0.9695` | `ref` | `ref` |
| `hard_negative_s8` | Native ProGen-3 (384) | `mean` | `0.9982` [`0.9971, 0.9990`] | `0.9989` | `0.9956` [`0.9940, 0.9972`] | `0.9910` | `+0.0175` [`+0.0105, +0.0254`] | `+0.0215` [`+0.0125, +0.0320`] |
| `hard_negative_s8` | Corpus-Matched PCA-384 | `mean` | `0.9970` [`0.9949, 0.9986`] | `0.9982` | `0.9938` [`0.9901, 0.9967`] | `0.9889` | `+0.0157` [`+0.0078, +0.0242`] | `+0.0194` [`+0.0089, +0.0304`] |
| `hard_negative_s8` | Random 32K TopK (5-seed) | `mean` | `0.9950 ± 0.0031` | `0.9974` | `0.9893 ± 0.0059` | `0.9862` | `+0.0112` (`5/5` > T140) | `+0.0167` (`5/5` > T140) |
| `hard_negative_s8` | *Non-equiv `s1a70_train` PCA-384** | `mean` | `0.9783` [`0.9687, 0.9853`] | `0.9869` | `0.9584` [`0.9481, 0.9688`] | `0.9374` | `-0.0197` [`-0.0303, -0.0088`] | `-0.0321` [`-0.0526, -0.0143`] |

#### 5. Scientific Interpretation (Balanced & Open to Negative Findings)
1. **Family-level S1A separation is genuine, not merely a Swiss-Prot curation artifact:** Matching reviewed proportion to `4.58%` vs `4.56%` (`SMD = +0.0006`) preserved high cluster-weighted AUROC (`0.976–0.988`) across all representations, and S1A vs convergent-triad S8 subtilisin separation remained `0.978–0.996` cluster-weighted AUROC.
2. **Equalizing corpus exposure and pooling exposed real artifacts in earlier baselines — but did NOT establish an overall single-direction predictive advantage for Trial 140:**
   - Removing S1A sequences from the PCA fit caused PCA-384 `mean` cluster-weighted AUPRC to drop by `-0.1000` on `original_eligible` (`0.9822 → 0.8822`), confirming Phase 0's concern about unequal training-corpus exposure. Under `mean` pooling on general background cohorts (`original_eligible`, `reviewed_only_original`, `curation_matched`), Trial 140 decisively beats both Native `mean` and benign-only PCA-384 `mean` on cluster-weighted AUPRC (`+0.043` to `+0.096`).
   - **However, the decisive negative finding stands:** Across **all four cohorts**, simpler or untrained representations match or outperform Trial 140 on single-direction family/fold prediction:
     - **Untrained 5-seed Random 32K TopK-32 `mean`** beats Trial 140 `mean` on **`5/5` seeds** on cluster-weighted AUROC in `original_eligible` (`+0.0106`), `curation_matched` (`+0.0088`), and `hard_negative_s8` (`+0.0112`), and on **`5/5` seeds** on cluster-weighted AUPRC in `curation_matched` (`+0.0113`) and `hard_negative_s8` (`+0.0167`).
     - **Native ProGen-3 layer-6 (`384` dims, zero SAE training)** beats Trial 140 across `original_eligible` (`max`: `+0.0502` CW AUPRC) and decisively beats Trial 140 on the **S1A vs S8 subtilisin convergent-triad hard-negative cohort** under **both `max` (`+0.0103` CW AUROC, `+0.0150` CW AUPRC) and `mean` (`+0.0175` CW AUROC, `+0.0215` CW AUPRC)**, as does benign-only Corpus-Matched PCA-384 (`mean`: `+0.0157` CW AUROC, `+0.0194` CW AUPRC).
     - Interestingly, under `max` pooling specifically, Trial 140 outperformed `4/5` Random 32K seeds on `curation_matched` CW AUROC (`0.9846` vs `0.9790±0.0059`) and `4/5` seeds on `hard_negative_s8` CW AUPRC (`0.9764` vs `0.9607±0.0187`), demonstrating why multi-seed variance matters and showing that the single-direction gap depends strongly on pooling geometry (`max` vs `mean`).
3. **Stage 1 Scientific Gate Decision:** **Single-direction family-level S1A prediction (even under curation matching and S8 hard negatives) does NOT justify the complexity of the learned Trial 140 SAE** — ProGen-3 layer 6 already encodes S1A fold identity linearly and cleanly in its native 384-D space, and random high-dimensional Top-K projections exploit that linear separability under `mean` pooling at least as well as Trial 140. Therefore, **any genuine scientific value of Trial 140 must lie beyond coarse family-level AUROC** — specifically in **Stage 2** dimensions: residue-level localization to curated catalytic/structural motifs, clean selectivity/monosemanticity (low background firing / false-positive rate), cross-seed reproducibility, and sparse feature decomposition.

#### 6. Limitations and Remaining Confounders
- **Residual taxonomic & length imbalance in `curation_matched`:** Because default UniProtKB REST search ordering returns dense groups of closely related TrEMBL entries and MMseqs2 70%-ID screening removed `2,702` sequences disproportionately from Swiss-Prot-overlapping length ranges, the retained `2,969` TrEMBL background sequences span `86` taxa (vs `773` in S1A) and a shorter mean length (`246.8` vs `261.4` AA, `SMD_length = +0.435`). By contrast, `hard_negative_s8` is tightly balanced on both length (`260.9` vs `261.4` AA, `SMD_length = +0.015`) and taxonomic breadth (`1,174` vs `773` taxa), making it a cleaner complementary stress test.
- **Conditional bootstrap CIs:** As documented in `ci_scope`, 95% cluster-bootstrap CIs resample fixed 5-fold OOF score vectors conditional on inner-fold direction selection; they quantify cluster-sampling uncertainty conditional on selected directions rather than full nested selection variance.
- **Residual `development_cohort.csv` overlap:** `340` reviewed background sequences (`183` clusters) in `original_eligible` remain in the discovery pool (not present in the `2,969` newly fetched TrEMBL or `1,962` S8 sequences, which were screened to `0` 70%-ID hits against all of `s1a70_{train,val,test}`).
- **Observational scope:** No causal interventions, steering, or protein generation were performed.

#### 7. Generated Artifacts
- **Code & tests:**
  - [`analysis/interpretability/incremental_value.py`](../analysis/interpretability/incremental_value.py)
  - [`experiments/incremental_interpretability/run_stage1_curation_and_baselines.py`](../experiments/incremental_interpretability/run_stage1_curation_and_baselines.py)
  - [`analysis/visualization/incremental_value_stage1_figures.py`](../analysis/visualization/incremental_value_stage1_figures.py)
  - [`tests/test_trial_140_incremental_value.py`](../tests/test_trial_140_incremental_value.py)
- **Canonical numerical summaries (`results/summaries/trial_140_incremental_value/`):**
  - [`population_composition.csv`](../results/summaries/trial_140_incremental_value/population_composition.csv)
  - [`effective_sample_size.csv`](../results/summaries/trial_140_incremental_value/effective_sample_size.csv)
  - [`curation_matched_baselines.csv`](../results/summaries/trial_140_incremental_value/curation_matched_baselines.csv)
  - [`hard_negative_baselines.csv`](../results/summaries/trial_140_incremental_value/hard_negative_baselines.csv)
  - [`multi_seed_random_variance.csv`](../results/summaries/trial_140_incremental_value/multi_seed_random_variance.csv)
  - [`external_data_provenance.json`](../results/summaries/trial_140_incremental_value/external_data_provenance.json)
  - [`experiment_manifest.json`](../results/summaries/trial_140_incremental_value/experiment_manifest.json)
  - [`README.md`](../results/summaries/trial_140_incremental_value/README.md)
- **Publication figures (300-DPI PNG only, registered in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv) and [`docs/results_index.md`](../docs/results_index.md)):**
  - [`figures/trial_140_incremental_value/01_cohort_ascertainment_and_effective_sample_size.png`](../figures/trial_140_incremental_value/01_cohort_ascertainment_and_effective_sample_size.png)
  - [`figures/trial_140_incremental_value/02_equalized_baselines_original_vs_curation_matched.png`](../figures/trial_140_incremental_value/02_equalized_baselines_original_vs_curation_matched.png)
  - [`figures/trial_140_incremental_value/03_hard_negative_s8_subtilisin_comparison.png`](../figures/trial_140_incremental_value/03_hard_negative_s8_subtilisin_comparison.png)
- **Local Git-ignored runtime artifacts:** `results/20261222/trial_140_incremental_value/` (raw UniProt TSVs, MMseqs2 logs, and extracted ProGen-3 `stage1_external_layer6_raw.pt`).

#### 8. Computational Resources & Executed Commands
- **Host:** `coltrane.egr.duke.edu`
- **Python environment:** `/home/svs25/.conda/envs/sae/bin/python` (Python `3.10.20`, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, pandas `2.3.3`)
- **GPU used (verified idle immediately before launch):** `CUDA_VISIBLE_DEVICES=5` (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `NVIDIA L40S`, `0 MiB` used, `0` active compute apps) for ProGen-3 layer-6 extraction (`89.25s`) and equalized SAE/Random/PCA representation extraction (`157.6s`).
- **Total wall runtime & memory:** `3,229.85s` (`53m56s`), peak RSS `16,990.06 MiB` (`~16.6 GiB`).
- **Exact commands executed:**
  - `/home/svs25/.conda/envs/sae/bin/python -m experiments.incremental_interpretability.run_stage1_curation_and_baselines --device cuda:0 --n-boot 1000 --seed 42`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.incremental_value_stage1_figures`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m pytest tests/test_trial_140_incremental_value.py -v -ra`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="/home/svs25/SAE/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`

#### 9. Scientific Status
`COMPLETE` — Stage 1 executed end-to-end with verified external provenance, zero anti-leakage hits, live-vs-cached ProGen-3 verification, equalized baselines across all four cohorts, PNG-only 300-DPI figures, and full CPU regression tests.

#### 10. Recommended Next Step
Await explicit user approval before launching **Stage 2 — Non-AUROC Mechanistic Interpretability & Specificity (The Crucial Test)** to evaluate whether Trial 140 provides measurable incremental value over Native ProGen-3, Corpus-Matched PCA, and 5-seed Random 32K TopK-32 on **residue-level motif localization** (exact PROSITE/UniProt active-site/catalytic-triad coordinates), **feature selectivity / firing sparsity** (background firing rate at high recall), **effective dictionary utilization**, and **cross-seed feature stability** (seeds 42/43/44).


---

### Stage 2 — Evaluate Whether Learned Sparse Representations Provide Additional Interpretability

#### 1. Scientific Question & Hypotheses
- **Research question:** Given Stage 1's negative result on coarse single-direction S1A family AUROC, does the frozen Trial 140 SAE (`32,768` latents, `TopK=32`, seed `42`, `268,435,456` benign tokens) provide measurable incremental interpretability over Native ProGen-3 layer-6 (`384`), benign-only Corpus-Matched PCA (`384`/`32`), and 5-seed untrained Random 32K TopK-32 (`1001–1005`) on:
  1. **Sparse specificity** under hard `<5%` and `<1%` background firing-rate ceilings on **both `curation_matched` and `hard_negative_s8`**,
  2. **Residue-level active-site localization** (`PS00134` 6-AA His motif, `PS00135` 12-AA Ser motif, and UniProtKB `ACT_SITE` 1-AA catalytic His & Ser) plus a **neutral empirical test of `max`-vs-`mean` pooling**, and
  3. **Within-family S1A discrimination** (`PS00134`, `PS00135`, and authoritative UniProt EC S1-pocket specificity)?
- **Stance:** Strictly neutral and open to positive, mixed, or negative outcomes; no assumption that Trial 140 must outperform simpler baselines or that `max`/`mean` pooling corresponds to local motifs vs global folds.

#### 2. Authoritative Residue & Functional Annotation Provenance
- **UniProtKB REST API (`release 2026_04`, `04-November-2026`; logged in [`stage2_external_provenance.json`](../results/summaries/trial_140_incremental_value/stage2_external_provenance.json)):** Queried all `3,059` eligible S1A accessions (`uniprot_s1a_active_site_ec_merops.tsv`, SHA-256 `ec78863353fa3d88...`, `3,059` returned rows; `2,728` exact sequence matches to local snapshot; `331` updated/deleted entries strictly excluded from `ACT_SITE` evaluation to prevent any coordinate offset error).
  - Verified `ft_act_site` coverage: **`2,561` S1A sequences** (`2,498` verified catalytic His across `543` clusters; `2,438` verified catalytic Ser across `520` clusters).
  - **100.000% coordinate cross-validation:** Official PROSITE patterns (`PS00134`: `[LIVM]-[ST]-A-[STAG]-H-C`, `PS00135`: `[DNSTAGC]-[GSTAPIMVQH]-x(2)-G-[DE]-S-G-[GS]-[SAPHV]-[LIVMFYWH]-[LIVMFYSTANQH]`) matched local UniProt `xref_prosite` **`3,059/3,059` (100.0%)** for both motifs, matched EBI InterPro PROSITE API coordinates **`10/10` (100.0%)**, and matched UniProtKB `ft_act_site` catalytic residue positions **`2,381/2,381` (100.0%)** for His and **`2,102/2,102` (100.0%)** for Ser.
  - Authoritative UniProt EC S1-pocket coverage (unannotated `1,266` seqs / `441` clusters excluded as `UNKNOWN`, never assumed negative; TrEMBL EC labels partially rule-propagated): `EC 3.4.21.4` Trypsin (`1,023` seqs / `173` clusters), `EC 3.4.21.1` Chymotrypsin (`65` seqs / `34` clusters), `EC 3.4.21.36` Chymotrypsin-like elastase (`305` seqs / `11` clusters), `EC 3.4.21.35` Tissue kallikrein (`72` seqs / `5` clusters).
- **Protected-data & model invariants:** Trial 140 frozen (`abe2278b...`), corpus-matched PCA fit on `0` S1A sequences, reserved 368-protein confirmation cohort completely untouched (`reserved_368_confirmation_untouched: true`).

#### 3. Quantitative Results

##### 3.1 Task 2.1 — Sparse Specificity (`<5%` and `<1%` BG Ceilings on `curation_matched` AND `hard_negative_s8`)
From [`sparse_specificity.csv`](../results/summaries/trial_140_incremental_value/sparse_specificity.csv) and [`sparse_specificity_random_seeds.csv`](../results/summaries/trial_140_incremental_value/sparse_specificity_random_seeds.csv) (5-fold cluster-stratified CV; `Δ = Rep − Trial 140`):

| Cohort & Ceiling | Regime (Pool) | Representation | Nat. Dims `<α` | Seq F1 [95% CI] | CW F1 [95% CI] | CW Recall | Actual CW BG FPR | CW ΔF1 vs T140 [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `curation_matched` `<5%` (`ns CW F1=0.082`) | Natural `z>0` (`max`) | **Trial 140 SAE** | `15,885` | `0.9734` [`0.9605, 0.9819`] | **`0.9327`** [`0.9201, 0.9449`] | `0.9372` | `0.0215` | `ref` |
| `curation_matched` `<5%` | Natural `z>0` (`max`) | Random 32K (5-seed) | `7,504` | `0.9666 ± 0.0046` | `0.9126 ± 0.0098` | `0.9426` | `0.0364` | **`-0.0201`** [`-0.0387, -0.0052`] |
| `curation_matched` `<5%` | Natural `z>0` (`max`) | Native / PCA-384 | `0` | Infeasible / `0.001` | Infeasible / `0.004` | `0.002` | `0.0113` | `-0.9285` |
| `curation_matched` `<5%` | OOF Calib (`max`) | **Trial 140 SAE** | `15,885` | `0.9734` | **`0.9327`** [`0.9201, 0.9449`] | `0.9372` | `0.0215` | `ref` |
| `curation_matched` `<5%` | OOF Calib (`max`) | Native ProGen-3 (384) | `0` | `0.9673` | `0.9048` [`0.8894, 0.9202`] | `0.9679` | `0.0508` | `-0.0279` [`-0.0456, -0.0095`] |
| `curation_matched` `<5%` | OOF Calib (`max`) | Corpus-Matched PCA-384 | `0` | `0.9667` | `0.9059` [`0.8894, 0.9200`] | `0.9694` | `0.0505` | `-0.0268` [`-0.0439, -0.0095`] |
| `curation_matched` `<1%` (`ns CW F1=0.019`) | Natural `z>0` (`max`) | **Trial 140 SAE** | `4,088` | `0.8100` [`0.7692, 0.8446`] | **`0.7339`** [`0.7034, 0.7613`] | `0.6009` | `0.0108` | `ref` |
| `curation_matched` `<1%` | Natural `z>0` (`max`) | Random 32K (5-seed) | `71` | `0.4485 ± 0.3348` | `0.4269 ± 0.2887` | `0.3191` | `0.0116` | **`-0.3070`** [`-0.4460, -0.3548`] |
| `curation_matched` `<1%` | Natural `z>0` (`max`) | Native / PCA-384 | `0` | Infeasible | Infeasible | — | — | Infeasible |
| `curation_matched` `<1%` | OOF Calib (`max`) | **Trial 140 SAE** | `4,088` | `0.9792` | `0.9530` [`0.9419, 0.9637`] | `0.9492` | `0.0127` | `ref` |
| `curation_matched` `<1%` | OOF Calib (`max`) | Random 32K (5-seed) | `71` | `0.9799 ± 0.0023` | `0.9544 ± 0.0035` | `0.9397` | `0.0087` | `+0.0014` [`-0.0107, +0.0123`] |
| `curation_matched` `<1%` | OOF Calib (`max`) | Native ProGen-3 (384) | `0` | `0.9760` | `0.9489` [`0.9372, 0.9602`] | `0.9308` | `0.0092` | `-0.0042` [`-0.0157, +0.0073`] |
| `curation_matched` `<1%` | OOF Calib (`max`) | Corpus-Matched PCA-384 | `0` | `0.9777` | `0.9487` [`0.9372, 0.9594`] | `0.9341` | `0.0104` | `-0.0043` [`-0.0164, +0.0076`] |
| `curation_matched` `<1%` | OOF Calib (`mean`) | **Trial 140 SAE** | `4,088` | **`0.9841`** | **`0.9646`** [`0.9538, 0.9740`] | `0.9624` | `0.0098` | `ref` (beats Random `-0.0160`, PCA `-0.0351`, Native `-0.1868`) |
| `hard_negative_s8` `<5%` (`ns CW F1=0.085`) | Natural `z>0` (`max`) | **Trial 140 SAE** | `19,023` | `0.9816` | **`0.9491`** [`0.9367, 0.9599`] | `0.9567` | `0.0243` | `ref` (beats Random `-0.0090`; Native/PCA infeasible) |
| `hard_negative_s8` `<1%` (`ns CW F1=0.019`) | Natural `z>0` (`max`) | **Trial 140 SAE** | `10,002` | `0.9680` | **`0.9307`** [`0.9172, 0.9443`] | `0.8945` | `0.0114` | `ref` (vs Random `0.9179 ± 0.0468`; Native/PCA infeasible) |
| `hard_negative_s8` `<1%` | OOF Calib (`max`) | **Trial 140 SAE** | `10,002` | `0.9838` | `0.9628` [`0.9518, 0.9719`] | `0.9521` | `0.0106` | `ref` |
| `hard_negative_s8` `<1%` | OOF Calib (`max`) | **Native ProGen-3 (384)** | `0` | **`0.9903`** | **`0.9749`** [`0.9663, 0.9824`] | `0.9750` | `0.0103` | **`+0.0122`** [`+0.0004, +0.0254`] |
| `hard_negative_s8` `<1%` | OOF Calib (`max`) | Corpus-Matched PCA-384 | `0` | `0.9902` | `0.9727` [`0.9639, 0.9812`] | `0.9732` | `0.0114` | `+0.0100` [`-0.0013, +0.0231`] |
| `hard_negative_s8` `<1%` | OOF Calib (`max`) | Random 32K (5-seed) | `2,508` | `0.9827 ± 0.0027` | `0.9588 ± 0.0045` | `0.9442` | `0.0104` | `-0.0040` [`-0.0142, +0.0052`] |

##### 3.2 Task 2.2A — Residue-Level Active-Site & Motif Localization (Exact Two-Pass GPU 5-Fold Cluster-CV)
From [`residue_localization.csv`](../results/summaries/trial_140_incremental_value/residue_localization.csv) and [`residue_localization_random_seeds.csv`](../results/summaries/trial_140_incremental_value/residue_localization_random_seeds.csv):

| Target (No-Skill CW-AUPRC) | Representation | Token AUPRC | CW AUPRC [95% CI] | CW Opt F1 | Nat `z>0` Tok F1 | CW ΔAUPRC vs T140 [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `ps00134_span` 6-AA (`0.0175`, `799,511` tok / `686` clu) | Trial 140 SAE | `0.5200` | `0.4659` [`0.4411, 0.4893`] | `0.5874` | `0.4009` | `ref` |
| `ps00134_span` 6-AA | **Corpus-Matched PCA-384** | **`0.6844`** | **`0.6194`** [`0.5924, 0.6401`] | **`0.6387`** | `0.0733` | **`+0.1535`** [`+0.1350, +0.1642`] |
| `ps00134_span` 6-AA | Native ProGen-3 (384) | `0.6368` | `0.5486` [`0.5192, 0.5752`] | `0.5645` | `0.1161` | **`+0.0827`** [`+0.0613, +0.0982`] |
| `ps00134_span` 6-AA | Random 32K (5-seed) | `0.3150 ± 0.0565` | `0.2696 ± 0.0395` | `0.4218` | `0.4605` | `-0.1963` [`-0.1874, -0.1605`] |
| `ps00135_span` 12-AA (`0.0291`, `799,511` tok / `686` clu) | Trial 140 SAE | `0.1659` | `0.1356` [`0.1251, 0.1392`] | `0.2179` | `0.2564` | `ref` |
| `ps00135_span` 12-AA | **Corpus-Matched PCA-384** | **`0.2718`** | **`0.1998`** [`0.1863, 0.2140`] | **`0.3248`** | `0.1134` | **`+0.0642`** [`+0.0567, +0.0799`] |
| `ps00135_span` 12-AA | Native ProGen-3 (384) | `0.2125` | `0.1828` [`0.1700, 0.1912`] | `0.2076` | `0.0845` | **`+0.0472`** [`+0.0398, +0.0573`] |
| `ps00135_span` 12-AA | Random 32K (5-seed) | `0.1943 ± 0.0419` | `0.1483 ± 0.0382` | `0.2517` | `0.2909` | `+0.0127` [`+0.0136, +0.0291`] |
| `act_site_his_exact` 1-AA (`0.0038`, `650,522` tok / `543` clu) | Trial 140 SAE | `0.6945` | `0.6875` [`0.5832, 0.6600`] | `0.7907` | **`0.7994`** | `ref` |
| `act_site_his_exact` 1-AA | **Random 32K (5-seed)** | **`0.8228 ± 0.0386`** | **`0.7590 ± 0.0531`** | **`0.8017`** | `0.7536` | **`+0.0715`** [`+0.0670, +0.1425`] |
| `act_site_his_exact` 1-AA | Corpus-Matched PCA-384 | `0.7584` | `0.6629` [`0.5853, 0.7124`] | `0.6611` | `0.0138` | `-0.0246` [`-0.0348, +0.0941`] |
| `act_site_his_exact` 1-AA | Native ProGen-3 (384) | `0.4250` | `0.3755` [`0.3186, 0.3875`] | `0.4473` | `0.0188` | `-0.3120` [`-0.3034, -0.2327`] |
| `act_site_ser_exact` 1-AA (`0.0038`, `635,439` tok / `520` clu) | Trial 140 SAE | `0.5946` | `0.4283` [`0.3660, 0.4552`] | `0.5493` | `0.6139` | `ref` |
| `act_site_ser_exact` 1-AA | **Random 32K (5-seed)** | **`0.7337 ± 0.0885`** | **`0.5599 ± 0.1516`** | **`0.6365`** | **`0.6226`** | **`+0.1315`** [`+0.1092, +0.2069`] |
| `act_site_ser_exact` 1-AA | Corpus-Matched PCA-384 | `0.2109` | `0.2042` [`0.1912, 0.2244`] | `0.3346` | `0.0141` | `-0.2242` [`-0.2478, -0.1605`] |
| `act_site_ser_exact` 1-AA | Native ProGen-3 (384) | `0.3352` | `0.1676` [`0.1461, 0.1951`] | `0.2436` | `0.0103` | `-0.2608` [`-0.2839, -0.1971`] |

##### 3.3 Task 2.2B — Neutral Pooling Mechanism Test (`pooling_mechanism_test.csv`)
- Across Trial 140's top-50 `max`-pooled vs top-50 `mean`-pooled S1A-associated latents (`34` overlap, `16` `max`-only, `16` `mean`-only):
  - **Empirical separation exists in the expected direction, but is modest rather than a strict local-motif vs global-fold dichotomy:**
    - Active tokens per firing S1A sequence: `max`-only median `7.07` (`2.71%` of sequence) vs `mean`-only median `12.45` (`4.80%`; Mann-Whitney `p = 4.90e-4`, Spearman `ρ = -0.475`, `p = 5.48e-5`).
    - Normalized positional entropy: `max`-only median `0.308` vs `mean`-only median `0.431` (`p = 4.25e-4`, `ρ = -0.495`, `p = 2.36e-5`).
    - Best PROSITE motif token AUPRC: `max`-only median `0.0502` vs `mean`-only median `0.0352` (`p = 0.0128`, `ρ = +0.411`, `p = 6.17e-4`); fraction of activation mass in PROSITE motifs (`11.1%` vs `2.4%`, Mann-Whitney `p = 0.462`, `ρ = +0.292`).
    - Curation-matched background firing rate: `max`-only median `6.49%` vs `mean`-only median `24.35%` (`p = 0.0185`, `ρ = -0.380`).
  - Even `mean`-only top S1A latents remain sparse (`median 4.8%` active residues per protein), and `68%` (`34/50`) of top latents overlap across both pooling modes.

##### 3.4 Task 2.3 — Within-Family S1A Discrimination (`within_family_baselines.csv`)
| Within-S1A Task (`N` seqs / `G` clu; No-skill CW-AUPRC) | Best Trial 140 (Pool) | Best Equalized Competitor (Pool) | Trial 140 CW AUROC (CW AUPRC) | Competitor CW AUROC (CW AUPRC) | Paired CW ΔAUROC [95% CI] |
|---|---|---|---:|---:|---:|
| `within_s1a_ps00134` (`3,059 / 686`; `0.774`) | Trial 140 (`mean` / `max`) | **Corpus-Matched PCA-384** (`max`) | `0.8892` (`0.9638`) / `0.8840` (`0.9596`) | **`0.9481`** (`0.9826`) | **`+0.0641`** [`+0.0365, +0.0906`] (`max` vs `max`) |
| `within_s1a_ps00135` (`3,059 / 686`; `0.642`) | Trial 140 (`max`) | **Random 32K 5-seed** (`max`) / **Native** (`max`) | `0.8675` (`0.9030`) | **`0.8871`** (`0.9073`) / `0.8828` (`0.9078`) | **`+0.0196`** [`+0.0110, +0.0389`] / `+0.0154` [`+0.0010, +0.0296`] |
| `within_s1a_ec_trypsin_vs_chymotrypsin` (`1,088 / 207`; `0.836`) | Trial 140 (`mean`) | Corpus-Matched PCA-384 (`mean`) | `0.6000` [`0.4956, 0.6963`] (`0.8875`) | `0.6999` [`0.5969, 0.7912`] (`0.9173`) | `+0.0999` [`-0.0355, +0.2420`] (NS) |
| `within_s1a_ec_basic_vs_hydrophobic_s1` (`1,465 / 223`; `0.798`) | Trial 140 (`max`) | Native ProGen-3 (`max`) | `0.6001` [`0.5122, 0.6822`] (`0.8582`) | `0.6308` [`0.5343, 0.7298`] (`0.8477`) | `+0.0307` [`-0.0881, +0.1534`] (NS) |

#### 4. Mandatory Stage 2 Claim Classification Table

| Scientific Claim | Stage 1–2 Classification | Evidence-Supported Justification |
|---|---|---|
| **1. Predictive advantage** (S1A vs BG & S8 hard negatives) | **`NO ADVANTAGE DEMONSTRATED`** | Native ProGen-3 (`384`), Corpus-Matched benign-only PCA-384, and 5-seed untrained Random 32K TopK-32 (`mean`) match or decisively outperform Trial 140 across original, curation-matched, and S8 hard-negative cohorts (Stage 1). |
| **2. Sparse specificity** (`<5%` & `<1%` BG ceilings on `curation_matched` & `hard_negative_s8`) | **`PARTIALLY SUPPORTED`** | Trial 140 provides a **clear, substantial advantage in threshold-free natural zero-threshold (`z > 0`) specificity** (`curation_matched <1%`: `cw F1 = 0.734` with `4,088` dims vs `0.427 ± 0.289` Random 32K with `71` dims, and infeasible `0` dims for Native/PCA) and leads `curation_matched` `<5%` & `<1% mean` calibrated F1; **however**, with a 1-parameter OOF threshold `τ`, Native ProGen-3 `max` matches Trial 140 at `<1%` on `curation_matched` (`0.949` vs `0.953`) and **outperforms Trial 140 at `<1%` on `hard_negative_s8`** (`0.975` vs `0.963`, `Δ = +0.0122 [+0.0004, +0.0254]`). |
| **3. Residue localization** (`PS00134`, `PS00135`, UniProt `ACT_SITE` His/Ser) | **`NO ADVANTAGE DEMONSTRATED`** | On multi-residue PROSITE spans (`PS00134` 6-AA, `PS00135` 12-AA), Corpus-Matched PCA-384 and Native ProGen-3 decisively beat Trial 140 (`+0.154` / `+0.064` CW AUPRC). On exact 1-AA catalytic His & Ser (`ACT_SITE`), both sparse Top-K representations crush dense 384-D baselines (`0.43–0.76` vs `0.17–0.38`), **but untrained 5-seed Random 32K TopK-32 significantly beats learned Trial 140 on both** (`+0.072` His, `+0.132` Ser CW AUPRC) — showing the single-residue selectivity comes from overcomplete Top-K cone geometry rather than benign-only SAE training. |
| **4. Within-family discrimination** (`PS00134`, `PS00135`, EC S1 pocket) | **`NO ADVANTAGE DEMONSTRATED`** | Corpus-Matched PCA-384 `max` (`0.948`), Native `max` (`0.924`), and Random 32K `max` (`0.916`) all significantly beat Trial 140 (`0.884–0.889`) on within-S1A `PS00134`; Random 32K `max` (`0.887`) and Native `max` (`0.883`) beat Trial 140 (`0.868`) on `PS00135`; and authoritative EC S1-pocket tasks are weak (`0.56–0.70` CW AUROC) with wide overlapping CIs across all representations. |

#### 5. Limitations & Remaining Confounders
- **Benign-only training exposure for Trial 140:** Trial 140 was intentionally trained with `0` S1A sequences; its lower 1-AA S1A active-site AUPRC relative to isotropic untrained Random 32K TopK-32 likely reflects learned dictionary capacity specializing away from out-of-distribution S1A catalytic cones rather than a failure of SAE optimization per se — a critical hypothesis to articulate clearly in Stage 3 without retraining Trial 140.
- **Incomplete EC annotation contracts:** `1,266/3,059` S1A sequences (`441` clusters) lack EC numbers (excluded as `UNKNOWN`), and TrEMBL EC numbers are partially rule-propagated; EC S1-pocket results also show a wide seq-weighted (`~0.84`) vs cluster-weighted (`~0.60`) gap due to cluster-size concentration (`EC 3.4.21.36`: `305` seqs in `11` clusters).
- **Single-direction scope:** Stage 2 tests single-direction interpretability (one feature per concept), not sparse multi-feature linear probes or compositional circuits.

#### 6. Generated Artifacts
- **Code & tests:**
  - [`analysis/interpretability/stage2_interpretability.py`](../analysis/interpretability/stage2_interpretability.py)
  - [`experiments/incremental_interpretability/run_stage2_interpretability.py`](../experiments/incremental_interpretability/run_stage2_interpretability.py)
  - [`analysis/visualization/incremental_value_stage2_figures.py`](../analysis/visualization/incremental_value_stage2_figures.py)
  - [`tests/test_trial_140_stage2_interpretability.py`](../tests/test_trial_140_stage2_interpretability.py)
- **Canonical summaries (`results/summaries/trial_140_incremental_value/`):** [`sparse_specificity.csv`](../results/summaries/trial_140_incremental_value/sparse_specificity.csv), [`sparse_specificity_random_seeds.csv`](../results/summaries/trial_140_incremental_value/sparse_specificity_random_seeds.csv), [`residue_localization.csv`](../results/summaries/trial_140_incremental_value/residue_localization.csv), [`residue_localization_random_seeds.csv`](../results/summaries/trial_140_incremental_value/residue_localization_random_seeds.csv), [`pooling_mechanism_test.csv`](../results/summaries/trial_140_incremental_value/pooling_mechanism_test.csv), [`within_family_baselines.csv`](../results/summaries/trial_140_incremental_value/within_family_baselines.csv), [`within_family_random_seeds.csv`](../results/summaries/trial_140_incremental_value/within_family_random_seeds.csv), [`stage2_external_provenance.json`](../results/summaries/trial_140_incremental_value/stage2_external_provenance.json), [`experiment_manifest_stage2.json`](../results/summaries/trial_140_incremental_value/experiment_manifest_stage2.json).
- **Publication figures (300-DPI PNG only, registered in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv) and [`docs/results_index.md`](../docs/results_index.md)):**
  - [`figures/trial_140_incremental_value/04_sparse_specificity_curation_and_hard_negatives.png`](../figures/trial_140_incremental_value/04_sparse_specificity_curation_and_hard_negatives.png)
  - [`figures/trial_140_incremental_value/05_residue_level_motif_localization_and_pooling.png`](../figures/trial_140_incremental_value/05_residue_level_motif_localization_and_pooling.png)
  - [`figures/trial_140_incremental_value/06_within_family_s1a_discrimination.png`](../figures/trial_140_incremental_value/06_within_family_s1a_discrimination.png)

#### 7. Computational Resources & Commands Executed
- **Host / Python:** `coltrane.egr.duke.edu`, `/home/svs25/.conda/envs/sae/bin/python` (Python `3.10.20`, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, pandas `2.3.3`).
- **GPU verified idle pre-launch:** `CUDA_VISIBLE_DEVICES=5` (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `NVIDIA L40S`, `0 MiB` used, `0%`, `0` compute apps; GPUs 0–4 and 7 occupied by another user and untouched).
- **Wall time & memory:** `3,545.54s` (`59m11s`), peak RSS `11,603.96 MiB` (`~11.3 GiB`).
- **Commands executed:**
  - `/home/svs25/.conda/envs/sae/bin/python -m experiments.incremental_interpretability.run_stage2_interpretability --device cuda:0 --n-boot 1000 --seed 42`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.incremental_value_stage2_figures`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m pytest tests/test_trial_140_stage2_interpretability.py -v -ra`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="/home/svs25/SAE/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`

#### 8. Scientific Status
`COMPLETE` — Stage 2 executed end-to-end across all three tasks (plus the requested dual-cohort sparse specificity benchmark on both `curation_matched` and `hard_negative_s8`), PNG-only figures generated and visually verified, full regression suite verified.

#### 9. Recommended Next Step
Await explicit user approval before proceeding to **Stage 3 — Data-Driven Redundancy Structure & Prospective Confirmation Framework** (`redundancy_structure.csv`, `comparative_evidence_matrix.csv`, `preregistration_framework.md`, and 1–2 synthesis PNG figures).


---

### Stage 3 — Data-Driven Redundancy Structure & Prospective Confirmation Framework

#### 1. Scientific Question & Objective
- **Research question:** How redundant are Trial 140's S1A-associated and within-S1A motif-associated latent candidate pools in decoder weight geometry ($W_{\text{dec}}$) versus functional S1A protein activations (`3,059` S1A sequences / `686` 70%-ID clusters), how do geometric similarity and functional co-activation decouple, and what prospective confirmatory evaluation framework is required to rigorously test incremental SAE interpretability without contaminating or repurposing the 368-protein behavioral-fidelity confirmation split?
- **Methodological discipline:** No arbitrary or predetermined cluster count (such as forcing 10–20 clusters) was imposed; redundancy was characterized continuously via spectral effective dimensionality (Participation Ratio $\text{PR}$, Roy-Vetterli Shannon $\text{eRank}$, cumulative variance PC counts) and full UPGMA + connected-component sweeps across $\tau \in [0.10, 0.95]$.

#### 2. Data-Driven Redundancy Results (`redundancy_structure.csv` & `redundancy_threshold_sweep.csv`)
Computed strictly on CPU from frozen Trial 140 `decoder.weight` (`[384, 32768]`, SHA-256 `abe2278b...`) and cached non-reserved S1A activations (`3,059` sequences averaged across `686` independent S1A clusters so homology cluster-size skew does not inflate correlations), alongside matched untrained Random 32K TopK-32 (`seed 1001`) control pools:

| Candidate Pool | $M$ | Dec Cos Max / Med | Dec PR (`eRank`) | S1A Clu-Avg $r$ Max / Med (NN Med) | S1A Clu-Avg PR (`eRank`) | UPGMA Clu @ `r>=0.3 / 0.5 / 0.7` | Geom-vs-Act Spearman $\rho$ | Pairs $r\ge 0.7$ w/ $|\cos|<0.3$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage2_top66_pooling_pool` (T140) | `66` | `0.296 / 0.010` | `52.9` (`58.4`) | `0.960 / 0.408` (`0.666`) | **`4.87`** (`16.7`) | `7 / 22 / 56` | `0.042` | `45 / 45` (`100.0%`) |
| `high_specificity_bg_lt1pct_pool` (T140 `<1%` BG, `>=15%` S1A) | `7` | `0.068 / 0.014` | `6.91` (`6.95`) | `0.335 / 0.032` (`0.135`) | **`6.61`** (`6.80`) | `6 / 7 / 7` | `0.044` | `0` pairs $\ge 0.7$ |
| `broad_s1a_488_pool` (T140) | `488` | `0.407 / 0.008` | `178.1` (`227.2`) | `0.962 / 0.221` (`0.558`) | **`12.31`** (`81.5`) | `110 / 308 / 443` | `0.058` | `314 / 314` (`100.0%`) |
| `within_s1a_motif_top100_pool` (T140) | `96` | `0.237 / 0.005` | `72.2` (`81.8`) | `0.949 / 0.292` (`0.669`) | **`6.58`** (`20.8`) | `2 / 32 / 73` | `0.055` | `157 / 157` (`100.0%`) |
| `random_32k_seed1001_top66_pool` (Control) | `66` | `0.192 / 0.016` | `55.3` (`60.0`) | `0.986 / 0.511` (`0.792`) | `3.06` (`9.57`) | `2 / 14 / 32` | `-0.024` | `564 / 564` (`100.0%`) |
| `random_32k_seed1001_top488_pool` (Control) | `488` | `0.211 / 0.012` | `209.2` (`256.5`) | `0.986 / 0.272` (`0.622`) | `8.23` (`58.4`) | `77 / 246 / 394` | `0.074` | `2,610 / 2,610` (`100.0%`) |

#### 3. Key Stage 3 Scientific Findings
1. **Nominal discovery counts vastly overstate independent functional modes:** Trial 140's `488` broad S1A-associated features collapse in S1A cluster-averaged activation space to a **Participation Ratio of `12.3`** (Shannon `eRank = 81.5`, top-1 PC = `27.1%` of variance, `16` PCs for `50%` variance), and its top-`66` S1A features collapse to **`PR = 4.9`** (`eRank = 16.7`, top-1 PC = `44.2%` of variance). Hundreds of statistically significant univariate S1A associations therefore do **not** represent hundreds of independent biological mechanisms.
2. **Complete empirical decoupling of decoder geometry vs functional co-activation:** Across every Trial 140 pool, decoder directions are nearly orthogonal (`max cos = 0.407`, `0` pairs $\ge 0.50$, `dec PR = 178.1` on `488` features), yet **`100.0%` of highly co-activated S1A pairs ($r \ge 0.70$: `314/314` in broad 488, `45/45` in top-66, `157/157` in motif-96) have $|\cos(w_i, w_j)| < 0.30$**, and rank correlation between pairwise decoder cosine and pairwise activation correlation is near zero (`Spearman ρ = 0.042–0.058`). This directly proves that geometric similarity, functional co-activation, univariate statistical association, and mechanistic equivalence are distinct quantities.
3. **Nuanced learned-vs-random redundancy contrast & high-specificity decoupling:** Compared against the matched untrained Random 32K control (`seed 1001`), Trial 140 retains **`~1.5×` higher functional effective dimensionality** (`PR = 12.3` vs `8.2` on top-488; `PR = 4.9` vs `3.1` on top-66; `314` vs `2,610` high-coactivation pairs $r \ge 0.70$), and restricting Trial 140 to stringent `<1%` background-firing features (`n=7`, `>=15%` S1A recall) yields near-independent features in both geometry (`PR = 6.9`) and activation (`PR = 6.6`).

#### 4. Comparative Evidence Synthesis & Prospective Confirmation Framework
- **Comparative Evidence Matrix ([`comparative_evidence_matrix.csv`](../results/summaries/trial_140_incremental_value/comparative_evidence_matrix.csv)):** Consolidates all Stage 1–3 empirical benchmarks, historical 3-seed behavioral fidelity (`5.618% ± 0.055 pp` NLL degradation; `0.1335` KL; fails `<5%` gate), cross-seed correspondence (`87.2%` unassessable slots on 32-protein panel), dictionary utilization (`91.4%` raw vs `1,238` inv-Simpson), and computational cost across Trial 140, 5-seed Random 32K, Native ProGen-3, and Corpus-Matched PCA (`384`/`32`), keeping non-equivalent `s1a70_train` PCA segregated.
- **Prospective Preregistration Framework ([`preregistration_framework.md`](../results/summaries/trial_140_incremental_value/preregistration_framework.md)):** Establishes primary/secondary hypotheses (H1–H3, S1–S3), 70%-ID cluster-weighted primary estimators with Kish $G_{\text{eff}}$, taxonomically stratified curation-matched cohort construction (explicitly addressing Stage 1's `86`-taxa TrEMBL sampling limitation), mandatory MMseqs2/HMMER anti-contamination & `0`-hit anti-leakage checks, Holm-Bonferroni primary / BH-FDR secondary multiplicity control, prespecified `SUPPORTED` / `PARTIALLY SUPPORTED` / `NO ADVANTAGE DEMONSTRATED` / `INCONCLUSIVE` decision thresholds, and strict decoupling between the **368-protein reserved behavioral-fidelity split** (untouched) and any future dedicated multi-family biological interpretability confirmation cohort.

#### 5. Generated Artifacts, Compute, and Tests
- **Code & tests:**
  - [`analysis/interpretability/stage3_redundancy_and_synthesis.py`](../analysis/interpretability/stage3_redundancy_and_synthesis.py)
  - [`experiments/incremental_interpretability/run_stage3_synthesis.py`](../experiments/incremental_interpretability/run_stage3_synthesis.py)
  - [`analysis/visualization/incremental_value_stage3_figures.py`](../analysis/visualization/incremental_value_stage3_figures.py)
  - [`tests/test_trial_140_stage3_synthesis.py`](../tests/test_trial_140_stage3_synthesis.py)
- **Canonical summaries (`results/summaries/trial_140_incremental_value/`):** [`redundancy_structure.csv`](../results/summaries/trial_140_incremental_value/redundancy_structure.csv), [`redundancy_threshold_sweep.csv`](../results/summaries/trial_140_incremental_value/redundancy_threshold_sweep.csv), [`comparative_evidence_matrix.csv`](../results/summaries/trial_140_incremental_value/comparative_evidence_matrix.csv), [`preregistration_framework.md`](../results/summaries/trial_140_incremental_value/preregistration_framework.md), [`experiment_manifest_stage3.json`](../results/summaries/trial_140_incremental_value/experiment_manifest_stage3.json).
- **Publication synthesis figures (300-DPI PNG only, registered in [`figures/figure_manifest.csv`](../figures/figure_manifest.csv) and [`docs/results_index.md`](../docs/results_index.md)):**
  - [`figures/trial_140_incremental_value/07_redundancy_and_effective_dimensionality.png`](../figures/trial_140_incremental_value/07_redundancy_and_effective_dimensionality.png)
  - [`figures/trial_140_incremental_value/08_comparative_evidence_synthesis_matrix.png`](../figures/trial_140_incremental_value/08_comparative_evidence_synthesis_matrix.png)
- **Computational resources:** CPU-only (`CUDA_VISIBLE_DEVICES=""`) on `coltrane.egr.duke.edu`, Python `3.10.20`, wall time `97.62s`, peak RSS `6,729.86 MiB`.

#### 6. Scientific Status & Final Cycle Conclusion
`COMPLETE` — All three stages (Stage 1, Stage 2, Stage 3) of the Comparative Representation Interpretability and Specificity investigation are complete, verified, and documented. **Overall synthesis:** On frozen benign-trained Trial 140 (`32K, TopK=32`), incremental value over equalized baselines is **not demonstrated** on single-direction family prediction, multi-residue motif spans, 1-AA catalytic localization vs untrained Random 32K, or within-S1A discrimination, while **partially supported** on threshold-free natural zero-threshold specificity (`<1%` BG firing) and higher functional effective dimensionality relative to untrained Random 32K (`PR 12.3` vs `8.2`). Causal ablations and inference-time steering remain appropriately gated pending prospective confirmation and behavioral-fidelity resolution.
