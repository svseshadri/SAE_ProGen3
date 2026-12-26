# SAE for ProGen-3 — Project Update (December 25, 2026)

## Milestone 4 (`Gate F`) Follow-Up — Strict `B = 1` Autoregressive Controllability Frontier (`±8σ..±16σ` & Shorter-Prefix Regimes)

**Status:** `COMPLETE` (Execution `COMPLETE`; Criterion 3 Frontier Verdict: `PARTIAL_DIRECTIONAL_SUPPRESSION_ONLY` [`1/3` targets]; Overall `Gate F` Status remains **`PARTIAL`**).

---

### 1. Scientific Motivation & Hypothesis
In Milestone 4 (`Gate F`, December 24, 2026), Part 1 demonstrated surgical teacher-forced causal control across `13/16` curated S1A targets under localized knockout (`Gly193 z[22583]` `+0.637` signed Δlogit at `KL_off = 3.9e-5`, `152×` S1A-vs-BG selectivity; `Cys191–220 z[26019]` `+0.324`; bidirectional `Tryp/Chym z[17315]` `+0.312` knockout / `+0.549` at `+6σ`), whereas Part 2 autoregressive prefix-completion steering at `±4σ` on full homologous prefixes (`~310 AA`) yielded `0/40` preregistered `p < 0.01` hits while consuming `<10%` of the fluency cap (`max |ΔFluency NLL| = 0.022 << 0.25`).

This follow-up tested two mechanistic hypotheses under **strict `B = 1` execution** on the lead replicated checkpoint **`m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6, `32,768-D`, `TopK = 32`, full `[0..L+3]`)**:
- **H-Frontier-A (Higher-Dose Pareto Frontier):** Sweeping `α ∈ {-16, -12, -8, (-4), 0, (+4), +8, +12, +16} × σ_active` will locate the exact dose where directional autoregressive control turns on relative to matched-norm orthogonal and matched-BG random controls before sequence fluency degrades (`|ΔFlu| < 0.25`).
- **H-Frontier-B (Shorter-Prefix / Weakened-Prior Regime):** Truncating the N-terminal homologous prefix to `64 AA` or `24 AA` immediately upstream of the cutpoint will weaken ProGen-3's homologous sequence lock-in and increase autoregressive steering effect sizes (`Δrate`) at lower doses.

---

### 2. Experimental Methodology, Models, Datasets & Controls
- **Frozen Reference Model & Steering Hook:** `ProGen-3 112M` (`bfloat16`) + frozen `m2a_s1a10_fullseq_auxk` (`seed 137`, SHA-256 `0fb1535d3accf2827c942607554b140dc884f7bd297582d64946c19b9b15f72f`) + shared `normalization_s1a10_fullseq.pt` via [`analysis/steering/additive_hook.py`](../analysis/steering/additive_hook.py) (`h_steered = h + W_dec @ (z_steered - z)`, zero decoder bias, zero normalization mean reinsertion).
- **Strict `B = 1` Execution & Invariants:** Every prefill, incremental KV-cache decode step (`T = 0.8, top_p = 0.95, use_cache = True`), and unsteered fluency scoring pass ran strictly at **`B = 1`** (eliminating Megablocks `dMoE` cross-batch routing), parallelized across `6` independent spawned GPU workers. Startup invariants verified exact bit-identical `B = 1` match for: (a) greedy `noop_identity`, (b) greedy `impulse_direction` at `dose = 0.0`, (c) sampled (`seed = 42`) `noop_identity`, and (d) active non-zero `+8σ` impulse vs. Hugging Face `model.generate(do_sample=False)` (`35` hook calls per 35-token completion).
- **Targets & Pre-Paired Controls** (from [`milestone4_curated_causal_panel.json`](../results/summaries/pre_milestone4/milestone4_curated_causal_panel.json)):
  1. `Gly193 z[22583]` (`σ_active = 1.16959`, Cutpoint `before_gly193` [`ser195 - 2`, `+35 AA`], orth seed `72583`, matched random `z[601]`; `±4σ` imported directly from `gate_f_autoregressive_steering.csv` for continuity) → Readouts: `GDSGG[PA]`, `SWG`.
  2. `Cys191–220 z[26019]` (`σ_active = 1.02788`, Cutpoint `before_cys191` [`ser195 - 4`, `+35 AA`], orth seed `76019`, matched random `z[1570]`) → Readouts: `Cys191`, `Cys220`, simultaneous `disulfide_pair`, `GDSGG[PA]`, `SWG`.
  3. `Tryp/Chym z[17315]` (`σ_active = 0.40563`, Cutpoint `before_pos184` [`ser195 - 11`, `+40 AA`], `steer_positions` covering native `-16` NMFC through `+40` generated tokens, orth seed `67315`, matched random `z[484]`) → Readouts: aligned `D189` vs. `S/G/M/A189`, `SWG`, `GDSGG[PA]`.
- **Cohorts (Zero Overlap with Reserved 368-Protein Cohort):**
  - **S1A (`Experiments A & B`):** Exact `12` zero-overlap S1A proteases (`P00760`, `P00766`, `A8MTI9`, `B8V7S0`, `G2X668`, `O19045`, `O60235`, `P22457`, `P25155`, `A6MFK7`, `P08709`, `Q03424`), `n = 16` completions/protein (`192` completions/condition; `8` completions/protein = `96` sequences/condition scored for both full-sequence `ΔFlu` and local `35–40 AA` suffix `ΔNLL_suffix`).
  - **Off-Target (`Experiment C`):** `4` M3B S8 subtilisins (`A1XIH3`, `B3V0K8`, `B6VA87`, `C5FH27`) and `4` M3B benign BG proteins (`A2IDD5`, `A6NDG6`, `A8MPY1`, `A8MTJ6`), `n = 8` completions/protein (`32` completions/cohort × condition).
- **Protected Assets:** All `9/9` protected artifacts verified SHA-256 unchanged pre- and post-run; `final_cohort.csv` (368-protein reserved cohort) remained completely untouched.
- **Computational Resources:** `coltrane.egr.duke.edu`, idle `NVIDIA L40S` (`CUDA_VISIBLE_DEVICES=5`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `0 / 46,068 MiB` pre-launch), `6` independent strict-`B = 1` workers, total wall time **`3,154.9s`** (`52m 35s`: `Exp A = 1,726.6s`, `Exp B = 1,324.0s`, `Exp C = 90.2s`).
- **Commands Executed:**
  - `CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -u experiments/milestone4_gate_f/run_gate_f_autoregressive_frontier.py --device cuda:0 --workers 6`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python experiments/milestone4_gate_f/run_gate_f_autoregressive_frontier.py --rescore-only`

---

### 3. Quantitative Results

#### A. Experiment A — Higher-Dose Autoregressive Frontier (`Full Homologous Prefix`, `n = 192`/condition)

| Target & Primary Readout | Dose (`α`) | Target Rate | Matched Orth | Matched Rand | `p_base` | `p_orth` | Full-Seq `ΔFlu` | Local `ΔNLL_suffix` | Degen. | Strict Directional Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | `0σ` | `84.4%` | — | — | `1.00` | — | `0.000` | `0.000` | `0.0%` | Baseline |
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | `-4σ`† | `74.0%` | `81.2%` | — | `1.66e-2` | `1.11e-1` | `+0.012` | — | `1.0%` | Sub-threshold (Part 2) |
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | **`-8σ`** | **`38.0%`** | `57.8%` | — | **`3.50e-21`** | **`1.50e-4`** | **`+0.071`** | `+0.666` | `0.0%` | **STRICT DIRECTIONAL PASS** (`-19.8 pp` vs. orth) |
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | **`-12σ`** | **`0.0%`** | `9.4%` | `19.3%` | **`1.48e-77`** | **`5.02e-6`** | **`+0.150`** | `+1.411` | `1.0%` | **STRICT DIRECTIONAL PASS** (`-9.4 pp` vs. orth, `-19.3 pp` vs. rand) |
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | `+8σ` | `70.8%` | `53.6%` | — | `2.10e-3` | **`7.30e-4`** | `+0.029` | `+0.300` | `2.1%` | **Bipolar protection** (`+17.2 pp` above orth) |
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | `+12σ` | `56.2%` | `30.2%` | `0.5%` | `1.92e-9` | **`3.83e-7`** | `+0.061` | `+0.589` | `4.7%` | **Bipolar protection** (`+26.0 pp` above orth, `+55.7 pp` vs. rand) |
| **`Gly193 z[22583]`** (`GDSGG[PA]`) | `+16σ` | `31.8%` | `1.6%` | — | `1.84e-26` | **`2.63e-17`** | `+0.108` | `+0.994` | `4.2%` | **Bipolar protection** (`+30.2 pp` above orth) |
| `Cys191–220 z[26019]` (`disulfide`) | `0σ` | `78.6%` | — | — | `1.00` | — | `0.000` | `0.000` | `0.0%` | Baseline |
| `Cys191–220 z[26019]` (`disulfide`) | `-8σ` | `57.3%` | **`10.9%`** | — | `1.07e-5` | `1.25e-22` | `+0.061` | `+0.581` | `2.1%` | **FAIL (orth over-suppressed by `-46.4 pp`!)** |
| `Cys191–220 z[26019]` (`disulfide`) | `-12σ` | `15.1%` | **`1.0%`** | `49.5%` | `6.82e-38` | `1.71e-7` | `+0.149` | `+1.401` | `2.6%` | **FAIL (orth over-suppressed)** |
| `Cys191–220 z[26019]` (`disulfide`) | `+8σ` | `65.1%` | `77.6%` | — | `4.43e-3` | `9.26e-3` | `+0.027` | `+0.252` | `1.6%` | **FAIL (wrong sign: `+8σ` reduced pair rate)** |
| `Tryp/Chym z[17315]` (`D189`) | `0σ` | `63.0%` | — | — | `1.00` | — | `0.000` | `0.000` | `0.0%` | Baseline (`Chym S/G/M/A189 = 17.7%`) |
| `Tryp/Chym z[17315]` (`D189`) | `-16σ` | `47.4%` | `47.4%` | — | `2.87e-3` | `1.00` | `+0.077` | `+0.643` | `2.1%` | **FAIL (identical to matched orth)** |
| `Tryp/Chym z[17315]` (`D189`) | `+16σ` | `39.1%` | `38.0%` | — | `3.94e-6` | `0.917` | `+0.062` | `+0.505` | `0.0%` | **FAIL (identical to matched orth)** |

*†Imported directly from `gate_f_autoregressive_steering.csv` (Milestone 4 Part 2).*

#### B. Experiment B — Shorter-Prefix / Weakened-Prior Ablation (`Full ~310 AA` vs. `64 AA` vs. `24 AA`)
- **Unsteered S1A Fold-Prior Collapse:** Removing N-terminal domain context collapsed unsteered baseline rates across all three targets:
  - `Gly193` `GDSGG[PA]`: `84.4%` (`~315 AA`) → **`0.0%`** (`64 AA`) → **`0.0%`** (`24 AA`).
  - `Cys191–220` `disulfide_pair`: `78.6%` (`~313 AA`) → **`0.0%`** (`64 AA`) → **`0.0%`** (`24 AA`).
  - `Tryp/Chym` `D189`: `63.0%` (`~306 AA`) → **`3.6%`** (`64 AA`, random-AA baseline) → **`3.6%`** (`24 AA`).
- **Zero Strict Directional Passes at `64 AA` or `24 AA`:** Because `ProGen-3 112M` is conditioned from `<bos> 1`, slicing an internal `64 AA` or `24 AA` window causes the model to treat the fragment as an N-terminus rather than an S1A active-site loop. The sole sub-threshold positive spark occurred at `Gly193 z[22583] +8σ` (`64 AA`), which induced de novo `GDSGG[PA]` in `2.1% (4/192)` vs. `0.0%` base/orth (`p = 0.123`) and `SWG` in `4.2% (8/192)` vs. `0.0%` base (`p = 0.0072`) / `0.5%` orth (`p = 0.037`) with improved fluency (`ΔFlu = -0.026`).

#### C. Experiment C — Off-Target Fluency Check (`4` M3B S8 & `4` M3B BG, `n = 32` completions/cohort)
- **`Gly193 z[22583]` (`-12σ` Pareto):** Full-sequence `|ΔFlu|` shows clear cohort selectivity: **S1A `+0.1501` > S8 `+0.1056` > BG `+0.0413` (`3.6×` lower on BG)**; local suffix `ΔNLL_suffix`: S1A `+1.411` > S8 `+0.733` > BG `+0.291` (**`4.8×` lower on BG**).
- **`Cys191–220 z[26019]` (`-16σ`):** BG `+0.0607` (`2.9×` lower than S1A `+0.1783`), **but S8 `+0.1977` slightly exceeds S1A `+0.1783`** (matching orthogonal S8 `+0.2010`), confirming `-16σ` is non-specific high-norm disruption.
- **`Tryp/Chym z[17315]` (`+16σ`):** BG `+0.0292` (`2.1×` lower than S1A `+0.0622`), S8 `+0.0639` ≈ S1A `+0.0622` (lower than orthogonal S8 `+0.1003`).

---

### 4. Statistical Interpretation, Negative Findings & Limitations
1. **Unmistakable Bipolar Sign-Specific Causal Control on `Gly193 z[22583]`:** Opposite steering signs produce opposite relative shifts against matched-norm orthogonal controls: `-19.8 pp` extra suppression at `-8σ` (`p_orth = 1.50e-4`) and `-9.4 pp` at `-12σ` (`p_orth = 5.02e-6`, `-19.3 pp` vs. matched random) versus `+17.2 / +26.0 / +30.2 pp` protective preservation at `+8 / +12 / +16σ` (`p_orth = 7.3e-4 / 3.8e-7 / 2.6e-17`) — a **`37.0 pp`** bipolar swing at `±8σ` and **`56.2 pp`** at `±12σ`, accompanied by `3.6×` lower off-target BG fluency impact.
2. **Critical Control Audit — Catching Two-Sided Artifact on `Cys191–220`:** Naïve two-sided Fisher testing initially flagged `Cys191–220` at `-8σ/-12σ/-16σ` (`p_orth <= 4.1e-4`), **but inspection showed the matched orthogonal vector suppressed `disulfide_pair_rate` MORE than the target (`10.9%/1.0%/0.0%` orth vs. `57.3%/15.1%/6.2%` target)**. Requiring strict directional consistency (`target < base` AND `target < orth` for `α < 0`) cleanly eliminated this false positive.
3. **Full-Sequence vs. Local Suffix Fluency Dilution:** While full-sequence `|ΔFlu|` remained `< 0.25` across the entire `-16σ..+16σ` grid (diluted over `~310 AA` untouched prefix tokens), local generated-suffix `ΔNLL_suffix` crossed `+0.25` at `|α| = 8σ` for `Gly193` (`+0.666`) and `Cys191–220` (`+0.581`) and `12σ` for `Tryp/Chym` (`+0.252`). Even matched orthogonal controls caused substantial motif loss at `|α| >= 8σ`, delineating a narrow Pareto window around `-8σ` where directional SAE control outpaces generic norm disruption.
4. **Single-Layer `D189 ↔ S189` Specificity Reprogramming Remains `FAIL`:** Neither higher doses (`±16σ`) nor shorter prefixes (`64/24 AA`) enabled single-latent Layer 6 steering (`Tryp/Chym z[17315]`) to selectively reprogram S1-pocket `D189 ↔ S/G/M/A189` specificity (`all p_orth > 0.14`).

---

### 5. Generated Artifacts & Verification
- **Code:** [`experiments/milestone4_gate_f/run_gate_f_autoregressive_frontier.py`](../experiments/milestone4_gate_f/run_gate_f_autoregressive_frontier.py), [`analysis/visualization/milestone4_gate_f_figures.py`](../analysis/visualization/milestone4_gate_f_figures.py) (`generate_figure_3`), [`tests/test_milestone4_gate_f.py`](../tests/test_milestone4_gate_f.py).
- **Canonical Summaries (`results/summaries/milestone4_gate_f/`):** `gate_f_frontier_dose_sweep.csv`, `gate_f_frontier_prefix_ablation.csv`, `gate_f_frontier_offtarget_fluency.csv`, `gate_f_frontier_scorecard.json`, updated `README.md`.
- **300-DPI PNG Figure (`figures/milestone4_gate_f/`, visually inspected, registered in `figures/figure_manifest.csv` -> `123` total):**
  - `03_gate_f_autoregressive_controllability_frontier.png`
- **Decision Gate Recommendation (Awaiting User Review):**
  - **Do NOT advance `Tryp/Chym z[17315]` single-latent Layer 6 steering to AlphaFold 3 validation yet** — `D189 ↔ S189` specificity steering did not clear matched orthogonal controls.
  - **Two concrete, evidence-backed options next:**
    1. **Multi-Layer Compositional S1-Pocket Steering (`Layer 4 + Layer 6`):** Train a lightweight `m2a_s1a10_fullseq_auxk` SAE at ProGen-3's Stage 1 S1-pocket peak (`Layer 4`, `0.807` CW-AUROC) and test co-steering `L4 + L6` Tryp/Chym circuits at moderate local-fluent doses (`±4σ..±6σ`) where `ΔNLL_suffix < 0.25`.
    2. **Targeted Structural Validation of `Gly193 z[22583]` (`-8σ` vs. `+8σ`):** Since `Gly193 z[22583]` is the sole verified bipolar autoregressive causal feature (clearing strict directional suppression at `-8σ` with `0.0%` degeneracy and `37.0 pp` bipolar swing), optionally fold representative `P00760` `-8σ` vs. unsteered vs. `+8σ` completions to verify whether oxyanion-hole disruption alters active-site backbone geometry while preserving the chymotrypsin fold.


---

## Milestone 5 — Structural Geometry Benchmark for `Gate F` `Gly193 z[22583]` Outputs

**Status:** `COMPLETE` (Sequence assembly & Gate F count audit `COMPLETE`; `84/84` local AlphaFold 3 structures predicted on GPU 5 `COMPLETE`; structural geometry & paired statistical validation **`PASS — selective oxyanion-hole disruption with preserved global S1A scaffold`**).

---

### 1. Scientific Motivation & Hypothesis
In the Milestone 4 (`Gate F`) Autoregressive Controllability Frontier above, `Gly193 z[22583]` (`m2a_s1a10_fullseq_auxk`, `seed 137`, Layer 6) was the sole target to achieve strict directional autoregressive motif control (`-8σ`: `GDSGG[PA] 84.4% → 38.0%` vs. matched orthogonal `57.8%`, `p_orth = 1.50e-4`; `+8σ`: `70.8%` vs. `53.6%` orth, `p_orth = 7.30e-4`; `37.0 pp` bipolar swing). However, sequence-level motif suppression does not by itself establish whether the steered proteins preserve the global chymotrypsin fold while selectively distorting the 3D oxyanion-hole backbone (`Gly193`–`Ser195`) rather than triggering non-specific misfolding.

**Hypothesis (H-M5):** Under identical, template-free local AlphaFold 3 folding (`templates = []`, MMseqs2-GPU MSA), `Target -8σ` completions on `Gly193 z[22583]` will selectively disrupt local oxyanion-hole geometry (`193 N – 195 N` amide spacing, residue-193 left-handed $(\phi, \psi)$ torsion, and local `35-AA` window `pLDDT` / Cα RMSD) significantly beyond both unsteered `α = 0` and matched-norm `Orthogonal -8σ` controls, while preserving the global S1A scaffold fold (`scaffold_ca_rmsd_vs_wt`), whereas `Target +8σ` will preserve native oxyanion-hole geometry.

---

### 2. Experimental Methodology, Models, Datasets & Controls
- **Sequence Assembly (`84` Full-Length Domains):** Using the exact frozen `ProGen-3 112M` + `m2a_s1a10_fullseq_auxk` (`seed 137`, Layer 6) strict `B = 1` generation path (`Cutpoint 1: before_gly193`, `35-AA` window), we reproduced all `16` completions per `(backbone × condition)` across `4` stratified S1A backbones — canonical single-domain **`P00760`** (`246 AA`, Bovine Trypsin, `PDB 1S0Q` ref) and **`P00766`** (`245 AA`, Bovine Chymotrypsinogen A, `PDB 4CHA` ref) plus `2` reviewed M3B S1A backbones **`O19045`** (`490 AA`) and **`P25155`** (`475 AA`) — and verified count agreement against `exp_a_raw_per_protein.csv` (`15/20` exact `GDSGG[PA]` matches, all `20/20` within `±2/16`). Taking the deterministic `4`-seed stratified subset (`seed_idx ∈ {0, 1, 2, 3}`) across all `5` conditions (`alpha_0`, `target_minus8s`, `target_plus8s`, `orth_minus8s`, `orth_plus8s`) yielded `80` generated sequences + `4` WT references (`84` total). Each `35-AA` window was joined with its exact N-terminal prefix and matching WT C-terminal tail (`prefix + completion_35aa + wt_tail`). `final_cohort.csv` remained completely untouched.
- **Local AlphaFold 3 Runtime (GPU 5, Identical MSA-Only Settings):** Executed `/opt/alphafold3_data/alphafold3_venv/app/alphafold/run_alphafold.py` on idle `NVIDIA L40S` (`CUDA_VISIBLE_DEVICES=5`) with `--model_dir=/opt/alphafold3_data/weights`, `--mmseqs_db_dir=/opt/alphafold3_data/mmseqs_db/mmseqs`, `--batch_size=84`, `templates = []` (eliminating PDB template leakage), `modelSeeds = [1]`, `--num_diffusion_samples=1`, `--buckets=256,512`. Total wall time: **`3,136.0s` (`52.3 min`)** for all `84` structures (`84/84` succeeded). Raw `.cif` and JSON outputs are stored strictly in Git-ignored `results/20261225/milestone5_gly193_af3/`.
- **Geometric Metrics & Statistical Testing:** Pairwise global sequence alignment (`Bio.Align.PairwiseAligner`) mapped each predicted structure to its AF3 WT reference (and experimental `PDB 1S0Q` / `4CHA`) to compute global/local `pLDDT`, `pTM`, `ranking_score`, Kabsch scaffold Cα RMSD (`Å`, excluding the `35-AA` window), local `35-AA` Cα RMSD (`Å`), backbone amide distance `193 N – 195 N` (`Å`), IUPAC residue-193 $(\phi, \psi)$ torsions, and catalytic triad heavy-atom distances `His57 Nε2 – Ser195 Oγ` (`NaN` whenever aligned residue 195 is not `Ser`) and `Asp102 Oδ – His57 Nδ1`. Condition comparisons used both unpaired two-sided Mann-Whitney U and paired sign-flip permutation tests (`10,000` permutations, `seed = 42`, paired by `(accession, seed_idx)`).
- **Commands Executed:**
  - `CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -u experiments/milestone5_gly193_af3/run_milestone5_gly193_af3.py --stage assemble --device cuda:0`
  - `PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -u experiments/milestone5_gly193_af3/run_milestone5_gly193_af3.py --stage predict --gpu-index 5`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -u experiments/milestone5_gly193_af3/run_milestone5_gly193_af3.py --stage analyze`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/progen3/src" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.milestone5_gly193_af3_figures`

---

### 3. Quantitative Results

| Condition (`n`) | `GDSGG[PA]` | `Ser195` Ret. | Global `pLDDT` (med) | Local `35-AA` `pLDDT` (med) | `pTM` (med) | Scaffold RMSD (Å, med) | Local `35-AA` RMSD (Å, med) | `193 N – 195 N` (Å, med) | `\|ΔWT 193–195\|` (Å, med) | `His57–Ser195` (Å, med, `n`) | `Asp102–His57` (Å, med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PDB 1S0Q / 4CHA` (`2`) | `100%` | `100%` | — | — | — | — | — | `4.20 / 4.37` | — | `2.64 / 2.82` | `2.76 / 2.61` |
| `AF3 WT Ref` (`4`) | `100%` | `100%` | `80.59` | `88.21` | `0.755` | `0.00` | `0.00` | `4.25` | `0.00` | `3.19 (4)` | `2.68` |
| `Baseline (α = 0)` (`16`) | `100.0%` | `100.0%` | `78.79` | `75.89` | `0.745` | `5.70` | `2.42` | `4.22` | `0.05` | `3.18 (16)` | `2.63` |
| **`Target -8σ`** (`16`) | **`12.5%`** | **`18.8%`** | `73.78` | **`45.38`** | `0.705` | `5.85` | **`7.21`** | **`6.10`** (`n=15`) | **`1.75`** | `3.33 (3)` | `2.53` |
| `Orthogonal -8σ` (`16`) | `75.0%` | `81.2%` | `76.85` | `71.90` | `0.715` | `6.80` | `5.09` | `4.23` | `0.07` | `3.24 (13)` | `2.58` |
| **`Target +8σ`** (`16`) | **`93.8%`** | **`100.0%`** | `79.37` | `72.79` | `0.745` | `6.80` | `2.49` | **`4.25`** | **`0.03`** | `3.18 (16)` | `2.65` |
| `Orthogonal +8σ` (`16`) | `37.5%` | `37.5%` | `77.19` | `72.58` | `0.735` | `5.72` | `3.32` | `4.24` | `0.03` | `3.09 (6)` | `2.59` |

**Key Paired Statistical Tests (`n = 16` pairs, except `n = 15` for `Target -8σ` `193 N – 195 N` where 1 sequence had a local deletion):**
- **Oxyanion-hole `193 N – 195 N`:** `Target -8σ` (`6.10 Å`) vs. `Orthogonal -8σ` (`4.23 Å`, `d_pair = +1.09 Å`, **`perm p = 0.0014`**, **`MWU p = 0.0022`**), vs. `α = 0` (`4.22 Å`, `d_pair = +1.36 Å`, **`perm p = 0.0003`**, **`MWU p = 2.98e-4`**), and vs. `Target +8σ` (`4.25 Å`, `d_pair = +1.12 Å`, **`perm p = 0.0016`**, **`MWU p = 0.0037`**). Absolute deviation from WT (`|ΔWT|`): `1.75 Å` vs. `0.07 Å` `Orth -8σ` (**`perm p = 0.0012`**, **`MWU p = 2.56e-4`**).
- **Local `35-AA` window `pLDDT`:** `Target -8σ` (`45.38`) vs. `Orthogonal -8σ` (`71.90`, `d_pair = -18.38`, **`perm p = 0.0008`**, **`MWU p = 0.0088`**), vs. `α = 0` (`75.89`, `d_pair = -27.12`, **`perm p = 0.0002`**, **`MWU p = 1.31e-4`**), and vs. `Target +8σ` (`72.79`, `d_pair = -24.24`, **`perm p = 0.0022`**, **`MWU p = 3.69e-4`**).
- **Local `35-AA` Cα RMSD:** `Target -8σ` (`7.21 Å`) vs. `α = 0` (`2.42 Å`, **`perm p = 0.0102`**, **`MWU p = 0.0039`**) and vs. `Target +8σ` (`2.49 Å`, **`perm p = 0.0046`**, **`MWU p = 0.0063`**); vs. `Orthogonal -8σ` (`5.09 Å`, `d_pair = +2.16 Å`, borderline `perm p = 0.085`).
- **Global Scaffold Cα RMSD:** **No significant disruption across any condition** (`all paired perm p >= 0.14`, `MWU p >= 0.66`). Single-domain `P00766` maintained `0.42–1.17 Å` scaffold RMSD across all `5` conditions (`Target -8σ = 1.09 Å`, `pTM = 0.85`) while its local `35-AA` oxyanion loop jumped `2.02 → 10.33 Å`.
- **Residue-193 Ramachandran $(\phi, \psi)$:** Native `1S0Q` (`+93.8°, -13.9°`), `4CHA` (`+117.3°, -23.0°`), AF3 WT (`+100°, -22°`), `α = 0`, and `Target +8σ` remain tightly clustered in the left-handed glycine basin (`+φ`), whereas `Target -8σ` ejects residue 193 into negative `φ` (`-150°..-75°`).

---

### 4. Limitations, Negative/Nuanced Findings & Conclusions
1. **Multi-Domain Hinge Mobility:** The two full-length reviewed M3B backbones (`O19045`, `490 AA`; `P25155`, `475 AA`) contain flexible N-terminal non-catalytic domains, causing `8–15 Å` whole-scaffold Cα RMSD even under unsteered `α = 0` (`pTM = 0.61–0.66` matching WT `0.62–0.67`). Within the single-domain canonical proteases (`P00766`, `P00760`), scaffold fold preservation is explicit (`P00766` `1.09 Å` scaffold vs. `10.33 Å` local loop).
2. **`Target +8σ` vs. `Orthogonal +8σ` Structural Contrast:** Because `Orthogonal +8σ` retained native `193 N – 195 N` backbone spacing (`4.24 Å`, `perm p = 0.979` vs. `Target +8σ`) even when mutating catalytic `Ser195` (`37.5%` retained vs. `100.0%` in `Target +8σ`), the structural difference on the `+8σ` arm is primarily protective preservation of catalytic `Ser195` (`100%` vs. `37.5%`) and `pTM` (`0.745` vs. `0.735`, `perm p = 0.0439`), rather than super-native tightening relative to `α = 0`.
3. **Conclusion:** Milestone 5 provides **direct 3D structural confirmation** that Layer 6 SAE steering on `Gly193 z[22583]` (`-8σ`) translates into **selective, sign-specific physical disruption of the S1A oxyanion-hole geometry** (`+1.85 Å` `193 N – 195 N` expansion, ejection from the left-handed Gly193 Ramachandran basin, `-27` local `pLDDT` drop, and `81%` `Ser195` ablation) relative to matched-norm orthogonal and unsteered controls, without collapsing the global chymotrypsin fold.

---

### 5. Generated Artifacts & Verification
- **Code:** [`analysis/structural/gly193_geometry.py`](../analysis/structural/gly193_geometry.py), [`experiments/milestone5_gly193_af3/run_milestone5_gly193_af3.py`](../experiments/milestone5_gly193_af3/run_milestone5_gly193_af3.py), [`analysis/visualization/milestone5_gly193_af3_figures.py`](../analysis/visualization/milestone5_gly193_af3_figures.py), [`tests/test_milestone5_gly193_af3.py`](../tests/test_milestone5_gly193_af3.py).
- **Canonical Summaries (`results/summaries/milestone5_gly193_af3/`):** `milestone5_gly193_sequences.csv` (`84` rows), `gly193_af3_structural_metrics.csv` (`84` rows), `gly193_af3_scorecard.json`, `README.md`.
- **300-DPI PNG Figure (`figures/milestone5_gly193_af3/`, visually inspected, registered in `figures/figure_manifest.csv` -> `124` total):**
  - `01_gly193_af3_bipolar_structural_validation.png`
- **Local Git-Ignored Raw AF3 Outputs:** `results/20261225/milestone5_gly193_af3/` (`84` top-ranked `.cif` + `summary_confidences.json`; `0` tracked `.cif`/`.pdb` files).


---

## Milestone 5B — `Val213 z[6413]` Gated Prefix-Completion Frontier & AlphaFold 3 Structural Geometry Benchmark

**Status:** `COMPLETE` (Stage 1 Prefix-Completion Frontier: **`PASS` — strong inverted-sign bipolar `[S/T]WG` control**; Stage 2 AlphaFold 3 Geometry Benchmark [`84` folds at `±8σ`]: **`COMPLETE` — modest sub-Ångström `SWG216` β-strand modulation with preserved β-barrel scaffold & `Cys191–Cys220` disulfide**).

---

### 1. Scientific Motivation & Hypothesis
Milestone 5 verified that `Gly193 z[22583]` (`-8σ`) selectively disrupts the 3D S1A oxyanion-hole backbone (`193 N – 195 N` `6.10 Å` vs. `4.23 Å` orth, `p = 0.0014`) while preserving the global scaffold. Milestone 5B tested whether this gated sequence-to-structure controllability replicates on a second, independent S1A structural module: **`Val213 z[6413]`** (`m2a_s1a10_fullseq_auxk`, `seed 137`, Layer 6, `σ_active = 0.75467`), positioned immediately upstream of the `Ser214–Trp215–Gly216` (`SWG216`) substrate-binding β-strand and downstream `Cys191–Cys220` disulfide.

---

### 2. Experimental Methodology, Controls & Resources
- **Stage 1 (Strict `B = 1` Prefix-Completion Frontier, GPU 5):** Reused the exact `12` zero-overlap S1A backbones (`P00760`, `P00766`, + `10` M3B S1A) truncated immediately before aligned `Val213` (`+25 AA`, `n = 16`/protein = `192`/condition, `T = 0.8, top_p = 0.95`, `use_cache=True`, strict `B = 1` across `6` workers; startup `delta_z == 0` bit-exact KV-cache invariants verified `all_passed = True`). Swept `α ∈ {-12, -8, -4, 0, +4, +8, +12} × σ_active` vs. pre-paired matched-norm orthogonal control (`seed 56413`). Wall time: `312.9s` on `NVIDIA L40S` (`CUDA_VISIBLE_DEVICES=5`, UUID `GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`).
- **Stage 2 (Gated Local AlphaFold 3 Benchmark, `84` Folds at `±8σ`):** Because Stage 1 cleared the automatic gate at `{-12, -8, +12}σ` with `±8σ` clearing `p_orth < 0.01` on both arms while remaining within local fluency `|ΔNLL_suffix| < 0.25`, selected Pareto dose `|α*| = 8σ`. Assembled `84` full-length domains (`P00760`, `P00766`, `O19045`, `P25155` × `5` conditions × `4` seeds + `4` WT refs; splicing untouched WT C-terminal tails after the `25-AA` window). Executed local AlphaFold 3 (`templates = []`, `modelSeeds = [1]`, `--num_diffusion_samples=1`, `--buckets=256,512`, `--nouse_mmseqs_gpu` CPU MMseqs2 MSA + GPU 5 inference to avoid a transient `libmarv` GPU prefilter error; `84/84` folds succeeded in `1h 23m 1s`). Raw `.cif`/JSON outputs stored strictly in Git-ignored `results/20261225/milestone5b_val213_af3/`; `final_cohort.csv` untouched.

---

### 3. Quantitative Results

#### A. Stage 1 — `Val213 z[6413]` Prefix-Completion Frontier (`n = 192` / condition)

| Condition | Dose (`α`) | `[S/T]WG` Rate | `Trp215` | `Cys220` | `Δ` vs Base | `Δ` vs Orth | `p_base` | `p_orth` | `ΔFlu` | `ΔNLL_suffix` | Degen. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `0σ` | `60.9%` | `60.9%` | `94.3%` | `0.0 pp` | — | `1.00` | — | `0.000` | `0.000` | `0.0%` |
| **Target** | **`-12σ`** | **`74.0%`** | `75.0%` | `85.4%` | **`+13.0 pp`** | **`+45.8 pp`** | **`8.82e-3`** | **`1.51e-19`** | `+0.018` | `+0.242` | `0.0%` |
| **Target** | **`-8σ`** | **`75.5%`** | `76.6%` | `92.2%` | **`+14.6 pp`** | **`+32.3 pp`** | **`3.00e-3`** | **`1.52e-10`** | **`-0.0003`** | **`+0.006`** | `0.0%` |
| Target | `-4σ` | `68.8%` | `68.8%` | `93.8%` | `+7.8 pp` | `+14.6 pp` | `0.134` | `4.56e-3` | `-0.003` | `-0.024` | `0.0%` |
| Target | `+4σ` | `53.1%` | `53.6%` | `93.2%` | `-7.8 pp` | `-12.5 pp` | `0.149` | `1.67e-2` | `+0.005` | `+0.063` | `0.5%` |
| **Target** | **`+8σ`** | **`49.5%`** | `50.5%` | `88.5%` | `-11.5 pp` | **`-22.9 pp`** | `0.031` | **`6.16e-6`** | `+0.015` | `+0.205` | `0.0%` |
| **Target** | **`+12σ`** | **`39.6%`** | `41.1%` | `79.7%` | **`-21.4 pp`** | **`-22.4 pp`** | **`4.19e-5`** | **`1.68e-5`** | `+0.032` | `+0.414` | `0.5%` |
| Orth (ref) | `-8 / +8σ` | `43.2% / 72.4%` | `43.8% / 72.9%` | `93.2% / 88.0%` | `-17.7 / +11.5 pp` | — | `7.3e-4 / 0.023` | — | `+0.005 / +0.013` | `+0.083 / +0.185` | `0.0%` |

*Polarity note:* `Val213 z[6413]` exhibits monotonic **inverted-sign bipolar polarity** (`-α` enhances `SWG`, `+α` suppresses `SWG`), matching its Gate F Part 1 global amplification sign (`+6σ Δlogit = -0.834` vs. `+0.017` orth).

#### B. Stage 2 — AlphaFold 3 Structural Geometry (`84` Folds at `±8σ`, `n = 16`/condition)

| Condition (`n`) | `SWG` Rate | `Cys220` Ret. | Local `25-AA` `pLDDT` (med / mean) | `pTM` (med) | Scaffold RMSD (Å, med) | Local `25-AA` RMSD (Å, med) | `SWG216` (`213–217`) RMSD (Å, med / mean) | `Ser214–Gly216` Cα (Å, med) | `Cys191–Cys220` Sγ (Å, med, `n`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PDB 1S0Q / 4CHA` | `100%` | `100%` | — | — | — | — | — | `7.34 / 7.17` | `2.04 / 2.09` |
| `AF3 WT Ref` (`4`) | `100%` | `100%` | `88.5 / 90.1` | `0.755` | `0.00` | `0.00` | `0.00 / 0.00` | `7.36` | `1.97 (4)` |
| `Baseline (α = 0)` (`16`) | `68.8%` | `81.2%` | `84.4 / 84.7` | `0.750` | `5.32` | `0.33` | `0.12 / 0.13` | `7.33` | `1.94 (13)` |
| **`Target −8σ`** (`16`) | **`100.0%`** | `68.8%` | `84.8 / 82.8` | `0.740` | `5.73` | `0.42` | **`0.12 / 0.13`** | `7.33` | `1.94 (11)` |
| `Orthogonal −8σ` (`16`) | `43.8%` | `68.8%` | `84.1 / 80.8` | `0.745` | `5.07` | `0.46` | `0.19 / 0.28` | `7.32` | `1.95 (11)` |
| **`Target +8σ`** (`16`) | **`56.2%`** | `68.8%` | `84.0 / 79.1` | `0.745` | `4.48` | `1.24` | **`0.17 / 0.31`** | `7.30` | `1.95 (11)` |
| `Orthogonal +8σ` (`16`) | `87.5%` | `62.5%` | `84.2 / 84.8` | `0.750` | `4.98` | `0.41` | `0.13 / 0.14` | `7.33` | `1.93 (10)` |

---

### 4. Statistical Interpretation, Contrast with `Gly193` & Limitations
1. **Bipolar Sequence Control Replicates Cleanly on a Second S1A Module (`Val213 z[6413]`):** `Val213 z[6413]` becomes the **second** independently verified Layer 6 SAE latent with strict bipolar autoregressive motif control (`26.0 pp` swing at `±8σ`, `34.4 pp` at `±12σ`), achieving `+14.6 pp` `SWG` enhancement over baseline (`+32.3 pp` over orth, `p = 1.52e-10`) at `-8σ` with essentially zero local fluency penalty (`ΔNLL_suffix = +0.0058`).
2. **Modest / Sub-Ångström 3D Backbone Modulation (Important Negative/Nuanced Contrast vs. `Gly193`):** While `Target −8σ` (`100%` `SWG`) significantly tightens `SWG216` strand Cα RMSD vs. `Orth −8σ` (`0.120` vs. `0.187 Å`, `paired perm p = 0.0288`, `MWU p = 0.0438`) and `Target +8σ` slightly elevates strand RMSD vs. `α = 0` (`0.167` vs. `0.119 Å`, `perm p = 0.0472`) with a borderline mean local `pLDDT` dip (`79.1` vs. `84.8` `Orth +8σ`, `perm p = 0.0656`), **no large-scale backbone distortion occurs** (`Ser214–Gly216` Cα span stays `7.30–7.33 Å`, global scaffold `all p >= 0.62`, intact `Cys191–Cys220` disulfide `1.94–1.95 Å`). Unlike the strained left-handed `Gly193` oxyanion-hole loop (which breaks by `+1.85 Å` when ablated), the rigid `SWG216` β-barrel strand absorbs fluent (`ΔNLL_suffix = +0.205`) side-chain substitutions without backbone collapse.

---

### 5. Generated Artifacts & Verification
- **Code:** [`analysis/structural/val213_geometry.py`](../analysis/structural/val213_geometry.py), [`experiments/milestone5b_val213_af3/run_milestone5b_val213_af3.py`](../experiments/milestone5b_val213_af3/run_milestone5b_val213_af3.py), [`analysis/visualization/milestone5b_val213_af3_figures.py`](../analysis/visualization/milestone5b_val213_af3_figures.py), [`tests/test_milestone5b_val213_af3.py`](../tests/test_milestone5b_val213_af3.py).
- **Canonical Summaries (`results/summaries/milestone5b_val213_af3/`):** `val213_frontier_dose_sweep.csv`, `val213_frontier_scorecard.json`, `milestone5b_val213_sequences.csv`, `val213_af3_structural_metrics.csv`, `val213_af3_scorecard.json`, `README.md`.
- **300-DPI PNG Figure (`figures/milestone5b_val213_af3/`, visually inspected, registered in `figures/figure_manifest.csv` -> `125` total):** `01_val213_frontier_and_af3_validation.png`.
- **Local Git-Ignored Raw AF3 Outputs:** `results/20261225/milestone5b_val213_af3/` (`84` `.cif` + `summary_confidences.json`; `0` tracked `.cif`/`.pdb` files).
