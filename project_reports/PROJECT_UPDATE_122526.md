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
