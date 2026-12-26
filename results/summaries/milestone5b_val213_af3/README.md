# Milestone 5B — `Val213 z[6413]` Prefix-Completion Frontier & AlphaFold 3 Structural Geometry Benchmark

Canonical numerical summaries for Milestone 5B testing whether end-to-end autoregressive steering and 3D structural modulation replicate on a second, independent S1A module: **`Val213 z[6413]`** (`m2a_s1a10_fullseq_auxk`, `seed 137`, Layer 6, `σ_active = 0.75467`, upstream of the `Ser214–Trp215–Gly216` [`SWG216`] substrate-binding β-strand).

## Stage 1 — Strict `B = 1` Prefix-Completion Frontier (`PASS` — Inverted Bipolar Polarity)

- **Cohort & Cutpoint:** Exact `12` zero-overlap S1A backbones from `Gate F` Frontier, truncated immediately before aligned `Val213` (`+25 AA`, `n = 16`/protein = `192`/condition, `T = 0.8, top_p = 0.95`, strict `B = 1` KV-cache, `0.0` zero-delta startup invariants verified).
- **Inverted-Sign Bipolar Control (Consistent with Gate F Part 1 `global +6σ Δlogit = -0.834`):**
  - **`Target −8σ`** enhances aligned `[S/T]WG` to **`75.5%`** vs. `60.9%` baseline (`+14.6 pp`, `p_base = 3.00e-3`) and `43.2%` `Orth −8σ` (`+32.3 pp`, `p_orth = 1.52e-10`), with `0.0%` degeneracy and **`ΔNLL_suffix = +0.0058`**.
  - **`Target −12σ`** reaches `74.0%` vs. `28.1%` `Orth −12σ` (`+45.8 pp`, `p_base = 8.82e-3`, `p_orth = 1.51e-19`, `ΔNLL_suffix = +0.242`).
  - **`Target +8σ`** suppresses `[S/T]WG` to `49.5%` vs. `72.4%` `Orth +8σ` (`-22.9 pp`, `p_orth = 6.16e-6`, `p_base = 0.031`, `ΔNLL_suffix = +0.205 < 0.25`, `0.0%` degeneracy).
  - **`Target +12σ`** suppresses `[S/T]WG` to **`39.6%`** vs. `62.0%` `Orth +12σ` (`-22.4 pp`, `p_base = 4.19e-5`, `p_orth = 1.68e-5`, `ΔNLL_suffix = +0.414`, `0.5%` degeneracy).
- **Automatic Stage 1 Gate:** **`PASSED`** (`passing_doses = [-12, -8, +12]`, selected Pareto dose **`|α*| = 8σ`**, keeping both `±8σ` arms within local suffix fluency `|ΔNLL_suffix| < 0.25`).

## Stage 2 — AlphaFold 3 Structural Geometry (`84` Folds at `±8σ`, Identical MSA-Only `templates=[]`)

| Condition (`n`) | `SWG` Rate | `Cys220` Ret. | Local `25-AA` `pLDDT` (med / mean) | `pTM` (med) | Scaffold RMSD (Å, med) | Local `25-AA` RMSD (Å, med) | `SWG216` (`213–217`) RMSD (Å, med / mean) | `Ser214–Gly216` Cα (Å, med) | `Cys191–Cys220` Sγ (Å, med, `n`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PDB 1S0Q / 4CHA` | `100%` | `100%` | — | — | — | — | — | `7.34 / 7.17` | `2.04 / 2.09` |
| `AF3 WT Ref` (`4`) | `100%` | `100%` | `88.5 / 90.1` | `0.755` | `0.00` | `0.00` | `0.00 / 0.00` | `7.36` | `1.97 (4)` |
| `Baseline (α = 0)` (`16`) | `68.8%` | `81.2%` | `84.4 / 84.7` | `0.750` | `5.32` | `0.33` | `0.12 / 0.13` | `7.33` | `1.94 (13)` |
| **`Target −8σ`** (`16`) | **`100.0%`** | `68.8%` | `84.8 / 82.8` | `0.740` | `5.73` | `0.42` | **`0.12 / 0.13`** | `7.33` | `1.94 (11)` |
| `Orthogonal −8σ` (`16`) | `43.8%` | `68.8%` | `84.1 / 80.8` | `0.745` | `5.07` | `0.46` | `0.19 / 0.28` | `7.32` | `1.95 (11)` |
| **`Target +8σ`** (`16`) | **`56.2%`** | `68.8%` | `84.0 / 79.1` | `0.745` | `4.48` | `1.24` | **`0.17 / 0.31`** | `7.30` | `1.95 (11)` |
| `Orthogonal +8σ` (`16`) | `87.5%` | `62.5%` | `84.2 / 84.8` | `0.750` | `4.98` | `0.41` | `0.13 / 0.14` | `7.33` | `1.93 (10)` |

- **3D Structural Outcome (Honest Contrast with `Gly193`):**
  - `Target −8σ` (`100%` `SWG`) protects `SWG216` strand Cα RMSD relative to `Orth −8σ` (`0.120 Å` vs. `0.187 Å`, `d_pair = -0.152 Å`, `paired perm p = 0.0288`, `MWU p = 0.0438`).
  - `Target +8σ` (`56.2%` `SWG`) induces a small sub-Ångström increase in `SWG216` strand RMSD vs. `α = 0` (`0.167 Å` vs. `0.119 Å`, `d_pair = +0.177 Å`, `perm p = 0.0472`, `MWU p = 0.109`) and a borderline mean local `pLDDT` dip (`79.1` vs. `84.8` `Orth +8σ`, `perm p = 0.0656`), while **preserving** the β-barrel backbone (`Ser214–Gly216` Cα `7.30 Å` vs. `7.33 Å`), global scaffold (`all p >= 0.62`), and intact `Cys191–Cys220` disulfide (`1.95 Å`).
  - Unlike `Gly193 z[22583]` (where ablating a strained left-handed glycine oxyanion hole caused `+1.85 Å` backbone distortion and `-27` local `pLDDT` collapse), fluent `±8σ` `Val213` steering achieves strong bipolar sequence control (`SWG 100%` vs `56%` on the 4-backbone subset; `75.5%` vs `49.5%` across 12 S1A) while keeping the rigid `SWG216` β-strand backbone largely fold-preserving.

## Canonical Files

- `val213_frontier_dose_sweep.csv` & `val213_frontier_scorecard.json` — Stage 1 frontier (`13` rows, `192` completions/condition, automatic gate decision).
- `milestone5b_val213_sequences.csv` — Stage 2 assembled full-length sequences (`84` rows).
- `val213_af3_structural_metrics.csv` & `val213_af3_scorecard.json` — Stage 2 AlphaFold 3 structural geometry metrics (`84` rows) and paired statistical comparisons.
- **Producing Script:** [run_milestone5b_val213_af3.py](file:///home/svs25/SAE/experiments/milestone5b_val213_af3/run_milestone5b_val213_af3.py)
- **Figure:** [01_val213_frontier_and_af3_validation.png](file:///home/svs25/SAE/figures/milestone5b_val213_af3/01_val213_frontier_and_af3_validation.png)
