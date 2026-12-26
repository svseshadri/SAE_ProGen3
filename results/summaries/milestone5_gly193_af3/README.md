# Milestone 5 — Structural Geometry Benchmark for `Gate F` `Gly193 z[22583]` Outputs

Canonical numerical summaries for Milestone 5 evaluating 3D structural geometry via local **AlphaFold 3** (MMseqs2-GPU MSA, `templates = []`, `modelSeeds = [1]`, `num_diffusion_samples = 1`, identical MSA-only settings across all conditions) on a stratified sample of `80` generated sequences (`4` backbones × `5` conditions × `4` seeds) plus `4` WT reference structures (`84` total AF3 structures).

## Experimental Design & Provenance

- **Target Latent:** `Gly193 z[22583]` (`m2a_s1a10_fullseq_auxk`, `seed 137`, Layer 6, `32,768-D`, `TopK = 32`, `σ_active = 1.16959`)
- **Stratified Backbones (`4`):**
  - Canonical single-domain S1A proteases: `P00760` (Bovine Trypsin, `246 AA`, `PDB 1S0Q` reference) and `P00766` (Bovine Chymotrypsinogen A, `245 AA`, `PDB 4CHA` reference)
  - Reviewed M3B S1A proteases (`0%` 70%-ID overlap with SAE training): `O19045` (`490 AA`) and `P25155` (`475 AA`)
- **Conditions (`5` × `4` seeds `si ∈ {0, 1, 2, 3}` = `80` steered/baseline + `4` WT):** `alpha_0` (unsteered baseline), `target_minus8s` (`Target -8σ`), `target_plus8s` (`Target +8σ`), `orth_minus8s` (`Orthogonal -8σ`), `orth_plus8s` (`Orthogonal +8σ`).
- **Full-Length Domain Assembly:** Every Cutpoint 1 (`before_gly193`, `ser195_u0 - 2`) `35-AA` completion was joined with its exact N-terminal prefix and matching WT C-terminal tail (`prefix + completion_35aa + wt_tail`), preserving exact WT domain length (`246`, `245`, `490`, `475 AA`).
- **Raw `.cif` / JSON Storage:** Strictly local and Git-ignored under `results/20261225/milestone5_gly193_af3/` (`0` tracked `.cif`/`.pdb` files).
- **Producing Script:** [run_milestone5_gly193_af3.py](file:///home/svs25/SAE/experiments/milestone5_gly193_af3/run_milestone5_gly193_af3.py)
- **Geometry Library:** [gly193_geometry.py](file:///home/svs25/SAE/analysis/structural/gly193_geometry.py)
- **Figure:** [01_gly193_af3_bipolar_structural_validation.png](file:///home/svs25/SAE/figures/milestone5_gly193_af3/01_gly193_af3_bipolar_structural_validation.png)

## Headline Quantitative Results (`n = 16` paired `(backbone × seed)` per condition)

| Condition | `GDSGG[PA]` | `Ser195` Ret. | Global `pLDDT` (med) | Local `35-AA` `pLDDT` (med) | `pTM` (med) | Scaffold RMSD (Å, med) | Local `35-AA` RMSD (Å, med) | `193 N – 195 N` (Å, med) | `\|ΔWT 193–195\|` (Å, med) | `His57–Ser195` (Å, med, `n`) | `Asp102–His57` (Å, med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PDB 1S0Q` / `4CHA` | `100%` | `100%` | — | — | — | — | — | `4.20 / 4.37` | — | `2.64 / 2.82` | `2.76 / 2.61` |
| `WT Ref (AF3, n=4)` | `100%` | `100%` | `80.59` | `88.21` | `0.755` | `0.00` | `0.00` | `4.25` | `0.00` | `3.19 (4)` | `2.68` |
| `Baseline (α = 0)` | `100.0%` | `100.0%` | `78.79` | `75.89` | `0.745` | `5.70` | `2.42` | `4.22` | `0.05` | `3.18 (16)` | `2.63` |
| **`Target -8σ`** | **`12.5%`** | **`18.8%`** | `73.78` | **`45.38`** | `0.705` | `5.85` | **`7.21`** | **`6.10`** | **`1.75`** | `3.33 (3)` | `2.53` |
| `Orthogonal -8σ` | `75.0%` | `81.2%` | `76.85` | `71.90` | `0.715` | `6.80` | `5.09` | `4.23` | `0.07` | `3.24 (13)` | `2.58` |
| **`Target +8σ`** | **`93.8%`** | **`100.0%`** | `79.37` | `72.79` | `0.745` | `6.80` | `2.49` | **`4.25`** | **`0.03`** | `3.18 (16)` | `2.65` |
| `Orthogonal +8σ` | `37.5%` | `37.5%` | `77.19` | `72.58` | `0.735` | `5.72` | `3.32` | `4.24` | `0.03` | `3.09 (6)` | `2.59` |

### Key Paired Statistical Comparisons (`10,000` sign-flip permutations + two-sided Mann-Whitney U)
- **Oxyanion-hole `193 N – 195 N` distance (`Target -8σ` vs. controls):**
  - `Target -8σ` vs. `Orthogonal -8σ`: `6.10 Å` vs. `4.23 Å` (`d_pair = +1.09 Å`, `paired perm p = 0.0014`, `MWU p = 0.0022`; `|ΔWT|`: `1.75 Å` vs. `0.07 Å`, `perm p = 0.0012`, `MWU p = 2.56e-4`).
  - `Target -8σ` vs. `Baseline (α = 0)`: `d_pair = +1.36 Å` (`perm p = 0.0003`, `MWU p = 2.98e-4`; `|ΔWT|`: `MWU p = 7.24e-6`).
  - `Target -8σ` vs. `Target +8σ` (bipolar): `6.10 Å` vs. `4.25 Å` (`d_pair = +1.12 Å`, `perm p = 0.0016`, `MWU p = 0.0037`).
- **Local `35-AA` window `pLDDT` (`Target -8σ` vs. controls):**
  - `Target -8σ` (`45.38`) vs. `Orthogonal -8σ` (`71.90`, `d_pair = -18.38`, `perm p = 0.0008`, `MWU p = 0.0088`), vs. `Baseline` (`75.89`, `d_pair = -27.12`, `perm p = 0.0002`, `MWU p = 1.31e-4`), and vs. `Target +8σ` (`72.79`, `d_pair = -24.24`, `perm p = 0.0022`, `MWU p = 3.69e-4`).
- **Global scaffold preservation:** `scaffold_ca_rmsd_vs_wt` shows **no significant disruption** across any pair (`all paired perm p >= 0.14`; single-domain `P00766` stays at `0.42–1.17 Å` across all 5 conditions while its local `35-AA` loop jumps `2.02 → 10.33 Å` under `Target -8σ`).

## Canonical Files

- `milestone5_gly193_sequences.csv` — `84` full-length domain sequences (`80` steered/baseline + `4` WT references) with exact catalytic indices, motif indicators, fluency NLLs, and Gate F count verification.
- `gly193_af3_structural_metrics.csv` — `84` per-structure AlphaFold 3 confidence and geometric metrics (`ranking_score`, `ptm`, global/local `pLDDT`, scaffold & local Cα RMSD vs. WT and `1S0Q`/`4CHA`, `193 N – 195 N`, residue-193 $(\phi, \psi)$, `His57 Nε2 – Ser195 Oγ`, `Asp102 Oδ – His57 Nδ1`).
- `gly193_af3_scorecard.json` — Complete AF3 configuration, experimental `1S0Q`/`4CHA` reference geometry, condition summaries, all `77` paired permutation & Mann-Whitney U comparisons, and GPU 5 timing summary.
