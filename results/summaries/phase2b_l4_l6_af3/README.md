# Phase 2B-AF3 — Structural Geometry Verification of `L4 + L6 (+4σ, +4σ)` `D189`-Switched S1 Pockets (`52` Folds)

## Summary

Local AlphaFold 3 (`templates = []`, CPU MMseqs2 `--nouse_mmseqs_gpu`, GPU 5 inference) structural verification of `52` full-length S1A protease folds (`4` backbones `P00760`, `P00766`, `O19045`, `P25155` × `3` conditions [`Baseline (0,0)`, `L4 + L6 (+4σ, +4σ)`, `Orth L4 + Orth L6 (+4σ, +4σ)`] × `4` matched seeds + `4` reused canonical WT AF3 refs; `reserved_cohort_opened: false`).

- **Global fold & active-site integrity preserved:** No global scaffold collapse (`pTM` median `0.715` vs. `0.725` base [`perm p = 0.427`] and `0.750` orth [`p = 0.098`]; scaffold RMSD `p = 0.668` vs. base, `p = 0.149` vs. orth; local `40-AA` `pLDDT` median `76.15` vs. `76.64` base [`p = 0.289`] and `74.60` orth [`p = 0.111`]).
- **`D189 → S/G/M/A189` switched subset (`n = 13` under `L4 + L6 (+4σ, +4σ)`):** `10/13` retain intact `Ser195`, canonical oxyanion hole (`median 4.41 Å`), catalytic triad (`His57 Nε2 – Ser195 Oγ` median `3.08 Å`, `Asp102 Oδ – His57 Nδ1` median `2.59 Å`), and sub-`0.15 Å` `GDSGG[PA]` backbone RMSD (`median 0.116 Å`). Standout `P00760` (`D189 → S189 / G189`) designs `s2` and `s11` achieve `pTM = 0.82–0.84`, oxyanion `4.23–4.24 Å`, triad `3.09 / 2.62–2.63 Å`, and intact `Cys191–Cys220` disulfide (`1.81–1.87 Å`).
- **Honest structural trade-offs:** `Cys191–Cys220` disulfide retention drops to `3/16` (`18.8%`; `2/13` switched) under `L4 + L6 (+4σ, +4σ)` vs. `8/16` (`50.0%`) Baseline and `7/16` (`43.8%`) Orth; `3/13` switched seeds mutate `Ser195` (`A/Q/E`), driving a modest overall `GDSGG[PA]` RMSD shift vs. Orth (`median 0.130 vs. 0.075 Å`, `perm p = 0.031`).

## Canonical Files

| File | Description |
|---|---|
| `phase2b_af3_sequences.csv` | `52` full-length assembled sequences with exact splice coordinates, `pos 189` residue identities, and `is_d189_to_chym189_switch` flags. |
| `phase2b_af3_structural_metrics.csv` | Per-structure AF3 geometric metrics (`pTM`, global/local `pLDDT`, scaffold/local/`GDSGG[PA]` RMSD, triad, oxyanion hole, S1 width `189 Cα – 216 Cα`, `Cys191–Cys220` disulfide). |
| `phase2b_af3_scorecard.json` | Condition-level summaries, `n = 16` paired permutation & MWU tests, and the dedicated `13`-fold `switched_d189_to_chym189_subset` sub-table. |

## Producing Code & Figure

- Script: [`experiments/phase2b_l4_l6_af3/run_phase2b_l4_l6_af3.py`](../../../experiments/phase2b_l4_l6_af3/run_phase2b_l4_l6_af3.py)
- Publication figure: [`figures/phase2b_l4_l6_af3/01_l4_l6_s1_pocket_af3_validation.png`](../../../figures/phase2b_l4_l6_af3/01_l4_l6_s1_pocket_af3_validation.png)
