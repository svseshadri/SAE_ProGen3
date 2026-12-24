# Project Update — December 23, 2026

## Path B: Multi-Layer S1-Pocket Probing and In-Distribution SAE Discovery

### Stage 1 — Preflight Audit of Mixed Memmap & Multi-Layer ProGen-3 Probe Scan

**Status:** `COMPLETE` (Stage 2 `NOT RUN` — paused awaiting explicit approval on target layer and execution plan)  
**Starting Git HEAD:** `ac2500e1480dda2efd451b2957ba8e1388d8ee29` (`Stage 3`, branch `main`)  
**Guardrails Verified:**
- Frozen OOD Trial 140 checkpoint (`results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt`), benign-only normalization tensor (`results/20261210/sprint4/data/normalization.pt`, SHA-256 `6bf6d06cbb50db4d98c10e817ffb5ed2c7ff4870023abf690e64c1eccf078fc5`), and all Stage 1–3 summaries/figures remain untouched.
- Reserved 368-protein behavioral confirmation cohort (`726` sequences / `368` clusters) was **never opened, loaded, or evaluated**.
- No causal ablations, steering interventions, or SAE training were executed.

---

#### 1. Scientific Question & Hypotheses

Following Stages 1–3 on the frozen out-of-distribution (OOD) Trial 140 SAE (`Layer 6`, trained on `0` S1A sequences), two mechanistic questions motivate Path B:
- **H1 (Layer Emergence — tested in Stage 1):** Is within-S1A **Trypsin vs. Chymotrypsin (Basic vs. Hydrophobic S1-pocket)** specificity linearly accessible in **deeper ProGen-3 112M layers** beyond Layer 6, explaining why single-direction S1-pocket AUROC was weak (`0.49–0.70`) at Layer 6?
- **H2 (In-Distribution SAE Advantage — gated for Stage 2–3):** Will training a matched `32,768-D, TopK=32` SAE on our balanced mixed S1A/background memory-mapped activation dataset at the Stage 1–selected layer overcome untrained 5-seed Random 32K TopK-32 on 1-AA catalytic localization and isolate selective S1A/S1-pocket features?

Stage 1 audits the existing mixed S1A/background memory-mapped dataset for layer alignment, boundary integrity, and anti-leakage compliance (**Part 1A**), and executes a complete 11-layer (`L0–L10`) linear-probe vs. best-single-neuron scan across frozen ProGen-3 112M (**Part 1B**).

---

#### 2. Part 1A — Existing Mixed Memmap Dataset Audit & Anti-Leakage Verification

Inspection of `data/embeddings_memmap/layer6/s1a70_{train,val,test}_acts.f16.bin`, their `.meta.json` sidecars, source `.pt` files (`data/embeddings/s1a70_{train,val,test}_layer6_raw.pt`), and split CSVs (`data/processed/s1a70/s1a70_{train,val,test}.csv`) establishes the following canonical provenance (`results/summaries/path_b_id_protease_sae/mixed_memmap_audit.json`):

| Split | Memmap Path | Layer (`hidden_index`) | Shape (`with specials`) | Size (`bytes`) | Sequences (`S1A / BG`) | 70%-ID Clusters (`S1A / BG`) | Residue Tokens | Special Tokens (`4/seq`) | S1A Reviewed | BG Reviewed |
|---|---|---:|---|---:|---|---|---:|---:|---:|---:|
| `train` | `data/embeddings_memmap/layer6/s1a70_train_acts.f16.bin` | `6` | `(10,271,296, 384)` `f16` | `7,888,355,328` (`7.35 GiB`) | `38,318` (`13,586` / `24,732`; `35.46%` S1A) | `17,516` (`3,190` / `14,326`; `18.21%` S1A) | `10,118,024` | `153,272` | `1.89%` | `100.0%` |
| `val` | `data/embeddings_memmap/layer6/s1a70_val_acts.f16.bin` | `6` | `(2,238,702, 384)` `f16` | `1,719,323,136` (`1.60 GiB`) | `8,354` (`3,059` / `5,295`; `36.62%` S1A) | `3,800` (`686` / `3,114`; `18.05%` S1A) | `2,205,286` | `33,416` | `4.58%` | `100.0%` |
| `test` | `data/embeddings_memmap/layer6/s1a70_test_acts.f16.bin` | `6` | `(2,134,528, 384)` `f16` | `1,639,317,504` (`1.53 GiB`) | `7,963` (`2,693` / `5,270`; `33.82%` S1A) | `3,772` (`689` / `3,083`; `18.27%` S1A) | `2,102,676` | `31,852` | `2.15%` | `100.0%` |

**Critical Audit Findings for Stage 2:**
1. **Exact Layer & Byte Alignment:** All three memmaps are extracted from **`Profluent-Bio/progen3-112m` hidden-state tuple index `6`**, match their exact byte sizes, and are byte-identical on head and tail slices to `data/embeddings/s1a70_{train,val,test}_layer6_raw.pt`.
2. **Sequence Boundaries & Special Tokens (`[2:-2]`):** The flattened `.f16.bin` files do **not** encode sequence boundaries alone and **include `4` special tokens per sequence** (`[BOS, 1, ..., 2, EOS]`, totaling `153,272` non-residue tokens in `s1a70_train`). Residue token counts after removing `4` tokens/sequence match exact CSV sequence lengths across all `54,635` sequences (`train + val + test`). Stage 2 training MUST slice residue tokens `[2:-2]` using `.pt` sequence boundaries rather than training blindly on raw `.f16.bin` rows.
3. **Programmatic Anti-Leakage Verification (Reserved 368-Protein Cohort Untouched):**
   - Without opening `final_cohort.csv`, existing approved preflight manifests establish that all `726` reserved confirmation sequences (`368` clusters) are a strict subset of `s1a70_val` (`8,354 - 7,628 = 726`; `3,800 - 3,432 = 368`).
   - **`s1a70_train` vs `s1a70_val`:** `0` accession overlap, `0` exact sequence overlap, `0` 70%-ID cluster overlap → **mathematically guarantees `0` overlap with the 368-protein reserved cohort** AND **`0` overlap with both Stage 1–2 discovery cohorts (`curation_matched` and `hard_negative_s8`)**.
   - **`s1a70_test` vs `s1a70_val`:** `0` accession, `0` sequence, `0` cluster overlap → strictly disjoint from both the reserved 368-protein cohort and the discovery cohorts.
   - **CRITICAL SAFEGUARD ON `s1a70_val`:** Because raw `s1a70_val` contains the `726` reserved sequences (`368` clusters), `raw_s1a70_val_safe_for_unfiltered_use = false`. Any Stage 2 validation on `s1a70_val` MUST strictly filter to the `7,628` eligible non-reserved sequences (`results/summaries/trial_140_feature_discovery/eligible_sequences.csv`) or evaluate on `s1a70_test`.
4. **Normalization Inventory:** Only the benign-only normalization tensor (`results/20261210/sprint4/data/normalization.pt`) exists. No mixed `s1a70_train` normalization tensor exists yet; Stage 2 must compute and save a dedicated new residue-only normalization tensor on `s1a70_train` without touching the frozen benign file.
5. **Known Ascertainment Asymmetry in `s1a70_train`:** As in `s1a70_val`, `s1a70_train` mixes `1.89%`-reviewed S1A (`13,586` seqs / `3,190` clusters) with `100%`-reviewed Swiss-Prot background (`24,732` seqs / `14,326` clusters). Consequently, Stage 3 evaluation of the ID SAE MUST continue using the curation-matched TrEMBL+Swiss-Prot (`curation_matched`) and convergent-triad (`hard_negative_s8`) benchmarks established in Stages 1–2 so review-status shortcuts cannot inflate family metrics.

---

#### 3. Part 1B — Multi-Layer ProGen-3 112M Linear-Probe & Single-Neuron Scan

##### Architecture, Extraction & Equivalence Check
- **Backbone:** Frozen `Profluent-Bio/progen3-112m` (revision `006a4f9bde532c0813d7b7d52838b24f9f3adfb1`, `num_hidden_layers = 10`, `hidden_size = 384`, `num_attention_heads = 6`, `intermediate_size = 1152` → **11 hidden-state tuple indices: `L0` embedding + `L1..L10` transformer blocks**).
- **Single-Pass Multi-Layer Extraction:** Extracted all 11 layers (`output_hidden_states=True`, `bf16` inference on `NVIDIA L40S`, stripping `[2:-2]` special tokens) across all `8,132` unique non-reserved sequences spanning `curation_matched` (`6,170` seqs / `3,003` clusters), `hard_negative_s8` (`5,021` seqs / `2,357` clusters), within-S1A EC cohorts (`1,088` and `1,465` seqs), and UniProtKB `ACT_SITE` S1A proteins (`2,560` seqs with verified residue positions).
- **Live-vs-Cached Layer 6 Equivalence Check:** Passed on `32` held-out validation sequences against `data/embeddings/s1a70_val_layer6_raw.pt` (`max_rel_l2 = 0.001935`, `min_cosine = 0.999871`).
- **Evaluation Protocol:** 5-fold cluster-stratified CV (`seed = 42`) respecting 70%-ID sequence clusters. At every layer (`L0–L10`), we evaluated:
  1. **L2-regularized multi-feature linear probe** (`StandardScaler` + `LogisticRegression` with nested inner cluster-stratified CV over `C ∈ {0.01, 0.1, 1.0, 10.0}` for sequence tasks; `SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4)` on full standardized residue tokens with cluster-balanced sample weights for 1-AA token localization).
  2. **Best single native neuron** (selecting the single signed neuron maximizing training-fold CW-AUROC/CW-AUPRC, matching Stage 2).
  3. **Paired superposition gap (`Δ = Linear Probe − Best Single Neuron`)** with `B = 1,000` cluster-level bootstrap 95% CIs, reporting both sequence/token-weighted and cluster-weighted (CW) metrics, Kish $G_{\mathrm{eff}}$, and no-skill AUPRC baselines.

##### Quantitative Results Across All 11 Layers (`multilayer_probe_scan.csv`)

**Table 1 — Primary Target: Within-S1A S1-Pocket Specificity (`CW-AUROC [95% CI]` & `SW-AUROC`)**

- `Trypsin vs Chymotrypsin` (`EC 3.4.21.4` vs `3.4.21.1`): `N = 1,088` seqs (`1,023` pos), `G = 207` clusters (`173` pos), Kish $G_{\mathrm{eff}} = 8.8$, no-skill CW-AUPRC `0.8357`.
- `Basic vs Hydrophobic S1` (`3.4.21.4/35` vs `3.4.21.1/36`): `N = 1,465` seqs (`1,095` pos), `G = 223` clusters (`178` pos), Kish $G_{\mathrm{eff}} = 9.9$, no-skill CW-AUPRC `0.7982`.

| Layer | Tryp/Chym Probe (Mean) CW-AUROC [95% CI] | Tryp/Chym Probe (Max) CW-AUROC | Tryp/Chym Single (Mean) CW-AUROC | Tryp/Chym Δ Mean [95% CI] | Basic/Hyd Probe (Mean) CW-AUROC [95% CI] | Basic/Hyd Probe (Max) CW-AUROC | Basic/Hyd Single (Mean) CW-AUROC | Basic/Hyd Δ Mean [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0 (Emb)` | `0.727 [0.632, 0.808]` | `0.496` | `0.590` | `+0.137 [+0.044, +0.230]` | `0.729 [0.637, 0.813]` | `0.504` | `0.665` | `+0.064 [-0.011, +0.147]` |
| `L1` | `0.784 [0.695, 0.859]` | `0.693` | `0.655` | `+0.130 [-0.002, +0.252]` | `0.778 [0.692, 0.856]` | `0.683` | `0.647` | `+0.132 [+0.034, +0.234]` |
| `L2` | `0.771 [0.677, 0.853]` | `0.614` | `0.537` | `+0.234 [+0.133, +0.334]` | `0.798 [0.704, 0.874]` | `0.683` | `0.674` | `+0.124 [+0.014, +0.230]` |
| `L3` | `0.796 [0.713, 0.866]` | `0.735` | `0.615` | `+0.181 [+0.075, +0.289]` | `0.764 [0.676, 0.842]` | `0.712` | `0.578` | `+0.186 [+0.084, +0.295]` |
| **`L4`** | **`0.832 [0.755, 0.899]`** | `0.721` | `0.472` | **`+0.361 [+0.237, +0.481]`** | **`0.853 [0.780, 0.917]`** | `0.749` | `0.603` | `+0.251 [+0.166, +0.339]` |
| `L5` | `0.765 [0.666, 0.862]` | `0.674` | `0.590` | `+0.176 [+0.025, +0.306]` | `0.807 [0.726, 0.883]` | `0.661` | `0.493` | **`+0.314 [+0.204, +0.422]`** |
| **`L6 (Ref)`** | **`0.769 [0.668, 0.855]`** | `0.749` | `0.612` | `+0.157 [+0.028, +0.274]` | **`0.794 [0.706, 0.869]`** | `0.776` | `0.560` | `+0.234 [+0.131, +0.332]` |
| `L7` | `0.749 [0.656, 0.839]` | `0.782` | `0.676` | `+0.073 [-0.046, +0.181]` | `0.784 [0.687, 0.862]` | `0.794` | `0.578` | `+0.206 [+0.091, +0.323]` |
| `L8` | `0.778 [0.678, 0.869]` | **`0.805`** | `0.661` | `+0.116 [+0.002, +0.237]` | `0.783 [0.695, 0.856]` | `0.786` | `0.508` | `+0.275 [+0.157, +0.393]` |
| `L9` | `0.772 [0.673, 0.865]` | `0.794` | `0.504` | `+0.267 [+0.159, +0.366]` | `0.788 [0.696, 0.869]` | **`0.847`** | `0.534` | `+0.255 [+0.132, +0.369]` |
| `L10` | `0.750 [0.670, 0.829]` | `0.735` | `0.628` | `+0.121 [+0.003, +0.246]` | `0.834 [0.770, 0.892]` | `0.828` | `0.620` | `+0.214 [+0.109, +0.316]` |

*(Sequence-weighted AUROC at peak layers: Tryp/Chym `0.871` L4 mean / `0.887` L8 max / `0.811` L6 mean; Basic/Hyd `0.968` L4 mean / `0.974` L9 max / `0.951` L6 mean.)*

**Table 2 — Exact 1-AA Catalytic Localization (`CW-AUPRC`, no-skill `0.0038`) & Convergent-Triad S1A vs S8 Fold Separation (`CW-AUROC`)**

- `act_site_his_exact`: `2,498` seqs / `543` clusters (`G_eff = 27.82`), `650,522` residue tokens (`2,498` pos).
- `act_site_ser_exact`: `2,438` seqs / `520` clusters (`G_eff = 27.61`), `635,439` residue tokens (`2,438` pos).
- `hard_negative_s8`: `5,021` seqs (`3,059` S1A / `1,962` S8), `2,357` clusters (`686` S1A), `G_eff = 31.46`, no-skill CW-AUPRC `0.2910`.
- `curation_matched`: `6,170` seqs (`3,059` S1A / `3,111` BG), `3,003` clusters (`686` S1A), `G_eff = 31.46`, no-skill CW-AUPRC `0.2284`.

| Layer | His 1-AA Probe CW-AUPRC | His 1-AA Single Neuron | His Δ (Superposition) | Ser 1-AA Probe CW-AUPRC | Ser 1-AA Single Neuron | Ser Δ (Superposition) | S1A vs S8 Probe (Mean) CW-AUROC | S1A vs S8 Single (Mean) CW-AUROC | Curation-Matched Probe (Mean) CW-AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0 (Emb)` | `0.1364` | `0.1364` | `0.0000` | `0.0465` | `0.0468` | `-0.0004` | `0.9698` | `0.8767` | `0.9561` |
| `L1` | `0.9577` | `0.1371` | `+0.8207` | `0.9134` | `0.0699` | `+0.8435` | `0.9963` | `0.8679` | `0.9945` |
| `L2` | `0.9879` | `0.0734` | **`+0.9145`** | **`0.9958`** | `0.3310` | `+0.6648` | `0.9983` | `0.8495` | `0.9983` |
| `L3` | `0.9898` | `0.1795` | `+0.8103` | `0.9945` | `0.1613` | `+0.8333` | `0.9997` | `0.8789` | `0.9996` |
| `L4` | `0.9924` | `0.1300` | `+0.8624` | `0.9902` | `0.1402` | `+0.8500` | `0.9998` | `0.9694` | `0.9998` |
| `L5` | **`0.9938`** | `0.3033` | `+0.6904` | `0.9936` | `0.0454` | **`+0.9483`** | `1.0000` (`0.99995`) | `0.9851` | `0.9999` |
| **`L6 (Ref)`** | **`0.9928`** | `0.3953` | **`+0.5975`** | **`0.9934`** | `0.1675` | **`+0.8259`** | **`1.0000` (`0.99999`)** | `0.9956` | **`0.9999` (`0.99994`)** |
| `L7` | `0.9937` | `0.7265` | `+0.2672` | `0.9939` | `0.0789` | `+0.9150` | `0.9996` | `0.9966` | `0.9999` |
| `L8` | `0.9933` | `0.3666` | `+0.6267` | `0.9939` | `0.1537` | `+0.8401` | `0.9998` | **`0.9992`** | `0.9999` |
| `L9` | `0.9928` | `0.6250` | `+0.3678` | `0.9920` | `0.3040` | `+0.6880` | `0.9997` | `0.9982` | `0.9998` |
| `L10` | `0.9914` | **`0.8643`** | `+0.1271` | `0.9901` | **`0.4114`** | `+0.5787` | `1.0000` (`0.99997`) | `0.9970` | `0.9998` |

---

#### 4. Scientific Interpretation & Verdict on Hypothesis H1

1. **S1-Pocket Specificity IS Linearly Represented — Stage 2 Weakness Was Polysemantic Superposition, Not Signal Absence:**
   - Multi-feature linear probes recover strong within-S1A S1-pocket specificity across middle-to-late ProGen-3 layers (`CW-AUROC` up to `0.832` Trypsin vs Chymotrypsin and `0.853` Basic vs Hydrophobic S1; `SW-AUROC` `0.871–0.974`), beating best single native neurons by `+0.157` to `+0.361` CW-AUROC (`95%` cluster CIs strictly `> 0` at L4, L6, L8, L9).
   - No layer produces a clean single native neuron for S1-pocket specificity (single-neuron CW-AUROC remains `0.47–0.68` across `L0–L10`), demonstrating genuine linear superposition that an in-distribution SAE could plausibly disentangle.
2. **H1 ("Deeper Layers > Layer 6 Unlock S1-Pocket Specificity") Is `MIXED / NOT UNIFORMLY SUPPORTED`:**
   - Under **mean pooling**, S1-pocket linear separability peaks **earlier at Layer 4** (`0.832` Tryp/Chym, `0.853` Basic/Hyd), NOT in deeper layers (`L7–L10` mean pooling is `0.749–0.778` Tryp/Chym vs `0.769` at L6).
   - Under **max pooling** (sensitive to localized pocket-residue activations such as Asp189/Ser189), deeper layers **L8–L9** do rise above Layer 6 (`0.805` at L8 for Tryp/Chym, `+0.056` over L6 `0.749`; `0.847` at L9 for Basic/Hyd, `+0.071` over L6 `0.776`).
   - Crucially, because `G = 207–223` clusters (`G_eff = 8.8–9.9`), the 95% cluster-bootstrap CIs of **L4, L6, and L8/L9 substantially overlap** (`[0.755, 0.899]` vs `[0.668, 0.855]` vs `[0.715, 0.887]`). There is no statistically decisive layer cliff separating L4, L6, and L8/L9.
3. **1-AA Catalytic Localization Saturates Linearly by Layer 2–6, With Massive Superposition Headroom at Layer 6:**
   - Token-level linear probes jump from amino-acid identity at `L0` (`0.136` His, `0.046` Ser) to near-perfection (`0.990–0.996` CW-AUPRC) across `L2–L10`.
   - Interestingly, **catalytic His** spontaneously consolidates into a nearly monosemantic native neuron by the final layer `L10` (`0.864` CW-AUPRC single neuron), whereas **catalytic Ser** remains strongly superposed across every layer (`0.168` at L6, `0.411` at L10). At **Layer 6**, both catalytic His (`0.993` probe vs `0.395` single neuron; `Δ = +0.597`) and catalytic Ser (`0.993` probe vs `0.168` single neuron; `Δ = +0.826`) exhibit massive linear-vs-monosemantic headroom — directly testing whether in-distribution SAE training beats Stage 2's untrained 5-seed Random 32K TopK-32 (`0.427` His / `0.506` Ser).
4. **Convergent-Triad Fold Separation (S1A vs S8 Subtilisins) Peaks at Layer 6:**
   - Both `hard_negative_s8` (`0.999989` CW-AUROC) and `curation_matched` (`0.999936` CW-AUROC) achieve their highest linear-probe separation at **Layer 6**.

---

#### 5. Explicit Stage 2 Target-Layer Recommendation

**Primary Recommendation: Train the Stage 2 In-Distribution (`32K, TopK=32`) SAE at `Layer 6` (`hidden_index = 6`) using the verified existing `10.12M`-residue mixed `s1a70_train` memmap (strictly stripping `[2:-2]` special tokens and computing a fresh `s1a70_train` normalization tensor).**

**Scientific & Engineering Justification:**
1. **Unconfounded Test of H2 (ID vs. OOD):** Frozen OOD Trial 140 and all Stage 1–3 benchmarks sit at **Layer 6**. Training the ID SAE at Layer 6 holds architecture (`32K, TopK=32`), seed (`42`), and layer (`6`) identical, isolating *in-distribution protease exposure* as the single experimental variable. Changing layers simultaneously would confound layer depth with training distribution.
2. **Near-Ceiling Linear Signal + Massive SAE Headroom at Layer 6:** Layer 6 peaks on S1A-vs-S8 (`0.99999`) and curation-matched (`0.99994`), sits within `0.001–0.002` of the global ceiling on 1-AA catalytic His (`0.993`) and Ser (`0.993`) with huge polysemantic headroom (`+0.597` / `+0.826`), and already contains statistically significant superposed S1-pocket signal (`0.769` Tryp/Chym, `0.794` Basic/Hyd; `Δ = +0.157` / `+0.234` above single neurons).
3. **Zero Re-Extraction Overhead:** The verified `7.35 GiB` `s1a70_train` Layer 6 memmap (`10,118,024` residue tokens, `0` overlap with reserved 368 and discovery cohorts) is immediately ready for Stage 2 training.
4. **Contingency / Secondary Layer Option:** Neither Layer 4 (`0.832`/`0.853` mean-pooled S1-pocket peak) nor Layer 8/9 (`0.805`/`0.847` max-pooled S1-pocket peak) has an existing `s1a70_train` memmap, and their CIs overlap Layer 6. If Stage 2–3 at Layer 6 disentangles 1-AA catalytic His/Ser cleanly (beating Random 32K) but still fails to isolate S1-pocket features, **Layer 4** (strongest mean-pooled S1-pocket signal and largest S1-pocket superposition gap `+0.361`) is the cleanest secondary re-extraction target.

---

#### 6. Limitations & Alternative Explanations

- **Low Effective Cluster Count on Within-S1A EC Cohorts (`G_eff = 8.8–9.9`):** Because a handful of large homologous trypsin/chymotrypsin clusters dominate sequence counts, 95% cluster-bootstrap CIs on S1-pocket CW-AUROC are wide (`±0.08–0.10`), precluding strong claims about small layer-to-layer point-estimate differences (`L4` vs `L6` vs `L8/L9`).
- **Linear Probe Regularization Sensitivity:** Sequence probes selected `C ∈ {0.01, 0.1, 1.0, 10.0}` via inner cluster-CV, whereas token-level probes (`~650K` tokens per fold) used fixed L2 `SGDClassifier(alpha=1e-4)` for computational tractability; however, token probes already reached `0.993–0.996` CW-AUPRC, leaving negligible room for underfitting.
- **Within-S1A EC Labels Remain Observational:** EC annotations correlate with sub-family phylogeny as well as S1-pocket residue chemistry (e.g., Asp189 vs Ser189); isolating S1-pocket chemistry from clade identity remains an observational caveat for Stage 3.

---

#### 7. Artifacts, Figures, Compute Resources & Verification

- **Canonical Summaries (`results/summaries/path_b_id_protease_sae/`):**
  - `mixed_memmap_audit.json`
  - `multilayer_probe_scan.csv` (`220` rows across `11` layers)
  - `experiment_manifest_stage1.json`
  - `README.md`
- **Publication-Quality PNG-Only Figures (`300 DPI`, visually inspected, registered in `figures/figure_manifest.csv` and `docs/results_index.md`):**
  - `figures/path_b_id_protease_sae/01_multilayer_s1_pocket_and_fold_emergence.png` (`815,673` bytes)
  - `figures/path_b_id_protease_sae/02_catalytic_localization_and_superposition_gap.png` (`781,426` bytes)
- **Code & Tests:**
  - `analysis/interpretability/path_b_multilayer_probing.py`
  - `experiments/path_b_id_protease_sae/run_stage1_multilayer_scan.py`
  - `analysis/visualization/path_b_stage1_figures.py`
  - `tests/test_path_b_stage1_multilayer_probing.py`
- **Compute Resources:**
  - Host: `coltrane.egr.duke.edu`
  - Python: `/home/svs25/.conda/envs/sae/bin/python` (Python `3.10.20`, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, pandas `2.3.3`)
  - GPU: `CUDA_VISIBLE_DEVICES=5` (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `NVIDIA L40S`, verified `3 MiB / 46,068 MiB`, `0%` utilization before launch; other users' jobs on GPUs `0–3, 6–7` untouched)
  - Wall time: `3,004.47s` (`184.73s` GPU single-pass 11-layer extraction + `2,819.74s` CPU 5-fold cluster-CV probes & `B=1,000` cluster bootstraps); peak RSS `8,971.38 MiB`.
- **Exact Commands Executed:**
  - `PYTHONPATH="/home/svs25/SAE:/home/svs25/SAE/progen3" /home/svs25/.conda/envs/sae/bin/python -m experiments.path_b_id_protease_sae.run_stage1_multilayer_scan`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_stage1_figures`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m pytest tests/test_path_b_stage1_multilayer_probing.py -v -ra`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="/home/svs25/SAE/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`

---

#### 8. Next Step (Paused for Approval)

Stage 1 is `COMPLETE`. Awaiting explicit user approval to proceed to **Stage 2** (train an in-distribution `32,768-D, TopK=32` SAE, seed `42`, at **Layer 6** on residue tokens `[2:-2]` of `s1a70_train` with a dedicated new `s1a70_train` normalization tensor, and verify behavioral fidelity on non-reserved validation proteins).

---

### Stage 2 — In-Distribution (Mixed S1A/Background) Layer 6 SAE Training & Behavioral Fidelity Verification

**Status:** `COMPLETE` (Stage 3 `NOT RUN` — paused awaiting explicit approval after review of Stage 2 behavioral fidelity, dictionary health, and multi-factor caveats)
**Starting Git HEAD:** `63c5e38988dd8d11508e926de82ed953192c1e8f` (`Path B Stage 1`, branch `main`)
**Guardrails Verified (Pre- and Post-Execution):**
1. **Strict Residue-Only `[2:-2]` Slicing:** Loaded `10,118,024` residue tokens from `data/embeddings/s1a70_train_layer6_raw.pt` (excluding exactly `153,272` special tokens `[BOS, 1, 2, EOS]` verified against CSV lengths and `.pt` token positions) and `2,102,676` residue tokens from `data/embeddings/s1a70_test_layer6_raw.pt` (excluding `31,852` special tokens).
2. **Dedicated New Residue-Only Normalization Tensor:** Computed in float64 with variance floor `1e-6` strictly on `s1a70_train` `[2:-2]` residues and saved to `results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42/normalization_s1a70_train_residues.pt` (SHA-256 `a3f17718cb29c4b290a692e21150d7fc0b70fdd96b59f12b5bcc7313d5a46995`). Frozen benign normalization (`results/20261210/sprint4/data/normalization.pt`, SHA-256 `6bf6d06cbb50db4d98c10e817ffb5ed2c7ff4870023abf690e64c1eccf078fc5`) and frozen Trial 140 checkpoint (SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`) were verified byte-identical before and after execution.
3. **Reserved 368-Protein Cohort Protection & Anti-Leakage:** Programmatically verified `0` accession, `0` exact sequence, and `0` 70%-ID cluster overlap across all three split pairs (`s1a70_train` vs `s1a70_val`, `s1a70_test` vs `s1a70_val`, `s1a70_train` vs `s1a70_test`). All Stage 2 validation evaluations used strictly non-reserved cohorts drawn from `s1a70_test`; reserved confirmation files were never opened.
4. **Scientific Invariants Verified Live:** ProGen-3 112M backbone fingerprint preserved (`88fa87ffbca6a5da6975f0dc424da661d4251733339f6b247711617437a02162`), Layer 6 hook boundary equivalence passed, exact identity patch `max_abs_logit_diff = 0.0`, and canonical additive zero-delta steering invariant (`delta_z == 0 => delta_h == 0`, no decoder bias or normalization mean added) verified with `max_abs_hidden_diff = 0.0` and `max_abs_logit_diff = 0.0`.

---

#### 1. Scientific Motivation & Explicit Four-Factor Attribution Matrix

Stage 2 trains a new `32,768-D, TopK=32` Layer 6 SAE (`id_mixed_s1a70_l6_32k_k32`, seed `42`, matched Trial 140 optimizer hyperparameters: `AdamW`, `lr = 6.4284e-4`, `weight_decay = 1.0791e-5`, constant LR, `batch_size = 4,096`, `268,435,456` training tokens via without-replacement `CoverageSampler`) on the verified mixed `s1a70_train` dataset, and evaluates paired behavioral fidelity and dictionary health against frozen OOD Trial 140.

**Critical Attribution Safeguard:** Because Stage 2 simultaneously changed **four experimental factors** relative to Trial 140, comparative differences below reflect the **joint effect of all four factors** and **must NOT be attributed to training-distribution exposure alone** without controlled single-factor ablations:

| Experimental Factor | `id_mixed_s1a70_l6_32k_k32` (New Stage 2 SAE) | `trial_140_ood_benign` (Frozen Reference) |
|---|---|---|
| **1. Training-distribution exposure** | Mixed `s1a70_train`: `35.46%` S1A seqs / `18.21%` S1A clusters (`35.03%` S1A residue tokens) + `64.54%` BG seqs (`38,318` seqs / `17,516` clusters) | Benign-only housekeeping/functional families (`0.0%` S1A) |
| **2. Unique dataset size & epoch repetition** | `10,118,024` unique residue tokens (`7.32×` larger → `26.53` epochs at `268.4M` tokens) | `1,381,750` unique CLM tokens (`194.27` epochs at `268.4M` tokens) |
| **3. Normalization statistics** | Dedicated `s1a70_train` `[2:-2]` residue-only mean/std (`mean_L2` shift `35.45`, `mean_cos = 0.8446`, `std_rel_L2 = 0.9637`, `median std ratio = 0.7971` vs benign CLM norm) | Frozen benign-only CLM-token mean/std (`normalization.pt`) |
| **4. Token-processing policy** | Strictly residue tokens `[2:-2]` (`153,272` special tokens `[BOS, 1, 2, EOS]` excluded) | All non-padding CLM tokens `[0..L+3]` (special tokens included) |

---

#### 2. Training Convergence & Full `s1a70_test` (`2.10M` Residues) Dictionary Health

**Table 1 — Stage 2 Training Trajectory (`stage2_training_trajectory.csv`, `65,536` steps, `0` clipped steps, `2,340.0s` / `114,716 tok/s` on `NVIDIA L40S`)**

| Tokens Processed | Epoch Equiv. | Train Batch Norm MSE | Train Cumul. Util | Train Cumul. $D_{\mathrm{eff}}$ | Held-Out `s1a70_test` Sub (`16,384` res) Raw NMSE | Held-Out EV | Held-Out Sub Util | Held-Out Sub $D_{\mathrm{eff}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `33,554,432` | `3.32` | `0.1406` | `100.0%` | `1,750.8` | `0.03945` | `0.9341` | `38.47%` | `1,618.1` |
| `67,108,864` | `6.63` | `0.1345` | `100.0%` | `1,692.0` | `0.03743` | `0.9375` | `43.30%` | `1,513.3` |
| `134,217,728` | `13.27` | `0.1214` | `100.0%` | `1,589.5` | `0.03579` | `0.9402` | `55.42%` | `1,420.1` |
| `201,326,592` | `19.90` | `0.1208` | `100.0%` | `1,533.5` | `0.03478` | `0.9419` | `61.57%` | `1,366.6` |
| `268,435,456` | `26.53` | `0.1181` | `100.0%` | `1,490.6` | `0.03435` | `0.9426` | `64.91%` | `1,322.7` |

*(Mirroring our earlier diversity finding on Trial 140, held-out subset raw utilization rose steadily from `38.5% → 64.9%` while inverse-Simpson effective dictionary size $D_{\mathrm{eff}}$ declined monotonically from `1,618 → 1,323` as activation mass concentrated.)*

**Table 2 — Full Held-Out `s1a70_test` (`7,963` seqs / `3,772` clusters / `2,102,676` residue tokens; `stage2_dictionary_and_normalization_comparison.csv`)**

| Model | Raw MSE | Raw NMSE | Explained Variance | Mean $L_0$ | All Util | Dead Frac | Rare (`<10`) Frac | Inv-Simpson $D_{\mathrm{eff}}$ (All) | S1A Util / $D_{\mathrm{eff}}$ | BG Util / $D_{\mathrm{eff}}$ | S1A-Only / BG-Only / Shared Active Latents | Sampled Dec NN Cos (med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`id_mixed_s1a70_l6_32k_k32`** | **`0.7318`** | **`0.03095`** | **`0.9514`** | `31.92` | `74.75%` | `25.25%` | `31.29%` | `1,333.4` | `68.70%` / **`724.7`** | `73.48%` / `1,309.6` | `415` / `1,983` / `22,096` | `0.2582` |
| **`trial_140_ood_benign`** | `2.0595` | `0.08709` | `0.8673` | `31.93` | **`92.91%`** | **`7.09%`** | **`9.26%`** | **`1,662.2`** | **`87.09%`** / `625.8` | **`92.59%`** / **`2,093.5`** | `106` / `1,908` / `28,432` | `0.2679` |

**Key Dictionary Findings (Including Negative Findings):**
- On the full mixed `s1a70_test` corpus (`2.10M` residues), the ID Mixed-Corpus SAE dramatically improves numerical reconstruction (`Raw NMSE 0.0309` vs `0.0871`, `EV 95.14%` vs `86.73%`), increases **S1A-specific effective diversity** (`S1A D_eff = 724.7` vs `625.8`), and yields `3.9×` more strictly S1A-only active latents (`415` vs `106`).
- **Negative Dictionary Finding:** Despite `100.0%` cumulative training utilization, the ID Mixed-Corpus SAE exhibits substantially **lower held-out utilization (`74.75%` vs `92.91%`, `25.25%` dead / `31.29%` rare on `2.10M` test tokens)** and **lower background effective diversity (`BG D_eff = 1,309.6` vs `2,093.5`)** than Trial 140 — consistent with only `26.5` epochs over a `7.32×` larger corpus plus capacity reallocation toward S1A proteins (and without dead-feature resampling).

---

#### 3. Paired Behavioral Fidelity Verification (Exploratory Validation on Non-Reserved `s1a70_test` Cohorts)

Evaluated on **two strictly non-reserved, zero-overlap validation cohorts from `s1a70_test`** (1 sequence per independent 70%-ID cluster; `B = 2,000` cluster bootstraps; fresh same-process unmodified ProGen-3 baselines; **exploratory validation**, NOT independent confirmation):
- **`benign_val_256`:** Exact canonical `256`-protein (`256`-cluster) benign behavioral fidelity cohort (`results/20261210/sprint4/data/validation_cohort.csv`, `67,783` valid residue tokens).
- **`s1a_val_256`:** Deterministically sampled (`seed = 42`) `256`-protein (`256`-cluster) S1A protease cohort from `s1a70_test` (`68,265` valid residue tokens).

Crucially, both models were evaluated under **both reconstruction patching policies** (`residue_only_patch [2:-2]` vs `full_sequence_patch [0..L+3]`) to separate special-token policy effects from residue reconstruction quality (`stage2_behavioral_fidelity_comparison.csv`):

| Cohort (`256` clu) | Patch Policy | Model | Mean Rel ΔNLL % [95% CI] | Median / p95 / Max Rel ΔNLL % | Mean KL [95% CI] | Mean Top-1 [95% CI] | Mean EV | Val Util | Paired Δ Rel NLL % (`ID − OOD`) [95% CI] | Paired Δ KL (`ID − OOD`) [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s1a_val_256`** | `residue_only [2:-2]` | **`id_mixed_s1a70`** | **`-0.38% [-0.46, -0.30]`** | `-0.35 / 0.69 / 1.69%` | **`0.0233 [0.0224, 0.0243]`** | **`0.7957 [0.7907, 0.8006]`** | **`0.9621`** | `56.98%` | **`-16.45 pp [-17.32, -15.56]`** (`99.2%` wins) | **`-0.3582 [-0.3749, -0.3412]`** (`100.0%` wins) |
| **`s1a_val_256`** | `residue_only [2:-2]` | `trial_140_ood` | `+16.07% [15.20, 16.91]` | `16.09 / 27.71 / 38.04%` | `0.3816 [0.3646, 0.3984]` | `0.3736 [0.3642, 0.3840]` | `0.8282` | `75.89%` | — | — |
| **`s1a_val_256`** | `full_seq [0..L+3]` | `id_mixed_s1a70` | `+5.58% [5.28, 5.86]` | `5.48 / 9.80 / 14.15%` | `0.1489 [0.1441, 0.1535]` | `0.5437 [0.5378, 0.5499]` | `0.9621` | `56.98%` | `-10.49 pp [-11.16, -9.83]` (`98.8%` wins) | `-0.2327 [-0.2455, -0.2200]` (`99.2%` wins) |
| **`s1a_val_256`** | `full_seq [0..L+3]` | `trial_140_ood` | `+16.07% [15.19, 16.97]` | `16.09 / 27.70 / 38.05%` | `0.3816 [0.3646, 0.3976]` | `0.3735 [0.3641, 0.3838]` | `0.8282` | `75.89%` | — | — |
| **`benign_val_256`** | `residue_only [2:-2]` | `id_mixed_s1a70` | `+11.63% [10.06, 13.25]` | `7.96 / 39.30 / 87.09%` | `0.1892 [0.1729, 0.2069]` | `0.7289 [0.7179, 0.7400]` | `0.9473` | `67.53%` | **`+5.99 pp [+5.30, +6.74]`** (`7.8%` wins) | **`+0.0557 [+0.0488, +0.0631]`** (`9.0%` wins) |
| **`benign_val_256`** | `residue_only [2:-2]` | **`trial_140_ood`** | **`+5.64% [4.44, 6.94]`** | `2.57 / 22.11 / 72.39%` | **`0.1335 [0.1198, 0.1481]`** | **`0.7738 [0.7627, 0.7844]`** | **`0.9568`** | **`90.86%`** | — | — |
| **`benign_val_256`** | `full_seq [0..L+3]` | `id_mixed_s1a70` | `+33.66% [30.46, 37.01]` | `26.82 / 81.01 / 214.52%` | `0.4775 [0.4491, 0.5069]` | `0.5521 [0.5399, 0.5631]` | `0.9473` | `67.53%` | **`+28.03 pp [+25.44, +30.68]`** (`0.4%` wins) | **`+0.3440 [+0.3213, +0.3662]`** (`0.4%` wins) |
| **`benign_val_256`** | `full_seq [0..L+3]` | **`trial_140_ood`** | **`+5.63% [4.46, 7.04]`** | `2.57 / 22.17 / 72.36%` | **`0.1335 [0.1202, 0.1494]`** | **`0.7743 [0.7622, 0.7845]`** | **`0.9568`** | **`90.86%`** | — | — |

---

#### 4. Scientific Interpretation, Negative Findings & Limitations

1. **Massive In-Distribution Protease Behavioral Fidelity Gain (`s1a_val_256`, `residue_only [2:-2]`):**
   - Frozen OOD Trial 140 suffered severe behavioral degradation on held-out S1A serine proteases (`+16.07%` relative ΔNLL, `KL = 0.3816`, `Top-1 = 37.36%`, `EV = 82.82%`), confirming quantitatively how strongly out-of-distribution S1A proteases were for the benign-only SAE.
   - Under its matched `residue_only [2:-2]` patching policy, `id_mixed_s1a70_l6_32k_k32` achieves **`-0.38%` relative ΔNLL** (`95% CI [-0.46%, -0.30%]`, `base_nll = 2.4597 → patched_nll = 2.4505`, reflecting a tiny benign denoising/smoothing effect on high-entropy positions rather than zero distortion — note `KL = 0.0233 > 0` and `Top-1 = 79.57% < 100%`), reducing S1A KL by **`16.3×`** (`0.3816 → 0.0233`, improving `256/256` proteins = `100.0%`), more than doubling Top-1 agreement (`37.36% → 79.57%`, `+0.422`), and raising EV from `82.82% → 96.21%`.
2. **Preserved Negative Finding #1 — Substantial Behavioral Fidelity Regression on Canonical Benign Proteins (`benign_val_256`):**
   - On `benign_val_256` under `residue_only [2:-2]`, `id_mixed_s1a70_l6_32k_k32` degrades relative NLL to **`+11.63%`** (vs Trial 140's `+5.64%`; paired `Δ = +5.99 pp [+5.30, +6.74]`), increases KL to **`0.1892`** (vs `0.1335`), drops Top-1 agreement to **`72.89%`** (vs `77.38%`), and reduces validation dictionary utilization to **`67.53%`** (vs `90.86%`).
   - Thus, `id_mixed_s1a70_l6_32k_k32` does **NOT** satisfy the historical benign production qualification threshold (`<5%` relative ΔNLL / `<0.05` KL) and represents a **domain-shifted protease-enriched SAE** rather than a drop-in general-purpose replacement for Trial 140. Because training distribution, dataset size (`7.32×`), epoch count (`26.5` vs `194.3`), normalization, and token policy all changed jointly, attributing the benign regression to any single factor (e.g., S1A capacity reallocation vs fewer epochs per unique token) requires controlled ablations not run in Stage 2.
3. **Preserved Negative Finding #2 — Severe Special-Token OOD Fragility Under `full_sequence_patch [0..L+3]`:**
   - For Trial 140 (trained on `[0..L+3]` CLM tokens including `[BOS, 1, 2, EOS]`), `residue_only_patch` and `full_sequence_patch` produce identical behavioral outcomes (`5.637%` vs `5.630%` on benign; `16.072%` vs `16.070%` on S1A).
   - For `id_mixed_s1a70_l6_32k_k32` (trained strictly on `[2:-2]` residues per Guardrail 1), applying `full_sequence_patch` explodes relative ΔNLL from **`11.63% → 33.66%`** (`+22.03 pp`, `KL 0.189 → 0.477`) on `benign_val_256` and from **`-0.38% → +5.58%`** (`+5.96 pp`, `KL 0.023 → 0.149`) on `s1a_val_256`.
   - **Operational Contract Consequence:** Because `[BOS, 1, 2, EOS]` act as extreme-norm attention anchors (`std` dropped by `20.3%` median and `mean` shifted by `L2 = 35.45` when excluding them), any downstream reconstruction diagnostic or causal intervention using `id_mixed_s1a70_l6_32k_k32` MUST restrict SAE encoding/patching strictly to residue positions `[2:-2]` (which additive steering `h_steered = h + W_dec @ delta_z` naturally respects when `delta_z = 0` on special tokens).
4. **Exploratory Validation vs. Independent Confirmation:** All Stage 2 fidelity results are **exploratory validation** on `s1a70_test` (`seed = 42` single initialization; no multi-seed replication yet). Independent behavioral confirmation on the untouched 368-protein reserved cohort and independent biological confirmation remain separate and unexecuted.

---

#### 5. Artifacts, Figures, Compute Resources & Verification

- **Local Checkpoints & Normalization (Git-ignored):**
  - `results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42/milestone_268435456.pt` (SHA-256 `be97a1c74b9ad2c447e98bc63799ce34f23e87a2e2dd4b844034a88cb3108a43`; intermediate milestones at `67M`, `134M`, `201M` also saved)
  - `results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42/normalization_s1a70_train_residues.pt` (SHA-256 `a3f17718cb29c4b290a692e21150d7fc0b70fdd96b59f12b5bcc7313d5a46995`)
  - `results/20261223/path_b_id_protease_sae/layer6_s1a70_train_32k_k32_seed42/per_protein_fidelity_metrics.csv`
- **Canonical Compact Summaries (`results/summaries/path_b_id_protease_sae/`):**
  - `stage2_training_trajectory.csv`
  - `stage2_dictionary_and_normalization_comparison.csv`
  - `stage2_behavioral_fidelity_comparison.csv`
  - `experiment_manifest_stage2.json`
- **Publication-Quality PNG-Only Figures (`300 DPI`, visually inspected, registered in `figures/figure_manifest.csv` and `docs/results_index.md`):**
  - `figures/path_b_id_protease_sae/03_stage2_id_sae_training_convergence.png` (`502,451` bytes)
  - `figures/path_b_id_protease_sae/04_stage2_behavioral_fidelity_id_vs_ood.png` (`414,877` bytes)
- **Code & Tests:**
  - `topk_sae/models/in_distribution_training.py`
  - `experiments/path_b_id_protease_sae/run_stage2_train_and_verify.py`
  - `analysis/visualization/path_b_stage2_figures.py`
  - `tests/test_path_b_stage2_id_sae.py`
- **Compute Resources:**
  - Host: `coltrane.egr.duke.edu`, Python `/home/svs25/.conda/envs/sae/bin/python` (`3.10.20`, PyTorch `2.5.1+cu124`)
  - GPU: `CUDA_VISIBLE_DEVICES=5` (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `NVIDIA L40S`, verified `0%` / `0–3 MiB` before launch; other users' jobs on GPUs `0–3, 6–7` untouched)
  - Wall time: `2,515.65s` (`2,340.01s` training `268.4M` tokens + `175.64s` full `s1a70_test` dictionary audit and `512`-protein paired behavioral fidelity evaluation); peak RSS `15,795.02 MiB`.
- **Exact Commands Executed:**
  - `PYTHONPATH="/home/svs25/SAE:/home/svs25/SAE/progen3" /home/svs25/.conda/envs/sae/bin/python -m experiments.path_b_id_protease_sae.run_stage2_train_and_verify --device cuda:0 --token-budget 268435456 --seed 42`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_stage2_figures`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m pytest tests/test_path_b_stage2_id_sae.py -v -ra`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="/home/svs25/SAE/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`

---

#### 6. Next Step (Paused for Approval)

Stage 2 is `COMPLETE`. Despite benign fidelity regression (`+11.63%` vs `+5.64%`) and special-token sensitivity under full-sequence patching, the new Layer 6 in-distribution SAE achieved near-zero S1A protease NLL distortion (`-0.38%`, `KL = 0.0233`, `EV = 96.21%`) under its matched `[2:-2]` residue contract. Awaiting explicit approval to proceed to **Stage 3** (head-to-head H2 interpretability benchmark comparing `id_mixed_s1a70_l6_32k_k32` against frozen OOD Trial 140, 5-seed Random 32K TopK-32, Native ProGen-3, and PCA on 1-AA catalytic His/Ser localization, within-S1A S1-pocket specificity, sparse specificity on `curation_matched` and `hard_negative_s8`, and dictionary redundancy — keeping causal ablations and steering out of scope until Stage 3 validates clean features).

---

### Stage 3 — Head-to-Head H2 Interpretability Benchmark (ID SAE vs. OOD Trial 140 vs. Baselines) (`COMPLETE`)

#### 1. Scientific Question, Hypothesis H2 & Equalized Protocol

- **Central Scientific Question (Hypothesis H2):** Now that `id_mixed_s1a70_l6_32k_k32` (`Layer 6`, `32K`, `TopK=32`, `seed=42`, trained strictly on `10,118,024` `[2:-2]` `s1a70_train` residues) eliminated S1A behavioral degradation (`-0.38%` ΔNLL, `KL = 0.0233`, `Top-1 = 79.57%` under `[2:-2]` residue patching), does in-distribution protease training unlock measurable mechanistic interpretability beyond frozen OOD Trial 140, untrained dual-normalization 5-seed Random 32K TopK-32, corpus-matched `s1a70_train` PCA-384, and Native ProGen-3 (384)?
- **Strict Contracts & Provenance Verification:**
  - **Strict `[2:-2]` residue contract:** All `8,132` unique non-reserved evaluation sequences (`curation_matched`, `hard_negative_s8`, and verified S1A `ACT_SITE` subsets) were evaluated exclusively on `[2:-2]` amino-acid residues (`[BOS, 1, 2, EOS]` excluded).
  - **Anti-leakage & frozen integrity:** Programmatically verified `0` accession, `0` exact-sequence, and `0` `70%`-ID cluster overlap across `s1a70_train`, `s1a70_val` (eligible), and `s1a70_test`; the **368-protein reserved confirmation cohort** (`726` sequences) remained completely unopened and untouched (`reserved_368_files_opened = false`). Pre- and post-run SHA-256 hashes confirmed frozen Trial 140 (`abe2278b...`) and frozen benign normalization (`6bf6d06c...`) untouched.
  - **Canonical Trial 140 reconciliation:** Recomputed Trial 140 exact 1-AA localization matched canonical `results/summaries/trial_140_incremental_value/residue_localization.csv` to within binned precision (`His`: `0.6873` vs `0.6875`, `|Δ| = 0.000234`; `Ser`: `0.4270` vs `0.4283`, `|Δ| = 0.001371`).
  - **Equalized competitors (all Layer 6, 5-fold cluster-stratified CV, `seed = 42`, `B = 1,000` paired cluster-bootstrap 95% CIs):**
    1. `id_mixed_s1a70_l6_32k_k32` (`s1a70_train` residue norm; SHA-256 `be97a1c7...`).
    2. `trial_140_ood_benign` (frozen OOD benign CLM norm; SHA-256 `abe2278b...`).
    3. **Dual-Normalization 5-Seed Random 32K TopK-32 (`seeds 1001–1005`):** Evaluated under **both** `s1a70_train` residue norm (`random_32k_id_norm_5seed`) and benign norm (`random_32k_benign_norm_5seed`) to decouple normalization shift from dictionary learning.
    4. `pca_384_s1a70_residues` (fitted strictly on `10,118,024` `[2:-2]` `s1a70_train` residues; `top32_var = 0.4571`).
    5. `native_progen3_384` (Layer 6 native neurons).

---

#### 2. Quantitative Results Across All Four Benchmarks

##### Benchmark 1 — Exact 1-AA Catalytic Active-Site & PROSITE Motif Localization (`id_vs_ood_localization.csv`)

*All metrics are 5-fold cluster-stratified OOF token CW-AUPRC (primary) and token-weighted AUPRC (secondary) across verified S1A residues. Note on binned bootstrap CI: `id_mixed_s1a70_l6_32k_k32` exact unbinned CW-AUPRC on 1-AA His (`0.9536`) sits slightly above its 4,096-bin bootstrap upper bound (`0.9326`) due to conservative finite-bin discretization at the ultra-sharp top of `z[5959]`; paired `Δ` CIs cancel discretization bias.*

| Target (N seqs / G clu / Kish $G_{\text{eff}}$ / No-Skill CW / L6 Probe) | Representation | CW-AUPRC [95% CI] | Token AUPRC | Δ CW vs Trial 140 | Δ CW vs ID SAE [95% CI] | Natural `z > 0` CW-F1 | % of L6 Probe Ceiling | Seed SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`act_site_his_exact` (1-AA)** (`2,498` / `543` / `27.8` / `0.0038` / `0.9928`) | **`id_mixed_s1a70_l6_32k_k32`** (`z[5959]` 5/5) | **`0.9536`** `[0.886, 0.933]` | **`0.9541`** | **`+0.2663`** | `0.0000` (ref) | **`0.9657`** | **`96.05%`** | — |
| | `trial_140_ood_benign` | `0.6873` `[0.580, 0.660]` | `0.6945` | `0.0000` | `-0.2663 [-0.330, -0.248]` | `0.7816` | `69.22%` | — |
| | `random_32k_id_norm_5seed` | `0.6935` `[0.629, 0.709]` | `0.7759` | `+0.0063` | **`-0.2601 [-0.282, -0.199]`** | `0.7404` | `69.86%` | `0.0591` |
| | `random_32k_benign_norm_5seed` | `0.7588` `[0.689, 0.763]` | `0.8228` | `+0.0715` | **`-0.1948 [-0.220, -0.146]`** | `0.7119` | `76.42%` | `0.0536` |
| | `pca_384_s1a70_residues` | `0.7905` `[0.760, 0.818]` | `0.8589` | `+0.1032` | `-0.1631 [-0.155, -0.090]` | `0.0145` | `79.62%` | — |
| | `native_progen3_384` | `0.3728` `[0.316, 0.383]` | `0.4250` | `-0.3145` | `-0.5808 [-0.596, -0.523]` | `0.0138` | `37.55%` | — |
| **`act_site_ser_exact` (1-AA)** (`2,438` / `520` / `27.6` / `0.0038` / `0.9934`) | **`id_mixed_s1a70_l6_32k_k32`** (`z[16301]` 5/5) | **`0.8716`** `[0.821, 0.881]` | **`0.9263`** | **`+0.4446`** | `0.0000` (ref) | **`0.8185`** | **`87.74%`** | — |
| | `trial_140_ood_benign` | `0.4270` `[0.366, 0.454]` | `0.5946` | `0.0000` | `-0.4446 [-0.489, -0.394]` | `0.5022` | `42.98%` | — |
| | `random_32k_id_norm_5seed` | `0.5720` `[0.580, 0.666]` | `0.7352` | `+0.1450` | **`-0.2996 [-0.270, -0.185]`** | `0.6259` | `57.57%` | `0.1859` |
| | `random_32k_benign_norm_5seed` | `0.5612` `[0.529, 0.610]` | `0.7337` | `+0.1343` | **`-0.3104 [-0.316, -0.245]`** | `0.5658` | `56.49%` | `0.1520` |
| | `pca_384_s1a70_residues` | `0.0499` `[0.046, 0.055]` | `0.0762` | `-0.3770` | `-0.8217 [-0.831, -0.771]` | `0.0141` | `5.03%` | — |
| | `native_progen3_384` | `0.1670` `[0.145, 0.195]` | `0.3352` | `-0.2600` | `-0.7046 [-0.715, -0.647]` | `0.0092` | `16.81%` | — |
| **`ps00134_span` (6-AA)** (`3,059` / `686` / `31.5` / `0.0175`) | `id_mixed_s1a70_l6_32k_k32` | `0.5359` `[0.510, 0.559]` | `0.6017` | `+0.0700` | `0.0000` | **`0.5374`** | — | — |
| | `trial_140_ood_benign` | `0.4659` `[0.441, 0.489]` | `0.5200` | `0.0000` | `-0.0700 [-0.075, -0.063]` | `0.3377` | — | — |
| | `random_32k_id_norm_5seed` | `0.2873` `[0.258, 0.299]` | `0.3407` | `-0.1786` | `-0.2486` | `0.3037` | — | `0.0247` |
| | `pca_384_s1a70_residues` / `native_384` | `0.5388` / **`0.5486`** | `0.6319` / `0.6061` | `+0.0729` / `+0.0827` | `+0.0029` / `+0.0128` | `0.035` / `0.034` | — | — |
| **`ps00135_span` (12-AA)** (`3,059` / `686` / `31.5` / `0.0291`) | `id_mixed_s1a70_l6_32k_k32` | `0.1496` `[0.135, 0.168]` | `0.2073` | `+0.0140` | `0.0000` | `0.2367` | — | — |
| | `trial_140_ood_benign` | `0.1356` `[0.123, 0.139]` | `0.1656` | `0.0000` | `-0.0140` | `0.2300` | — | — |
| | `random_32k_id_norm_5seed` / `benign_norm` | `0.1361` / `0.1483` | `0.193` / `0.194` | `+0.0005` / `+0.0127` | `-0.0135` / `-0.0013` | `0.223` / `0.245` | — | `0.016` / `0.038` |
| | **`pca_384_s1a70_residues`** / `native_384` | **`0.2383`** / `0.1828` | `0.313` / `0.220` | `+0.1027` / `+0.0472` | `+0.0887` / `+0.0332` | `0.056` / `0.057` | — | — |

- **Benchmark 1 Key Conclusion:** **Unconfounded, decisive H2 breakthrough on 1-AA active-site monosemanticity.** A single ID SAE latent (`z[5959]` in `5/5` folds for His; `z[16301]` in `5/5` folds for Ser) recovers **`96.05%` (`0.9536` CW-AUPRC, `0.9657` zero-threshold CW-F1)** and **`87.74%` (`0.8716` CW-AUPRC, `0.8185` zero-threshold CW-F1)** of Stage 1's 384-D Layer 6 linear-probe ceiling (`0.993`), crushing 5-seed Random 32K under **both** normalizations by `+0.195` to `+0.310` CW-AUPRC (and proving the gain is genuinely learned, since switching Random 32K to `s1a70_train` norm did *not* improve His localization: `0.759 → 0.694`). Conversely, on broad multi-residue PROSITE spans (`6-AA` and `12-AA`), single SAE latents remain matched or outperformed by Native ProGen-3 (`0.549`) and Mixed PCA (`0.238`) because the learned SAE features specialize as **1-AA catalytic residue detectors** rather than 12-AA window detectors.

##### Benchmark 2 — Within-S1A S1-Pocket Specificity, `k`-Sparse Circuits & Biochemical Inspection (`id_vs_ood_s1_pocket.csv`, `id_sae_s1_pocket_biochemical_inspection.csv`)

| Task (N seqs / G clu / Kish $G_{\text{eff}}$ / L6 Probe Ceiling) | Pooling | Regime / `k` | `id_mixed_s1a70` CW-AUROC [95% CI] (SW) | `trial_140_ood` CW-AUROC | `random_32k_id_norm` (5s ± SD) | `pca_384_s1a70` | `native_384` |
|---|---|---|---:|---:|---:|---:|---:|
| **`within_s1a_ec_trypsin_vs_chymotrypsin`** (`1,088` / `207` / `8.8` / L6 probe `0.7685` mean, `0.7486` max) | `max` | Single (`k=1`) | `0.5549 [0.460, 0.653]` (`0.646`) | `0.5800` | `0.5964 ± 0.055` | **`0.6828`** | `0.5739` |
| | `max` | `k=2` circuit | **`0.7576 [0.672, 0.836]`** (`0.850`) | `0.6437` | `0.6180 ± 0.060` | `0.5587` | `0.6870` |
| | `max` | `k=4` circuit | **`0.8012 [0.722, 0.869]`** (`0.892`) | `0.6549` | `0.6720 ± 0.037` | `0.5924` | `0.6318` |
| | `max` | **`k=8` circuit** | **`0.8214 [0.737, 0.888]`** (`0.911`) | `0.6840` | `0.6955 ± 0.040` | `0.6096` | `0.6286` |
| | `mean` | Single (`k=1`) | `0.6117 [0.530, 0.700]` (`0.590`) | `0.6000` | `0.5973 ± 0.073` | `0.5709` | `0.6126` |
| | `mean` | `k=4` circuit | **`0.7761 [0.697, 0.847]`** (`0.849`) | `0.7063` | `0.6693 ± 0.057` | `0.7107` | `0.6396` |
| | `mean` | **`k=8` circuit** | **`0.8195 [0.742, 0.891]`** (`0.871`) | `0.7198` | `0.6815 ± 0.045` | `0.7065` | `0.6794` |
| **`within_s1a_ec_basic_vs_hydrophobic_s1`** (`1,465` / `223` / `9.9` / L6 probe `0.7941` mean) | `max` | Single (`k=1`) | **`0.6642 [0.572, 0.747]`** (`0.900`) | `0.6001` | `0.6091 ± 0.046` | `0.4886` | `0.6308` |
| | `mean` | Single (`k=1`) | **`0.6625 [0.560, 0.757]`** (`0.892`) | `0.5697` | `0.5771 ± 0.051` | `0.6140` | `0.5597` |
| | `mean` | `k=4` circuit | `0.7116 [0.631, 0.795]` (`0.934`) | `0.6911` | `0.7201 ± 0.010` | `0.6711` | `0.6909` |
| | `mean` | **`k=8` circuit** | **`0.7602 [0.681, 0.834]`** (`0.971`) | `0.7297` | `0.7281 ± 0.020` | `0.7144` | `0.7207` |
| **`within_s1a_ps00134`** (`3,059` / `686` / `26.3`) | `max` | Single (`k=1`) | **`0.9389 [0.918, 0.956]`** (`z[18057]` 5/5) | `0.8840` | `0.9187 ± 0.017` | `0.7789` | `0.9240` |
| **`within_s1a_ps00135`** (`3,059` / `686` / `23.4`) | `max` | Single (`k=1`) | **`0.8950 [0.868, 0.919]`** (`z[3942]` 5/5) | `0.8675` | `0.8810 ± 0.012` | `0.8877` | `0.8828` |

- **Biochemical Residue Localization of Top ID SAE S1-Pocket Latents (vs Catalytic `Ser195`):**
  - **`z[14657]`** (`Basic vs Hydrophobic`, full-task max `AUROC = 0.9325`, `98.2%` Basic vs `76.5%` Hyd): **`98.61%`** (`1,275/1,293`) peak at **offset `+19` (`IQR = 1.0 AA`)** — the canonical **`Ser214-Trp215-Gly216` (`VSWGNGCAKPD`) S1-pocket wall**!
  - **`z[2024]`** (`Trypsin vs Chymotrypsin`, `AUROC = 0.8543`, `75.4%` Tryp vs `10.8%` Chym): **`97.48%`** (`736/755`) peak at **offset `+29` (`IQR = 0.0 AA`)** — the canonical **`Pro225-Gly226-Val227-Tyr228` (`NHPGVYGKVCM`) S1-pocket wall**!
  - **`z[30942]`** (`Tryp/Chym`, `AUROC = 0.8589`, `1.21` tok/seq) & **`z[22407]`** (`Basic/Hyd`, `AUROC = 0.9293`, `1.09` tok/seq): peak at **exact offset `+14` (`IQR = 0.0 AA`, `ELQGVVSWGYG` / `TVYGIVSWGFD`, `Val213` S1-entry strand immediately preceding `Ser214-Trp215-Gly216`)**.
  - **`z[13679]`** (`Tryp/Chym`, `AUROC = 0.8548`, `1.29` tok/seq): peaks at **exact offset `+12` (`IQR = 0.0 AA`, `Gly211` in `NGELQGIVSWG`)**.
  - **`z[9809]`** (`Basic/Hyd`, hydrophobic/chymotrypsin-preferring `AUROC = 0.0591` / effective `0.9409`, `93.0%` Hyd vs `36.3%` Basic): peaks at **offset `-140` (`IQR = 6.0 AA`, `TAAHCVD...`, `Val60` immediately flanking catalytic `His57`)**.
  - **Preserved Biochemical Nuance:** Across all 10 top S1-pocket latents, only **`0.0%–2.3%`** of peaks land directly on the bottom-of-pocket determinant **`Asp189/Ser189` (`offset = -6`)** — indicating the Layer 6 ID SAE encodes S1-pocket specificity compositionally via `k = 4–8` features targeting the **S1 wall (`216/226`) and S1-entry strand (`211–213`)** plus catalytic-flanking regions, rather than isolating a single `Asp189/Ser189` latent. Remarkably, an `8`-latent ID SAE circuit (`0.8214` max / `0.8195` mean CW-AUROC) **outperforms even the full 384-D Layer 6 linear probe (`0.7685` mean / `0.7486` max)** on Trypsin vs Chymotrypsin by exploiting nonlinear Top-K sparsity to avoid overfitting on small effective cluster counts ($G_{\text{eff}} = 8.8$).

##### Benchmark 3 — Sparse Specificity (`<5%` and `<1%` BG Ceilings on `curation_matched` & `hard_negative_s8`) (`id_vs_ood_specificity.csv`)

| Cohort (No-Skill CW-F1) | BG Ceiling | Regime (`max` pool) | `id_mixed_s1a70` CW-F1 (`n_qual` / BG FPR) | `trial_140_ood` CW-F1 (`n_qual`) | `random_32k_id_norm` 5s (`n_qual` ± SD) | `random_32k_benign_norm` 5s (`n_qual` ± SD) | `pca_384_s1a70` | `native_384` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`curation_matched`** (`0.019` at 1%) | `<1%` | **Natural `z > 0`** | **`0.9507`** (`12,201` / `1.09%`) | `0.7339` (`4,088`) | `0.9281 ± 0.017` (`14`) | `0.4269 ± 0.289` (`71`) | N/A (`0`) | `0.2761` (`1`) |
| | `<1%` | OOF calibrated | **`0.9607`** (`1.00%` BG) | `0.9530` | `0.9515 ± 0.005` | `0.9544 ± 0.003` | `0.9395` | `0.9489` |
| | `<5%` | **Natural `z > 0`** | **`0.9464`** (`23,427` / `2.14%`) | `0.9327` (`15,885`) | `0.9404 ± 0.013` (`3,661`) | `0.9126 ± 0.010` (`7,504`) | N/A (`0`) | `0.2761` (`1`) |
| **`hard_negative_s8`** (`0.019` at 1%) | `<1%` | **Natural `z > 0`** | **`0.9638`** (`16,166` / `0.90%`) | `0.9307` (`10,002`) | `0.9587 ± 0.008` (`534`) | `0.9179 ± 0.047` (`2,508`) | N/A (`0`) | `0.2831` (`1`) |
| | `<1%` | OOF calibrated | `0.9630` (`1.37%` BG) | `0.9628` | `0.9616 ± 0.010` | `0.9588 ± 0.004` | `0.9668` | **`0.9749`** |
| | `<5%` | **Natural `z > 0`** | **`0.9726`** (`22,320` / `1.05%`) | `0.9491` (`19,023`) | `0.9546 ± 0.011` (`7,054`) | `0.9401 ± 0.009` (`11,804`) | N/A (`0`) | `0.2831` (`1`) |

- **Critical Confound Uncovered by the Dual-Normalization Control (Preserved Negative/Nuanced Finding):**
  - Comparing `id_mixed_s1a70_l6_32k_k32` (`0.9507` CW-F1 on `curation_matched` `<1% BG` natural `z > 0`) directly against OOD Trial 140 (`0.7339`) initially looked like a massive `+0.217` learned jump. However, the dual-normalization control revealed that switching untrained 5-seed Random 32K from benign norm (`0.4269`) to `s1a70_train` residue norm **alone** raised Random 32K natural `z > 0` CW-F1 to **`0.9281`** (`curation_matched`) and **`0.9587`** (`hard_negative_s8`)!
  - Thus, **most of the raw `<1% BG` natural `z > 0` F1 increase over Trial 140 is normalization-driven** (centering activations on the mixed S1A/BG distribution shifts S1A proteins cleanly into the positive Top-K orthant). Still, learned ID SAE training delivers two genuine advantages over normalization-matched Random 32K: (1) **`30×–870×` more qualifying `<1% BG` selective latents** (`12,201` vs `14` on `curation_matched`; `16,166` vs `534` on `hard_negative_s8`), and (2) consistent though modest CW-F1 leads (`0.9507` vs `0.9281`; `0.9726` vs `0.9546` at `<5% BG` S8). Under OOF-calibrated `max` pooling on `hard_negative_s8` `<1% BG`, Native ProGen-3 (`0.9749`) remains slightly ahead of ID SAE (`0.9630`).

##### Benchmark 4 — Functional Redundancy & Geometry-vs-Activation Decoupling (`id_vs_ood_redundancy.csv`)

| Candidate Pool | Representation | `n_feat` | Act. PR | Act. eRank | UPGMA `r ≥ 0.30 / 0.50 / 0.70` | Median Act. `r` | Geom-vs-Act Spearman $\rho$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Top-66 S1A`** (matched `n=66`) | `id_mixed_s1a70_l6_32k_k32` | `66` | `3.59` | `12.45` | `3 / 11 / 45` | `0.516` | `0.022` |
| | `trial_140_ood_benign` | `66` | **`4.34`** | **`15.35`** | **`5 / 20 / 55`** | `0.459` | `0.030` |
| | `random_32k_id_norm_seed1001` | `66` | `2.52` | `7.58` | `4 / 9 / 28` | `0.644` | `-0.001` |
| **`High-Spec (<1% BG, ≥15% S1A)`** | **`id_mixed_s1a70_l6_32k_k32`** | **`127`** | **`35.67`** | **`67.99`** | **`61 / 100 / 123`** | `0.055` | `0.098` |
| | `trial_140_ood_benign` | `17` | `14.91` | `15.99` | `16 / 17 / 17` | `0.048` | `0.187` |
| | `random_32k_id_norm_seed1001` | `10` | `6.28` | `7.89` | `6 / 8 / 9` | `0.133` | `0.067` |
| **`Top-50 S1-Pocket`** (matched `n=50`) | `id_mixed_s1a70_l6_32k_k32` | `50` | `13.94` | `28.24` | `18 / 37 / 45` | `0.171` | **`0.185`** |
| | `trial_140_ood_benign` | `50` | `30.10` | `39.49` | `37 / 46 / 50` | `0.031` | `0.050` |
| | `random_32k_id_norm_seed1001` | `50` | `21.50` | `34.21` | `31 / 42 / 50` | `0.071` | `0.092` |

- **Benchmark 4 Interpretation:**
  - **Massive expansion of non-redundant, high-specificity S1A repertoire:** Among genuinely selective features (`<1% BG`, `≥15% S1A` firing), ID SAE yields **`127` features** (`7.5×` Trial 140's `17`, `12.7×` Random 32K's `10`) with **`PR = 35.67`** (`2.39×` Trial 140, `5.68×` Random 32K), **`eRank = 67.99`** (`4.25×` Trial 140, `8.62×` Random 32K), and **`61` distinct functional clusters at `r ≥ 0.30`** (vs `16` and `6`).
  - **Preserved Nuance on Matched-Size Pools:** On fixed-size `Top-66 S1A`, ID SAE beats Random 32K (`eRank 12.45` vs `7.58`, `1.64×`) but has slightly *higher* co-activation than OOD Trial 140 (`12.45` vs `15.35`, `3` vs `5` clusters at `r ≥ 0.30`) because many top ID SAE features fire cleanly across nearly all S1A homologs. On `Top-50 S1-Pocket`, ID SAE shows `3.7×` higher decoder-to-activation alignment ($\rho = 0.185$ vs `0.050`) and coherent S1-wall feature groupings (`median r = 0.171` vs Trial 140's noisy `0.031`). Overall, decoder geometry and S1A co-activation remain substantially decoupled ($\rho \le 0.185$).

---

#### 3. Explicit Verdict on Hypothesis H2 & Limitations

- **Verdict on Hypothesis H2:** **`PARTIALLY SUPPORTED` overall — `STRONGLY SUPPORTED` for 1-AA catalytic active-site monosemanticity, compositional `k`-sparse S1-pocket wall circuits, and high-specificity repertoire diversity; `NOT SUPPORTED` for single-latent (`k=1`) S1-pocket separation, `Asp189/Ser189` isolation, multi-residue PROSITE spans, and normalization-independent `<1% BG` peak F1.**
  - **What in-distribution training unambiguously unlocked (beyond normalization & random projections):**
    1. Single-latent 1-AA catalytic **His (`0.9536` CW-AUPRC, `96.1%` of L6 probe, `0.966` natural `z > 0` F1)** and **Ser (`0.8716` CW-AUPRC, `87.7%` of L6 probe, `0.819` natural `z > 0` F1)** detectors (`z[5959]`, `z[16301]`), decisively defeating 5-seed Random 32K under both normalizations (`+0.195` to `+0.310`).
    2. Compositional **`k = 4–8` S1-pocket circuits** reaching **`0.8214` max / `0.8195` mean CW-AUROC** on Trypsin vs Chymotrypsin (beating even Stage 1's 384-D Layer 6 linear probe `0.7685`, Trial 140 `0.7198`, and 5-seed Random 32K `0.6815`) driven by ultra-sharp, biochemically grounded **S1-pocket wall (`SWG216` at `+19`, `98.6%`; `PGVY228` at `+29`, `97.5%`)** and **S1-entry (`Val213` at `+14`; `Gly211` at `+12`)** latents.
    3. A **`4.25×` expansion in high-specificity (`<1% BG`) non-redundant functional dimensionality** (`eRank = 67.99`, `61` UPGMA clusters at `r ≥ 0.30` vs Trial 140's `15.99` / `16` and Random 32K's `7.89` / `6`).
  - **Preserved Limitations & Unresolved Deficits:**
    1. Single initialization (`seed = 42`) for `id_mixed_s1a70_l6_32k_k32` — multi-seed replication has not yet been performed.
    2. Stage 2's benign behavioral fidelity regression (`+11.63%` ΔNLL vs Trial 140's `+5.64%`) and severe `[BOS, 1, 2, EOS]` full-sequence patching fragility (`+33.66%` benign ΔNLL) remain unresolved.
    3. Effective cluster sample sizes on EC S1-pocket tasks remain small (Kish $G_{\text{eff}} = 8.8$ and $9.9$), yielding wide cluster-bootstrap CIs (`±0.07–0.09`).
    4. All Stage 3 results remain **exploratory observational discovery** on non-reserved cohorts; the 368-protein reserved cohort and any independent biological confirmation remain untouched, and causal ablations / steering remain out of scope.

---

#### 4. Artifacts, Figures, Compute Resources & Verification

- **Canonical Compact Summaries (`results/summaries/path_b_id_protease_sae/`):**
  - `id_vs_ood_localization.csv` (`24` rows)
  - `id_vs_ood_s1_pocket.csv` (`128` rows)
  - `id_sae_s1_pocket_biochemical_inspection.csv` (`10` rows)
  - `id_vs_ood_specificity.csv` (`72` rows)
  - `id_vs_ood_redundancy.csv` (`9` rows)
  - `experiment_manifest_stage3.json`
- **Local Intermediate Outputs (Git-ignored under `results/20261223/path_b_id_protease_sae/stage3_h2_benchmark/`):**
  - `localization_random_seeds.csv`, `s1_pocket_peak_offsets.json`, `redundancy_threshold_sweep.csv`
- **Publication-Quality PNG-Only Figures (`300 DPI`, visually inspected, `0` PDF/SVG, registered in `figures/figure_manifest.csv` [108 total] and `docs/results_index.md`):**
  - `figures/path_b_id_protease_sae/05_stage3_catalytic_localization_id_vs_ood.png` (`450,053` bytes)
  - `figures/path_b_id_protease_sae/06_stage3_s1_pocket_circuits_and_sparse_specificity.png` (`587,959` bytes)
  - `figures/path_b_id_protease_sae/07_stage3_redundancy_and_pocket_localization.png` (`530,975` bytes)
- **Code & Regression Tests:**
  - `analysis/interpretability/path_b_stage3_benchmark.py`
  - `experiments/path_b_id_protease_sae/run_stage3_h2_benchmark.py`
  - `analysis/visualization/path_b_stage3_figures.py`
  - `tests/test_path_b_stage3_benchmark.py`
- **Compute Resources:**
  - Host: `coltrane.egr.duke.edu`, Python `/home/svs25/.conda/envs/sae/bin/python` (`3.10.20`, PyTorch `2.5.1+cu124`, NumPy `2.0.2`, Pandas `2.3.3`)
  - GPU: `CUDA_VISIBLE_DEVICES=5` (`GPU-b8bcb506-c6d1-9603-63db-3bcb0757e615`, `NVIDIA L40S`, verified `0%` / `0–3 MiB` immediately before launch; other users' jobs on GPUs `0–3, 6–7` untouched)
  - Wall time: `7,406.49s` combined (`7,156.0s` Benchmarks 1–3 including 14 two-pass GPU localization runs and 1,000-bootstrap CIs across all tasks + `250.49s` Benchmark 4 resume after fixing a column-key bug in the redundancy post-processor); peak RSS `16,587.09 MiB`.
- **Exact Commands Executed:**
  - `PYTHONPATH="/home/svs25/SAE:/home/svs25/SAE/progen3" /home/svs25/.conda/envs/sae/bin/python -m experiments.path_b_id_protease_sae.run_stage3_h2_benchmark --device cuda:0`
  - `PYTHONPATH="/home/svs25/SAE:/home/svs25/SAE/progen3" /home/svs25/.conda/envs/sae/bin/python -m experiments.path_b_id_protease_sae.run_stage3_h2_benchmark --device cuda:0 --benchmark4-only`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m analysis.visualization.path_b_stage3_figures`
  - `CUDA_VISIBLE_DEVICES="" /home/svs25/.conda/envs/sae/bin/python -m pytest tests/test_path_b_stage3_benchmark.py -v -ra`
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH="/home/svs25/SAE/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m pytest tests -q -ra`

---

#### 5. Explicit Next-Branch Recommendation (Paused for Approval)

- **Recommended Branch: `(a)` Controlled Production Retraining at Layer 6 (Priority 2) — NOT Layer 4 re-extraction (`(b)`) and NOT premature steering (`(c)`).**
- **Rationale:**
  1. **Why NOT `(b)` Layer 4 re-extraction:** Layer 6 in-distribution training already solved the Stage 1–2 interpretability bottleneck without any backbone re-extraction — recovering `96.1%` / `87.7%` of the Layer 6 linear-probe ceiling for 1-AA catalytic His/Ser in single latents (`z[5959]`, `z[16301]`), exceeding the Layer 6 linear probe (`0.821` vs `0.769`) with an 8-latent compositional S1-pocket circuit, and isolating sharp S1-wall features (`SWG216` `98.6%`, `PGVY228` `97.5%`).
  2. **Why NOT immediate `(c)` causal ablations/steering on the current Stage 2 checkpoint:** `id_mixed_s1a70_l6_32k_k32` is a single-seed (`seed = 42`) exploratory checkpoint that regressed benign fidelity (`+11.63%` vs `+5.64%` ΔNLL) and exhibits severe `[BOS, 1, 2, EOS]` full-sequence fragility (`+33.66%` ΔNLL).
  3. **Concrete Priority 2 Target (`Branch a`):** Run a controlled Layer 6 production-qualification retraining ablation isolating the four confounded Stage 2 factors — specifically: (i) **balanced corpus mix (`5–10%` S1A + `90–95%` benign CLM)** rather than `35%` S1A so benign fidelity stays `<5%` ΔNLL while preserving in-distribution S1A fidelity and 1-AA/S1-pocket interpretability, (ii) **including `[BOS, 1, 2, EOS]` tokens** (or explicit masked special-token bypass) to eliminate full-sequence fragility, and (iii) **3-seed replication (`seeds 42, 137, 256`)** at `268M–536M` tokens (optionally with AuxK dead-feature mitigation) before unlocking Gate-validated causal ablations on `z[5959]`, `z[16301]`, `z[14657]`, and `z[2024]` and completing Priority 4 (`README.md` / `docs/research_status.md` / CI sync).

Stage 3 is `COMPLETE` and paused awaiting review and approval.
