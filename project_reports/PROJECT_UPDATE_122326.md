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
