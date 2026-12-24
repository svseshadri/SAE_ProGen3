# ProGen-3 Feature Atlas (`dashboard/`)

A locally hosted, read-only interactive scientific research application for exploring the **ProGen-3 112M Layer 6 Sparse Autoencoder (`m2a_s1a10_fullseq_auxk`)** feature atlas, behavioral fidelity diagnostics, multi-scale biological validation, and non-reserved evaluated proteins.

> **Read-only research interface:** This dashboard visualizes existing canonical repository summaries and local non-reserved Stage 1B/Stage 2 artifacts. It does not perform model training, live inference, sequence generation, causal steering, or external paid API calls, and it never opens the restricted 368-protein reserved confirmation file (`final_cohort.csv`).

---

## Primary Routes

| Route | Purpose |
|---|---|
| `/` | Executive Overview — hero 3D protease viewer (`Q5U405`), scientific gate status strip (`V`, `W`, `AA`, `Q`, `F`), 5-point biologist explainer, interactive SAE architecture diagram, reconciled KPIs, curated feature gallery, and research timeline. |
| `/atlas` | Interactive 32,768-feature Atlas — `256×128` HTML5 Canvas dictionary map (12 color modes, zoom/pan, keyboard navigation), virtualized searchable table, curated gallery, 4 one-click presets, URL-persisted filters, and filtered CSV export. |
| `/features/[id]` | Individual Feature Detail — epistemic-separated evidence (statistical vs. Gemini Neon LLM), 3D AlphaFold viewer + `Ser195`-anchored coordinate track, interactive sequence activation viewer, 3-seed correspondence (`42 / 137 / 256`), and contrastive discovery vs. M3B held-out exemplars. |
| `/proteins` | Read-only Protein Explorer for `2,535` authorized non-reserved proteins (`S1A`, `S8`, `BG`) across discovery and Milestone 3B splits. |
| `/proteins/[accession]` | Protein Detail — 3D AlphaFold structure colored by recorded SAE activations, UniProt annotations, residue activation windows, and bidirectional links to `/features/[id]`. |
| `/compare` | Side-by-side comparison of 2–4 features (`/compare?ids=14459,23839,4021`) with curated presets, normalized bar chart, cross-seed partners, and aligned metrics. |
| `/fidelity` | Model Fidelity — strictly separated Gate W reserved confirmation, M2A/M2B paired benign vs. S1A + Stage 2 special-token fragility, Trial 40/140/150 convergence, utilization vs. inverse-Simpson diversity, and right-skewed error tail concentration. |
| `/validation` | Biological Validation — organized around the 5 core scientific questions (multi-scale concept recovery vs. Random 32K, 11-layer S1-pocket scan, 3-seed reproducibility, M3B `0%`-overlap prospective confirmation, Stage 2 Gemini Neon blinded simulation vs. shuffled null, and 32K coverage). |
| `/methods` | Searchable 3-level Scientific Glossary (33 terms: plain-English intuition, formal math, ProGen-3 context) and complete SHA-256 Data-Source Provenance Manifest (`#provenance`). |

---

## Prerequisites

- **Node.js** `>= 20` and **npm** `>= 10`
- **Python** (`>= 3.10`) with standard library (verified with `/home/svs25/.conda/envs/sae/bin/python`)
- Repository data under `results/summaries/` and local non-reserved Stage 2 exemplar caches under `results/20261224/` (if local caches are absent, the builder degrades gracefully and logs missing optional artifacts in `data_source_manifest.json`).

---

## Quick Start (Localhost)

From the `dashboard/` directory:

```bash
cd /home/svs25/SAE/dashboard

# 1. Install JavaScript dependencies
npm install

# 2. Build compact Git-ignored JSON indexes under dashboard/.generated/
npm run data:prepare

# 3. Run in development mode (bound to 127.0.0.1:3000)
npm run dev:local

# Or build and run the optimized production server (bound to 127.0.0.1:3000)
npm run build
npm run start
```

Open **`http://localhost:3000`** in your local browser.

### Accessing Remotely via SSH Port Forwarding

Because the application binds strictly to `127.0.0.1:3000` on the compute host (`coltrane`), forward port `3000` from your own computer's terminal:

```bash
ssh -N -L 3000:127.0.0.1:3000 svs25@coltrane.egr.duke.edu
```

Then open **`http://localhost:3000`** on your local machine.

### Running Directly on a Local Machine

`scripts/prepare_data.py` uses only the Python standard library, so on a personal laptop without the `coltrane` conda path run:

```bash
npm install
python3 scripts/prepare_data.py
npm run build && npm run start
```

---

## Scripts & Verification

| Command | Description |
|---|---|
| `npm run data:prepare` | Runs `scripts/prepare_data.py` to generate compact JSON indexes and SHA-256 `data_source_manifest.json` under `dashboard/.generated/`. |
| `npm run dev:local` | Starts Next.js dev server bound to `127.0.0.1:3000`. |
| `npm run build` | Builds the production Next.js App Router bundle. |
| `npm run start` | Serves the production build on `127.0.0.1:3000`. |
| `npm run typecheck` | Runs `tsc --noEmit`. |
| `npm run lint` | Runs ESLint across the dashboard codebase. |
| `npm test` | Runs Vitest unit tests (`16` tests across `__tests__/data-and-format.test.ts` and `__tests__/structure-proxy.test.ts`). |

---

## Data Architecture & Refreshing Results

1. **Single-source preparation (`scripts/prepare_data.py`):** Reads canonical CSV/JSON summaries under `results/summaries/` and local non-reserved exemplar caches under `results/20261224/` into 10 compact indexes inside `dashboard/.generated/` (Git-ignored):
   - `atlas_compact.json` (32,768 features), `features_rich.json`, `partners_32k.json`, `exemplars_by_latent.json`,
   - `proteins_index.json` (2,535 non-reserved proteins), `proteins_detail.json`,
   - `overview_summary.json`, `fidelity_bundle.json`, `validation_bundle.json`, `data_source_manifest.json`.
2. **Refreshing after new experiments:** Re-run `npm run data:prepare` and restart the server (`npm run build && npm run start`).
3. **Adding future checkpoints (e.g., Milestone 4 `Gate F` results):** Register the new canonical summary CSV/JSON paths in `scripts/prepare_data.py` with explicit `checkpoint`, `seed`, and `cohort` provenance entries, re-run `npm run data:prepare`, and add the corresponding schema fields in `lib/schemas.ts`.
4. **Repository hygiene:** `dashboard/.generated/`, `dashboard/.qa_screenshots/`, and `dashboard/**/*.sqlite` are Git-ignored in root `.gitignore`. Never place dashboard assets or screenshots inside `figures/`.

---

## Troubleshooting

- **Empty atlas or missing data warning:** Run `npm run data:prepare` from `dashboard/`. Confirm `dashboard/.generated/atlas_compact.json` and `dashboard/.generated/data_source_manifest.json` exist.
- **Missing local non-reserved exemplar files:** If `results/20261224/feature_atlas_v2/` is unavailable on a fresh clone, `prepare_data.py` still builds from tracked `results/summaries/` CSVs and marks unavailable optional sources in `/methods#provenance`.
- **3D Structure viewer shows unavailable / fallback badge:** Structures resolve dynamically via the zero-disk server proxy `/api/structures/[accession]` (in-memory 50-entry LRU cache, zero `.pdb`/`.cif` files written to disk). The proxy queries the AlphaFold DB Prediction API first (`uniprotExactNumbering: true`, enabling per-residue `#635BFF → #F59E0B` activation overlays and peak sticks at `z ≥ 0.5 · max_z`) and falls back automatically to RCSB PDB (rendering a neutral cartoon with an unmapped-numbering badge). If offline or absent from both databases, sequence activation heatmaps and `Ser195` offset tracks remain fully interactive.
