import fs from "fs";
import path from "path";
import type {
  AtlasFeatureCompact,
  DataSourceManifest,
  FeatureRich,
  LatentCausalEvidence,
  LatentExemplars,
  Milestone5Gly193Data,
  Milestone5bVal213Data,
  Milestone5cPgvytkData,
  Milestone5dS1MultilatentData,
  Phase2aL4SaeData,
  Phase2bL4L6Data,
  ProteinDetail,
  ProteinIndexRow,
} from "./schemas";

const GENERATED_DIR = path.resolve(process.cwd(), ".generated");

// In-memory server-side caches so 32,768 features parse once per Node process
let _atlasCache: AtlasFeatureCompact[] | null = null;
let _richCache: Record<string, FeatureRich> | null = null;
let _partnersCache: Array<[number, number | null, number, number | null, number | null, number | null, string | null, number | null]> | null = null;
let _exemplarsCache: Record<string, LatentExemplars> | null = null;
let _causalCache: Record<string, LatentCausalEvidence> | null = null;
let _proteinsIndexCache: ProteinIndexRow[] | null = null;
let _proteinsDetailCache: Record<string, ProteinDetail> | null = null;
let _overviewCache: Record<string, unknown> | null = null;
let _fidelityCache: Record<string, unknown> | null = null;
let _validationCache: Record<string, unknown> | null = null;
let _milestone5Cache: Milestone5Gly193Data | null = null;
let _milestone5bCache: Milestone5bVal213Data | null = null;
let _milestone5cCache: Milestone5cPgvytkData | null = null;
let _milestone5dCache: Milestone5dS1MultilatentData | null = null;
let _phase2aCache: Phase2aL4SaeData | null = null;
let _phase2bCache: Phase2bL4L6Data | null = null;
let _manifestCache: DataSourceManifest | null = null;

function readGeneratedJson<T>(filename: string, fallback: T): T {
  const full = path.join(GENERATED_DIR, filename);
  if (!fs.existsSync(full)) {
    return fallback;
  }
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export function isGeneratedDataAvailable(): boolean {
  return fs.existsSync(path.join(GENERATED_DIR, "atlas_compact.json"));
}

export function getAtlasCompact(): AtlasFeatureCompact[] {
  if (!_atlasCache) {
    _atlasCache = readGeneratedJson<AtlasFeatureCompact[]>("atlas_compact.json", []);
  }
  return _atlasCache;
}

export function getFeaturesRich(): Record<string, FeatureRich> {
  if (!_richCache) {
    _richCache = readGeneratedJson<Record<string, FeatureRich>>("features_rich.json", {});
  }
  return _richCache;
}

export function getPartners32k() {
  if (!_partnersCache) {
    _partnersCache = readGeneratedJson("partners_32k.json", []);
  }
  return _partnersCache;
}

export function getExemplarsMap(): Record<string, LatentExemplars> {
  if (!_exemplarsCache) {
    _exemplarsCache = readGeneratedJson<Record<string, LatentExemplars>>("exemplars_by_latent.json", {});
  }
  return _exemplarsCache;
}

export function getCausalMap(): Record<string, LatentCausalEvidence> {
  if (!_causalCache) {
    _causalCache = readGeneratedJson<Record<string, LatentCausalEvidence>>("causal_by_latent.json", {});
  }
  return _causalCache;
}

export function getFeatureById(id: number): {
  summary: AtlasFeatureCompact;
  rich: FeatureRich | null;
  partners: {
    partner_s42: number | null;
    max_cos_s42: number | null;
    partner_s256: number | null;
    max_cos_s256: number | null;
    n_firing_seqs: number | null;
    median_active_tok: number | null;
    top_residue_concept: string | null;
    top_residue_cw_f1: number | null;
  };
  exemplars: LatentExemplars | null;
  causal: LatentCausalEvidence | null;
} | null {
  const atlas = getAtlasCompact();
  if (!Number.isInteger(id) || id < 0 || id >= atlas.length) return null;
  const summary = atlas[id];
  const rich = getFeaturesRich()[String(id)] ?? null;
  const p = getPartners32k()[id];
  const exemplars = getExemplarsMap()[String(id)] ?? null;
  const causal = getCausalMap()[String(id)] ?? null;
  return {
    summary,
    rich,
    partners: p
      ? {
          partner_s42: p[0],
          max_cos_s42: p[1],
          partner_s256: p[2],
          max_cos_s256: p[3],
          n_firing_seqs: p[4],
          median_active_tok: p[5],
          top_residue_concept: p[6],
          top_residue_cw_f1: p[7],
        }
      : {
          partner_s42: rich?.partner_s42 ?? null,
          max_cos_s42: rich?.max_cos_s42 ?? null,
          partner_s256: rich?.partner_s256 ?? null,
          max_cos_s256: rich?.max_cos_s256 ?? null,
          n_firing_seqs: rich?.n_firing_seqs ?? null,
          median_active_tok: rich?.median_active_tok_per_firing_seq ?? null,
          top_residue_concept: rich?.top_residue_concept ?? null,
          top_residue_cw_f1: rich?.top_residue_cw_f1 ?? null,
        },
    exemplars,
    causal,
  };
}

export function getProteinsIndex(): ProteinIndexRow[] {
  if (!_proteinsIndexCache) {
    _proteinsIndexCache = readGeneratedJson<ProteinIndexRow[]>("proteins_index.json", []);
  }
  return _proteinsIndexCache;
}

export function getProteinByAccession(accession: string): ProteinDetail | null {
  if (!_proteinsDetailCache) {
    _proteinsDetailCache = readGeneratedJson<Record<string, ProteinDetail>>("proteins_detail.json", {});
  }
  return _proteinsDetailCache[accession] ?? _proteinsDetailCache[accession.toUpperCase()] ?? null;
}

export function getOverviewSummary<T = Record<string, unknown>>(): T {
  if (!_overviewCache) {
    _overviewCache = readGeneratedJson<Record<string, unknown>>("overview_summary.json", {});
  }
  return _overviewCache as T;
}

export function getFidelityBundle<T = Record<string, unknown>>(): T {
  if (!_fidelityCache) {
    _fidelityCache = readGeneratedJson<Record<string, unknown>>("fidelity_bundle.json", {});
  }
  return _fidelityCache as T;
}

export function getValidationBundle<T = Record<string, unknown>>(): T {
  if (!_validationCache) {
    _validationCache = readGeneratedJson<Record<string, unknown>>("validation_bundle.json", {});
  }
  return _validationCache as T;
}

export function getMilestone5Gly193(): Milestone5Gly193Data | null {
  if (!_milestone5Cache) {
    _milestone5Cache = readGeneratedJson<Milestone5Gly193Data | null>("milestone5_gly193.json", null);
  }
  return _milestone5Cache;
}

export function getMilestone5bVal213(): Milestone5bVal213Data | null {
  if (!_milestone5bCache) {
    _milestone5bCache = readGeneratedJson<Milestone5bVal213Data | null>("milestone5b_val213.json", null);
  }
  return _milestone5bCache;
}

export function getMilestone5cPgvytk(): Milestone5cPgvytkData | null {
  if (!_milestone5cCache) {
    _milestone5cCache = readGeneratedJson<Milestone5cPgvytkData | null>("milestone5c_pgvytk.json", null);
  }
  return _milestone5cCache;
}

export function getMilestone5dS1Multilatent(): Milestone5dS1MultilatentData | null {
  if (!_milestone5dCache) {
    _milestone5dCache = readGeneratedJson<Milestone5dS1MultilatentData | null>("milestone5d_s1_multilatent.json", null);
  }
  return _milestone5dCache;
}

export function getPhase2aL4Sae(): Phase2aL4SaeData | null {
  if (!_phase2aCache) {
    _phase2aCache = readGeneratedJson<Phase2aL4SaeData | null>("phase2a_l4_sae.json", null);
  }
  return _phase2aCache;
}

export function getPhase2bL4L6(): Phase2bL4L6Data | null {
  if (!_phase2bCache) {
    _phase2bCache = readGeneratedJson<Phase2bL4L6Data | null>("phase2b_l4_l6.json", null);
  }
  return _phase2bCache;
}

export function getDataSourceManifest(): DataSourceManifest | null {
  if (!_manifestCache) {
    _manifestCache = readGeneratedJson<DataSourceManifest | null>("data_source_manifest.json", null);
  }
  return _manifestCache;
}

export type FeatureFilterParams = {
  q?: string;
  preset?: string;
  vstatus?: string[];
  m4?: string[];
  scope?: string[];
  scale?: string[];
  univOnly?: boolean;
  hideTrivial?: boolean;
  hideClade?: boolean;
  sortBy?: string;
  sortDir?: "asc" | "desc";
};

export function filterAndSortFeatures(
  atlas: AtlasFeatureCompact[],
  params: FeatureFilterParams
): AtlasFeatureCompact[] {
  const q = (params.q ?? "").trim().toLowerCase();
  const vset = params.vstatus?.length ? new Set(params.vstatus) : null;
  const m4set = params.m4?.length ? new Set(params.m4) : null;
  const scset = params.scope?.length ? new Set(params.scope) : null;
  const skset = params.scale?.length ? new Set(params.scale) : null;

  let filtered = atlas.filter((r) => {
    if (params.hideTrivial && r.triv) return false;
    if (params.hideClade && r.clade) return false;
    if (params.univOnly && !r.univ) return false;

    if (params.preset === "gemini_verified") {
      if (r.vstatus !== "llm_verified_heldout" && r.vstatus !== "statistically_and_llm_verified") {
        return false;
      }
    } else if (params.preset === "curated_16_causal") {
      if (!r.cpanel) return false;
    } else if (params.preset === "milestone4_tier1") {
      if (r.m4 !== "Tier1_prime_steering_candidate") return false;
    } else if (params.preset === "s1a_landmarks") {
      const c = (r.concept ?? "").toLowerCase();
      if (!c.startsWith("s1a_") && !c.startsWith("prosite_ps0013")) return false;
      if ((r.f1 ?? 0) < 0.3) return false;
    } else if (params.preset === "cross_seed_universal") {
      if (!r.univ) return false;
    }

    if (vset && !vset.has(r.vstatus)) return false;
    if (m4set && (!r.m4 || !m4set.has(r.m4))) return false;
    if (scset && !scset.has(r.scope)) return false;
    if (skset && (!r.scale || !skset.has(r.scale))) return false;

    if (q) {
      const idMatch = String(r.id) === q || `z[${r.id}]` === q || String(r.id).includes(q);
      const conceptMatch = (r.concept ?? "").toLowerCase().includes(q);
      const llmMatch = (r.llm ?? "").toLowerCase().includes(q);
      const aaMatch = q.length === 1 && (r.aa ?? "").toLowerCase() === q;
      if (!idMatch && !conceptMatch && !llmMatch && !aaMatch) return false;
    }
    return true;
  });

  const sortBy = params.sortBy || "f1";
  const dir = params.sortDir === "asc" ? 1 : -1;

  filtered = [...filtered].sort((a, b) => {
    const getVal = (row: AtlasFeatureCompact): number => {
      switch (sortBy) {
        case "id":
          return row.id;
        case "s1a":
          return row.s1a ?? -1;
        case "s8":
          return row.s8 ?? -1;
        case "bg":
          return row.bg ?? -1;
        case "or_s1a":
          return row.or_s1a ?? -1;
        case "xcos":
          return row.xcos ?? -1;
        case "m3b_f1":
          return row.m3b_f1 ?? -1;
        case "llm_r":
          return row.llm_r ?? -2;
        case "llm_auc":
          return row.llm_auc ?? -1;
        case "q":
          return row.q ?? 2;
        case "srank":
          return row.srank ?? 999999;
        case "f1":
        default:
          return row.f1 ?? -1;
      }
    };
    const va = getVal(a);
    const vb = getVal(b);
    if (va === vb) return a.id - b.id;
    return (va - vb) * dir;
  });

  return filtered;
}
