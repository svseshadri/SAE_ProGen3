/**
 * Zero-disk dynamic protein structure resolver with bounded in-memory LRU caching.
 *
 * Strictly NEVER writes PDB/mmCIF files to disk.
 * Resolution order:
 *   1. AlphaFold DB Prediction API (dynamic pdbUrl / cifUrl — never hardcoded _v4/_v5)
 *   2. RCSB PDB Search API fallback (experimental or computed structure models)
 */

export type StructureFormat = "pdb" | "cif";
export type StructureSource = "alphafold" | "rcsb";

export type StructureEntry = {
  data: string;
  format: StructureFormat;
  source: StructureSource;
  structureId: string;
  uniprotExactNumbering: boolean;
};

export type StructureResolveError = {
  status: 400 | 404 | 502;
  error: string;
};

export type StructureResolveResult =
  | { ok: true; entry: StructureEntry; cacheHit: boolean }
  | { ok: false; status: 400 | 404 | 502; error: string };

const UNIPROT_ACCESSION_RE =
  /^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$/i;

export function normalizeAccession(raw: string): string | null {
  const cleaned = raw.trim().toUpperCase();
  if (!cleaned || cleaned.length > 20 || !UNIPROT_ACCESSION_RE.test(cleaned)) {
    return null;
  }
  return cleaned;
}

export class StructureLruCache {
  private readonly maxSize: number;
  private readonly store = new Map<string, StructureEntry>();

  constructor(maxSize = 50) {
    this.maxSize = Math.max(1, maxSize);
  }

  get(key: string): StructureEntry | undefined {
    const val = this.store.get(key);
    if (val === undefined) return undefined;
    // Refresh recency
    this.store.delete(key);
    this.store.set(key, val);
    return val;
  }

  set(key: string, value: StructureEntry): void {
    if (this.store.has(key)) {
      this.store.delete(key);
    } else if (this.store.size >= this.maxSize) {
      const oldestKey = this.store.keys().next().value;
      if (oldestKey !== undefined) {
        this.store.delete(oldestKey);
      }
    }
    this.store.set(key, value);
  }

  has(key: string): boolean {
    return this.store.has(key);
  }

  get size(): number {
    return this.store.size;
  }

  keys(): string[] {
    return Array.from(this.store.keys());
  }

  clear(): void {
    this.store.clear();
  }
}

export const defaultStructureCache = new StructureLruCache(50);

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

const PROXY_USER_AGENT = "ProGen3-Feature-Atlas/1.0 (+https://github.com/svseshadri/SAE_ProGen3)";

async function fetchWithTimeout(
  fetchImpl: FetchLike,
  url: string,
  init: RequestInit = {},
  timeoutMs = 12000
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = new Headers(init.headers);
    if (!headers.has("User-Agent")) {
      headers.set("User-Agent", PROXY_USER_AGENT);
    }
    return await fetchImpl(url, { ...init, headers, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function resolveFromAlphaFold(
  accession: string,
  fetchImpl: FetchLike
): Promise<StructureEntry | null> {
  const apiUrl = `https://alphafold.ebi.ac.uk/api/prediction/${encodeURIComponent(accession)}`;
  const metaRes = await fetchWithTimeout(fetchImpl, apiUrl, {
    headers: { Accept: "application/json" },
    cache: "no-store",
  });
  if (!metaRes.ok) {
    return null;
  }

  const payload = (await metaRes.json()) as unknown;
  const first = Array.isArray(payload) ? payload[0] : payload;
  if (!first || typeof first !== "object") {
    return null;
  }

  const record = first as Record<string, unknown>;
  const pdbUrl = typeof record.pdbUrl === "string" && record.pdbUrl.length > 0 ? record.pdbUrl : null;
  const cifUrl = typeof record.cifUrl === "string" && record.cifUrl.length > 0 ? record.cifUrl : null;
  const entryId =
    typeof record.entryId === "string" && record.entryId.length > 0
      ? record.entryId
      : `AF-${accession}-F1`;

  const candidates: Array<{ url: string; format: StructureFormat }> = [];
  if (pdbUrl) candidates.push({ url: pdbUrl, format: "pdb" });
  if (cifUrl) candidates.push({ url: cifUrl, format: "cif" });

  for (const cand of candidates) {
    const structRes = await fetchWithTimeout(fetchImpl, cand.url, { cache: "no-store" });
    if (structRes.ok) {
      const text = await structRes.text();
      if (text.trim().length > 0) {
        return {
          data: text,
          format: cand.format,
          source: "alphafold",
          structureId: entryId,
          uniprotExactNumbering: true,
        };
      }
    }
  }
  return null;
}

async function resolveFromRcsb(
  accession: string,
  fetchImpl: FetchLike
): Promise<StructureEntry | null> {
  const searchPayload = {
    query: {
      type: "terminal",
      service: "text",
      parameters: {
        attribute:
          "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
        operator: "exact_match",
        value: accession,
      },
    },
    return_type: "entry",
    request_options: {
      paginate: { start: 0, rows: 5 },
      results_content_type: ["experimental", "computational"],
      sort: [
        { sort_by: "rcsb_entry_info.resolution_combined", direction: "asc" },
        { sort_by: "score", direction: "desc" },
      ],
    },
  };

  const searchRes = await fetchWithTimeout(fetchImpl, "https://search.rcsb.org/rcsbsearch/v2/query", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(searchPayload),
    cache: "no-store",
  });
  if (!searchRes.ok || searchRes.status === 204) {
    return null;
  }

  const searchJson = (await searchRes.json()) as {
    result_set?: Array<{ identifier?: string }>;
  };
  const ids = (searchJson.result_set ?? [])
    .map((hit) => hit.identifier?.trim())
    .filter((id): id is string => Boolean(id));

  for (const id of ids) {
    const pdbUrl = `https://files.rcsb.org/download/${encodeURIComponent(id)}.pdb`;
    const pdbRes = await fetchWithTimeout(fetchImpl, pdbUrl, { cache: "no-store" });
    if (pdbRes.ok) {
      const text = await pdbRes.text();
      if (text.trim().length > 0) {
        return {
          data: text,
          format: "pdb",
          source: "rcsb",
          structureId: id,
          uniprotExactNumbering: false,
        };
      }
    }

    const cifUrl = `https://files.rcsb.org/download/${encodeURIComponent(id)}.cif`;
    const cifRes = await fetchWithTimeout(fetchImpl, cifUrl, { cache: "no-store" });
    if (cifRes.ok) {
      const text = await cifRes.text();
      if (text.trim().length > 0) {
        return {
          data: text,
          format: "cif",
          source: "rcsb",
          structureId: id,
          uniprotExactNumbering: false,
        };
      }
    }
  }

  return null;
}

export async function resolveStructure(
  rawAccession: string,
  options?: {
    cache?: StructureLruCache;
    fetchImpl?: FetchLike;
  }
): Promise<StructureResolveResult> {
  const accession = normalizeAccession(rawAccession);
  if (!accession) {
    return {
      ok: false,
      status: 400,
      error: `Invalid UniProt accession format: "${rawAccession}"`,
    };
  }

  const cache = options?.cache ?? defaultStructureCache;
  const fetchImpl = options?.fetchImpl ?? fetch;

  const cached = cache.get(accession);
  if (cached) {
    return { ok: true, entry: cached, cacheHit: true };
  }

  try {
    const afEntry = await resolveFromAlphaFold(accession, fetchImpl);
    if (afEntry) {
      cache.set(accession, afEntry);
      return { ok: true, entry: afEntry, cacheHit: false };
    }
  } catch {
    // Fall through to RCSB fallback on AlphaFold network/timeout errors
  }

  try {
    const rcsbEntry = await resolveFromRcsb(accession, fetchImpl);
    if (rcsbEntry) {
      cache.set(accession, rcsbEntry);
      return { ok: true, entry: rcsbEntry, cacheHit: false };
    }
  } catch {
    // Fall through to 404 when neither source succeeds
  }

  return {
    ok: false,
    status: 404,
    error: `No 3D structure found for UniProt accession ${accession} in AlphaFold DB or RCSB PDB`,
  };
}
