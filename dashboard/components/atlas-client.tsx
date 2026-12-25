"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  ArrowDown,
  ArrowUp,
  Bookmark,
  Download,
  ExternalLink,
  Filter,
  Grid3X3,
  LayoutGrid,
  RotateCcw,
  Search,
  Sparkles,
  Table2,
  Target,
} from "lucide-react";
import { DictionaryCanvasMap, type MapColumns } from "@/components/dictionary-canvas-map";
import type { AtlasFeatureCompact } from "@/lib/schemas";
import {
  fmtConceptName,
  fmtFixed,
  fmtMilestone4Tier,
  fmtOddsRatio,
  fmtOffset,
  fmtPValue,
  fmtPct,
  fmtVerificationBadge,
} from "@/lib/format";
import { useBookmarks } from "@/lib/client-store";

type PresetId = "" | "curated_16_causal" | "gemini_verified" | "milestone4_tier1" | "s1a_landmarks" | "cross_seed_universal";

const PRESETS: Array<{ id: PresetId; label: string; badge: string }> = [
  { id: "curated_16_causal", label: "Curated 16-Latent Causal Panel", badge: "16" },
  { id: "gemini_verified", label: "Gemini Neon Verified", badge: "264" },
  { id: "milestone4_tier1", label: "Milestone 4 Steering Candidates", badge: "447" },
  { id: "s1a_landmarks", label: "S1A Protease Landmarks", badge: "S1A" },
  { id: "cross_seed_universal", label: "Cross-Seed Universal", badge: "18,293" },
];

export function AtlasClient({ curatedGallery }: { curatedGallery: AtlasFeatureCompact[] }) {
  const router = useRouter();
  const sp = useSearchParams();
  const { isBookmarked, toggleBookmark } = useBookmarks();

  const [view, setView] = useState<"map" | "table" | "gallery">(
    (sp.get("view") as "map" | "table" | "gallery") || "table"
  );
  const [q, setQ] = useState(sp.get("q") || "");
  const [preset, setPreset] = useState<PresetId>((sp.get("preset") as PresetId) || "");
  const [vstatus, setVstatus] = useState<string>(sp.get("vstatus") || "");
  const [m4, setM4] = useState<string>(sp.get("m4") || "");
  const [scope, setScope] = useState<string>(sp.get("scope") || "");
  const [scale, setScale] = useState<string>(sp.get("scale") || "");
  const [hideTrivial, setHideTrivial] = useState(sp.get("hideTrivial") !== "0");
  const [hideClade, setHideClade] = useState(sp.get("hideClade") === "1");
  const [sortBy, setSortBy] = useState(sp.get("sortBy") || "f1");
  const [sortDir, setSortDir] = useState<"asc" | "desc">(sp.get("sortDir") === "asc" ? "asc" : "desc");
  const [page, setPage] = useState(Number(sp.get("page") || "1"));

  const [rows, setRows] = useState<AtlasFeatureCompact[]>([]);
  const [total, setTotal] = useState<number>(32768);
  const [loading, setLoading] = useState(true);
  const [mapCols, setMapCols] = useState<MapColumns | null>(null);
  const [matchedIds, setMatchedIds] = useState<Set<number> | null>(null);
  const [selectedId, setSelectedId] = useState<number>(14459);
  const [selectedRow, setSelectedRow] = useState<AtlasFeatureCompact | null>(null);

  const buildQueryString = useCallback(
    (extra?: Record<string, string>) => {
      const p = new URLSearchParams();
      if (q) p.set("q", q);
      if (preset) p.set("preset", preset);
      if (vstatus) p.set("vstatus", vstatus);
      if (m4) p.set("m4", m4);
      if (scope) p.set("scope", scope);
      if (scale) p.set("scale", scale);
      if (hideTrivial) p.set("hideTrivial", "1");
      if (hideClade) p.set("hideClade", "1");
      p.set("sortBy", sortBy);
      p.set("sortDir", sortDir);
      p.set("page", String(page));
      p.set("pageSize", "200");
      if (extra) {
        Object.entries(extra).forEach(([k, v]) => p.set(k, v));
      }
      return p.toString();
    },
    [q, preset, vstatus, m4, scope, scale, hideTrivial, hideClade, sortBy, sortDir, page]
  );

  // Sync URL parameters for shareability
  useEffect(() => {
    const p = new URLSearchParams();
    if (view !== "table") p.set("view", view);
    if (q) p.set("q", q);
    if (preset) p.set("preset", preset);
    if (vstatus) p.set("vstatus", vstatus);
    if (m4) p.set("m4", m4);
    if (scope) p.set("scope", scope);
    if (scale) p.set("scale", scale);
    if (!hideTrivial) p.set("hideTrivial", "0");
    if (hideClade) p.set("hideClade", "1");
    if (sortBy !== "f1") p.set("sortBy", sortBy);
    if (sortDir !== "desc") p.set("sortDir", sortDir);
    const qs = p.toString();
    router.replace(qs ? `/atlas?${qs}` : "/atlas", { scroll: false });
  }, [view, q, preset, vstatus, m4, scope, scale, hideTrivial, hideClade, sortBy, sortDir, router]);

  // Fetch paginated table rows
  useEffect(() => {
    let alive = true;
    setLoading(true);
    const qs = buildQueryString({ mode: "table" });
    fetch(`/api/features?${qs}`)
      .then((r) => r.json())
      .then((d) => {
        if (!alive) return;
        setRows(d.rows ?? []);
        setTotal(d.total ?? 0);
        setLoading(false);
      })
      .catch(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [buildQueryString]);

  // Lazy-fetch 32,768-cell Canvas columns once when Map view is active
  useEffect(() => {
    if (view !== "map" || mapCols !== null) return;
    fetch("/api/features?mode=map")
      .then((r) => r.json())
      .then((d) => setMapCols(d.columns))
      .catch(() => {});
  }, [view, mapCols]);

  // Highlight active filter matches on the Canvas map
  useEffect(() => {
    if (view !== "map") return;
    const hasFilter = Boolean(q || preset || vstatus || m4 || scope || scale || hideClade);
    if (!hasFilter) {
      setMatchedIds(null);
      return;
    }
    let alive = true;
    const qs = buildQueryString({ mode: "ids" });
    fetch(`/api/features?${qs}`)
      .then((r) => r.json())
      .then((d) => {
        if (alive) setMatchedIds(new Set<number>(d.ids ?? []));
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [view, q, preset, vstatus, m4, scope, scale, hideClade, buildQueryString]);

  // Fetch preview for selectedId on map
  useEffect(() => {
    let alive = true;
    fetch(`/api/features/${selectedId}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d?.summary) setSelectedRow(d.summary);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [selectedId]);

  const parentRef = useRef<HTMLDivElement | null>(null);
  const rowVirtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => 52,
    overscan: 12,
  });

  const toggleSort = (col: string) => {
    setPage(1);
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir(col === "id" || col === "q" || col === "srank" ? "asc" : "desc");
    }
  };

  const resetFilters = () => {
    setQ("");
    setPreset("");
    setVstatus("");
    setM4("");
    setScope("");
    setScale("");
    setHideTrivial(true);
    setHideClade(false);
    setSortBy("f1");
    setSortDir("desc");
    setPage(1);
  };

  const totalPages = Math.max(1, Math.ceil(total / 200));

  const SortHdr = ({ col, label }: { col: string; label: string }) => (
    <button
      type="button"
      onClick={() => toggleSort(col)}
      className="inline-flex items-center gap-1 hover:text-[var(--text-primary)] font-semibold"
    >
      <span>{label}</span>
      {sortBy === col && (sortDir === "desc" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />)}
    </button>
  );

  const exportUrl = useMemo(() => `/api/features?${buildQueryString({ mode: "export" })}`, [buildQueryString]);

  return (
    <div className="space-y-6">
      {/* Header & View Switcher */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Interactive Feature Atlas</h1>
          <p className="text-xs text-[var(--text-secondary)] mt-1">
            All <span className="font-mono font-semibold text-[var(--text-primary)]">32,768</span> features of{" "}
            <span className="font-mono">m2a_s1a10_fullseq_auxk</span> (Layer 6, TopK=32, Seed 137) · Showing{" "}
            <span className="font-mono font-semibold text-[var(--accent)]">{total.toLocaleString()}</span> matching features.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-[var(--border)] bg-[var(--surface)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setView("map")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium ${
                view === "map" ? "bg-[var(--accent)] text-white" : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Grid3X3 className="h-3.5 w-3.5" />
              <span>Dictionary Map</span>
            </button>
            <button
              type="button"
              onClick={() => setView("table")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium ${
                view === "table" ? "bg-[var(--accent)] text-white" : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Table2 className="h-3.5 w-3.5" />
              <span>Feature Table</span>
            </button>
            <button
              type="button"
              onClick={() => setView("gallery")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium ${
                view === "gallery" ? "bg-[var(--accent)] text-white" : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <LayoutGrid className="h-3.5 w-3.5" />
              <span>Curated Gallery</span>
            </button>
          </div>

          <a
            href={exportUrl}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export CSV</span>
          </a>
        </div>
      </div>

      {/* One-Click Quick Filter Presets */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-[var(--text-secondary)] inline-flex items-center gap-1 mr-1">
          <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
          Presets:
        </span>
        {PRESETS.map((p) => {
          const active = preset === p.id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => {
                setPage(1);
                setPreset(active ? "" : p.id);
                if (!active && p.id === "gemini_verified") setSortBy("llm_r");
                if (!active && p.id === "milestone4_tier1") {
                  setSortBy("srank");
                  setSortDir("asc");
                }
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                active
                  ? "bg-[var(--accent)] text-white border-[var(--accent)]"
                  : "bg-[var(--surface)] text-[var(--text-primary)] border-[var(--border)] hover:border-[var(--accent)]"
              }`}
            >
              <span>{p.label}</span>
              <span
                className={`font-mono text-[10px] px-1.5 py-0.2 rounded-full ${
                  active ? "bg-white/20 text-white" : "bg-[var(--surface-subtle)] text-[var(--text-secondary)]"
                }`}
              >
                {p.badge}
              </span>
            </button>
          );
        })}
      </div>

      {/* Filter Toolbar */}
      <div className="atlas-card p-3.5 flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="h-3.5 w-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-tertiary)]" />
          <input
            value={q}
            onChange={(e) => {
              setPage(1);
              setQ(e.target.value);
            }}
            placeholder="Search latent ID (14459), concept (His57, GPCR, IPR001254), LLM label, or peak AA…"
            className="w-full pl-8 pr-3 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] text-xs outline-none focus:border-[var(--accent)]"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <Filter className="h-3.5 w-3.5 text-[var(--text-tertiary)]" />
          <select
            aria-label="Filter by verification status"
            value={vstatus}
            onChange={(e) => {
              setPage(1);
              setVstatus(e.target.value);
            }}
            className="px-2.5 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs"
          >
            <option value="">All Verification States</option>
            <option value="statistically_and_llm_verified">Stat + LLM Verified (12)</option>
            <option value="llm_verified_heldout">LLM Held-Out Verified (239)</option>
            <option value="statistically_verified">Statistically Verified (8,924)</option>
            <option value="provisional_unverified">Provisional LLM (176)</option>
            <option value="unannotated">Unannotated (23,417)</option>
          </select>

          <select
            aria-label="Filter by Milestone 4 tier"
            value={m4}
            onChange={(e) => {
              setPage(1);
              setM4(e.target.value);
            }}
            className="px-2.5 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs"
          >
            <option value="">All Steering Tiers</option>
            <option value="Tier1_prime_steering_candidate">Tier 1 — Prime (447)</option>
            <option value="Tier2_secondary_or_circuit">Tier 2 — Secondary (676)</option>
            <option value="Tier3_observational">Tier 3 — Observational</option>
          </select>

          <select
            aria-label="Filter by spatial scope"
            value={scope}
            onChange={(e) => {
              setPage(1);
              setScope(e.target.value);
            }}
            className="px-2.5 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs"
          >
            <option value="">All Spatial Scopes</option>
            <option value="local_1aa">local_1aa (≤2 tok)</option>
            <option value="local_motif">local_motif (3–15)</option>
            <option value="domain_span">domain_span (16–80)</option>
            <option value="global_sequence">global_sequence</option>
          </select>

          <select
            aria-label="Filter by concept scale"
            value={scale}
            onChange={(e) => {
              setPage(1);
              setScale(e.target.value);
            }}
            className="px-2.5 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs"
          >
            <option value="">All Scales</option>
            <option value="residue">Residue</option>
            <option value="motif">Motif</option>
            <option value="domain">Domain</option>
            <option value="protein_function">Global Function</option>
          </select>

          <label className="inline-flex items-center gap-1.5 px-2 py-1 rounded-lg bg-[var(--surface-subtle)] cursor-pointer">
            <input
              type="checkbox"
              checked={hideTrivial}
              onChange={(e) => {
                setPage(1);
                setHideTrivial(e.target.checked);
              }}
            />
            <span>Hide trivial (53)</span>
          </label>

          <label className="inline-flex items-center gap-1.5 px-2 py-1 rounded-lg bg-[var(--surface-subtle)] cursor-pointer">
            <input
              type="checkbox"
              checked={hideClade}
              onChange={(e) => {
                setPage(1);
                setHideClade(e.target.checked);
              }}
            />
            <span>Hide clade (66)</span>
          </label>

          <button
            type="button"
            onClick={resetFilters}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* VIEW 1: 256×128 Canvas Dictionary Map + Live Selected Inspector */}
      {view === "map" && (
        <div className="grid lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-8">
            <DictionaryCanvasMap
              columns={mapCols}
              matchedIds={matchedIds}
              selectedId={selectedId}
              onSelect={setSelectedId}
            />
          </div>
          <div className="lg:col-span-4 atlas-card p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Target className="h-4 w-4 text-[var(--accent)]" />
                <span className="font-mono text-sm font-semibold">z[{selectedId}]</span>
              </div>
              <Link
                href={`/features/${selectedId}`}
                className="inline-flex items-center gap-1 text-xs font-medium text-[var(--accent)] hover:underline"
              >
                Full Page <ExternalLink className="h-3.5 w-3.5" />
              </Link>
            </div>
            {selectedRow ? (
              <div className="space-y-3 text-xs">
                <div>
                  <div className="text-sm font-semibold text-[var(--text-primary)]">
                    {selectedRow.llm || fmtConceptName(selectedRow.concept)}
                  </div>
                  <div className="mt-1 flex flex-wrap gap-1.5">
                    <span className="px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--accent)] font-mono text-[10.5px]">
                      {fmtVerificationBadge(selectedRow.vstatus).shortLabel}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)] font-mono text-[10.5px]">
                      {fmtMilestone4Tier(selectedRow.m4).shortLabel}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)] font-mono text-[10.5px]">
                      {selectedRow.scope}
                    </span>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="atlas-card-subtle p-2.5">
                    <div className="text-[10px] text-[var(--text-tertiary)]">Discovery CW-F1</div>
                    <div className="text-sm font-semibold">{fmtFixed(selectedRow.f1, 3)}</div>
                  </div>
                  <div className="atlas-card-subtle p-2.5">
                    <div className="text-[10px] text-[var(--text-tertiary)]">BH q-value</div>
                    <div className="text-sm font-semibold">{fmtPValue(selectedRow.q)}</div>
                  </div>
                  <div className="atlas-card-subtle p-2.5">
                    <div className="text-[10px] text-[var(--text-tertiary)]">S1A / S8 / BG</div>
                    <div className="text-xs font-semibold">
                      {fmtPct(selectedRow.s1a, 0)} / {fmtPct(selectedRow.s8, 0)} / {fmtPct(selectedRow.bg, 0)}
                    </div>
                  </div>
                  <div className="atlas-card-subtle p-2.5">
                    <div className="text-[10px] text-[var(--text-tertiary)]">Min 3-Seed Cos</div>
                    <div className="text-sm font-semibold">{fmtFixed(selectedRow.xcos, 3)}</div>
                  </div>
                  <div className="atlas-card-subtle p-2.5">
                    <div className="text-[10px] text-[var(--text-tertiary)]">Ser195 Offset</div>
                    <div className="text-sm font-semibold">{fmtOffset(selectedRow.off_ser)}</div>
                  </div>
                  <div className="atlas-card-subtle p-2.5">
                    <div className="text-[10px] text-[var(--text-tertiary)]">M3B Sim r / F1</div>
                    <div className="text-sm font-semibold">
                      {selectedRow.llm_r != null ? fmtFixed(selectedRow.llm_r, 2) : fmtFixed(selectedRow.m3b_f1, 2)}
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-2 pt-1">
                  <Link
                    href={`/features/${selectedId}`}
                    className="flex-1 text-center px-3 py-2 rounded-xl bg-[var(--accent)] text-white font-medium hover:opacity-92"
                  >
                    Open Feature Detail
                  </Link>
                  <Link
                    href={`/compare?ids=${selectedId},14459`}
                    className="px-3 py-2 rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] font-medium hover:border-[var(--accent)]"
                  >
                    Compare
                  </Link>
                </div>
              </div>
            ) : (
              <div className="text-xs text-[var(--text-secondary)]">Click any cell on the 256×128 grid to inspect.</div>
            )}
          </div>
        </div>
      )}

      {/* VIEW 2: Virtualized Searchable Feature Table */}
      {view === "table" && (
        <div className="atlas-card overflow-hidden">
          <div className="overflow-x-auto">
            <div className="min-w-[1040px]">
              {/* Table Header */}
              <div className="grid grid-cols-[90px_1fr_130px_90px_82px_82px_84px_84px_82px_78px_44px] items-center gap-2 px-4 py-2.5 border-b border-[var(--border)] bg-[var(--surface-subtle)] text-[11px] text-[var(--text-secondary)]">
                <SortHdr col="id" label="Feature" />
                <span>Label / Top Biological Concept</span>
                <span>Verification</span>
                <SortHdr col="srank" label="M4 Tier" />
                <SortHdr col="f1" label="CW-F1" />
                <SortHdr col="m3b_f1" label="M3B F1" />
                <SortHdr col="llm_r" label="LLM r" />
                <SortHdr col="xcos" label="3-Seed Cos" />
                <SortHdr col="s1a" label="S1A / BG" />
                <SortHdr col="or_s1a" label="S1A OR" />
                <span className="text-right">Save</span>
              </div>

              {loading ? (
                <div className="py-16 text-center text-xs text-[var(--text-secondary)]">Loading features…</div>
              ) : rows.length === 0 ? (
                <div className="py-16 text-center space-y-2">
                  <div className="text-sm font-medium">No matching features</div>
                  <p className="text-xs text-[var(--text-secondary)]">Try relaxing filters or resetting active presets.</p>
                  <button
                    type="button"
                    onClick={resetFilters}
                    className="px-3 py-1.5 rounded-xl bg-[var(--accent)] text-white text-xs font-medium"
                  >
                    Clear All Filters
                  </button>
                </div>
              ) : (
                <div ref={parentRef} className="h-[620px] overflow-y-auto relative">
                  <div style={{ height: `${rowVirtualizer.getTotalSize()}px`, position: "relative" }}>
                    {rowVirtualizer.getVirtualItems().map((vi) => {
                      const r = rows[vi.index];
                      const vb = fmtVerificationBadge(r.vstatus);
                      const m4b = fmtMilestone4Tier(r.m4);
                      const bm = isBookmarked(r.id);
                      return (
                        <div
                          key={r.id}
                          style={{
                            position: "absolute",
                            top: 0,
                            left: 0,
                            width: "100%",
                            height: `${vi.size}px`,
                            transform: `translateY(${vi.start}px)`,
                          }}
                          className="grid grid-cols-[90px_1fr_130px_90px_82px_82px_84px_84px_82px_78px_44px] items-center gap-2 px-4 border-b border-[var(--border)] hover:bg-[var(--surface-subtle)]/70 transition-colors text-xs"
                        >
                          <Link
                            href={`/features/${r.id}`}
                            className="font-mono font-semibold text-[var(--accent)] hover:underline"
                          >
                            z[{r.id}]
                          </Link>

                          <Link href={`/features/${r.id}`} className="min-w-0 pr-2">
                            <div className="font-medium text-[var(--text-primary)] truncate">
                              {r.llm || fmtConceptName(r.concept)}
                            </div>
                            <div className="text-[10.5px] font-mono text-[var(--text-secondary)] truncate">
                              {r.scope} · AA:{r.aa || "—"}
                              {r.off_ser != null ? ` · Ser195 ${fmtOffset(r.off_ser)}` : ""}
                              {r.llm ? ` · ${fmtConceptName(r.concept)}` : ""}
                            </div>
                          </Link>

                          <div>
                            <span
                              className={`inline-block px-2 py-0.5 rounded-full text-[10.5px] font-mono border ${
                                vb.tone === "emerald"
                                  ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25"
                                  : vb.tone === "cyan"
                                    ? "bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 border-cyan-500/25"
                                    : vb.tone === "indigo"
                                      ? "bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/25"
                                      : vb.tone === "amber"
                                        ? "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25"
                                        : "bg-[var(--surface-subtle)] text-[var(--text-secondary)] border-[var(--border)]"
                              }`}
                            >
                              {vb.shortLabel}
                            </span>
                          </div>

                          <div className="font-mono text-[11px]">
                            <span
                              className={
                                m4b.tone === "emerald"
                                  ? "text-emerald-600 dark:text-emerald-400 font-semibold"
                                  : m4b.tone === "amber"
                                    ? "text-amber-600 dark:text-amber-400"
                                    : "text-[var(--text-tertiary)]"
                              }
                            >
                              {m4b.shortLabel}
                              {r.srank != null ? ` #${r.srank}` : ""}
                            </span>
                          </div>

                          <div className="font-mono-tabular font-medium">{fmtFixed(r.f1, 3)}</div>
                          <div className="font-mono-tabular text-[var(--text-secondary)]">{fmtFixed(r.m3b_f1, 3)}</div>
                          <div className="font-mono-tabular">
                            {r.llm_r != null ? (
                              <span className={r.llm_r >= 0.4 ? "text-emerald-600 dark:text-emerald-400 font-semibold" : "text-[var(--text-secondary)]"}>
                                {fmtFixed(r.llm_r, 2)}
                              </span>
                            ) : (
                              "—"
                            )}
                          </div>
                          <div className="font-mono-tabular">{fmtFixed(r.xcos, 3)}</div>
                          <div className="font-mono-tabular text-[11px] text-[var(--text-secondary)]">
                            {fmtPct(r.s1a, 0)} / {fmtPct(r.bg, 0)}
                          </div>
                          <div className="font-mono-tabular text-[11px]">{fmtOddsRatio(r.or_s1a)}</div>
                          <div className="flex justify-end">
                            <button
                              type="button"
                              onClick={() => toggleBookmark(r.id)}
                              aria-label={bm ? `Remove z[${r.id}] bookmark` : `Bookmark z[${r.id}]`}
                              className={`p-1 rounded-lg ${
                                bm ? "text-[var(--accent)]" : "text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
                              }`}
                            >
                              <Bookmark className="h-3.5 w-3.5" fill={bm ? "currentColor" : "none"} />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Pagination Footer */}
          <div className="flex items-center justify-between px-4 py-3 border-t border-[var(--border)] bg-[var(--surface-subtle)] text-xs">
            <span className="font-mono text-[var(--text-secondary)]">
              Page {page} of {totalPages} ({total.toLocaleString()} matching features)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="px-3 py-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] disabled:opacity-40"
              >
                Previous
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="px-3 py-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        </div>
      )}

      {/* VIEW 3: Curated Feature Gallery */}
      {view === "gallery" && (
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {curatedGallery.map((f) => {
            const vb = fmtVerificationBadge(f.vstatus);
            return (
              <Link
                key={f.id}
                href={`/features/${f.id}`}
                className="atlas-card p-5 hover:border-[var(--accent)] transition-all space-y-3"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-[var(--accent)]">z[{f.id}]</span>
                  <span className="text-[10.5px] font-mono px-2 py-0.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)]">
                    {vb.shortLabel}
                  </span>
                </div>
                <div className="text-sm font-semibold">{f.llm || fmtConceptName(f.concept)}</div>
                <div className="grid grid-cols-3 gap-2 font-mono text-xs pt-2 border-t border-[var(--border)]">
                  <div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">CW-F1</div>
                    <div className="font-semibold">{fmtFixed(f.f1, 3)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">3-Seed Cos</div>
                    <div className="font-semibold">{fmtFixed(f.xcos, 3)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">Ser195</div>
                    <div className="font-semibold">{fmtOffset(f.off_ser)}</div>
                  </div>
                </div>
              </Link>
            );
          })}
        </div>
      )}
    </div>
  );
}
