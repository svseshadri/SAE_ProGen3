"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Dna, Filter, Search, ShieldCheck } from "lucide-react";
import type { ProteinIndexRow } from "@/lib/schemas";
import { fmtConceptName, fmtFixed } from "@/lib/format";

type ProteinsApiResponse = {
  total: number;
  page: number;
  pageSize: number;
  rows: ProteinIndexRow[];
};

const ROLE_LABELS: Record<string, { label: string; cls: string }> = {
  s1a: {
    label: "S1A Serine Protease",
    cls: "bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 border-indigo-500/20",
  },
  s8: {
    label: "S8 Subtilisin",
    cls: "bg-cyan-500/10 text-cyan-600 dark:text-cyan-400 border-cyan-500/20",
  },
  bg: {
    label: "Background Control",
    cls: "bg-slate-500/10 text-slate-600 dark:text-slate-400 border-slate-500/20",
  },
};

export function ProteinsClient({
  initialRows,
  totalCount,
  countsByRole,
  fullSeqCount,
}: {
  initialRows: ProteinIndexRow[];
  totalCount: number;
  countsByRole: { s1a: number; s8: number; bg: number };
  fullSeqCount: number;
}) {
  const [q, setQ] = useState("");
  const [role, setRole] = useState("all");
  const [split, setSplit] = useState("all");
  const [seqOnly, setSeqOnly] = useState(false);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<ProteinsApiResponse>({
    total: totalCount,
    page: 1,
    pageSize: 50,
    rows: initialRows,
  });

  useEffect(() => {
    const ctrl = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const params = new URLSearchParams({
          page: String(page),
          pageSize: "50",
        });
        if (q.trim()) params.set("q", q.trim());
        if (role !== "all") params.set("role", role);
        if (split !== "all") params.set("split", split);
        if (seqOnly) params.set("seqOnly", "1");
        const res = await fetch(`/api/proteins?${params.toString()}`, { signal: ctrl.signal });
        if (res.ok) {
          const json = (await res.json()) as ProteinsApiResponse;
          setData(json);
        }
      } catch {
        // Ignore aborted fetches
      } finally {
        setLoading(false);
      }
    }, 140);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [q, role, split, seqOnly, page]);

  const totalPages = Math.max(1, Math.ceil(data.total / data.pageSize));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-2 text-xs font-medium text-[var(--accent)]">
            <Dna className="h-3.5 w-3.5" />
            <span>Authorized Non-Reserved Protein Explorer</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight">Evaluated Proteins &amp; Recorded SAE Activations</h1>
          <p className="text-sm text-[var(--text-secondary)] max-w-3xl">
            Browse all <strong className="text-[var(--text-primary)]">{totalCount.toLocaleString()}</strong> non-reserved
            discovery and Milestone 3B prospective proteins with recorded Layer 6{" "}
            <code className="font-mono text-xs">m2a_s1a10_fullseq_auxk</code> (seed 137) activations. Inspect 3D AlphaFold
            structures, UniProt residue annotations, and multi-latent activation heatmaps.
          </p>
        </div>

        <div className="atlas-card px-4 py-3 text-xs space-y-1 max-w-xs">
          <div className="flex items-center gap-1.5 font-semibold text-emerald-600 dark:text-emerald-400">
            <ShieldCheck className="h-3.5 w-3.5" />
            <span>Read-Only · Zero Reserved Leakage</span>
          </div>
          <p className="text-[var(--text-secondary)] leading-relaxed">
            No sequence upload, live inference, or generation is enabled. The 368-protein Gate W reserved cohort is
            strictly excluded.
          </p>
        </div>
      </div>

      {/* Summary KPI strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <button
          type="button"
          onClick={() => {
            setRole("all");
            setPage(1);
          }}
          className={`atlas-card p-4 text-left transition ${role === "all" ? "ring-2 ring-[var(--accent)]" : ""}`}
        >
          <div className="text-xs text-[var(--text-secondary)]">Indexed Proteins</div>
          <div className="text-2xl font-semibold font-mono mt-1">{totalCount.toLocaleString()}</div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">
            {fullSeqCount.toLocaleString()} with full cached sequence
          </div>
        </button>

        <button
          type="button"
          onClick={() => {
            setRole("s1a");
            setPage(1);
          }}
          className={`atlas-card p-4 text-left transition ${role === "s1a" ? "ring-2 ring-indigo-500" : ""}`}
        >
          <div className="text-xs text-[var(--text-secondary)]">S1A Serine Proteases</div>
          <div className="text-2xl font-semibold font-mono mt-1 text-indigo-600 dark:text-indigo-400">
            {countsByRole.s1a.toLocaleString()}
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">Trypsin / chymotrypsin fold</div>
        </button>

        <button
          type="button"
          onClick={() => {
            setRole("s8");
            setPage(1);
          }}
          className={`atlas-card p-4 text-left transition ${role === "s8" ? "ring-2 ring-cyan-500" : ""}`}
        >
          <div className="text-xs text-[var(--text-secondary)]">S8 Subtilisins</div>
          <div className="text-2xl font-semibold font-mono mt-1 text-cyan-600 dark:text-cyan-400">
            {countsByRole.s8.toLocaleString()}
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">Convergent catalytic triad control</div>
        </button>

        <button
          type="button"
          onClick={() => {
            setRole("bg");
            setPage(1);
          }}
          className={`atlas-card p-4 text-left transition ${role === "bg" ? "ring-2 ring-slate-500" : ""}`}
        >
          <div className="text-xs text-[var(--text-secondary)]">Background Controls</div>
          <div className="text-2xl font-semibold font-mono mt-1">{countsByRole.bg.toLocaleString()}</div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">Reviewed length-matched proteins</div>
        </button>
      </div>

      {/* Filter toolbar */}
      <div className="atlas-card p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="h-4 w-4 text-[var(--text-secondary)] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setPage(1);
            }}
            placeholder="Search accession (e.g. Q5U405, P00760), organism, domain, or top latent..."
            className="w-full pl-9 pr-3 py-2 text-sm rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]"
          />
        </div>

        <div className="flex items-center gap-2 text-xs">
          <Filter className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
          <select
            aria-label="Filter by biological role"
            value={role}
            onChange={(e) => {
              setRole(e.target.value);
              setPage(1);
            }}
            className="px-2.5 py-2 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] text-xs"
          >
            <option value="all">All Roles</option>
            <option value="s1a">S1A Serine Protease</option>
            <option value="s8">S8 Subtilisin</option>
            <option value="bg">Background</option>
          </select>

          <select
            aria-label="Filter by evaluation split"
            value={split}
            onChange={(e) => {
              setSplit(e.target.value);
              setPage(1);
            }}
            className="px-2.5 py-2 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] text-xs"
          >
            <option value="all">All Splits</option>
            <option value="discovery">Discovery</option>
            <option value="m3b_heldout">M3B Held-Out (0% overlap)</option>
          </select>

          <label className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={seqOnly}
              onChange={(e) => {
                setSeqOnly(e.target.checked);
                setPage(1);
              }}
              className="accent-[var(--accent)]"
            />
            <span>Full sequence cached</span>
          </label>
        </div>
      </div>

      {/* Results table */}
      <div className="atlas-card overflow-hidden">
        <div className="px-4 py-3 border-b border-[var(--border)] flex items-center justify-between text-xs text-[var(--text-secondary)]">
          <span>
            Showing <strong className="text-[var(--text-primary)]">{data.rows.length}</strong> of{" "}
            <strong className="text-[var(--text-primary)]">{data.total.toLocaleString()}</strong> matching proteins
            {loading ? " · Updating..." : ""}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="px-2.5 py-1 rounded border border-[var(--border)] disabled:opacity-40 hover:bg-[var(--surface-subtle)]"
            >
              Prev
            </button>
            <span className="font-mono">
              Page {page} / {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="px-2.5 py-1 rounded border border-[var(--border)] disabled:opacity-40 hover:bg-[var(--surface-subtle)]"
            >
              Next
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-xs text-[var(--text-secondary)]">
                <th className="py-2.5 px-4 font-medium">Accession</th>
                <th className="py-2.5 px-4 font-medium">Role &amp; Split</th>
                <th className="py-2.5 px-4 font-medium">Organism &amp; Domains</th>
                <th className="py-2.5 px-4 font-medium text-right">Length</th>
                <th className="py-2.5 px-4 font-medium text-right">Active Latents</th>
                <th className="py-2.5 px-4 font-medium">Top Recorded Latent</th>
                <th className="py-2.5 px-4 font-medium text-right">Peak Act</th>
                <th className="py-2.5 px-4 font-medium text-right">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {data.rows.map((p) => {
                const roleMeta = ROLE_LABELS[p.role] ?? {
                  label: p.role,
                  cls: "bg-slate-500/10 text-slate-600 border-slate-500/20",
                };
                return (
                  <tr key={p.accession} className="hover:bg-[var(--surface-subtle)]/60 transition-colors">
                    <td className="py-3 px-4">
                      <Link
                        href={`/proteins/${encodeURIComponent(p.accession)}`}
                        className="font-mono font-semibold text-[var(--accent)] hover:underline"
                      >
                        {p.accession}
                      </Link>
                      {p.entry_name && (
                        <div className="text-[11px] font-mono text-[var(--text-secondary)]">{p.entry_name}</div>
                      )}
                    </td>
                    <td className="py-3 px-4">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={`text-[11px] px-2 py-0.5 rounded-full border font-medium ${roleMeta.cls}`}>
                          {roleMeta.label}
                        </span>
                        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)]">
                          {p.split === "m3b_heldout" ? "M3B Held-Out" : "Discovery"}
                        </span>
                      </div>
                    </td>
                    <td className="py-3 px-4 max-w-[260px]">
                      <div className="text-xs truncate" title={p.organism ?? ""}>
                        {p.organism ?? "—"}
                      </div>
                      {p.domains.length > 0 && (
                        <div className="text-[11px] text-[var(--text-secondary)] truncate mt-0.5">
                          {p.domains.slice(0, 2).join(" · ")}
                        </div>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right font-mono text-xs">
                      {p.seq_len > 0 ? `${p.seq_len} AA` : "—"}
                    </td>
                    <td className="py-3 px-4 text-right font-mono text-xs font-semibold">{p.n_active_latents}</td>
                    <td className="py-3 px-4 max-w-[240px]">
                      {p.top_latent_id != null ? (
                        <Link
                          href={`/features/${p.top_latent_id}`}
                          className="inline-flex items-center gap-1.5 text-xs hover:text-[var(--accent)]"
                        >
                          <span className="font-mono px-1.5 py-0.5 rounded bg-[var(--surface-subtle)] border border-[var(--border)]">
                            z[{p.top_latent_id}]
                          </span>
                          <span className="truncate max-w-[160px] text-[var(--text-secondary)]">
                            {fmtConceptName(p.top_latent_label)}
                          </span>
                        </Link>
                      ) : (
                        <span className="text-xs text-[var(--text-secondary)]">—</span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right font-mono text-xs">{fmtFixed(p.max_activation, 2)}</td>
                    <td className="py-3 px-4 text-right">
                      <Link
                        href={`/proteins/${encodeURIComponent(p.accession)}`}
                        className="inline-flex items-center gap-1 text-xs font-medium text-[var(--accent)] hover:underline"
                      >
                        View
                        <ArrowRight className="h-3 w-3" />
                      </Link>
                    </td>
                  </tr>
                );
              })}
              {data.rows.length === 0 && (
                <tr>
                  <td colSpan={8} className="py-10 text-center text-sm text-[var(--text-secondary)]">
                    No authorized proteins matched the current filter criteria.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
