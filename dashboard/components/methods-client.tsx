"use client";

import React, { useMemo, useState } from "react";
import { BookOpen, CheckCircle2, Database, FileWarning, Search, ShieldCheck } from "lucide-react";
import { GLOSSARY_ENTRIES, type GlossaryEntry } from "@/lib/glossary-data";
import type { DataSourceManifest } from "@/lib/schemas";

const CATEGORIES: Array<"All" | GlossaryEntry["category"]> = [
  "All",
  "Architecture",
  "Behavioral Fidelity",
  "Dictionary Quality",
  "Statistical Validation",
  "Interpretability",
];

function fmtBytes(n: number | null): string {
  if (n == null || !Number.isFinite(n)) return "—";
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

export function MethodsClient({
  manifest,
  unavailableArtifacts,
}: {
  manifest: DataSourceManifest | null;
  unavailableArtifacts: Array<{ item: string; status: string; explanation: string }>;
}) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<"All" | GlossaryEntry["category"]>("All");
  const [detailLevel, setDetailLevel] = useState<"all" | "intuition" | "formal" | "project">("all");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return GLOSSARY_ENTRIES.filter((entry) => {
      if (category !== "All" && entry.category !== category) return false;
      if (!q) return true;
      return (
        entry.term.toLowerCase().includes(q) ||
        entry.id.toLowerCase().includes(q) ||
        entry.intuition.toLowerCase().includes(q) ||
        entry.formal.toLowerCase().includes(q) ||
        entry.projectContext.toLowerCase().includes(q)
      );
    });
  }, [query, category]);

  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div className="space-y-1.5">
        <div className="inline-flex items-center gap-2 text-xs font-medium text-[var(--accent)]">
          <BookOpen className="h-3.5 w-3.5" />
          <span>Methods, Scientific Glossary &amp; Artifact Provenance</span>
        </div>
        <h1 className="text-2xl font-semibold tracking-tight">Methodology &amp; Three-Level Glossary</h1>
        <p className="text-sm text-[var(--text-secondary)] max-w-3xl">
          Every metric and technical term across the ProGen-3 Feature Atlas is defined at three complementary depth
          levels—plain-English intuition for experimental biologists, formal mathematical notation, and exact ProGen-3
          112M Layer 6 project context—followed by the complete SHA-256 data-source provenance manifest.
        </p>
      </div>

      {/* Glossary Controls */}
      <div className="atlas-card p-4 space-y-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-[220px]">
            <Search className="h-4 w-4 text-[var(--text-secondary)] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter 33 glossary terms (e.g. AuxK, Kish, Gate W, Benjamini-Hochberg, Ser195)..."
              className="w-full pl-9 pr-3 py-2 text-sm rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]"
            />
          </div>

          <div className="flex items-center gap-1 rounded-lg bg-[var(--surface-subtle)] p-1 border border-[var(--border)] text-xs">
            {(
              [
                ["all", "All 3 Levels"],
                ["intuition", "Biologist"],
                ["formal", "Formal Math"],
                ["project", "Project Context"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setDetailLevel(k)}
                className={`px-2.5 py-1 rounded-md transition ${
                  detailLevel === k
                    ? "bg-[var(--surface)] font-medium shadow-xs text-[var(--text-primary)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategory(cat)}
              className={`px-2.5 py-1 rounded-full text-xs border transition ${
                category === cat
                  ? "bg-[var(--accent)] text-white border-[var(--accent)]"
                  : "bg-[var(--surface-subtle)] text-[var(--text-secondary)] border-[var(--border)] hover:text-[var(--text-primary)]"
              }`}
            >
              {cat}
            </button>
          ))}
          <span className="ml-auto text-xs text-[var(--text-secondary)] font-mono">
            {filtered.length} / {GLOSSARY_ENTRIES.length} terms
          </span>
        </div>
      </div>

      {/* Glossary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {filtered.map((entry) => (
          <article
            key={entry.id}
            id={entry.id}
            className="atlas-card p-5 space-y-3 scroll-mt-24 target:ring-2 target:ring-[var(--accent)]"
          >
            <div className="flex items-start justify-between gap-2">
              <h2 className="text-base font-semibold">{entry.term}</h2>
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)] shrink-0">
                {entry.category}
              </span>
            </div>

            {(detailLevel === "all" || detailLevel === "intuition") && (
              <div className="space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wide text-emerald-600 dark:text-emerald-400">
                  Plain-English Intuition
                </div>
                <p className="text-xs text-[var(--text-primary)] leading-relaxed">{entry.intuition}</p>
              </div>
            )}

            {(detailLevel === "all" || detailLevel === "formal") && (
              <div className="space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wide text-indigo-600 dark:text-indigo-400">
                  Formal Definition
                </div>
                <p className="text-xs font-mono bg-[var(--surface-subtle)] border border-[var(--border)] rounded-lg p-2.5 leading-relaxed">
                  {entry.formal}
                </p>
              </div>
            )}

            {(detailLevel === "all" || detailLevel === "project") && (
              <div className="space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wide text-cyan-600 dark:text-cyan-400">
                  ProGen-3 Project Context
                </div>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed">{entry.projectContext}</p>
              </div>
            )}
          </article>
        ))}
      </div>

      {/* Unavailable Artifacts & Methodological Boundaries */}
      <section className="atlas-card p-6 space-y-4">
        <div className="flex items-center gap-2">
          <FileWarning className="h-4 w-4 text-amber-500" />
          <h2 className="text-base font-semibold">Unavailable Artifacts &amp; Experimental Boundaries</h2>
        </div>
        <p className="text-xs text-[var(--text-secondary)]">
          This dashboard never fabricates missing data, never infers causal results from observational metrics, and
          never accesses restricted reserved-cohort records.
        </p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {unavailableArtifacts.map((u) => (
            <div
              key={u.item}
              className="p-3.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] space-y-1"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold">{u.item}</span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/25">
                  {u.status}
                </span>
              </div>
              <p className="text-xs text-[var(--text-secondary)] leading-relaxed">{u.explanation}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Complete Data-Source Provenance Manifest */}
      <section id="provenance" className="atlas-card overflow-hidden scroll-mt-24">
        <div className="p-5 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-[var(--accent)]" />
              <h2 className="text-base font-semibold">Data-Source Provenance Manifest</h2>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              Every number plotted in this application traces directly to these{" "}
              <strong className="text-[var(--text-primary)]">{manifest?.n_sources ?? 0}</strong> repository-verified
              canonical and local non-reserved files.
            </p>
          </div>
          {manifest && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20 font-medium">
                <ShieldCheck className="h-3.5 w-3.5" />
                reserved_cohort_opened: {String(manifest.reserved_cohort_opened)}
              </span>
              <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                Built {manifest.generated_utc}
              </span>
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[var(--text-secondary)]">
                <th className="py-2.5 px-4 font-medium">Source Path</th>
                <th className="py-2.5 px-4 font-medium">Experiment</th>
                <th className="py-2.5 px-4 font-medium">Checkpoint / Seed</th>
                <th className="py-2.5 px-4 font-medium">Cohort</th>
                <th className="py-2.5 px-4 font-medium text-right">Size</th>
                <th className="py-2.5 px-4 font-medium">SHA-256 (prefix)</th>
                <th className="py-2.5 px-4 font-medium text-center">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {(manifest?.sources ?? []).map((src) => (
                <tr key={src.path} className="hover:bg-[var(--surface-subtle)]/60">
                  <td className="py-2.5 px-4 font-mono text-[11px] max-w-[300px] break-all">{src.path}</td>
                  <td className="py-2.5 px-4">{src.experiment}</td>
                  <td className="py-2.5 px-4 font-mono text-[11px]">
                    <div>{src.checkpoint}</div>
                    <div className="text-[var(--text-secondary)]">seed: {src.seed}</div>
                  </td>
                  <td className="py-2.5 px-4 text-[var(--text-secondary)]">{src.cohort}</td>
                  <td className="py-2.5 px-4 text-right font-mono">{fmtBytes(src.size_bytes)}</td>
                  <td className="py-2.5 px-4 font-mono text-[11px] text-[var(--text-secondary)]">
                    {src.sha256 ? src.sha256.slice(0, 14) : "—"}
                  </td>
                  <td className="py-2.5 px-4 text-center">
                    {src.available ? (
                      <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400 font-medium">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        OK
                      </span>
                    ) : (
                      <span className="text-amber-600 font-medium">Missing</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
