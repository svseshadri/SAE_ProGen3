"use client";

import React, { useMemo, useState } from "react";
import { Check, Copy } from "lucide-react";
import {
  computeSequenceAlignmentDiff,
  formatPlainTextAlignmentDiff,
  type SequenceLandmark,
} from "@/lib/sequence-alignment-diff";

export type MotifSpan = {
  label: string;
  start1Idx: number;
  end1Idx: number;
};

export function SequenceAlignmentDiff({
  refLabel,
  steeredLabel,
  refSeq,
  steeredSeq,
  windowStart,
  windowEnd,
  landmarks,
  motifSpans = [],
}: {
  refLabel: string;
  steeredLabel: string;
  refSeq: string;
  steeredSeq: string;
  windowStart: number;
  windowEnd: number;
  landmarks: SequenceLandmark[];
  motifSpans?: MotifSpan[];
}) {
  const [copied, setCopied] = useState(false);

  const diff = useMemo(
    () => computeSequenceAlignmentDiff(refSeq, steeredSeq, windowStart, landmarks),
    [refSeq, steeredSeq, windowStart, landmarks]
  );

  const handleCopy = async () => {
    const text = formatPlainTextAlignmentDiff(diff, refLabel, steeredLabel, windowStart, windowEnd);
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable in non-secure context; ignore gracefully
    }
  };

  if (diff.nTotal === 0) return null;

  const chipStyle = (role: "target" | "collateral" | "motif") => {
    if (role === "target") {
      return "bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35";
    }
    if (role === "collateral") {
      return "bg-rose-500/15 text-rose-800 dark:text-rose-300 border-rose-500/35";
    }
    return "bg-indigo-500/15 text-indigo-800 dark:text-indigo-300 border-indigo-500/35";
  };

  const motifLabelAt = (pos1: number): string | null => {
    for (const ms of motifSpans) {
      if (pos1 >= ms.start1Idx && pos1 <= ms.end1Idx) return ms.label;
    }
    return null;
  };

  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3.5 space-y-3">
      {/* Header Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
            Sequence Alignment Diff
          </span>
          <span className="text-[var(--text-secondary)]">
            <strong className="text-[var(--text-primary)]">{refLabel}</strong> vs.{" "}
            <strong className="text-[var(--text-primary)]">{steeredLabel}</strong>
          </span>
          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
            Window pos {windowStart}–{windowEnd} ({diff.nTotal} AA)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="px-2 py-0.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 font-mono text-[11px] font-medium">
            {diff.identityPct.toFixed(1)}% ID
          </span>
          <span className="px-2 py-0.5 rounded-full border border-[var(--border)] bg-[var(--surface-2)] text-[var(--text-primary)] font-mono text-[11px]">
            {diff.nSubstitutions} {diff.nSubstitutions === 1 ? "mut" : "muts"}
            {diff.nIndels > 0 ? ` · ${diff.nIndels} indel` : ""}
          </span>

          {diff.keyMutations.map((km) => (
            <span
              key={`${km.pos1Idx}-${km.chip}`}
              title={`${km.fullName} (pos ${km.pos1Idx}): ${km.refAA} → ${km.steeredAA}`}
              className={`px-2 py-0.5 rounded-full border font-mono text-[11px] font-semibold ${chipStyle(km.role)}`}
            >
              {km.chip}
            </span>
          ))}

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-lg border border-[var(--border)] bg-[var(--surface-2)]/70 hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] transition-colors"
          >
            {copied ? <Check className="h-3 w-3 text-emerald-500" /> : <Copy className="h-3 w-3" />}
            {copied ? "Copied" : "Copy Window Diff"}
          </button>
        </div>
      </div>

      {/* 3-Row (+ Landmark Track) Monospaced Alignment */}
      <div className="overflow-x-auto pb-1">
        <div className="inline-flex items-stretch gap-2 min-w-full">
          {/* Left row labels */}
          <div className="flex flex-col justify-end shrink-0 pr-2 border-r border-[var(--border)]/70 font-mono text-[10.5px] text-[var(--text-muted)] select-none">
            <div className="h-7 flex items-end pb-1">Sites</div>
            <div className="h-6 flex items-center text-[var(--text-secondary)] font-medium">Ref</div>
            <div className="h-4 flex items-center" />
            <div className="h-6 flex items-center text-[var(--text-primary)] font-medium">Steered</div>
          </div>

          {/* Per-column alignment grid */}
          <div className="flex items-stretch gap-[2px]">
            {diff.columns.map((col) => {
              const lm = col.landmark;
              const inMotif = motifLabelAt(col.pos1Idx);
              const tipParts = [
                `pos ${col.pos1Idx}${lm ? ` (${lm.fullName})` : inMotif ? ` (${inMotif})` : ""}`,
                col.isIdentical
                  ? `${col.refAA} (conserved)`
                  : `${col.refAA} → ${col.steeredAA}`,
              ];
              const tooltip = tipParts.join(": ");

              let steeredPillClass = "text-[var(--text-muted)]";
              if (!col.isIdentical) {
                if (lm?.role === "target") {
                  steeredPillClass =
                    "bg-amber-500/20 text-amber-900 dark:text-amber-200 ring-1 ring-amber-500/50 font-bold";
                } else if (lm?.role === "collateral") {
                  steeredPillClass =
                    "bg-rose-500/20 text-rose-900 dark:text-rose-200 ring-1 ring-rose-500/50 font-bold";
                } else {
                  steeredPillClass =
                    "bg-indigo-500/18 text-indigo-900 dark:text-indigo-200 ring-1 ring-indigo-500/40 font-semibold";
                }
              }

              const tickColor =
                lm?.role === "target"
                  ? "text-amber-600 dark:text-amber-400"
                  : lm?.role === "collateral"
                    ? "text-rose-600 dark:text-rose-400"
                    : "text-sky-600 dark:text-sky-400";

              return (
                <div
                  key={col.colIdx}
                  title={tooltip}
                  className={`flex flex-col items-center w-[22px] rounded transition-colors hover:bg-[var(--surface-2)]/80 ${
                    inMotif ? "bg-[var(--surface-2)]/35" : ""
                  }`}
                >
                  {/* Landmark Tick Row */}
                  <div className="h-7 flex flex-col items-center justify-end pb-0.5 leading-none">
                    {lm ? (
                      <>
                        <span className={`font-mono text-[8.5px] font-semibold tracking-tighter ${tickColor}`}>
                          {lm.shortLabel}
                        </span>
                        <span className={`w-1 h-1 rounded-full mt-0.5 ${
                          lm.role === "target"
                            ? "bg-amber-500"
                            : lm.role === "collateral"
                              ? "bg-rose-500"
                              : "bg-sky-500"
                        }`} />
                      </>
                    ) : inMotif ? (
                      <span className="w-full h-[2px] bg-sky-500/40 rounded-full mb-0.5" />
                    ) : null}
                  </div>

                  {/* Ref Row */}
                  <div className="h-6 w-full flex items-center justify-center font-mono text-xs text-[var(--text-secondary)]">
                    {col.refAA}
                  </div>

                  {/* Match Row */}
                  <div
                    className={`h-4 w-full flex items-center justify-center font-mono text-[11px] leading-none ${
                      col.isIdentical
                        ? "text-[var(--text-muted)]/60"
                        : col.isIndel
                          ? "text-rose-500 font-bold"
                          : "text-amber-600 dark:text-amber-400 font-bold"
                    }`}
                  >
                    {col.matchChar}
                  </div>

                  {/* Steered Row */}
                  <div
                    className={`h-6 w-full flex items-center justify-center font-mono text-xs rounded ${steeredPillClass}`}
                  >
                    {col.steeredAA}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {motifSpans.length > 0 && (
        <div className="flex flex-wrap items-center gap-3 text-[10.5px] text-[var(--text-muted)] font-mono">
          {motifSpans.map((ms) => (
            <span key={ms.label} className="inline-flex items-center gap-1">
              <span className="w-3 h-[2px] bg-sky-500/60 inline-block rounded" />
              {ms.label} ({ms.start1Idx}–{ms.end1Idx})
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
