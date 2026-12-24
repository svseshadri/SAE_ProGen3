"use client";

import React, { useState } from "react";
import Link from "next/link";
import { Box, Download } from "lucide-react";
import type { LatentExemplars } from "@/lib/schemas";

export type ExemplarEntry = LatentExemplars["discovery"]["positives"][number];

function heatBg(act: number, maxAct: number): string {
  if (act <= 0 || maxAct <= 0) return "transparent";
  const t = Math.min(1, act / maxAct);
  if (t > 0.7) return "rgba(99, 91, 255, 0.82)";
  if (t > 0.4) return "rgba(99, 91, 255, 0.45)";
  return "rgba(6, 182, 212, 0.28)";
}

export function SequenceActivationViewer({
  latentId,
  exemplars,
  selectedAccession,
  onSelectExemplar,
}: {
  latentId: number;
  exemplars: LatentExemplars;
  selectedAccession?: string | null;
  onSelectExemplar?: (item: ExemplarEntry) => void;
}) {
  const [split, setSplit] = useState<"discovery" | "heldout_m3b">("discovery");
  const [kind, setKind] = useState<"positives" | "negatives">("positives");
  const [hovered, setHovered] = useState<string | null>(null);

  const items = exemplars[split][kind];
  const maxAct = Math.max(
    0.1,
    ...items.flatMap((it) => it.window.residues.map((r) => r.act))
  );

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(exemplars, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `latent_${latentId}_exemplars.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="atlas-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold">Recorded Per-Residue Activation Windows (±10 AA)</h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Directly recorded ProGen-3 Layer 6 → `m2a_s1a10_seed137` activations on cluster-diverse non-reserved proteins.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setSplit("discovery")}
              className={`px-2.5 py-1 rounded-lg font-medium ${split === "discovery" ? "bg-[var(--surface)] text-[var(--text-primary)] shadow-sm" : "text-[var(--text-secondary)]"}`}
            >
              Discovery ({exemplars.discovery.positives.length}+ / {exemplars.discovery.negatives.length}-)
            </button>
            <button
              type="button"
              onClick={() => setSplit("heldout_m3b")}
              className={`px-2.5 py-1 rounded-lg font-medium ${split === "heldout_m3b" ? "bg-[var(--surface)] text-[var(--text-primary)] shadow-sm" : "text-[var(--text-secondary)]"}`}
            >
              M3B Held-Out ({exemplars.heldout_m3b.positives.length}+ / {exemplars.heldout_m3b.negatives.length}-)
            </button>
          </div>

          <div className="inline-flex rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setKind("positives")}
              className={`px-2.5 py-1 rounded-lg font-medium ${kind === "positives" ? "bg-[var(--surface)] text-[var(--accent)] shadow-sm" : "text-[var(--text-secondary)]"}`}
            >
              Top Activating
            </button>
            <button
              type="button"
              onClick={() => setKind("negatives")}
              className={`px-2.5 py-1 rounded-lg font-medium ${kind === "negatives" ? "bg-[var(--surface)] text-[var(--text-primary)] shadow-sm" : "text-[var(--text-secondary)]"}`}
            >
              Silent Hard Negatives (z = 0)
            </button>
          </div>

          <button
            type="button"
            onClick={exportJson}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[var(--border)] text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>JSON</span>
          </button>
        </div>
      </div>

      {/* Activation scale legend + hover bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs px-3 py-2 rounded-xl bg-[var(--surface-subtle)] border border-[var(--border)]">
        <span className="font-mono text-[var(--text-primary)]">
          {hovered || "Hover any residue tile to inspect exact 1-indexed position & activation"}
        </span>
        <div className="flex items-center gap-2 text-[11px] font-mono text-[var(--text-secondary)]">
          <span>0.00</span>
          <div className="h-2.5 w-24 rounded-full bg-gradient-to-r from-[#E4E7EC] via-[#06B6D4] to-[#635BFF]" />
          <span>{maxAct.toFixed(2)}</span>
        </div>
      </div>

      {items.length === 0 ? (
        <div className="py-8 text-center text-xs text-[var(--text-secondary)]">
          No recorded {kind} exemplars in the {split} split for this latent.
        </div>
      ) : (
        <div className="space-y-2.5">
          {items.map((it, idx) => {
            const isSelected3D = selectedAccession === it.accession;
            const canSelect3D = Boolean(onSelectExemplar && kind === "positives");
            return (
            <div
              key={`${it.accession}-${idx}`}
              onClick={canSelect3D ? () => onSelectExemplar?.(it) : undefined}
              className={`rounded-xl border p-3 space-y-2 transition ${
                isSelected3D
                  ? "border-[var(--accent)] bg-[var(--accent-soft)]/40 ring-1 ring-[var(--accent)]/40"
                  : "border-[var(--border)] bg-[var(--surface)]"
              } ${canSelect3D ? "cursor-pointer hover:border-[var(--accent)]/70" : ""}`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2 min-w-0">
                  <Link
                    href={`/proteins/${it.accession}`}
                    onClick={(e) => e.stopPropagation()}
                    className="font-mono font-semibold text-[var(--accent)] hover:underline"
                  >
                    {it.accession}
                  </Link>
                  <span className="px-1.5 py-0.5 rounded bg-[var(--surface-subtle)] font-mono text-[10.5px] uppercase text-[var(--text-secondary)]">
                    {it.role}
                  </span>
                  <span className="text-[var(--text-secondary)] truncate">{it.context}</span>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {canSelect3D && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectExemplar?.(it);
                      }}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10.5px] font-medium transition ${
                        isSelected3D
                          ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                          : "border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      <Box className="h-3 w-3" />
                      <span>{isSelected3D ? "Loaded in 3D" : "Load in 3D"}</span>
                    </button>
                  )}
                  <div className="font-mono text-[11px] text-[var(--text-secondary)]">
                    pos {it.peak_pos_1idx ?? "—"}/{it.seq_len ?? "—"} · max{" "}
                    <span className="text-[var(--text-primary)] font-semibold">
                      {it.peak_act != null ? it.peak_act.toFixed(2) : "0.00"}
                    </span>
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto pb-1">
                <div className="inline-flex items-center gap-0.5 font-mono text-xs">
                  <span className="text-[10px] text-[var(--text-tertiary)] mr-1.5 w-8 text-right">
                    {it.window.start_1idx}
                  </span>
                  {it.window.residues.map((res) => {
                    const bg = heatBg(res.act, maxAct);
                    const high = res.act > maxAct * 0.65;
                    return (
                      <span
                        key={res.pos}
                        onMouseEnter={() =>
                          setHovered(`${it.accession} · ${res.aa}${res.pos} · activation z = ${res.act.toFixed(3)}`)
                        }
                        onMouseLeave={() => setHovered(null)}
                        style={{ backgroundColor: bg }}
                        className={`inline-flex flex-col items-center justify-center w-6 h-7 rounded cursor-crosshair transition-transform hover:scale-110 ${
                          high ? "text-white font-bold" : "text-[var(--text-primary)]"
                        }`}
                      >
                        <span className="leading-none">{res.aa}</span>
                        {res.act > 0 && (
                          <span className={`text-[8px] leading-none mt-0.5 ${high ? "text-white/90" : "text-[var(--text-secondary)]"}`}>
                            {res.act.toFixed(1)}
                          </span>
                        )}
                      </span>
                    );
                  })}
                  <span className="text-[10px] text-[var(--text-tertiary)] ml-1.5">{it.window.end_1idx}</span>
                </div>
              </div>
            </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
