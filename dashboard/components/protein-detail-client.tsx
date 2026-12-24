"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ExternalLink, Info, Layers, Sparkles } from "lucide-react";
import type { ProteinDetail } from "@/lib/schemas";
import { Mol3DViewer, type ResidueHighlight } from "@/components/mol3d-viewer";
import { fmtConceptName, fmtFixed, fmtVerificationBadge } from "@/lib/format";

const ANNOTATION_TONES: Record<string, string> = {
  "Active site": "bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/30",
  "Binding site": "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30",
  "Disulfide bond": "bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border-cyan-500/30",
  Domain: "bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border-indigo-500/30",
  "Signal peptide": "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
};

export function ProteinDetailClient({ protein }: { protein: ProteinDetail }) {
  const [selectedLatent, setSelectedLatent] = useState<number | "all">(
    protein.activations.length > 0 ? protein.activations[0].latent_id : "all"
  );
  const [hoveredRes, setHoveredRes] = useState<number | null>(null);

  const activeHits = useMemo(() => {
    if (selectedLatent === "all") return protein.activations;
    return protein.activations.filter((a) => a.latent_id === selectedLatent);
  }, [protein.activations, selectedLatent]);

  // Build 3D residue highlights from selected or combined recorded windows
  const highlights: ResidueHighlight[] = useMemo(() => {
    const byPos = new Map<number, number>();
    for (const hit of activeHits) {
      for (const tok of hit.window.residues) {
        if (tok.act > 0) {
          byPos.set(tok.pos, Math.max(byPos.get(tok.pos) ?? 0, tok.act));
        }
      }
      if (hit.peak_pos_1idx != null && hit.peak_act != null) {
        byPos.set(hit.peak_pos_1idx, Math.max(byPos.get(hit.peak_pos_1idx) ?? 0, hit.peak_act));
      }
    }
    return Array.from(byPos.entries()).map(([pos, act]) => ({ pos, act }));
  }, [activeHits]);

  // Map annotations by residue for quick tooltip context
  const annotationByPos = useMemo(() => {
    const map = new Map<number, string[]>();
    for (const ann of protein.annotations) {
      for (let p = ann.start; p <= Math.min(ann.end, ann.start + 400); p += 1) {
        const arr = map.get(p) ?? [];
        arr.push(`${ann.kind}: ${ann.label}`);
        map.set(p, arr);
      }
    }
    return map;
  }, [protein.annotations]);

  const compareUrl = useMemo(() => {
    const ids = protein.activations.slice(0, 4).map((a) => a.latent_id);
    return ids.length >= 2 ? `/compare?ids=${ids.join(",")}` : null;
  }, [protein.activations]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/proteins"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Protein Explorer
        </Link>
        <div className="flex items-center gap-2">
          {compareUrl && (
            <Link
              href={compareUrl}
              className="px-3 py-1.5 text-xs font-medium rounded-lg border border-[var(--border)] bg-[var(--surface)] hover:bg-[var(--surface-subtle)]"
            >
              Compare Top {Math.min(4, protein.activations.length)} Latents
            </Link>
          )}
          <a
            href={`https://www.uniprot.org/uniprotkb/${encodeURIComponent(protein.accession)}`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-lg border border-[var(--border)] bg-[var(--surface)] hover:bg-[var(--surface-subtle)]"
          >
            UniProtKB
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </div>

      {/* Header */}
      <div className="atlas-card p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-2xl font-semibold font-mono tracking-tight">{protein.accession}</h1>
              {protein.entry_name && (
                <span className="font-mono text-xs px-2 py-0.5 rounded bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)]">
                  {protein.entry_name}
                </span>
              )}
              <span className="text-xs px-2.5 py-0.5 rounded-full bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 border border-indigo-500/20 font-medium uppercase">
                {protein.role}
              </span>
              <span className="text-xs px-2.5 py-0.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)]">
                {protein.split === "m3b_heldout" ? "M3B Prospective Held-Out (0% overlap)" : "Discovery Split"}
              </span>
              {protein.reviewed && (
                <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
                  Reviewed Swiss-Prot
                </span>
              )}
            </div>
            <p className="text-sm text-[var(--text-secondary)]">
              {protein.organism ?? "Organism metadata unavailable"}
              {protein.ec_number ? ` · EC ${protein.ec_number}` : ""}
              {protein.seq_len > 0 ? ` · ${protein.seq_len} residues` : ""}
            </p>
            {protein.lineage && (
              <p className="text-xs text-[var(--text-secondary)] line-clamp-1">{protein.lineage}</p>
            )}
          </div>

          <div className="flex items-center gap-4 text-right">
            <div>
              <div className="text-[11px] text-[var(--text-secondary)]">Recorded Active Latents</div>
              <div className="text-xl font-semibold font-mono">{protein.activations.length}</div>
            </div>
            <div>
              <div className="text-[11px] text-[var(--text-secondary)]">UniProt Features</div>
              <div className="text-xl font-semibold font-mono">{protein.annotations.length}</div>
            </div>
          </div>
        </div>

        {/* UniProt annotations strip */}
        {protein.annotations.length > 0 && (
          <div className="pt-3 border-t border-[var(--border)] space-y-2">
            <div className="text-xs font-medium text-[var(--text-secondary)]">
              Recorded UniProtKB Structural &amp; Functional Annotations
            </div>
            <div className="flex flex-wrap gap-1.5">
              {protein.annotations.slice(0, 18).map((ann, idx) => (
                <span
                  key={`${ann.kind}-${ann.start}-${ann.end}-${idx}`}
                  className={`text-[11px] px-2 py-0.5 rounded-md border font-mono ${
                    ANNOTATION_TONES[ann.kind] ??
                    "bg-[var(--surface-subtle)] text-[var(--text-secondary)] border-[var(--border)]"
                  }`}
                >
                  {ann.kind} {ann.start === ann.end ? ann.start : `${ann.start}–${ann.end}`}
                  {ann.label ? `: ${ann.label}` : ""}
                </span>
              ))}
              {protein.annotations.length > 18 && (
                <span className="text-[11px] text-[var(--text-secondary)] px-2 py-0.5">
                  +{protein.annotations.length - 18} more
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* 3D Structure + Latent selector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold flex items-center gap-1.5">
              <Layers className="h-4 w-4 text-[var(--accent)]" />
              3D AlphaFold Structure Mapped with Recorded SAE Activations
            </h2>
            <select
              aria-label="Select latent overlay for 3D structure"
              value={String(selectedLatent)}
              onChange={(e) =>
                setSelectedLatent(e.target.value === "all" ? "all" : Number(e.target.value))
              }
              className="text-xs px-2.5 py-1.5 rounded-lg bg-[var(--surface)] border border-[var(--border)]"
            >
              <option value="all">Combined overlay ({protein.activations.length} latents)</option>
              {protein.activations.map((a) => (
                <option key={a.latent_id} value={a.latent_id}>
                  z[{a.latent_id}] — {fmtConceptName(a.label)} (peak {fmtFixed(a.peak_act, 2)})
                </option>
              ))}
            </select>
          </div>

          <Mol3DViewer
            accession={protein.accession}
            pdbUrl={protein.alphafold_pdb_url}
            highlights={highlights}
            height={400}
            onHoverResidue={setHoveredRes}
          />
          {hoveredRes != null && (
            <div className="text-xs px-3 py-2 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono font-semibold">Hovered Residue: {hoveredRes}</span>
              <span className="text-[var(--text-secondary)]">
                {annotationByPos.get(hoveredRes)?.slice(0, 2).join(" · ") ?? "No overlapping UniProt site annotation"}
              </span>
            </div>
          )}
        </div>

        {/* Recorded Active Latents List */}
        <div className="lg:col-span-5 atlas-card p-5 flex flex-col max-h-[460px]">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold flex items-center gap-1.5">
              <Sparkles className="h-4 w-4 text-[var(--accent)]" />
              Active Latents ({protein.activations.length})
            </h2>
            <span className="text-[11px] text-[var(--text-secondary)]">Click to isolate in 3D</span>
          </div>
          <div className="overflow-y-auto space-y-2 pr-1 flex-1">
            {protein.activations.map((hit) => {
              const badge = fmtVerificationBadge(hit.vstatus);
              const active = selectedLatent === hit.latent_id;
              return (
                <div
                  key={hit.latent_id}
                  onClick={() => setSelectedLatent(hit.latent_id)}
                  className={`p-3 rounded-lg border cursor-pointer transition ${
                    active
                      ? "border-[var(--accent)] bg-[var(--accent)]/5"
                      : "border-[var(--border)] hover:bg-[var(--surface-subtle)]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="font-mono text-xs font-semibold text-[var(--accent)]">z[{hit.latent_id}]</span>
                      <span className="text-xs font-medium truncate">{fmtConceptName(hit.label)}</span>
                    </div>
                    <Link
                      href={`/features/${hit.latent_id}`}
                      onClick={(e) => e.stopPropagation()}
                      className="text-[11px] text-[var(--accent)] hover:underline shrink-0"
                    >
                      Feature →
                    </Link>
                  </div>
                  <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)] font-mono">
                    <span>
                      Peak: {hit.peak_aa ?? "?"}
                      {hit.peak_pos_1idx ?? "?"} ({fmtFixed(hit.peak_act, 2)})
                    </span>
                    <span>
                      {hit.scope} · {badge.shortLabel}
                    </span>
                  </div>
                </div>
              );
            })}
            {protein.activations.length === 0 && (
              <div className="text-xs text-[var(--text-secondary)] py-6 text-center">
                No curated Stage 2 exemplar activation windows recorded for this protein.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Multi-Latent Residue Activation Heatmap / Windows */}
      <div className="atlas-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold">Recorded Residue-Level Activation Windows</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Exact per-residue activation intensities from saved Stage 2 exemplar windows on{" "}
              <code className="font-mono">m2a_s1a10_fullseq_auxk</code> (seed 137). Hover any residue to inspect
              position, intensity, and overlapping UniProt annotations.
            </p>
          </div>
        </div>

        <div className="space-y-3">
          {protein.activations.map((hit) => {
            const maxAct = Math.max(
              0.001,
              ...hit.window.residues.map((r) => r.act),
              hit.peak_act ?? 0.001
            );
            return (
              <div
                key={`win-${hit.latent_id}`}
                className="p-3.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <Link
                      href={`/features/${hit.latent_id}`}
                      className="font-mono font-semibold text-[var(--accent)] hover:underline"
                    >
                      z[{hit.latent_id}]
                    </Link>
                    <span className="font-medium">{fmtConceptName(hit.label)}</span>
                  </div>
                  <div className="font-mono text-[11px] text-[var(--text-secondary)]">
                    Window {hit.window.start_1idx}–{hit.window.end_1idx} · Peak {hit.peak_aa ?? ""}
                    {hit.peak_pos_1idx ?? ""} = {fmtFixed(hit.peak_act, 2)}
                  </div>
                </div>

                <div className="flex flex-wrap gap-0.5 font-mono text-xs">
                  {hit.window.residues.map((tok) => {
                    const norm = Math.min(1, Math.max(0, tok.act / maxAct));
                    const isHovered = hoveredRes === tok.pos;
                    const anns = annotationByPos.get(tok.pos);
                    const bg =
                      tok.act <= 0
                        ? "transparent"
                        : norm > 0.7
                          ? "rgba(99, 91, 255, 0.85)"
                          : norm > 0.35
                            ? "rgba(6, 182, 212, 0.55)"
                            : "rgba(16, 185, 129, 0.35)";
                    const fg = tok.act > 0 && norm > 0.65 ? "#FFFFFF" : "var(--text-primary)";
                    return (
                      <span
                        key={`${hit.latent_id}-${tok.pos}`}
                        onMouseEnter={() => setHoveredRes(tok.pos)}
                        onMouseLeave={() => setHoveredRes(null)}
                        title={`${tok.aa}${tok.pos} · z[${hit.latent_id}] = ${tok.act.toFixed(3)}${
                          anns ? ` · ${anns.join("; ")}` : ""
                        }`}
                        style={{ backgroundColor: bg, color: fg }}
                        className={`w-6 h-7 inline-flex flex-col items-center justify-center rounded border text-[11px] cursor-default transition ${
                          isHovered
                            ? "border-[var(--accent)] ring-1 ring-[var(--accent)] scale-110 z-10"
                            : anns
                              ? "border-amber-500/60"
                              : "border-[var(--border)]/60"
                        }`}
                      >
                        <span className="leading-none font-semibold">{tok.aa}</span>
                        <span className="text-[8px] leading-none opacity-75">{tok.pos % 10 === 0 ? tok.pos : ""}</span>
                      </span>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Full Sequence block (or graceful unavailable notice) */}
      <div className="atlas-card p-5 space-y-2">
        <h2 className="text-sm font-semibold">Primary Sequence Record</h2>
        {protein.sequence ? (
          <div className="p-3 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] font-mono text-xs leading-relaxed break-all select-all">
            {protein.sequence}
          </div>
        ) : (
          <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] text-xs text-[var(--text-secondary)]">
            <Info className="h-4 w-4 shrink-0 mt-0.5 text-[var(--accent)]" />
            <span>
              Full primary sequence is not cached in the compact local index for this discovery protein (only its
              recorded Stage 2 exemplar activation windows and UniProt metadata are shown above). 3D AlphaFold folding
              continues to fetch directly from the AlphaFold DB by UniProt accession when online.
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
