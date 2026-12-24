"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Camera, Layers, RotateCcw } from "lucide-react";

export type ResidueHighlight = {
  pos: number;
  act: number;
  label?: string;
};

type StructureMeta = {
  source: "alphafold" | "rcsb";
  format: "pdb" | "cif";
  structureId: string;
  uniprotExactNumbering: boolean;
};

/**
 * Smoothly interpolates t in [0, 1] from Indigo (#635BFF) to Amber/Peak (#F59E0B).
 */
function activationColorHex(t: number): number {
  const clamped = Math.max(0, Math.min(1, t));
  const r = Math.round(0x63 + (0xf5 - 0x63) * clamped);
  const g = Math.round(0x5b + (0x9e - 0x5b) * clamped);
  const b = Math.round(0xff + (0x0b - 0xff) * clamped);
  return (r << 16) | (g << 8) | b;
}

export function Mol3DViewer({
  accession,
  activations,
  highlights,
  height = 360,
  onHoverResidue,
}: {
  accession: string;
  activations?: Record<number, number>;
  highlights?: ResidueHighlight[];
  height?: number;
  onHoverResidue?: (pos: number | null) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const viewerRef = useRef<any>(null);
  const metaRef = useRef<StructureMeta | null>(null);
  const onHoverRef = useRef(onHoverResidue);

  const [styleMode, setStyleMode] = useState<"cartoon" | "surface">("cartoon");
  const [status, setStatus] = useState<"loading" | "ready" | "unavailable">("loading");
  const [meta, setMeta] = useState<StructureMeta | null>(null);
  const [hoveredRes, setHoveredRes] = useState<string | null>(null);
  const [modelVersion, setModelVersion] = useState(0);
  const [themeTick, setThemeTick] = useState(0);

  useEffect(() => {
    onHoverRef.current = onHoverResidue;
  }, [onHoverResidue]);

  // Observe light/dark theme flips so neutral gray (#E4E7EC vs #334155) updates live
  useEffect(() => {
    const mo = new MutationObserver(() => setThemeTick((t) => t + 1));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => mo.disconnect();
  }, []);

  // Normalize activations + optional legacy highlights into a single residue -> max activation Map
  const activationMap = useMemo(() => {
    const map = new Map<number, number>();
    if (activations) {
      for (const [k, v] of Object.entries(activations)) {
        const pos = Number(k);
        if (Number.isFinite(pos) && typeof v === "number" && v > 0) {
          map.set(pos, Math.max(map.get(pos) ?? 0, v));
        }
      }
    }
    if (highlights) {
      for (const h of highlights) {
        if (h.act > 0) {
          map.set(h.pos, Math.max(map.get(h.pos) ?? 0, h.act));
        }
      }
    }
    return map;
  }, [activations, highlights]);

  // Effect 1: Fetch structure via zero-disk server proxy ONLY when `accession` changes
  useEffect(() => {
    let cancelled = false;
    const ctrl = new AbortController();

    async function loadStructure() {
      if (!containerRef.current) return;
      try {
        setStatus("loading");
        setHoveredRes(null);
        setStyleMode("cartoon");

        const res = await fetch(`/api/structures/${encodeURIComponent(accession)}`, {
          signal: ctrl.signal,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const sourceHeader = res.headers.get("X-Structure-Source") === "rcsb" ? "rcsb" : "alphafold";
        const formatHeader = res.headers.get("X-Structure-Format") === "cif" ? "cif" : "pdb";
        const structureId = res.headers.get("X-Structure-Id") || `AF-${accession}-F1`;
        const uniprotExactNumbering = res.headers.get("X-Uniprot-Numbering") === "true";

        const structText = await res.text();
        if (cancelled || !containerRef.current) return;

        const $3Dmol = await import("3dmol");
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const mol: any = ($3Dmol as any).default ?? $3Dmol;

        if (viewerRef.current) {
          try {
            viewerRef.current.clear();
          } catch {
            // ignore
          }
          viewerRef.current = null;
        }
        containerRef.current.innerHTML = "";

        const dark = document.documentElement.classList.contains("dark");
        const viewer = mol.createViewer(containerRef.current, {
          antialias: true,
          backgroundColor: dark ? "#0B0F17" : "#F7F8FA",
          backgroundAlpha: 0,
        });

        viewer.addModel(structText, formatHeader);
        viewerRef.current = viewer;

        const nextMeta: StructureMeta = {
          source: sourceHeader,
          format: formatHeader,
          structureId,
          uniprotExactNumbering,
        };
        metaRef.current = nextMeta;
        setMeta(nextMeta);
        setStatus("ready");
        setModelVersion((v) => v + 1);
      } catch {
        if (!cancelled) {
          metaRef.current = null;
          setMeta(null);
          setStatus("unavailable");
        }
      }
    }

    loadStructure();

    return () => {
      cancelled = true;
      ctrl.abort();
      if (viewerRef.current) {
        try {
          viewerRef.current.clear();
        } catch {
          // ignore
        }
        viewerRef.current = null;
      }
      metaRef.current = null;
    };
  }, [accession]);

  // Effect 2: Re-color loaded 3D model instantaneously when activations or theme change (zero re-fetch)
  useEffect(() => {
    const viewer = viewerRef.current;
    const currentMeta = metaRef.current;
    if (!viewer || !currentMeta || modelVersion === 0) return;

    const dark = document.documentElement.classList.contains("dark");
    const neutralColor = dark ? 0x334155 : 0xe4e7ec;

    if (currentMeta.uniprotExactNumbering && activationMap.size > 0) {
      let maxAct = 0.001;
      for (const v of activationMap.values()) {
        if (v > maxAct) maxAct = v;
      }
      const peakThreshold = 0.5 * maxAct;
      const peakResidues: number[] = [];
      const activeResidues: number[] = [];
      for (const [pos, val] of activationMap.entries()) {
        activeResidues.push(pos);
        if (val >= peakThreshold) {
          peakResidues.push(pos);
        }
      }

      const colorfunc = (atom: { resi: number }) => {
        const val = activationMap.get(atom.resi);
        if (!val || val <= 0) return neutralColor;
        return activationColorHex(val / maxAct);
      };

      viewer.setStyle({}, { cartoon: { colorfunc, thickness: 0.45 } });
      if (peakResidues.length > 0) {
        viewer.addStyle({ resi: peakResidues }, { stick: { colorfunc, radius: 0.24 } });
      }

      viewer.setHoverable(
        {},
        true,
        (atom: { resn: string; resi: number }) => {
          const act = activationMap.get(atom.resi);
          setHoveredRes(
            `${atom.resn} ${atom.resi}${act != null ? ` · recorded z = ${act.toFixed(2)}` : " · z = 0.00"}`
          );
          onHoverRef.current?.(atom.resi);
        },
        () => {
          setHoveredRes(null);
          onHoverRef.current?.(null);
        }
      );

      // Smoothly focus/zoom onto the active pocket
      if (peakResidues.length > 0) {
        viewer.zoomTo({ resi: activeResidues }, 350);
        viewer.zoom(0.75, 350);
      } else {
        viewer.zoomTo({}, 300);
        viewer.zoom(0.92, 300);
      }
    } else {
      // Unmapped RCSB experimental numbering or no active residues: render clean neutral cartoon
      viewer.setStyle({}, { cartoon: { color: neutralColor, thickness: 0.45 } });
      viewer.setHoverable(
        {},
        true,
        (atom: { resn: string; resi: number }) => {
          setHoveredRes(
            currentMeta.uniprotExactNumbering
              ? `${atom.resn} ${atom.resi} · z = 0.00`
              : `${atom.resn} ${atom.resi} (PDB numbering)`
          );
          onHoverRef.current?.(currentMeta.uniprotExactNumbering ? atom.resi : null);
        },
        () => {
          setHoveredRes(null);
          onHoverRef.current?.(null);
        }
      );
      viewer.zoomTo({}, 300);
      viewer.zoom(0.92, 300);
    }

    viewer.render();
  }, [modelVersion, activationMap, themeTick]);

  const toggleSurface = async () => {
    const v = viewerRef.current;
    if (!v) return;
    const $3Dmol = await import("3dmol");
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const mol: any = ($3Dmol as any).default ?? $3Dmol;
    if (styleMode === "cartoon") {
      v.addSurface(mol.SurfaceType.VDW, { opacity: 0.24, color: "#94A3B8" });
      setStyleMode("surface");
    } else {
      v.removeAllSurfaces();
      setStyleMode("cartoon");
    }
    v.render();
  };

  const resetCamera = () => {
    const v = viewerRef.current;
    if (!v) return;
    v.zoomTo({}, 300);
    v.zoom(0.92, 300);
    v.render();
  };

  const exportScreenshot = () => {
    const v = viewerRef.current;
    if (!v) return;
    const uri = v.pngURI();
    const a = document.createElement("a");
    a.href = uri;
    a.download = `${accession}_progen3_atlas_3d.png`;
    a.click();
  };

  const sourceLabel =
    meta?.source === "rcsb"
      ? `${meta.structureId} · RCSB PDB`
      : `${meta?.structureId ?? `AF-${accession}-F1`} · AlphaFold DB`;

  return (
    <div
      className="relative rounded-2xl border border-[var(--border)] bg-[var(--surface-subtle)] overflow-hidden"
      style={{ height }}
    >
      <div ref={containerRef} className="protein-viewer h-full w-full" />

      {/* Top Controls */}
      <div className="absolute top-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="pointer-events-auto flex flex-wrap items-center gap-1.5">
          <div className="px-2.5 py-1 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[11px] font-mono text-[var(--text-primary)]">
            {sourceLabel}
          </div>
          {status === "ready" && meta && !meta.uniprotExactNumbering && (
            <div className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-500/15 border border-amber-500/30 text-[10.5px] font-medium text-amber-700 dark:text-amber-300">
              <AlertCircle className="h-3 w-3 shrink-0" />
              <span>Experimental PDB — UniProt residue numbering offset not mapped</span>
            </div>
          )}
        </div>

        {status === "ready" && (
          <div className="pointer-events-auto flex items-center gap-1">
            <button
              type="button"
              onClick={toggleSurface}
              className="p-1.5 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              title="Toggle molecular surface"
            >
              <Layers className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={resetCamera}
              className="p-1.5 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              title="Reset camera to full structure"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={exportScreenshot}
              className="p-1.5 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              title="Export 3D PNG screenshot"
            >
              <Camera className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Hover readout + Activation legend */}
      {status === "ready" && (
        <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
          <div className="px-2.5 py-1 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[11px] font-mono text-[var(--text-secondary)]">
            {hoveredRes || "Drag to rotate · Scroll to zoom · Hover residues"}
          </div>
          {meta?.uniprotExactNumbering && activationMap.size > 0 && (
            <div className="px-2.5 py-1 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[10.5px] flex items-center gap-2 text-[var(--text-secondary)]">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#E4E7EC] dark:bg-[#334155] border border-[var(--border)]" />
                z = 0
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span>z &gt; 0</span>
                <span className="h-2 w-12 rounded-full bg-gradient-to-r from-[#635BFF] to-[#F59E0B]" />
                <span>Peak (sticks ≥ 50%)</span>
              </span>
            </div>
          )}
        </div>
      )}

      {status === "loading" && (
        <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--text-secondary)]">
          Resolving 3D structure for {accession} via /api/structures…
        </div>
      )}

      {status === "unavailable" && (
        <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
          <div className="text-sm font-medium text-[var(--text-primary)]">3D Structure Unavailable</div>
          <p className="text-xs text-[var(--text-secondary)] mt-1 max-w-sm">
            No structure could be resolved for <span className="font-mono">{accession}</span> from AlphaFold DB or RCSB
            PDB. Sequence-level recorded activations and structural offset coordinates remain fully inspectable below.
          </p>
        </div>
      )}
    </div>
  );
}
