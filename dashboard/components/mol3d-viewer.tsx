"use client";

import React, { useEffect, useRef, useState } from "react";
import { Camera, Layers, RotateCcw } from "lucide-react";

export type ResidueHighlight = {
  pos: number;
  act: number;
  label?: string;
};

export function Mol3DViewer({
  accession,
  pdbUrl,
  highlights = [],
  height = 360,
  onHoverResidue,
}: {
  accession: string;
  pdbUrl: string;
  highlights?: ResidueHighlight[];
  height?: number;
  onHoverResidue?: (pos: number | null) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const viewerRef = useRef<any>(null);
  const [styleMode, setStyleMode] = useState<"cartoon" | "surface">("cartoon");
  const [status, setStatus] = useState<"loading" | "ready" | "unavailable">("loading");
  const [hoveredRes, setHoveredRes] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function loadStructure() {
      if (!containerRef.current) return;
      try {
        setStatus("loading");
        const res = await fetch(pdbUrl);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const pdbText = await res.text();
        if (cancelled || !containerRef.current) return;

        const $3Dmol = await import("3dmol");
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const mol: any = ($3Dmol as any).default ?? $3Dmol;

        const dark = document.documentElement.classList.contains("dark");
        const viewer = mol.createViewer(containerRef.current, {
          antialias: true,
          backgroundColor: dark ? "#0B0F17" : "#F7F8FA",
          backgroundAlpha: 0,
        });
        viewerRef.current = viewer;

        viewer.addModel(pdbText, "pdb");
        const hlMap = new Map<number, number>();
        let maxAct = 0.001;
        for (const h of highlights) {
          hlMap.set(h.pos, Math.max(hlMap.get(h.pos) ?? 0, h.act));
          if (h.act > maxAct) maxAct = h.act;
        }

        const colorfn = (atom: { resi: number }) => {
          const val = hlMap.get(atom.resi);
          if (!val || val <= 0) return dark ? 0x475569 : 0xcbd5e1;
          const t = Math.min(1, val / maxAct);
          if (t > 0.65) return 0x635bff;
          if (t > 0.3) return 0x06b6d4;
          return 0x10b981;
        };

        viewer.setStyle({}, { cartoon: { colorfunc: colorfn, thickness: 0.45 } });
        if (hlMap.size > 0) {
          const resList = Array.from(hlMap.keys());
          viewer.addStyle({ resi: resList }, { stick: { colorfunc: colorfn, radius: 0.22 } });
        }

        viewer.setHoverable(
          {},
          true,
          (atom: { resn: string; resi: number }) => {
            const act = hlMap.get(atom.resi);
            setHoveredRes(
              `${atom.resn} ${atom.resi}${act != null ? ` · recorded z = ${act.toFixed(2)}` : ""}`
            );
            onHoverResidue?.(atom.resi);
          },
          () => {
            setHoveredRes(null);
            onHoverResidue?.(null);
          }
        );

        viewer.zoomTo();
        viewer.zoom(0.92);
        viewer.render();
        setStatus("ready");
      } catch {
        if (!cancelled) setStatus("unavailable");
      }
    }

    loadStructure();
    return () => {
      cancelled = true;
      if (viewerRef.current) {
        try {
          viewerRef.current.clear();
        } catch {
          // ignore
        }
        viewerRef.current = null;
      }
    };
  }, [pdbUrl, highlights, onHoverResidue]);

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
    v.zoomTo();
    v.zoom(0.92);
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

  return (
    <div className="relative rounded-2xl border border-[var(--border)] bg-[var(--surface-subtle)] overflow-hidden" style={{ height }}>
      <div ref={containerRef} className="protein-viewer h-full w-full" />

      {/* Top Controls */}
      <div className="absolute top-3 left-3 right-3 flex items-center justify-between pointer-events-none">
        <div className="pointer-events-auto px-2.5 py-1 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[11px] font-mono text-[var(--text-primary)]">
          AF-{accession}-F1 · AlphaFold DB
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
              title="Reset camera"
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
        <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between gap-2 pointer-events-none">
          <div className="px-2.5 py-1 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[11px] font-mono text-[var(--text-secondary)]">
            {hoveredRes || "Drag to rotate · Scroll to zoom · Hover residues"}
          </div>
          {highlights.length > 0 && (
            <div className="px-2.5 py-1 rounded-lg bg-[var(--surface)]/90 border border-[var(--border)] text-[10.5px] flex items-center gap-2 text-[var(--text-secondary)]">
              <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-[#635BFF]" />Peak</span>
              <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-[#06B6D4]" />Mid</span>
              <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-[#cbd5e1]" />z = 0</span>
            </div>
          )}
        </div>
      )}

      {status === "loading" && (
        <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--text-secondary)]">
          Loading AlphaFold structure AF-{accession}-F1…
        </div>
      )}

      {status === "unavailable" && (
        <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
          <div className="text-sm font-medium text-[var(--text-primary)]">3D Structure Unavailable Offline / Unmapped</div>
          <p className="text-xs text-[var(--text-secondary)] mt-1 max-w-sm">
            AlphaFold DB model <span className="font-mono">AF-{accession}-F1</span> could not be fetched from EBI. Sequence-level recorded activations and structural offset coordinates remain fully inspectable below.
          </p>
        </div>
      )}
    </div>
  );
}
