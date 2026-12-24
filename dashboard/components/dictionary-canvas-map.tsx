"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { Info, Maximize2, ZoomIn, ZoomOut } from "lucide-react";

export type MapColorMode =
  | "vstatus"
  | "m4"
  | "scale"
  | "scope"
  | "s1a"
  | "s8"
  | "bg"
  | "xcos"
  | "f1"
  | "m3b"
  | "repro3"
  | "negLogQ";

export type MapColumns = Record<MapColorMode, number[]>;

const COLS = 256;
const ROWS = 128;

const COLOR_MODES: Array<{ id: MapColorMode; label: string; legend: Array<{ label: string; color: string }> }> = [
  {
    id: "vstatus",
    label: "Verification Status",
    legend: [
      { label: "Stat + LLM Verified", color: "#10B981" },
      { label: "LLM Held-Out Verified", color: "#06B6D4" },
      { label: "Statistically Verified", color: "#635BFF" },
      { label: "Provisional LLM", color: "#F59E0B" },
      { label: "Unannotated", color: "#CBD5E1" },
    ],
  },
  {
    id: "m4",
    label: "Milestone 4 Steering Tier",
    legend: [
      { label: "Tier 1 — Prime Candidate (447)", color: "#10B981" },
      { label: "Tier 2 — Secondary (676)", color: "#F59E0B" },
      { label: "Tier 3 — Observational", color: "#CBD5E1" },
    ],
  },
  {
    id: "scale",
    label: "Biological Concept Scale",
    legend: [
      { label: "Residue (1-AA)", color: "#635BFF" },
      { label: "Motif", color: "#10B981" },
      { label: "Domain", color: "#06B6D4" },
      { label: "Global Function", color: "#F59E0B" },
      { label: "None / Clade", color: "#CBD5E1" },
    ],
  },
  {
    id: "scope",
    label: "Spatial Scope",
    legend: [
      { label: "Local 1-AA (≤2 tok)", color: "#635BFF" },
      { label: "Local Motif (3–15)", color: "#06B6D4" },
      { label: "Domain Span (16–80)", color: "#F59E0B" },
      { label: "Global (>80)", color: "#EF4444" },
    ],
  },
  {
    id: "xcos",
    label: "Cross-Seed Universality (min cos)",
    legend: [
      { label: "0.0", color: "#E2E8F0" },
      { label: "0.50 (Universal)", color: "#06B6D4" },
      { label: "0.95+", color: "#635BFF" },
    ],
  },
  {
    id: "s1a",
    label: "S1A Firing Prevalence",
    legend: [
      { label: "0%", color: "#E2E8F0" },
      { label: "50%", color: "#06B6D4" },
      { label: "100%", color: "#635BFF" },
    ],
  },
  {
    id: "s8",
    label: "S8 Subtilisin Prevalence",
    legend: [
      { label: "0%", color: "#E2E8F0" },
      { label: "50%", color: "#34D399" },
      { label: "100%", color: "#059669" },
    ],
  },
  {
    id: "bg",
    label: "Background Prevalence",
    legend: [
      { label: "0%", color: "#E2E8F0" },
      { label: "50%", color: "#F59E0B" },
      { label: "100%", color: "#B45309" },
    ],
  },
  {
    id: "f1",
    label: "Best Concept CW-F1",
    legend: [
      { label: "0.0", color: "#E2E8F0" },
      { label: "0.50", color: "#06B6D4" },
      { label: "0.95+", color: "#10B981" },
    ],
  },
  {
    id: "m3b",
    label: "M3B Held-Out Confirmation",
    legend: [
      { label: "Confirmed (q<0.01, F1≥0.3)", color: "#10B981" },
      { label: "F1≥0.3 (Unconfirmed q)", color: "#F59E0B" },
      { label: "Not Confirmed / N/A", color: "#CBD5E1" },
    ],
  },
  {
    id: "repro3",
    label: "3-Seed Partner Functional Match",
    legend: [
      { label: "Exact 3-Seed Match", color: "#635BFF" },
      { label: "Other", color: "#CBD5E1" },
    ],
  },
  {
    id: "negLogQ",
    label: "Statistical Significance (-log10 q)",
    legend: [
      { label: "q = 1", color: "#E2E8F0" },
      { label: "q = 1e-10", color: "#06B6D4" },
      { label: "q ≤ 1e-30", color: "#635BFF" },
    ],
  },
];

function lerpRgb(c1: [number, number, number], c2: [number, number, number], t: number): [number, number, number] {
  const k = Math.max(0, Math.min(1, t));
  return [
    Math.round(c1[0] + (c2[0] - c1[0]) * k),
    Math.round(c1[1] + (c2[1] - c1[1]) * k),
    Math.round(c1[2] + (c2[2] - c1[2]) * k),
  ];
}

function cellColor(mode: MapColorMode, val: number, dark: boolean): [number, number, number] {
  const neutral: [number, number, number] = dark ? [30, 41, 59] : [226, 232, 240];
  switch (mode) {
    case "vstatus":
      if (val === 4) return [16, 185, 129];
      if (val === 3) return [6, 182, 212];
      if (val === 2) return [99, 91, 255];
      if (val === 1) return [245, 158, 11];
      return neutral;
    case "m4":
      if (val === 2) return [16, 185, 129];
      if (val === 1) return [245, 158, 11];
      return neutral;
    case "scale":
      if (val === 1) return [99, 91, 255];
      if (val === 2) return [16, 185, 129];
      if (val === 3) return [6, 182, 212];
      if (val === 4) return [245, 158, 11];
      return neutral;
    case "scope":
      if (val === 0) return dark ? [55, 65, 115] : [165, 180, 252];
      if (val === 1) return [6, 182, 212];
      if (val === 2) return [245, 158, 11];
      if (val === 3) return [239, 68, 68];
      return neutral;
    case "m3b":
      if (val === 2) return [16, 185, 129];
      if (val === 1) return [245, 158, 11];
      return neutral;
    case "repro3":
      return val === 1 ? [99, 91, 255] : neutral;
    case "s8":
      return val <= 0.01 ? neutral : lerpRgb(neutral, [5, 150, 105], Math.sqrt(val));
    case "bg":
      return val <= 0.01 ? neutral : lerpRgb(neutral, [217, 119, 6], Math.sqrt(val));
    case "f1":
      return val <= 0.05 ? neutral : lerpRgb([6, 182, 212], [16, 185, 129], (val - 0.1) / 0.85);
    case "negLogQ":
      return val <= 0.5 ? neutral : lerpRgb([6, 182, 212], [99, 91, 255], val / 30);
    case "xcos":
      return val < 0.2 ? neutral : lerpRgb([6, 182, 212], [99, 91, 255], (val - 0.2) / 0.75);
    case "s1a":
    default:
      return val <= 0.01 ? neutral : lerpRgb([6, 182, 212], [99, 91, 255], Math.sqrt(val));
  }
}

export function DictionaryCanvasMap({
  columns,
  matchedIds,
  selectedId,
  onSelect,
}: {
  columns: MapColumns | null;
  matchedIds: Set<number> | null;
  selectedId: number | null;
  onSelect: (id: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<MapColorMode>("vstatus");
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0, panX: 0, panY: 0 });
  const [hoverId, setHoverId] = useState<number | null>(null);

  const activeMeta = useMemo(() => COLOR_MODES.find((m) => m.id === mode) ?? COLOR_MODES[0], [mode]);

  // Paint 256x128 offscreen ImageData whenever mode, filter matches, or theme changes
  useEffect(() => {
    if (!columns) return;
    if (!offscreenRef.current) {
      const oc = document.createElement("canvas");
      oc.width = COLS;
      oc.height = ROWS;
      offscreenRef.current = oc;
    }
    const oc = offscreenRef.current;
    const octx = oc.getContext("2d");
    if (!octx) return;

    const dark = document.documentElement.classList.contains("dark");
    const img = octx.createImageData(COLS, ROWS);
    const arr = columns[mode];
    const hasFilter = matchedIds !== null;

    for (let id = 0; id < COLS * ROWS; id += 1) {
      const [r, g, b] = cellColor(mode, arr[id] ?? 0, dark);
      const dimmed = hasFilter && !matchedIds.has(id);
      const p = id * 4;
      img.data[p] = dimmed ? Math.round(r * 0.35 + (dark ? 11 : 247) * 0.65) : r;
      img.data[p + 1] = dimmed ? Math.round(g * 0.35 + (dark ? 15 : 248) * 0.65) : g;
      img.data[p + 2] = dimmed ? Math.round(b * 0.35 + (dark ? 23 : 250) * 0.65) : b;
      img.data[p + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
  }, [columns, mode, matchedIds]);

  // Composite onto visible high-DPI canvas with crisp nearest-neighbor scaling + hover/selection ring
  useEffect(() => {
    const canvas = canvasRef.current;
    const oc = offscreenRef.current;
    if (!canvas || !oc) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = false;

    const drawW = w * zoom;
    const drawH = h * zoom;
    ctx.drawImage(oc, pan.x, pan.y, drawW, drawH);

    const cellW = drawW / COLS;
    const cellH = drawH / ROWS;

    const drawHighlight = (id: number, stroke: string, lw: number) => {
      const col = id % COLS;
      const row = Math.floor(id / COLS);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.strokeRect(pan.x + col * cellW, pan.y + row * cellH, Math.max(4, cellW), Math.max(4, cellH));
    };

    if (hoverId != null) drawHighlight(hoverId, "#06B6D4", 2);
    if (selectedId != null) drawHighlight(selectedId, "#EF4444", 2.5);
  }, [columns, mode, matchedIds, zoom, pan, hoverId, selectedId]);

  const idFromPointer = (e: React.MouseEvent<HTMLCanvasElement>): number | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const col = Math.floor(((cx - pan.x) / (canvas.width * zoom)) * COLS);
    const row = Math.floor(((cy - pan.y) / (canvas.height * zoom)) * ROWS);
    if (col < 0 || col >= COLS || row < 0 || row >= ROWS) return null;
    return row * COLS + col;
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    const cur = selectedId ?? 0;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      onSelect(Math.min(32767, cur + 1));
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      onSelect(Math.max(0, cur - 1));
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      onSelect(Math.min(32767, cur + COLS));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      onSelect(Math.max(0, cur - COLS));
    }
  };

  return (
    <div className="atlas-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold">32,768-Feature Dictionary Map (256 × 128 Canvas)</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            One pixel cell per latent (`z[0]` top-left → `z[32767]` bottom-right). Click or use arrow keys to inspect.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="text-xs text-[var(--text-secondary)]" htmlFor="map-color-mode">
            Color by
          </label>
          <select
            id="map-color-mode"
            value={mode}
            onChange={(e) => setMode(e.target.value as MapColorMode)}
            className="px-2.5 py-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs text-[var(--text-primary)]"
          >
            {COLOR_MODES.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>

          <div className="inline-flex items-center rounded-xl border border-[var(--border)] bg-[var(--surface)]">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(8, z * 1.5))}
              className="p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              title="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom((z) => Math.max(1, z / 1.5));
                if (zoom <= 1.5) setPan({ x: 0, y: 0 });
              }}
              className="p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              title="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              className="p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              title="Reset zoom"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Interactive Canvas */}
      <div className="relative rounded-xl border border-[var(--border)] overflow-hidden bg-[var(--surface-subtle)]">
        <canvas
          ref={canvasRef}
          width={1024}
          height={512}
          tabIndex={0}
          onKeyDown={onKeyDown}
          onMouseDown={(e) => {
            if (zoom > 1) {
              setDragging(true);
              dragStart.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
            }
          }}
          onMouseMove={(e) => {
            if (dragging) {
              const dx = e.clientX - dragStart.current.x;
              const dy = e.clientY - dragStart.current.y;
              setPan({ x: dragStart.current.panX + dx * 1.4, y: dragStart.current.panY + dy * 1.4 });
              return;
            }
            setHoverId(idFromPointer(e));
          }}
          onMouseUp={(e) => {
            if (dragging) {
              setDragging(false);
              return;
            }
            const id = idFromPointer(e);
            if (id != null) onSelect(id);
          }}
          onMouseLeave={() => {
            setDragging(false);
            setHoverId(null);
          }}
          className="w-full aspect-[2/1] block cursor-crosshair focus:outline-none focus:ring-2 focus:ring-[var(--accent)]"
          aria-label="Interactive 256 by 128 dictionary map of 32,768 SAE features"
        />
        {!columns && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--text-secondary)]">
            Loading 32,768-feature dictionary canvas…
          </div>
        )}
      </div>

      {/* Continuous Legend + Hover Status + Scientific Disclaimer */}
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {activeMeta.legend.map((item) => (
            <span key={item.label} className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)]">
              <span className="h-2.5 w-2.5 rounded-sm border border-black/10" style={{ backgroundColor: item.color }} />
              <span>{item.label}</span>
            </span>
          ))}
        </div>

        <div className="font-mono text-[11.5px] text-[var(--text-secondary)]">
          {hoverId != null ? (
            <span>
              Hover: <strong className="text-[var(--text-primary)]">z[{hoverId}]</strong>
            </span>
          ) : selectedId != null ? (
            <Link href={`/features/${selectedId}`} className="text-[var(--accent)] hover:underline">
              Selected: z[{selectedId}] → Open Detail
            </Link>
          ) : (
            <span>Zoom {zoom.toFixed(1)}×</span>
          )}
        </div>
      </div>

      <div className="flex items-start gap-2 rounded-xl bg-[var(--surface-subtle)] border border-[var(--border)] px-3 py-2 text-[11px] text-[var(--text-secondary)]">
        <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-[var(--text-tertiary)]" />
        <span>
          <strong>Indexing Note:</strong> Numeric latent IDs (`0`–`32,767`) are arbitrary initialization slots in seed 137. Spatial adjacency on this 256×128 grid carries <strong>no biological or geometric meaning</strong>; use Cross-Seed Correspondence and Functional Similarity to compare features.
        </span>
      </div>
    </div>
  );
}
