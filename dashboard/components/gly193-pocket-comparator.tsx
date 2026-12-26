"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Eye, Layers, RotateCcw, Sparkles } from "lucide-react";
import type { Milestone5Gly193Data, Milestone5StructureRecord } from "@/lib/schemas";
import { SequenceAlignmentDiff } from "@/components/sequence-alignment-diff";

type LeftCondition = "alpha_0" | "wt_ref";
type RightCondition = "target_minus8s" | "orth_minus8s" | "target_plus8s" | "orth_plus8s";
type ColorMode = "window" | "plddt";
type CameraPreset = "pocket" | "domain";

const CONDITION_META: Record<
  string,
  { label: string; shortLabel: string; accent: string; badgeClass: string }
> = {
  wt_ref: {
    label: "AF3 WT Reference",
    shortLabel: "WT Ref",
    accent: "#059669",
    badgeClass: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  alpha_0: {
    label: "Baseline (α = 0)",
    shortLabel: "Baseline (α=0)",
    accent: "#10B981",
    badgeClass: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  target_minus8s: {
    label: "Target −8σ (Disruption)",
    shortLabel: "Target −8σ",
    accent: "#DC2626",
    badgeClass: "bg-rose-500/10 text-rose-700 dark:text-rose-300 border-rose-500/25",
  },
  orth_minus8s: {
    label: "Orthogonal −8σ",
    shortLabel: "Orth −8σ",
    accent: "#D97706",
    badgeClass: "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25",
  },
  target_plus8s: {
    label: "Target +8σ (Protective)",
    shortLabel: "Target +8σ",
    accent: "#4F46E5",
    badgeClass: "bg-indigo-500/10 text-indigo-700 dark:text-indigo-300 border-indigo-500/25",
  },
  orth_plus8s: {
    label: "Orthogonal +8σ",
    shortLabel: "Orth +8σ",
    accent: "#0284C7",
    badgeClass: "bg-sky-500/10 text-sky-700 dark:text-sky-300 border-sky-500/25",
  },
};

function plddtColorHex(b: number): number {
  if (b >= 90) return 0x0053d6;
  if (b >= 70) return 0x65cbf3;
  if (b >= 50) return 0xffdb13;
  return 0xff7d45;
}

function fmtNum(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

function dist3d(
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number }
): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function midpoint3d(
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number }
): { x: number; y: number; z: number } {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 };
}

function PocketCanvas({
  record,
  roleLabel,
  colorMode,
  cameraPreset,
  height = 380,
}: {
  record: Milestone5StructureRecord | null;
  roleLabel: string;
  colorMode: ColorMode;
  cameraPreset: CameraPreset;
  height?: number;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const viewerRef = useRef<any>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "unavailable">("loading");
  const [modelVersion, setModelVersion] = useState(0);
  const [themeTick, setThemeTick] = useState(0);

  useEffect(() => {
    const mo = new MutationObserver(() => setThemeTick((t) => t + 1));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => mo.disconnect();
  }, []);

  // Fetch local read-only AF3 .cif when structure_id changes
  useEffect(() => {
    let cancelled = false;
    const ctrl = new AbortController();

    async function loadCif() {
      if (!record || !containerRef.current) {
        setStatus("unavailable");
        return;
      }
      try {
        setStatus("loading");
        const res = await fetch(
          `/api/milestone5/structures/${encodeURIComponent(record.structure_id)}`,
          { signal: ctrl.signal }
        );
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const cifText = await res.text();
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
          backgroundColor: dark ? "#0B0F17" : "#F8FAFC",
          backgroundAlpha: 0,
        });
        viewer.addModel(cifText, "cif");
        viewerRef.current = viewer;
        setStatus("ready");
        setModelVersion((v) => v + 1);
      } catch {
        if (!cancelled) {
          setStatus("unavailable");
        }
      }
    }

    loadCif();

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
    };
  }, [record]);

  // Apply styles, active-site sticks, 3D labels, dashed measurements, and camera preset
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !record || status !== "ready") return;

    const dark = document.documentElement.classList.contains("dark");
    const scaffoldColor = dark ? "#334155" : "#CBD5E1";
    const condMeta = CONDITION_META[record.condition] ?? CONDITION_META.alpha_0;
    const windowAccent = condMeta.accent;

    try {
      viewer.setBackgroundColor(dark ? "#0B0F17" : "#F8FAFC", 0);
      viewer.removeAllLabels();
      viewer.removeAllShapes();
      viewer.setStyle({}, {});

      // 1. Base cartoon: Steered Window vs Scaffold OR Per-Residue pLDDT
      if (colorMode === "plddt") {
        viewer.setStyle(
          {},
          {
            cartoon: {
              colorfunc: (atom: { b?: number }) => plddtColorHex(atom.b ?? 70),
              thickness: 0.42,
              opacity: 0.92,
            },
          }
        );
      } else {
        // Untouched scaffold
        viewer.setStyle(
          {},
          {
            cartoon: {
              color: scaffoldColor,
              thickness: 0.36,
              opacity: 0.78,
            },
          }
        );
        // Steered 35-AA window
        const winResis: number[] = [];
        for (let r = record.window_start_1idx; r <= record.window_end_1idx; r++) {
          winResis.push(r);
        }
        viewer.setStyle(
          { resi: winResis },
          {
            cartoon: {
              color: windowAccent,
              thickness: 0.55,
              opacity: 0.98,
            },
          }
        );
      }

      // 2. Key active-site residues: bold sticks + floating 3D labels
      const keyResidues = [
        {
          resi: record.his57_1idx,
          label: `His57 (${record.res57_aa || "H"})`,
          color: "#8B5CF6",
        },
        {
          resi: record.asp102_1idx,
          label: `Asp102 (${record.res102_aa || "D"})`,
          color: "#EC4899",
        },
        {
          resi: record.s1_189_1idx,
          label: `${record.res189_aa === "D" ? "Asp189" : record.res189_aa === "S" ? "Ser189" : `${record.res189_aa}189`}`,
          color: "#0EA5E9",
        },
        {
          resi: record.gly193_1idx,
          label:
            record.res193_aa === "G"
              ? "Gly193"
              : `${record.res193_aa || "?"}193 [mut]`,
          color: record.res193_aa === "G" ? "#10B981" : "#EF4444",
        },
        {
          resi: record.ser195_1idx,
          label:
            record.res195_aa === "S"
              ? "Ser195"
              : `${record.res195_aa || "?"}195 [mut]`,
          color: record.res195_aa === "S" ? "#F59E0B" : "#EF4444",
        },
      ];

      const model = viewer.getModel(0);
      for (const kr of keyResidues) {
        viewer.addStyle(
          { resi: kr.resi },
          {
            stick: {
              colorscheme: "default",
              color: kr.color,
              radius: 0.22,
            },
          }
        );
        const caAtoms = model?.selectedAtoms({ resi: kr.resi, atom: "CA" }) ?? [];
        if (caAtoms.length > 0) {
          const ca = caAtoms[0];
          viewer.addLabel(kr.label, {
            position: { x: ca.x, y: ca.y + 0.9, z: ca.z },
            backgroundColor: dark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.92)",
            fontColor: kr.color,
            fontSize: 11,
            fontOpacity: 1,
            borderThickness: 1,
            borderColor: kr.color,
            inFront: true,
          });
        }
      }

      // 3. 3D Geometry Measurements (dashed cylinders + Ångström labels)
      const findAtom = (resi: number, atomName: string) => {
        const list = model?.selectedAtoms({ resi, atom: atomName }) ?? [];
        return list.length > 0 ? list[0] : null;
      };

      // (a) Oxyanion hole: 193 N - 195 N
      const n193 = findAtom(record.gly193_1idx, "N");
      const n195 = findAtom(record.ser195_1idx, "N");
      if (n193 && n195) {
        const dOxy = record.oxyanion_n193_n195_dist_a ?? dist3d(n193, n195);
        const oxyDisrupted = dOxy > 5.0;
        const oxyColor = oxyDisrupted ? "#EF4444" : "#10B981";
        viewer.addCylinder({
          start: { x: n193.x, y: n193.y, z: n193.z },
          end: { x: n195.x, y: n195.y, z: n195.z },
          radius: 0.11,
          dashed: true,
          dashLength: 0.3,
          gapLength: 0.2,
          color: oxyColor,
          fromCap: 1,
          toCap: 1,
        });
        const mid = midpoint3d(n193, n195);
        viewer.addLabel(`193N–195N: ${dOxy.toFixed(2)} Å`, {
          position: mid,
          backgroundColor: oxyDisrupted ? "rgba(185,28,28,0.92)" : "rgba(4,120,87,0.92)",
          fontColor: "#FFFFFF",
          fontSize: 11,
          inFront: true,
        });
      }

      // (b) Catalytic triad: His57 NE2 - Ser195 OG (only when Ser195 is intact)
      if (record.res195_aa === "S") {
        const hNe2 = findAtom(record.his57_1idx, "NE2");
        const sOg = findAtom(record.ser195_1idx, "OG");
        if (hNe2 && sOg) {
          const dHS = record.his57_ne2_ser195_og_dist_a ?? dist3d(hNe2, sOg);
          viewer.addCylinder({
            start: { x: hNe2.x, y: hNe2.y, z: hNe2.z },
            end: { x: sOg.x, y: sOg.y, z: sOg.z },
            radius: 0.08,
            dashed: true,
            dashLength: 0.25,
            gapLength: 0.2,
            color: "#F59E0B",
          });
          viewer.addLabel(`H57–S195: ${dHS.toFixed(2)} Å`, {
            position: midpoint3d(hNe2, sOg),
            backgroundColor: dark ? "rgba(15,23,42,0.86)" : "rgba(255,255,255,0.90)",
            fontColor: "#D97706",
            fontSize: 10,
            inFront: true,
          });
        }
      }

      // (c) Catalytic triad: Asp102 OD1/OD2 - His57 ND1
      const hNd1 = findAtom(record.his57_1idx, "ND1");
      const dOd1 = findAtom(record.asp102_1idx, "OD1");
      const dOd2 = findAtom(record.asp102_1idx, "OD2");
      if (hNd1 && (dOd1 || dOd2)) {
        const dOd =
          dOd1 && dOd2
            ? dist3d(dOd1, hNd1) <= dist3d(dOd2, hNd1)
              ? dOd1
              : dOd2
            : dOd1 ?? dOd2;
        const dDH = record.asp102_od_his57_nd1_dist_a ?? dist3d(dOd, hNd1);
        viewer.addCylinder({
          start: { x: dOd.x, y: dOd.y, z: dOd.z },
          end: { x: hNd1.x, y: hNd1.y, z: hNd1.z },
          radius: 0.08,
          dashed: true,
          dashLength: 0.25,
          gapLength: 0.2,
          color: "#A855F7",
        });
        viewer.addLabel(`D102–H57: ${dDH.toFixed(2)} Å`, {
          position: midpoint3d(dOd, hNd1),
          backgroundColor: dark ? "rgba(15,23,42,0.86)" : "rgba(255,255,255,0.90)",
          fontColor: "#9333EA",
          fontSize: 10,
          inFront: true,
        });
      }

      // 4. Camera preset
      if (cameraPreset === "pocket") {
        viewer.zoomTo({
          resi: [
            record.his57_1idx,
            record.asp102_1idx,
            record.s1_189_1idx,
            record.gly193_1idx,
            record.ser195_1idx,
          ],
        });
        viewer.zoom(0.88);
      } else {
        viewer.zoomTo();
      }
      viewer.render();
    } catch {
      // ignore render race
    }
  }, [record, colorMode, cameraPreset, status, modelVersion, themeTick]);

  const handleReset = () => {
    const viewer = viewerRef.current;
    if (!viewer || !record) return;
    if (cameraPreset === "pocket") {
      viewer.zoomTo({
        resi: [
          record.his57_1idx,
          record.asp102_1idx,
          record.s1_189_1idx,
          record.gly193_1idx,
          record.ser195_1idx,
        ],
      });
      viewer.zoom(0.88);
    } else {
      viewer.zoomTo();
    }
    viewer.render();
  };

  const condMeta = record ? CONDITION_META[record.condition] ?? CONDITION_META.alpha_0 : CONDITION_META.alpha_0;

  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] overflow-hidden flex flex-col">
      {/* Viewer Header */}
      <div className="px-3.5 py-2.5 border-b border-[var(--border)] bg-[var(--surface)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            {roleLabel}
          </span>
          <span
            className={`text-[11px] font-mono font-semibold px-2 py-0.5 rounded-full border ${condMeta.badgeClass}`}
          >
            {condMeta.shortLabel}
          </span>
          {record && (
            <span className="text-[11px] font-mono text-[var(--text-secondary)] truncate">
              {record.accession} · {record.seed_idx >= 0 ? `seed ${record.seed_idx}` : "WT"}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={handleReset}
          className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-[var(--border)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent)] transition-colors"
          title="Reset camera view"
        >
          <RotateCcw className="h-3 w-3" />
          <span>Reset</span>
        </button>
      </div>

      {/* 3Dmol Canvas */}
      <div className="relative w-full" style={{ height }}>
        <div ref={containerRef} className="w-full h-full" />
        {status === "loading" && (
          <div className="absolute inset-0 flex items-center justify-center bg-[var(--surface-subtle)]/80 text-xs font-mono text-[var(--text-secondary)]">
            Loading local AF3 .cif…
          </div>
        )}
        {status === "unavailable" && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-[var(--surface-subtle)]/90 text-xs text-[var(--text-secondary)] p-4 text-center">
            <AlertCircle className="h-4 w-4 text-[var(--warning)]" />
            <span>AF3 structure unavailable for this selection.</span>
          </div>
        )}
        {record && status === "ready" && (
          <div className="absolute bottom-2 left-2.5 right-2.5 pointer-events-none flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono">
            <span className="px-2 py-0.5 rounded bg-[var(--surface)]/90 border border-[var(--border)] text-[var(--text-secondary)]">
              Window: {record.window_start_1idx}–{record.window_end_1idx} ({record.full_len_aa} AA)
            </span>
            <span
              className={`px-2 py-0.5 rounded border font-semibold ${
                (record.oxyanion_n193_n195_dist_a ?? 0) > 5.0
                  ? "bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35"
                  : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35"
              }`}
            >
              193N–195N: {fmtNum(record.oxyanion_n193_n195_dist_a, 2, " Å")}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

export function Gly193PocketComparator({
  data,
  compact = false,
}: {
  data: Milestone5Gly193Data;
  compact?: boolean;
}) {
  const [backbone, setBackbone] = useState<string>("P00766");
  const [leftCond, setLeftCond] = useState<LeftCondition>("alpha_0");
  const [rightCond, setRightCond] = useState<RightCondition>("target_minus8s");
  const [seedIdx, setSeedIdx] = useState<number>(0);
  const [colorMode, setColorMode] = useState<ColorMode>("window");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("pocket");

  const structureIndex = useMemo(() => {
    const map = new Map<string, Milestone5StructureRecord>();
    for (const s of data.structures) {
      map.set(`${s.accession}::${s.condition}::${s.seed_idx}`, s);
    }
    return map;
  }, [data.structures]);

  const leftRecord = useMemo(() => {
    const targetSeed = leftCond === "wt_ref" ? -1 : seedIdx;
    return structureIndex.get(`${backbone}::${leftCond}::${targetSeed}`) ?? null;
  }, [structureIndex, backbone, leftCond, seedIdx]);

  const rightRecord = useMemo(() => {
    return structureIndex.get(`${backbone}::${rightCond}::${seedIdx}`) ?? null;
  }, [structureIndex, backbone, rightCond, seedIdx]);

  const activeBackboneMeta = useMemo(
    () => data.backbones.find((b) => b.accession === backbone) ?? data.backbones[0],
    [data.backbones, backbone]
  );

  const canvasHeight = compact ? 340 : 385;

  return (
    <div className="atlas-card p-5 space-y-4">
      {/* Top Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[var(--accent)]" />
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Interactive 3D Active-Site Pocket Comparator — Gly193 z[22583] (84 AF3 Folds)
            </h3>
          </div>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5">
            Side-by-side local AlphaFold 3 structures (identical MSA-only, <span className="font-mono">templates=[]</span>) highlighting the 35-AA steered window, catalytic triad (<span className="font-mono">His57·Asp102·Ser195</span>), S1-pocket <span className="font-mono">189</span>, and oxyanion-hole <span className="font-mono">193 N–195 N</span> geometry.
          </p>
        </div>
        <span className="text-[10.5px] font-mono px-2.5 py-1 rounded-full border border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">
          Zero-Disk Local AF3 API · Read-Only
        </span>
      </div>

      {/* Controls Bar */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-6 gap-2.5 p-3 rounded-xl bg-[var(--surface-subtle)] border border-[var(--border)] text-xs">
        {/* Backbone */}
        <label className="space-y-1 lg:col-span-2">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            S1A Backbone
          </span>
          <select
            value={backbone}
            onChange={(e) => setBackbone(e.target.value)}
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]"
          >
            {data.backbones.map((b) => (
              <option key={b.accession} value={b.accession}>
                {b.short_label}
              </option>
            ))}
          </select>
        </label>

        {/* Left Reference */}
        <label className="space-y-1">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            Left (Reference)
          </span>
          <select
            value={leftCond}
            onChange={(e) => setLeftCond(e.target.value as LeftCondition)}
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]"
          >
            <option value="alpha_0">Baseline (α = 0)</option>
            <option value="wt_ref">AF3 WT Reference</option>
          </select>
        </label>

        {/* Right Steered */}
        <label className="space-y-1">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            Right (Steered)
          </span>
          <select
            value={rightCond}
            onChange={(e) => setRightCond(e.target.value as RightCondition)}
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]"
          >
            <option value="target_minus8s">Target −8σ</option>
            <option value="orth_minus8s">Orthogonal −8σ</option>
            <option value="target_plus8s">Target +8σ</option>
            <option value="orth_plus8s">Orthogonal +8σ</option>
          </select>
        </label>

        {/* Seed */}
        <label className="space-y-1">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            Seed (0–3)
          </span>
          <div className="grid grid-cols-4 gap-1">
            {[0, 1, 2, 3].map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSeedIdx(s)}
                className={`py-1.5 rounded-lg font-mono text-xs border transition-colors ${
                  seedIdx === s
                    ? "bg-[var(--accent)] text-white border-[var(--accent)] font-semibold"
                    : "bg-[var(--surface)] text-[var(--text-secondary)] border-[var(--border)] hover:border-[var(--accent)]"
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </label>

        {/* Color & Camera Toggles */}
        <div className="space-y-1">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            Color / Camera
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setColorMode((m) => (m === "window" ? "plddt" : "window"))}
              className="flex-1 inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[11px] font-medium text-[var(--text-primary)] hover:border-[var(--accent)]"
              title="Toggle Steered Window vs. pLDDT coloring"
            >
              <Layers className="h-3 w-3 text-[var(--accent)]" />
              <span>{colorMode === "window" ? "Window" : "pLDDT"}</span>
            </button>
            <button
              type="button"
              onClick={() => setCameraPreset((c) => (c === "pocket" ? "domain" : "pocket"))}
              className="flex-1 inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[11px] font-medium text-[var(--text-primary)] hover:border-[var(--accent)]"
              title="Toggle Active-Site Pocket Zoom vs. Full Domain View"
            >
              <Eye className="h-3 w-3 text-[var(--accent)]" />
              <span>{cameraPreset === "pocket" ? "Pocket" : "Domain"}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Active Backbone Domain Note + Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        <span>
          <strong className="text-[var(--text-primary)]">{activeBackboneMeta?.label}:</strong>{" "}
          {activeBackboneMeta?.domain_note}
        </span>
        <div className="flex flex-wrap items-center gap-3 font-mono text-[10.5px]">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            193N–195N ≤ 5.0 Å
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            193N–195N &gt; 5.0 Å
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            His57–Ser195
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-purple-500" />
            Asp102–His57
          </span>
        </div>
      </div>

      {/* Dual 3Dmol Canvases */}
      <div className="grid lg:grid-cols-2 gap-4">
        <PocketCanvas
          record={leftRecord}
          roleLabel="LEFT · REFERENCE"
          colorMode={colorMode}
          cameraPreset={cameraPreset}
          height={canvasHeight}
        />
        <PocketCanvas
          record={rightRecord}
          roleLabel="RIGHT · STEERED"
          colorMode={colorMode}
          cameraPreset={cameraPreset}
          height={canvasHeight}
        />
      </div>

      {/* Synchronized Comparison Strip */}
      {leftRecord && rightRecord && (
        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5">
          <div className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-tertiary)] mb-2.5">
            Synchronized Metric Comparison · {backbone} (Left: {CONDITION_META[leftRecord.condition]?.shortLabel} vs. Right: {CONDITION_META[rightRecord.condition]?.shortLabel}, Seed {seedIdx})
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5 text-xs">
            {[
              {
                label: "GDSGG[PA] Motif",
                left: leftRecord.has_gdsggp ? "Intact" : "Ablated",
                right: rightRecord.has_gdsggp ? "Intact" : "Ablated",
                alert: !rightRecord.has_gdsggp,
              },
              {
                label: "Catalytic Ser195",
                left: leftRecord.res195_aa === "S" ? "Ser195 Intact" : `${leftRecord.res195_aa || "?"}195 Mut`,
                right: rightRecord.res195_aa === "S" ? "Ser195 Intact" : `${rightRecord.res195_aa || "?"}195 Mut`,
                alert: rightRecord.res195_aa !== "S",
              },
              {
                label: "193 N – 195 N",
                left: fmtNum(leftRecord.oxyanion_n193_n195_dist_a, 2, " Å"),
                right: fmtNum(rightRecord.oxyanion_n193_n195_dist_a, 2, " Å"),
                alert: (rightRecord.oxyanion_n193_n195_dist_a ?? 0) > 5.0,
              },
              {
                label: "Local 35-AA pLDDT",
                left: fmtNum(leftRecord.local_window_plddt, 1),
                right: fmtNum(rightRecord.local_window_plddt, 1),
                alert: (rightRecord.local_window_plddt ?? 100) < 55,
              },
              {
                label: "Local 35-AA RMSD",
                left: fmtNum(leftRecord.local_window_ca_rmsd_vs_wt, 2, " Å"),
                right: fmtNum(rightRecord.local_window_ca_rmsd_vs_wt, 2, " Å"),
                alert: (rightRecord.local_window_ca_rmsd_vs_wt ?? 0) > 5.0,
              },
              {
                label: "Scaffold RMSD",
                left: fmtNum(leftRecord.scaffold_ca_rmsd_vs_wt, 2, " Å"),
                right: fmtNum(rightRecord.scaffold_ca_rmsd_vs_wt, 2, " Å"),
                alert: false,
              },
              {
                label: "AF3 pTM",
                left: fmtNum(leftRecord.ptm, 3),
                right: fmtNum(rightRecord.ptm, 3),
                alert: false,
              },
            ].map((item) => (
              <div
                key={item.label}
                className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-2.5 space-y-1"
              >
                <div className="text-[10.5px] text-[var(--text-tertiary)] truncate">{item.label}</div>
                <div className="flex items-baseline justify-between gap-1 font-mono text-[11px]">
                  <span className="text-[var(--text-secondary)]">L:</span>
                  <span className="font-medium text-[var(--text-primary)]">{item.left}</span>
                </div>
                <div className="flex items-baseline justify-between gap-1 font-mono text-[11px]">
                  <span className="text-[var(--text-secondary)]">R:</span>
                  <span
                    className={`font-semibold ${
                      item.alert ? "text-rose-600 dark:text-rose-400" : "text-[var(--text-primary)]"
                    }`}
                  >
                    {item.right}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {leftRecord && rightRecord && (
        <SequenceAlignmentDiff
          refLabel={CONDITION_META[leftRecord.condition]?.shortLabel ?? leftRecord.condition}
          steeredLabel={CONDITION_META[rightRecord.condition]?.shortLabel ?? rightRecord.condition}
          refSeq={leftRecord.window_sequence || leftRecord.completion_35aa}
          steeredSeq={rightRecord.window_sequence || rightRecord.completion_35aa}
          windowStart={leftRecord.window_start}
          windowEnd={leftRecord.window_end}
          landmarks={[
            {
              pos1Idx: leftRecord.gly193_1idx,
              shortLabel: "G193",
              fullName: "Oxyanion Gly193",
              chymPos: "193",
              role: "target",
            },
            {
              pos1Idx: leftRecord.ser195_1idx,
              shortLabel: "S195",
              fullName: "Catalytic Ser195",
              chymPos: "195",
              role: "collateral",
            },
          ]}
          motifSpans={[
            {
              label: "GDSGG[PA]",
              start1Idx: leftRecord.gly193_1idx,
              end1Idx: leftRecord.gly193_1idx + 5,
            },
          ]}
        />
      )}
    </div>
  );
}
