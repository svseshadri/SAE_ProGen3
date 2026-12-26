"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Eye, Layers, RotateCcw, Sparkles } from "lucide-react";
import type { Milestone5bStructureRecord, Milestone5bVal213Data } from "@/lib/schemas";
import { SequenceAlignmentDiff } from "@/components/sequence-alignment-diff";

type LeftCondition = "alpha_0" | "wt_ref";
type RightCondition = "target_minus8s" | "orth_minus8s" | "target_plus8s" | "orth_plus8s";
type ColorMode = "window" | "plddt";
type CameraPreset = "strand" | "domain";

const COND_META: Record<string, { shortLabel: string; accent: string; badgeClass: string }> = {
  wt_ref: {
    shortLabel: "WT Ref",
    accent: "#059669",
    badgeClass: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  alpha_0: {
    shortLabel: "Baseline (α=0)",
    accent: "#10B981",
    badgeClass: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  target_minus8s: {
    shortLabel: "Target −8σ (SWG+)",
    accent: "#4F46E5",
    badgeClass: "bg-indigo-500/10 text-indigo-700 dark:text-indigo-300 border-indigo-500/25",
  },
  orth_minus8s: {
    shortLabel: "Orth −8σ",
    accent: "#D97706",
    badgeClass: "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25",
  },
  target_plus8s: {
    shortLabel: "Target +8σ (SWG−)",
    accent: "#DC2626",
    badgeClass: "bg-rose-500/10 text-rose-700 dark:text-rose-300 border-rose-500/25",
  },
  orth_plus8s: {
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

function StrandCanvas({
  record,
  roleLabel,
  colorMode,
  cameraPreset,
  height = 380,
}: {
  record: Milestone5bStructureRecord | null;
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
          `/api/milestone5b/structures/${encodeURIComponent(record.structure_id)}`,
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

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !record || status !== "ready") return;

    const dark = document.documentElement.classList.contains("dark");
    const scaffoldColor = dark ? "#334155" : "#CBD5E1";
    const condMeta = COND_META[record.condition] ?? COND_META.alpha_0;

    try {
      viewer.setBackgroundColor(dark ? "#0B0F17" : "#F8FAFC", 0);
      viewer.removeAllLabels();
      viewer.removeAllShapes();
      viewer.setStyle({}, {});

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
        const winResis: number[] = [];
        for (let r = record.window_start_1idx; r <= record.window_end_1idx; r++) {
          winResis.push(r);
        }
        viewer.setStyle(
          { resi: winResis },
          {
            cartoon: {
              color: condMeta.accent,
              thickness: 0.55,
              opacity: 0.98,
            },
          }
        );
      }

      const keyResidues = [
        {
          resi: record.val213_1idx,
          label: record.res213_aa === "V" ? "Val213" : `${record.res213_aa || "?"}213`,
          color: "#6366F1",
        },
        {
          resi: record.ser214_1idx,
          label: record.res214_aa === "S" || record.res214_aa === "T" ? `${record.res214_aa}214` : `${record.res214_aa || "?"}214 [mut]`,
          color: record.res214_aa === "S" || record.res214_aa === "T" ? "#10B981" : "#EF4444",
        },
        {
          resi: record.trp215_1idx,
          label: record.res215_aa === "W" ? "Trp215" : `${record.res215_aa || "?"}215 [mut]`,
          color: record.res215_aa === "W" ? "#0EA5E9" : "#EF4444",
        },
        {
          resi: record.gly216_1idx,
          label: record.res216_aa === "G" ? "Gly216" : `${record.res216_aa || "?"}216 [mut]`,
          color: record.res216_aa === "G" ? "#10B981" : "#EF4444",
        },
        {
          resi: record.cys191_1idx,
          label: "Cys191",
          color: "#F59E0B",
        },
        {
          resi: record.cys220_1idx,
          label: record.res220_aa === "C" ? "Cys220" : `${record.res220_aa || "?"}220 [no S-S]`,
          color: record.res220_aa === "C" ? "#F59E0B" : "#EF4444",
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
            position: { x: ca.x, y: ca.y + 0.85, z: ca.z },
            backgroundColor: dark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.92)",
            fontColor: kr.color,
            fontSize: 10.5,
            fontOpacity: 1,
            borderThickness: 1,
            borderColor: kr.color,
            inFront: true,
          });
        }
      }

      const findAtom = (resi: number, atomName: string) => {
        const list = model?.selectedAtoms({ resi, atom: atomName }) ?? [];
        return list.length > 0 ? list[0] : null;
      };

      // 1. Ser214 CA - Gly216 CA span (~7.33 A)
      const ca214 = findAtom(record.ser214_1idx, "CA");
      const ca216 = findAtom(record.gly216_1idx, "CA");
      if (ca214 && ca216) {
        const dSpan = record.ser214_ca_gly216_ca_dist_a ?? dist3d(ca214, ca216);
        viewer.addCylinder({
          start: { x: ca214.x, y: ca214.y, z: ca214.z },
          end: { x: ca216.x, y: ca216.y, z: ca216.z },
          radius: 0.1,
          dashed: true,
          dashLength: 0.3,
          gapLength: 0.2,
          color: "#0EA5E9",
        });
        viewer.addLabel(`S214–G216 Cα: ${dSpan.toFixed(2)} Å`, {
          position: midpoint3d(ca214, ca216),
          backgroundColor: "rgba(3,105,161,0.90)",
          fontColor: "#FFFFFF",
          fontSize: 10.5,
          inFront: true,
        });
      }

      // 2. Cys191 SG - Cys220 SG disulfide (~1.95 A)
      if (record.res191_aa === "C" && record.res220_aa === "C") {
        const sg191 = findAtom(record.cys191_1idx, "SG");
        const sg220 = findAtom(record.cys220_1idx, "SG");
        if (sg191 && sg220) {
          const dSS = record.cys191_sg_cys220_sg_dist_a ?? dist3d(sg191, sg220);
          const ssBroken = dSS > 2.5;
          viewer.addCylinder({
            start: { x: sg191.x, y: sg191.y, z: sg191.z },
            end: { x: sg220.x, y: sg220.y, z: sg220.z },
            radius: 0.11,
            dashed: true,
            dashLength: 0.25,
            gapLength: 0.18,
            color: ssBroken ? "#EF4444" : "#F59E0B",
          });
          viewer.addLabel(`C191–C220 S–S: ${dSS.toFixed(2)} Å`, {
            position: midpoint3d(sg191, sg220),
            backgroundColor: ssBroken ? "rgba(185,28,28,0.92)" : "rgba(180,83,9,0.92)",
            fontColor: "#FFFFFF",
            fontSize: 10.5,
            inFront: true,
          });
        }
      }

      if (cameraPreset === "strand") {
        viewer.zoomTo({
          resi: [
            record.val213_1idx,
            record.ser214_1idx,
            record.trp215_1idx,
            record.gly216_1idx,
            record.cys191_1idx,
            record.cys220_1idx,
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
    if (cameraPreset === "strand") {
      viewer.zoomTo({
        resi: [
          record.val213_1idx,
          record.ser214_1idx,
          record.trp215_1idx,
          record.gly216_1idx,
          record.cys191_1idx,
          record.cys220_1idx,
        ],
      });
      viewer.zoom(0.88);
    } else {
      viewer.zoomTo();
    }
    viewer.render();
  };

  const condMeta = record ? COND_META[record.condition] ?? COND_META.alpha_0 : COND_META.alpha_0;

  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] overflow-hidden flex flex-col">
      <div className="px-3.5 py-2.5 border-b border-[var(--border)] bg-[var(--surface)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            {roleLabel}
          </span>
          <span className={`text-[11px] font-mono font-semibold px-2 py-0.5 rounded-full border ${condMeta.badgeClass}`}>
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
        >
          <RotateCcw className="h-3 w-3" />
          <span>Reset</span>
        </button>
      </div>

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
              25-AA Window: {record.window_start_1idx}–{record.window_end_1idx}
            </span>
            <span
              className={`px-2 py-0.5 rounded border font-semibold ${
                record.res220_aa === "C"
                  ? "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/35"
                  : "bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35"
              }`}
            >
              {record.res220_aa === "C"
                ? `C191–C220: ${fmtNum(record.cys191_sg_cys220_sg_dist_a, 2, " Å")}`
                : "Cys220 Mutated (No S–S)"}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

export function Val213StrandComparator({
  data,
  compact = false,
}: {
  data: Milestone5bVal213Data;
  compact?: boolean;
}) {
  const [backbone, setBackbone] = useState<string>("P00766");
  const [leftCond, setLeftCond] = useState<LeftCondition>("alpha_0");
  const [rightCond, setRightCond] = useState<RightCondition>("target_minus8s");
  const [seedIdx, setSeedIdx] = useState<number>(0);
  const [colorMode, setColorMode] = useState<ColorMode>("window");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("strand");

  const structureIndex = useMemo(() => {
    const map = new Map<string, Milestone5bStructureRecord>();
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
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[var(--accent)]" />
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Interactive 3D SWG216 β-Strand &amp; Disulfide Comparator — Val213 z[6413] (84 AF3 Folds)
            </h3>
          </div>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5">
            Side-by-side local AlphaFold 3 structures (<span className="font-mono">templates=[]</span>) highlighting the 25-AA generated window, substrate-binding <span className="font-mono">Val213–Ser214–Trp215–Gly216</span> β-strand, and downstream <span className="font-mono">Cys191–Cys220</span> disulfide bridge.
          </p>
        </div>
        <span className="text-[10.5px] font-mono px-2.5 py-1 rounded-full border border-indigo-500/25 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300">
          Inverted Bipolar · −8σ Enhances SWG
        </span>
      </div>

      <div className="grid sm:grid-cols-2 lg:grid-cols-6 gap-2.5 p-3 rounded-xl bg-[var(--surface-subtle)] border border-[var(--border)] text-xs">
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

        <label className="space-y-1">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            Right (Steered)
          </span>
          <select
            value={rightCond}
            onChange={(e) => setRightCond(e.target.value as RightCondition)}
            className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]"
          >
            <option value="target_minus8s">Target −8σ (100% SWG)</option>
            <option value="orth_minus8s">Orthogonal −8σ</option>
            <option value="target_plus8s">Target +8σ (SWG−)</option>
            <option value="orth_plus8s">Orthogonal +8σ</option>
          </select>
        </label>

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

        <div className="space-y-1">
          <span className="block text-[10.5px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            Color / Camera
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setColorMode((m) => (m === "window" ? "plddt" : "window"))}
              className="flex-1 inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[11px] font-medium text-[var(--text-primary)] hover:border-[var(--accent)]"
            >
              <Layers className="h-3 w-3 text-[var(--accent)]" />
              <span>{colorMode === "window" ? "Window" : "pLDDT"}</span>
            </button>
            <button
              type="button"
              onClick={() => setCameraPreset((c) => (c === "strand" ? "domain" : "strand"))}
              className="flex-1 inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[11px] font-medium text-[var(--text-primary)] hover:border-[var(--accent)]"
            >
              <Eye className="h-3 w-3 text-[var(--accent)]" />
              <span>{cameraPreset === "strand" ? "SWG216" : "Domain"}</span>
            </button>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        <span>
          <strong className="text-[var(--text-primary)]">{activeBackboneMeta?.label}:</strong>{" "}
          {activeBackboneMeta?.domain_note}
        </span>
        <div className="flex flex-wrap items-center gap-3 font-mono text-[10.5px]">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-sky-500" />
            S214–G216 Cα (~7.33 Å)
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            C191–C220 S–S (~1.95 Å)
          </span>
        </div>
      </div>

      <div className="grid lg:grid-cols-2 gap-4">
        <StrandCanvas
          record={leftRecord}
          roleLabel="LEFT · REFERENCE"
          colorMode={colorMode}
          cameraPreset={cameraPreset}
          height={canvasHeight}
        />
        <StrandCanvas
          record={rightRecord}
          roleLabel="RIGHT · STEERED"
          colorMode={colorMode}
          cameraPreset={cameraPreset}
          height={canvasHeight}
        />
      </div>

      {leftRecord && rightRecord && (
        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5">
          <div className="text-[11px] font-mono uppercase tracking-wider text-[var(--text-tertiary)] mb-2.5">
            Synchronized Metric Comparison · {backbone} (Left: {COND_META[leftRecord.condition]?.shortLabel} vs. Right: {COND_META[rightRecord.condition]?.shortLabel}, Seed {seedIdx})
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5 text-xs">
            {[
              {
                label: "[S/T]WG Motif",
                left: leftRecord.has_swg ? "Intact" : "Ablated",
                right: rightRecord.has_swg ? "Intact" : "Ablated",
                alert: !rightRecord.has_swg,
              },
              {
                label: "Cys220 S–S",
                left: leftRecord.res220_aa === "C" ? fmtNum(leftRecord.cys191_sg_cys220_sg_dist_a, 2, " Å") : "Mutated",
                right: rightRecord.res220_aa === "C" ? fmtNum(rightRecord.cys191_sg_cys220_sg_dist_a, 2, " Å") : "Mutated",
                alert: rightRecord.res220_aa !== "C",
              },
              {
                label: "SWG216 RMSD",
                left: fmtNum(leftRecord.swg213_217_ca_rmsd_vs_wt, 3, " Å"),
                right: fmtNum(rightRecord.swg213_217_ca_rmsd_vs_wt, 3, " Å"),
                alert: (rightRecord.swg213_217_ca_rmsd_vs_wt ?? 0) > 0.5,
              },
              {
                label: "Local 25-AA pLDDT",
                left: fmtNum(leftRecord.local_window_plddt, 1),
                right: fmtNum(rightRecord.local_window_plddt, 1),
                alert: (rightRecord.local_window_plddt ?? 100) < 70,
              },
              {
                label: "Local 25-AA RMSD",
                left: fmtNum(leftRecord.local_window_ca_rmsd_vs_wt, 2, " Å"),
                right: fmtNum(rightRecord.local_window_ca_rmsd_vs_wt, 2, " Å"),
                alert: (rightRecord.local_window_ca_rmsd_vs_wt ?? 0) > 2.5,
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
          refLabel={COND_META[leftRecord.condition]?.shortLabel ?? leftRecord.condition}
          steeredLabel={COND_META[rightRecord.condition]?.shortLabel ?? rightRecord.condition}
          refSeq={leftRecord.window_sequence || leftRecord.completion_25aa}
          steeredSeq={rightRecord.window_sequence || rightRecord.completion_25aa}
          windowStart={leftRecord.window_start}
          windowEnd={leftRecord.window_end}
          landmarks={[
            {
              pos1Idx: leftRecord.val213_1idx,
              shortLabel: "V213",
              fullName: "Target Val213",
              chymPos: "213",
              role: "target",
            },
            {
              pos1Idx: leftRecord.ser214_1idx,
              shortLabel: "S214",
              fullName: "SWG216 Ser214",
              chymPos: "214",
              role: "motif",
            },
            {
              pos1Idx: leftRecord.trp215_1idx,
              shortLabel: "W215",
              fullName: "SWG216 Trp215",
              chymPos: "215",
              role: "target",
            },
            {
              pos1Idx: leftRecord.gly216_1idx,
              shortLabel: "G216",
              fullName: "SWG216 Gly216",
              chymPos: "216",
              role: "motif",
            },
            {
              pos1Idx: leftRecord.cys220_1idx,
              shortLabel: "C220",
              fullName: "Disulfide Cys220",
              chymPos: "220",
              role: "collateral",
            },
          ]}
          motifSpans={[
            {
              label: "SWG216",
              start1Idx: leftRecord.ser214_1idx,
              end1Idx: leftRecord.gly216_1idx,
            },
          ]}
        />
      )}
    </div>
  );
}
