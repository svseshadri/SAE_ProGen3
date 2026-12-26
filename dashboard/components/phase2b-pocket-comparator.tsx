"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Eye, Layers, RotateCcw, Sparkles } from "lucide-react";
import type { Phase2bL4L6Data, Phase2bStructureRecord } from "@/lib/schemas";
import { SequenceAlignmentDiff } from "@/components/sequence-alignment-diff";

type LeftCondition = "baseline" | "wt_ref";
type RightCondition = "l4_l6_pos4" | "orth_l4_l6_pos4";
type ColorMode = "window" | "plddt";
type CameraPreset = "pocket" | "domain";

const COND_META: Record<string, { shortLabel: string; accent: string; badgeClass: string }> = {
  wt_ref: {
    shortLabel: "AF3 WT Ref",
    accent: "#059669",
    badgeClass: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  baseline: {
    shortLabel: "Baseline (0, 0)",
    accent: "#2563EB",
    badgeClass: "bg-blue-500/10 text-blue-700 dark:text-blue-300 border-blue-500/25",
  },
  l4_l6_pos4: {
    shortLabel: "L4 + L6 (+4σ, +4σ)",
    accent: "#DC2626",
    badgeClass: "bg-rose-500/10 text-rose-700 dark:text-rose-300 border-rose-500/25",
  },
  orth_l4_l6_pos4: {
    shortLabel: "Orth L4 + L6 (+4σ, +4σ)",
    accent: "#0D9488",
    badgeClass: "bg-teal-500/10 text-teal-700 dark:text-teal-300 border-teal-500/25",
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
  record: Phase2bStructureRecord | null;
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
          `/api/phase2b/structures/${encodeURIComponent(record.structure_id)}`,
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
        const isDark = document.documentElement.classList.contains("dark");
        const viewer = mol.createViewer(containerRef.current, {
          backgroundColor: isDark ? "#0D1117" : "#F8FAFC",
          antialias: true,
        });
        viewer.addModel(cifText, "cif");
        viewerRef.current = viewer;
        setStatus("ready");
        setModelVersion((v) => v + 1);
      } catch {
        if (!cancelled) setStatus("unavailable");
      }
    }

    loadCif();
    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [record?.structure_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || status !== "ready" || !record) return;

    const isDark = document.documentElement.classList.contains("dark");
    viewer.setBackgroundColor(isDark ? "#0D1117" : "#F8FAFC");
    viewer.removeAllLabels();
    viewer.removeAllShapes();

    const meta = COND_META[record.condition] ?? COND_META.baseline;
    const winStart = record.window_start_1idx;
    const winEnd = record.window_end_1idx;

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
            color: isDark ? "#334155" : "#CBD5E1",
            thickness: 0.36,
            opacity: 0.78,
          },
        }
      );
      const winList: number[] = [];
      for (let p = winStart; p <= winEnd; p++) winList.push(p);
      viewer.setStyle(
        { resi: winList },
        {
          cartoon: {
            color: meta.accent,
            thickness: 0.56,
            opacity: 0.98,
          },
        }
      );
    }

    // Highlight key catalytic triad, oxyanion hole, S1-pocket & disulfide residues
    const keyResidues: Array<{ resi: number; label: string; color: string }> = [
      { resi: record.his57_1idx, label: `${record.res57_aa || "H"}57`, color: "#8B5CF6" },
      { resi: record.asp102_1idx, label: `${record.res102_aa || "D"}102`, color: "#EC4899" },
      { resi: record.pos189_1idx, label: `${record.aligned_res189_aa || record.completion_aa189 || "?"}189`, color: record.is_d189_to_chym189_switch ? "#F59E0B" : "#2563EB" },
      { resi: record.cys191_1idx, label: `${record.aligned_res191_aa || "C"}191`, color: "#EAB308" },
      { resi: record.gly193_1idx, label: `${record.res193_aa || "G"}193`, color: "#06B6D4" },
      { resi: record.ser195_1idx, label: `${record.res195_aa || "S"}195`, color: record.res195_aa === "S" ? "#10B981" : "#EF4444" },
      { resi: record.gly216_1idx, label: `${record.aligned_res216_aa || "G"}216`, color: "#0EA5E9" },
      { resi: record.cys220_1idx, label: `${record.aligned_res220_aa || "?"}220`, color: record.cys191_c220_intact ? "#EAB308" : "#EF4444" },
    ];

    const model = viewer.getModel();
    const labelBg = isDark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.92)";
    const labelFg = isDark ? "#F8FAFC" : "#0F172A";

    const findAtom = (resi: number, atomName: string) => {
      if (!model) return null;
      const atoms = model.selectedAtoms({ resi, atom: atomName });
      return atoms && atoms.length > 0 ? atoms[0] : null;
    };

    for (const kr of keyResidues) {
      viewer.addStyle(
        { resi: kr.resi },
        {
          stick: { color: kr.color, radius: 0.2 },
        }
      );
      const ca = findAtom(kr.resi, "CA");
      if (ca) {
        viewer.addLabel(kr.label, {
          position: { x: ca.x, y: ca.y, z: ca.z },
          backgroundColor: labelBg,
          fontColor: labelFg,
          fontSize: 10,
          borderColor: kr.color,
          borderThickness: 1,
          inFront: true,
        });
      }
    }

    const drawDist = (
      a: { x: number; y: number; z: number } | null,
      b: { x: number; y: number; z: number } | null,
      color: string,
      tag: string
    ) => {
      if (!a || !b) return;
      const d = dist3d(a, b);
      viewer.addCylinder({
        start: { x: a.x, y: a.y, z: a.z },
        end: { x: b.x, y: b.y, z: b.z },
        radius: 0.09,
        color,
        dashed: true,
        dashLength: 0.35,
        gapLength: 0.25,
      });
      const mid = midpoint3d(a, b);
      viewer.addLabel(`${tag} ${d.toFixed(2)} Å`, {
        position: mid,
        backgroundColor: labelBg,
        fontColor: color,
        fontSize: 9,
        borderColor: color,
        borderThickness: 1,
        inFront: true,
      });
    };

    // 1. Oxyanion hole: 193 N - 195 N
    const n193 = findAtom(record.gly193_1idx, "N");
    const n195 = findAtom(record.ser195_1idx, "N");
    const oxyColor = (record.oxyanion_n193_n195_dist_a ?? 4.3) > 5.0 ? "#EF4444" : "#10B981";
    drawDist(n193, n195, oxyColor, "Oxy");

    // 2. Catalytic triad: His57 NE2 - Ser195 OG (when Ser195 intact) & Asp102 OD1 - His57 ND1
    if (record.res195_aa === "S") {
      drawDist(findAtom(record.his57_1idx, "NE2"), findAtom(record.ser195_1idx, "OG"), "#8B5CF6", "Triad");
    }
    drawDist(findAtom(record.asp102_1idx, "OD1") ?? findAtom(record.asp102_1idx, "OD2"), findAtom(record.his57_1idx, "ND1"), "#EC4899", "D102-H57");

    // 3. S1 pocket width: 189 CA - 216 CA
    drawDist(findAtom(record.pos189_1idx, "CA"), findAtom(record.gly216_1idx, "CA"), "#F59E0B", "S1");

    // 4. Cys191 SG - Cys220 SG disulfide
    if (record.cys191_c220_intact) {
      drawDist(findAtom(record.cys191_1idx, "SG"), findAtom(record.cys220_1idx, "SG"), "#EAB308", "S–S");
    }

    if (cameraPreset === "pocket") {
      viewer.zoomTo({
        resi: [
          record.his57_1idx,
          record.asp102_1idx,
          record.pos189_1idx,
          record.gly193_1idx,
          record.ser195_1idx,
          record.gly216_1idx,
        ],
      });
      viewer.zoom(0.82);
    } else {
      viewer.zoomTo();
    }
    viewer.render();
  }, [status, modelVersion, colorMode, cameraPreset, themeTick, record]);

  const meta = record ? COND_META[record.condition] ?? COND_META.baseline : COND_META.baseline;

  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
      <div className="px-3.5 py-2.5 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
            {roleLabel}
          </span>
          <span className={`px-2 py-0.5 rounded-full border text-[11px] font-medium ${meta.badgeClass}`}>
            {meta.shortLabel}
          </span>
          {record?.is_d189_to_chym189_switch && (
            <span className="px-2 py-0.5 rounded-full border border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300 text-[10px] font-semibold">
              Chym189 Switched ({record.wt_aa189}→{record.aligned_res189_aa || record.completion_aa189})
            </span>
          )}
        </div>
        {record && (
          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
            pTM {fmtNum(record.ptm, 2)} · 40-AA pLDDT {fmtNum(record.local_40aa_plddt, 1)}
          </span>
        )}
      </div>

      <div className="relative" style={{ height }}>
        <div ref={containerRef} className="w-full h-full" />
        {status === "loading" && (
          <div className="absolute inset-0 flex items-center justify-center bg-[var(--surface)]/80 text-xs text-[var(--text-secondary)]">
            Loading local AF3 .cif…
          </div>
        )}
        {status === "unavailable" && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-[var(--surface)]/90 text-xs text-[var(--text-secondary)] p-4 text-center">
            <AlertCircle className="h-4 w-4 text-amber-500" />
            <span>AF3 .cif structure unavailable for this selection.</span>
          </div>
        )}
      </div>
    </div>
  );
}

export function Phase2bPocketComparator({ data }: { data: Phase2bL4L6Data }) {
  const [backbone, setBackbone] = useState<string>("P00760");
  const [leftCond, setLeftCond] = useState<LeftCondition>("baseline");
  const [rightCond, setRightCond] = useState<RightCondition>("l4_l6_pos4");
  const [pairSlot, setPairSlot] = useState<number>(0);
  const [colorMode, setColorMode] = useState<ColorMode>("window");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("pocket");

  const slotOptions = useMemo(() => {
    const tgt = data.structures
      .filter((s) => s.accession === backbone && s.condition === "l4_l6_pos4")
      .sort((a, b) => a.pair_slot - b.pair_slot);
    return tgt.map((s) => ({
      pair_slot: s.pair_slot,
      seed_idx: s.seed_idx,
      aa189: s.aligned_res189_aa || s.completion_aa189 || "?",
      switched: s.is_d189_to_chym189_switch,
      ser195Intact: s.res195_aa === "S",
    }));
  }, [data.structures, backbone]);

  const activeSeedIdx = slotOptions[pairSlot]?.seed_idx ?? slotOptions[0]?.seed_idx ?? 0;

  const leftRecord = useMemo(() => {
    if (leftCond === "wt_ref") {
      return data.structures.find((s) => s.accession === backbone && s.condition === "wt_ref") ?? null;
    }
    return (
      data.structures.find(
        (s) => s.accession === backbone && s.condition === "baseline" && s.seed_idx === activeSeedIdx
      ) ?? null
    );
  }, [data.structures, backbone, leftCond, activeSeedIdx]);

  const rightRecord = useMemo(() => {
    return (
      data.structures.find(
        (s) => s.accession === backbone && s.condition === rightCond && s.seed_idx === activeSeedIdx
      ) ?? null
    );
  }, [data.structures, backbone, rightCond, activeSeedIdx]);

  const bbMeta = data.backbones.find((b) => b.accession === backbone);

  const metricRows: Array<{ label: string; left: string; right: string }> = [
    {
      label: "Aligned Pos 189",
      left: leftRecord ? `${leftRecord.aligned_res189_aa || leftRecord.completion_aa189 || "?"} (${leftRecord.pos189_class})` : "—",
      right: rightRecord ? `${rightRecord.aligned_res189_aa || rightRecord.completion_aa189 || "?"} (${rightRecord.pos189_class})` : "—",
    },
    {
      label: "GDSGG[PA] (193–198) RMSD",
      left: fmtNum(leftRecord?.gdsggp_193_198_ca_rmsd_wt_a, 3, " Å"),
      right: fmtNum(rightRecord?.gdsggp_193_198_ca_rmsd_wt_a, 3, " Å"),
    },
    {
      label: "Oxyanion 193 N – 195 N",
      left: fmtNum(leftRecord?.oxyanion_n193_n195_dist_a, 2, " Å"),
      right: fmtNum(rightRecord?.oxyanion_n193_n195_dist_a, 2, " Å"),
    },
    {
      label: "Triad H57–S195 / D102–H57",
      left: `${fmtNum(leftRecord?.his57_ne2_ser195_og_dist_a, 2)} / ${fmtNum(leftRecord?.asp102_od_his57_nd1_dist_a, 2)} Å`,
      right: `${fmtNum(rightRecord?.his57_ne2_ser195_og_dist_a, 2)} / ${fmtNum(rightRecord?.asp102_od_his57_nd1_dist_a, 2)} Å`,
    },
    {
      label: "S1 Width (189 Cα – 216 Cα)",
      left: fmtNum(leftRecord?.s1_width_189ca_216ca_a, 2, " Å"),
      right: fmtNum(rightRecord?.s1_width_189ca_216ca_a, 2, " Å"),
    },
    {
      label: "Cys191–Cys220 Disulfide",
      left: leftRecord?.cys191_c220_intact ? `Intact (${fmtNum(leftRecord.disulfide_c191_c220_sg_a, 2)} Å)` : "Absent / Mutated",
      right: rightRecord?.cys191_c220_intact ? `Intact (${fmtNum(rightRecord.disulfide_c191_c220_sg_a, 2)} Å)` : "Absent / Mutated",
    },
    {
      label: "Local 40-AA pLDDT",
      left: fmtNum(leftRecord?.local_40aa_plddt, 1),
      right: fmtNum(rightRecord?.local_40aa_plddt, 1),
    },
    {
      label: "Scaffold RMSD / Global pTM",
      left: `${fmtNum(leftRecord?.scaffold_ca_rmsd_wt_a, 2, " Å")} · ${fmtNum(leftRecord?.ptm, 2)}`,
      right: `${fmtNum(rightRecord?.scaffold_ca_rmsd_wt_a, 2, " Å")} · ${fmtNum(rightRecord?.ptm, 2)}`,
    },
  ];

  return (
    <div className="space-y-4">
      {/* Control Bar */}
      <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-2)]/60 p-3.5 space-y-3">
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div className="flex items-center gap-1.5">
            <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span className="font-medium text-[var(--text-secondary)]">Backbone:</span>
            <select
              value={backbone}
              onChange={(e) => {
                setBackbone(e.target.value);
                setPairSlot(0);
              }}
              className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-xs font-mono text-[var(--text-primary)]"
            >
              {data.backbones.map((b) => (
                <option key={b.accession} value={b.accession}>
                  {b.short_label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="font-medium text-[var(--text-secondary)]">Left:</span>
            <select
              value={leftCond}
              onChange={(e) => setLeftCond(e.target.value as LeftCondition)}
              className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-xs text-[var(--text-primary)]"
            >
              <option value="baseline">Baseline (0, 0)</option>
              <option value="wt_ref">AF3 WT Reference</option>
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="font-medium text-[var(--text-secondary)]">Right:</span>
            <select
              value={rightCond}
              onChange={(e) => setRightCond(e.target.value as RightCondition)}
              className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-xs text-[var(--text-primary)]"
            >
              <option value="l4_l6_pos4">L4 + L6 (+4σ, +4σ)</option>
              <option value="orth_l4_l6_pos4">Orth L4 + L6 (+4σ, +4σ)</option>
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <Sparkles className="h-3.5 w-3.5 text-amber-500" />
            <span className="font-medium text-[var(--text-secondary)]">Matched Seed:</span>
            <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5">
              {slotOptions.map((opt, idx) => (
                <button
                  key={opt.seed_idx}
                  type="button"
                  onClick={() => setPairSlot(idx)}
                  className={`px-2 py-0.5 rounded-md text-[11px] font-mono transition-colors ${
                    pairSlot === idx
                      ? "bg-[var(--accent)] text-white"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  s{opt.seed_idx} ({opt.aa189}189{opt.switched ? "★" : ""})
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5 ml-auto">
            <button
              type="button"
              onClick={() => setColorMode((m) => (m === "window" ? "plddt" : "window"))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[11px] text-[var(--text-primary)] hover:border-[var(--accent)]"
            >
              <Eye className="h-3 w-3" />
              {colorMode === "window" ? "40-AA Window vs Scaffold" : "Per-Residue pLDDT"}
            </button>
            <button
              type="button"
              onClick={() => setCameraPreset((c) => (c === "pocket" ? "domain" : "pocket"))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[11px] text-[var(--text-primary)] hover:border-[var(--accent)]"
            >
              <RotateCcw className="h-3 w-3" />
              {cameraPreset === "pocket" ? "Zoom S1 Pocket & Triad" : "Full Domain View"}
            </button>
          </div>
        </div>
        {bbMeta && (
          <p className="text-[11px] text-[var(--text-secondary)]">
            <span className="font-medium text-[var(--text-primary)]">{bbMeta.label}:</span> {bbMeta.domain_note}
          </p>
        )}
      </div>

      {/* Dual 3D Viewers */}
      <div className="grid lg:grid-cols-2 gap-4">
        <PocketCanvas
          record={leftRecord}
          roleLabel="Reference"
          colorMode={colorMode}
          cameraPreset={cameraPreset}
        />
        <PocketCanvas
          record={rightRecord}
          roleLabel="Steered"
          colorMode={colorMode}
          cameraPreset={cameraPreset}
        />
      </div>

      {/* Synchronized Comparison Strip */}
      <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-[var(--border)] bg-[var(--surface-2)]/50 text-[var(--text-secondary)]">
              <th className="text-left py-2 px-3 font-medium">3D Structural Metric</th>
              <th className="text-right py-2 px-3 font-medium">
                Left ({COND_META[leftCond]?.shortLabel})
              </th>
              <th className="text-right py-2 px-3 font-medium">
                Right ({COND_META[rightCond]?.shortLabel})
              </th>
            </tr>
          </thead>
          <tbody>
            {metricRows.map((row) => (
              <tr key={row.label} className="border-b border-[var(--border)]/60 last:border-0">
                <td className="py-1.5 px-3 text-[var(--text-secondary)]">{row.label}</td>
                <td className="py-1.5 px-3 text-right font-mono text-[var(--text-primary)]">{row.left}</td>
                <td className="py-1.5 px-3 text-right font-mono font-medium text-[var(--text-primary)]">{row.right}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {leftRecord && rightRecord && (
        <SequenceAlignmentDiff
          refLabel={COND_META[leftRecord.condition]?.shortLabel ?? leftRecord.condition}
          steeredLabel={COND_META[rightRecord.condition]?.shortLabel ?? rightRecord.condition}
          refSeq={leftRecord.window_sequence || leftRecord.completion_40aa}
          steeredSeq={rightRecord.window_sequence || rightRecord.completion_40aa}
          windowStart={leftRecord.window_start}
          windowEnd={leftRecord.window_end}
          landmarks={[
            {
              pos1Idx: leftRecord.pos189_1idx,
              shortLabel: "189",
              fullName: "S1 Pocket pos 189",
              chymPos: "189",
              role: "target",
            },
            {
              pos1Idx: leftRecord.cys191_1idx,
              shortLabel: "C191",
              fullName: "Disulfide Cys191",
              chymPos: "191",
              role: "collateral",
            },
            {
              pos1Idx: leftRecord.gly193_1idx,
              shortLabel: "G193",
              fullName: "Oxyanion Gly193",
              chymPos: "193",
              role: "motif",
            },
            {
              pos1Idx: leftRecord.ser195_1idx,
              shortLabel: "S195",
              fullName: "Catalytic Ser195",
              chymPos: "195",
              role: "collateral",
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
              label: "GDSGG[PA]",
              start1Idx: leftRecord.gly193_1idx,
              end1Idx: leftRecord.gly193_1idx + 5,
            },
            {
              label: "SWG216",
              start1Idx: leftRecord.gly216_1idx - 2,
              end1Idx: leftRecord.gly216_1idx,
            },
          ]}
        />
      )}
    </div>
  );
}
