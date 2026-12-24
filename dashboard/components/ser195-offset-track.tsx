"use client";

import React from "react";
import { fmtOffset } from "@/lib/format";

const S1A_LANDMARKS = [
  { name: "His57", offset: -140, color: "#635BFF", role: "Catalytic base" },
  { name: "Cys42–58", offset: -139, color: "#06B6D4", role: "Active-site disulfide" },
  { name: "Asp102", offset: -94, color: "#635BFF", role: "Catalytic acid" },
  { name: "Asp189", offset: -6, color: "#10B981", role: "S1 specificity base" },
  { name: "Cys191", offset: -4, color: "#06B6D4", role: "S1 disulfide" },
  { name: "Gly193", offset: -2, color: "#F59E0B", role: "Oxyanion hole" },
  { name: "Ser195", offset: 0, color: "#EF4444", role: "Catalytic nucleophile" },
  { name: "Val213", offset: 14, color: "#10B981", role: "S1 pocket entry" },
  { name: "SWG216", offset: 17, color: "#10B981", role: "S1 pocket wall" },
  { name: "PGVYTK", offset: 31, color: "#10B981", role: "C-term S1 wall" },
];

export function Ser195OffsetTrack({
  latentId,
  offsetSer195,
  iqrSer195,
  dominantAa,
}: {
  latentId: number;
  offsetSer195: number | null;
  iqrSer195: number | null;
  dominantAa: string | null;
}) {
  const minX = -180;
  const maxX = 55;
  const toPct = (v: number) => Math.max(2, Math.min(98, ((v - minX) / (maxX - minX)) * 100));

  const hasOffset = offsetSer195 != null && Number.isFinite(offsetSer195);
  const halfIqr = (iqrSer195 ?? 0) / 2;

  return (
    <div className="atlas-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold">Ser195-Anchored S1A Structural Coordinate Track</h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Median peak activation position relative to catalytic Ser195 (0 AA) across S1A discovery proteins.
          </p>
        </div>
        <div className="font-mono text-xs px-2.5 py-1 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)]">
          z[{latentId}]: {fmtOffset(offsetSer195)} {iqrSer195 != null ? `(IQR ${iqrSer195.toFixed(1)} AA)` : ""}{" "}
          {dominantAa ? `· Peak AA: ${dominantAa}` : ""}
        </div>
      </div>

      <div className="relative pt-8 pb-10 px-2">
        {/* Backbone axis */}
        <div className="h-2 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)] relative">
          {/* Canonical S1A landmarks */}
          {S1A_LANDMARKS.map((lm, idx) => {
            const left = toPct(lm.offset);
            const stagger = idx % 2 === 0 ? "top-5" : "top-9";
            return (
              <div key={lm.name} style={{ left: `${left}%` }} className="absolute top-0 -translate-x-1/2">
                <div className="h-3.5 w-0.5 -mt-0.5 mx-auto" style={{ backgroundColor: lm.color }} />
                <div
                  className={`absolute ${stagger} left-1/2 -translate-x-1/2 whitespace-nowrap text-[10px] font-mono text-[var(--text-secondary)]`}
                  title={`${lm.name}: ${lm.role} (${lm.offset} AA)`}
                >
                  {lm.name}
                </div>
              </div>
            );
          })}

          {/* Observed feature IQR band & median marker */}
          {hasOffset && offsetSer195 >= minX && offsetSer195 <= maxX && (
            <>
              {halfIqr > 0 && (
                <div
                  style={{
                    left: `${toPct(offsetSer195 - halfIqr)}%`,
                    width: `${Math.max(1, toPct(offsetSer195 + halfIqr) - toPct(offsetSer195 - halfIqr))}%`,
                  }}
                  className="absolute top-0 bottom-0 rounded-full bg-[var(--accent)]/35"
                />
              )}
              <div
                style={{ left: `${toPct(offsetSer195)}%` }}
                className="absolute -top-6 -translate-x-1/2 flex flex-col items-center"
              >
                <span className="px-1.5 py-0.5 rounded bg-[var(--accent)] text-white font-mono text-[10px] font-semibold whitespace-nowrap shadow-sm">
                  z[{latentId}] ({offsetSer195 > 0 ? `+${offsetSer195}` : offsetSer195})
                </span>
                <div className="h-4 w-0.5 bg-[var(--accent)]" />
              </div>
            </>
          )}
        </div>

        <div className="flex justify-between text-[10px] font-mono text-[var(--text-tertiary)] mt-14">
          <span>-180 AA (N-terminal)</span>
          <span>-100 AA</span>
          <span>0 AA (Catalytic Ser195)</span>
          <span>+55 AA (C-terminal)</span>
        </div>
      </div>

      {!hasOffset && (
        <p className="text-xs text-[var(--text-secondary)]">
          This latent did not fire frequently enough on Ser195-annotated S1A proteins to compute a reliable S1A structural offset (likely background- or S8-specific).
        </p>
      )}
    </div>
  );
}
