"use client";

import React, { useMemo } from "react";
import Link from "next/link";
import { Mol3DViewer } from "@/components/mol3d-viewer";
import { ArrowUpRight } from "lucide-react";

type HeroProteinProp = {
  accession: string;
  entry_name: string | null;
  organism: string | null;
  role: string;
  split: string;
  seq_len: number;
  alphafold_pdb_url: string;
  activations: Array<{
    latent_id: number;
    label: string;
    peak_pos_1idx: number | null;
    peak_aa: string | null;
    peak_act: number | null;
    window: { residues: Array<{ pos: number; aa: string; act: number }> };
  }>;
};

export function OverviewHeroViewer({ protein }: { protein: HeroProteinProp }) {
  const activations = useMemo<Record<number, number>>(() => {
    const map: Record<number, number> = {};
    for (const act of protein.activations) {
      for (const r of act.window.residues) {
        if (r.act > 0) {
          map[r.pos] = Math.max(map[r.pos] ?? 0, r.act);
        }
      }
      if (act.peak_pos_1idx != null && act.peak_act != null && act.peak_act > 0) {
        map[act.peak_pos_1idx] = Math.max(map[act.peak_pos_1idx] ?? 0, act.peak_act);
      }
    }
    return map;
  }, [protein]);

  return (
    <div className="space-y-2.5">
      <Mol3DViewer accession={protein.accession} activations={activations} height={340} />
      <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-xs">
        <div className="text-[var(--text-secondary)]">
          Evaluated S1A Protease:{" "}
          <Link href={`/proteins/${protein.accession}`} className="font-mono font-semibold text-[var(--accent)] hover:underline">
            {protein.accession}
          </Link>{" "}
          ({protein.organism || "Reviewed Swiss-Prot"} · {protein.seq_len} AA · {protein.activations.length} active recorded latents)
        </div>
        <Link
          href={`/proteins/${protein.accession}`}
          className="inline-flex items-center gap-1 text-[var(--accent)] font-medium hover:underline"
        >
          Inspect protein <ArrowUpRight className="h-3.5 w-3.5" />
        </Link>
      </div>
    </div>
  );
}
