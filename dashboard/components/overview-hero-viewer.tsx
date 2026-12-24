"use client";

import React, { useMemo } from "react";
import Link from "next/link";
import { Mol3DViewer, type ResidueHighlight } from "@/components/mol3d-viewer";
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
  const highlights = useMemo<ResidueHighlight[]>(() => {
    const out: ResidueHighlight[] = [];
    for (const act of protein.activations) {
      for (const r of act.window.residues) {
        if (r.act > 0) out.push({ pos: r.pos, act: r.act, label: `z[${act.latent_id}]` });
      }
    }
    return out;
  }, [protein]);

  return (
    <div className="space-y-2.5">
      <Mol3DViewer accession={protein.accession} pdbUrl={protein.alphafold_pdb_url} highlights={highlights} height={340} />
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
