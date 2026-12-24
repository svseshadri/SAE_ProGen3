import React from "react";
import { getProteinsIndex } from "@/lib/data-loader";
import { ProteinsClient } from "@/components/proteins-client";

export const dynamic = "force-dynamic";

export default function ProteinsPage() {
  const all = getProteinsIndex();
  const countsByRole = { s1a: 0, s8: 0, bg: 0 };
  let fullSeqCount = 0;
  for (const p of all) {
    if (p.role === "s1a") countsByRole.s1a += 1;
    else if (p.role === "s8") countsByRole.s8 += 1;
    else countsByRole.bg += 1;
    if (p.has_sequence) fullSeqCount += 1;
  }

  return (
    <ProteinsClient
      initialRows={all.slice(0, 50)}
      totalCount={all.length}
      countsByRole={countsByRole}
      fullSeqCount={fullSeqCount}
    />
  );
}
