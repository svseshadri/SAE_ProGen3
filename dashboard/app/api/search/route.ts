import { NextRequest, NextResponse } from "next/server";
import { filterAndSortFeatures, getAtlasCompact, getProteinsIndex } from "@/lib/data-loader";
import { GLOSSARY_ENTRIES } from "@/lib/glossary-data";

export async function GET(req: NextRequest) {
  const q = (req.nextUrl.searchParams.get("q") || "").trim().toLowerCase();
  const atlas = getAtlasCompact();

  const features = q
    ? filterAndSortFeatures(atlas, { q, sortBy: "f1", sortDir: "desc" }).slice(0, 8)
    : [14459, 23839, 4021, 23728, 6413, 24707, 20560, 16332].map((id) => atlas[id]).filter(Boolean);

  const proteins = getProteinsIndex()
    .filter((p) =>
      !q
        ? p.has_sequence
        : p.accession.toLowerCase().includes(q) ||
          (p.organism ?? "").toLowerCase().includes(q) ||
          (p.entry_name ?? "").toLowerCase().includes(q)
    )
    .slice(0, 6);

  const glossary = GLOSSARY_ENTRIES.filter(
    (g) => !q || g.term.toLowerCase().includes(q) || g.intuition.toLowerCase().includes(q)
  ).slice(0, 5);

  return NextResponse.json({ features, proteins, glossary });
}
