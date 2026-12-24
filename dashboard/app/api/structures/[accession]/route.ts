import { NextRequest, NextResponse } from "next/server";
import { resolveStructure } from "@/lib/structure-proxy";

export const dynamic = "force-dynamic";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ accession: string }> }
) {
  const { accession } = await context.params;
  const result = await resolveStructure(decodeURIComponent(accession));

  if (!result.ok) {
    return NextResponse.json({ error: result.error }, { status: result.status });
  }

  const { entry, cacheHit } = result;
  const contentType =
    entry.format === "cif" ? "chemical/x-mmcif; charset=utf-8" : "chemical/x-pdb; charset=utf-8";

  return new NextResponse(entry.data, {
    status: 200,
    headers: {
      "Content-Type": contentType,
      "Cache-Control": "public, max-age=86400",
      "X-Structure-Source": entry.source,
      "X-Structure-Format": entry.format,
      "X-Structure-Id": entry.structureId,
      "X-Uniprot-Numbering": String(entry.uniprotExactNumbering),
      "X-Structure-Cache": cacheHit ? "HIT" : "MISS",
    },
  });
}
