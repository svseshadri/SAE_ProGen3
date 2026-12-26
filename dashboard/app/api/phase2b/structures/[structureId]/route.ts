import { NextRequest, NextResponse } from "next/server";
import { resolvePhase2bStructure } from "@/lib/milestone5-structures";

export const dynamic = "force-dynamic";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ structureId: string }> }
) {
  const { structureId } = await context.params;
  let decoded = structureId;
  try {
    decoded = decodeURIComponent(structureId);
  } catch {
    return NextResponse.json({ error: "Malformed structure identifier encoding." }, { status: 400 });
  }

  const result = resolvePhase2bStructure(decoded);
  if (!result.ok) {
    return NextResponse.json({ error: result.error }, { status: result.status });
  }

  const { record, cifData } = result;
  return new NextResponse(cifData, {
    status: 200,
    headers: {
      "Content-Type": "chemical/x-cif; charset=utf-8",
      "Cache-Control": "public, max-age=86400",
      "X-Backbone": record.accession,
      "X-Condition": record.condition,
      "X-Seed": String(record.seed_idx),
      "X-Pos189": `${record.aligned_res189_aa || record.completion_aa189 || "?"}:${record.pos189_class}`,
      "X-Structure-Format": "cif",
    },
  });
}
