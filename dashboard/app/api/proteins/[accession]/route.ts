import { NextRequest, NextResponse } from "next/server";
import { getProteinByAccession } from "@/lib/data-loader";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ accession: string }> }
) {
  const { accession } = await context.params;
  const protein = getProteinByAccession(accession);
  if (!protein) {
    return NextResponse.json({ error: `Protein ${accession} not found in authorized non-reserved index` }, { status: 404 });
  }
  return NextResponse.json(protein);
}
