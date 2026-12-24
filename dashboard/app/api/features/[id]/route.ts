import { NextRequest, NextResponse } from "next/server";
import { getFeatureById } from "@/lib/data-loader";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  const numId = Number(id);
  if (!Number.isInteger(numId) || numId < 0 || numId >= 32768) {
    return NextResponse.json({ error: "Invalid feature ID (expected integer 0..32767)" }, { status: 400 });
  }
  const detail = getFeatureById(numId);
  if (!detail) {
    return NextResponse.json({ error: "Feature not found" }, { status: 404 });
  }
  return NextResponse.json(detail);
}
