import { NextRequest, NextResponse } from "next/server";
import { getProteinsIndex } from "@/lib/data-loader";

export async function GET(req: NextRequest) {
  const sp = req.nextUrl.searchParams;
  const q = (sp.get("q") || "").trim().toLowerCase();
  const role = sp.get("role") || "all";
  const split = sp.get("split") || "all";
  const seqOnly = sp.get("seqOnly") === "1";

  let items = getProteinsIndex();
  if (role !== "all") items = items.filter((p) => p.role === role);
  if (split !== "all") items = items.filter((p) => p.split === split);
  if (seqOnly) items = items.filter((p) => p.has_sequence);
  if (q) {
    items = items.filter(
      (p) =>
        p.accession.toLowerCase().includes(q) ||
        (p.entry_name ?? "").toLowerCase().includes(q) ||
        (p.organism ?? "").toLowerCase().includes(q) ||
        (p.top_latent_label ?? "").toLowerCase().includes(q) ||
        p.domains.some((d) => d.toLowerCase().includes(q))
    );
  }

  const page = Math.max(1, Number(sp.get("page") || "1"));
  const pageSize = Math.min(200, Math.max(10, Number(sp.get("pageSize") || "50")));
  const start = (page - 1) * pageSize;

  return NextResponse.json({
    total: items.length,
    page,
    pageSize,
    rows: items.slice(start, start + pageSize),
  });
}
