import { NextRequest, NextResponse } from "next/server";
import { filterAndSortFeatures, getAtlasCompact } from "@/lib/data-loader";

export async function GET(req: NextRequest) {
  const sp = req.nextUrl.searchParams;
  const atlas = getAtlasCompact();
  const mode = sp.get("mode") || "table";

  const params = {
    q: sp.get("q") || undefined,
    preset: sp.get("preset") || undefined,
    vstatus: sp.get("vstatus") ? sp.get("vstatus")!.split(",").filter(Boolean) : undefined,
    m4: sp.get("m4") ? sp.get("m4")!.split(",").filter(Boolean) : undefined,
    scope: sp.get("scope") ? sp.get("scope")!.split(",").filter(Boolean) : undefined,
    scale: sp.get("scale") ? sp.get("scale")!.split(",").filter(Boolean) : undefined,
    univOnly: sp.get("univOnly") === "1" || sp.get("univOnly") === "true",
    hideTrivial: sp.get("hideTrivial") === "1" || sp.get("hideTrivial") === "true",
    hideClade: sp.get("hideClade") === "1" || sp.get("hideClade") === "true",
    sortBy: sp.get("sortBy") || "f1",
    sortDir: (sp.get("sortDir") === "asc" ? "asc" : "desc") as "asc" | "desc",
  };

  if (mode === "map") {
    // Compact columnar payload for 256x128 Canvas map rendering (~32,768 cells)
    const vCodes: Record<string, number> = {
      unannotated: 0,
      provisional_unverified: 1,
      statistically_verified: 2,
      llm_verified_heldout: 3,
      statistically_and_llm_verified: 4,
    };
    const m4Codes: Record<string, number> = {
      Tier3_observational: 0,
      Tier2_secondary_or_circuit: 1,
      Tier1_prime_steering_candidate: 2,
    };
    const scCodes: Record<string, number> = {
      local_1aa: 0,
      local_motif: 1,
      domain_span: 2,
      global_sequence: 3,
      dead: 4,
    };
    const skCodes: Record<string, number> = {
      residue: 1,
      motif: 2,
      domain: 3,
      protein_function: 4,
    };

    const n = atlas.length;
    const vstatus = new Array<number>(n);
    const m4 = new Array<number>(n);
    const scope = new Array<number>(n);
    const scale = new Array<number>(n);
    const s1a = new Array<number>(n);
    const s8 = new Array<number>(n);
    const bg = new Array<number>(n);
    const xcos = new Array<number>(n);
    const f1 = new Array<number>(n);
    const m3b = new Array<number>(n);
    const repro3 = new Array<number>(n);
    const negLogQ = new Array<number>(n);

    for (let i = 0; i < n; i += 1) {
      const r = atlas[i];
      vstatus[i] = vCodes[r.vstatus] ?? 0;
      m4[i] = m4Codes[r.m4 ?? ""] ?? 0;
      scope[i] = scCodes[r.scope] ?? 0;
      scale[i] = skCodes[r.scale ?? ""] ?? 0;
      s1a[i] = r.s1a ?? 0;
      s8[i] = r.s8 ?? 0;
      bg[i] = r.bg ?? 0;
      xcos[i] = r.xcos ?? 0;
      f1[i] = r.f1 ?? 0;
      m3b[i] = r.m3b_ok ? 2 : r.m3b_f1 != null && r.m3b_f1 >= 0.3 ? 1 : 0;
      repro3[i] = r.repro3 ? 1 : 0;
      const qv = r.q;
      negLogQ[i] = qv == null || qv >= 1 ? 0 : qv <= 0 ? 30 : Math.min(30, Number((-Math.log10(qv)).toFixed(2)));
    }

    return NextResponse.json({
      total: n,
      columns: { vstatus, m4, scope, scale, s1a, s8, bg, xcos, f1, m3b, repro3, negLogQ },
    });
  }

  const filtered = filterAndSortFeatures(atlas, params);

  if (mode === "ids") {
    return NextResponse.json({ total: filtered.length, ids: filtered.map((r) => r.id) });
  }

  if (mode === "export") {
    const header = [
      "latent_id",
      "verification_status",
      "milestone4_steering_tier",
      "spatial_scope",
      "dominant_peak_aa",
      "ms_top_concept",
      "ms_top_scale",
      "ms_top_cw_f1",
      "ms_top_q_value",
      "m3b_heldout_cw_f1",
      "min_cross_seed_cos",
      "seq_fire_rate_s1a",
      "seq_fire_rate_s8",
      "seq_fire_rate_bg",
      "s1a_vs_bg_or",
      "s1a_median_offset_ser195",
      "llm_label",
      "llm_val_pearson_r",
      "llm_val_auroc",
    ];
    const esc = (v: unknown) => {
      if (v == null) return "";
      const s = String(v);
      return s.includes(",") || s.includes('"') || s.includes("\n") ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const lines = [
      header.join(","),
      ...filtered.slice(0, 10000).map((r) =>
        [
          r.id,
          r.vstatus,
          r.m4,
          r.scope,
          r.aa,
          r.concept,
          r.scale,
          r.f1,
          r.q,
          r.m3b_f1,
          r.xcos,
          r.s1a,
          r.s8,
          r.bg,
          r.or_s1a,
          r.off_ser,
          r.llm,
          r.llm_r,
          r.llm_auc,
        ]
          .map(esc)
          .join(",")
      ),
    ];
    return new NextResponse(lines.join("\n"), {
      headers: {
        "Content-Type": "text/csv; charset=utf-8",
        "Content-Disposition": 'attachment; filename="progen3_atlas_filtered.csv"',
      },
    });
  }

  const page = Math.max(1, Number(sp.get("page") || "1"));
  const pageSize = Math.min(500, Math.max(10, Number(sp.get("pageSize") || "100")));
  const start = (page - 1) * pageSize;
  const rows = filtered.slice(start, start + pageSize);

  return NextResponse.json({
    total: filtered.length,
    dictionarySize: atlas.length,
    page,
    pageSize,
    rows,
  });
}
