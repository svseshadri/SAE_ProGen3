import React, { Suspense } from "react";
import { getOverviewSummary } from "@/lib/data-loader";
import { AtlasClient } from "@/components/atlas-client";
import type { AtlasFeatureCompact } from "@/lib/schemas";

export default function AtlasPage() {
  const overview = getOverviewSummary<{ curated_gallery?: AtlasFeatureCompact[] }>();
  const curated = overview.curated_gallery ?? [];
  return (
    <Suspense fallback={<div className="py-12 text-center text-xs text-[var(--text-secondary)]">Loading Feature Atlas…</div>}>
      <AtlasClient curatedGallery={curated} />
    </Suspense>
  );
}
