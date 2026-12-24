import React from "react";
import { getFeatureById } from "@/lib/data-loader";
import { CompareClient, type ComparedFeatureBundle } from "@/components/compare-client";

export const dynamic = "force-dynamic";

const DEFAULT_COMPARE_IDS = [14459, 23839, 4021];

export default async function ComparePage({
  searchParams,
}: {
  searchParams: Promise<{ ids?: string }>;
}) {
  const sp = await searchParams;
  const raw = (sp.ids || "").trim();
  const parsedIds = raw
    ? raw
        .split(",")
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isInteger(n) && n >= 0 && n <= 32767)
        .slice(0, 4)
    : DEFAULT_COMPARE_IDS;

  const idsToLoad = parsedIds.length > 0 ? parsedIds : DEFAULT_COMPARE_IDS;
  const bundles: ComparedFeatureBundle[] = [];
  for (const id of idsToLoad) {
    const feat = getFeatureById(id);
    if (feat) bundles.push(feat);
  }

  return <CompareClient features={bundles} />;
}
