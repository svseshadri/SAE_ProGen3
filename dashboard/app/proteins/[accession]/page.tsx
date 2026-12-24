import React from "react";
import { notFound } from "next/navigation";
import { getProteinByAccession } from "@/lib/data-loader";
import { ProteinDetailClient } from "@/components/protein-detail-client";

export const dynamic = "force-dynamic";

export default async function ProteinDetailPage({
  params,
}: {
  params: Promise<{ accession: string }>;
}) {
  const { accession } = await params;
  const protein = getProteinByAccession(decodeURIComponent(accession));
  if (!protein) {
    notFound();
  }
  return <ProteinDetailClient protein={protein} />;
}
