import { notFound } from "next/navigation";
import { getFeatureById } from "@/lib/data-loader";
import { FeatureDetailClient } from "@/components/feature-detail-client";

export default async function FeatureDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const numId = Number(id);
  if (!Number.isInteger(numId) || numId < 0 || numId >= 32768) {
    notFound();
  }
  const detail = getFeatureById(numId);
  if (!detail) {
    notFound();
  }
  return (
    <FeatureDetailClient
      summary={detail.summary}
      rich={detail.rich}
      partners={detail.partners}
      exemplars={detail.exemplars}
      causal={detail.causal}
    />
  );
}
