import { notFound } from "next/navigation";
import {
  getFeatureById,
  getMilestone5Gly193,
  getMilestone5bVal213,
  getMilestone5cPgvytk,
} from "@/lib/data-loader";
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
  const milestone5 = numId === 22583 ? getMilestone5Gly193() : null;
  const milestone5b = numId === 6413 ? getMilestone5bVal213() : null;
  const milestone5c = numId === 24707 ? getMilestone5cPgvytk() : null;
  return (
    <FeatureDetailClient
      summary={detail.summary}
      rich={detail.rich}
      partners={detail.partners}
      exemplars={detail.exemplars}
      causal={detail.causal}
      milestone5={milestone5}
      milestone5b={milestone5b}
      milestone5c={milestone5c}
    />
  );
}
