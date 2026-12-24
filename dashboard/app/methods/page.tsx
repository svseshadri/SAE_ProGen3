import React from "react";
import { getDataSourceManifest } from "@/lib/data-loader";
import { MethodsClient } from "@/components/methods-client";

export const dynamic = "force-dynamic";

const UNAVAILABLE_ARTIFACTS = [
  {
    item: "Gate F — Additive Causal Steering (Milestone 4)",
    status: "NOT RUN",
    explanation:
      "Localized additive causal interventions (h_steered = h + W_dec Δz) on m2a_s1a10_fullseq_auxk have not yet been executed. All current atlas labels and rankings are strictly observational or prospective.",
  },
  {
    item: "Reserved 368-Protein Cohort Sequence Records (final_cohort.csv)",
    status: "RESTRICTED",
    explanation:
      "Per repository guardrails, final_cohort.csv and its 726 reserved sequences are never opened by this application. Only published aggregate Gate W behavioral confirmation summary metrics are displayed on /fidelity.",
  },
  {
    item: "Unannotated Dictionary Features (23,417 / 32,768)",
    status: "UNANNOTATED",
    explanation:
      "Features outside the 9,175 statistically or LLM-verified set remain unannotated under current cached UniProt/InterPro/PROSITE ontologies and the $25.51 Stage 2 Gemini Neon budget; they are never imputed or hidden.",
  },
  {
    item: "AlphaFold / DSSP Secondary-Structure Atlas Annotations",
    status: "DEFERRED",
    explanation:
      "Bulk AlphaFold/DSSP structural secondary-structure annotations were deferred from Lean Stage 1B. Individual 3D structures on /features/[id] and /proteins/[accession] load live from EBI AlphaFold DB when online.",
  },
];

export default function MethodsPage() {
  const manifest = getDataSourceManifest();
  return <MethodsClient manifest={manifest} unavailableArtifacts={UNAVAILABLE_ARTIFACTS} />;
}
