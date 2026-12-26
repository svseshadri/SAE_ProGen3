import {
  getMilestone5Gly193,
  getMilestone5bVal213,
  getMilestone5cPgvytk,
  getMilestone5dS1Multilatent,
  getPhase2aL4Sae,
  getPhase2bL4L6,
  getValidationBundle,
} from "@/lib/data-loader";
import { ValidationClient, type ValidationBundle } from "@/components/validation-client";

export default function ValidationPage() {
  const data = getValidationBundle<ValidationBundle>();
  const milestone5 = getMilestone5Gly193();
  const milestone5b = getMilestone5bVal213();
  const milestone5c = getMilestone5cPgvytk();
  const milestone5d = getMilestone5dS1Multilatent();
  const phase2a = getPhase2aL4Sae();
  const phase2b = getPhase2bL4L6();
  return (
    <ValidationClient
      data={data}
      milestone5={milestone5}
      milestone5b={milestone5b}
      milestone5c={milestone5c}
      milestone5d={milestone5d}
      phase2a={phase2a}
      phase2b={phase2b}
    />
  );
}
