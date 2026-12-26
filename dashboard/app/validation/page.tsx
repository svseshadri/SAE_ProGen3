import { getMilestone5Gly193, getMilestone5bVal213, getValidationBundle } from "@/lib/data-loader";
import { ValidationClient, type ValidationBundle } from "@/components/validation-client";

export default function ValidationPage() {
  const data = getValidationBundle<ValidationBundle>();
  const milestone5 = getMilestone5Gly193();
  const milestone5b = getMilestone5bVal213();
  return <ValidationClient data={data} milestone5={milestone5} milestone5b={milestone5b} />;
}
