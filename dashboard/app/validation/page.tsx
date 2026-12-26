import { getMilestone5Gly193, getValidationBundle } from "@/lib/data-loader";
import { ValidationClient, type ValidationBundle } from "@/components/validation-client";

export default function ValidationPage() {
  const data = getValidationBundle<ValidationBundle>();
  const milestone5 = getMilestone5Gly193();
  return <ValidationClient data={data} milestone5={milestone5} />;
}
