import { getValidationBundle } from "@/lib/data-loader";
import { ValidationClient, type ValidationBundle } from "@/components/validation-client";

export default function ValidationPage() {
  const data = getValidationBundle<ValidationBundle>();
  return <ValidationClient data={data} />;
}
