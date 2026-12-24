import { getFidelityBundle } from "@/lib/data-loader";
import { FidelityClient, type FidelityBundle } from "@/components/fidelity-client";

export default function FidelityPage() {
  const data = getFidelityBundle<FidelityBundle>();
  return <FidelityClient data={data} />;
}
