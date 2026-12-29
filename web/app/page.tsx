import { SearchPage } from "@/components/SearchPage";
import { semanticIsReady } from "@/lib/engine";

// Made for each visit, because it depends on the services this copy can reach.
export const dynamic = "force-dynamic";

export default function Page() {
  return <SearchPage semantic={semanticIsReady()} />;
}
