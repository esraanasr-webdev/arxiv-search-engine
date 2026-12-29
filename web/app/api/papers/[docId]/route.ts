// Passes a request for one paper on to the Python engine, for the paper window.

import { passOn } from "@/lib/engine";

export const dynamic = "force-dynamic";

export async function GET(request: Request, { params }: { params: Promise<{ docId: string }> }) {
  const { docId } = await params;
  return passOn(`/api/papers/${encodeURIComponent(docId)}${new URL(request.url).search}`);
}
