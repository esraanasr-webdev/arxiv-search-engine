// The browser calls this address on its own site. It passes the search on to the
// Python engine.

import { ON_VERCEL } from "@/lib/deployment";
import { passOn } from "@/lib/engine";

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const { search, searchParams } = new URL(request.url);
  if (ON_VERCEL && searchParams.get("mode") === "semantic") {
    return Response.json(
      { error: "Semantic mode needs a language model that is not installed on this website. " +
          "It works in a local copy of the project. Boolean and Phrase work here." },
      { status: 501 },
    );
  }
  return passOn(`/api/search${search}`);
}
