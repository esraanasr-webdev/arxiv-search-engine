// The browser calls this address on its own site. It passes the search on to the
// Python engine.

import { passOn, passOnSemantic, semanticIsReady } from "@/lib/engine";

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const { search, searchParams } = new URL(request.url);
  if (searchParams.get("mode") !== "semantic") return passOn(`/api/search${search}`);
  if (!semanticIsReady()) {
    return Response.json(
      { error: "Semantic mode needs a language model that is not installed on this website. " +
          "It works in a local copy of the project. Boolean and Phrase work here." },
      { status: 501 },
    );
  }
  return passOnSemantic(`/api/search${search}`);
}
