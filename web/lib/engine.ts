// The addresses of the Python engine, used only on the server. On Vercel these are two
// private services: SEARCH_API_URL for Boolean and Phrase, and SEMANTIC_API_URL for
// Semantic mode. Locally, src/api.py answers all three.

import { ON_VERCEL } from "@/lib/deployment";

const LOCAL = "http://127.0.0.1:5001";
const LONGEST_WAIT = 50_000; // milliseconds; the first search also loads the model

export function semanticIsReady(): boolean {
  return !ON_VERCEL || Boolean(process.env.SEMANTIC_API_URL);
}

export function askEngine(path: string): Promise<Response> {
  const engine = process.env.SEARCH_API_URL ?? LOCAL;
  return fetch(new URL(path, engine), { cache: "no-store" });
}

// Send the engine's answer to the browser unchanged.
export async function passOn(path: string): Promise<Response> {
  try {
    return copy(await askEngine(path));
  } catch {
    return new Response("The search engine did not answer.", { status: 502 });
  }
}

// The same for Semantic mode, with a clear message if its service is down.
export async function passOnSemantic(path: string): Promise<Response> {
  if (!process.env.SEMANTIC_API_URL) return passOn(path);
  try {
    const answer = await fetch(new URL(path, process.env.SEMANTIC_API_URL), {
      cache: "no-store",
      signal: AbortSignal.timeout(LONGEST_WAIT),
    });
    const json = answer.headers.get("Content-Type")?.includes("application/json");
    if (json && answer.status < 500) return copy(answer);
  } catch {
    // No connection, or no answer in time.
  }
  return Response.json(
    { error: "The Semantic service did not answer. Wait a moment, then try again. " +
        "Boolean and Phrase search still work." },
    { status: 502 },
  );
}

function copy(answer: Response): Response {
  return new Response(answer.body, {
    status: answer.status,
    headers: { "Content-Type": answer.headers.get("Content-Type") ?? "text/plain" },
  });
}
