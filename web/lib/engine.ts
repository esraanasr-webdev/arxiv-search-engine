// The address of the Python engine, used only on the server: on Vercel the private
// service address in SEARCH_API_URL, and locally src/api.py.

export function askEngine(path: string): Promise<Response> {
  const engine = process.env.SEARCH_API_URL ?? "http://127.0.0.1:5001";
  return fetch(new URL(path, engine), { cache: "no-store" });
}

// Send the engine's answer to the browser unchanged.
export async function passOn(path: string): Promise<Response> {
  try {
    const answer = await askEngine(path);
    return new Response(answer.body, {
      status: answer.status,
      headers: { "Content-Type": answer.headers.get("Content-Type") ?? "text/plain" },
    });
  } catch {
    return new Response("The search engine did not answer.", { status: 502 });
  }
}
