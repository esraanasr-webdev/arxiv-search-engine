// Sends queries to the Python search engine. There is no search logic here.

export type Mode = "boolean" | "phrase" | "semantic";

export type Snippet = {
  field: "title" | "abstract";
  position: number;
  before: string;
  match: string;
  after: string;
};

export type Paper = {
  doc_id: number;
  title: string;
  snippet: Snippet | null;
  score?: number; // cosine similarity, Semantic mode only
};

export type SearchResult = {
  mode: Mode;
  query: string;
  normalized: string;
  total: number; // every matching paper, whatever the display limit
  shown: number;
  order: "doc_id" | "similarity";
  notes: string[];
  results: Paper[];
};

export type ErrorKind = "invalid" | "setup" | "offline";

export class SearchError extends Error {
  constructor(
    readonly kind: ErrorKind,
    message: string,
  ) {
    super(message);
  }
}

export const PAGE_SIZE = 10;

export async function search(
  mode: Mode,
  query: string,
  limit: number,
  signal: AbortSignal,
): Promise<SearchResult> {
  const parameters = new URLSearchParams({ mode, q: query, limit: String(limit) });
  const response = await fetch(`/api/search?${parameters}`, { signal });

  let body;
  try {
    body = await response.json();
  } catch (error) {
    if (signal.aborted) throw error;
    // Next.js answered, but the Python engine did not.
    throw new SearchError("offline", "The search engine is not running.");
  }
  if (response.ok) return body as SearchResult;
  throw new SearchError(response.status === 400 ? "invalid" : "setup", body.error);
}
