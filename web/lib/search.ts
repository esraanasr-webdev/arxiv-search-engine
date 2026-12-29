// Sends queries to the Python search engine. There is no search logic here.

export type Mode = "boolean" | "phrase" | "semantic";

export type Snippet = {
  field: "title" | "abstract";
  position: number;
  before: string;
  match: string;
  after: string;
};

// A piece of the original text, and whether it matched the query.
export type TextPart = { text: string; match: boolean };

export type Paper = {
  doc_id: number;
  title: string;
  title_parts: TextPart[];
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

export type PaperDetails = {
  doc_id: number;
  title: string;
  abstract: string;
  title_parts: TextPart[];
  abstract_parts: TextPart[];
  arxiv_id: string;
  arxiv_url: string;
};

export type ErrorKind = "invalid" | "setup" | "unavailable" | "semantic" | "offline";

export class SearchError extends Error {
  constructor(
    readonly kind: ErrorKind,
    message: string,
  ) {
    super(message);
  }
}

export const PAGE_SIZE = 10;

// The address of a search: ?mode=phrase&q=deep+learning, and &show=30 after "Show more".
export function searchAddress(mode: Mode, query: string, shown: number): string {
  const address = new URLSearchParams({ mode, q: query });
  if (shown > PAGE_SIZE) address.set("show", String(shown));
  return `?${address}`;
}

export function search(mode: Mode, query: string, limit: number, signal: AbortSignal) {
  const parameters = new URLSearchParams({ mode, q: query, limit: String(limit) });
  return ask<SearchResult>(`/api/search?${parameters}`, signal);
}

// The query and mode decide which words are marked in the paper.
export function getPaper(docId: number, mode: Mode, query: string, signal: AbortSignal) {
  const parameters = new URLSearchParams({ mode, q: query });
  return ask<PaperDetails>(`/api/papers/${docId}?${parameters}`, signal);
}

async function ask<Answer>(address: string, signal: AbortSignal): Promise<Answer> {
  const response = await fetch(address, { signal });

  let body;
  try {
    body = await response.json();
  } catch (error) {
    if (signal.aborted) throw error;
    // Next.js answered, but the Python engine did not.
    throw new SearchError("offline", "The search engine is not running.");
  }
  if (response.ok) return body as Answer;
  const kinds: Record<number, ErrorKind> = { 400: "invalid", 501: "unavailable", 502: "semantic" };
  throw new SearchError(kinds[response.status] ?? "setup", body.error);
}
