import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { cache } from "react";
import { Abstract } from "@/components/Abstract";
import { Highlighted } from "@/components/Highlighted";
import { StatusMessage } from "@/components/StatusMessage";
import { askEngine } from "@/lib/engine";
import { SearchError, type PaperDetails } from "@/lib/search";

type Props = {
  params: Promise<{ docId: string }>;
  searchParams: Promise<Record<string, string | string[] | undefined>>;
};

// The search that led here: ?mode=phrase&q=side+effects, or nothing on a direct visit.
async function readSearch(searchParams: Props["searchParams"]) {
  const values = await searchParams;
  const search = new URLSearchParams();
  for (const name of ["mode", "q", "show"]) {
    const value = values[name];
    if (typeof value === "string") search.set(name, value);
  }
  return search.has("q") ? search.toString() : "";
}

// cache: the page and its title use one request.
const getPaper = cache(async (docId: string, search: string) => {
  let response;
  try {
    response = await askEngine(`/api/papers/${encodeURIComponent(docId)}?${search}`);
    if (response.status !== 404) {
      const body = await response.json();
      return response.ok ? (body as PaperDetails) : new SearchError("setup", body.error);
    }
  } catch {
    return new SearchError("offline", "The search engine did not answer.");
  }
  notFound();
});

export async function generateMetadata({ params, searchParams }: Props): Promise<Metadata> {
  const paper = await getPaper((await params).docId, await readSearch(searchParams));
  return { title: paper instanceof SearchError ? "Paper" : paper.title };
}

export default async function PaperPage({ params, searchParams }: Props) {
  const search = await readSearch(searchParams);
  const paper = await getPaper((await params).docId, search);
  return (
    <>
      <header className="bg-navy">
        <div className="mx-auto max-w-4xl px-5 py-5">
          <Link
            href={search ? `/?${search}` : "/"}
            className="font-bold text-white underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-gold"
          >
            ← {search ? "Back to results" : "Academic paper search"}
          </Link>
        </div>
      </header>
      <main className="mx-auto max-w-4xl px-5 py-8">
        {paper instanceof SearchError ? (
          <StatusMessage error={paper} />
        ) : (
          <article>
            <p className="font-bold text-muted">Document {paper.doc_id}</p>
            <h1 className="mt-1 font-serif text-3xl leading-tight font-bold break-words text-navy">
              <Highlighted parts={paper.title_parts} />
            </h1>
            <h2 className="mt-7 text-lg font-bold text-navy">Abstract</h2>
            <Abstract paper={paper} />
          </article>
        )}
      </main>
    </>
  );
}
