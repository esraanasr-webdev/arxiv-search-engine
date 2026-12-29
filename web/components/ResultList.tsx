import { useRef, useState } from "react";
import { Highlighted } from "@/components/Highlighted";
import { PaperDialog } from "@/components/PaperDialog";
import type { Paper, SearchResult, Snippet } from "@/lib/search";

function SnippetLine({ snippet }: { snippet: Snippet }) {
  return (
    <div className="mt-2 text-sm leading-relaxed text-muted">
      <p>
        Normalized snippet, {snippet.field} position {snippet.position}
      </p>
      <p className="text-ink">
        {snippet.before}{" "}
        <mark className="rounded-sm bg-gold-light px-1 font-bold text-ink">
          {snippet.match}
        </mark>{" "}
        {snippet.after}
      </p>
    </div>
  );
}

type Props = { result: SearchResult; loading: boolean; onMore: () => void };

export function ResultList({ result, loading, onMore }: Props) {
  const { total, shown } = result;
  const ranked = result.mode === "semantic";
  const [open, setOpen] = useState<Paper | null>(null);
  const clicked = useRef<HTMLButtonElement | null>(null);

  function closePaper() {
    setOpen(null);
    clicked.current?.focus({ preventScroll: true });
  }

  return (
    <section aria-label="Search results">
      <div role="status">
        <h2 className="font-serif text-2xl font-bold text-navy">
          {ranked
            ? `Top ${shown} of ${total.toLocaleString("en")} papers`
            : `${total.toLocaleString("en")} ${total === 1 ? "result" : "results"}`}
        </h2>
        {total > 0 && (
          <p className="mt-1 text-muted">
            {shown < total && !ranked ? `Showing the first ${shown}. ` : ""}
            {ranked
              ? "Ranked by cosine similarity. A high rank does not prove a paper is relevant."
              : "Ordered by document ID, not by relevance."}
          </p>
        )}
      </div>
      <p className="mt-1 break-words text-muted">
        {ranked ? "Semantic" : result.mode === "boolean" ? "Normalized Boolean" : "Normalized phrase"}{" "}
        query:{" "}
        <span className="font-bold text-ink">{result.normalized}</span>
      </p>
      {result.notes.map((note) => (
        <p key={note} className="mt-1 break-words text-muted">
          {note}
        </p>
      ))}

      {total === 0 ? (
        <p className="mt-6 rounded-md bg-pale p-5">
          No paper matches this query. Try fewer words, or OR instead of AND.
        </p>
      ) : (
        <ol className="mt-5 border-t border-line">
          {result.results.map((paper) => (
            <li key={paper.doc_id} className="flex gap-4 border-b border-line py-4 sm:gap-6">
              <span className="w-12 shrink-0 text-right font-bold text-muted tabular-nums">
                <span className="sr-only">Document </span>
                {paper.doc_id}
              </span>
              <div className="min-w-0">
                <h3 className="text-lg leading-snug font-bold break-words text-navy">
                  <button
                    type="button"
                    aria-haspopup="dialog"
                    onClick={(event) => {
                      clicked.current = event.currentTarget;
                      setOpen(paper);
                    }}
                    className="max-w-full cursor-pointer text-left underline decoration-line underline-offset-4 hover:decoration-navy focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy"
                  >
                    <Highlighted parts={paper.title_parts} />
                  </button>
                </h3>
                {paper.score !== undefined && (
                  <p className="mt-1 text-sm text-muted">
                    Cosine similarity {paper.score.toFixed(4)}
                  </p>
                )}
                {paper.snippet && <SnippetLine snippet={paper.snippet} />}
              </div>
            </li>
          ))}
        </ol>
      )}

      {shown < total && (
        <button
          type="button"
          onClick={onMore}
          disabled={loading}
          className="mt-6 cursor-pointer rounded-md border border-navy px-5 py-2.5 font-bold text-navy hover:bg-pale focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy disabled:cursor-wait"
        >
          {loading ? "Loading…" : "Show more"}
        </button>
      )}

      {/* The query and mode of these results, not of the form, which may have changed. */}
      {open && (
        <PaperDialog paper={open} mode={result.mode} query={result.query} onClose={closePaper} />
      )}
    </section>
  );
}
