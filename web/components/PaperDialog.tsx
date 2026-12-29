import { useEffect, useRef, useState } from "react";
import { Abstract } from "@/components/Abstract";
import { Highlighted } from "@/components/Highlighted";
import { StatusMessage } from "@/components/StatusMessage";
import { getPaper, SearchError, type Mode, type Paper, type PaperDetails } from "@/lib/search";

type Props = { paper: Paper; mode: Mode; query: string; onClose: () => void };

// Shows one paper above the results. The browser's own dialog closes with Escape and
// keeps the keyboard focus inside. The title is known already; the abstract is fetched.
export function PaperDialog({ paper, mode, query, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [details, setDetails] = useState<PaperDetails | null>(null);
  const [error, setError] = useState<SearchError | null>(null);
  const [attempt, setAttempt] = useState(1);

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
    // Keep the results still behind the window, also when their scrollbar disappears.
    const page = document.documentElement;
    page.style.paddingRight = `${window.innerWidth - page.clientWidth}px`;
    page.style.overflow = "hidden";
    return () => {
      page.style.paddingRight = "";
      page.style.overflow = "";
    };
  }, []);

  useEffect(() => {
    const request = new AbortController();
    getPaper(paper.doc_id, mode, query, request.signal).then(
      (found) => {
        if (!request.signal.aborted) setDetails(found);
      },
      (problem) => {
        if (request.signal.aborted) return;
        setError(
          problem instanceof SearchError
            ? problem
            : new SearchError("offline", "The search engine could not be reached."),
        );
      },
    );
    return () => request.abort();
  }, [paper.doc_id, mode, query, attempt]);

  function tryAgain() {
    setError(null);
    setAttempt(attempt + 1);
  }

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      aria-labelledby="paper-title"
      className="h-dvh max-h-none w-full max-w-none flex-col overflow-hidden bg-white text-ink backdrop:bg-ink/60 open:flex sm:m-auto sm:h-fit sm:max-h-[85dvh] sm:max-w-3xl sm:rounded-lg"
    >
      <div className="flex shrink-0 items-center justify-between border-b border-line py-2 pr-3 pl-5 sm:pl-8">
        <p className="font-bold text-muted">Document {paper.doc_id}</p>
        <button
          type="button"
          onClick={() => dialog.current?.close()}
          className="min-h-11 cursor-pointer rounded-md px-4 font-bold text-navy hover:bg-pale focus-visible:outline-2 focus-visible:outline-navy"
        >
          Close
        </button>
      </div>
      <div
        tabIndex={0}
        role="region"
        aria-labelledby="paper-title"
        className="relative min-h-0 flex-1 overflow-y-auto overscroll-contain px-5 py-6 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-navy sm:px-8"
      >
        <h2
          id="paper-title"
          className="font-serif text-2xl leading-tight font-bold break-words text-navy sm:text-3xl"
        >
          <Highlighted parts={paper.title_parts} />
        </h2>
        <h3 className="mt-6 text-lg font-bold text-navy">Abstract</h3>
        {details ? (
          <Abstract paper={details} />
        ) : error ? (
          <div className="mt-2">
            <StatusMessage error={error} />
            <button
              type="button"
              onClick={tryAgain}
              className="mt-4 cursor-pointer rounded-md border border-navy px-5 py-2.5 font-bold text-navy hover:bg-pale focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy"
            >
              Try again
            </button>
          </div>
        ) : (
          <p role="status" className="mt-2 text-muted">
            Loading the abstract…
          </p>
        )}
      </div>
    </dialog>
  );
}
