"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ResultList } from "@/components/ResultList";
import { SearchForm } from "@/components/SearchForm";
import { StatusMessage } from "@/components/StatusMessage";
import {
  PAGE_SIZE,
  SearchError,
  search,
  searchAddress,
  type Mode,
  type SearchResult,
} from "@/lib/search";

export function SearchPage({ semantic }: { semantic: boolean }) {
  const [mode, setMode] = useState<Mode>("boolean");
  const [query, setQuery] = useState("");
  const [searchedMode, setSearchedMode] = useState<Mode | null>(null); // mode of the latest search
  const [result, setResult] = useState<SearchResult | null>(null);
  const [error, setError] = useState<SearchError | null>(null);
  const [loading, setLoading] = useState(false);
  const request = useRef<AbortController | null>(null);

  const load = useCallback(async (nextMode: Mode, nextQuery: string, limit: number) => {
    request.current?.abort(); // a newer search replaces an unfinished one
    const current = new AbortController();
    request.current = current;
    setSearchedMode(nextMode);
    setLoading(true);
    setError(null);
    try {
      const found = await search(nextMode, nextQuery, limit, current.signal);
      if (current.signal.aborted) return;
      setResult(found);
      window.history.replaceState(null, "", searchAddress(found.mode, found.query, found.shown));
    } catch (problem) {
      if (current.signal.aborted) return;
      setResult(null);
      setError(
        problem instanceof SearchError
          ? problem
          : new SearchError("offline", "The search engine could not be reached."),
      );
    } finally {
      if (!current.signal.aborted) setLoading(false);
    }
  }, []);

  // The address holds the query, the mode and how many papers are shown, so a search
  // can be reloaded or bookmarked, and the Back button works.
  const openAddress = useCallback(() => {
    const address = new URLSearchParams(window.location.search);
    const nextQuery = address.get("q");
    const askedMode = address.get("mode");
    const nextMode = askedMode === "phrase" || askedMode === "semantic" ? askedMode : "boolean";
    setMode(nextMode);
    setQuery(nextQuery ?? "");
    setResult(null);
    setError(null);
    if (nextQuery === null) {
      request.current?.abort();
      setSearchedMode(null);
      setLoading(false);
    } else {
      const shown = Number(address.get("show"));
      const limit = Number.isInteger(shown) && shown > PAGE_SIZE ? Math.min(shown, 1488) : PAGE_SIZE;
      void load(nextMode, nextQuery, limit);
    }
  }, [load]);

  useEffect(() => {
    openAddress();
    window.addEventListener("popstate", openAddress);
    return () => {
      window.removeEventListener("popstate", openAddress);
      request.current?.abort();
    };
  }, [openAddress]);

  function startSearch(nextMode: Mode, nextQuery: string) {
    window.history.pushState(null, "", searchAddress(nextMode, nextQuery, PAGE_SIZE));
    setMode(nextMode);
    setQuery(nextQuery);
    setResult(null);
    void load(nextMode, nextQuery, PAGE_SIZE);
  }

  // Choosing another tab does not search. Until the next search, the results of the
  // other mode are hidden, so they never appear under the wrong tab.
  const otherMode = searchedMode !== null && searchedMode !== mode;

  return (
    <>
      <header className="bg-navy">
        <div className="mx-auto max-w-4xl px-5 pt-8 pb-7">
          <h1 className="font-serif text-3xl font-bold text-white">Academic paper search</h1>
          <p className="mt-1 mb-6 text-white/85">1,488 arXiv papers on AI, published in 2025</p>
          <SearchForm
            mode={mode}
            query={query}
            loading={loading && !otherMode}
            semantic={semantic}
            onMode={setMode}
            onQuery={setQuery}
            onSearch={startSearch}
          />
        </div>
      </header>
      <main className="mx-auto max-w-4xl px-5 py-7">
        {otherMode && (
          <p role="status" className="text-muted">
            Press Search to run this query in <span className="capitalize">{mode}</span> mode.
          </p>
        )}
        {!otherMode && error && <StatusMessage error={error} />}
        {!otherMode && loading && !result && (
          <p role="status" className="text-muted">
            Searching…
          </p>
        )}
        {!otherMode && result && (
          <ResultList
            result={result}
            loading={loading}
            onMore={() => load(result.mode, result.query, result.shown + PAGE_SIZE)}
          />
        )}
        {!otherMode && !result && !error && !loading && (
          <p className="text-muted">Type a query, or choose one of the examples above.</p>
        )}
      </main>
    </>
  );
}
