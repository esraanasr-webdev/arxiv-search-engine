import { ON_VERCEL } from "@/lib/deployment";
import type { SearchError } from "@/lib/search";

const HEADINGS = {
  invalid: "This query is not valid",
  setup: "The search data is not ready",
  unavailable: "Semantic mode is not available on this website",
  semantic: "Semantic search is not answering right now",
  offline: ON_VERCEL ? "The search engine did not answer" : "The search engine is not running",
};

export function StatusMessage({ error }: { error: SearchError }) {
  return (
    <div role="alert" className="rounded-md bg-gold-light p-5">
      <h2 className="font-bold text-navy">{HEADINGS[error.kind]}</h2>
      <p className="mt-1 break-words">
        {error.kind === "offline" && ON_VERCEL ? (
          "Please wait a moment, then try again."
        ) : error.kind === "offline" ? (
          <>
            In the project folder, run <code>python3 src/api.py</code>, then try again.
          </>
        ) : (
          error.message
        )}
      </p>
    </div>
  );
}
