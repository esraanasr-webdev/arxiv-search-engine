import type { SearchError } from "@/lib/search";

const HEADINGS = {
  invalid: "This query is not valid",
  setup: "The search data is not ready",
  offline: "The search engine is not running",
};

export function StatusMessage({ error }: { error: SearchError }) {
  return (
    <div role="alert" className="rounded-md bg-gold-light p-5">
      <h2 className="font-bold text-navy">{HEADINGS[error.kind]}</h2>
      <p className="mt-1 break-words">
        {error.kind === "offline" ? (
          <>
            In the project folder, run <code>python3 src/api.py</code>, then search again.
          </>
        ) : (
          error.message
        )}
      </p>
    </div>
  );
}
