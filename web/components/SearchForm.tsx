import type { Mode } from "@/lib/search";

const HINTS: Record<Mode, string> = {
  boolean: "Combine words with AND, OR and NOT in capitals. Use parentheses to group.",
  phrase: "Finds the words next to each other, in this order, in the title or abstract.",
  semantic: "Describe the topic in your own words. Papers are ranked by similar meaning.",
};

const PLACEHOLDERS: Record<Mode, string> = {
  boolean: "medical AND image",
  phrase: "deep learning",
  semantic: "helping underwater robots see clearly",
};

// The seven required demo cases, and one for the optional Semantic mode.
const EXAMPLES: { mode: Mode; query: string }[] = [
  { mode: "boolean", query: "robot" },
  { mode: "boolean", query: "medical AND image" },
  { mode: "boolean", query: "robot OR vision" },
  { mode: "boolean", query: "medical NOT MRI" },
  { mode: "boolean", query: "deep AND learning NOT survey" },
  { mode: "phrase", query: "deep learning" },
  { mode: "boolean", query: "underwater AND ECG" },
  { mode: "semantic", query: "helping underwater robots see clearly" },
];

type Props = {
  mode: Mode;
  query: string;
  loading: boolean;
  semantic: boolean; // whether Semantic mode can be used here
  onMode: (mode: Mode) => void;
  onQuery: (query: string) => void;
  onSearch: (mode: Mode, query: string) => void;
};

export function SearchForm({ mode, query, loading, semantic, onMode, onQuery, onSearch }: Props) {
  return (
    <>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          onSearch(mode, query);
        }}
        className="flex flex-col gap-3 sm:flex-row"
      >
        <fieldset className="flex shrink-0 rounded-md bg-white/15 p-1">
          <legend className="sr-only">Search mode</legend>
          {(["boolean", "phrase", "semantic"] as const).map((option) => (
            <label
              key={option}
              className="flex flex-1 cursor-pointer items-center justify-center rounded px-4 py-2 font-bold text-white capitalize has-checked:bg-white has-checked:text-navy has-disabled:cursor-not-allowed has-disabled:opacity-60 has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-gold"
            >
              <input
                type="radio"
                name="mode"
                value={option}
                checked={mode === option}
                disabled={!semantic && option === "semantic"}
                onChange={() => onMode(option)}
                className="sr-only"
              />
              {option}
            </label>
          ))}
        </fieldset>
        <input
          type="text"
          value={query}
          onChange={(event) => onQuery(event.target.value)}
          aria-label="Query"
          aria-describedby="hint"
          placeholder={PLACEHOLDERS[mode]}
          autoComplete="off"
          spellCheck={false}
          className="min-w-0 flex-1 rounded-md bg-white px-4 py-3 text-lg text-ink placeholder:text-muted focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold"
        />
        <button
          type="submit"
          disabled={loading}
          className="cursor-pointer rounded-md bg-gold px-6 py-3 font-bold text-navy hover:bg-gold-light focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white disabled:cursor-wait sm:w-36"
        >
          {loading ? "Searching…" : "Search"}
        </button>
      </form>
      <p id="hint" className="mt-3 text-sm text-white/85">
        {HINTS[mode]}
      </p>
      {!semantic && (
        <p className="mt-1 text-sm text-white/85">
          Semantic mode is not available on this website. It works in a local copy of the project.
        </p>
      )}
      <div className="mt-4 flex flex-wrap items-center gap-2 text-sm">
        <span className="text-white/85">Try:</span>
        {EXAMPLES.filter((example) => semantic || example.mode !== "semantic").map((example) => (
          <button
            key={example.query}
            type="button"
            onClick={() => onSearch(example.mode, example.query)}
            className="cursor-pointer rounded border border-white/35 px-2.5 py-1 text-white hover:bg-white/15 focus-visible:outline-2 focus-visible:outline-gold"
          >
            {example.mode === "phrase" ? `“${example.query}”` : example.query}
          </button>
        ))}
      </div>
    </>
  );
}
