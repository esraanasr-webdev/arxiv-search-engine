import type { TextPart } from "@/lib/search";

// The parts come from the Python engine and together are the original text. React
// writes them as text, so nothing in a title or abstract can run as HTML.
export function Highlighted({ parts }: { parts: TextPart[] }) {
  return parts.map((part, number) =>
    part.match ? (
      <mark key={number} className="rounded-sm bg-gold-light text-inherit">
        {part.text}
      </mark>
    ) : (
      part.text
    ),
  );
}
