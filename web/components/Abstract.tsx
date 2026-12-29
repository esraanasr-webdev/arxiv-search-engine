import { Highlighted } from "@/components/Highlighted";
import type { PaperDetails } from "@/lib/search";

// The full abstract and the arXiv link, used by the paper window and the paper page.
export function Abstract({ paper }: { paper: PaperDetails }) {
  return (
    <>
      <p className="mt-2 max-w-prose text-lg leading-relaxed break-words">
        <Highlighted parts={paper.abstract_parts} />
      </p>
      <a
        href={paper.arxiv_url}
        target="_blank"
        rel="noreferrer"
        className="mt-7 inline-block rounded-md border border-navy px-5 py-2.5 font-bold text-navy hover:bg-pale focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy"
      >
        View on arXiv ({paper.arxiv_id})<span className="sr-only">, opens in a new tab</span>
      </a>
    </>
  );
}
