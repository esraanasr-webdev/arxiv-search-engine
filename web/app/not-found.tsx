import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <main className="mx-auto max-w-4xl px-5 py-12">
      <p className="font-bold text-muted">404</p>
      <h1 className="mt-1 font-serif text-3xl font-bold text-navy">Page not found</h1>
      <p className="mt-3">
        No paper or page has this address. Papers are numbered from 1 to 1,488.
      </p>
      <Link
        href="/"
        className="mt-6 inline-block rounded-md border border-navy px-5 py-2.5 font-bold text-navy hover:bg-pale focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-navy"
      >
        Search the papers
      </Link>
    </main>
  );
}
