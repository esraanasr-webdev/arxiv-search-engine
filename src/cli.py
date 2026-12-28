"""Stage 8: command-line search interface.

This file only reads the query and prints the results. The search itself is in
search_service.py, which the web API uses too.

One query:
    python3 src/cli.py --mode boolean "medical AND image"
    python3 src/cli.py --mode phrase "side effects" --snippet
    python3 src/cli.py --mode semantic "helping underwater robots see clearly"

Semantic mode is optional and needs requirements-semantic.txt.

Interactive:
    python3 src/cli.py

Exit codes: 0 = the query ran, even with no results; 1 = a data file is
missing or does not match the corpus; 2 = invalid query or option.
"""

import argparse
import sys

from search_service import DEFAULT_LIMIT, Engine, SetupError, run_search


def print_results(result, show_snippets):
    """Print one search result. Only Semantic mode ranks the papers."""
    total, shown = result["total"], result["shown"]
    if result["mode"] == "semantic":
        print(f"Mode: Semantic\nQuery: {result['query']}")
        for note in result["notes"]:
            print(note)
        print(f"Top {shown} of {total} papers, ranked by cosine similarity\n")
        for rank, paper in enumerate(result["results"], start=1):
            print(f"{rank:>3}. {paper['score']:.4f}  {paper['doc_id']:>5}  {paper['title']}")
        return
    print(f"Mode: {result['mode'].capitalize()}\nQuery: {result['query']}")
    print(f"Normalized: {result['normalized']}")
    for note in result["notes"]:
        print(note)
    if not total:
        print("0 results\nNo paper matches this query.")
        return
    label = "result" if total == 1 else "results"
    part = f"showing 1-{shown}, " if shown < total else ""
    print(f"{total} {label} ({part}in document ID order)\n")
    for paper in result["results"]:
        print(f"{paper['doc_id']:>5}  {paper['title']}")
        snippet = paper["snippet"]
        if show_snippets and snippet:
            text = f"{snippet['before']} [{snippet['match']}] {snippet['after']}".strip()
            print(f"       Normalized snippet, {snippet['field']} position "
                  f"{snippet['position']}: {text}")


def run_query(engine, mode, query, limit, snippet):
    """Run one query and print it. Raise ValueError if the query is invalid."""
    print_results(run_search(engine, mode, query, limit), snippet)


# ------------------------------------------------------------- interaction


def interactive(engine, limit, snippet):
    """Ask for a mode and a query until the user quits."""
    modes = {"b": "boolean", "boolean": "boolean", "p": "phrase", "phrase": "phrase",
             "s": "semantic", "semantic": "semantic"}
    print("Academic paper search. Only Semantic mode ranks the results.")
    while True:
        answer = input("\nMode: (b)oolean, (p)hrase, (s)emantic or (q)uit? ").strip().lower()
        if answer in ("q", "quit"):
            return
        if answer not in modes:
            print("Please type b, p, s or q.")
            continue
        while True:
            query = input("Query (leave empty to change mode): ").strip()
            if not query:
                break
            print()
            try:
                run_query(engine, modes[answer], query, limit, snippet)
                break
            except ValueError as error:
                print(f"Invalid query: {error}\nPlease try again.\n")


def positive_number(text):
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError("must be a whole number, 1 or more")
    return int(text)


def main(arguments=None):
    """Run the interface and return its exit code."""
    parser = argparse.ArgumentParser(
        description="Search 1,488 AI research papers.",
        epilog="Without a query, the program starts in interactive mode.")
    parser.add_argument("query", nargs="?", help="the query, in quotes")
    parser.add_argument("--mode", choices=("boolean", "phrase", "semantic"),
                        help="required with a query")
    parser.add_argument("--limit", type=positive_number, default=DEFAULT_LIMIT,
                        metavar="N", help="papers to list (default: %(default)s)")
    parser.add_argument("--snippet", action="store_true",
                        help="show normalized words around the first match "
                             "(Boolean and Phrase modes)")
    options = parser.parse_args(arguments)
    if options.query is not None and options.mode is None:
        parser.error("choose --mode boolean, phrase or semantic")
    if options.query is None and options.mode is not None:
        parser.error("give a query, or leave out --mode for interactive mode")

    try:
        engine = Engine()
        if options.query is None:
            interactive(engine, options.limit, options.snippet)
        else:
            run_query(engine, options.mode, options.query, options.limit,
                      options.snippet)
    except SetupError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"Invalid query: {error}", file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
