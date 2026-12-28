"""Stage 5: AND with skip pointers.

A skip link lets a pointer jump ahead in a long postings list. A jump is safe
when the target ID is not larger than the other list's current ID, because
every ID that is passed over is then too small to match.

Compare both methods, or save the hand trace, from the project folder:

    python3 src/skip_pointers.py "medical AND image"
    python3 src/skip_pointers.py --save-trace
"""

import csv
import sys
from math import isqrt

from boolean_query import evaluate, intersect, parse
from inverted_index import ROOT, load_index

TRACE_FILE = ROOT / "results" / "skip_trace.csv"

# The toy lists used in the README and slides.
TOY_A = list(range(2, 33, 2))
TOY_B = [10, 14, 26]


class SkipPostings(list):
    """A sorted postings list with skip links: {position: target position}.

    The interval is the square root of the length, rounded down. Lists shorter
    than 4 get no links, because a jump of 1 is just a normal step.
    """

    def __init__(self, ids):
        super().__init__(ids)
        interval = isqrt(len(self))
        self.links = {}
        if interval > 1:
            for position in range(0, len(self) - interval, interval):
                self.links[position] = position + interval


def add_skip_links(index):
    """Return a copy of the index whose postings lists have skip links."""
    postings = {term: SkipPostings(ids) for term, ids in index["postings"].items()}
    return {**index, "postings": postings}


def _advance(postings, links, position, other_id):
    """Move the pointer at the smaller ID, using skip links where possible.

    Return (new position, checks). Each check is (target ID, jumped or not).
    """
    start = position
    checks = []
    while position in links:
        target = links[position]
        jump = postings[target] <= other_id
        checks.append((postings[target], jump))
        if not jump:
            break
        position = target
        if postings[position] == other_id:
            break  # the next ordinary comparison outputs the match
    if position == start:
        position += 1
    return position, checks


def intersect_with_skips(a, b, trace=None):
    """AND: return (IDs in both lists, total comparisons).

    The total is ordinary comparisons plus skip-target checks, including
    failed checks. Comparing two IDs once, as <, = or >, counts as one.
    Lists without links, such as intermediate results, use normal steps.

    If trace is a list, a row (kind, p1_id, p2_id, action) is added for every
    comparison. In a "skip check" row, one of the IDs is the skip target.
    """
    links_a = getattr(a, "links", {})
    links_b = getattr(b, "links", {})
    result = []
    comparisons = i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        comparisons += 1
        if x == y:
            result.append(x)
            i += 1
            j += 1
            action, rows = "output and advance both", []
        elif x < y:
            i, checks = _advance(a, links_a, i, y)
            action = "P1 is smaller"
            rows = [(target, y, "P1 jumps" if jump else "P1 cannot jump")
                    for target, jump in checks]
        else:
            j, checks = _advance(b, links_b, j, x)
            action = "P2 is smaller"
            rows = [(x, target, "P2 jumps" if jump else "P2 cannot jump")
                    for target, jump in checks]
        comparisons += len(rows)
        if trace is not None:
            trace.append(("ordinary", x, y, action))
            trace.extend(("skip check", *row) for row in rows)
    return result, comparisons


def summarize(trace):
    """Count the comparisons of each kind in a trace."""
    ordinary = sum(row[0] == "ordinary" for row in trace)
    jumps = sum(row[3].endswith("jumps") for row in trace)
    failed = sum(row[3].endswith("cannot jump") for row in trace)
    return {"ordinary": ordinary, "jumps": jumps, "failed": failed,
            "total": ordinary + jumps + failed}


# ------------------------------------------------------------ command line


def save_toy_trace(path=TRACE_FILE):
    """Save every comparison of both methods on the toy lists."""
    standard, skips = [], []
    intersect(TOY_A, TOY_B, standard)
    intersect_with_skips(SkipPostings(TOY_A), SkipPostings(TOY_B), skips)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "comparison", "kind", "p1_id", "p2_id", "action"])
        for number, row in enumerate(standard, start=1):
            writer.writerow(["standard", number, "ordinary", *row])
        for number, row in enumerate(skips, start=1):
            writer.writerow(["skip", number, *row])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--save-trace":
        save_toy_trace()
        print(f"Saved {TRACE_FILE.relative_to(ROOT)}")
        return
    try:
        tree = parse(sys.argv[1])
    except ValueError as error:
        sys.exit(f"Query error: {error}")
    index = add_skip_links(load_index())
    trace = []
    standard_ids, standard_total = evaluate(tree, index)
    skip_ids, skip_total = evaluate(
        tree, index, lambda a, b: intersect_with_skips(a, b, trace))
    counts = summarize(trace)
    print(f"Results: {len(skip_ids)} (same IDs: {skip_ids == standard_ids})")
    print(f"Standard AND:     {standard_total} comparisons")
    print(f"Skip-pointer AND: {skip_total} comparisons = "
          f"{counts['ordinary']} ordinary + {counts['jumps']} successful jumps "
          f"+ {counts['failed']} failed checks")


if __name__ == "__main__":
    main()
