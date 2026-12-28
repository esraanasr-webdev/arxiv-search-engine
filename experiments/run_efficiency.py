"""Stage 9A, step 2: compare standard and skip-pointer intersection.

Run from the project folder. It takes about a minute, so leave the computer
otherwise idle:

    python3 experiments/run_efficiency.py

Counts come from the Stage 4 and Stage 5 functions. Those functions also do
extra work to record the counts, so the main times come from two timing-only
versions below. They make the same decisions without counting. The original
functions are timed too and saved in separate columns.
"""

import csv
import gc
import json
import platform
import random
import subprocess
import sys
from datetime import date
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boolean_query import intersect, parse, query_terms  # noqa: E402
from inverted_index import load_index, lookup  # noqa: E402
from skip_pointers import (SkipPostings, add_skip_links, intersect_with_skips,  # noqa: E402
                           summarize)

RESULTS = ROOT / "results"
QUERIES_FILE = RESULTS / "efficiency_queries.csv"
RESULTS_FILE = RESULTS / "efficiency_results.csv"
RUNS_FILE = RESULTS / "efficiency_runs.csv"
BUILD_FILE = RESULTS / "link_build.csv"

RUNS = 3                # separate Python processes
ROUNDS = 30             # samples per query and method in each run
SAMPLE_NS = 2_000_000   # each sample lasts at least about 2 ms
BUILD_REPEATS = 20
MARGIN = 0.05           # smaller differences count as "no clear difference"
SEED = 7015
METHODS = ("standard", "skip", "original_standard", "original_skip")

# Counts found in Stage 5: (standard, skip total).
STAGE_5 = {"medical AND image": (584, 603), "medical AND underwater": (145, 104)}


# ---------------------------------------------------- timing-only versions


def timed_standard(a, b):
    """The Stage 4 intersection without counting."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            result.append(x)
            i += 1
            j += 1
        elif x < y:
            i += 1
        else:
            j += 1
    return result


def timed_skips(a, b, links_a, links_b):
    """The Stage 5 intersection without counting."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            result.append(x)
            i += 1
            j += 1
        elif x < y:
            start = i
            while i in links_a:
                target = links_a[i]
                target_id = a[target]
                if target_id > y:
                    break
                i = target
                if target_id == y:
                    break
            if i == start:
                i += 1
        else:
            start = j
            while j in links_b:
                target = links_b[j]
                target_id = b[target]
                if target_id > x:
                    break
                j = target
                if target_id == x:
                    break
            if j == start:
                j += 1
    return result


# ------------------------------------------------------------- experiment


def load_queries():
    with QUERIES_FILE.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def query_lists(index, query):
    """Return the two postings lists of a query, with skip links."""
    first, second = query_terms(parse(query))
    return SkipPostings(lookup(index, first)), SkipPostings(lookup(index, second))


def count(a, b):
    """Return the comparison counts, after checking that all methods agree."""
    ids, standard = intersect(a, b)
    trace = []
    skip_ids, skip_total = intersect_with_skips(a, b, trace)
    plain_a, plain_b = list(a), list(b)
    assert ids == skip_ids == sorted(set(a) & set(b))
    assert ids == timed_standard(plain_a, plain_b)
    assert ids == timed_skips(plain_a, plain_b, a.links, b.links)
    parts = summarize(trace)
    assert parts["total"] == skip_total
    return {"results": len(ids), "standard_comparisons": standard,
            "skip_ordinary": parts["ordinary"], "skip_jumps": parts["jumps"],
            "skip_failed_checks": parts["failed"], "skip_total": skip_total}


def prepare_calls(a, b):
    """Return one (function, arguments) pair per method, on the same postings."""
    plain_a, plain_b = list(a), list(b)
    return {"standard": (timed_standard, (plain_a, plain_b)),
            "skip": (timed_skips, (plain_a, plain_b, a.links, b.links)),
            "original_standard": (intersect, (a, b)),
            "original_skip": (intersect_with_skips, (a, b))}


def time_calls(function, arguments, repeats):
    """Return the average time of one call in nanoseconds."""
    start = perf_counter_ns()
    for _ in range(repeats):
        function(*arguments)
    return (perf_counter_ns() - start) / repeats


def one_run(run_number):
    """Time every query in this process. Return the summaries in microseconds."""
    index = load_index()
    calls = [prepare_calls(*query_lists(index, q["query"])) for q in load_queries()]
    generator = random.Random(SEED + run_number)
    gc.disable()

    # Warm-up. These times only decide how often a sample repeats the query.
    repeats = []
    for methods in calls:
        fastest = min(time_calls(*methods[m], 50) for m in METHODS)
        repeats.append(max(1, round(SAMPLE_NS / fastest)))

    samples = [{m: [] for m in METHODS} for _ in calls]
    for round_number in range(ROUNDS):
        order = list(range(len(calls)))
        generator.shuffle(order)
        methods = METHODS if round_number % 2 == 0 else METHODS[::-1]
        for q in order:
            for m in methods:
                samples[q][m].append(time_calls(*calls[q][m], repeats[q]) / 1000)

    builds = []
    for _ in range(BUILD_REPEATS):
        start = perf_counter_ns()
        linked = add_skip_links(index)
        builds.append((perf_counter_ns() - start) / 1e6)
    links = sum(len(ids.links) for ids in linked["postings"].values())
    summary = []
    for query in samples:
        row = {}
        for m in METHODS:
            low, middle, high = quantiles(query[m], n=4)
            row[m] = [middle, low, high]
        summary.append(row)
    return {"queries": summary, "build_ms": median(builds), "links": links,
            "lists": len(linked["postings"])}


def verdict(ratios):
    """Compare skip time / standard time across the separate runs."""
    if all(r < 1 - MARGIN for r in ratios):
        return "skip faster"
    if all(r > 1 + MARGIN for r in ratios):
        return "skip slower"
    return "no clear difference"


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path.relative_to(ROOT)}")


def processor_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main():
    if sys.argv[1:2] == ["--one-run"]:
        json.dump(one_run(int(sys.argv[2])), sys.stdout)
        return
    index = load_index()
    queries = load_queries()
    counts = [count(*query_lists(index, q["query"])) for q in queries]
    for query, row in zip(queries, counts):
        expected = STAGE_5.get(query["query"])
        found = (row["standard_comparisons"], row["skip_total"])
        assert expected in (None, found), f"Stage 5 counts changed: {query['query']}"
    print(f"All methods return identical IDs for {len(queries)} queries.")

    runs = []
    for number in range(1, RUNS + 1):
        output = subprocess.run([sys.executable, __file__, "--one-run", str(number)],
                                check=True, capture_output=True, text=True).stdout
        runs.append(json.loads(output))
        print(f"Timing run {number} of {RUNS} finished.")

    results, run_rows = [], []
    for q, (query, row) in enumerate(zip(queries, counts)):
        lengths = int(query["length_1"]), int(query["length_2"])
        timings = [run["queries"][q] for run in runs]
        ratios = [t["skip"][0] / t["standard"][0] for t in timings]
        middle = {m: median(t[m][0] for t in timings) for m in METHODS}
        results.append({
            "query_id": query["query_id"], "group": query["group"],
            "query": query["query"], "length_1": lengths[0], "length_2": lengths[1],
            "total_length": sum(lengths), **row,
            "comparisons_saved": row["standard_comparisons"] - row["skip_total"],
            "standard_us": f"{middle['standard']:.3f}",
            "skip_us": f"{middle['skip']:.3f}",
            "skip_to_standard_time": f"{median(ratios):.3f}",
            "time_verdict": verdict(ratios),
            "original_standard_us": f"{middle['original_standard']:.3f}",
            "original_skip_us": f"{middle['original_skip']:.3f}"})
        for number, t in enumerate(timings, start=1):
            for m in METHODS:
                run_rows.append({"run": number, "query_id": query["query_id"], "method": m,
                                 "median_us": f"{t[m][0]:.3f}", "q1_us": f"{t[m][1]:.3f}",
                                 "q3_us": f"{t[m][2]:.3f}"})
    write_rows(RESULTS_FILE, results)
    write_rows(RUNS_FILE, run_rows)
    write_rows(BUILD_FILE, [{
        "postings_lists": run["lists"], "skip_links": run["links"], "run": number,
        "median_build_ms": f"{run['build_ms']:.2f}", "repeats": BUILD_REPEATS,
        "python": platform.python_version(), "processor": processor_name(),
        "date": date.today().isoformat()} for number, run in enumerate(runs, start=1)])


if __name__ == "__main__":
    main()
