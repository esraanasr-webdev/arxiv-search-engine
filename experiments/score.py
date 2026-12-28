"""Stage 9B, step 2: score Boolean and phrase search with the manual labels.

Run from the project folder:

    python3 experiments/score.py

Precision         relevant retrieved / retrieved
Recall (in pool)  relevant retrieved / relevant papers in the judged pool
F1                2 x relevant retrieved / (retrieved + relevant in pool)

The F1 formula is the usual 2PR / (P + R) written with counts.

When a denominator is zero the measure is undefined. It is saved as "n/a", never
as 0, and left out of the averages:

- Precision: nothing was retrieved.
- Recall: the pool has no relevant paper.
- F1: both of the above. If only one is true, F1 is 0.

Nothing is scored until every expected paper has a label of 0 or 1. Labels are
never changed here.
"""

import csv
import sys
from collections import Counter

from build_pool import (JUDGMENTS_FILE, METHODS, POSITIONAL_INDEX_FILE, ROOT,
                        SOURCES_FILE, build_pool, load_frozen_corpus, load_index,
                        load_needs, pool_ids, read_rows)

RESULTS_FILE = ROOT / "results" / "effectiveness.csv"
EXAMPLES_FILE = ROOT / "results" / "phrase_examples.csv"
UNDEFINED = "n/a"


def key(row):
    return row["need_id"].strip(), row["doc_id"].strip()


def find_problems(sheet, sources, pools, needs, documents):
    """Return a list of reasons why the sheet cannot be scored."""
    problems = []
    expected = {(str(need_id), str(doc_id))
                for need_id, pool in pools.items() for doc_id in pool_ids(pool)}
    for name, rows in (("judgments.csv", sheet), ("pool_sources.csv", sources)):
        counts = Counter(key(row) for row in rows)
        problems += [f"{name}: {pair} appears {n} times" for pair, n in counts.items() if n > 1]
        problems += [f"{name}: {pair} is missing" for pair in sorted(expected - set(counts))]
        problems += [f"{name}: {pair} is not expected" for pair in sorted(set(counts) - expected)]
    rules = {str(need["need_id"]): need["relevance_rule"] for need in needs}
    for row in sheet:
        if row["relevant"].strip() not in ("0", "1"):
            problems.append(f"judgments.csv: {key(row)} has label {row['relevant']!r}")
        if key(row) in expected:
            paper = documents[int(row["doc_id"])]
            if (row["title"], row["abstract"], row["relevance_rule"]) != (
                    paper["title"], paper["abstract"], rules[row["need_id"].strip()]):
                problems.append(f"judgments.csv: {key(row)} has changed text")
    for row in sources:
        if key(row) in expected:
            pool = pools[int(row["need_id"])]
            if any(int(row[m]) != int(int(row["doc_id"]) in pool[m]) for m in METHODS):
                problems.append(f"pool_sources.csv: {key(row)} does not match the search")
    return problems


def score(retrieved, relevant):
    """Return the relevant retrieved count, precision, recall and F1."""
    hits = len(retrieved & relevant)
    precision = hits / len(retrieved) if retrieved else None
    recall = hits / len(relevant) if relevant else None
    both = len(retrieved) + len(relevant)
    return hits, precision, recall, 2 * hits / both if both else None


def mean(values):
    """Return the mean of the defined values and how many there were."""
    defined = [value for value in values if value is not None]
    return (sum(defined) / len(defined) if defined else None), len(defined)


def show(value):
    return UNDEFINED if value is None else f"{value:.4f}"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path.relative_to(ROOT)}")


def main():
    documents = {d["doc_id"]: d for d in load_frozen_corpus()[0]}
    indexes = load_index(), load_index(POSITIONAL_INDEX_FILE)
    needs = load_needs()
    pools = {n["need_id"]: build_pool(n, documents, *indexes) for n in needs}
    sheet = read_rows(JUDGMENTS_FILE)
    problems = find_problems(sheet, read_rows(SOURCES_FILE), pools, needs, documents)
    if problems:
        sys.exit("Not scored:\n" + "\n".join(problems))
    print(f"Validated {len(sheet)} labels.\n")

    rows, examples, scores = [], [], {"boolean": [], "phrase": []}
    print("need  method   retrieved  relevant retrieved  relevant in pool"
          "  precision  recall (pool)      F1")
    for need in needs:
        need_id, pool = need["need_id"], pools[need["need_id"]]
        relevant = {int(r["doc_id"]) for r in sheet
                    if key(r)[0] == str(need_id) and r["relevant"].strip() == "1"}
        for method in scores:
            hits, *measures = score(pool[method], relevant)
            scores[method].append(measures)
            rows.append({"need_id": need_id, "need": need["need"], "method": method,
                         "query": need[method], "pool_size": len(pool_ids(pool)),
                         "retrieved": len(pool[method]), "relevant_retrieved": hits,
                         "relevant_in_pool": len(relevant),
                         **dict(zip(("precision", "recall_in_pool", "f1"),
                                    map(show, measures)))})
            p, r, f1 = map(show, measures)
            print(f"{need_id:>4}  {method:<8}{len(pool[method]):>10}{hits:>20}"
                  f"{len(relevant):>18}{p:>11}{r:>15}{f1:>8}")
        for doc_id in sorted(pool["phrase"]):
            examples.append({"need_id": need_id, "phrase": need["phrase"], "doc_id": doc_id,
                             "title": documents[doc_id]["title"],
                             "relevant": int(doc_id in relevant)})
        sampled = (pool["broader"] | pool["random"]) & relevant
        print(f"      relevant papers that neither query found: {len(sampled)} "
              f"(broader sample {len(pool['broader'] & relevant)}, "
              f"random sample {len(pool['random'] & relevant)})")
    print("\nMean over needs (number of defined values)")
    for method, values in scores.items():
        means = [mean(column) for column in zip(*values)]
        print(f"  {method:<8}" + "  ".join(
            f"{name} {show(m)} ({n})" for name, (m, n) in zip(("P", "R", "F1"), means)))
    print()
    write_csv(RESULTS_FILE, rows)
    write_csv(EXAMPLES_FILE, examples)


if __name__ == "__main__":
    main()
