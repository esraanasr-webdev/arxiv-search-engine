"""Bonus evaluation, step 2: compare the three search modes at a cutoff of 10.

Run from the project folder, after every row of new_judgments.csv has a label:

    python3 experiments/semantic_score.py

    Precision@10       relevant papers in the first 10 / 10
    Pooled Recall@10   relevant papers in the first 10 / relevant papers in the pool
    F1@10              2 x relevant papers in the first 10 / (10 + relevant in the pool)

Precision always divides by 10, even if a mode returned fewer papers. The pool of a
need is its Stage 9 pool plus the new papers, and is the same for all three modes.
If the pool has no relevant paper, recall is "n/a" and F1 is 0.

The Stage 9 labels and results are only read.
"""

import sys
from collections import Counter

from build_pool import JUDGMENTS_FILE, load_frozen_corpus, load_needs, read_rows
from score import mean, show
from semantic_pool import (FOLDER, METHODS, SHEET_FILE, SOURCES_FILE, TOP_FILE, load_config,
                           write_csv)

SCORES_FILE = FOLDER / "comparison_at_10.csv"
EXAMPLES_FILE = FOLDER / "semantic_top10_labeled.csv"


def key(row):
    return row["need_id"].strip(), int(row["doc_id"])


def score_at_k(first, relevant, k):
    """Return (relevant papers found, precision, recall, F1) for the first k papers."""
    hits = len(set(first[:k]) & relevant)
    recall = hits / len(relevant) if relevant else None
    return hits, hits / k, recall, 2 * hits / (k + len(relevant))


def find_problems(old, new, sources, top, needs, documents):
    """Return a list of reasons why the bonus comparison cannot be scored."""
    problems = []
    for name, rows in (("judgments.csv", old), ("new_judgments.csv", new)):
        for row in rows:
            if row["relevant"].strip() not in ("0", "1"):
                problems.append(f"{name}: need {row['need_id']}, doc {row['doc_id']} "
                                f"has label {row['relevant']!r}")
    counts = Counter(key(row) for row in old + new)
    problems += [f"{pair} is judged {n} times" for pair, n in counts.items() if n > 1]
    if sorted(map(key, new)) != sorted(map(key, sources)):
        problems.append("new_judgments.csv and new_judgment_sources.csv differ")
    problems += [f"{pair} has no label row" for pair in sorted({key(r) for r in top} - set(counts))]
    rules = {str(n["need_id"]): n["relevance_rule"] for n in needs}
    for row in new:
        paper = documents[int(row["doc_id"])]
        if (row["title"], row["abstract"], row["relevance_rule"]) != (
                paper["title"], paper["abstract"], rules[row["need_id"].strip()]):
            problems.append(f"new_judgments.csv: {key(row)} has changed text")
    return problems


def main():
    documents = {d["doc_id"]: d for d in load_frozen_corpus()[0]}
    needs, config = load_needs(), load_config()
    old, new, top = read_rows(JUDGMENTS_FILE), read_rows(SHEET_FILE), read_rows(TOP_FILE)
    problems = find_problems(old, new, read_rows(SOURCES_FILE), top, needs, documents)
    if problems:
        sys.exit("Not scored:\n" + "\n".join(problems))
    labels = {key(row): int(row["relevant"]) for row in old + new}
    print(f"Validated {len(old)} existing and {len(new)} new labels.\n")

    k, rows, examples = config["k"], [], []
    values = {method: [] for method in METHODS}
    print("need  method    in top 10  relevant found  relevant in pool     P@10     R@10    F1@10")
    for need in needs:
        need_id = str(need["need_id"])
        relevant = {doc for (n, doc), label in labels.items() if n == need_id and label}
        pool = sum(n == need_id for n, _ in labels)
        first = {m: [int(r["doc_id"]) for r in top
                     if r["need_id"] == need_id and r["method"] == m] for m in METHODS}
        for method in METHODS:
            hits, *measures = score_at_k(first[method], relevant, k)
            values[method].append(measures)
            p, r, f1 = map(show, measures)
            rows.append({"need_id": need_id, "need": need["need"], "method": method,
                         "pool_size": pool, "in_top_10": len(first[method]),
                         "relevant_found": hits, "relevant_in_pool": len(relevant),
                         "precision_at_10": p, "pooled_recall_at_10": r, "f1_at_10": f1})
            print(f"{need_id:>4}  {method:<9}{len(first[method]):>10}{hits:>16}"
                  f"{len(relevant):>18}{p:>9}{r:>9}{f1:>9}")
        for method_row in top:
            if method_row["need_id"] == need_id and method_row["method"] == "semantic":
                doc_id = int(method_row["doc_id"])
                examples.append({
                    "need_id": need_id, "rank": method_row["rank"],
                    "cosine": method_row["cosine"], "doc_id": doc_id,
                    "title": documents[doc_id]["title"], "relevant": labels[need_id, doc_id],
                    "found_by_full_boolean_or_phrase": int(any(
                        int(r["doc_id"]) == doc_id and "1" in (r["boolean"], r["phrase"])
                        for r in read_rows(JUDGMENTS_FILE.with_name("pool_sources.csv"))
                        if r["need_id"] == need_id))})
    print("\nMean over needs")
    for method, measures in values.items():
        print(f"  {method:<9}" + "  ".join(
            f"{name} {show(mean(column)[0])}" for name, column in
            zip(("P@10", "R@10", "F1@10"), zip(*measures))))
    print()
    write_csv(SCORES_FILE, list(rows[0]), rows)
    write_csv(EXAMPLES_FILE, list(examples[0]), examples)


if __name__ == "__main__":
    main()
