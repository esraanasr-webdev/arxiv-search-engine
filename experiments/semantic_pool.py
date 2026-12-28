"""Bonus evaluation, step 1: find the first 10 papers of each search mode.

Run from the project folder, with the optional semantic libraries installed:

    .venv/bin/python experiments/semantic_pool.py

The queries and the cutoff come from semantic_config.json, which was fixed before any
semantic result was seen. Semantic results are ranked by cosine similarity. Boolean
and Phrase results are not ranked, so their order is the document ID.

Papers with no label yet go to results/semantic/new_judgments.csv. That sheet does not
say how a paper was found: this is kept in new_judgment_sources.csv. An existing sheet
is never overwritten. The Stage 9 files are only read.
"""

import csv
import json
import random
import sys

from build_pool import (JUDGMENTS_FILE, POSITIONAL_INDEX_FILE, ROOT, load_frozen_corpus,
                        load_index, load_needs, read_rows, search, search_phrase)
from semantic_search import MODEL_ID, REVISION, SemanticIndex

CONFIG_FILE = ROOT / "experiments" / "semantic_config.json"
FOLDER = ROOT / "results" / "semantic"
TOP_FILE = FOLDER / "top10.csv"
SHEET_FILE = FOLDER / "new_judgments.csv"
SOURCES_FILE = FOLDER / "new_judgment_sources.csv"
SEED = 7015
METHODS = ("boolean", "phrase", "semantic")


def load_config():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path.relative_to(ROOT)}")


def main():
    if SHEET_FILE.exists():
        sys.exit(f"{SHEET_FILE.relative_to(ROOT)} already exists and may hold labels.")
    config = load_config()
    if (config["model_id"], config["revision"]) != (MODEL_ID, REVISION):
        sys.exit("The configuration names a different model.")
    corpus, fingerprint = load_frozen_corpus()
    documents = {d["doc_id"]: d for d in corpus}
    boolean_index, positional_index = load_index(), load_index(POSITIONAL_INDEX_FILE)
    semantic = SemanticIndex(fingerprint)
    judged = {(r["need_id"], int(r["doc_id"])) for r in read_rows(JUDGMENTS_FILE)}

    top, sheet, sources = [], [], []
    print("need  boolean  phrase  semantic  already judged  new to judge")
    for need in load_needs():
        need_id = str(need["need_id"])
        queries = {"boolean": need["boolean"], "phrase": need["phrase"],
                   "semantic": config["queries"][need_id]}
        ranked = semantic.search(queries["semantic"])[0]
        found = {"boolean": [(n, None) for n in search(need["boolean"], boolean_index)[0]],
                 "phrase": [(n, None) for n in search_phrase(need["phrase"], positional_index)],
                 "semantic": ranked}
        first = {m: found[m][:config["k"]] for m in METHODS}
        for method in METHODS:
            for rank, (doc_id, score) in enumerate(first[method], start=1):
                top.append({"need_id": need_id, "method": method, "query": queries[method],
                            "rank": rank, "doc_id": doc_id,
                            "cosine": "" if score is None else f"{score:.6f}"})
        papers = {doc_id for method in METHODS for doc_id, _ in first[method]}
        new = sorted(n for n in papers if (need_id, n) not in judged)
        random.Random(f"{SEED}-semantic-{need_id}").shuffle(new)
        print(f"{need_id:>4}" + "".join(f"{len(first[m]):>{w}}" for m, w in
                                        zip(METHODS, (9, 8, 10)))
              + f"{len(papers) - len(new):>16}{len(new):>14}")
        for doc_id in new:
            sheet.append({"need_id": need_id, "need": need["need"],
                          "relevance_rule": need["relevance_rule"], "doc_id": doc_id,
                          "title": documents[doc_id]["title"],
                          "abstract": documents[doc_id]["abstract"],
                          "relevant": "", "notes": ""})
        for doc_id in sorted(new):
            sources.append({"need_id": need_id, "doc_id": doc_id,
                            **{m: int(doc_id in dict(first[m])) for m in METHODS}})
    print(f"New papers to judge: {len(sheet)}")
    write_csv(TOP_FILE, ["need_id", "method", "query", "rank", "doc_id", "cosine"], top)
    write_csv(SOURCES_FILE, ["need_id", "doc_id", *METHODS], sources)
    write_csv(SHEET_FILE, ["need_id", "need", "relevance_rule", "doc_id", "title",
                           "abstract", "relevant", "notes"], sheet)


if __name__ == "__main__":
    main()
