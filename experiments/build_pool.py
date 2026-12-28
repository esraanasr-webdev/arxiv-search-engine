"""Stage 9B, step 1: choose the papers to judge for each information need.

Run from the project folder:

    python3 experiments/build_pool.py --counts    show pool sizes only
    python3 experiments/build_pool.py             write the two files

The pool of a need contains every paper found by its Boolean or phrase query,
up to 10 random papers found only by a broader query, and 5 random papers from
the rest of the corpus. judgments.csv is the sheet to fill in. It does not say
how a paper was found: that is kept in pool_sources.csv.

A need whose queries retrieve too many papers is left out until its query has
been changed in needs.json. Running the script again adds the missing needs and
keeps every existing row and label.
"""

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boolean_query import search  # noqa: E402
from inverted_index import load_frozen_corpus, load_index  # noqa: E402
from phrase_query import search_phrase  # noqa: E402
from positional_index import POSITIONAL_INDEX_FILE  # noqa: E402

NEEDS_FILE = ROOT / "experiments" / "needs.json"
JUDGMENTS_FILE = ROOT / "results" / "judgments.csv"
SOURCES_FILE = ROOT / "results" / "pool_sources.csv"
SEED = 7015
BROADER_SAMPLE = 10
RANDOM_SAMPLE = 5
METHODS = ("boolean", "phrase", "broader", "random")
MOST_RETRIEVED = 25  # above this, agree on a narrower query before judging


def load_needs():
    return json.loads(NEEDS_FILE.read_text(encoding="utf-8"))


def build_pool(need, all_ids, boolean_index, positional_index):
    """Return the sets of papers that make up the pool of one need."""
    generator = random.Random(f"{SEED}-{need['need_id']}")
    boolean = set(search(need["boolean"], boolean_index)[0])
    phrase = set(search_phrase(need["phrase"], positional_index))
    retrieved = boolean | phrase
    broader = set(search(need["broader"], boolean_index)[0])
    extra = sorted(broader - retrieved)
    rest = sorted(set(all_ids) - broader - retrieved)
    return {"boolean": boolean, "phrase": phrase, "broader_found": extra,
            "broader": set(generator.sample(extra, min(BROADER_SAMPLE, len(extra)))),
            "random": set(generator.sample(rest, RANDOM_SAMPLE))}


def read_rows(path):
    """Return the rows of an existing CSV file, or an empty list."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def pool_ids(pool):
    return set().union(*(pool[name] for name in METHODS))


def main():
    documents = {d["doc_id"]: d for d in load_frozen_corpus()[0]}
    indexes = load_index(), load_index(POSITIONAL_INDEX_FILE)
    needs = load_needs()
    pools = [build_pool(need, documents, *indexes) for need in needs]

    print("need  boolean  phrase  either  broader sample  random  pool")
    too_large = []
    for need, pool in zip(needs, pools):
        either = len(pool["boolean"] | pool["phrase"])
        print(f"{need['need_id']:>4}{len(pool['boolean']):>9}{len(pool['phrase']):>8}"
              f"{either:>8}{len(pool['broader']):>8} of {len(pool['broader_found']):<4}"
              f"{len(pool['random']):>8}{len(pool_ids(pool)):>6}")
        if either > MOST_RETRIEVED:
            too_large.append(need["need_id"])
    print(f"Papers to judge: {sum(len(pool_ids(p)) for p in pools)}")
    if too_large:
        print(f"More than {MOST_RETRIEVED} retrieved papers for need: {too_large}")
    if "--counts" in sys.argv:
        return
    sheet, sources = read_rows(JUDGMENTS_FILE), read_rows(SOURCES_FILE)
    done = {row["need_id"] for row in sources}
    added = []
    for need, pool in zip(needs, pools):
        need_id = str(need["need_id"])
        if need_id in done or need["need_id"] in too_large:
            continue
        added.append(need_id)
        ids = sorted(pool_ids(pool))
        random.Random(f"{SEED}-order-{need_id}").shuffle(ids)
        for doc_id in ids:
            sheet.append({"need_id": need_id, "need": need["need"],
                          "relevance_rule": need["relevance_rule"], "doc_id": doc_id,
                          "title": documents[doc_id]["title"],
                          "abstract": documents[doc_id]["abstract"],
                          "relevant": "", "notes": ""})
        for doc_id in sorted(ids):
            sources.append({"need_id": need_id, "doc_id": doc_id,
                            **{name: int(doc_id in pool[name]) for name in METHODS}})
    if not added:
        sys.exit("No need was added.")
    for path, rows in ((JUDGMENTS_FILE, sheet), (SOURCES_FILE, sources)):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {path.relative_to(ROOT)}: added needs {', '.join(added)}")


if __name__ == "__main__":
    main()
