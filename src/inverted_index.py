"""Stage 3: build, save, load and look up the inverted index.

The index maps each Boolean term to a sorted list of document IDs:

    "medic" -> [1, 3]

Build it from the project folder with:

    python3 src/inverted_index.py
"""

import csv
import hashlib
import json
from pathlib import Path

from preprocess import document_boolean_terms

ROOT = Path(__file__).resolve().parent.parent
CORPUS_FILE = ROOT / "data" / "corpus.jsonl"
METADATA_FILE = ROOT / "data" / "corpus_metadata.json"
INDEX_FILE = ROOT / "index" / "inverted_index.json"
STATS_FILE = ROOT / "results" / "index_stats.csv"


def add_document(index, doc_id, terms):
    """Add one document's terms to the index.

    Documents must arrive in increasing doc_id order. New IDs then always go
    at the end of a postings list, so every list stays sorted.
    """
    if index["doc_ids"] and doc_id <= index["doc_ids"][-1]:
        raise ValueError(f"doc_id {doc_id} is not larger than the previous one")
    index["doc_ids"].append(doc_id)

    for term in terms:
        index["indexed_tokens"] += 1  # every occurrence counts as a token
        postings = index["postings"].setdefault(term, [])
        if not postings or postings[-1] != doc_id:
            postings.append(doc_id)  # but each document is listed only once


def build_index(documents, corpus_sha256=""):
    """Build the index from documents in increasing doc_id order.

    doc_ids lists every document, including any without terms, because NOT
    queries need the complete set.
    """
    index = {
        "corpus_sha256": corpus_sha256,
        "doc_ids": [],
        "indexed_tokens": 0,
        "postings": {},
    }
    for document in documents:
        add_document(index, document["doc_id"], document_boolean_terms(document))
    index["postings"] = dict(sorted(index["postings"].items()))
    return index


def lookup(index, term):
    """Return the postings list of a normalized term, or [] if it is unknown."""
    return index["postings"].get(term, [])


def serialize(index):
    """Return the index as compact UTF-8 JSON bytes."""
    return json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def save_index(index, path=INDEX_FILE):
    """Save the index and return its size in bytes."""
    data = serialize(index)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data)


def load_index(path=INDEX_FILE):
    """Load an index saved by save_index()."""
    return json.loads(path.read_bytes())


def load_frozen_corpus():
    """Return (documents, fingerprint), after checking the corpus is unchanged."""
    data = CORPUS_FILE.read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    expected = json.loads(METADATA_FILE.read_bytes())["corpus_sha256"]
    if fingerprint != expected:
        raise ValueError("data/corpus.jsonl does not match its saved fingerprint")
    documents = [json.loads(line) for line in data.decode("utf-8").split("\n") if line]
    return documents, fingerprint


def main():
    index = build_index(*load_frozen_corpus())
    size = save_index(index)
    stats = [
        ("documents", len(index["doc_ids"])),
        ("vocabulary_terms", len(index["postings"])),
        ("indexed_tokens", index["indexed_tokens"]),
        ("index_size_bytes", size),
    ]
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with STATS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["statistic", "value"])
        writer.writerows(stats)
    for name, value in stats:
        print(f"{name:17} {value:>10,}")
    print(f"Saved {INDEX_FILE.relative_to(ROOT)} and {STATS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
