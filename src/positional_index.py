"""Stage 6: record where each word occurs in every title and abstract.

    word -> field -> [[document ID, [positions]], ...]

    "models" -> {"abstract": [[1, [4, 7]]]}

Words come from the Stage 2 phrase tokenizer: stop words are kept and nothing
is stemmed. Positions start at 0 in each field, and the fields stay separate.

Build the index, or show a word's positions in one document, from the project
folder:

    python3 src/positional_index.py
    python3 src/positional_index.py calculator 1
"""

import csv
import sys

from inverted_index import ROOT, load_frozen_corpus, load_index, save_index
from preprocess import FIELDS, document_phrase_tokens, phrase_tokens

POSITIONAL_INDEX_FILE = ROOT / "index" / "positional_index.json"
STATS_FILE = ROOT / "results" / "positional_index_stats.csv"


def add_document(index, doc_id, field_tokens):
    """Add one document's tokens, given as {field: [word, word, ...]}.

    Documents must arrive in increasing doc_id order. Document IDs and
    positions are then always added at the end, so both stay sorted.
    """
    if index["doc_ids"] and doc_id <= index["doc_ids"][-1]:
        raise ValueError(f"doc_id {doc_id} is not larger than the previous one")
    index["doc_ids"].append(doc_id)

    for field, tokens in field_tokens.items():
        for position, word in enumerate(tokens):
            index["indexed_tokens"] += 1
            entries = index["postings"].setdefault(word, {}).setdefault(field, [])
            if not entries or entries[-1][0] != doc_id:
                entries.append([doc_id, []])  # first time in this field
            entries[-1][1].append(position)  # every occurrence is kept


def build_positional_index(documents, corpus_sha256=""):
    """Build the index from documents in increasing doc_id order."""
    index = {
        "corpus_sha256": corpus_sha256,
        "doc_ids": [],
        "indexed_tokens": 0,
        "postings": {},
    }
    for document in documents:
        add_document(index, document["doc_id"], document_phrase_tokens(document))
    index["postings"] = dict(sorted(index["postings"].items()))
    return index


def lookup_positions(index, word, field):
    """Return [[doc_id, [positions]], ...], or [] if the word is not there."""
    return index["postings"].get(word, {}).get(field, [])


# ------------------------------------------------------------ command line


def build_and_report():
    index = build_positional_index(*load_frozen_corpus())
    size = save_index(index, POSITIONAL_INDEX_FILE)
    stats = [
        ("documents", len(index["doc_ids"])),
        ("vocabulary_words", len(index["postings"])),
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
    print(f"Saved {POSITIONAL_INDEX_FILE.relative_to(ROOT)} "
          f"and {STATS_FILE.relative_to(ROOT)}")


def show_word(text, doc_id):
    """Print a word's saved positions beside the numbered source words."""
    words = phrase_tokens(text)
    if len(words) != 1:
        sys.exit("Give one word, such as: calculator")
    index = load_index(POSITIONAL_INDEX_FILE)
    documents, _ = load_frozen_corpus()
    document = next((d for d in documents if d["doc_id"] == doc_id), None)
    if document is None:
        sys.exit(f"There is no document {doc_id}.")
    tokens = document_phrase_tokens(document)
    for field in FIELDS:
        positions = dict(lookup_positions(index, words[0], field)).get(doc_id, [])
        print(f"{field}: {positions}")
        for position in positions:
            start = max(0, position - 3)
            nearby = tokens[field][start:position + 4]
            print("   ", " ".join(f"{word}({n})" for n, word in enumerate(nearby, start)))


def main():
    if len(sys.argv) == 1:
        build_and_report()
    elif len(sys.argv) == 3 and sys.argv[2].isdecimal():
        show_word(sys.argv[1], int(sys.argv[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
