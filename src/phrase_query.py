"""Stage 7: exact phrase queries.

A phrase matches when its words are at consecutive positions, in the same
order, inside one field. If the first word is at position p, the next words
must be at p + 1, p + 2 and so on.

Phrases use the Stage 2 phrase tokenizer: stop words count, words are not
stemmed, and punctuation is ignored. Because of the last rule, a phrase can
match across the end of a sentence, but never across title and abstract.

Search, or save the check of the side-effects candidates, from the project
folder:

    python3 src/phrase_query.py "side effects"
    python3 src/phrase_query.py --save-check
"""

import csv
import sys

from boolean_query import QueryError, intersect, search
from inverted_index import ROOT, load_frozen_corpus, load_index
from positional_index import POSITIONAL_INDEX_FILE, lookup_positions
from preprocess import FIELDS, boolean_terms, document_phrase_tokens, phrase_tokens

CHECK_FILE = ROOT / "results" / "phrase_check.csv"


def matching_starts(word_positions):
    """Return each position p where word k of the phrase is at p + k.

    word_positions holds one list of positions for each word of the phrase.
    """
    first, *others = word_positions
    others = [set(positions) for positions in others]
    return [p for p in first
            if all(p + k in positions for k, positions in enumerate(others, start=1))]


def search_field(words, field, index):
    """Return {doc_id: [start positions]} for one field."""
    postings = [dict(lookup_positions(index, word, field)) for word in words]

    # Candidates contain every word in this field.
    candidates = list(postings[0])
    for word_postings in postings[1:]:
        candidates, _ = intersect(candidates, list(word_postings))

    matches = {}
    for doc_id in candidates:
        starts = matching_starts([p[doc_id] for p in postings])
        if starts:
            matches[doc_id] = starts
    return matches


def search_phrase(phrase, index):
    """Return {doc_id: {field: [start positions]}} in increasing doc_id order."""
    words = phrase_tokens(phrase)
    if not words:
        raise QueryError("The phrase has no words to search for.")
    matches = {}
    for field in FIELDS:
        for doc_id, starts in search_field(words, field, index).items():
            matches.setdefault(doc_id, {})[field] = starts
    return dict(sorted(matches.items()))


# ------------------------------------------------------------ command line


def format_positions(fields):
    """Turn {"abstract": [116]} into "abstract 116"."""
    return "; ".join(f"{field} {' '.join(map(str, positions))}"
                     for field, positions in fields.items())


def words_with_term(tokens, term):
    """List the words that stem to a term, such as "abstract side(116)"."""
    found = []
    for field in FIELDS:
        words = [f"{word}({n})" for n, word in enumerate(tokens[field])
                 if boolean_terms(word) == [term]]
        if words:
            found.append(f"{field} {' '.join(words)}")
    return "; ".join(found)


def save_side_effects_check(path=CHECK_FILE):
    """Compare the Boolean side-effects results with the phrase "side effects"."""
    corpus, _ = load_frozen_corpus()
    documents = {d["doc_id"]: d for d in corpus}
    candidates, _ = search("side-effects", load_index())
    matches = search_phrase("side effects", load_index(POSITIONAL_INDEX_FILE))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["doc_id", "arxiv_version_id", "phrase_match", "phrase_start",
                         "side_words", "effect_words"])
        for doc_id in candidates:
            document = documents[doc_id]
            tokens = document_phrase_tokens(document)
            writer.writerow([
                doc_id,
                document["arxiv_version_id"],
                "yes" if doc_id in matches else "no",
                format_positions(matches.get(doc_id, {})),
                words_with_term(tokens, "side"),
                words_with_term(tokens, "effect"),
            ])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--save-check":
        save_side_effects_check()
        print(f"Saved {CHECK_FILE.relative_to(ROOT)}")
        return
    try:
        matches = search_phrase(sys.argv[1], load_index(POSITIONAL_INDEX_FILE))
    except QueryError as error:
        sys.exit(f"Query error: {error}")
    print(f"Results: {len(matches)}")
    for doc_id, fields in matches.items():
        print(f"{doc_id}: {format_positions(fields)}")


if __name__ == "__main__":
    main()
