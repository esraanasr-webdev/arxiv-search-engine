"""Stage 9A, step 1: draw the 50 two-term AND queries.

Run from the project folder, before measuring anything:

    python3 experiments/select_queries.py

Five queries are fixed in advance. The other 45 are drawn at random with a
fixed seed. The draw looks only at postings-list lengths, never at matches,
comparisons or times. All 50 queries are kept, whatever the results are.
"""

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inverted_index import load_frozen_corpus, load_index, lookup  # noqa: E402
from preprocess import FIELDS, boolean_terms, phrase_tokens  # noqa: E402

QUERIES_FILE = ROOT / "results" / "efficiency_queries.csv"
SEED = 7015
FIXED = [("medical", "image"), ("deep", "learning"), ("robot", "vision"),
         ("medical", "underwater"), ("underwater", "ECG")]
SHORT, MEDIUM, LONG = (10, 30), (100, 299), (300, 1488)  # list lengths
GROUPS = [("long + long", LONG, LONG, 10),
          ("medium + medium", MEDIUM, MEDIUM, 10),
          ("short + short", SHORT, SHORT, 10),
          ("uneven", SHORT, LONG, 15)]


def common_words(documents):
    """Map each stem to its most common word of 3 or more plain letters."""
    counts = defaultdict(Counter)
    for document in documents:
        for field in FIELDS:
            for word in phrase_tokens(document[field]):
                if len(word) >= 3 and word.isascii() and word.isalpha():
                    for stem in boolean_terms(word):
                        counts[stem][word] += 1
    # Equal counts are settled alphabetically, so the result never varies.
    return {stem: min(words, key=lambda w: (-words[w], w))
            for stem, words in counts.items()}


def draw_queries(index, words, seed=SEED):
    """Return the 50 queries as (group, word, word). No drawn term repeats."""
    used = {boolean_terms(word)[0] for pair in FIXED for word in pair}
    generator = random.Random(seed)

    def draw(band, count):
        terms = sorted(term for term, ids in index["postings"].items()
                       if band[0] <= len(ids) <= band[1]
                       and term in words and term not in used)
        chosen = generator.sample(terms, count)
        used.update(chosen)
        return chosen

    queries = [("fixed", *pair) for pair in FIXED]
    for group, first_band, second_band, count in GROUPS:
        pairs = list(zip(draw(first_band, count), draw(second_band, count)))
        for number, (first, second) in enumerate(pairs):
            if first_band != second_band and number % 2:
                first, second = second, first  # the long list comes first in half
            queries.append((group, words[first], words[second]))
    return queries


def main():
    if QUERIES_FILE.exists():
        sys.exit(f"{QUERIES_FILE.relative_to(ROOT)} already exists. "
                 "The queries are fixed before measuring, so it is not replaced.")
    index = load_index()
    documents, _ = load_frozen_corpus()
    with QUERIES_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["query_id", "group", "query", "length_1", "length_2"])
        for number, (group, first, second) in enumerate(
                draw_queries(index, common_words(documents)), start=1):
            lengths = [len(lookup(index, boolean_terms(w)[0])) for w in (first, second)]
            writer.writerow([number, group, f"{first} AND {second}", *lengths])
    print(f"Saved {QUERIES_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
