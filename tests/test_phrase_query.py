"""Tests for Stage 7. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boolean_query import QueryError, search  # noqa: E402
from inverted_index import build_index, load_frozen_corpus  # noqa: E402
from phrase_query import matching_starts, search_phrase  # noqa: E402
from positional_index import build_positional_index  # noqa: E402
from preprocess import document_phrase_tokens, phrase_tokens  # noqa: E402


def doc(doc_id, title="", abstract=""):
    return {"doc_id": doc_id, "title": title, "abstract": abstract}


TOY_INDEX = build_positional_index([
    doc(1, "Deep Learning for Medical Images", "We segment MRI images."),
    doc(2, "Robot Vision", "The robot needs deep vision and learning."),
    doc(3, "A Survey of Medical Robots", "Robots support medical image tasks."),
])
T1_INDEX = build_positional_index([
    doc(1, "Deep Learning for Robots",
        "The robots use deep models, and the models support learning."),
])


def scan(phrase, corpus):
    """Find a phrase without using any index: compare tokens field by field."""
    words = phrase_tokens(phrase)
    found = {}
    for document in corpus:
        for field, tokens in document_phrase_tokens(document).items():
            starts = [i for i in range(len(tokens) - len(words) + 1)
                      if tokens[i:i + len(words)] == words]
            if starts:
                found.setdefault(document["doc_id"], {})[field] = starts
    return found


class Positions(unittest.TestCase):
    def test_every_word_is_measured_from_the_same_start(self):
        self.assertEqual(matching_starts([[0], [1]]), [0])
        self.assertEqual(matching_starts([[3], [6]]), [])
        self.assertEqual(matching_starts([[4, 7], [5], [0, 6], [4, 7]]), [4])
        # Each neighbouring pair exists somewhere, but not from one start.
        self.assertEqual(matching_starts([[0], [1, 5], [6]]), [])


class ToyPhrases(unittest.TestCase):
    def check(self, phrase, expected, index=TOY_INDEX):
        self.assertEqual(search_phrase(phrase, index), expected)

    def test_adjacent_words_match_but_a_gap_does_not(self):
        self.check("deep learning", {1: {"title": [0]}})  # D2 has a gap

    def test_reversed_order(self):
        self.check("learning deep", {})

    def test_longer_phrase_checks_every_word(self):
        self.check("learning for medical", {1: {"title": [1]}})
        self.check("learning for robots", {})

    def test_repeated_words(self):
        self.check("models and the models", {1: {"abstract": [4]}}, T1_INDEX)
        self.check("the models", {1: {"abstract": [6]}}, T1_INDEX)
        repeated = build_positional_index([doc(1, "very very very deep")])
        self.check("very very", {1: {"title": [0, 1]}}, repeated)

    def test_stop_words_matter(self):
        self.check("and the models", {1: {"abstract": [5]}}, T1_INDEX)
        self.check("and models", {}, T1_INDEX)
        self.check("of", {3: {"title": [2]}})

    def test_exact_word_forms(self):
        self.check("medical images", {1: {"title": [3]}})
        self.check("medical image", {3: {"abstract": [2]}})

    def test_phrase_cannot_cross_or_mix_fields(self):
        self.check("robots the", {}, T1_INDEX)
        self.check("deep robots", {}, T1_INDEX)

    def test_match_in_both_fields_returns_one_document(self):
        index = build_positional_index([
            doc(1, "Deep learning", "We use deep learning. Deep learning works."),
            doc(2, "Robots", "Deep learning"),
        ])
        matches = search_phrase("deep learning", index)
        self.assertEqual(list(matches), [1, 2])
        self.assertEqual(matches[1], {"title": [0], "abstract": [2, 4]})
        self.assertEqual(matches[2], {"abstract": [0]})

    def test_phrase_can_cross_a_sentence_end(self):
        """Current behavior: punctuation is removed, so sentences are joined."""
        index = build_positional_index([doc(1, "", "It helps them. We test it.")])
        self.check("them we", {1: {"abstract": [2]}}, index)

    def test_punctuation_case_and_hyphens(self):
        self.check('"Deep Learning!"', {1: {"title": [0]}})
        index = build_positional_index([doc(1, "Side-effects"), doc(2, "Side effects")])
        self.check("side-effects", search_phrase("side effects", index), index)
        self.assertEqual(list(search_phrase("side effects", index)), [1, 2])

    def test_unknown_single_and_empty(self):
        self.check("deep zebra", {})
        self.check("robots", {3: {"title": [4], "abstract": [0]}})
        for phrase in ("", '"..."'):
            with self.assertRaises(QueryError):
                search_phrase(phrase, TOY_INDEX)


class RealCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus, fingerprint = load_frozen_corpus()
        cls.positional = build_positional_index(cls.corpus, fingerprint)
        cls.boolean = build_index(cls.corpus, fingerprint)

    def test_documents_fields_and_positions_match_a_direct_scan(self):
        for phrase in ("side effects", "deep learning", "large language models",
                       "state of the art", "learning deep", "the"):
            with self.subTest(phrase=phrase):
                matches = search_phrase(phrase, self.positional)
                self.assertEqual(matches, scan(phrase, self.corpus))
                self.assertEqual(list(matches), sorted(matches))

    def test_side_effects_is_one_of_eight_boolean_candidates(self):
        matches = search_phrase("side effects", self.positional)
        self.assertEqual(matches, {1: {"abstract": [116]}})
        candidates, _ = search("side-effects", self.boolean)
        self.assertEqual(candidates, [1, 48, 119, 311, 621, 930, 1252, 1313])

    def test_phrase_cannot_cross_title_and_abstract(self):
        self.assertNotIn(1, search_phrase("efficiently solving", self.positional))


if __name__ == "__main__":
    unittest.main()
