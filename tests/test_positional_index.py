"""Tests for Stage 6. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inverted_index import (  # noqa: E402
    load_frozen_corpus,
    load_index,
    save_index,
    serialize,
)
from positional_index import (  # noqa: E402
    build_positional_index,
    lookup_positions,
)
from preprocess import FIELDS, document_phrase_tokens  # noqa: E402

T1 = {
    "doc_id": 1,
    "title": "Deep Learning for Robots",
    "abstract": "The robots use deep models, and the models support learning.",
}


def doc(doc_id, title="", abstract=""):
    return {"doc_id": doc_id, "title": title, "abstract": abstract}


def reconstruct(index):
    """Rebuild {(doc_id, field): [words]} using only the index.

    Fails if two words share a position or if a position is missing.
    """
    slots = {}
    for word, fields in index["postings"].items():
        for field, entries in fields.items():
            for doc_id, positions in entries:
                places = slots.setdefault((doc_id, field), {})
                for position in positions:
                    if position in places:
                        raise AssertionError(f"{doc_id} {field} {position} used twice")
                    places[position] = word
    result = {}
    for key, places in slots.items():
        if sorted(places) != list(range(len(places))):
            raise AssertionError(f"{key} has missing positions")
        result[key] = [places[n] for n in range(len(places))]
    return result


class ToyDocument(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_positional_index([T1])

    def test_complete_hand_built_postings(self):
        self.assertEqual(self.index["postings"], {
            "and": {"abstract": [[1, [5]]]},
            "deep": {"title": [[1, [0]]], "abstract": [[1, [3]]]},
            "for": {"title": [[1, [2]]]},
            "learning": {"title": [[1, [1]]], "abstract": [[1, [9]]]},
            "models": {"abstract": [[1, [4, 7]]]},
            "robots": {"title": [[1, [3]]], "abstract": [[1, [1]]]},
            "support": {"abstract": [[1, [8]]]},
            "the": {"abstract": [[1, [0, 6]]]},
            "use": {"abstract": [[1, [2]]]},
        })
        self.assertEqual(self.index["indexed_tokens"], 14)

    def test_repeated_words_and_stop_words_keep_every_position(self):
        self.assertEqual(lookup_positions(self.index, "models", "abstract"), [[1, [4, 7]]])
        self.assertEqual(lookup_positions(self.index, "the", "abstract"), [[1, [0, 6]]])

    def test_words_are_not_stemmed(self):
        self.assertTrue(lookup_positions(self.index, "robots", "title"))
        self.assertEqual(lookup_positions(self.index, "robot", "title"), [])

    def test_fields_are_separate(self):
        self.assertEqual(lookup_positions(self.index, "robots", "title"), [[1, [3]]])
        self.assertEqual(lookup_positions(self.index, "the", "abstract")[0][1][0], 0)
        self.assertEqual(lookup_positions(self.index, "the", "title"), [])


class EdgeCases(unittest.TestCase):
    def test_empty_title(self):
        index = build_positional_index([doc(1, "...", "Robots move")])
        self.assertEqual(index["postings"], {
            "move": {"abstract": [[1, [1]]]}, "robots": {"abstract": [[1, [0]]]}})

    def test_document_without_words_is_still_counted(self):
        index = build_positional_index([doc(1, "Robots"), doc(2, "...", "!")])
        self.assertEqual(index["doc_ids"], [1, 2])
        self.assertEqual(index["postings"], {"robots": {"title": [[1, [0]]]}})

    def test_unknown_word(self):
        self.assertEqual(
            lookup_positions(build_positional_index([T1]), "zebra", "title"), [])

    def test_documents_out_of_order_or_repeated_are_rejected(self):
        for second in (1, 2):
            with self.assertRaises(ValueError):
                build_positional_index([doc(2, "Robots"), doc(second, "Robots")])


class RealCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus, cls.fingerprint = load_frozen_corpus()
        cls.index = build_positional_index(cls.corpus, cls.fingerprint)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.json"
            cls.size = save_index(cls.index, path)
            cls.bytes = path.read_bytes()
            cls.reloaded = load_index(path)

    def test_save_and_reload_preserves_the_index(self):
        self.assertEqual(self.reloaded, self.index)
        self.assertEqual(self.size, len(self.bytes))
        doc_id, positions = lookup_positions(self.reloaded, "calculator", "title")[0]
        self.assertIs(type(doc_id), int)
        self.assertIs(type(positions[0]), int)

    def test_every_token_list_can_be_rebuilt_from_the_reloaded_index(self):
        expected = {(d["doc_id"], field): tokens for d in self.corpus
                    for field, tokens in document_phrase_tokens(d).items()}
        rebuilt = reconstruct(self.reloaded)
        self.assertEqual(len(rebuilt), len(FIELDS) * 1488)
        self.assertEqual(rebuilt, expected)

    def test_total_matches_stage_2(self):
        positions = sum(len(p) for fields in self.reloaded["postings"].values()
                        for entries in fields.values() for _, p in entries)
        self.assertEqual(positions, 299224)
        self.assertEqual(self.reloaded["indexed_tokens"], 299224)

    def test_document_ids_and_positions_strictly_increase(self):
        for word, fields in self.reloaded["postings"].items():
            for entries in fields.values():
                for values in ([d for d, _ in entries], *(p for _, p in entries)):
                    self.assertTrue(all(a < b for a, b in zip(values, values[1:])), word)

    def test_second_build_gives_identical_bytes(self):
        second = build_positional_index(self.corpus, self.fingerprint)
        self.assertEqual(serialize(second), self.bytes)


if __name__ == "__main__":
    unittest.main()
