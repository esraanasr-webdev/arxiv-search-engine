"""Tests for Stage 3. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inverted_index import (  # noqa: E402
    CORPUS_FILE,
    add_document,
    build_index,
    load_frozen_corpus,
    load_index,
    lookup,
    save_index,
    serialize,
)
from preprocess import document_boolean_terms  # noqa: E402


def doc(doc_id, title="", abstract=""):
    return {"doc_id": doc_id, "title": title, "abstract": abstract}


def strictly_increasing(values):
    return all(a < b for a, b in zip(values, values[1:]))


class ToyIndex(unittest.TestCase):
    def test_hand_built_example(self):
        index = {"doc_ids": [], "indexed_tokens": 0, "postings": {}}
        add_document(index, 1, ["deep", "medic", "deep"])
        self.assertEqual(index["postings"], {"deep": [1], "medic": [1]})
        self.assertEqual(index["indexed_tokens"], 3)  # "deep" counted twice
        add_document(index, 2, ["deep", "robot"])
        self.assertEqual(index["postings"],
                         {"deep": [1, 2], "medic": [1], "robot": [2]})
        add_document(index, 3, ["medic", "robot"])
        self.assertEqual(index["postings"],
                         {"deep": [1, 2], "medic": [1, 3], "robot": [2, 3]})
        self.assertEqual(index["doc_ids"], [1, 2, 3])
        self.assertEqual(index["indexed_tokens"], 7)
        self.assertEqual(len(serialize(index["postings"])), 42)

    def test_terms_in_either_or_both_fields(self):
        index = build_index([
            doc(1, title="Robots"),
            doc(2, abstract="A robot."),
            doc(3, title="Robot", abstract="The robots"),
        ])
        self.assertEqual(lookup(index, "robot"), [1, 2, 3])
        self.assertEqual(index["indexed_tokens"], 4)

    def test_document_without_terms_is_still_counted(self):
        index = build_index([doc(1, "Robot"), doc(2, "The of and", "...")])
        self.assertEqual(index["doc_ids"], [1, 2])
        self.assertEqual(index["postings"], {"robot": [1]})

    def test_documents_out_of_order_or_repeated_are_rejected(self):
        for second in (1, 2):
            with self.assertRaises(ValueError):
                build_index([doc(2, "Robot"), doc(second, "Robot")])

    def test_unknown_term_returns_empty_list(self):
        self.assertEqual(lookup(build_index([doc(1, "Robot")]), "vision"), [])


class RealIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus, cls.fingerprint = load_frozen_corpus()
        cls.index = build_index(cls.corpus, cls.fingerprint)

    def test_postings_are_strictly_increasing_and_valid(self):
        valid = set(self.index["doc_ids"])
        for term, postings in self.index["postings"].items():
            self.assertTrue(postings, term)
            self.assertTrue(strictly_increasing(postings), term)
            self.assertTrue(valid.issuperset(postings), term)

    def test_every_posting_agrees_with_every_document(self):
        expected = {}
        for document in self.corpus:
            for term in set(document_boolean_terms(document)):
                expected.setdefault(term, set()).add(document["doc_id"])
        actual = {t: set(p) for t, p in self.index["postings"].items()}
        self.assertEqual(actual, expected)

    def test_save_and_reload_preserves_the_index(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.json"
            size = save_index(self.index, path)
            self.assertEqual(size, path.stat().st_size)
            self.assertEqual(load_index(path), self.index)
            self.assertIs(type(load_index(path)["doc_ids"][0]), int)

    def test_second_build_gives_identical_bytes(self):
        second = build_index(self.corpus, self.fingerprint)
        self.assertEqual(serialize(second), serialize(self.index))

    def test_corpus_file_is_unchanged(self):
        current = hashlib.sha256(CORPUS_FILE.read_bytes()).hexdigest()
        self.assertEqual(current, self.index["corpus_sha256"])


if __name__ == "__main__":
    unittest.main()
