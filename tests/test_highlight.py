"""Tests for the highlights and the paper lookup. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from api import create_app  # noqa: E402
from boolean_query import parse  # noqa: E402
from highlight import highlighter, phrase_ranges  # noqa: E402
from inverted_index import load_frozen_corpus, load_index  # noqa: E402
from phrase_query import search_phrase  # noqa: E402
from positional_index import POSITIONAL_INDEX_FILE  # noqa: E402
from preprocess import FIELDS, boolean_terms, surface_words, word_spans  # noqa: E402
from search_service import wanted_terms  # noqa: E402


def marked(parts):
    return [part["text"] for part in parts if part["match"]]


def boolean(query, text):
    return marked(highlighter("boolean", query, wanted_terms(parse(query)))(text))


def phrase(query, text):
    return marked(highlighter("phrase", query)(text))


class Highlights(unittest.TestCase):
    def test_boolean_marks_original_words_with_the_same_stem(self):
        self.assertEqual(boolean("image", "Imaging IMAGES, an image; imagine"),
                         ["Imaging", "IMAGES", "image"])
        self.assertEqual(boolean("robot OR vision", "Robots and Vision"), ["Robots", "Vision"])

    def test_not_terms_and_stop_words_are_not_marked(self):
        self.assertEqual(boolean("medical NOT MRI", "The medical MRI"), ["medical"])
        self.assertEqual(boolean("a1 NOT (b1 NOT c1)", "a1 b1 c1"), ["a1", "c1"])
        self.assertEqual(boolean("side-effects", "side by side, the effect"),
                         ["side", "side", "effect"])

    def test_phrase_marks_the_whole_original_phrase(self):
        self.assertEqual(phrase("side effects", "avoids Side-Effects. Side effect, effects side"),
                         ["Side-Effects"])
        self.assertEqual(phrase("a a", "a a a b"), ["a a a"])
        self.assertEqual(phrase("model's", "The model\u2019s size"), ["model\u2019s"])

    def test_parts_always_rebuild_the_text(self):
        text = "<b>robot</b> & robots"
        for parts in (highlighter("boolean", "", {"robot"})(text),
                      highlighter("phrase", "robot")(text), highlighter("", "")(text)):
            self.assertEqual("".join(part["text"] for part in parts), text)

    def test_words_keep_their_places_in_every_paper(self):
        for document in load_frozen_corpus()[0]:
            for field in FIELDS:
                words = [word for word, _, _ in word_spans(document[field])]
                self.assertEqual(words, surface_words(document[field]))

    def test_phrase_marks_agree_with_the_index_for_every_paper(self):
        documents, _ = load_frozen_corpus()
        index = load_index(POSITIONAL_INDEX_FILE)
        for query in ("deep learning", "side effects", "state of the art"):
            matches = search_phrase(query, index)
            for document in documents:
                for field in FIELDS:
                    text = document[field]
                    starts = [start for _, start, _ in word_spans(text)]
                    expected = matches.get(document["doc_id"], {}).get(field, [])
                    self.assertEqual([start for start, _ in phrase_ranges(text, query.split())],
                                     [starts[p] for p in expected])


class PaperLookup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def get(self, path, **arguments):
        response = self.client.get(path, query_string=arguments)
        return response.status_code, response.get_json()

    def test_paper_with_a_match_only_in_the_abstract(self):
        status, paper = self.get("/api/papers/1", mode="phrase", q="side effects")
        self.assertEqual((status, marked(paper["title_parts"])), (200, []))
        self.assertEqual(marked(paper["abstract_parts"]), ["side-effects"])
        document = load_frozen_corpus()[0][0]
        self.assertEqual((paper["title"], paper["abstract"], paper["arxiv_url"]),
                         (document["title"], document["abstract"],
                          "https://arxiv.org/abs/2501.00684v1"))

    def test_no_query_or_an_invalid_query_gives_plain_text(self):
        for arguments in ({}, {"mode": "boolean", "q": "AND"}, {"mode": "phrase", "q": "..."},
                          {"mode": "semantic", "q": "robot"}, {"mode": "boolean"}):
            status, paper = self.get("/api/papers/1", **arguments)
            self.assertEqual(status, 200)
            self.assertEqual(marked(paper["title_parts"] + paper["abstract_parts"]), [])

    def test_unknown_papers(self):
        for doc_id in ("0", "1489", "-1", "abc", "1.5", "9" * 5000):
            status, data = self.get(f"/api/papers/{doc_id}")
            self.assertEqual(status, 404)
            self.assertIn("There is no paper", data["error"])

    def test_every_boolean_result_has_a_mark_and_its_title_agrees(self):
        _, data = self.get("/api/search", mode="boolean", q="medical AND image", limit=1488)
        for result in data["results"]:
            _, paper = self.get(f"/api/papers/{result['doc_id']}",
                                mode="boolean", q="medical AND image")
            words = marked(paper["title_parts"] + paper["abstract_parts"])
            self.assertEqual({t for w in words for t in boolean_terms(w)}, {"medic", "imag"})
            self.assertEqual(result["title_parts"], paper["title_parts"])


if __name__ == "__main__":
    unittest.main()
