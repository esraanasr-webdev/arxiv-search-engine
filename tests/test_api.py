"""Tests for the Stage 8 web API. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import search_service  # noqa: E402
from api import create_app  # noqa: E402
from boolean_query import search  # noqa: E402
from inverted_index import load_frozen_corpus, load_index  # noqa: E402
from phrase_query import search_phrase  # noqa: E402
from positional_index import POSITIONAL_INDEX_FILE  # noqa: E402
from preprocess import boolean_terms  # noqa: E402
from test_cli import DEMO_CASES, read_output, run  # noqa: E402


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def get(self, **arguments):
        response = self.client.get("/api/search", query_string=arguments)
        return response.status_code, response.get_json()

    def test_demo_cases_match_the_search_functions_and_the_cli(self):
        titles = {d["doc_id"]: d["title"] for d in load_frozen_corpus()[0]}
        boolean, positional = load_index(), load_index(POSITIONAL_INDEX_FILE)
        for mode, query, expected_total in DEMO_CASES:
            with self.subTest(query=query):
                if mode == "boolean":
                    ids = search(query, boolean)[0]
                else:
                    ids = list(search_phrase(query, positional))
                status, data = self.get(mode=mode, q=query, limit=1488)
                papers = [(p["doc_id"], p["title"]) for p in data["results"]]
                self.assertEqual((status, data["total"]), (200, expected_total))
                self.assertEqual(papers, [(n, titles[n]) for n in ids])
                _, printed, _ = run("--mode", mode, query, "--limit", "1488")
                self.assertEqual(read_output(printed), (data["total"], papers))

    def test_limit_does_not_change_the_total(self):
        _, everything = self.get(mode="boolean", q="robot", limit=1488)
        for limit in (1, 3, 277):
            _, data = self.get(mode="boolean", q="robot", limit=limit)
            self.assertEqual((data["total"], data["shown"]), (277, limit))
            self.assertEqual(data["results"], everything["results"][:limit])
        self.assertEqual(self.get(mode="boolean", q="robot")[1]["shown"], 10)

    def test_phrase_snippet_uses_the_match_position(self):
        _, data = self.get(mode="phrase", q="side effects")
        self.assertEqual(data["results"][0]["snippet"], {
            "field": "abstract", "position": 116,
            "before": "... computationally efficient interpretable and avoids",
            "match": "side effects", "after": "on tasks that do not ..."})
        _, data = self.get(mode="boolean", q="medical NOT MRI", limit=1488)
        for paper in data["results"]:
            self.assertEqual(boolean_terms(paper["snippet"]["match"]), ["medic"])

    def test_zero_results_is_a_success(self):
        status, data = self.get(mode="boolean", q="rareTerm AND unrelatedTerm")
        self.assertEqual((status, data["total"], data["results"]), (200, 0, []))
        self.assertEqual(data["notes"], ["Not in the index: rareterm, unrelatedterm"])

    def test_invalid_requests(self):
        cases = [
            ({"mode": "boolean", "q": "the AND robot"}, '"the" has no searchable terms'),
            ({"mode": "boolean", "q": ""}, "The query is empty"),
            ({"mode": "phrase", "q": "..."}, "no words to search for"),
            ({"mode": "boolean", "q": "(" * 3000 + "robot" + ")" * 3000}, "too many nested"),
            ({"mode": "ranked", "q": "robot"}, "The mode must be"),
            ({"q": "robot"}, "The mode must be"),
            ({"mode": "boolean", "q": "robot", "limit": "0"}, "The limit must be"),
            ({"mode": "boolean", "q": "robot", "limit": "ten"}, "The limit must be"),
        ]
        for arguments, message in cases:
            with self.subTest(message=message):
                status, data = self.get(**arguments)
                self.assertEqual(status, 400)
                self.assertIn(message, data["error"])

    def test_missing_index(self):
        missing = {"boolean": (ROOT / "no_such_file.json", "python3 src/inverted_index.py")}
        app = create_app()
        with mock.patch.dict(search_service.INDEXES, missing):
            response = app.test_client().get("/api/search?mode=boolean&q=robot")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Build it with", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
