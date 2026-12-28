"""Tests for the optional Semantic mode. Run from the project folder:

    .venv/bin/python -m unittest discover -s tests -v

Tests that need the optional libraries and the saved vectors are skipped if those
are not installed. The others also run in the base environment.
"""

import json
import re
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import semantic_search as semantic  # noqa: E402
from api import create_app  # noqa: E402
from inverted_index import load_frozen_corpus  # noqa: E402
from test_cli import run  # noqa: E402

READY = find_spec("sentence_transformers") and semantic.VECTORS_FILE.exists()
QUERY = "protecting privacy in federated learning"


def words(text):
    return len(text.split())


class WithoutTheModel(unittest.TestCase):
    def test_a_short_paper_is_one_part(self):
        self.assertEqual(semantic.split_paper("A title", "One. Two.", words, 10),
                         ["A title. One. Two."])

    def test_a_long_paper_is_split_between_sentences_without_losing_text(self):
        parts = semantic.split_paper("T", "a b c. d e. f g h i j k l m.", words, 6)
        self.assertEqual(parts, ["T. a b c. d e.", "T. f g h i j", "T. k l m."])

    def test_the_best_part_counts_and_ties_use_the_document_id(self):
        self.assertEqual(semantic.rank([0.2, 0.9, 0.5, 0.5], [1, 1, 3, 2]),
                         [(1, 0.9), (2, 0.5), (3, 0.5)])

    def test_missing_libraries_or_index_give_a_clear_message(self):
        with mock.patch.object(semantic, "VECTORS_FILE", ROOT / "no_such_file.npy"):
            code, _, error = run("--mode", "semantic", QUERY)
            self.assertEqual(code, 1)
            self.assertIn("Build it with", error)
            app = create_app()
            response = app.test_client().get(
                "/api/search", query_string={"mode": "semantic", "q": QUERY})
            self.assertEqual(response.status_code, 503)
        with mock.patch.dict(sys.modules, {"sentence_transformers": None}):
            with self.assertRaisesRegex(semantic.SemanticError, "extra libraries"):
                semantic.load_model()

    def test_other_modes_do_not_load_the_semantic_libraries(self):
        code = ("import sys; sys.path.insert(0, 'src'); import cli; "
                "cli.main(['--mode', 'boolean', 'robot', '--limit', '1']); "
                "cli.main(['--mode', 'phrase', 'deep learning', '--limit', '1']); "
                "bad = {'torch', 'transformers', 'sentence_transformers'} & set(sys.modules); "
                "sys.exit(str(bad) if bad else 0)")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stderr), (0, ""))

    def test_the_fixed_configuration_uses_this_model(self):
        config = json.loads((ROOT / "experiments" / "semantic_config.json").read_text())
        self.assertEqual((config["model_id"], config["revision"], config["k"]),
                         (semantic.MODEL_ID, semantic.REVISION, 10))
        self.assertEqual(sorted(config["queries"]), ["1", "2", "3", "4", "5"])


@unittest.skipUnless(READY, "the optional semantic libraries or index are not installed")
class WithTheModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents, fingerprint = load_frozen_corpus()
        cls.index = semantic.SemanticIndex(fingerprint)

    def test_saved_vectors_cover_every_paper_and_have_length_1(self):
        self.assertEqual(self.index.vectors.shape, (len(self.index.doc_ids), 384))
        self.assertEqual(sorted(set(self.index.doc_ids)),
                         [d["doc_id"] for d in self.documents])
        lengths = (self.index.vectors ** 2).sum(axis=1)
        self.assertLess(abs(lengths - 1).max(), 1e-5)

    def test_parts_fit_the_model_and_keep_every_word(self):
        limit = self.index.model.max_seq_length
        expected = []
        for d in self.documents:
            parts = semantic.split_paper(d["title"], d["abstract"], self.index.count, limit)
            expected += [d["doc_id"]] * len(parts)
            start = parts[0][:len(d["title"])]
            self.assertEqual(start, d["title"])
            head = d["title"] if d["title"][-1] in ".!?" else d["title"] + "."
            text = " ".join(part[len(head) + 1:] for part in parts)
            self.assertEqual(text.split(), d["abstract"].split())
            self.assertLessEqual(max(map(self.index.count, parts)), limit)
        self.assertEqual(expected, self.index.doc_ids)

    def test_ranking_matches_a_plain_cosine_calculation(self):
        from math import sqrt
        query = semantic.encode(self.index.model, [QUERY])[0].tolist()
        best = {}
        for doc_id, row in zip(self.index.doc_ids, self.index.vectors.tolist()):
            cosine = (sum(a * b for a, b in zip(query, row))
                      / (sqrt(sum(a * a for a in query)) * sqrt(sum(b * b for b in row))))
            best[doc_id] = max(cosine, best.get(doc_id, -2))
        ranked, _ = self.index.search(QUERY)
        self.assertEqual(len(ranked), len(self.documents))
        for doc_id, score in ranked:
            self.assertAlmostEqual(score, best[doc_id], places=5)

    def test_cli_and_api_return_the_same_ranked_papers(self):
        app = create_app()
        response = app.test_client().get(
            "/api/search", query_string={"mode": "semantic", "q": QUERY, "limit": 25})
        data = response.get_json()
        code, out, _ = run("--mode", "semantic", QUERY, "--limit", "25")
        printed = re.findall(r"^ *\d+\. (-?\d\.\d{4}) +(\d+)  (.+)$", out, re.M)
        self.assertEqual((response.status_code, code), (200, 0))
        self.assertEqual([(f"{p['score']:.4f}", str(p["doc_id"]), p["title"])
                          for p in data["results"]], printed)
        self.assertEqual([p["doc_id"] for p in data["results"]],
                         [n for n, _ in self.index.search(QUERY)[0][:25]])
        self.assertEqual((data["order"], data["total"]), ("similarity", 1488))

    def test_empty_and_very_long_queries(self):
        self.assertEqual(run("--mode", "semantic", "  ")[0], 2)
        self.assertIn("too long", self.index.search("robot " * 400)[1][0])


if __name__ == "__main__":
    unittest.main()
