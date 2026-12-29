"""Tests for the public website's version of the Semantic model.

They need the libraries in semantic_service/requirements.txt and the files made by
semantic_service/build.py. Without them, these tests are skipped.
"""

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import semantic_search as semantic  # noqa: E402
from api import create_app  # noqa: E402
from inverted_index import load_frozen_corpus  # noqa: E402
from onnx_model import OnnxModel, check_file  # noqa: E402

MODEL = ROOT / "semantic_service" / "model"
READY = (find_spec("onnxruntime") and (MODEL / "model.onnx").exists()
         and semantic.VECTORS_FILE.exists())


class ModelFiles(unittest.TestCase):
    def test_a_different_model_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "not the expected model file"):
                check_file(path, "tokenizer.json")


@unittest.skipUnless(READY, "the files of the Semantic service are not installed")
class PublicModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = OnnxModel(MODEL)
        cls.client = create_app(lambda: cls.model).test_client()

    def search(self, query):
        return self.client.get("/api/search", query_string={
            "mode": "semantic", "q": query, "limit": 5})

    def test_it_gives_the_saved_vectors_of_the_papers(self):
        import numpy
        documents, _ = load_frozen_corpus()
        saved = numpy.load(semantic.VECTORS_FILE)
        rows = json.loads(semantic.DETAILS_FILE.read_text())["doc_ids"]
        count = semantic.piece_counter(self.model)
        for document in documents[::150]:
            parts = semantic.split_paper(document["title"], document["abstract"], count, 256)
            first = rows.index(document["doc_id"])
            difference = self.model.encode(parts) - saved[first:first + len(parts)]
            self.assertLess(abs(difference).max(), 1e-5)

    def test_it_ranks_like_the_local_version(self):
        expected = {
            "AI methods for detecting diseases from images":
                [(367, 0.4900), (742, 0.4718), (1450, 0.4685), (488, 0.4679), (11, 0.4528)],
            "helping underwater robots see clearly":
                [(1315, 0.4955), (1091, 0.4691), (218, 0.4486), (1257, 0.4440), (590, 0.4337)],
        }
        for query, papers in expected.items():
            results = self.search(query).get_json()["results"]
            self.assertEqual([r["doc_id"] for r in results], [p[0] for p in papers])
            for result, (_, score) in zip(results, papers):
                self.assertAlmostEqual(result["score"], score, delta=0.0002)

    def test_empty_and_long_queries(self):
        self.assertEqual(self.search("  ").status_code, 400)
        self.assertIn("too long", self.search("robot " * 400).get_json()["notes"][0])


if __name__ == "__main__":
    unittest.main()
