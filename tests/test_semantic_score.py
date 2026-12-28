"""Tests for the bonus comparison. Run from the project folder:

    .venv/bin/python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import build_pool  # noqa: E402
import semantic_pool  # noqa: E402
import semantic_score as bonus  # noqa: E402


class Formulas(unittest.TestCase):
    def test_precision_divides_by_10_even_with_fewer_papers(self):
        self.assertEqual(bonus.score_at_k([1, 2], {1, 2, 3}, 10), (2, 0.2, 2 / 3, 4 / 13))

    def test_only_the_first_10_papers_count(self):
        self.assertEqual(bonus.score_at_k(list(range(1, 21)), {10, 11}, 10)[0], 1)

    def test_f1_equals_the_usual_form(self):
        _, p, r, f1 = bonus.score_at_k([1, 2, 3], {2, 3, 4, 5}, 10)
        self.assertAlmostEqual(f1, 2 * p * r / (p + r))

    def test_no_relevant_paper_in_the_pool(self):
        self.assertEqual(bonus.score_at_k([1], set(), 10), (0, 0.0, None, 0.0))


class Validation(unittest.TestCase):
    def test_blank_repeated_and_missing_labels_are_reported(self):
        documents = {n: {"title": "T", "abstract": "A"} for n in (1, 2, 3)}
        needs = [{"need_id": 1, "relevance_rule": "rule"}]

        def row(doc_id, label):
            return {"need_id": "1", "doc_id": str(doc_id), "relevant": label,
                    "title": "T", "abstract": "A", "relevance_rule": "rule"}

        def problems(old, new, top):
            return bonus.find_problems(old, new, new, top, needs, documents)

        self.assertEqual(problems([row(1, "0")], [row(2, "1")], [row(1, ""), row(2, "")]), [])
        self.assertIn("has label ''", problems([], [row(2, "")], [])[0])
        self.assertIn("judged 2 times", problems([row(1, "0")], [row(1, "1")], [])[0])
        self.assertIn("no label row", problems([], [], [row(3, "")])[0])


@unittest.skipUnless(semantic_pool.SHEET_FILE.exists(), "the bonus sheet has not been made")
class SavedFiles(unittest.TestCase):
    def test_new_rows_are_unjudged_and_complete(self):
        read = build_pool.read_rows
        old = {bonus.key(r) for r in read(build_pool.JUDGMENTS_FILE)}
        new = [bonus.key(r) for r in read(semantic_pool.SHEET_FILE)]
        top = {bonus.key(r) for r in read(semantic_pool.TOP_FILE)}
        self.assertEqual(len(new), len(set(new)))
        self.assertEqual(set(new), top - old)
        self.assertEqual(sorted(new), sorted(map(bonus.key, read(semantic_pool.SOURCES_FILE))))
        self.assertEqual(list(read(semantic_pool.SHEET_FILE)[0]), [
            "need_id", "need", "relevance_rule", "doc_id", "title", "abstract",
            "relevant", "notes"])


if __name__ == "__main__":
    unittest.main()
