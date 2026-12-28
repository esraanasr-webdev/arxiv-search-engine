"""Tests for Stage 9B scoring. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import score  # noqa: E402


class Formulas(unittest.TestCase):
    def test_toy_example_from_the_readme(self):
        hits, precision, recall, f1 = score.score({2, 3}, {2})
        self.assertEqual((hits, precision, recall), (1, 0.5, 1.0))
        self.assertAlmostEqual(f1, 2 / 3)

    def test_f1_equals_the_precision_recall_form(self):
        _, p, r, f1 = score.score({1, 2, 3, 4}, {3, 4, 5})
        self.assertAlmostEqual(f1, 2 * p * r / (p + r))

    def test_zero_denominators(self):
        self.assertEqual(score.score(set(), {1}), (0, None, 0.0, 0.0))
        self.assertEqual(score.score({1}, set()), (0, 0.0, None, 0.0))
        self.assertEqual(score.score(set(), set()), (0, None, None, None))
        self.assertEqual(score.score({1}, {2}), (0, 0.0, 0.0, 0.0))
        self.assertEqual(score.show(None), "n/a")

    def test_mean_leaves_out_undefined_values(self):
        self.assertEqual(score.mean([1.0, None, 0.5]), (0.75, 2))
        self.assertEqual(score.mean([None]), (None, 0))


class Validation(unittest.TestCase):
    def setUp(self):
        self.documents = {i: {"title": f"T{i}", "abstract": f"A{i}"} for i in (1, 2)}
        self.needs = [{"need_id": 1, "relevance_rule": "rule"}]
        self.pools = {1: {"boolean": {1}, "phrase": set(), "broader": {2}, "random": set()}}
        self.sheet = [{"need_id": "1", "doc_id": str(i), "title": f"T{i}",
                       "abstract": f"A{i}", "relevance_rule": "rule", "relevant": "1"}
                      for i in (1, 2)]
        self.sources = [{"need_id": "1", "doc_id": "1", "boolean": "1", "phrase": "0",
                         "broader": "0", "random": "0"},
                        {"need_id": "1", "doc_id": "2", "boolean": "0", "phrase": "0",
                         "broader": "1", "random": "0"}]

    def problems(self):
        return score.find_problems(self.sheet, self.sources, self.pools,
                                   self.needs, self.documents)

    def test_a_complete_sheet_passes(self):
        self.assertEqual(self.problems(), [])

    def test_blank_uncertain_and_invalid_labels_are_reported(self):
        for label in ("", "?", "2", "yes"):
            self.sheet[1]["relevant"] = label
            self.assertEqual(len(self.problems()), 1, label)
            self.assertIn("('1', '2')", self.problems()[0])

    def test_missing_repeated_and_unexpected_papers_are_reported(self):
        original = copy.deepcopy(self.sheet)
        self.sheet = original[:1]
        self.assertIn("missing", self.problems()[0])
        self.sheet = original + original[:1]
        self.assertIn("2 times", self.problems()[0])
        self.sheet = original + [{**original[0], "doc_id": "9"}]
        self.assertIn("not expected", self.problems()[0])

    def test_a_replaced_rule_or_wrong_source_is_reported(self):
        self.sheet[0]["relevance_rule"] = "0"
        self.assertIn("changed text", self.problems()[0])
        self.sheet[0]["relevance_rule"] = "rule"
        self.sources[0]["phrase"] = "1"
        self.assertIn("does not match", self.problems()[0])


if __name__ == "__main__":
    unittest.main()
