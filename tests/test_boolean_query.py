"""Tests for Stage 4. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import csv
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boolean_query import (  # noqa: E402
    QueryError,
    difference,
    intersect,
    parse,
    save_toy_trace,
    search,
    union,
)
from inverted_index import build_index, load_frozen_corpus  # noqa: E402
from preprocess import document_boolean_terms  # noqa: E402

TOY_INDEX = {"postings": {
    "deep": [1, 2], "learn": [1, 2], "medic": [1, 3], "imag": [1, 3],
    "robot": [2, 3], "vision": [2], "survey": [3], "mri": [1],
}}


def ids(query, index=TOY_INDEX):
    return search(query, index)[0]


class SortedLists(unittest.TestCase):
    def test_hand_trace_of_medical_and_robot(self):
        steps = []
        self.assertEqual(intersect([1, 3], [2, 3], steps), ([3], 3))
        self.assertEqual(steps, [
            (1, 2, "advance P1"),
            (3, 2, "advance P2"),
            (3, 3, "output and advance both"),
        ])

    def test_and_special_cases(self):
        self.assertEqual(intersect([1, 2], [3, 4]), ([], 2))
        self.assertEqual(intersect([1, 2, 3], [1, 2, 3]), ([1, 2, 3], 3))
        self.assertEqual(intersect([], [1, 2]), ([], 0))
        self.assertEqual(intersect([1, 2, 3, 4], [2, 4]), ([2, 4], 4))

    def test_or_and_not(self):
        self.assertEqual(union([1, 3], [2, 3]), [1, 2, 3])
        self.assertEqual(difference([1, 3], [2, 3]), [1])
        self.assertEqual(union([], [1]), [1])
        self.assertEqual(difference([1, 2], []), [1, 2])

    def test_random_lists_agree_with_python_sets(self):
        rng = random.Random(7)
        for _ in range(2000):
            a = sorted(rng.sample(range(60), rng.randint(0, 40)))
            b = sorted(rng.sample(range(60), rng.randint(0, 40)))
            result, comparisons = intersect(a, b)
            self.assertEqual(result, sorted(set(a) & set(b)))
            self.assertLessEqual(comparisons, max(0, len(a) + len(b) - 1))
            self.assertEqual(union(a, b), sorted(set(a) | set(b)))
            self.assertEqual(difference(a, b), sorted(set(a) - set(b)))

    def test_saved_trace_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.csv"
            save_toy_trace(path)
            with path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file))
        self.assertEqual(rows[1:], [
            ["1", "1", "2", "advance P1", ""],
            ["2", "3", "2", "advance P2", ""],
            ["3", "3", "3", "output and advance both", "3"],
        ])


class Precedence(unittest.TestCase):
    def test_simple_queries(self):
        self.assertEqual(search("medical AND robot", TOY_INDEX), ([3], 3))
        self.assertEqual(ids("robots"), [2, 3])
        self.assertEqual(ids("medical OR robot"), [1, 2, 3])
        self.assertEqual(ids("medical NOT robot"), [1])
        self.assertEqual(ids("medical AND image"), [1, 3])
        self.assertEqual(ids("medical NOT MRI"), [3])
        self.assertEqual(ids("deep AND learning NOT survey"), [1, 2])
        self.assertEqual(ids("MRI AND vision"), [])

    def test_and_before_or_unless_parentheses(self):
        self.assertEqual(ids("robot OR medical AND deep NOT survey"), [1, 2, 3])
        self.assertEqual(ids("(robot OR medical) AND deep NOT survey"), [1, 2])
        self.assertEqual(ids("vision OR medical NOT MRI"), [2, 3])

    def test_and_and_not_are_equal_and_left_to_right(self):
        self.assertEqual(ids("medical NOT robot AND deep"), [1])
        self.assertEqual(ids("medical NOT (robot AND deep)"), [1, 3])

    def test_nested_parentheses_and_tree(self):
        self.assertEqual(ids("((robot OR (medical)) NOT (deep OR survey))"), [])
        self.assertEqual(
            parse("vision OR medical NOT MRI"),
            ("OR", ("TERM", "vision"),
             ("NOT", ("TERM", "medic"), ("TERM", "mri"))))


class Operands(unittest.TestCase):
    INDEX = {"postings": {"side": [1, 2, 4], "effect": [2, 3, 4], "robot": [1, 2, 3]}}

    def test_hyphenated_operand_is_a_group(self):
        self.assertEqual(ids("side-effects", self.INDEX), [2, 4])
        self.assertEqual(ids("robot NOT side-effects", self.INDEX), [1, 3])
        self.assertEqual(ids("robot NOT side AND effect", self.INDEX), [3])

    def test_repeats_and_stop_words_inside_a_group(self):
        self.assertEqual(parse("end-to-end"), ("TERM", "end"))

    def test_unknown_terms_are_valid(self):
        self.assertEqual(ids("zebra AND robot"), [])
        self.assertEqual(ids("zebra OR robot"), [2, 3])
        self.assertEqual(ids("robot NOT zebra"), [2, 3])
        self.assertEqual(ids("zebra"), [])

    def test_search_does_not_change_the_index(self):
        ids("robot").append(99)
        self.assertEqual(TOY_INDEX["postings"]["robot"], [2, 3])


class Errors(unittest.TestCase):
    def test_messages(self):
        cases = {
            "the AND robot": '"the" has no searchable terms',
            "robot OR of-the": '"of-the" has no searchable terms',
            "deep learning": 'Missing operator before "learning"',
            "deep and learning": 'must be uppercase: "AND"',
            "deep (robot)": 'Missing operator before "("',
            "NOT robot": "NOT needs a term before it",
            "medical AND NOT MRI": "NOT needs a term before it",
            "OR robot": "OR needs a term before it",
            "deep AND": "AND needs a term after it",
            "deep OR": "OR needs a term after it",
            "(deep AND robot": 'A "(" is not closed',
            "deep AND robot)": 'without a matching "("',
            "()": "A term is missing",
            "  ": "The query is empty",
        }
        for query, message in cases.items():
            with self.subTest(query=query):
                with self.assertRaises(QueryError) as caught:
                    parse(query)
                self.assertIn(message, str(caught.exception))


class RealCorpus(unittest.TestCase):
    """Compare query results with a direct scan of every paper."""

    @classmethod
    def setUpClass(cls):
        corpus, fingerprint = load_frozen_corpus()
        cls.index = build_index(corpus, fingerprint)
        cls.papers = [(p["doc_id"], set(document_boolean_terms(p))) for p in corpus]

    def check(self, query, condition):
        expected = [n for n, terms in self.papers if condition(terms)]
        self.assertEqual(ids(query, self.index), expected)
        self.assertTrue(expected, "the check should not be trivial")

    def test_required_query_types(self):
        self.check("robot", lambda t: "robot" in t)
        self.check("medical AND image", lambda t: "medic" in t and "imag" in t)
        self.check("robot OR vision", lambda t: "robot" in t or "vision" in t)
        self.check("medical NOT MRI", lambda t: "medic" in t and "mri" not in t)
        self.check("deep AND learning NOT survey",
                   lambda t: "deep" in t and "learn" in t and "survey" not in t)

    def test_parentheses_and_hyphens(self):
        self.check("(robot OR vision) AND navigation NOT underwater",
                   lambda t: ("robot" in t or "vision" in t)
                   and "navig" in t and "underwat" not in t)
        self.check("side-effects", lambda t: "side" in t and "effect" in t)

    def test_no_result(self):
        self.assertEqual(ids("underwater AND ECG", self.index), [])


if __name__ == "__main__":
    unittest.main()
