"""Tests for Stage 5. Run from the project folder:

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

from boolean_query import intersect, search  # noqa: E402
from inverted_index import (  # noqa: E402
    build_index,
    load_frozen_corpus,
    serialize,
)
from skip_pointers import (  # noqa: E402
    TOY_A,
    TOY_B,
    SkipPostings,
    add_skip_links,
    intersect_with_skips,
    save_toy_trace,
    summarize,
)


def run_with_skips(a, b):
    trace = []
    result, total = intersect_with_skips(SkipPostings(a), SkipPostings(b), trace)
    counts = summarize(trace)
    assert counts["total"] == total
    return result, counts


class Links(unittest.TestCase):
    def test_interval_and_links(self):
        self.assertEqual(SkipPostings(TOY_A).links, {0: 4, 4: 8, 8: 12})
        self.assertEqual(SkipPostings(range(4)).links, {0: 2})
        # length: (interval, number of links)
        cases = {15: (3, 4), 16: (4, 3), 17: (4, 4), 145: (12, 12), 567: (23, 24)}
        for length, (interval, count) in cases.items():
            links = SkipPostings(range(length)).links
            self.assertEqual(len(links), count, length)
            self.assertEqual({t - p for p, t in links.items()}, {interval})
            self.assertLess(max(links.values()), length)

    def test_short_lists_have_no_links(self):
        for length in range(4):
            self.assertEqual(SkipPostings(range(length)).links, {})


class HandExamples(unittest.TestCase):
    def test_jumps_that_land_on_matches(self):
        self.assertEqual(intersect(TOY_A, TOY_B), ([10, 14, 26], 13))
        result, counts = run_with_skips(TOY_A, TOY_B)
        self.assertEqual(result, [10, 14, 26])
        self.assertEqual(counts, {"ordinary": 7, "jumps": 2, "failed": 0, "total": 9})

    def test_landing_on_the_other_id_stops_the_chain(self):
        trace = []
        intersect_with_skips(SkipPostings(TOY_A), TOY_B, trace)
        self.assertEqual(trace[:3], [
            ("ordinary", 2, 10, "P1 is smaller"),
            ("skip check", 10, 10, "P1 jumps"),
            ("ordinary", 10, 10, "output and advance both"),
        ])

    def test_interleaved_lists_add_overhead(self):
        a, b = [1, 3, 5, 7], [2, 4, 6, 8]
        self.assertEqual(intersect(a, b), ([], 7))
        result, counts = run_with_skips(a, b)
        self.assertEqual(result, [])
        self.assertEqual(counts, {"ordinary": 7, "jumps": 0, "failed": 2, "total": 9})

    def test_several_jumps_in_a_row(self):
        result, counts = run_with_skips(TOY_A, [32])
        self.assertEqual(result, [32])
        self.assertEqual(counts, {"ordinary": 5, "jumps": 3, "failed": 0, "total": 8})

    def test_links_work_in_either_list(self):
        self.assertEqual(run_with_skips(TOY_B, TOY_A), run_with_skips(TOY_A, TOY_B))

    def test_saved_trace_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.csv"
            save_toy_trace(path)
            with path.open(encoding="utf-8", newline="") as file:
                methods = [row["method"] for row in csv.DictReader(file)]
        self.assertEqual((methods.count("standard"), methods.count("skip")), (13, 9))


class SameAnswers(unittest.TestCase):
    def test_random_lists(self):
        rng = random.Random(11)
        for _ in range(3000):
            size = rng.choice([10, 60, 400])
            a = sorted(rng.sample(range(size), rng.randint(0, size)))
            b = sorted(rng.sample(range(size), rng.randint(0, min(size, 30))))
            expected, standard = intersect(a, b)
            for first, second in ((a, b), (b, a)):
                result, counts = run_with_skips(first, second)
                self.assertEqual(result, expected)
                self.assertLessEqual(counts["ordinary"], standard)

    def test_lists_without_links_behave_like_standard_and(self):
        self.assertEqual(intersect_with_skips(TOY_A, TOY_B), intersect(TOY_A, TOY_B))


class RealCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_index(*load_frozen_corpus())
        cls.before = serialize(cls.index)
        cls.skip_index = add_skip_links(cls.index)

    def test_medical_and_image(self):
        standard, comparisons = search("medical AND image", self.index)
        self.assertEqual((len(standard), comparisons), (127, 584))
        with_skips, _ = search("medical AND image", self.skip_index,
                               intersect_with_skips)
        self.assertEqual(with_skips, standard)

    def test_all_query_types_give_the_same_ids(self):
        for query in (
            "robot", "robot OR vision", "medical NOT MRI", "side-effects",
            "deep AND learning NOT survey", "medical AND underwater",
            "underwater AND ECG", "zebra AND robot",
            "vision AND navigation NOT underwater",
            "(robot OR vision) AND navigation NOT underwater",
            "deep AND learning AND image AND medical",
        ):
            with self.subTest(query=query):
                standard, _ = search(query, self.index)
                with_skips, _ = search(query, self.skip_index, intersect_with_skips)
                self.assertEqual(with_skips, standard)
                self.assertEqual(standard, sorted(set(standard)))

    def test_original_index_is_unchanged(self):
        self.assertEqual(serialize(self.index), self.before)
        self.assertIs(type(self.index["postings"]["robot"]), list)


if __name__ == "__main__":
    unittest.main()
