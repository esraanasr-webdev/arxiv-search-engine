"""Tests for Stage 9. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import build_pool  # noqa: E402
import run_efficiency as efficiency  # noqa: E402
import select_queries  # noqa: E402
from boolean_query import intersect  # noqa: E402
from inverted_index import load_frozen_corpus, load_index, lookup  # noqa: E402
from preprocess import boolean_terms  # noqa: E402
from skip_pointers import SkipPostings, intersect_with_skips  # noqa: E402


class Recorder(SkipPostings):
    """A postings list that remembers which positions are read."""

    def __init__(self, ids):
        super().__init__(ids)
        self.reads = []

    def __getitem__(self, position):
        if not self.reads or self.reads[-1] != position:
            self.reads.append(position)
        return super().__getitem__(position)


class TimingVersions(unittest.TestCase):
    def test_same_ids_and_same_path_as_the_original_functions(self):
        generator = random.Random(1)
        for _ in range(2000):
            lists = [sorted(generator.sample(range(300), generator.randint(0, 200)))
                     for _ in range(2)]
            a, b = Recorder(lists[0]), Recorder(lists[1])
            c, d = Recorder(lists[0]), Recorder(lists[1])
            self.assertEqual(intersect(a, b)[0], efficiency.timed_standard(c, d))
            self.assertEqual((a.reads, b.reads), (c.reads, d.reads))
            a, b = Recorder(lists[0]), Recorder(lists[1])
            c, d = Recorder(lists[0]), Recorder(lists[1])
            self.assertEqual(intersect_with_skips(a, b)[0],
                             efficiency.timed_skips(c, d, c.links, d.links))
            self.assertEqual((a.reads, b.reads), (c.reads, d.reads))


class Verdict(unittest.TestCase):
    def test_all_runs_must_agree_beyond_the_margin(self):
        self.assertEqual(efficiency.verdict([0.9, 0.8, 0.94]), "skip faster")
        self.assertEqual(efficiency.verdict([1.1, 1.2, 1.06]), "skip slower")
        self.assertEqual(efficiency.verdict([0.9, 0.9, 0.97]), "no clear difference")
        self.assertEqual(efficiency.verdict([0.9, 1.1, 1.1]), "no clear difference")


class Queries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = load_index()
        cls.words = select_queries.common_words(load_frozen_corpus()[0])
        cls.saved = efficiency.load_queries()

    def test_saved_queries_are_the_seeded_draw(self):
        drawn = select_queries.draw_queries(self.index, self.words)
        self.assertEqual([(q["group"], q["query"]) for q in self.saved],
                         [(g, f"{a} AND {b}") for g, a, b in drawn])

    def test_groups_lengths_and_distinct_terms(self):
        self.assertEqual(len({q["query"] for q in self.saved}), 50)
        bands = {g: (a, b) for g, a, b, _ in select_queries.GROUPS}
        drawn = []
        for q in self.saved:
            terms = [boolean_terms(w)[0] for w in q["query"].split(" AND ")]
            lengths = [len(lookup(self.index, t)) for t in terms]
            self.assertEqual(lengths, [int(q["length_1"]), int(q["length_2"])])
            if q["group"] != "fixed":
                drawn += terms
                for length, (low, high) in zip(sorted(lengths), bands[q["group"]]):
                    self.assertTrue(low <= length <= high, q)
        self.assertEqual(len(drawn), len(set(drawn)))


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = [d["doc_id"] for d in load_frozen_corpus()[0]]
        cls.indexes = load_index(), load_index(build_pool.POSITIONAL_INDEX_FILE)
        cls.pools = {str(n["need_id"]): build_pool.build_pool(n, cls.ids, *cls.indexes)
                     for n in build_pool.load_needs()}
        cls.sheet = build_pool.read_rows(build_pool.JUDGMENTS_FILE)
        cls.sources = build_pool.read_rows(build_pool.SOURCES_FILE)

    def test_samples_add_only_papers_that_were_not_retrieved(self):
        for pool in self.pools.values():
            retrieved = pool["boolean"] | pool["phrase"]
            self.assertFalse(pool["broader"] & retrieved)
            self.assertFalse(pool["random"] & (retrieved | set(pool["broader_found"])))
            self.assertLessEqual(len(pool["broader"]), build_pool.BROADER_SAMPLE)
            self.assertEqual(len(pool["random"]), build_pool.RANDOM_SAMPLE)

    def test_saved_files_contain_every_retrieved_paper_once(self):
        for need_id in {row["need_id"] for row in self.sources}:
            expected = sorted(build_pool.pool_ids(self.pools[need_id]))
            for rows in (self.sheet, self.sources):
                self.assertEqual(expected, sorted(
                    int(r["doc_id"]) for r in rows if r["need_id"] == need_id))
        for row in self.sources:
            pool = self.pools[row["need_id"]]
            for name in build_pool.METHODS:
                self.assertEqual(int(row[name]), int(int(row["doc_id"]) in pool[name]))

    def test_the_sheet_does_not_show_how_a_paper_was_found(self):
        self.assertEqual(list(self.sheet[0]), ["need_id", "need", "relevance_rule",
                         "doc_id", "title", "abstract", "relevant", "notes"])


if __name__ == "__main__":
    unittest.main()
