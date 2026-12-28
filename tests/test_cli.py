"""Tests for Stage 8. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import io
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cli  # noqa: E402
import search_service  # noqa: E402
from boolean_query import parse, search  # noqa: E402
from inverted_index import load_frozen_corpus, load_index  # noqa: E402
from phrase_query import search_phrase  # noqa: E402
from positional_index import POSITIONAL_INDEX_FILE  # noqa: E402

# The seven cases of Section 12 of the assignment, with verified totals.
DEMO_CASES = [
    ("boolean", "robot", 277),
    ("boolean", "medical AND image", 127),
    ("boolean", "robot OR vision", 467),
    ("boolean", "medical NOT MRI", 112),
    ("boolean", "deep AND learning NOT survey", 238),
    ("phrase", "deep learning", 201),
    ("boolean", "underwater AND ECG", 0),
]


def run(*arguments):
    """Run the CLI in this process. Return (exit code, output, errors)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = cli.main(list(arguments))
        except SystemExit as stop:  # raised by argparse
            code = stop.code
    return code, out.getvalue(), err.getvalue()


def read_output(text):
    """Return (reported total, [(doc_id, title), ...]) from printed output."""
    total = int(re.search(r"^(\d+) results?", text, re.M).group(1))
    papers = [(int(n), title) for n, title in re.findall(r"^ {0,4}(\d+)  (.+)$", text, re.M)]
    return total, papers


class DemoCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.titles = {d["doc_id"]: d["title"] for d in load_frozen_corpus()[0]}
        cls.boolean = load_index()
        cls.positional = load_index(POSITIONAL_INDEX_FILE)

    def test_totals_ids_and_titles_match_the_search_functions(self):
        for mode, query, expected_total in DEMO_CASES:
            with self.subTest(query=query):
                if mode == "boolean":
                    ids = search(query, self.boolean)[0]
                else:
                    ids = list(search_phrase(query, self.positional))
                code, out, err = run("--mode", mode, query, "--limit", "1488")
                total, papers = read_output(out)
                self.assertEqual((code, err), (0, ""))
                self.assertEqual(total, expected_total)
                self.assertEqual(papers, [(n, self.titles[n]) for n in ids])

    def test_limit_changes_only_how_many_papers_are_listed(self):
        _, everything, _ = run("--mode", "boolean", "robot", "--limit", "1488")
        total, all_papers = read_output(everything)
        for limit in (1, 3, 277):
            _, out, _ = run("--mode", "boolean", "robot", "--limit", str(limit))
            self.assertEqual(read_output(out), (total, all_papers[:limit]))
        _, default, _ = run("--mode", "boolean", "robot")
        self.assertEqual(read_output(default), (277, all_papers[:10]))


class Messages(unittest.TestCase):
    def test_zero_results_is_a_success(self):
        code, out, err = run("--mode", "boolean", "zebrafishes AND qwertyuiop")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("0 results\nNo paper matches this query.", out)
        self.assertIn("Not in the index: zebrafish, qwertyuiop", out)

    def test_invalid_queries_return_an_error_code(self):
        cases = [
            ("boolean", "the AND robot", '"the" has no searchable terms'),
            ("boolean", "deep learning", "Missing operator"),
            ("boolean", '"deep learning"', "phrase mode"),
            ("boolean", "", "The query is empty"),
            ("phrase", "...", "no words to search for"),
        ]
        for mode, query, message in cases:
            with self.subTest(query=query):
                code, out, err = run("--mode", mode, query)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err)

    def test_invalid_options(self):
        for arguments in (["robot"], ["--mode", "boolean"],
                          ["--mode", "boolean", "robot", "--limit", "0"]):
            with self.subTest(arguments=arguments):
                self.assertEqual(run(*arguments)[0], 2)

    def test_missing_index_shows_the_build_command(self):
        missing = {"boolean": (ROOT / "no_such_file.json", "python3 src/inverted_index.py")}
        with mock.patch.dict(search_service.INDEXES, missing):
            code, _, err = run("--mode", "boolean", "robot")
        self.assertEqual(code, 1)
        self.assertIn("Build it with: python3 src/inverted_index.py", err)

    def test_operators_are_words_in_phrase_mode(self):
        code, out, _ = run("--mode", "phrase", "deep AND learning")
        self.assertEqual(code, 0)
        self.assertIn("AND is an ordinary word in phrase mode", out)

    def test_normalized_boolean_query(self):
        self.assertEqual(search_service.normalized_boolean("(Robots OR images) NOT side-effects"),
                         "(robot OR imag) NOT (side AND effect)")


class Snippets(unittest.TestCase):
    def test_snippet_uses_the_matched_field_and_position(self):
        _, out, _ = run("--mode", "phrase", "side effects", "--snippet")
        self.assertIn(
            "Normalized snippet, abstract position 116: ... computationally "
            "efficient interpretable and avoids [side effects] on tasks that do not ...",
            out)

    def test_snippets_do_not_change_the_results(self):
        for mode, query, _ in DEMO_CASES:
            with self.subTest(query=query):
                _, plain, _ = run("--mode", mode, query, "--limit", "1488")
                _, snippets, _ = run("--mode", mode, query, "--limit", "1488", "--snippet")
                self.assertEqual(read_output(plain), read_output(snippets))
                self.assertEqual(snippets.count("Normalized snippet, "),
                                 read_output(plain)[0])

    def test_boolean_snippet_shows_a_wanted_term(self):
        tree = parse("(robots OR images) NOT (survey NOT vision)")
        self.assertEqual(search_service.wanted_terms(tree), {"robot", "imag", "vision"})
        tokens = {"title": ["robot", "vision"], "abstract": ["we", "test", "robots"]}
        self.assertEqual(search_service.find_term(tokens, {"robot"}), ("abstract", 2))
        self.assertEqual(search_service.find_term(tokens, {"vision"}), ("title", 1))
        self.assertIsNone(search_service.find_term(tokens, {"imag"}))

    def test_snippet_at_the_edges_of_a_field(self):
        tokens = ["deep", "learning", "for", "robots"]
        self.assertEqual(search_service.make_snippet(tokens, 0, 2),
                         {"before": "", "match": "deep learning", "after": "for robots"})
        self.assertEqual(search_service.make_snippet(tokens, 3, 1),
                         {"before": "deep learning for", "match": "robots", "after": ""})


class Interactive(unittest.TestCase):
    def chat(self, *answers):
        with mock.patch("builtins.input", side_effect=list(answers)):
            return run()

    def test_invalid_query_can_be_retried(self):
        code, out, _ = self.chat("b", "the AND robot", "robot", "p", "side effects", "q")
        self.assertEqual(code, 0)
        self.assertIn('Invalid query: "the" has no searchable terms', out)
        self.assertLess(out.index("Please try again"), out.index("277 results"))
        self.assertIn("1 result (in document ID order)", out)

    def test_wrong_mode_empty_query_and_end_of_input(self):
        code, out, _ = self.chat("x", "b", "", EOFError)
        self.assertEqual(code, 0)
        self.assertIn("Please type b, p, s or q.", out)


class RealCommand(unittest.TestCase):
    def test_exit_codes_from_the_terminal(self):
        for query, expected in (("robot", 0), ("underwater AND ECG", 0),
                                ("the AND robot", 2)):
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "src" / "cli.py"),
                 "--mode", "boolean", query], capture_output=True, text=True)
            self.assertEqual(result.returncode, expected, query)


if __name__ == "__main__":
    unittest.main()
