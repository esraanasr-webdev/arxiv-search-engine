"""Tests for Stage 2. Run from the project folder:

    python3 -m unittest discover -s tests -v
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocess import (  # noqa: E402
    STOP_WORDS,
    boolean_terms,
    document_boolean_terms,
    document_phrase_tokens,
    parse_boolean_query,
    phrase_tokens,
)

EXCERPT = "avoids side-effects on tasks that do not require arithmetic operations."

TOY = [
    {"title": "Deep Learning for Medical Images",
     "abstract": "We segment MRI images."},
    {"title": "Robot Vision",
     "abstract": "The robot needs deep vision and learning."},
    {"title": "A Survey of Medical Robots",
     "abstract": "Robots support medical image tasks."},
]


def phrase_starts(phrase, tokens):
    """Test helper: positions where the phrase occurs in one token list.

    The real phrase search, using the positional index, is built in Stage 7.
    """
    words = phrase_tokens(phrase)
    return [i for i in range(len(tokens) - len(words) + 1)
            if tokens[i:i + len(words)] == words]


def load_corpus():
    with (ROOT / "data" / "corpus.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


class BooleanMode(unittest.TestCase):
    def test_excerpt_is_normalized_filtered_and_stemmed(self):
        self.assertEqual(
            boolean_terms(EXCERPT),
            ["avoid", "side", "effect", "task", "requir", "arithmet", "oper"])

    def test_word_forms_and_case_match(self):
        self.assertEqual(boolean_terms("Tasks"), boolean_terms("task"))
        self.assertEqual(boolean_terms("IMAGES"), boolean_terms("image"))

    def test_possessive_matches_base_word(self):
        self.assertEqual(boolean_terms("individual's"), boolean_terms("individual"))
        self.assertEqual(boolean_terms("individual\u2019s"), boolean_terms("individual"))

    def test_operators_are_recognized_before_normalization(self):
        self.assertEqual(
            parse_boolean_query("Medical AND (Images OR MRI) NOT surveys"),
            [("TERM", ["medic"], "Medical"), ("OP", "AND"), ("PAREN", "("),
             ("TERM", ["imag"], "Images"), ("OP", "OR"), ("TERM", ["mri"], "MRI"),
             ("PAREN", ")"), ("OP", "NOT"), ("TERM", ["survey"], "surveys")])

    def test_original_text_does_not_change_the_terms(self):
        for text in ("Tasks", "side-effects", "individual's", "the", "1.27B"):
            self.assertEqual(parse_boolean_query(text),
                             [("TERM", boolean_terms(text), text)])

    def test_lowercase_and_is_a_stop_word_not_an_operator(self):
        self.assertEqual(parse_boolean_query("and"), [("TERM", [], "and")])

    def test_quoted_phrase_is_rejected_in_boolean_mode(self):
        with self.assertRaises(ValueError):
            parse_boolean_query('"deep learning"')

    def test_toy_statistics_used_in_readme(self):
        terms = [t for doc in TOY for t in document_boolean_terms(doc)]
        self.assertEqual((len(terms), len(set(terms))), (22, 12))


class PhraseMode(unittest.TestCase):
    def test_surface_words_and_stop_words_are_kept(self):
        self.assertEqual(
            phrase_tokens(EXCERPT),
            ["avoids", "side", "effects", "on", "tasks", "that", "do", "not",
             "require", "arithmetic", "operations"])

    def test_on_tasks_matches_but_on_task_does_not(self):
        tokens = phrase_tokens(EXCERPT)
        self.assertEqual(phrase_starts("on tasks", tokens), [3])
        self.assertEqual(phrase_starts("on task", tokens), [])

    def test_query_case_and_punctuation_are_normalized(self):
        self.assertEqual(phrase_starts('"On Tasks,"', phrase_tokens(EXCERPT)), [3])

    def test_toy_deep_learning_matches_only_document_1(self):
        found = [n for n, doc in enumerate(TOY, start=1)
                 if any(phrase_starts("deep learning", tokens)
                        for tokens in document_phrase_tokens(doc).values())]
        self.assertEqual(found, [1])


class Punctuation(unittest.TestCase):
    def test_hyphens_split_words_in_both_modes(self):
        self.assertEqual(phrase_tokens("side-effects"), ["side", "effects"])
        self.assertEqual(phrase_tokens("side-effects"), phrase_tokens("side effects"))
        self.assertEqual(phrase_tokens("training/fine-tuning"),
                         ["training", "fine", "tuning"])
        self.assertEqual(boolean_terms("side-effects"), ["side", "effect"])

    def test_empty_and_punctuation_only_text(self):
        for text in ("", " ... --- !"):
            self.assertEqual(phrase_tokens(text), [])
            self.assertEqual(boolean_terms(text), [])


class RealCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus()
        cls.first = cls.corpus[0]

    def test_excerpt_comes_from_document_1(self):
        self.assertEqual(self.first["doc_id"], 1)
        self.assertIn(EXCERPT, self.first["abstract"])

    def test_phrase_cannot_cross_title_and_abstract(self):
        fields = document_phrase_tokens(self.first)
        self.assertEqual(fields["title"][-1], "efficiently")
        self.assertEqual(fields["abstract"][0], "solving")
        for tokens in fields.values():
            self.assertEqual(phrase_starts("efficiently solving", tokens), [])
        # Joining the fields would create the false match we want to prevent.
        joined = fields["title"] + fields["abstract"]
        self.assertEqual(phrase_starts("efficiently solving", joined), [14])

    def test_every_document_produces_clean_tokens(self):
        for doc in self.corpus:
            self.assertTrue(document_boolean_terms(doc))
            for tokens in document_phrase_tokens(doc).values():
                self.assertTrue(tokens)
                for token in tokens:
                    self.assertEqual(token, token.lower())
                    self.assertTrue(token.replace("'", "").isalnum(), token)
                    self.assertNotIn("-", token)

    def test_stop_words_are_already_normalized(self):
        for word in STOP_WORDS:
            self.assertEqual(phrase_tokens(word), [word])


if __name__ == "__main__":
    unittest.main()
