"""Stage 2: turn documents and queries into searchable tokens.

There are two modes, and a query must use the same mode as the index it searches.

Boolean mode  lowercase, handle punctuation, remove stop words, stem.
              "Images" and "image" both become "imag".
Phrase mode   lowercase, handle punctuation. Stop words stay and nothing is
              stemmed, so "on tasks" and "on task" are different phrases.

Needs NLTK for the English Snowball stemmer (tested with NLTK 3.8.1).
"""

import re
import unicodedata

from nltk.stem.snowball import SnowballStemmer

# Searchable text fields. Each one has its own positions, starting at 0.
FIELDS = ("title", "abstract")

# A short, fixed list of common function words, removed in Boolean mode only.
# It is kept here, rather than downloaded, so results are reproducible.
STOP_WORDS = frozenset(
    # articles
    "a an the "
    # conjunctions
    "and or but not nor if than as while "
    # prepositions
    "of in on at by for from to into with "
    # pronouns and determiners
    "we our us it its they their them this that these those which who "
    # auxiliary verbs
    "is are was were be been being has have had do does did can".split()
)

# A word is a run of letters or digits. An apostrophe inside a word is kept
# ("individual's"). Everything else, including hyphens and slashes, separates
# words, so "side-effects" becomes "side", "effects".
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")

# Boolean queries are first split into parentheses and other chunks.
_QUERY_PART = re.compile(r"[()]|[^\s()]+")
_OPERATORS = {"AND", "OR", "NOT"}

_stemmer = SnowballStemmer("english")


def surface_words(text):
    """Lowercase the text, handle punctuation and return its words in order."""
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'")
    return _WORD.findall(text.lower())


def word_spans(text):
    """Return (word, start, end) for each surface word, so it can be found in the text.

    This needs a text whose characters keep their places when it is normalized. A test
    checks that this is true for every title and abstract in the corpus.
    """
    return [(m.group(), m.start(), m.end())
            for m in _WORD.finditer(text.replace("\u2019", "'").lower())]


# ------------------------------------------------------------ Boolean mode


def boolean_terms(text):
    """Return stemmed terms with stop words removed. Repeats are kept."""
    return [_stemmer.stem(w) for w in surface_words(text) if w not in STOP_WORDS]


def document_boolean_terms(document):
    """Return the Boolean terms of the title followed by the abstract."""
    return [term for field in FIELDS for term in boolean_terms(document[field])]


def parse_boolean_query(query):
    """Split a Boolean query into operators, parentheses and normalized terms.

    Only uppercase AND, OR and NOT are operators. They are recognized before
    normalization, because "and", "or" and "not" are also stop words.

    "medical AND (images OR MRI)" becomes
    [("TERM", ["medic"], "medical"), ("OP", "AND"), ("PAREN", "("),
     ("TERM", ["imag"], "images"), ("OP", "OR"), ("TERM", ["mri"], "MRI"),
     ("PAREN", ")")]

    A TERM holds a list because "side-effects" gives two terms and a stop word
    gives none. It also keeps the original text, used only in error messages.
    """
    if '"' in query or "\u201c" in query or "\u201d" in query:
        raise ValueError("Quoted phrases belong to phrase mode.")
    parts = []
    for part in _QUERY_PART.findall(query):
        if part in _OPERATORS:
            parts.append(("OP", part))
        elif part in "()":
            parts.append(("PAREN", part))
        else:
            parts.append(("TERM", boolean_terms(part), part))
    return parts


# ------------------------------------------------------------- phrase mode


def phrase_tokens(text):
    """Return surface words for a phrase query or one document field.

    A token's position is its index in this list, starting at 0.
    """
    return surface_words(text)


def document_phrase_tokens(document):
    """Return {field: tokens}, so a phrase cannot cross from title to abstract."""
    return {field: phrase_tokens(document[field]) for field in FIELDS}
