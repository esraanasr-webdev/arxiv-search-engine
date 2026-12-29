"""Stage 8: the search service shared by the command line and the web API.

cli.py prints what run_search returns and api.py sends it as JSON, so both
interfaces always use the same corpus, indexes and retrieval code. The
searching itself is done by boolean_query.py (Stage 4), phrase_query.py (Stage 7)
and, for the optional Semantic mode, semantic_search.py.
"""

from boolean_query import evaluate, parse, query_terms
from highlight import highlighter
from inverted_index import INDEX_FILE, load_frozen_corpus, load_index, lookup
from phrase_query import search_phrase
from positional_index import POSITIONAL_INDEX_FILE
from preprocess import (boolean_terms, document_phrase_tokens, parse_boolean_query,
                        phrase_tokens)
from semantic_search import SemanticError, SemanticIndex

DEFAULT_LIMIT = 10
SNIPPET_WORDS = 5  # words shown on each side of a match

# mode: (index file, command that builds it)
INDEXES = {
    "boolean": (INDEX_FILE, "python3 src/inverted_index.py"),
    "phrase": (POSITIONAL_INDEX_FILE, "python3 src/positional_index.py"),
}


class SetupError(Exception):
    """A file the search needs is missing or out of date."""


class Engine:
    """Load the corpus and indexes once, and only when they are needed."""

    def __init__(self, load_semantic_model=None):
        self.load_semantic_model = load_semantic_model
        try:
            documents, self.fingerprint = load_frozen_corpus()
        except (OSError, ValueError) as error:
            raise SetupError(f"The corpus could not be loaded: {error}") from error
        self.documents = {d["doc_id"]: d for d in documents}
        self.indexes = {}
        self.semantic_index = None

    def semantic(self):
        """Load the model and vectors the first time Semantic mode is used."""
        if self.semantic_index is None:
            try:
                self.semantic_index = SemanticIndex(self.fingerprint, self.load_semantic_model)
            except SemanticError as error:
                raise SetupError(str(error)) from error
        return self.semantic_index

    def index(self, mode):
        if mode not in self.indexes:
            path, command = INDEXES[mode]
            if not path.exists():
                raise SetupError(f"{path.name} is missing. Build it with: {command}")
            index = load_index(path)
            if index["corpus_sha256"] != self.fingerprint:
                raise SetupError(f"{path.name} was built from a different corpus. "
                                 f"Rebuild it with: {command}")
            self.indexes[mode] = index
        return self.indexes[mode]


def normalized_boolean(query):
    """Show a Boolean query after normalization: "medic AND imag"."""
    shown = []
    for part in parse_boolean_query(query):
        if part[0] == "TERM":
            terms = list(dict.fromkeys(part[1]))
            shown.append(terms[0] if len(terms) == 1 else f"({' AND '.join(terms)})")
        else:
            shown.append(part[1])
    return " ".join(shown).replace("( ", "(").replace(" )", ")")


def make_snippet(tokens, start, length):
    """Return the matched words and a few normalized words on each side."""
    first = max(0, start - SNIPPET_WORDS)
    last = min(len(tokens), start + length + SNIPPET_WORDS)
    before, after = tokens[first:start], tokens[start + length:last]
    if first > 0:
        before = ["..."] + before
    if last < len(tokens):
        after = after + ["..."]
    return {"before": " ".join(before),
            "match": " ".join(tokens[start:start + length]),
            "after": " ".join(after)}


def wanted_terms(tree, wanted=True):
    """Return the terms a matching paper may contain, leaving out NOT terms."""
    if tree[0] == "TERM":
        return {tree[1]} if wanted else set()
    operator, left, right = tree
    return (wanted_terms(left, wanted)
            | wanted_terms(right, not wanted if operator == "NOT" else wanted))


def find_term(tokens, terms):
    """Return (field, position) of the first word whose stem is in terms.

    The abstract is searched first, because the title is always shown.
    """
    for field in ("abstract", "title"):
        for position, word in enumerate(tokens[field]):
            if terms.intersection(boolean_terms(word)):
                return field, position
    return None


def search_boolean_mode(engine, query):
    """Return (doc_ids, terms for the snippets, normalized query, notes)."""
    tree = parse(query)
    index = engine.index("boolean")
    doc_ids, _ = evaluate(tree, index)
    unknown = [t for t in dict.fromkeys(query_terms(tree)) if not lookup(index, t)]
    notes = [f"Not in the index: {', '.join(unknown)}"] if unknown else []
    return doc_ids, wanted_terms(tree), normalized_boolean(query), notes


def search_phrase_mode(engine, query):
    """Return (matches, normalized query, notes)."""
    index = engine.index("phrase")
    matches = search_phrase(query, index)
    words = phrase_tokens(query)
    notes = []
    operators = [w for w in ("AND", "OR", "NOT") if w in query.split()]
    if operators:
        notes.append(f"Note: {', '.join(operators)} is an ordinary word in phrase mode.")
    unknown = [w for w in dict.fromkeys(words) if w not in index["postings"]]
    if unknown:
        notes.append(f"Not in the index: {', '.join(unknown)}")
    return matches, " ".join(words), notes


def run_semantic(engine, query, limit):
    """Rank every paper by cosine similarity. There is no matching condition."""
    ranked, notes = engine.semantic().search(query)
    mark = highlighter("semantic", query)
    results = [{"doc_id": doc_id, "title": engine.documents[doc_id]["title"],
                "title_parts": mark(engine.documents[doc_id]["title"]),
                "snippet": None, "score": round(score, 4)}
               for doc_id, score in ranked[:limit]]
    return {"mode": "semantic", "query": query, "normalized": " ".join(query.split()),
            "total": len(ranked), "shown": len(results), "order": "similarity",
            "notes": notes, "results": results}


def run_search(engine, mode, query, limit=DEFAULT_LIMIT):
    """Run one query and describe the result.

    "total" counts every matching paper. The limit only changes how many are
    listed in "results". Snippets are made after the search, so they cannot
    change its result. Raise ValueError if the query is invalid.
    """
    if mode == "semantic":
        return run_semantic(engine, query, limit)
    matches, terms = {}, set()
    try:
        if mode == "boolean":
            doc_ids, terms, normalized, notes = search_boolean_mode(engine, query)
        elif mode == "phrase":
            matches, normalized, notes = search_phrase_mode(engine, query)
            doc_ids = list(matches)
        else:
            raise ValueError("The mode must be boolean, phrase or semantic.")
    except RecursionError:
        raise ValueError("The query has too many nested parts.") from None

    mark = highlighter(mode, query, terms)
    results = []
    for doc_id in doc_ids[:limit]:
        document = engine.documents[doc_id]
        tokens = document_phrase_tokens(document)
        if mode == "phrase":  # show the first match
            field, starts = next(iter(matches[doc_id].items()))
            place, length = (field, starts[0]), len(normalized.split())
        else:  # show the first word that matches a query term
            place, length = find_term(tokens, terms), 1
        snippet = None
        if place:
            field, position = place
            snippet = {"field": field, "position": position,
                       **make_snippet(tokens[field], position, length)}
        results.append({"doc_id": doc_id, "title": document["title"],
                        "title_parts": mark(document["title"]),
                        "snippet": snippet})
    return {"mode": mode, "query": query, "normalized": normalized,
            "total": len(doc_ids), "shown": len(results), "order": "doc_id",
            "notes": notes, "results": results}


def get_paper(engine, doc_id, mode="", query=""):
    """Return one paper with the matches of a search marked, or None if unknown.

    A missing or invalid query gives plain text, because the paper can still be read.
    """
    document = engine.documents.get(doc_id)
    if document is None:
        return None
    terms = set()
    if mode == "boolean":
        try:
            terms = wanted_terms(parse(query))
        except (ValueError, RecursionError):
            pass
    mark = highlighter(mode, query, terms)
    return {"doc_id": doc_id, "title": document["title"], "abstract": document["abstract"],
            "title_parts": mark(document["title"]),
            "abstract_parts": mark(document["abstract"]),
            "arxiv_id": document["arxiv_version_id"],
            "arxiv_url": f"https://arxiv.org/abs/{document['arxiv_version_id']}"}
