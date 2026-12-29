"""Mark the words that made a paper match, in its original title and abstract.

The tokenization, stemming and adjacency rules are those of the search itself. The
text is never changed: it is returned in parts, and the parts put together are the
original text.

    Phrase "side effects":
    [{"text": "... and avoids ", "match": False},
     {"text": "side-effects", "match": True},
     {"text": " on tasks ...", "match": False}]
"""

from phrase_query import matching_starts
from preprocess import boolean_terms, phrase_tokens, word_spans


def boolean_ranges(text, terms):
    """Return (start, end) of each word whose stem is one of the terms."""
    return [(start, end) for word, start, end in word_spans(text)
            if terms.intersection(boolean_terms(word))]


def phrase_ranges(text, words):
    """Return (start, end) of each place where the words follow each other."""
    if not words:
        return []
    spans = word_spans(text)
    positions = [[n for n, span in enumerate(spans) if span[0] == word] for word in words]
    return [(spans[p][1], spans[p + len(words) - 1][2]) for p in matching_starts(positions)]


def split_text(text, ranges):
    """Cut the text at the ranges, which are sorted. Overlapping ones are joined."""
    parts, done = [], 0
    joined = []
    for start, end in ranges:
        if joined and start < joined[-1][1]:
            joined[-1][1] = max(end, joined[-1][1])
        else:
            joined.append([start, end])
    for start, end in joined:
        if start > done:
            parts.append({"text": text[done:start], "match": False})
        parts.append({"text": text[start:end], "match": True})
        done = end
    if done < len(text):
        parts.append({"text": text[done:], "match": False})
    return parts


def highlighter(mode, query, terms=frozenset()):
    """Return a function that splits a text into parts for this search.

    terms holds the stems wanted by a Boolean query. Semantic mode has no matching
    words, so it returns the text as one plain part.
    """
    if mode == "boolean":
        return lambda text: split_text(text, boolean_ranges(text, terms))
    if mode == "phrase":
        words = phrase_tokens(query)
        return lambda text: split_text(text, phrase_ranges(text, words))
    return lambda text: split_text(text, [])
