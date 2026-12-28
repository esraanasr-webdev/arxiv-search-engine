"""Stage 4: Boolean queries on sorted postings lists.

Evaluation order:
    1. parentheses
    2. AND and NOT, with equal precedence, from left to right
    3. OR

"A NOT B" means "in A but not in B". NOT always needs a term before it.

Run a query, or save the hand trace, from the project folder:

    python3 src/boolean_query.py "medical AND image"
    python3 src/boolean_query.py --save-trace
"""

import csv
import sys

from inverted_index import ROOT, load_index, lookup
from preprocess import parse_boolean_query

TRACE_FILE = ROOT / "results" / "pointer_trace.csv"


class QueryError(ValueError):
    """The query cannot be understood. The message explains how to fix it."""


# ------------------------------------------------- sorted-list algorithms


def intersect(a, b, trace=None):
    """AND: return (IDs in both lists, number of document-ID comparisons).

    Each step compares the two current IDs. This counts as one comparison,
    even though the code may test both == and <. If trace is a list, one row
    (p1_doc, p2_doc, action) is added to it for every step.
    """
    result = []
    comparisons = i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        comparisons += 1
        if x == y:
            result.append(x)
            i += 1
            j += 1
            action = "output and advance both"
        elif x < y:
            i += 1
            action = "advance P1"
        else:
            j += 1
            action = "advance P2"
        if trace is not None:
            trace.append((x, y, action))
    return result, comparisons


def union(a, b):
    """OR: return the IDs in either list, without repeats."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            result.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            result.append(a[i])
            i += 1
        else:
            result.append(b[j])
            j += 1
    return result + a[i:] + b[j:]


def difference(a, b):
    """NOT: return the IDs in the first list but not in the second."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif a[i] < b[j]:
            result.append(a[i])
            i += 1
        else:
            j += 1
    return result + a[i:]


# ------------------------------------------------------------------ parser


class _Parser:
    """Turn a query into a tree, with one method per precedence level.

    A tree is ("TERM", term) or (operator, left tree, right tree).
    """

    def __init__(self, query):
        self.parts = parse_boolean_query(query)
        self.next = 0

    def peek(self):
        """Return the next part, or ("END",) after the last one."""
        return self.parts[self.next] if self.next < len(self.parts) else ("END",)

    def take(self):
        part = self.peek()
        self.next += 1
        return part

    def parse(self):
        if not self.parts:
            raise QueryError("The query is empty.")
        tree = self.or_level()
        if self.peek() == ("PAREN", ")"):
            raise QueryError('There is a ")" without a matching "(".')
        return tree

    def or_level(self):
        tree = self.and_level()
        while self.peek() == ("OP", "OR"):
            self.take()
            tree = ("OR", tree, self.and_level("OR"))
        return tree

    def and_level(self, after=None):
        tree = self.operand(after)
        while self.peek() in (("OP", "AND"), ("OP", "NOT")):
            operator = self.take()[1]
            tree = (operator, tree, self.operand(operator))
        self.check_no_missing_operator()
        return tree

    def check_no_missing_operator(self):
        part = self.peek()
        if part[0] == "TERM" or part == ("PAREN", "("):
            text = part[2] if part[0] == "TERM" else "("
            hint = ""
            if text.upper() in ("AND", "OR", "NOT"):
                hint = f' Operators must be uppercase: "{text.upper()}".'
            raise QueryError(
                f'Missing operator before "{text}".{hint} '
                "Use AND, OR or NOT between terms, or use phrase mode.")

    def operand(self, after=None):
        """Read a term, a hyphen group or a query in parentheses."""
        part = self.take()
        if part[0] == "TERM":
            return self.term_group(part[1], part[2])
        if part == ("PAREN", "("):
            tree = self.or_level()
            if self.take() != ("PAREN", ")"):
                raise QueryError('A "(" is not closed with ")".')
            return tree
        if part == ("OP", "NOT"):
            raise QueryError('NOT needs a term before it, as in "medical NOT MRI".')
        if part[0] == "OP":
            raise QueryError(f"{part[1]} needs a term before it.")
        if after:
            raise QueryError(f"{after} needs a term after it.")
        raise QueryError("A term is missing.")

    @staticmethod
    def term_group(terms, text):
        """Return one term, or join several: side-effects is (side AND effect)."""
        if not terms:
            raise QueryError(f'"{text}" has no searchable terms. '
                             "Remove it or use another word.")
        unique = list(dict.fromkeys(terms))
        tree = ("TERM", unique[0])
        for term in unique[1:]:
            tree = ("AND", tree, ("TERM", term))
        return tree


def parse(query):
    """Return the query as a tree, or raise QueryError."""
    return _Parser(query).parse()


# -------------------------------------------------------------- evaluation


def evaluate(tree, index, intersect_function=intersect):
    """Return (sorted document IDs, total AND comparisons) for a tree.

    Stage 5 passes its skip-pointer version as intersect_function. For a single
    term this returns the index's own list; search() makes a safe copy.
    """
    if tree[0] == "TERM":
        return lookup(index, tree[1]), 0
    operator, left_tree, right_tree = tree
    left, left_count = evaluate(left_tree, index, intersect_function)
    right, right_count = evaluate(right_tree, index, intersect_function)
    comparisons = left_count + right_count
    if operator == "AND":
        result, count = intersect_function(left, right)
        return result, comparisons + count
    if operator == "OR":
        return union(left, right), comparisons
    return difference(left, right), comparisons


def search(query, index, intersect_function=intersect):
    """Parse and evaluate a query. Return (document IDs, AND comparisons)."""
    result, comparisons = evaluate(parse(query), index, intersect_function)
    return list(result), comparisons


def query_terms(tree):
    """Return the normalized terms in a tree, from left to right."""
    if tree[0] == "TERM":
        return [tree[1]]
    return query_terms(tree[1]) + query_terms(tree[2])


# ------------------------------------------------------------ command line


def save_toy_trace(path=TRACE_FILE):
    """Save the pointer steps of the toy query medical AND robot."""
    medic, robot = [1, 3], [2, 3]
    steps = []
    intersect(medic, robot, steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["comparison", "p1_medic", "p2_robot", "action", "output"])
        output = []
        for number, (x, y, action) in enumerate(steps, start=1):
            if x == y:
                output.append(x)
            writer.writerow([number, x, y, action, " ".join(map(str, output))])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--save-trace":
        save_toy_trace()
        print(f"Saved {TRACE_FILE.relative_to(ROOT)}")
        return
    try:
        tree = parse(sys.argv[1])
    except ValueError as error:
        sys.exit(f"Query error: {error}")
    index = load_index()
    result, comparisons = evaluate(tree, index)
    for term in dict.fromkeys(query_terms(tree)):
        print(f"{term}: {len(lookup(index, term))} documents")
    print(f"AND comparisons: {comparisons}")
    print(f"Results: {len(result)}")
    print(result)


if __name__ == "__main__":
    main()
