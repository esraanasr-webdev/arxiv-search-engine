"""Optional bonus: rank papers by meaning, using sentence embeddings.

A pretrained Sentence-BERT model turns a text into a vector of 384 numbers. Texts
with similar meanings get vectors that point in similar directions. Cosine
similarity measures this: 1 means the same direction, 0 means unrelated.

Long abstracts: the model reads at most 256 word pieces. A longer paper is split
between sentences into parts that fit, and every part starts with the title. The
paper's score is the score of its best part.

Install requirements-semantic.txt first. Then build the vectors (the first run also
downloads the model, about 91 MB), or search, from the project folder:

    .venv/bin/python src/semantic_search.py
    .venv/bin/python src/semantic_search.py "helping underwater robots see clearly"

The model libraries are imported only inside functions, so Boolean and
Phrase search work without them.
"""

import hashlib
import json
import os
import re
import sys

from inverted_index import ROOT, load_frozen_corpus

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
VECTORS_FILE = ROOT / "index" / "semantic_embeddings.npy"
DETAILS_FILE = ROOT / "index" / "semantic_index.json"
INSTALL = ".venv/bin/python -m pip install -r requirements-semantic.txt"
BUILD = ".venv/bin/python src/semantic_search.py"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class SemanticError(Exception):
    """A library, the model or the saved vectors are missing or do not match."""


# ------------------------------------------------------------------- parts


def split_paper(title, abstract, count, limit):
    """Return the texts to encode for one paper.

    count(text) gives the number of word pieces, including the model's two special
    ones. Sentences are added to a part until the next one would not fit. A single
    sentence that does not fit is split between words.
    """
    start = f"{title}." if title[-1:] not in ".!?" else title

    def fits(words):
        return count(f"{start} {words}") <= limit

    parts, current = [], ""
    for sentence in _SENTENCE_END.split(abstract.strip()):
        pieces = [sentence] if fits(sentence) else sentence.split()
        for piece in pieces:
            longer = f"{current} {piece}".strip()
            if current and not fits(longer):
                parts.append(f"{start} {current}")
                longer = piece
            current = longer
    parts.append(f"{start} {current}")
    return parts


# ---------------------------------------------------------- model and files


def load_model(download=False):
    """Load the fixed model on the CPU. Only the build step may download it."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging
        logging.disable_progress_bar()
    except ImportError:
        raise SemanticError("Semantic mode needs extra libraries. "
                            f"Install them with: {INSTALL}") from None
    try:
        return SentenceTransformer(MODEL_ID, revision=REVISION, device="cpu",
                                   local_files_only=not download)
    except OSError as error:
        raise SemanticError("The semantic model has not been downloaded. "
                            f"Run: {BUILD}") from error


def piece_counter(model):
    """Return a function that counts the word pieces of a text."""
    tokenizer = model.tokenizer
    return lambda text: len(tokenizer(text, truncation=False, verbose=False)["input_ids"])


def encode(model, texts):
    """Return one vector of length 1 for each text."""
    return model.encode(texts, batch_size=32, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)


def build():
    """Encode every paper and save the vectors with their document IDs."""
    import numpy

    documents, fingerprint = load_frozen_corpus()
    model = load_model(download=True)
    count, limit = piece_counter(model), model.max_seq_length
    texts, doc_ids = [], []
    whole_too_long = 0
    for document in documents:
        parts = split_paper(document["title"], document["abstract"], count, limit)
        whole_too_long += len(parts) > 1
        texts += parts
        doc_ids += [document["doc_id"]] * len(parts)
    longest = max(count(text) for text in texts)
    if longest > limit:
        raise SemanticError(f"A part has {longest} word pieces. The limit is {limit}.")

    vectors = encode(model, texts).astype("float32")
    VECTORS_FILE.parent.mkdir(parents=True, exist_ok=True)
    numpy.save(VECTORS_FILE, vectors)
    details = {
        "corpus_sha256": fingerprint,
        "vectors_sha256": hashlib.sha256(VECTORS_FILE.read_bytes()).hexdigest(),
        "model_id": MODEL_ID,
        "revision": REVISION,
        "input": "title + '.' + abstract sentences",
        "long_papers": f"split between sentences into parts of at most {limit} word "
                       "pieces, each starting with the title; best part counts",
        "papers": len(documents),
        "papers_split": whole_too_long,
        "parts": len(texts),
        "longest_part": longest,
        "dimensions": int(vectors.shape[1]),
        "doc_ids": doc_ids,  # doc_ids[n] is the paper of row n in the vectors file
    }
    DETAILS_FILE.write_text(json.dumps(details, separators=(",", ":")), encoding="utf-8")
    return details


# ------------------------------------------------------------------ search


def rank(scores, doc_ids):
    """Return [(doc_id, score), ...], best first.

    A paper's score is that of its best part. Equal scores are ordered by document ID.
    """
    best = {}
    for doc_id, score in zip(doc_ids, scores):
        if doc_id not in best or score > best[doc_id]:
            best[doc_id] = score
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))


class SemanticIndex:
    """The saved vectors and the model, loaded once."""

    def __init__(self, fingerprint, load=None):
        """load() returns the model. The public website uses its own (onnx_model.py)."""
        if not (VECTORS_FILE.exists() and DETAILS_FILE.exists()):
            raise SemanticError(f"The semantic index is missing. Build it with: {BUILD}")
        details = json.loads(DETAILS_FILE.read_text(encoding="utf-8"))
        expected = (fingerprint, MODEL_ID, REVISION,
                    hashlib.sha256(VECTORS_FILE.read_bytes()).hexdigest())
        if expected != (details["corpus_sha256"], details["model_id"],
                        details["revision"], details["vectors_sha256"]):
            raise SemanticError("The semantic index does not match the corpus or model. "
                                f"Rebuild it with: {BUILD}")
        self.model = (load or load_model)()
        import numpy
        self.vectors = numpy.load(VECTORS_FILE)
        self.doc_ids = details["doc_ids"]
        self.count = piece_counter(self.model)

    def search(self, query):
        """Return (every paper as (doc_id, cosine similarity), best first; notes)."""
        query = " ".join(query.split())
        if not query:
            raise ValueError("The query is empty.")
        notes = []
        if self.count(query) > self.model.max_seq_length:
            notes.append("The query is too long. Only its first part was used.")
        # All vectors have length 1, so multiplying and adding gives the cosine.
        scores = self.vectors @ encode(self.model, [query])[0]
        return rank(scores.tolist(), self.doc_ids), notes


# ------------------------------------------------------------ command line


def main():
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    try:
        if len(sys.argv) == 1:
            details = build()
            for name in ("papers", "papers_split", "parts", "longest_part", "dimensions"):
                print(f"{name:14}{details[name]:>7,}")
            print(f"Saved {VECTORS_FILE.relative_to(ROOT)} and {DETAILS_FILE.relative_to(ROOT)}")
            return
        documents, fingerprint = load_frozen_corpus()
        titles = {d["doc_id"]: d["title"] for d in documents}
        for doc_id, score in SemanticIndex(fingerprint).search(sys.argv[1])[0][:10]:
            print(f"{score:.4f}  {doc_id:>5}  {titles[doc_id]}")
    except (SemanticError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
