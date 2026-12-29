"""The same embedding model for the public website, without PyTorch.

PyTorch is too large for the website's host. The authors of the model also publish
it in the ONNX format, in the same revision and with the same weights. ONNX Runtime
runs that file and needs far less space. This class offers the small part of
SentenceTransformer that semantic_search.py uses, so the search code does not change.

The steps are the model's own: at most 256 word pieces, the average of the word
vectors, then scaling to length 1.
"""

import hashlib
from pathlib import Path

# File in the model's repository, and its SHA-256.
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def check_file(path, name):
    """Raise ValueError if a model file is not the expected one."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"{path.name} is not the expected model file.")


class OnnxModel:
    max_seq_length = 256

    def __init__(self, folder):
        import onnxruntime
        from tokenizers import Tokenizer

        folder = Path(folder)
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()  # so that a query that is too long is noticed
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"])

    def tokenizer(self, text, **_):
        """Return the word pieces of the whole text."""
        return {"input_ids": self._tokenizer.encode(text).ids}

    def encode(self, texts, **_):
        """Return one vector of length 1 for each text."""
        import numpy

        vectors = []
        for text in texts:
            ids = self.tokenizer(text)["input_ids"]
            if len(ids) > self.max_seq_length:  # keep the first pieces and the end mark
                ids = ids[:self.max_seq_length - 1] + ids[-1:]
            pieces = numpy.array([ids], dtype="int64")
            words = self._session.run(None, {
                "input_ids": pieces,
                "attention_mask": numpy.ones_like(pieces),
                "token_type_ids": numpy.zeros_like(pieces)})[0][0]
            vector = words.mean(axis=0)
            vectors.append(vector / numpy.linalg.norm(vector))
        return numpy.array(vectors, dtype="float32")
