"""Prepare the Semantic service. Vercel runs this once for each deployment.

It copies the search code, the frozen corpus and the saved vectors next to app.py, and
downloads the two model files of the fixed revision. Nothing is downloaded later.
"""

import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
COPIES = ["data/corpus.jsonl", "data/corpus_metadata.json",
          "index/semantic_embeddings.npy", "index/semantic_index.json"]

sys.path.insert(0, str(PROJECT / "src"))

from onnx_model import FILES, check_file  # noqa: E402
from semantic_search import MODEL_ID, REVISION  # noqa: E402


def main():
    shutil.copytree(PROJECT / "src", HERE / "src", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in COPIES:
        (HERE / name).parent.mkdir(exist_ok=True)
        shutil.copy2(PROJECT / name, HERE / name)
    (HERE / "model").mkdir(exist_ok=True)
    for name in FILES:
        path = HERE / "model" / Path(name).name
        if not path.exists():
            urllib.request.urlretrieve(
                f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}", path)
        check_file(path, name)
        print(f"{path.name}: {path.stat().st_size:,} bytes, checked")


if __name__ == "__main__":
    main()
