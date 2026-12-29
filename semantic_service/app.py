"""The Semantic search service of the public website. Locally, use src/api.py instead.

It is the same API as src/api.py, with the smaller ONNX version of the model.
build.py puts src/, data/, index/ and model/ in this folder. The service is private:
only the web page's own server can call it.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from api import create_app  # noqa: E402
from onnx_model import OnnxModel  # noqa: E402

app = create_app(lambda: OnnxModel(HERE / "model"))
