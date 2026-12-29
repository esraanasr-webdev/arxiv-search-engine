"""Entry point of the Python search API on Vercel. Locally, use src/api.py instead.

It stays in the project folder so that data/ and index/ are packaged with the code.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from api import create_app  # noqa: E402

app = create_app()
