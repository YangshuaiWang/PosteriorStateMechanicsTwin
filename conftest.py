"""Make `src/` importable as the top-level `rfmdt` package in tests and scripts."""
import os
import sys

_SRC = os.path.join(os.path.dirname(__file__), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
