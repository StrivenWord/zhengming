"""Pure-subsystem unit test suite and TUI-ready Python introspection API.

Ensures the parent directory of the `zhengming` repository is on `sys.path`
so `python3 -m unittest` and `python3 -m tests` work directly from the
repository root without extra environment configuration.
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PARENT_OF_REPO = str(_REPO_ROOT.parent)
if _PARENT_OF_REPO not in sys.path:
    sys.path.insert(0, _PARENT_OF_REPO)
