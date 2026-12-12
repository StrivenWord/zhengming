"""Module entry point enabling `python3 -m zhengming` or `python3 .`."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    parent_dir = str(Path(__file__).resolve().parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

from zhengming.cli import main

if __name__ == "__main__":
    main()
