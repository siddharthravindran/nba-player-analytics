"""Puts every project folder on the import path, so the modules import each other by name from anywhere.

    import nba_paths          # first line of a notebook or script run from the repo root

The code is split by area (see README.md); the modules still import each other as flat names
(`from awards import ...`), which also keeps saved models (pickles) loading under the same names.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = ["pipeline", "ratings", "salary", "awards", "team"]

for folder in reversed(FOLDERS):
    path = str(ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)
