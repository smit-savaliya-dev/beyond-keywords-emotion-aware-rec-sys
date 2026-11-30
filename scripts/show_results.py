"""Print a short summary of the results from saved tables. Reads no impression data, so dev is never loaded.

Reads:  results/tables/*.csv and data/processed/data_summary.json.
Writes: nothing (prints to the terminal).
Run:    python scripts/show_results.py [--final]   (--final: only the 10-row table of the final models)
"""
import sys

import _bootstrap  # noqa: F401
from src.config import PROCESSED, TABLES
from src.utils.terminal_summary import build_summary, final_lines

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--final" in sys.argv:
        print("\n".join(final_lines(TABLES)))
    else:
        print(build_summary(TABLES, PROCESSED))
