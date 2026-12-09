import sys

import _bootstrap  # noqa: F401
from src.config import PROCESSED, TABLES
from src.utils.terminal_summary import build_summary, final_lines

# summary from saved tables only, test day data is never loaded

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--final" in sys.argv:
        print("\n".join(final_lines(TABLES)))
    else:
        print(build_summary(TABLES, PROCESSED))


# python scripts/show_results.py [--final]
