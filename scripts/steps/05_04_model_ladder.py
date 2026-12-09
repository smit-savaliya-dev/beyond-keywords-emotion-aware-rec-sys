import pandas as pd

import _bootstrap  # noqa: F401
from src.config import RESULTS, TABLES
from src.evaluation.results_tables import ladder_table


def main():
    """Build the ladder table from the saved dev results."""
    t = ladder_table(RESULTS / "per_impression")
    t.to_csv(TABLES / "model_ladder.csv", index=False)
    pd.set_option("display.width", 150)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

# python scripts/steps/05_04_model_ladder.py
