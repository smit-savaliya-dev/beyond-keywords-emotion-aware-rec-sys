import _bootstrap  # noqa: F401
from src.config import DIAGNOSTICS, EDA_DATA, PROCESSED
from src.data.eda import run

if __name__ == "__main__":
    run(PROCESSED, DIAGNOSTICS, EDA_DATA)


# to run
# python scripts/steps/01_04_eda.py
