import _bootstrap  # noqa: F401
from src.config import RESULTS_FIGS, TABLES
from src.utils.results_charts import build_charts

if __name__ == "__main__":
    for name, caption in build_charts(TABLES, RESULTS_FIGS).items():
        print(f"{name}: {caption}")

# Run:
# python scripts/steps/05_05_results_charts.py
