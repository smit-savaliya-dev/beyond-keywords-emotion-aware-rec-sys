"""EDA figures for MIND-small.

Reads:  news, behaviors and impressions (fit part only) and data_summary.json in data/processed/.
Writes: six PNGs and eda_overview.png in results/figures/5_eda/; eda_stats.json in results/figure_data/5_eda/.
Run:    python scripts/steps/01_04_eda.py
"""
import _bootstrap  # noqa: F401
from src.config import DIAGNOSTICS, EDA_DATA, PROCESSED
from src.data.eda import run

if __name__ == "__main__":
    run(PROCESSED, DIAGNOSTICS, EDA_DATA)
