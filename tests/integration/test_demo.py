"""Smoke tests for the presentation demo (scripts/demo.py) and show_results.py --final."""
import importlib
import sys

import pandas as pd
import pytest

from src.config import PROCESSED, ROOT, TABLES
from src.utils.terminal_summary import final_lines

sys.path.insert(0, str(ROOT / "scripts"))
demo = importlib.import_module("demo")
HAS_DATA = (PROCESSED / "behaviors.parquet").exists() and (ROOT / "results" / "scores" / "M7d_nrms_emotion_fusion__valid.parquet").exists()


def test_final_table_has_ten_models_and_every_metric():
    lines = final_lines(TABLES)
    m = pd.read_csv(TABLES / "final_metrics_all_models.csv")
    s = m[m["setting"] == "Standard"]
    rows = lines[4:]
    assert len(rows) == len(s) == 10
    for line, (_, r) in zip(rows, s.iterrows()):
        assert line.startswith(r["display_name"]) and f"{r['auc']:.4f}" in line and f"{r['hr@10']:.4f}" in line
    assert demo.table_lines() == lines


def test_demo_refuses_bad_commands():
    with pytest.raises(SystemExit):
        demo.main([])
    with pytest.raises(SystemExit):
        demo.main(["impression"])


@pytest.mark.skipif(not HAS_DATA, reason="needs data/processed and the saved validation scores")
def test_demo_impression_is_validation_only_and_shows_the_rank_change():
    out = "\n".join(demo.impression_lines("train-127311"))
    assert "Validation impression train-127311" in out and "Neural (M6) -> Neural + emotion (M7d): 7 -> 2" in out
    with pytest.raises(SystemExit):
        demo.impression_lines("train-1")                   # a fit-day impression is refused


@pytest.mark.skipif(not HAS_DATA, reason="needs data/processed")
def test_demo_headline_prints_eight_emotions():
    out = demo.headline_lines("N33828")
    assert out[0].startswith("N33828:") and sum(1 for l in out if l.startswith("  ")) == 8


def test_rerank_example_toy_needs_no_data():
    out = "\n".join(demo.rerank_example_lines())
    first = out.split("article\n", 1)[1].splitlines()[0]
    assert "Flood leaves families homeless" in first and "+2" in first and "rank changes add up to 0" in out


@pytest.mark.skipif(not HAS_DATA, reason="needs data/processed and the saved validation scores")
def test_rerank_example_reproduces_the_saved_meaning_plus_emotion_list():
    out = demo.rerank_example_lines("train-127311")
    assert out[-1].endswith("0.0e+00")
    with pytest.raises(SystemExit):
        demo.rerank_example_lines("train-1")
