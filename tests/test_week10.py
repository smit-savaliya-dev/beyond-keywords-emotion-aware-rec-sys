"""Week 10: Combined + emotion with M7d (task A), congruence vs contrast (task B), diversity with the final models (task C)."""
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.config import FIGURES, FROZEN_DIR, ROOT, TABLES

WEEK10 = FIGURES / "week10"


# ------------------------------------------------------------------------------------------------------------------------- task A
def test_combined_m7d_tables_reproduce_the_main_results():
    t = pd.read_csv(TABLES / "combined_m7d_test.csv")
    main = pd.read_csv(TABLES / "final_metrics_all_models.csv").set_index("model")
    for k in ["auc", "mrr", "ndcg@5", "ndcg@10", "p@5", "r@10", "hr@5", "hr@10"]:
        r = t[(t["comparison"] == "main") & (t["metric"] == k)].iloc[0]
        assert r["value_a"] == pytest.approx(main.loc["B0_R1", k], abs=1e-12)
        old = t[(t["comparison"] == "main-results version") & (t["metric"] == k)].iloc[0]
        assert old["value_b"] == pytest.approx(main.loc["B1_R1_same_weight", k], abs=1e-12)
        assert r["gain"] == pytest.approx(r["value_b"] - r["value_a"], abs=1e-12)
    for df in (t, pd.read_csv(TABLES / "combined_m7d_valid.csv")):
        assert set(df["w_tree_a"]) == {0.6} and df.groupby("comparison").size().eq(8).all()
        assert (df["p_holm"] >= df["p"] - 1e-15).all()


def test_combined_m7d_test_day_read_once_after_the_freeze_commit():
    marker = json.loads((FROZEN_DIR / "B1d_test_read.json").read_text(encoding="utf-8"))
    log = subprocess.run(["git", "log", "--format=%H", "--", "docs/decisions.md"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert marker["freeze_commit"] in log
    shown = subprocess.run(["git", "show", f"{marker['freeze_commit']}:docs/decisions.md"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "| D111 |" in shown and "w = 0.6" in shown


def test_all_versions_has_one_new_b1d_row():
    v = pd.read_csv(TABLES / "all_versions_full.csv")
    assert (v["model"] == "B1d_R1_same_weight").sum() == 1 and v["model"].is_unique
    r = v.set_index("model").loc["B1d_R1_same_weight"]
    t = pd.read_csv(TABLES / "combined_m7d_test.csv")
    assert r["dev_auc"] == pytest.approx(t[(t["comparison"] == "main") & (t["metric"] == "auc")]["value_b"].iloc[0], abs=1e-12)
    assert "secondary" in r["role"]


def test_combined_m7d_figure_labels_equal_their_csv():
    d = pd.read_csv(WEEK10 / "combined_m7d_comparison.csv", dtype={"label": str, "gain_label": str}, keep_default_na=False)
    assert (d["value"].astype(float).map(lambda x: f"{x:.4f}") == d["label"]).all()
    assert not d["name"].str.contains(r"\bM\d|B\d|_R1").any()
    assert (WEEK10 / "combined_m7d_comparison.png").stat().st_size > 10_000
