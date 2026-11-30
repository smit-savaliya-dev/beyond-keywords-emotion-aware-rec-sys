"""Week 10: Combined + emotion with M7d (task A), congruence vs contrast (task B), diversity with the final models (task C)."""
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.config import FIGURE_DATA, FIGURES, FROZEN_DIR, ROOT, SUPPORT, TABLES

WHERE = {"combined_m7d_comparison": "3_results", "congruence_curve": "4_analysis", "congruence_within_impression": "4_analysis",
         "mood_repair": "4_analysis", "diversity_final": "4_analysis", "coverage_final": "4_analysis",
         "gain_by_segment_all_pairs": "4_analysis", "congruence_controls": SUPPORT, "congruence_profile_comparison": SUPPORT}


def chart(name):
    return FIGURES / WHERE[name] / f"{name}.png"


def chart_data(name):
    """The plotted numbers live in results/figure_data/, never next to the PNG."""
    assert not (FIGURES / WHERE[name] / f"{name}.csv").exists()
    return FIGURE_DATA / WHERE[name] / f"{name}.csv"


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
    d = pd.read_csv(chart_data("combined_m7d_comparison"), dtype={"label": str, "gain_label": str}, keep_default_na=False)
    assert (d["value"].astype(float).map(lambda x: f"{x:.4f}") == d["label"]).all()
    assert not d["name"].str.contains(r"\bM\d|B\d|_R1").any()
    assert chart("combined_m7d_comparison").stat().st_size > 10_000


# ------------------------------------------------------------------------------------------------------------------------- task B
def test_congruence_uses_no_test_day_and_cuts_come_from_fit():
    src = (ROOT / "scripts" / "steps" / "10_01_congruence_contrast.py").read_text(encoding="utf-8")
    assert '"dev"' not in src and "'dev'" not in src and "load_truth" not in src
    for name in ("deciles", "controls", "within_impression", "mood_repair", "summary"):
        assert set(pd.read_csv(TABLES / f"congruence_vs_contrast_{name}.csv")["part"]) == {"fit", "valid"}
    cuts = pd.read_csv(TABLES / "congruence_vs_contrast_cuts.csv")
    dec = cuts[cuts["what"].str.startswith("similarity decile")]["value"].to_numpy()
    assert len(dec) == 9 and (np.diff(dec) > 0).all()
    d = pd.read_csv(TABLES / "congruence_vs_contrast_deciles.csv")
    fit = d[d["part"] == "fit"]
    assert (fit["rows"] / fit["rows"].sum()).between(0.099, 0.101).all()      # equal-sized deciles on fit


def test_congruence_shuffled_control_sits_at_chance():
    w = pd.read_csv(TABLES / "congruence_vs_contrast_within_impression.csv")
    sh = w[w["group"].str.startswith("shuffled")]
    assert ((sh["share"] - 0.5).abs() < 0.02).all() and ((sh["auc"] - 0.5).abs() < 0.005).all()
    real = w[w["group"] == "all readers"].set_index("part")
    assert (real["share"] > sh.set_index("part")["share"] + 0.05).all()


def test_congruence_figure_labels_equal_their_csv():
    for name in ("congruence_curve", "congruence_controls", "mood_repair"):
        d = pd.read_csv(chart_data(name), dtype={"label": str})
        assert (d["ctr"].map(lambda x: f"{100 * x:.1f}%") == d["label"]).all(), name
        assert chart(name).exists()
    d = pd.read_csv(chart_data("congruence_within_impression"), dtype={"label": str})
    assert (d["share"].map(lambda x: f"{100 * x:.1f}%") == d["label"]).all()


# ------------------------------------------------------------------------------------------------------------------------- task C
def test_diversity_tables_cover_every_pair_and_measure():
    for f in ("diversity_final_valid.csv", "diversity_final_test.csv"):
        d = pd.read_csv(TABLES / f)
        assert len(d) == 4 * 7 and set(d["approach"]) == {"Meaning", "LightGBM", "Neural", "Combined"}
        assert (d["p_holm"] >= d["p"] - 1e-15).all()
        assert np.allclose(d["diff"], d["emotion_value"] - d["twin_value"], atol=1e-9)
        assert (d["ci_low"] <= d["diff"]).all() and (d["diff"] <= d["ci_high"]).all()
        assert set(d["pair_verdict"]) <= {"narrows", "widens", "no meaningful change"}
    assert "B1d_R1_same_weight" in set(pd.read_csv(TABLES / "diversity_final_valid.csv")["emotion_model"])


def test_diversity_reads_no_click_label():
    src = (ROOT / "scripts" / "steps" / "10_02_diversity_final.py").read_text(encoding="utf-8")
    body = src.split("def check_top10", 1)[0]          # check_top10 reads valid labels only, to compare with src.evaluation.final_eval
    assert '"label"' not in body and "load_truth" not in body


def test_diversity_figure_labels_equal_their_csv():
    d = pd.read_csv(chart_data("diversity_final"), dtype={"label": str}, keep_default_na=False)
    assert (d["value"].astype(float).map(lambda x: f"{x:.3f}") == d["label"]).all()
    c = pd.read_csv(chart_data("coverage_final"), dtype={"label": str}, keep_default_na=False)
    assert (c["coverage"].astype(float).map(lambda x: f"{100 * x:.1f}%") == c["label"]).all()
    assert not c["name"].str.contains(r"\bM\d|B\d|_R1").any()
    for name in ("diversity_final", "coverage_final"):
        assert chart(name).stat().st_size > 10_000


def test_congruence_m7d_profile_robustness_is_new_files_only():
    for name in ("deciles", "controls", "within_impression", "mood_repair", "summary", "cuts"):
        assert (TABLES / f"congruence_vs_contrast_m7d_profile_{name}.csv").exists()
    old = pd.read_csv(TABLES / "congruence_vs_contrast_cuts.csv")["value"].to_numpy()
    new = pd.read_csv(TABLES / "congruence_vs_contrast_m7d_profile_cuts.csv")["value"].to_numpy()
    assert len(old) == len(new) and not np.allclose(old[:9], new[:9])          # deciles re-fixed on fit for the new similarity
    w = pd.read_csv(TABLES / "congruence_vs_contrast_m7d_profile_within_impression.csv")
    sh = w[w["group"].str.startswith("shuffled")]
    assert ((sh["share"] - 0.5).abs() < 0.02).all() and ((sh["auc"] - 0.5).abs() < 0.005).all()
    d = pd.read_csv(chart_data("congruence_profile_comparison"), dtype={"label": str})
    fmt = {"ratio": lambda x: f"{x:.2f}x", "pct": lambda x: f"{100 * x:.1f}%", "auc": lambda x: f"{x:.3f}", "pts": lambda x: f"{100 * x:+.1f} pts"}
    assert all(fmt[k](v) == lab for k, v, lab in zip(d["kind"], d["value"], d["label"]))
    assert d["profile"].nunique() == 2 and set(d["part"]) == {"fit", "valid"}


def test_ca2_congruence_measures_fit_valid_only_and_controls_at_chance():
    src = (ROOT / "scripts" / "steps" / "11_01_congruence_measures_ca2.py").read_text(encoding="utf-8")
    assert '"dev"' not in src and "load_truth" not in src
    t = pd.read_csv(TABLES / "congruence_measures_ca2.csv")
    assert set(t["part"]) == {"fit", "valid"} and t.groupby(["part", "clicks"]).size().eq(5).all()
    sh = t[t["clicks"].str.startswith("shuffled")]
    assert (sh["dz"].abs() < 0.02).all() and ((sh["within_impression_auc"] - 0.5).abs() < 0.005).all() and not sh["significant_both"].any()


def test_segments_all_pairs_are_validation_only_and_labels_match():
    src = (ROOT / "scripts" / "steps" / "11_02_segments_all_pairs.py").read_text(encoding="utf-8")
    assert '"dev"' not in src and "__dev" not in src
    t = pd.read_csv(TABLES / "segments_all_pairs_valid.csv")
    assert set(t["part"]) == {"valid"} and set(t["approach"]) == {"Meaning", "LightGBM", "Neural"}
    assert (t["p_holm"] >= t["p"] - 1e-12).all()
    d = pd.read_csv(chart_data("gain_by_segment_all_pairs"), dtype={"label": str})
    assert (d["gain"].map(lambda x: f"{x:+.3f}") == d["label"]).all()
