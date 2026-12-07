"""Week 10, task A (secondary result): Combined + emotion rebuilt with the final neural + emotion model (M7d).

B1d = w z(LightGBM + emotion) + (1 - w) z(Neural + emotion, M7d), z-scores within each impression, the same recipe as B0 / B1
(scripts/steps/07_04_blends.py). Main comparison: B1d vs B0_R1 at the SAME weight, B0_R1's valid-chosen w (v7_blends_choice.json). B1d at its own
best valid weight is reported too, labelled optimistic. No model is trained or rerun: only saved score files are blended.

Modes:
  python scripts/steps/09_02_combined_m7d.py            validation only (14 Nov): results/tables/combined_m7d_valid.csv, combined_m7d_valid_weights.csv
  python scripts/steps/09_02_combined_m7d.py --test     the ONE test-day read (15 Nov), allowed only after the freeze entry D111 is committed;
                                               writes combined_m7d_test.csv, the B1d score files, one new row in all_versions_full.csv
                                               and results/frozen/B1d_test_read.json (a second --test run refuses)
  python scripts/steps/09_02_combined_m7d.py --figure   the figure (results/figures/3_results/combined_m7d_comparison.png) from the saved CSVs only
"""
import argparse
import importlib
import json
import subprocess
import textwrap
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.utils import plot_style as ps
from src.config import FIGURES, FROZEN_DIR, RESULTS, ROOT, TABLES
from src.evaluation.evaluate import evaluate, load_truth
from src.evaluation.final_eval import load_users
from src.evaluation.stats import clustered_paired_test, holm

METRICS = ["auc", "mrr", "ndcg@5", "ndcg@10", "p@5", "r@10", "hr@5", "hr@10"]
GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
OUT = FIGURES / "3_results"                       # the chart; its numbers go to results/figure_data/3_results/
MARKER = FROZEN_DIR / "B1d_test_read.json"
FREEZE_ID = "D111"
LABEL = "secondary result, computed after the main results"
# parts of each blend: (tree, nrms); on valid M5v6_R1's scores are those of its frozen candidate F3 (D95)
PARTS = {"B0_R1": ("M4v6_R1", "M6_nrms"), "B1_R1_same_weight": ("M5v6_R1", "M7b_nrms_emotion_gated"),
         "B1d_R1_same_weight": ("M5v6_R1", "M7d_nrms_emotion_fusion"), "B1d_R1_own_weight": ("M5v6_R1", "M7d_nrms_emotion_fusion")}
VALID_SOURCE = {"M5v6_R1": "M5v6_R1_F3"}
NAMES = {"B0_R1": "Combined ranker", "B1_R1_same_weight": "Combined + emotion (in the main results)",
         "B1d_R1_same_weight": "Combined + emotion (with final neural + emotion)",
         "B1d_R1_own_weight": "Combined + emotion (with final neural + emotion), own weight (optimistic)"}
COMPARE = [("B0_R1", "B1d_R1_same_weight", "main"), ("B1_R1_same_weight", "B1d_R1_same_weight", "new vs main-results version"),
           ("B0_R1", "B1_R1_same_weight", "main-results version"), ("B0_R1", "B1d_R1_own_weight", "optimistic: own weight")]


def b0_weight():
    return float(json.loads((TABLES / "v7_blends_choice.json").read_text(encoding="utf-8"))["B0_R1_w"])


def zparts(part, truth):
    bl = importlib.import_module("07_04_blends")
    imp = truth["imp_key"].to_numpy()
    codes = {c for pair in PARTS.values() for c in pair}
    return {c: bl.zscore(imp, bl.scores(VALID_SOURCE.get(c, c) if part == "valid" else c, part, truth)) for c in codes}


def blend(truth, z, code, w):
    tree, nrms = PARTS[code]
    return truth[["imp_key", "news_id"]].assign(score=w * z[tree] + (1 - w) * z[nrms])


def own_weight(truth, z):
    """B1d's best valid weight, same grid and tie-break as 07_04_blends (highest AUC, then closest to 0.5)."""
    rows = []
    for w in GRID:
        s = evaluate(truth, blend(truth, z, "B1d_R1_own_weight", w))[1]
        rows.append({"w_tree": w, "valid_auc": float(s["auc"]), "valid_ndcg@10": float(s["ndcg@10"])})
    curve = pd.DataFrame(rows)
    best = max(rows, key=lambda r: (r["valid_auc"], -abs(r["w_tree"] - 0.5)))["w_tree"]
    return best, curve


def table(part, per, weights, users, holm_note):
    rows = []
    for a, b, role in COMPARE:
        m = per[a].merge(per[b], on="imp_key", suffixes=("_a", "_b"), validate="one_to_one")
        g = m["imp_key"].map(users).to_numpy()
        assert not pd.isna(g).any()
        block = []
        for k in METRICS:
            t = clustered_paired_test(m[f"{k}_a"], m[f"{k}_b"], g)
            block.append({"part": part, "comparison": role, "model_a": a, "model_b": b, "name_a": NAMES[a], "name_b": NAMES[b],
                          "w_tree_a": weights[a], "w_tree_b": weights[b], "metric": k, "impressions": t["n"], "users": t["clusters"],
                          "value_a": t["mean_a"], "value_b": t["mean_b"], "gain": t["mean_diff"], "ci_low": t["ci_low"],
                          "ci_high": t["ci_high"], "p": t["p"], "dz": t["dz"]})
        p = holm([r["p"] for r in block])
        for r, ph in zip(block, p):
            r.update(p_holm=float(ph), significant_holm=bool(ph < 0.05), holm_family=holm_note, label=LABEL if part == "dev" else "validation")
        rows += block
    return pd.DataFrame(rows)


def validation():
    w0 = b0_weight()
    truth = load_truth("valid")
    z = zparts("valid", truth)
    w_own, curve = own_weight(truth, z)
    weights = {"B0_R1": w0, "B1_R1_same_weight": w0, "B1d_R1_same_weight": w0, "B1d_R1_own_weight": w_own}
    per = {code: evaluate(truth, blend(truth, z, code, w))[0] for code, w in weights.items()}
    saved = pd.read_parquet(RESULTS / "per_impression" / "B0_R1__valid.parquet")
    assert np.allclose(per["B0_R1"]["auc"].to_numpy(), saved["auc"].to_numpy(), atol=1e-12, equal_nan=True), "rebuilt B0_R1 differs"
    out = table("valid", per, weights, load_users("valid"), "8 metrics of this comparison")
    out.to_csv(TABLES / "combined_m7d_valid.csv", index=False)
    curve.assign(chosen=curve["w_tree"] == w_own, b0_weight=w0).to_csv(TABLES / "combined_m7d_valid_weights.csv", index=False)
    show(out)
    print("B0_R1 weight", w0, "| B1d own best valid weight", w_own)


def freeze_committed():
    """D111 must be in docs/decisions.md and committed (no uncommitted change to the file)."""
    text = (ROOT / "results" / "decisions.md").read_text(encoding="utf-8")
    assert f"| {FREEZE_ID} |" in text, f"freeze entry {FREEZE_ID} missing from docs/decisions.md"
    dirty = subprocess.run(["git", "status", "--porcelain", "results/decisions.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert not dirty, "docs/decisions.md has uncommitted changes: commit the freeze first"
    head = subprocess.run(["git", "log", "-1", "--format=%H", "--", "results/decisions.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert head, "no commit of docs/decisions.md"
    return head


def test_day():
    assert not MARKER.exists(), f"the test day was already read for task A ({MARKER}); it is read once only"
    freeze = freeze_committed()
    v = pd.read_csv(TABLES / "combined_m7d_valid.csv")
    weights = dict(zip(v["model_a"], v["w_tree_a"])) | dict(zip(v["model_b"], v["w_tree_b"]))
    MARKER.write_text(json.dumps({"read_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "freeze_commit": freeze,
                                  "weights": weights}, indent=2), encoding="utf-8")
    truth = load_truth("dev")
    z = zparts("dev", truth)
    per, scores = {}, {}
    for code, w in weights.items():
        scores[code] = blend(truth, z, code, w)
        per[code] = evaluate(truth, scores[code])[0]
    saved = pd.read_parquet(RESULTS / "per_impression" / "B0_R1__dev.parquet")
    assert np.allclose(per["B0_R1"]["auc"].to_numpy(), saved["auc"].to_numpy(), atol=1e-12, equal_nan=True), "rebuilt B0_R1 differs"
    main = pd.read_csv(TABLES / "final_metrics_all_models.csv").set_index("model")
    for k in METRICS:                                   # the main-results Combined + emotion is reproduced exactly
        assert abs(per["B1_R1_same_weight"][k].mean() - main.loc["B1_R1_same_weight", k]) < 1e-12, k
    out = table("dev", per, weights, load_users("dev"), "8 metrics of this comparison")
    out.to_csv(TABLES / "combined_m7d_test.csv", index=False)
    for code in ("B1d_R1_same_weight", "B1d_R1_own_weight"):     # saved for task C (diversity), new files only
        scores[code].to_parquet(RESULTS / "scores" / f"{code}__dev.parquet", index=False)
    vt = load_truth("valid")
    vz = zparts("valid", vt)
    for code in ("B1d_R1_same_weight", "B1d_R1_own_weight"):
        blend(vt, vz, code, weights[code]).to_parquet(RESULTS / "scores" / f"{code}__valid.parquet", index=False)
    add_version_row(v, out)
    show(out)


def add_version_row(v, t):
    """One NEW row appended to all_versions_full.csv; the existing bytes are kept as they are."""
    path = TABLES / "all_versions_full.csv"
    raw = path.read_bytes()
    assert b"B1d_R1_same_weight" not in raw, "row already added"
    cols = pd.read_csv(path, nrows=0).columns.tolist()

    def val(df, k):
        r = df[(df["comparison"] == "main") & (df["metric"] == k)]
        return float(r["value_b"].iloc[0])
    row = {"model": "B1d_R1_same_weight", "display_name_if_shown": "", "approach": "Combined", "setting": "Standard", "emotion": True,
           "role": f"week 10 {LABEL}", "shown_in_figures": False, "chosen_on_valid": False, "valid_auc": val(v, "auc"),
           "valid_ndcg@10": val(v, "ndcg@10"), "valid_mrr": val(v, "mrr"), "dev_auc": val(t, "auc"), "dev_ndcg@10": val(t, "ndcg@10"),
           "dev_mrr": val(t, "mrr")}
    assert list(row) == cols, cols
    eol = b"\r\n" if raw.endswith(b"\r\n") else b"\n"
    line = pd.DataFrame([row]).to_csv(index=False, header=False, lineterminator="\n").strip().encode()
    path.write_bytes(raw + line + eol)


def show(df):
    d = df[df["metric"].isin(["auc", "ndcg@10"])]
    print(d[["part", "comparison", "metric", "value_a", "value_b", "gain", "ci_low", "ci_high", "p", "p_holm", "dz"]].to_string(index=False))


# ---------------------------------------------------------------------------------------------------------------------------- figure
def figure():
    v, t = pd.read_csv(TABLES / "combined_m7d_valid.csv"), pd.read_csv(TABLES / "combined_m7d_test.csv")
    both = pd.concat([v, t], ignore_index=True)
    models = ["B0_R1", "B1_R1_same_weight", "B1d_R1_same_weight"]
    short = {"B0_R1": "ranker", "B1_R1_same_weight": "main", "B1d_R1_same_weight": "new"}
    rows = []
    for part in ("valid", "dev"):
        for k in ("auc", "ndcg@10"):
            d = both[(both["part"] == part) & (both["metric"] == k)]
            base = d[d["comparison"] == "main"].iloc[0]
            rows.append({"part": part, "metric": k, "model": "B0_R1", "value": base["value_a"], "gain": np.nan, "ci_low": np.nan,
                         "ci_high": np.nan, "p_holm": np.nan, "significant_holm": True})
            for code, comp in (("B1_R1_same_weight", "main-results version"), ("B1d_R1_same_weight", "main")):
                r = d[d["comparison"] == comp].iloc[0]
                rows.append({"part": part, "metric": k, "model": code, "value": r["value_b"], "gain": r["gain"], "ci_low": r["ci_low"],
                             "ci_high": r["ci_high"], "p_holm": r["p_holm"], "significant_holm": bool(r["significant_holm"])})
    p = pd.DataFrame(rows)
    p["name"] = p["model"].map(NAMES)
    p["label"] = p["value"].map(lambda x: f"{x:.4f}")
    p["gain_label"] = [("" if np.isnan(g) else f"{g:+.4f}" + ("" if s else f" ({ps.NS})")) for g, s in zip(p["gain"], p["significant_holm"])]
    OUT.mkdir(parents=True, exist_ok=True)
    p = ps.write_csv(p, OUT / "combined_m7d_comparison.csv")
    tm = t[(t["comparison"] == "main") & (t["metric"] == "auc")].iloc[0]
    better_old = t[(t["comparison"] == "new vs main-results version") & (t["metric"] == "auc")].iloc[0]
    verdict = ("beats" if tm["significant_holm"] and tm["gain"] > 0 else "does not clearly beat")
    title = f"Combined + emotion with the final neural part {verdict} the ranker"
    if len(title) > 74:
        title = f"Final neural + emotion in the blend: {'a significant' if verdict == 'beats' else 'no clear'} gain over the ranker"
    cap = (f"What this shows: AUC and nDCG@10 of the Combined ranker and two Combined + emotion blends, all at the ranker's weight "
           f"(w = {tm['w_tree_a']:.1f}), on validation (14 Nov) and the test day (15 Nov); error bar = 95% CI of the gain over the ranker "
           f"(by user). Take-away: {LABEL}; test-day AUC gain {tm['gain']:+.4f} vs the ranker, {better_old['gain']:+.4f} vs the main-results "
           f"version.")
    fig = ps.figure(title, cap)
    shades = {"B0_R1": ps.shade("Combined", False), "B1_R1_same_weight": ps.shade("Combined", True), "B1d_R1_same_weight": ps.shade("Combined", True)}
    hatch = {"B0_R1": None, "B1_R1_same_weight": "//", "B1d_R1_same_weight": None}
    for i, (k, axis) in enumerate((("auc", "AUC: chance a clicked article ranks above a non-clicked one"),
                                   ("ndcg@10", "nDCG@10: quality of the top-10 order (1 = perfect)"))):
        ax = fig.add_axes([0.085 + i * 0.5, 0.24, 0.39, 0.5])
        d = p[p["metric"] == k]
        lo = float(np.floor(d["value"].min() * 0.985 / 0.01) * 0.01)
        hi = float((d["value"] + (d["ci_high"] - d["gain"]).fillna(0)).max()) + (float(d["value"].max()) - lo) * 0.42
        for j, part in enumerate(("valid", "dev")):
            for m_i, code in enumerate(models):
                r = d[(d["part"] == part) & (d["model"] == code)].iloc[0]
                x = j * 4.2 + m_i * 1.1
                col = shades[code] if r["significant_holm"] else ps.NS_GREY
                ax.bar(x, r["value"], width=0.86, color=col, hatch=hatch[code], edgecolor="white", linewidth=2, zorder=2)
                top = r["value"] + (0 if code == "B0_R1" else r["ci_high"] - r["gain"])
                ax.text(x, top + (hi - lo) * 0.012, r["label"], ha="center", va="bottom", fontsize=13, zorder=4)
                if code != "B0_R1":
                    ax.errorbar(x, r["value"], yerr=[[r["gain"] - r["ci_low"]], [r["ci_high"] - r["gain"]]], color=ps.INK, capsize=5,
                                lw=1.6, zorder=3)
                    ax.text(x, top + (hi - lo) * 0.075, r["gain_label"].replace(" (", "\n("), ha="center", va="bottom",
                            fontsize=12.5, color=ps.INK if r["significant_holm"] else ps.MUTED,
                            weight="bold" if r["significant_holm"] else "normal", zorder=4)
        ax.set_xticks([j * 4.2 + m * 1.1 for j in range(2) for m in range(3)])
        ax.set_xticklabels([short[c] for c in models] * 2, fontsize=13)
        for j, part in enumerate(("Validation (14 Nov)", "Test day (15 Nov)")):
            ax.text(j * 4.2 + 1.1, -0.1, part, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=15, weight="bold")
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.7, 7.1)
        ax.set_ylabel(textwrap.fill(axis, 36), fontsize=14)
        ax.set_title(f"{'AUC' if k == 'auc' else 'nDCG@10'} (axis starts at {lo:.2f}); bold = gain over the ranker", fontsize=13.5,
                     loc="left", color=ps.MUTED)
        ps.tidy(ax)
    from matplotlib.patches import Patch
    fig.text(0.035, 0.815, "Bar names: ranker = Combined ranker;  main = Combined + emotion in the main results;  new = with the final neural + emotion", ha="left",
             fontsize=12.5, color=ps.MUTED)
    fig.legend([Patch(color=shades["B0_R1"]), Patch(facecolor=shades["B1_R1_same_weight"], hatch="//", edgecolor="white"),
                Patch(color=shades["B1d_R1_same_weight"]), Patch(color=ps.NS_GREY)],
               ["Combined ranker (without emotion)", "Combined + emotion, in the main results (earlier neural + emotion)",
                "Combined + emotion with the final neural + emotion (new)", ps.NS + " (Holm)"],
               loc="upper left", bbox_to_anchor=(0.03, 0.915), ncol=2, frameon=False, fontsize=13.5)
    ps.save(fig, OUT / "combined_m7d_comparison.png")
    for code in ("B1_R1_same_weight", "B1d_R1_same_weight"):
        assert (p[p["model"] == code]["value"].map(lambda x: f"{x:.4f}") == p[p["model"] == code]["label"]).all()
    print("wrote", OUT / "combined_m7d_comparison.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--figure", action="store_true")
    a = ap.parse_args()
    if a.test:
        test_day()
    elif a.figure:
        figure()
    else:
        validation()
