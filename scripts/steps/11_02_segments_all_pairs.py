"""Where does emotion help? Segment breakdown of the emotion gain for the three model pairs, on VALIDATION (14 Nov) only. Exploratory (D121).

Pairs: Meaning match vs Meaning + emotion (M2 vs M3b+), LightGBM vs LightGBM + emotion (M4v6_R1 vs M5v6_R1, its frozen candidate F3 on valid),
Neural vs Neural + emotion (M6 vs M7d). Gain = per-impression AUC of the emotion model minus its twin, from the saved per-impression
validation files (src.evaluation.evaluate); per group: mean gain, 95% CI by user bootstrap, paired t-test p, dz (src.evaluation.subgroups.group_gains); Holm within
each pair x breakdown. Groups below 500 impressions are kept and flagged "small".

Breakdowns (per impression): reader consistency tertile (cut-offs fixed on fit, behaviour_e1_meta.json), clicked category (top categories by
fit clicks), known history items (0, 1-5, 6-20, 21+), readers with / without history, the clicked article's dominant emotion (v2b label of the
first clicked article).

Reads:  results/per_impression/<model>__valid.parquet; data/processed behaviors / impressions (valid), news, labels, emotion features.
Writes: results/tables/segments_all_pairs_valid.csv; results/figures/4_analysis/gain_by_segment_all_pairs.png (+ CSV in results/figure_data/).
Run:    python scripts/steps/11_02_segments_all_pairs.py [--figure]
"""
import json
import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.utils import plot_style as ps
from src.ranking.behaviour import assign_tertile, history_consistency, window_profiles
from src.ranking.behaviour_runs import load_context
from src.config import FIGURES, PROCESSED, RESULTS, TABLES
from src.utils.run_registry import load_rows
from src.evaluation.stats import holm
from src.evaluation.subgroups import group_gains
from src.evaluation.where_it_helps import clicked_category, history_bin, top_categories

PAIRS = [("Meaning", "M2_sbert", "M3b_plus"), ("LightGBM", "M4v6_R1", "M5v6_R1_F3"), ("Neural", "M6_nrms", "M7d_nrms_emotion_fusion")]
NAMES = {"Meaning": "Meaning + emotion vs Meaning match", "LightGBM": "LightGBM + emotion vs LightGBM", "Neural": "Neural + emotion vs Neural"}
ORDER = {"consistency tertile": ["low", "mid", "high", "no_history"], "known history items": ["0", "1-5", "6-20", "21+"],
         "history": ["no history", "has history"]}
OUT = FIGURES / "4_analysis"


def segments():
    ctx = load_context("valid", with_m2=False)
    idx, r = ctx.imps["imp_key"].to_numpy(), ctx.imps["prof_row"].to_numpy()
    cuts = json.loads((TABLES / "behaviour_e1_meta.json").read_text(encoding="utf-8"))["cuts_fit"]
    pair, _ = history_consistency(ctx.hist_rows, ctx.vectors)
    _, used = window_profiles(ctx.hist_rows, ctx.vectors, 50, 0.9)
    news = pd.read_parquet(PROCESSED / "news.parquet", columns=["news_id", "category"]).set_index("news_id")["category"].astype(str)
    fit_clicks = load_rows(PROCESSED, ["fit"], ["news_id", "label"])
    top = top_categories(fit_clicks.loc[fit_clicks["label"] == 1, "news_id"].astype(str).to_numpy(), news)
    lab = pd.read_parquet(PROCESSED / "news_emotion_labels_variants.parquet", columns=["news_id", "label_v2b"]).set_index("news_id")["label_v2b"].astype(str)
    first = ctx.truth[ctx.truth["label"] == 1].drop_duplicates("imp_key").set_index("imp_key")["news_id"]
    return ctx, {"consistency tertile": pd.Series(assign_tertile(pair[r], cuts), index=idx),
                 "clicked category": clicked_category(ctx.truth, news, top),
                 "known history items": pd.Series(history_bin(used[r]), index=idx),
                 "history": pd.Series(np.where(used[r] > 0, "has history", "no history"), index=idx),
                 "clicked article emotion": first.map(lab).fillna("unknown")}


def analyse():
    ctx, sp = segments()
    users = ctx.users_by_imp
    rows = []
    for app, a, b in PAIRS:
        pa = pd.read_parquet(RESULTS / "per_impression" / f"{a}__valid.parquet")
        pb = pd.read_parquet(RESULTS / "per_impression" / f"{b}__valid.parquet")
        for split, groups in sp.items():
            g = group_gains(pa, pb, groups, users, metrics=("auc",), name_a=a, name_b=b).assign(approach=app, pair=NAMES[app], breakdown=split)
            g["p_holm"] = holm(g["p"].to_numpy())
            rows.append(g)
    t = pd.concat(rows, ignore_index=True)
    t["significant_holm"] = t["p_holm"] < 0.05
    t["part"] = "valid"
    t["note"] = "exploratory; Holm within each pair x breakdown"
    t.to_csv(TABLES / "segments_all_pairs_valid.csv", index=False)
    print(t[["approach", "breakdown", "group", "impressions", "gain", "ci_low", "ci_high", "p_holm", "too_small"]].round(4).to_string(index=False))


def figure():
    t = pd.read_csv(TABLES / "segments_all_pairs_valid.csv")
    t["label"] = t["gain"].map(lambda x: f"{x:+.3f}")
    d = ps.write_csv(t[["approach", "pair", "breakdown", "group", "impressions", "gain", "ci_low", "ci_high", "p_holm", "significant_holm",
                        "too_small", "label"]], OUT / "gain_by_segment_all_pairs.csv")
    apps = [a for a, _, _ in PAIRS]
    panels = ["consistency tertile", "known history items", "history", "clicked category", "clicked article emotion"]
    titles = {"consistency tertile": "Reader consistency (fit tertiles)", "known history items": "Known history items",
              "history": "Readers with / without history", "clicked category": "Category of the clicked article",
              "clicked article emotion": "Dominant emotion of the clicked article"}
    n_sig = int(d["significant_holm"].sum())
    fig = ps.figure("Emotion helps most on sad, angry and fearful articles, least on joyful ones",
                    "What this shows: AUC gain of each emotion model over its twin on validation (14 Nov), by reader and article segment; bar = "
                    "mean gain, line = 95% CI (bootstrap by reader), grey = not significant after Holm within the pair and breakdown. Exploratory "
                    f"(not pre-declared). {n_sig} of {len(d)} cells significant; full table in segments_all_pairs_valid.csv.")
    pos = [(0.075, 0.575, 0.24, 0.245), (0.41, 0.575, 0.24, 0.245), (0.745, 0.575, 0.22, 0.245), (0.075, 0.2, 0.37, 0.28), (0.585, 0.2, 0.38, 0.28)]
    for (x0, y0, w, h), split in zip(pos, panels):
        ax = fig.add_axes([x0, y0, w, h])
        s = d[d["breakdown"] == split]
        lo, hi = min(float(s["ci_low"].min()), 0.0), float(s["ci_high"].max())
        span = hi - lo
        groups = ORDER.get(split) or sorted(s["group"].unique(), key=lambda g: -s[s["group"] == g]["impressions"].sum())
        groups = [g for g in groups if g in set(s["group"])]
        for gi, g in enumerate(groups):
            for ai, app in enumerate(apps):
                r = s[(s["group"] == g) & (s["approach"] == app)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = gi + (ai - 1) * 0.27
                col = ps.shade(app, True) if r["significant_holm"] else ps.NS_GREY
                ax.barh(y, r["gain"], height=0.25, color=col, zorder=2)
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=ps.INK, lw=1, zorder=3)
                tx = max(r["ci_high"], 0) + span * 0.015
                ax.text(tx, y, r["label"] + (" (small)" if r["too_small"] else ""), va="center", fontsize=9.5, color=ps.INK if r["significant_holm"] else ps.MUTED)
        ax.axvline(0, color=ps.MUTED, lw=1)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g.replace("_", " ") for g in groups], fontsize=11.5)
        ax.invert_yaxis()
        ax.set_xlim(lo - span * 0.08, hi + span * 0.45)
        ax.set_title(titles[split], fontsize=13.5, loc="left", weight="bold")
        ax.tick_params(axis="x", labelsize=10.5)
        ps.tidy(ax, grid="x")
        if split in ("clicked category", "clicked article emotion"):
            ax.set_xlabel("AUC gain over the twin (validation)", fontsize=12)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=ps.shade(a, True)) for a in apps] + [Patch(color=ps.NS_GREY)], [NAMES[a] for a in apps] + [f"{ps.NS} (Holm)"],
               loc="upper left", bbox_to_anchor=(0.03, 0.925), ncol=4, frameon=False, fontsize=13)
    ps.save(fig, OUT / "gain_by_segment_all_pairs.png")
    print("wrote gain_by_segment_all_pairs")


if __name__ == "__main__":
    if "--figure" not in sys.argv:
        analyse()
    figure()
