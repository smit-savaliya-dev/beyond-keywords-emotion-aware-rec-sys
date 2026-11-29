"""Live demo for the presentation, from SAVED files only (no model is run, the test day is never read). Each command takes a few seconds.

  python scripts/demo.py table                 the final 10 models x 8 metrics (test day, standard setting), with display names
  python scripts/demo.py impression <imp_key>  one VALIDATION impression: the candidates, the reader's emotion profile, the neural score (M6),
                                               the personal emotion match, the Neural + emotion score (M7d) and the clicked article's rank
                                               before and after
  python scripts/demo.py headline <news_id>    one article: title, category, its saved emotion scores (8 emotions, percentile 0-1) and label

Reads:  results/tables/final_metrics_all_models.csv; data/processed behaviors / impressions (valid only), news, news_emotion_features_v2,
        news_emotion_labels_variants; results/scores/{M6_nrms,M7d_nrms_emotion_fusion}__valid.parquet. Writes nothing.
Examples: docs/demo_script.md.
"""
import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.behaviour import personal_match, window_profiles
from src.config import GO_PCT_COLUMNS, PROCESSED, RESULTS, TABLES
from src.terminal_summary import final_lines

EMOTIONS = [c.replace("go_pct_", "") for c in GO_PCT_COLUMNS]
TWIN, EMO = "M6_nrms", "M7d_nrms_emotion_fusion"


def table_lines():
    return final_lines(TABLES)


def emotions():
    f = pd.read_parquet(PROCESSED / "news_emotion_features_v2.parquet", columns=["news_id", *GO_PCT_COLUMNS])
    return pd.Index(f["news_id"].astype(str)), f[GO_PCT_COLUMNS].to_numpy(np.float64)


def top_emotions(v, n=3):
    return ", ".join(f"{EMOTIONS[j]} {v[j]:.2f}" for j in np.argsort(-v)[:n])


def impression_lines(imp_key):
    beh = pd.read_parquet(PROCESSED / "behaviors.parquet", columns=["imp_key", "part", "user_id", "history"],
                          filters=[("imp_key", "==", imp_key)])
    if beh.empty or str(beh["part"].iloc[0]) != "valid":
        raise SystemExit(f"{imp_key} is not a validation impression (the demo never reads the test day)")
    cand = pd.read_parquet(PROCESSED / "impressions.parquet", columns=["imp_key", "news_id", "label", "position"],
                           filters=[("imp_key", "==", imp_key)]).sort_values("position")
    cand["news_id"] = cand["news_id"].astype(str)
    index, vec = emotions()
    hist = index.get_indexer(pd.Index(np.asarray(beh["history"].iloc[0], dtype=str)))
    prof, used = window_profiles([hist], vec, 50, 0.9)
    item = index.get_indexer(cand["news_id"])
    cand["personal_match"] = personal_match(np.zeros(len(cand), dtype=int), item, prof, vec)
    for name, code in (("neural", TWIN), ("neural_emotion", EMO)):
        sc = pd.read_parquet(RESULTS / "scores" / f"{code}__valid.parquet", filters=[("imp_key", "==", imp_key)])
        cand[name] = cand["news_id"].map(sc.set_index(sc["news_id"].astype(str))["score"])
        cand[f"rank_{name}"] = cand[name].rank(ascending=False, method="first").astype(int)
    news = pd.read_parquet(PROCESSED / "news.parquet", columns=["news_id", "category", "title"]).set_index("news_id")
    cand["title"] = cand["news_id"].map(news["title"]).fillna("")
    cand["category"] = cand["news_id"].map(news["category"]).fillna("")
    out = [f"Validation impression {imp_key} (14 Nov), {len(cand)} candidates, {int(cand['label'].sum())} clicked",
           f"Reader: {int(used[0])} known history clicks; emotion profile (last 50, recency-weighted): "
           + (top_emotions(prof[0]) if used[0] else "no history, corpus mean"),
           "", f"{'rank':>4} {'was':>4}  {'click':5} {'personal match':>14} {'neural':>8} {'neural+emo':>10}  category       headline"]
    for _, r in cand.sort_values("rank_neural_emotion").iterrows():
        out.append(f"{r['rank_neural_emotion']:>4} {r['rank_neural']:>4}  {'  *  ' if r['label'] else '     '} {r['personal_match']:>+14.3f} "
                   f"{r['neural']:>8.3f} {r['neural_emotion']:>10.3f}  {r['category'][:13]:<13}  {r['title'][:60]}")
    c = cand[cand["label"] == 1]
    moves = ", ".join(f"{a} -> {b}" for a, b in zip(c["rank_neural"], c["rank_neural_emotion"]))
    out += ["", f"Clicked article rank, Neural (M6) -> Neural + emotion (M7d): {moves}",
            "rank = position under Neural + emotion, was = position under Neural; scores are the saved validation scores"]
    return out


def headline_lines(news_id):
    news = pd.read_parquet(PROCESSED / "news.parquet", columns=["news_id", "category", "title"]).set_index("news_id")
    if news_id not in news.index:
        raise SystemExit(f"unknown news id {news_id}")
    index, vec = emotions()
    v = vec[index.get_loc(news_id)]
    lab = pd.read_parquet(PROCESSED / "news_emotion_labels_variants.parquet", columns=["news_id", "label_v2b"]).set_index("news_id")["label_v2b"]
    out = [f"{news_id}: {news.loc[news_id, 'title']}", f"category: {news.loc[news_id, 'category']}; reporting label (v2b): {lab.get(news_id, 'n/a')}",
           "", "Emotion scores (GoEmotions, percentile among all 65,238 articles, 0-1):"]
    out += [f"  {e:<12} {x:5.2f}  " + "#" * int(round(20 * x)) for e, x in sorted(zip(EMOTIONS, v), key=lambda p: -p[1])]
    return out


def main(argv):
    if not argv or argv[0] not in ("table", "impression", "headline") or (argv[0] != "table" and len(argv) < 2):
        raise SystemExit(__doc__)
    lines = table_lines() if argv[0] == "table" else impression_lines(argv[1]) if argv[0] == "impression" else headline_lines(argv[1])
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
