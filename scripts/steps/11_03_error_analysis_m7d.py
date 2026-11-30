"""Error-analysis examples for the final neural pair: Neural + emotion (M7d) against Neural (M6), on VALIDATION (14 Nov) only (D122).

The same recipe as the LightGBM error analysis (scripts/steps/08_02_regime_analysis.error_analysis), from saved validation files: per impression with
at least 10 candidates, AUC of M7d minus AUC of M6; the 10 largest gains and the 10 largest losses; for each the first clicked headline, its
category and two strongest emotions, the reader's profile summary (two strongest emotions of the last-50 profile, known history items,
consistency), the personal match of the clicked article and its rank in the list, and where each model put the clicked article.

Reads:  results/per_impression/{M6_nrms,M7d_nrms_emotion_fusion}__valid.parquet, results/scores/<same>__valid.parquet; data/processed (valid).
Writes: results/tables/error_analysis_m7d_valid.csv; a new section at the end of docs/results/error_analysis_final.md (replaced on a rerun).
Run:    python scripts/steps/11_03_error_analysis_m7d.py
"""
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.ranking.behaviour import history_consistency, window_profiles
from src.ranking.behaviour_runs import emotion_score, load_context
from src.config import GO_PCT_COLUMNS, PROCESSED, RESULTS, ROOT, TABLES

TWIN, EMO = "M6_nrms", "M7d_nrms_emotion_fusion"
EMOTIONS = [c.replace("go_pct_", "") for c in GO_PCT_COLUMNS]
START = "## Neural pair on validation: Neural + emotion (M7d) against Neural (M6)"


def top2(v):
    j = np.argsort(-v)[:2]
    return ", ".join(f"{EMOTIONS[k]} {v[k]:.2f}" for k in j)


def analyse():
    ctx = load_context("valid", with_m2=False)
    a = pd.read_parquet(RESULTS / "per_impression" / f"{TWIN}__valid.parquet")
    b = pd.read_parquet(RESULTS / "per_impression" / f"{EMO}__valid.parquet")
    d = a[["imp_key", "auc"]].merge(b[["imp_key", "auc"]], on="imp_key", suffixes=("_twin", "_emotion"), validate="one_to_one")
    d["gain"] = d["auc_emotion"] - d["auc_twin"]
    size = ctx.truth.groupby("imp_key", sort=False).size()
    d = d[d["imp_key"].map(size) >= 10].dropna(subset=["gain"])
    pick = pd.concat([d.nlargest(10, "gain").assign(kind="helped"), d.nsmallest(10, "gain").assign(kind="hurt")], ignore_index=True)
    news = pd.read_parquet(PROCESSED / "news.parquet", columns=["news_id", "category", "title"]).set_index("news_id")
    keys = pd.MultiIndex.from_frame(ctx.truth[["imp_key", "news_id"]])
    sc = {m: pd.read_parquet(RESULTS / "scores" / f"{m}__valid.parquet").set_index(["imp_key", "news_id"])["score"].reindex(keys).to_numpy()
          for m in (TWIN, EMO)}
    pm = emotion_score(ctx, 50, 0.9)
    prof, used = window_profiles(ctx.hist_rows, ctx.vectors, 50, 0.9)
    pair, _ = history_consistency(ctx.hist_rows, ctx.vectors)
    t = ctx.truth.assign(s_twin=sc[TWIN], s_emo=sc[EMO], pm=pm, row=np.arange(len(ctx.truth)))
    for col, src in (("rank_twin", "s_twin"), ("rank_emo", "s_emo"), ("pm_rank", "pm")):
        t[col] = t.groupby("imp_key")[src].rank(ascending=False, method="first")
    prof_row = ctx.imps.set_index("imp_key")["prof_row"]
    out = []
    for _, r in pick.iterrows():
        c = t[(t["imp_key"] == r["imp_key"]) & (t["label"] == 1)].sort_values("position").iloc[0]
        pr = int(prof_row[r["imp_key"]])
        out.append({"kind": r["kind"], "imp_key": r["imp_key"], "candidates": int(size[r["imp_key"]]),
                    "clicks": int(t.loc[t["imp_key"] == r["imp_key"], "label"].sum()), "auc_twin": r["auc_twin"], "auc_emotion": r["auc_emotion"],
                    "gain": r["gain"], "headline": str(news.loc[c["news_id"], "title"]), "category": str(news.loc[c["news_id"], "category"]),
                    "article_emotions": top2(ctx.vectors[ctx.item_idx[int(c["row"])]]),
                    "reader_profile": top2(prof[pr]) if used[pr] else "no history (corpus mean)", "history_items": int(used[pr]),
                    "consistency": float(pair[pr]), "personal_match": float(c["pm"]), "personal_match_rank": int(c["pm_rank"]),
                    "rank_twin": int(c["rank_twin"]), "rank_emotion": int(c["rank_emo"])})
    e = pd.DataFrame(out)
    e.to_csv(TABLES / "error_analysis_m7d_valid.csv", index=False)
    return e, d["gain"].to_numpy()


def section(e, g):
    def table(k):
        x = e[e["kind"] == k]
        lines = ["| # | Clicked headline | Category | Article emotions | Reader profile (history items, consistency) | Personal match (rank in list) | Rank Neural -> Neural + emotion | AUC gain |",
                 "|---|---|---|---|---|---|---|---|"]
        for i, (_, r) in enumerate(x.iterrows(), 1):
            cons = "n/a" if not np.isfinite(r["consistency"]) else f"{r['consistency']:.2f}"
            lines.append(f"| {i} | {r['headline'].replace('|', '/')} | {r['category']} | {r['article_emotions']} | {r['reader_profile']} "
                         f"({r['history_items']}, {cons}) | {r['personal_match']:+.3f} ({r['personal_match_rank']} of {r['candidates']}) | "
                         f"{r['rank_twin']} -> {r['rank_emotion']} | {r['gain']:+.3f} |")
        return "\n".join(lines)
    h, u = e[e["kind"] == "helped"], e[e["kind"] == "hurt"]
    return f"""{START}

Validation day (14 Nov), saved validation predictions; the test day is not used (D122). Impressions with at least 10 candidates
({len(g):,}). Per impression: AUC of M7d minus AUC of M6. Median gain {np.median(g):+.4f}; {(g > 0).mean():.1%} of impressions improve,
{(g < 0).mean():.1%} get worse, {(g == 0).mean():.1%} unchanged. M7d re-ranks M6's list with the personal emotion match (how much closer an
article is to the reader's last-50-click emotion profile than to the average profile), so the examples show what that match adds.
Reader profile = the two strongest emotions of the reader's history profile (percentiles, 0-1).

**Summary (from the table below).** In the 10 largest wins the clicked article had a median personal-match rank of
{h['personal_match_rank'].median():g} and moved from a median rank of {h['rank_twin'].median():g} to {h['rank_emotion'].median():g};
in the 10 largest losses its median personal-match rank was {u['personal_match_rank'].median():g} and it moved from
{u['rank_twin'].median():g} to {u['rank_emotion'].median():g}. Emotion helps when the clicked article fits the reader's emotional history
and hurts when the reader clicks against it, as for the LightGBM pair above.

### 10 impressions where emotion helped most
{table("helped")}

### 10 impressions where emotion hurt most
{table("hurt")}

Table: `results/tables/error_analysis_m7d_valid.csv` (`scripts/steps/11_03_error_analysis_m7d.py`).
"""


def main():
    e, g = analyse()
    path = ROOT / "docs" / "results" / "error_analysis_final.md"
    raw = path.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    text = text.split("\n" + START, 1)[0].rstrip("\n")
    text = text + "\n\n" + section(e, g)
    path.write_bytes(text.replace("\n", eol).encode("utf-8"))
    print(e[["kind", "gain", "rank_twin", "rank_emotion", "personal_match_rank", "headline"]].to_string(index=False))


if __name__ == "__main__":
    main()
