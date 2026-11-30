"""CA2 congruence measures not evaluated before: dominant-emotion match and per-class affinity, as single click signals (D120).

Fit (9-13 Nov) and validation (14 Nov) only; the test day is never loaded. Same method as the existing signals (scripts/steps/03_02_congruence.py,
src/evaluation/click_signal.py): per impression the clicked-minus-unclicked difference of the signal, one-sample t-test and dz, Holm across the signals
of a part, a user-level t-test; plus the within-impression AUC of the signal alone (src.evaluation.subgroups.fast_metrics, ties count one half as in the
harness) and a shuffled-click control (clicks permuted within impressions, src.evaluation.click_signal.permute_within_groups).

Signals per candidate (reader = last 50 known history clicks; readers with an empty history are excluded and counted):
  dominant_match            1 if the article's v2b label equals the reader's dominant label (most frequent label of the history; ties alphabetical)
  dominant_match_personal   dominant_match minus 1[article label == the corpus's most frequent label] (corpus-profile control, as *_personal)
  class_affinity            share of the reader's history clicks with the same v2b label as the article (0-1)
  class_affinity_personal   class_affinity minus the corpus share of that label
  cosine_personal           the existing main measure for reference: cos(article, profile) - cos(article, corpus mean), go_pct, last 50, decay 0.9

Reads:  data/processed behaviors / impressions (fit, valid), news_emotion_features_v2 (go_pct), news_emotion_labels_variants (label_v2b).
Writes: results/tables/congruence_measures_ca2.csv.
Run:    python scripts/steps/11_01_congruence_measures_ca2.py
"""
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.ranking.behaviour import personal_match, window_profiles
from src.ranking.behaviour_runs import load_context
from src.evaluation.click_signal import permute_within_groups, signal_table
from src.config import PROCESSED, SEED, TABLES
from src.evaluation.subgroups import fast_metrics

PARTS = ("fit", "valid")                         # never the test day
WINDOW = 50
SIGNALS = ["dominant_match", "dominant_match_personal", "class_affinity", "class_affinity_personal", "cosine_personal"]


def history_labels(hist_rows, labels):
    """Per profile row: (dominant label or None, {label: share}) over the last WINDOW known history items."""
    dom, shares = [], []
    for h in hist_rows:
        h = np.asarray(h, dtype=np.int64)
        h = h[h >= 0][-WINDOW:]
        if len(h) == 0:
            dom.append(None)
            shares.append({})
            continue
        v, c = np.unique(labels[h], return_counts=True)
        dom.append(v[np.argmax(c)])                  # np.unique sorts, so ties go to the alphabetically first label
        shares.append(dict(zip(v, c / len(h))))
    return np.array(dom, dtype=object), shares


def signals(part, lab):
    assert part in PARTS
    ctx = load_context(part, with_m2=False)
    labels = lab.reindex(ctx.news_ids).fillna("neutral").to_numpy()
    dom, shares = history_labels(ctx.hist_rows, labels)
    has = np.array([d is not None for d in dom])
    item_lab = labels[ctx.item_idx]
    corpus = pd.Series(labels).value_counts(normalize=True)
    reader_dom = dom[ctx.groups]
    keep = has[ctx.groups]
    match = (item_lab == reader_dom).astype(float)
    aff = np.array([shares[g].get(a, 0.0) for g, a in zip(ctx.groups, item_lab)])
    prof, _ = window_profiles(ctx.hist_rows, ctx.vectors, WINDOW, 0.9)
    vals = {"dominant_match": match, "dominant_match_personal": match - (item_lab == corpus.index[0]).astype(float),
            "class_affinity": aff, "class_affinity_personal": aff - corpus.reindex(item_lab).to_numpy(),
            "cosine_personal": personal_match(ctx.groups, ctx.item_idx, prof, ctx.vectors)}
    truth = ctx.truth
    users = ctx.imps["user_id"].to_numpy()
    empty = {"readers_empty_history": int(pd.unique(users[~has[ctx.imps["prof_row"].to_numpy()]]).size),
             "rows_empty_history": int((~keep).sum())}
    return ctx, truth, {k: v[keep] for k, v in vals.items()}, keep, users, empty, corpus.index[0]


def run_part(part, lab):
    ctx, truth, vals, keep, users, empty, corpus_dom = signals(part, lab)
    imp = ctx.imp_codes[keep]
    keys = truth["imp_key"].to_numpy()[keep]
    y = truth["label"].to_numpy()[keep]
    y_shuf = permute_within_groups(imp, y, SEED)
    rows = []
    for name, yy in (("real clicks", y), ("shuffled clicks (control)", y_shuf)):
        t = signal_table(imp, yy, vals, group_users=users)        # Holm across the signals of this part and label set
        for _, r in t.iterrows():
            per = fast_metrics(keys, yy, vals[r["feature"]], SEED)
            rows.append({"part": part, "clicks": name, "signal": r["feature"], "impressions": int(r["n_groups"]), "mean_diff": r["mean_diff"],
                         "dz": r["dz"], "dz_ci_low": r["dz_ci_low"], "dz_ci_high": r["dz_ci_high"], "p": r["p"], "p_holm": r["p_holm"],
                         "user_dz": r["user_dz"], "user_p_holm": r["user_p_holm"], "significant_both": bool(r["significant_both"]),
                         "within_impression_auc": float(per["auc"].mean()), "pct_candidates_matching": float(np.mean(vals[r["feature"]] > 0)),
                         "corpus_dominant_label": corpus_dom, **empty})
        print(part, name, "done", flush=True)
    return rows


def main():
    lab = pd.read_parquet(PROCESSED / "news_emotion_labels_variants.parquet", columns=["news_id", "label_v2b"]).set_index("news_id")["label_v2b"].astype(str)
    out = pd.DataFrame([r for part in PARTS for r in run_part(part, lab)])
    out.to_csv(TABLES / "congruence_measures_ca2.csv", index=False)
    print(out[["part", "clicks", "signal", "dz", "p_holm", "user_dz", "significant_both", "within_impression_auc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
