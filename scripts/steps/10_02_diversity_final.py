"""Week 10, task C: does emotion matching narrow what readers see? Diversity of the top 10 of the FINAL models.

Pairs (standard setting): Meaning match vs Meaning + emotion (M2 vs M3b+), LightGBM vs LightGBM + emotion (M4v6_R1 vs M5v6_R1, on valid its
frozen candidate F3), Neural vs Neural + emotion (M6 vs M7d), Combined ranker vs Combined + emotion with the final neural + emotion (B0_R1 vs
B1d at w 0.6, task A). Validation (14 Nov) is the main result; the test day (15 Nov) is a secondary, descriptive check from the SAVED test-day
scores only. No click label of either day is read: the top 10 depends only on the scores and the tie-break order of src.evaluation.evaluate (same seed,
same impression order; checked against src.evaluation.final_eval.evaluate_with_lists on valid), and every measure uses article features and the reader's
history.

Per impression, each model's top 10: distinct dominant emotions and their entropy (v2b labels, as emo_div@10), distinct categories and their
entropy, emotional narrowing (share of the top 10 whose dominant emotion equals the reader's dominant emotion = most frequent v2b label of the
last 50 history clicks), intra-list emotional distance (mean pairwise cosine distance of the go_pct vectors). Per model: catalogue coverage
(share of the part's candidate articles that reach any top 10). Emotion model minus twin: user-clustered paired t-test (coverage: bootstrap by
reader), Holm over all metrics x pairs per part, dz, and the difference in % of the twin.

Reads:  results/scores/<model>__{valid,dev}.parquet; data/processed behaviors (histories), news (category), news_emotion_labels_variants (v2b),
        news_emotion_features_v2 (go_pct). Writes: results/tables/diversity_final_{valid,test}.csv, diversity_final_per_model.csv;
        results/figures/4_analysis/{diversity_final,coverage_final}.png (plotted numbers: results/figure_data/4_analysis/, .csv).
Run:    python scripts/steps/10_02_diversity_final.py [--figures]
"""
import sys
import textwrap

import numpy as np
import pandas as pd
from scipy import sparse

import _bootstrap  # noqa: F401
from src.utils import plot_style as ps
from src.models.baselines import load_part
from src.ranking.behaviour import unit_rows
from src.config import FIGURES, GO_PCT_COLUMNS, PROCESSED, RESULTS, SEED, TABLES
from src.ranking.congruence import history_index_lists
from src.evaluation.stats import clustered_paired_test, holm

TOP = 10
NL_ = chr(10)
PAIRS = [("Meaning", "M2_sbert", "M3b_plus"), ("LightGBM", "M4v6_R1", "M5v6_R1"), ("Neural", "M6_nrms", "M7d_nrms_emotion_fusion"),
         ("Combined", "B0_R1", "B1d_R1_same_weight")]
VALID_SOURCE = {"M5v6_R1": "M5v6_R1_F3"}
NAMES = {"M2_sbert": "Meaning match", "M3b_plus": "Meaning + emotion", "M4v6_R1": "LightGBM", "M5v6_R1": "LightGBM + emotion",
         "M6_nrms": "Neural", "M7d_nrms_emotion_fusion": "Neural + emotion", "B0_R1": "Combined",
         "B1d_R1_same_weight": "Combined + emotion (final neural + emotion)"}
MEASURES = {"emo_distinct": "Distinct emotions in the top 10", "emo_entropy": "Emotion entropy of the top 10 (bits)",
            "cat_distinct": "Distinct categories in the top 10", "cat_entropy": "Category entropy of the top 10 (bits)",
            "narrowing": "Share of the top 10 in the reader's own dominant emotion", "emo_distance": "Mean emotional distance within the top 10",
            "coverage": "Catalogue coverage (share of candidate articles in any top 10)"}
NARROW_SIGN = {"emo_distinct": -1, "emo_entropy": -1, "narrowing": +1, "emo_distance": -1}   # direction of a change that narrows
N_BOOT = 1000
ANALYSIS = FIGURES / "4_analysis"


def frame(part):
    """Candidate rows WITHOUT click labels, in the impression order and row order of src.evaluation.evaluate."""
    truth, groups, histories, users = load_part(part)
    d = pd.DataFrame({"imp_key": truth["imp_key"].astype(str).to_numpy(), "news_id": truth["news_id"].astype(str).to_numpy(),
                      "position": truth["position"].to_numpy(), "prof": groups})
    d["user"] = users[groups]
    order = np.lexsort((d["position"].to_numpy(), d["imp_key"].to_numpy()))
    return d.iloc[order].reset_index(drop=True), histories


def reader_dominant(histories, labels):
    """Most frequent v2b label among the last 50 known history clicks (ties: alphabetical); None for an empty history."""
    idx = history_index_lists(histories, labels.index)
    lab = labels.to_numpy()
    out = []
    for h in idx:
        h = h[h >= 0][-50:]
        if len(h) == 0:
            out.append(None)
            continue
        v, c = np.unique(lab[h], return_counts=True)
        out.append(v[np.argmax(c)])
    return np.array(out, dtype=object)


def top10(d, scores, seed=SEED):
    """Top 10 per impression in the tie-break order of src.evaluation.evaluate: one Generator(seed), one rng.random(n) per impression in sorted
    imp_key order; consecutive draws equal one long draw. -> boolean mask over the rows of d and the rank of each row."""
    rnd = np.random.default_rng(seed).random(len(d))
    imp = pd.factorize(d["imp_key"])[0]
    order = np.lexsort((rnd, -scores, imp))
    rank = np.empty(len(d), dtype=np.int64)
    start = np.r_[0, np.flatnonzero(np.diff(imp[order])) + 1]
    sizes = np.diff(np.r_[start, len(d)])
    rank[order] = np.arange(len(d)) - np.repeat(start, sizes)
    return rank < TOP


def entropy_bits(codes, imp):
    c = pd.DataFrame({"imp": imp, "c": codes}).groupby(["imp", "c"]).size()
    p = c / c.groupby(level=0).transform("sum")
    return (-(p * np.log2(p))).groupby(level=0).sum()


def per_impression(d, mask, emo_codes, cat_codes, unit, dominant):
    t = d[mask]
    imp = t["imp_code"].to_numpy()
    e, c = emo_codes[mask], cat_codes[mask]
    out = pd.DataFrame(index=pd.Index(np.unique(imp), name="imp"))
    out["emo_distinct"] = pd.DataFrame({"i": imp, "e": e}).groupby("i")["e"].nunique()
    out["cat_distinct"] = pd.DataFrame({"i": imp, "c": c}).groupby("i")["c"].nunique()
    out["emo_entropy"] = entropy_bits(e, imp)
    out["cat_entropy"] = entropy_bits(c, imp)
    dom = dominant[t["prof"].to_numpy()]
    same = np.where(pd.isna(dom), np.nan, (t["emo"].to_numpy() == dom).astype(float))
    out["narrowing"] = pd.Series(same).groupby(imp).mean().to_numpy()
    u = unit[mask]
    s = pd.DataFrame(u).groupby(imp).sum().to_numpy()
    n = pd.Series(imp).value_counts().sort_index().to_numpy().astype(float)
    pair = ((s * s).sum(1) - n) / (n * (n - 1))
    out["emo_distance"] = 1.0 - pair
    return out


def coverage_boot(d, mask, users, W):
    """Coverage and its bootstrap replicates: articles shown in any top 10 / candidate articles, readers resampled with weights W."""
    a_codes, _ = pd.factorize(d["news_id"])
    u_codes = users.get_indexer(d["user"])
    n_a, n_u = a_codes.max() + 1, len(users)
    cand = sparse.csr_matrix((np.ones(len(d)), (a_codes, u_codes)), shape=(n_a, n_u))
    shown = sparse.csr_matrix((np.ones(int(mask.sum())), (a_codes[mask], u_codes[mask])), shape=(n_a, n_u))
    point = (shown.sum(1) > 0).sum() / (cand.sum(1) > 0).sum()
    reps = np.array([((shown @ w) > 0).sum() / ((cand @ w) > 0).sum() for w in W])
    return float(point), reps


def run_part(part):
    news = pd.read_parquet(PROCESSED / "news.parquet", columns=["news_id", "category"]).set_index("news_id")["category"].astype(str)
    lab = pd.read_parquet(PROCESSED / "news_emotion_labels_variants.parquet", columns=["news_id", "label_v2b"]).set_index("news_id")["label_v2b"].astype(str)
    feats = pd.read_parquet(PROCESSED / "news_emotion_features_v2.parquet", columns=["news_id", *GO_PCT_COLUMNS]).set_index("news_id")
    d, histories = frame(part)
    d["imp_code"] = pd.factorize(d["imp_key"])[0]
    d["emo"] = lab.reindex(d["news_id"]).to_numpy()
    emo_codes = pd.factorize(d["emo"])[0]
    cat_codes = pd.factorize(news.reindex(d["news_id"]).fillna("unknown"))[0]
    unit = unit_rows(feats.reindex(d["news_id"])[GO_PCT_COLUMNS].to_numpy())
    dominant = reader_dominant(histories, lab)
    keys = pd.MultiIndex.from_frame(d[["imp_key", "news_id"]])
    users = pd.Index(pd.unique(d["user"]))
    rng = np.random.default_rng(SEED)
    W = [np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float) for _ in range(N_BOOT)]
    per, cov = {}, {}
    for _, a, b in PAIRS:
        for code in (a, b):
            src = VALID_SOURCE.get(code, code) if part == "valid" else code
            s = pd.read_parquet(RESULTS / "scores" / f"{src}__{part}.parquet").set_index(["imp_key", "news_id"])["score"]
            s.index = s.index.set_levels([s.index.levels[0].astype(str), s.index.levels[1].astype(str)])
            sc = s.reindex(keys).to_numpy(np.float64)
            assert not np.isnan(sc).any(), code
            mask = top10(d, sc)
            per[code] = per_impression(d, mask, emo_codes, cat_codes, unit, dominant)
            per[code]["imp_key"] = d.drop_duplicates("imp_code").set_index("imp_code").loc[per[code].index, "imp_key"].to_numpy()
            if part == "valid" and code == "M2_sbert":
                check_top10(d, sc, news, lab, per[code])
            cov[code] = coverage_boot(d, mask, users, W)
            print(part, code, {k: round(float(per[code][k].mean()), 4) for k in NARROW_SIGN}, "coverage", round(cov[code][0], 4), flush=True)
    user_of = d.drop_duplicates("imp_key").set_index("imp_key")["user"]
    rows, model_rows = [], []
    for app, a, b in PAIRS:
        m = per[a].merge(per[b], on="imp_key", suffixes=("_a", "_b"), validate="one_to_one")
        g = m["imp_key"].map(user_of).to_numpy()
        for k in [x for x in MEASURES if x != "coverage"]:
            t = clustered_paired_test(m[f"{k}_a"], m[f"{k}_b"], g)
            rows.append({"part": part, "approach": app, "twin": a, "emotion_model": b, "twin_name": NAMES[a], "emotion_name": NAMES[b],
                         "measure": k, "measure_name": MEASURES[k], "impressions": t["n"], "users": t["clusters"], "twin_value": t["mean_a"],
                         "emotion_value": t["mean_b"], "diff": t["mean_diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"], "p": t["p"],
                         "dz": t["dz"], "test": "paired t-test clustered by reader"})
        (ca, ra), (cb, rb) = cov[a], cov[b]
        # resampling readers with repeats lowers the number of distinct articles, so the replicates are biased downwards: basic bootstrap
        # interval (point - centred quantiles) and a p-value from the centred replicates
        diff, centred = cb - ca, (rb - ra) - (rb - ra).mean()
        rows.append({"part": part, "approach": app, "twin": a, "emotion_model": b, "twin_name": NAMES[a], "emotion_name": NAMES[b],
                     "measure": "coverage", "measure_name": MEASURES["coverage"], "impressions": len(m), "users": len(users), "twin_value": ca,
                     "emotion_value": cb, "diff": diff, "ci_low": float(diff - np.quantile(centred, 0.975)),
                     "ci_high": float(diff - np.quantile(centred, 0.025)),
                     "p": float(((np.abs(centred) >= abs(diff)).sum() + 1) / (N_BOOT + 1)), "dz": float(diff / centred.std(ddof=1)),
                     "test": f"basic bootstrap by reader ({N_BOOT})"})
        for code in (a, b):
            model_rows.append({"part": part, "approach": app, "model": code, "name": NAMES[code], "emotion": code == b,
                               **{k: float(per[code][k].mean()) for k in NARROW_SIGN | {"cat_distinct": 0, "cat_entropy": 0}},
                               "coverage": cov[code][0],     # replicates centred on their own mean (they sit below the point, see above)
                               "coverage_ci_low": float(cov[code][0] - np.quantile(cov[code][1] - cov[code][1].mean(), 0.975)),
                               "coverage_ci_high": float(cov[code][0] - np.quantile(cov[code][1] - cov[code][1].mean(), 0.025))})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["significant_holm"] = out["p_holm"] < 0.05
    out["pct_of_twin"] = 100 * out["diff"] / out["twin_value"]
    out["verdict_measure"] = [measure_verdict(k, pc, s) for k, pc, s in zip(out["measure"], out["pct_of_twin"], out["significant_holm"])]
    out["pair_verdict"] = out["approach"].map(pair_verdicts(out))
    out["note"] = "main result" if part == "valid" else "secondary descriptive check on the test day, from saved predictions; no click labels read"
    return out, pd.DataFrame(model_rows)


def check_top10(d, scores, news, lab, mine):
    """The top 10 equals the one of src.evaluation.final_eval.evaluate_with_lists (valid only; that function needs labels)."""
    from src.evaluation.evaluate import load_truth
    from src.evaluation.final_eval import evaluate_with_lists
    truth = load_truth("valid")
    ref, _ = evaluate_with_lists(truth, d[["imp_key", "news_id"]].assign(score=scores), news, lab)
    ref = ref.set_index("imp_key").loc[mine["imp_key"]]
    assert np.array_equal(ref["emo_div@10"].to_numpy(), mine["emo_distinct"].to_numpy()), "top 10 differs from src.evaluation.final_eval"
    assert np.array_equal(ref["cat_div@10"].to_numpy(), mine["cat_distinct"].to_numpy()), "top 10 differs from src.evaluation.final_eval"


def measure_verdict(k, pct, sig):
    if k not in NARROW_SIGN:
        return "category / catalogue (reported, not part of the narrowing verdict)"
    size = "below 1%" if abs(pct) < 1 else "1% or more"
    direction = "narrows" if np.sign(pct) == NARROW_SIGN[k] else "widens"
    if not sig:
        return f"no meaningful change (not significant, {size})"
    return f"no meaningful change ({direction}, significant but {size})" if abs(pct) < 1 else direction


def pair_verdicts(out):
    """narrows: an emotion-narrowing measure changes by >= 1% in the narrowing direction and is Holm-significant; widens: the same in the
    widening direction and nothing narrows; otherwise no meaningful change."""
    res = {}
    for app, g in out[out["measure"].isin(NARROW_SIGN)].groupby("approach"):
        v = set(g["verdict_measure"])
        res[app] = "narrows" if "narrows" in v else ("widens" if "widens" in v else "no meaningful change")
    return res


# ------------------------------------------------------------------------------------------------------------------------ figures
def save(fig, name):
    ps.save(fig, ANALYSIS / f"{name}.png")
    print("wrote", name)


def figures():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    v = pd.read_csv(TABLES / "diversity_final_valid.csv")
    t = pd.read_csv(TABLES / "diversity_final_test.csv")
    mods = pd.read_csv(TABLES / "diversity_final_per_model.csv")
    show = ["emo_entropy", "cat_entropy", "narrowing"]
    axis = {"emo_entropy": "Emotion variety (entropy, bits)" + NL_ + "higher = more varied",
            "cat_entropy": "Topic variety (category entropy, bits)" + NL_ + "higher = more varied",
            "narrowing": "Share in the reader's own emotion" + NL_ + "higher = narrower"}
    rows = []
    for _, r in v[v["measure"].isin(show)].iterrows():
        for code, val, emo in ((r["twin"], r["twin_value"], False), (r["emotion_model"], r["emotion_value"], True)):
            rows.append({"measure": r["measure"], "approach": r["approach"], "model": code, "name": NAMES[code], "emotion": emo, "value": val,
                         "diff": r["diff"] if emo else np.nan, "ci_low": r["ci_low"] if emo else np.nan, "ci_high": r["ci_high"] if emo else np.nan,
                         "pct_of_twin": r["pct_of_twin"] if emo else np.nan, "significant_holm": bool(r["significant_holm"]) if emo else True})
    p = pd.DataFrame(rows)
    p["label"] = p["value"].map(lambda x: f"{x:.3f}")
    p["diff_label"] = [("" if not e else f"{d:+.3f} ({pc:+.1f}%)" + ("" if s else f"\n{ps.NS}"))
                       for e, d, pc, s in zip(p["emotion"], p["diff"], p["pct_of_twin"], p["significant_holm"])]
    p = ps.write_csv(p, ANALYSIS / "diversity_final.csv")
    verdicts = v.drop_duplicates("approach").set_index("approach")["pair_verdict"]
    tv = t.drop_duplicates("approach").set_index("approach")["pair_verdict"]
    n_narrow = int((verdicts == "narrows").sum())
    title = ("Emotion matching does not narrow what readers see" if n_narrow == 0 else
             "Emotion models show slightly more of the reader's own emotion")
    fig = ps.figure(title, "What this shows: emotion variety, topic variety and the share of the reader's own dominant emotion in each model's "
                    "top 10 on validation (14 Nov), without (light) and with (dark) emotion; error bar = 95% CI of the difference (by reader), "
                    "Holm over all measures x pairs. Take-away: the share in the reader's own emotion rises by "
                    + ", ".join(f"{p[(p['measure'] == 'narrowing') & p['emotion'] & (p['approach'] == a)]['pct_of_twin'].iloc[0]:+.1f}%" for a in verdicts.index)
                    + "; emotion variety changes by less than 1%. Verdict by the fixed rule (D114): narrows (slightly) for "
                    + ", ".join(a for a in verdicts.index if verdicts[a] == "narrows") + "; the test-day check agrees: "
                    + ", ".join(f"{tv[a]}" for a in verdicts.index) + ".")
    apps = [a for a, _, _ in PAIRS]
    for i, k in enumerate(show):
        ax = fig.add_axes([0.055 + i * 0.325, 0.25, 0.28, 0.52])
        d = p[p["measure"] == k]
        lo = float(d["value"].min()) * 0.9
        hi = float(d["value"].max()) + (float(d["value"].max()) - lo) * 0.42
        for j, app in enumerate(apps):
            for e in (False, True):
                r = d[(d["approach"] == app) & (d["emotion"] == e)].iloc[0]
                x = j * 2.6 + (1.0 if e else 0.0)
                col = ps.shade(app, e) if (not e or r["significant_holm"]) else ps.NS_GREY
                ax.bar(x, r["value"], width=0.92, color=col, edgecolor="white", linewidth=2, zorder=2)
                top = r["value"]
                if e:
                    ax.errorbar(x, r["value"], yerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]], color=ps.INK, capsize=4, lw=1.4, zorder=3)
                    top = r["value"] + r["ci_high"] - r["diff"]
                ax.text(x, top + (hi - lo) * 0.012, r["label"], ha="center", va="bottom", fontsize=11.5, rotation=90, zorder=4)
            de = d[(d["approach"] == app) & d["emotion"]].iloc[0]
            ax.text(j * 2.6 + 0.5, hi - (hi - lo) * 0.02, de["diff_label"].replace(" (", "\n("), ha="center", va="top", fontsize=11,
                    color=ps.INK if de["significant_holm"] else ps.MUTED, weight="bold" if de["significant_holm"] else "normal")
        ax.set_xticks([j * 2.6 + 0.5 for j in range(len(apps))])
        ax.set_xticklabels(apps, fontsize=13)
        ax.set_ylim(lo, hi)
        ax.set_title(axis[k] + f"; axis from {lo:.2f}", fontsize=13.5, loc="left", pad=12)
        ps.tidy(ax)
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch
    fig.legend([(Patch(color=ps.FAMILY_SHADES[a][0]), Patch(color=ps.FAMILY_SHADES[a][1])) for a in apps] + [Patch(color=ps.NS_GREY)],
               [f"{a} (light = without, dark = with emotion)" if i == 0 else a for i, a in enumerate(apps)] + [f"{ps.NS} (Holm)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)}, loc="upper left", bbox_to_anchor=(0.03, 0.915), ncol=5,
               frameon=False, fontsize=13.5, handlelength=2.6)
    save(fig, "diversity_final")

    c = mods[mods["part"] == "valid"].copy()
    c["label"] = c["coverage"].map(lambda x: f"{100 * x:.1f}%")
    cv = v[v["measure"] == "coverage"].set_index("approach")
    c["diff_label"] = [("" if not e else f"{100 * cv.loc[a, 'diff']:+.1f} pts" + ("" if cv.loc[a, "significant_holm"] else f" ({ps.NS})"))
                       for a, e in zip(c["approach"], c["emotion"])]
    c = ps.write_csv(c[["part", "approach", "model", "name", "emotion", "coverage", "coverage_ci_low", "coverage_ci_high", "label", "diff_label"]],
                     ANALYSIS / "coverage_final.csv")
    up = int(((cv["diff"] > 0) & cv["significant_holm"]).sum())
    down = int(((cv["diff"] < 0) & cv["significant_holm"]).sum())
    fig = ps.figure("Emotion models never reach a smaller share of the catalogue" if down == 0 and up < 4 else
                    ("Emotion models reach a larger share of the catalogue" if up == 4 else "Some emotion models reach less of the catalogue"),
                    "What this shows: catalogue coverage on validation (14 Nov), the share of all candidate articles that appear in at least one "
                    "reader's top 10 (error bar = 95% bootstrap CI by reader; difference in percentage points above each emotion bar). "
                    "Take-away: " + "; ".join(f"{a} {cv.loc[a, 'diff'] * 100:+.1f} pts" for a in apps) + ".")
    ax = fig.add_axes([0.08, 0.27, 0.9, 0.55])
    lo = 0.0
    hi = float(c["coverage_ci_high"].max()) * 1.18
    for j, app in enumerate(apps):
        for e in (False, True):
            r = c[(c["approach"] == app) & (c["emotion"] == e)].iloc[0]
            x = j * 2.6 + (1.0 if e else 0.0)
            sig = (not e) or bool(cv.loc[app, "significant_holm"])
            ax.bar(x, r["coverage"], width=0.92, color=ps.shade(app, e) if sig else ps.NS_GREY, edgecolor="white", linewidth=2, zorder=2)
            ax.errorbar(x, r["coverage"], yerr=[[r["coverage"] - r["coverage_ci_low"]], [r["coverage_ci_high"] - r["coverage"]]], color=ps.INK,
                        capsize=4, lw=1.4, zorder=3)
            ax.text(x, r["coverage_ci_high"] + hi * 0.01, r["label"], ha="center", va="bottom", fontsize=14)
            if e:
                ax.text(x - 0.5, r["coverage_ci_high"] + hi * 0.075, r["diff_label"], ha="center", va="bottom", fontsize=13.5,
                        weight="bold" if sig else "normal", color=ps.INK if sig else ps.MUTED)
    ax.set_xticks([j * 2.6 + k for j in range(len(apps)) for k in (0, 1)])
    ax.set_xticklabels([textwrap.fill(n.replace(" (final neural + emotion)", " (final neural)"), 12) for n in c["name"]], fontsize=13)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:.0f}%")
    ax.set_ylabel("Share of candidate articles shown\nin at least one top 10", fontsize=14)
    ps.tidy(ax)
    save(fig, "coverage_final")


def main():
    if "--figures" not in sys.argv:
        parts = {"valid": "diversity_final_valid.csv", "dev": "diversity_final_test.csv"}
        models = []
        for part, f in parts.items():
            out, m = run_part(part)
            out.to_csv(TABLES / f, index=False)
            models.append(m)
            print(out[["part", "approach", "measure", "twin_value", "emotion_value", "pct_of_twin", "p_holm", "verdict_measure"]].to_string(index=False))
        pd.concat(models).to_csv(TABLES / "diversity_final_per_model.csv", index=False)
    figures()


if __name__ == "__main__":
    main()
