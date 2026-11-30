"""Week 10, task B: congruence vs contrast. Do readers click articles whose emotion is SIMILAR to their usual emotions, or DIFFERENT?

Fit (9-13 Nov) and validation (14 Nov) only: the test day is never loaded (only the parts in PARTS are read, checked in load()).
Similarity = the personal emotion match of the final emotion models: cosine(article, reader profile) - cosine(article, corpus mean), profile =
plain mean of the reader's last 50 known history clicks (the frozen M3b+ window: size 50, decay 1.0); src.ranking.behaviour.window_profiles /
personal_match, which are built on src.ranking.congruence.user_profiles / cosine_rows (no second version). Readers with an empty history are excluded
and counted. Every cut-off (similarity deciles, popularity groups, negative / positive reader groups) is fixed on fit and applied to valid.

Reads:  data/processed impressions (fit, valid), behaviors, news (category), news_emotion_features_v2 (go_pct vectors).
Writes: results/tables/congruence_vs_contrast_{deciles,controls,within_impression,mood_repair,cuts,summary}.csv;
        results/figures/4_analysis/{congruence_curve,congruence_within_impression,mood_repair}.png and
        results/figures/6_supporting_evidence/congruence_controls.png (plotted numbers: results/figure_data/, same folder and name, .csv).
        --profile m7d: congruence_vs_contrast_m7d_profile_*.csv and 6_supporting_evidence/congruence_profile_comparison.png.
Run:    python scripts/steps/10_01_congruence_contrast.py
"""

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.utils import plot_style as ps
from src.ranking.behaviour import personal_match, window_profiles
from src.ranking.behaviour_runs import load_context
from src.config import FIGURES, GO_PCT_COLUMNS, PROCESSED, SEED, SUPPORT, TABLES
from src.evaluation.evaluate import evaluate
from src.evaluation.stats import clustered_paired_test

PARTS = ("fit", "valid")                        # never the test day
WINDOW = {"size": 50, "decay": 1.0}             # frozen M3b+ window
PREFIX = "congruence_vs_contrast"               # output tables; --profile m7d writes ..._m7d_profile_* instead (robustness check, D116)
PROFILES = {"m7d": ({"size": 50, "decay": 0.9}, "congruence_vs_contrast_m7d_profile")}
NEG = ["go_pct_nervousness", "go_pct_annoyance", "go_pct_fear"]
N_BOOT = 500
MIN_CELL = 200                                  # a (group, decile) cell enters a controlled curve only with this many rows
ANALYSIS, CHECKS = FIGURES / "4_analysis", FIGURES / SUPPORT       # curve, within-list, mood repair | controls, other profile
PART_NAME = {"fit": "Fit days (9-13 Nov)", "valid": "Validation (14 Nov)"}
PART_COLOUR = {"fit": ps.FAMILY_SHADES["LightGBM"][1], "valid": ps.FAMILY_SHADES["Combined"][1]}


# ------------------------------------------------------------------------------------------------------------------------ data
def popularity_earlier_days():
    """Clicks of each article on STRICTLY earlier calendar days (fit and valid days only). -> Series by (imp_key, news_id)."""
    i = pd.read_parquet(PROCESSED / "impressions.parquet", columns=["imp_key", "part", "news_id", "label", "time"],
                        filters=[("part", "in", list(PARTS))])
    assert set(i["part"].astype(str)) <= set(PARTS)
    i["day"] = pd.to_datetime(i["time"]).dt.normalize()
    daily = i.groupby(["news_id", "day"], observed=True)["label"].sum().rename("c").reset_index().sort_values(["news_id", "day"])
    daily["earlier"] = daily.groupby("news_id")["c"].cumsum() - daily["c"]
    i = i.merge(daily[["news_id", "day", "earlier"]], on=["news_id", "day"], how="left", validate="many_to_one")
    return pd.Series(i["earlier"].to_numpy(), index=pd.MultiIndex.from_arrays([i["imp_key"].astype(str), i["news_id"].astype(str)]))


def load(part, pop, cats):
    assert part in PARTS
    ctx = load_context(part, with_m2=False)
    prof, used = window_profiles(ctx.hist_rows, ctx.vectors, WINDOW["size"], WINDOW["decay"])
    sim = personal_match(ctx.groups, ctx.item_idx, prof, ctx.vectors)
    neg = prof[:, [GO_PCT_COLUMNS.index(c) for c in NEG]].sum(axis=1) / prof.sum(axis=1)
    t = ctx.truth
    d = pd.DataFrame({"imp_key": t["imp_key"].astype(str).to_numpy(), "news_id": t["news_id"].astype(str).to_numpy(),
                      "label": t["label"].to_numpy(np.int8), "imp": ctx.imp_codes, "sim": sim,
                      "user": ctx.imps["user_id"].to_numpy()[ctx.imp_codes], "has_history": used[ctx.groups] > 0,
                      "neg_share": neg[ctx.groups], "position": t["position"].to_numpy()})
    d["category"] = d["news_id"].map(cats).fillna("unknown").to_numpy()
    d["pop_earlier"] = pop.reindex(pd.MultiIndex.from_arrays([d["imp_key"], d["news_id"]])).to_numpy()
    assert d["pop_earlier"].notna().all()
    return d


# ------------------------------------------------------------------------------------------------------------------------ helpers
def decile_cuts(sim):
    return np.quantile(sim, np.arange(1, 10) / 10)


def bin_of(x, cuts):
    return np.searchsorted(cuts, x, side="right") + 1           # 1..10


def pop_cuts(pop_fit):
    """No earlier clicks / some / many: equal tertiles are impossible because 0 is a tie for most rows; positive values split at their
    fit median."""
    return float(np.median(pop_fit[pop_fit > 0]))


def pop_group(x, med):
    return np.where(x == 0, "no earlier clicks", np.where(x <= med, "few earlier clicks", "many earlier clicks"))


def boot_weights(n_users, seed=SEED, reps=N_BOOT):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_users, n_users), minlength=n_users) for _ in range(reps)]).astype(np.float32)


def user_sums(d, cols):
    """Per user x cell: clicks and rows. cols = list of columns that define a cell. -> (users, cells index, clicks, rows)."""
    u_codes, users = d["user"].cat.codes.to_numpy(), d["user"].cat.categories      # all readers of the part: weights stay aligned
    cell = pd.MultiIndex.from_frame(d[cols])
    c_codes, cells = pd.factorize(cell)
    n_u, n_c = len(users), len(cells)
    idx = u_codes.astype(np.int64) * n_c + c_codes
    clicks = np.bincount(idx, weights=d["label"].to_numpy(), minlength=n_u * n_c).reshape(n_u, n_c)
    rows = np.bincount(idx, minlength=n_u * n_c).reshape(n_u, n_c).astype(np.float64)
    return users, cells, clicks, rows


def ctr_curve(d, W):
    """Click rate per decile with a 95% CI from a bootstrap by user (W: reps x users weights, built for this frame's users)."""
    users, cells, c, r = user_sums(d, ["decile"])
    point = c.sum(0) / r.sum(0)
    bc, br = W @ c, W @ r
    boot = bc / br
    out = pd.DataFrame({"decile": [k[0] if isinstance(k, tuple) else k for k in cells], "rows": r.sum(0), "clicks": c.sum(0), "ctr": point,
                        "ci_low": np.quantile(boot, 0.025, 0), "ci_high": np.quantile(boot, 0.975, 0)})
    return out.sort_values("decile").reset_index(drop=True)


def standardised_curve(d, group, W):
    """Click rate per decile computed WITHIN each group and averaged with the group's share of all rows as weight (direct
    standardisation): the curve no longer depends on which groups fall into which decile. Cells with < MIN_CELL rows are left out and the
    weights renormalised. Bootstrap by user for the CI."""
    users, cells, c, r = user_sums(d, [group, "decile"])
    g = np.array([k[0] for k in cells])
    dec = np.array([k[1] for k in cells])
    share = d[group].value_counts(normalize=True)
    keep = r.sum(0) >= MIN_CELL

    def curve(cc, rr):
        rate = np.where(rr > 0, cc / np.where(rr > 0, rr, 1), np.nan)
        out = np.full(rate.shape[:-1] + (10,), np.nan)
        for k in range(1, 11):
            m = keep & (dec == k)
            w = share.reindex(g[m]).to_numpy()
            out[..., k - 1] = (rate[..., m] * w).sum(-1) / w.sum()
        return out
    point = curve(c.sum(0), r.sum(0))
    boot = curve(W @ c, W @ r)
    return pd.DataFrame({"decile": np.arange(1, 11), "ctr": point, "ci_low": np.nanquantile(boot, 0.025, 0),
                         "ci_high": np.nanquantile(boot, 0.975, 0), "cells_used": [int((keep & (dec == k)).sum()) for k in range(1, 11)]})


def within_impression(d, labels=None):
    """Impressions with at least one click and one non-click: 1 if the clicked article(s) are on average more similar than the average
    non-clicked article in the same list (0.5 on a tie). -> per-impression frame (imp_key, user, more_similar)."""
    y = d["label"].to_numpy() if labels is None else labels
    g = pd.DataFrame({"imp": d["imp"].to_numpy(), "y": y, "sim": d["sim"].to_numpy()})
    m = g.groupby(["imp", "y"])["sim"].mean().unstack()
    m = m.dropna()
    first = d.drop_duplicates("imp").set_index("imp")
    v = np.where(m[1] > m[0], 1.0, np.where(m[1] == m[0], 0.5, 0.0))
    return pd.DataFrame({"imp_key": first.loc[m.index, "imp_key"].to_numpy(), "user": first.loc[m.index, "user"].to_numpy(), "more_similar": v})


def share_test(w):
    t = clustered_paired_test(np.full(len(w), 0.5), w["more_similar"].to_numpy(), w["user"].to_numpy())
    return {"impressions": t["n"], "users": t["clusters"], "share": t["mean_b"], "ci_low": 0.5 + t["ci_low"], "ci_high": 0.5 + t["ci_high"],
            "p_vs_50": t["p"], "dz": t["dz"]}


def similarity_auc(d, labels=None):
    """Within-impression AUC of the similarity alone, with src.evaluation.evaluate (same tie-breaks as the main tables)."""
    truth = d[["imp_key", "news_id", "label", "position"]]
    if labels is not None:
        truth = truth.assign(label=labels)
    per, s = evaluate(truth, d[["imp_key", "news_id"]].assign(score=d["sim"].to_numpy()))
    users = d.drop_duplicates("imp_key").set_index("imp_key")["user"]
    t = clustered_paired_test(np.full(len(per), 0.5), per["auc"].to_numpy(), per["imp_key"].map(users).to_numpy())
    return {"auc": float(s["auc"]), "auc_ci_low": 0.5 + t["ci_low"], "auc_ci_high": 0.5 + t["ci_high"], "auc_p_vs_50": t["p"]}


def verdict(share_row, curve):
    """congruence: share CI above 50% AND top-decile click rate above bottom-decile click rate with non-overlapping CIs; contrast: the mirror
    image; otherwise no clear pattern."""
    lo, hi = curve.iloc[0], curve.iloc[-1]
    if share_row["ci_low"] > 0.5 and hi["ci_low"] > lo["ci_high"]:
        return "congruence"
    if share_row["ci_high"] < 0.5 and hi["ci_high"] < lo["ci_low"]:
        return "contrast"
    return "no clear pattern"


# ------------------------------------------------------------------------------------------------------------------------ analysis
def analyse():
    cats = pd.read_parquet(PROCESSED / "news.parquet", columns=["news_id", "category"]).set_index("news_id")["category"].astype(str)
    pop = popularity_earlier_days()
    data, empty = {}, {}
    for part in PARTS:
        d = load(part, pop, cats)
        empty[part] = {"readers_empty_history": int(d.loc[~d["has_history"], "user"].nunique()),
                       "impressions_empty_history": int(d.loc[~d["has_history"], "imp"].nunique()),
                       "rows_empty_history": int((~d["has_history"]).sum())}
        data[part] = d[d["has_history"]].reset_index(drop=True)
        print(part, len(data[part]), "rows with history;", empty[part], flush=True)
    fit = data["fit"]
    cuts = decile_cuts(fit["sim"].to_numpy())
    med = pop_cuts(fit["pop_earlier"].to_numpy())
    reader = fit.drop_duplicates("user")["neg_share"].to_numpy()
    neg_lo, neg_hi = np.quantile(reader, 1 / 3), np.quantile(reader, 2 / 3)
    pd.DataFrame([{"what": f"similarity decile cut {i + 1}", "value": c} for i, c in enumerate(cuts)]
                 + [{"what": "popularity: median earlier clicks among articles with any (fit)", "value": med},
                    {"what": "negative share: lower tertile cut (fit readers) = mostly positive at or below", "value": neg_lo},
                    {"what": "negative share: upper tertile cut (fit readers) = mostly negative above", "value": neg_hi}]
                 ).to_csv(TABLES / f"{PREFIX}_cuts.csv", index=False)
    dec_rows, ctl_rows, wi_rows, mood_rows, summ = [], [], [], [], []
    for part, d in data.items():
        d["decile"] = bin_of(d["sim"].to_numpy(), cuts)
        d["pop_group"] = pop_group(d["pop_earlier"].to_numpy(), med)
        d["reader_group"] = np.where(d["neg_share"] > neg_hi, "mostly negative", np.where(d["neg_share"] <= neg_lo, "mostly positive", "mixed"))
        users = pd.Index(pd.unique(d["user"]))
        W = boot_weights(len(users))
        d["user"] = pd.Categorical(d["user"], categories=users)
        overall = ctr_curve(d, W)
        base = float(d["label"].mean())
        dec_rows.append(overall.assign(part=part, average_ctr=base, ctr_vs_average=overall["ctr"] / base))
        for name, cur in (("overall", overall), ("within category", standardised_curve(d, "category", W)),
                          ("within popularity group", standardised_curve(d, "pop_group", W))):
            ctl_rows.append(cur.assign(part=part, curve=name))
        for gname in ("no earlier clicks", "few earlier clicks", "many earlier clicks"):
            sub = d[d["pop_group"] == gname]
            ctl_rows.append(ctr_curve(sub, W).assign(part=part, curve=f"popularity group: {gname}"))
        wi = within_impression(d)
        rng = np.random.default_rng(SEED)
        imp = d["imp"].to_numpy()
        assert (np.diff(imp) >= 0).all()                     # rows grouped by impression, so a sort by (impression, random) shuffles within
        shuffled = d["label"].to_numpy()[np.lexsort((rng.random(len(d)), imp))]
        for name, w in (("all readers", wi), ("shuffled clicks (control)", within_impression(d, shuffled))):
            wi_rows.append({"part": part, "group": name, **share_test(w)})
        a = similarity_auc(d)
        wi_rows[-2].update(a)
        wi_rows[-1].update(similarity_auc(d, shuffled))
        sv = verdict(wi_rows[-2], overall)
        for gname in ("mostly negative", "mostly positive"):
            sub = d[d["reader_group"] == gname]
            cur = ctr_curve(sub, W)
            mood_rows.append(cur.assign(part=part, group=gname, average_ctr=float(sub["label"].mean())))
            s = share_test(within_impression(sub))
            s.update(similarity_auc(sub))
            wi_rows.append({"part": part, "group": f"{gname} readers", **s})
            summ.append({"part": part, "group": f"{gname} readers", "verdict": verdict(s, cur), "share": s["share"], "share_ci_low": s["ci_low"],
                         "share_ci_high": s["ci_high"], "auc": s["auc"], "readers": int(sub["user"].nunique()),
                         "top_vs_bottom_decile_ctr": float(cur["ctr"].iloc[-1] / cur["ctr"].iloc[0])})
        ctl = pd.concat([c for c in ctl_rows if (c["part"] == part).all()])
        keeps = {n: verdict(wi_rows[-4], ctl[ctl["curve"] == n].reset_index(drop=True)) for n in ("within category", "within popularity group")}
        summ.append({"part": part, "group": "all readers", "verdict": sv, "share": wi_rows[-4]["share"], "share_ci_low": wi_rows[-4]["ci_low"],
                     "share_ci_high": wi_rows[-4]["ci_high"], "auc": a["auc"], "readers": len(users),
                     "top_vs_bottom_decile_ctr": float(overall["ctr"].iloc[-1] / overall["ctr"].iloc[0]),
                     "verdict_within_category": keeps["within category"], "verdict_within_popularity": keeps["within popularity group"],
                     **empty[part]})
        print(part, "done", flush=True)
    out = {"deciles": pd.concat(dec_rows), "controls": pd.concat(ctl_rows), "within_impression": pd.DataFrame(wi_rows),
           "mood_repair": pd.concat(mood_rows), "summary": pd.DataFrame(summ)}
    for k, v in out.items():
        v.to_csv(TABLES / f"{PREFIX}_{k}.csv", index=False)
    print(out["summary"].to_string(index=False))
    print(out["within_impression"].to_string(index=False))


# ------------------------------------------------------------------------------------------------------------------------ figures
def save(fig, name, d, folder=ANALYSIS):
    ps.save(fig, folder / f"{name}.png")
    print("wrote", name)


def pct(x):
    return f"{100 * x:.1f}%"


def curve_axis(ax, ylabel):
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels(["1\nleast\nsimilar"] + [str(i) for i in range(2, 10)] + ["10\nmost\nsimilar"], fontsize=13)
    ax.set_xlabel("Emotional similarity of the article to the reader's usual emotions (decile, cut-offs fixed on fit)", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ps.tidy(ax)


def figures():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    CHECKS.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(TABLES / "congruence_vs_contrast_summary.csv")
    sa = s[s["group"] == "all readers"].set_index("part")
    dec = pd.read_csv(TABLES / "congruence_vs_contrast_deciles.csv")
    d = ps.write_csv(dec.assign(label=dec["ctr"].map(pct))[["part", "decile", "rows", "clicks", "ctr", "ci_low", "ci_high", "average_ctr", "label"]],
                     ANALYSIS / "congruence_curve.csv")
    v = sa.loc["valid"]
    word = {"congruence": "similar", "contrast": "different", "no clear pattern": "neither similar nor different"}[v["verdict"]]
    title = f"Readers click emotionally {word} articles more often" if v["verdict"] != "no clear pattern" else "No clear link between emotional similarity and clicks"
    fig = ps.figure(title, f"What this shows: click rate of candidate articles by how close their emotion is to the reader's last 50 clicks "
                    f"(shaded = 95% CI, bootstrap by reader; dashed = average click rate). Take-away: most vs least similar decile "
                    f"{sa.loc['fit', 'top_vs_bottom_decile_ctr']:.2f}x on fit and {v['top_vs_bottom_decile_ctr']:.2f}x on validation; verdict: {v['verdict']}.")
    ax = fig.add_axes([0.09, 0.27, 0.87, 0.58])
    for part in PARTS:
        p = d[d["part"] == part]
        col = PART_COLOUR[part]
        ax.fill_between(p["decile"], p["ci_low"], p["ci_high"], color=col, alpha=0.18, lw=0)
        ax.plot(p["decile"], p["ctr"], color=col, lw=2.6, marker="o", ms=8, label=PART_NAME[part])
        ax.axhline(p["average_ctr"].iloc[0], color=col, ls="--", lw=1.4)
        ax.text(10.4, p["average_ctr"].iloc[0], f"{'fit' if part == 'fit' else 'validation'} average {pct(p['average_ctr'].iloc[0])}",
                color=col, fontsize=12.5, ha="right", va="bottom" if part == "fit" else "top")
        other = d[d["part"] != part].set_index("decile")["ctr"]
        for x, y, lab in zip(p["decile"], p["ctr"], p["label"]):
            up = y >= other.loc[x]
            ax.text(x, y + (0.0009 if up else -0.0009), lab, ha="center", va="bottom" if up else "top", fontsize=12.5, color=col,
                    weight="bold")
    curve_axis(ax, "Click rate (share of shown articles clicked)")
    ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:.0f}%")
    ax.legend(loc="upper left", frameon=False, fontsize=14)
    save(fig, "congruence_curve", d)

    wi = pd.read_csv(TABLES / "congruence_vs_contrast_within_impression.csv")
    wi["name"] = wi["part"].map(PART_NAME) + ": " + wi["group"]
    shuf = wi[(wi["part"] == "valid") & wi["group"].str.startswith("shuffled")].iloc[0]
    wi["label"] = wi["share"].map(pct)
    w = ps.write_csv(wi[["part", "group", "name", "impressions", "users", "share", "ci_low", "ci_high", "p_vs_50", "auc", "label"]],
                     ANALYSIS / "congruence_within_impression.csv")
    fig = ps.figure("In most lists the clicked article is the more similar one" if v["share_ci_low"] > 0.5 else
                    "Clicked articles are not more similar than the rest of the list",
                    f"What this shows: share of impressions where the clicked article(s) are emotionally closer to the reader than the average "
                    f"non-clicked article in the same list (bars = 95% CI by reader; dotted = 50%). Grey = shuffled clicks: the real chance level, "
                    f"slightly above 50% because one clicked article is compared with an average. Take-away: validation {pct(v['share'])} vs "
                    f"{pct(shuf['share'])} shuffled (similarity-only AUC {v['auc']:.3f} vs {shuf['auc']:.3f}).")
    ax = fig.add_axes([0.36, 0.26, 0.58, 0.61])
    order = w.iloc[::-1].reset_index(drop=True)
    cols = [ps.NS_GREY if "shuffled" in g else PART_COLOUR[p] for g, p in zip(order["group"], order["part"])]
    ax.barh(range(len(order)), order["share"], color=cols, height=0.72, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(order["share"], range(len(order)), xerr=[order["share"] - order["ci_low"], order["ci_high"] - order["share"]], fmt="none",
                color=ps.INK, capsize=5, lw=1.5, zorder=3)
    for y, (x, hi, lab) in enumerate(zip(order["share"], order["ci_high"], order["label"])):
        ax.text(hi + 0.003, y, lab, va="center", fontsize=14)
    ax.axvline(0.5, color=ps.MUTED, ls=":", lw=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order["name"], fontsize=14)
    ax.set_xlim(0.44, max(0.6, float(order["ci_high"].max()) + 0.03))
    ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    ax.set_xlabel("Share of lists where the clicked article is emotionally closer to the reader (axis starts at 44%)", fontsize=14)
    ps.tidy(ax, grid="x")
    save(fig, "congruence_within_impression", w)

    ctl = pd.read_csv(TABLES / "congruence_vs_contrast_controls.csv")
    main = ctl[ctl["curve"].isin(["overall", "within category", "within popularity group"])].copy()
    main["label"] = main["ctr"].map(pct)
    c = ps.write_csv(main[["part", "curve", "decile", "ctr", "ci_low", "ci_high", "label"]], CHECKS / "congruence_controls.csv")
    kept = (sa["verdict_within_category"] == sa["verdict"]).all() and (sa["verdict_within_popularity"] == sa["verdict"]).all()
    fig = ps.figure("The pattern survives topic and popularity controls" if kept else "Topic or popularity explains part of the pattern",
                    "What this shows: click rate by emotional-similarity decile, overall and after holding topic (category) or earlier popularity "
                    "fixed (rate within each group, averaged with the group's share as weight; shaded = 95% CI by reader). Take-away: on "
                    f"validation the verdict is '{sa.loc['valid', 'verdict_within_category']}' within category and "
                    f"'{sa.loc['valid', 'verdict_within_popularity']}' within popularity groups.")
    styles = {"overall": (ps.INK, "-", "o"), "within category": (ps.FAMILY_SHADES["Meaning"][1], "--", "s"),
              "within popularity group": (ps.FAMILY_SHADES["Neural"][1], "-.", "^")}
    for i, part in enumerate(PARTS):
        ax = fig.add_axes([0.075 + i * 0.49, 0.27, 0.41, 0.58])
        for name, (col, ls, mk) in styles.items():
            p = c[(c["part"] == part) & (c["curve"] == name)]
            ax.fill_between(p["decile"], p["ci_low"], p["ci_high"], color=col, alpha=0.12, lw=0)
            ax.plot(p["decile"], p["ctr"], color=col, ls=ls, marker=mk, ms=7, lw=2.4,
                    label=f"{name}: {p['label'].iloc[0]} -> {p['label'].iloc[-1]} ({p['ctr'].iloc[-1] / p['ctr'].iloc[0]:.2f}x)")
        curve_axis(ax, "Click rate" if i == 0 else "")
        ax.set_xlabel("Similarity decile (1 = least, 10 = most similar)", fontsize=14)
        ax.set_xlim(0.5, 10.5)
        ax.legend(loc="upper left", frameon=False, fontsize=12.5, title="least -> most similar decile", title_fontsize=12.5)
        ax.set_title(PART_NAME[part], fontsize=16, loc="left", weight="bold")
        ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:.1f}%")
    save(fig, "congruence_controls", c, CHECKS)

    mood = pd.read_csv(TABLES / "congruence_vs_contrast_mood_repair.csv")
    mood["label"] = mood["ctr"].map(pct)
    m = ps.write_csv(mood[["part", "group", "decile", "rows", "ctr", "ci_low", "ci_high", "average_ctr", "label"]], ANALYSIS / "mood_repair.csv")
    sn = s[s["group"] != "all readers"].set_index(["part", "group"])
    neg, posv = sn.loc[("valid", "mostly negative readers")], sn.loc[("valid", "mostly positive readers")]
    repair = neg["share_ci_high"] < posv["share_ci_low"]
    fig = ps.figure("Readers with negative histories seek less similar news" if repair else
                    "No sign of mood repair: negative readers also pick similar news",
                    f"What this shows: click rate by similarity decile for readers whose last 50 clicks are mostly negative (top third by share of "
                    f"nervousness, annoyance and fear, cut on fit) vs mostly positive (bottom third). Take-away (validation): the clicked article is "
                    f"the more similar one in {pct(neg['share'])} of lists for negative readers and {pct(posv['share'])} for positive readers.")
    gcol = {"mostly negative": ps.FAMILY_SHADES["Neural"][1], "mostly positive": ps.FAMILY_SHADES["Combined"][1]}
    for i, part in enumerate(PARTS):
        ax = fig.add_axes([0.075 + i * 0.49, 0.27, 0.41, 0.58])
        for gname, col in gcol.items():
            p = m[(m["part"] == part) & (m["group"] == gname)]
            ax.fill_between(p["decile"], p["ci_low"], p["ci_high"], color=col, alpha=0.15, lw=0)
            ax.plot(p["decile"], p["ctr"], color=col, marker="o", ms=7, lw=2.4,
                    label=f"{gname} readers: {p['label'].iloc[0]} -> {p['label'].iloc[-1]} ({p['ctr'].iloc[-1] / p['ctr'].iloc[0]:.2f}x)")
        curve_axis(ax, "Click rate" if i == 0 else "")
        ax.set_xlabel("Similarity decile (1 = least, 10 = most similar)", fontsize=14)
        ax.set_xlim(0.5, 10.5)
        ax.legend(loc="upper left", frameon=False, fontsize=12.5, title="least -> most similar decile", title_fontsize=12.5)
        ax.set_title(PART_NAME[part], fontsize=16, loc="left", weight="bold")
        ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:.1f}%")
    save(fig, "mood_repair", m)


def profile_rows(prefix, name):
    """Headline numbers of one run (fit and valid): decile ratio, within-impression share, similarity AUC, shuffled control, mood split."""
    s = pd.read_csv(TABLES / f"{prefix}_summary.csv").set_index(["part", "group"])
    w = pd.read_csv(TABLES / f"{prefix}_within_impression.csv").set_index(["part", "group"])
    rows = []
    for part in PARTS:
        a, sh = s.loc[(part, "all readers")], w.loc[(part, "shuffled clicks (control)")]
        items = [("top / bottom decile click rate", a["top_vs_bottom_decile_ctr"], np.nan, np.nan, "ratio"),
                 ("clicked article more similar (all readers)", a["share"], a["share_ci_low"], a["share_ci_high"], "pct"),
                 ("shuffled clicks (control)", sh["share"], sh["ci_low"], sh["ci_high"], "pct"),
                 ("similarity-only AUC", a["auc"], w.loc[(part, "all readers"), "auc_ci_low"], w.loc[(part, "all readers"), "auc_ci_high"], "auc"),
                 ("shuffled-click AUC (control)", sh["auc"], sh["auc_ci_low"], sh["auc_ci_high"], "auc")]
        for g in ("mostly negative readers", "mostly positive readers"):
            r = s.loc[(part, g)]
            items.append((f"clicked article more similar ({g})", r["share"], r["share_ci_low"], r["share_ci_high"], "pct"))
        ng, po = s.loc[(part, "mostly negative readers")], s.loc[(part, "mostly positive readers")]
        diff = ng["share"] - po["share"]           # two separate reader groups: CI from the two group CIs (normal approximation)
        half = 1.96 * np.hypot((ng["share_ci_high"] - ng["share_ci_low"]) / 3.92, (po["share_ci_high"] - po["share_ci_low"]) / 3.92)
        items.append(("negative minus positive readers (more-similar share)", diff, diff - half, diff + half, "pts"))
        for measure, v, lo, hi, kind in items:
            rows.append({"profile": name, "part": part, "measure": measure, "value": float(v), "ci_low": float(lo), "ci_high": float(hi),
                         "kind": kind, "verdict": a["verdict"], "verdict_within_category": a["verdict_within_category"],
                         "verdict_within_popularity": a["verdict_within_popularity"]})
    return rows


def comparison_figure():
    """Original (equal-weight) profile next to the M7d profile (recency decay 0.9): one figure, NEW files only."""
    fmt = {"ratio": lambda x: f"{x:.2f}x", "pct": pct, "auc": lambda x: f"{x:.3f}", "pts": lambda x: f"{100 * x:+.1f} pts"}
    d = pd.DataFrame(profile_rows("congruence_vs_contrast", "equal-weight (last 50 clicks)")
                     + profile_rows(PROFILES["m7d"][1], "M7d profile (last 50, decay 0.9)"))
    d["label"] = [fmt[k](v) for k, v in zip(d["kind"], d["value"])]
    d = ps.write_csv(d, CHECKS / "congruence_profile_comparison.csv")
    names = list(dict.fromkeys(d["profile"]))
    held = (d.drop_duplicates(["profile", "part"])[["verdict", "verdict_within_category", "verdict_within_popularity"]] == "congruence").all().all()
    panels = [("top / bottom decile click rate", "Most vs least similar decile:\nclick-rate ratio", None),
              ("clicked article more similar (all readers)", "Lists where the clicked article\nis the more similar one", "shuffled clicks (control)"),
              ("similarity-only AUC", "Similarity-only AUC\n(0.50 = chance)", "shuffled-click AUC (control)"),
              ("negative minus positive readers (more-similar share)", "Mood repair check: negative minus\npositive readers (> 0 = no repair)", None)]
    v = d[(d["part"] == "valid")].set_index(["profile", "measure"])
    title = ("Congruence holds with the M7d reader profile" if held else "With the M7d profile the congruence finding weakens")
    cap = ("What this shows: the congruence analysis with the original equal-weight profile (light) and the M7d profile that weights recent "
           "clicks more (dark), fit (9-13 Nov) and validation (14 Nov); dashed = shuffled-click control; error bar = 95% CI by reader. Take-away "
           f"(validation): more-similar share {v.loc[(names[0], panels[1][0]), 'label']} vs {v.loc[(names[1], panels[1][0]), 'label']}, AUC "
           f"{v.loc[(names[0], panels[2][0]), 'label']} vs {v.loc[(names[1], panels[2][0]), 'label']}; verdict "
           f"{'congruence for both profiles' if held else 'differs'}.")
    fig = ps.figure(title, cap)
    shade = {names[0]: ps.FAMILY_SHADES["Meaning"][0], names[1]: ps.FAMILY_SHADES["Meaning"][1]}
    for i, (meas, axis, ref) in enumerate(panels):
        ax = fig.add_axes([0.05 + i * 0.245, 0.25, 0.2, 0.5])
        xs, labs = [], []
        for j, part in enumerate(PARTS):
            for m_i, prof in enumerate(names):
                x = j * 2.6 + m_i
                r = d[(d["part"] == part) & (d["profile"] == prof) & (d["measure"] == meas)].iloc[0]
                ax.bar(x, r["value"], width=0.9, color=shade[prof], edgecolor="white", linewidth=2, zorder=2)
                top = r["value"] if np.isnan(r["ci_high"]) else r["ci_high"]
                if not np.isnan(r["ci_high"]):
                    ax.errorbar(x, r["value"], yerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]], color=ps.INK, capsize=4, lw=1.3, zorder=3)
                ax.text(x, top, r["label"], ha="center", va="bottom", fontsize=12, zorder=4)
                if ref:
                    q = d[(d["part"] == part) & (d["profile"] == prof) & (d["measure"] == ref)].iloc[0]
                    ax.plot([x - 0.45, x + 0.45], [q["value"]] * 2, color=ps.MUTED, lw=2.2, ls="--", zorder=4)
            xs.append(j * 2.6 + 0.5)
            labs.append(PART_NAME[part].replace(" (", "\n("))
        kind = d[d["measure"] == meas]["kind"].iloc[0]
        lo = {"ratio": 1.0, "pts": 0.0}.get(kind, 0.45)
        hi = float(d[d["measure"] == meas]["ci_high"].fillna(d["value"]).max()) * {"ratio": 1.12, "pts": 1.25}.get(kind, 1.06)
        ax.set_ylim(lo, hi)
        if kind in ("pct", "pts"):
            ax.yaxis.set_major_formatter((lambda y, _: f"{100 * y:.0f}%") if kind == "pct" else (lambda y, _: f"{100 * y:.0f} pts"))
        start = {"ratio": "; axis from 1", "pct": "; axis from 45%", "auc": "; axis from 0.45"}.get(kind, "")
        ax.set_xticks(xs)
        ax.set_xticklabels(labs, fontsize=12.5)
        ax.set_title(axis + start, fontsize=13, loc="left", pad=10)
        if ref and "mostly" not in ref:
            ax.text(0.02, 0.97, "dashed = shuffled clicks", transform=ax.transAxes, fontsize=11, color=ps.MUTED, va="top")
        ps.tidy(ax)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=shade[n]) for n in names], [f"Reader profile: {n}" for n in names], loc="upper left", bbox_to_anchor=(0.03, 0.915),
               ncol=2, frameon=False, fontsize=14)
    ps.save(fig, CHECKS / "congruence_profile_comparison.png")
    print("wrote congruence_profile_comparison;", "held" if held else "not held")


if __name__ == "__main__":
    import sys
    if "--profile" in sys.argv:                          # robustness check: new files only, the original tables and figures are not touched
        WINDOW, PREFIX = PROFILES[sys.argv[sys.argv.index("--profile") + 1]]
        if "--figures" not in sys.argv:
            analyse()
        comparison_figure()
    else:
        if "--figures" not in sys.argv:
            analyse()
        figures()
