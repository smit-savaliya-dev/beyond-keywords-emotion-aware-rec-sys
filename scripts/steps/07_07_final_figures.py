"""The final chart set (results/figures/), built only from saved tables: no training, no dev scoring.

Reads:  results/tables/final_all_metrics.csv, final_twin_gains_all_metrics.csv, final_dataset_overview.csv, summary.csv,
        v7_subgroups.csv, v7_single_feature_auc.csv, v7_fold_evidence.csv, v7_fold_means.csv, behaviour_e5_within_category_auc.csv,
        behaviour_e5_m3_gain_within_category.csv, emotion_weighted_vs_combined.json, emotion_label_variants_grid.csv,
        emotion_v2_choice.json, story_emotion_mix.csv, semeval2007_validation.csv, emotion_signal_v2.csv,
        v7_dev_shuffled_controls.csv; src.config (history length).
Writes: the PNGs of 1_method/, 2_data/, 4_analysis/ and 6_supporting_evidence/ listed in CHARTS (results/figures/), and the plotted
        numbers and exact label text of each in results/figure_data/ (same folder and name, .csv). Names and colours: src/utils/plot_style.py.
        The other charts in those folders are written by 08_04_results_figures, 09_02_combined_m7d, 10_01_*, 10_02_*, 11_02_* and the EDA scripts
        (index: results/figures/README.md).
Run:    python scripts/steps/07_07_final_figures.py [--out DIR]
"""
import argparse
import json

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from src.utils import plot_style as ps
from src.config import CONGRUENCE_MAX_HISTORY, FIGURES, SUPPORT, TABLES
from src.utils.plot_style import (BLUE, CODE, DISPLAY, GAIN_AXIS, GREEN, GREY, INK, LIGHT, MUTED, NS, ORANGE, SETTING, SKY, VERMILION,
                                  auc_txt, gain_txt)

STD, RT = "Standard", "Real-time"
RANK8 = ["auc", "mrr", "ndcg@5", "ndcg@10", "p@5", "r@10", "hr@5", "hr@10"]
METRIC_LABEL = {"auc": "AUC", "mrr": "MRR", "ndcg@5": "nDCG@5", "ndcg@10": "nDCG@10", "p@5": "Precision@5", "r@10": "Recall@10",
                "hr@5": "Hit rate@5", "hr@10": "Hit rate@10"}


class Missing(Exception):
    pass


def tab(name):
    p = TABLES / name
    if not p.exists():
        raise Missing(f"results/tables/{name}")
    return pd.read_csv(p) if name.endswith(".csv") else json.loads(p.read_text(encoding="utf-8"))


def one(t, name, **eq):
    m = np.ones(len(t), bool)
    for k, v in eq.items():
        m &= (t[k] == v).to_numpy()
    if m.sum() != 1:
        raise Missing(f"results/tables/{name}: {int(m.sum())} rows for {eq}")
    return t[m].iloc[0]


def final_metrics():
    t = tab("final_all_metrics.csv")
    return t[~t["model"].str.endswith("_same_weight")]


def gains():
    return tab("final_twin_gains_all_metrics.csv")


def box(ax, x, y, w, h, text, face, edge, size=15, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=face, ec=edge, lw=2.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, weight=weight, linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=26, lw=2.4, color=MUTED))


def hbar_gains(ax, d, names, label_size=15):
    """Horizontal gain bars (top to bottom) with 95% CIs; colour by sign and Holm significance; 'not significant' in the name."""
    y = np.arange(len(d))[::-1]
    ax.barh(y, d["gain"], height=0.62, color=[ps.gain_colour(g, s) for g, s in zip(d["gain"], d["significant"])])
    ax.errorbar(d["gain"], y, xerr=[d["gain"] - d["ci_low"], d["ci_high"] - d["gain"]], fmt="none", ecolor=INK, elinewidth=1.6, capsize=5)
    span = float(max(d["ci_high"].max(), 0) - min(d["ci_low"].min(), 0))
    for yy, (_, r) in zip(y, d.iterrows()):
        right = r["gain"] >= 0
        x = (r["ci_high"] if right else r["ci_low"]) + (0.015 if right else -0.015) * span
        ax.text(x, yy, r["label"], va="center", ha="left" if right else "right", fontsize=label_size, weight="bold")
    ax.set_yticks(y, names)
    ax.axvline(0, color=INK, lw=1.3)
    ps.tidy(ax, grid="x")
    lo, hi = min(float(d["ci_low"].min()), 0), max(float(d["ci_high"].max()), 0)
    ax.set_xlim(lo - 0.22 * span, hi + 0.3 * span)


# ======================================================================= 1_method
def pipeline(out):
    steps = ["MIND click logs", "Article emotion\nscores\n(GoEmotions +\nNRC, title +\nabstract)",
             f"Reader profile\n(last {CONGRUENCE_MAX_HISTORY} clicks)", "Match score\n(reader vs article)", "Content score\n+ emotion score",
             "Ranking"]
    d = ps.write_csv(pd.DataFrame({"step": range(1, 7), "text": [s.replace("\n", " ") for s in steps],
                                   "history_items": CONGRUENCE_MAX_HISTORY}), out / "pipeline.csv")
    fig = ps.figure("How the emotion-aware ranker works",
                    "Articles get emotion scores, readers get a profile of the emotions they click, and their match is added to the content score.")
    ax = fig.add_axes([0.02, 0.14, 0.96, 0.7])
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    face = ["#eef4fa", "#fdf1dc", "#fdf1dc", "#fdf1dc", "#eef4fa", "#e8f5ef"]
    edge = [BLUE, ORANGE, ORANGE, ORANGE, BLUE, GREEN]
    for i, s in enumerate(steps):
        box(ax, i + 0.5, 0.55, 0.85, 0.5, s, face[i], edge[i])
        if i < 5:
            arrow(ax, (i + 0.94, 0.55), (i + 1.06, 0.55))
    ax.legend(handles=[Patch(fc="#fdf1dc", ec=ORANGE, lw=2, label="emotion part"), Patch(fc="#eef4fa", ec=BLUE, lw=2, label="data and content part")],
              loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=15)
    ps.save(fig, out / "pipeline.png")
    return d


def time_split(out):
    t = tab("final_dataset_overview.csv")
    d = ps.write_csv(t.assign(days=[(pd.Timestamp(b) - pd.Timestamp(a)).days + 1 for a, b in zip(t["first_day"], t["last_day"])],
                              label=[f"{v:,} impressions" for v in t["impressions"]]), out / "time_split.csv")
    fig = ps.figure("We train on the past and test on a later day",
                    "Models learn from 9-13 Nov, settings are chosen on 14 Nov, and the final test is 15 Nov; no setting is chosen on the test day.")
    ax = fig.add_axes([0.05, 0.2, 0.9, 0.6])
    start = pd.Timestamp(d["first_day"].iloc[0])
    total = (pd.Timestamp(d["last_day"].iloc[-1]) - start).days + 1
    for (_, r), c in zip(d.iterrows(), [BLUE, ORANGE, GREEN]):
        x0 = (pd.Timestamp(r["first_day"]) - start).days
        ax.barh(0, r["days"], left=x0, height=0.5, color=c, ec="white", lw=3)
        a, b = pd.Timestamp(r["first_day"]), pd.Timestamp(r["last_day"])
        when = f"{a.day}-{b.day} Nov" if r["days"] > 1 else f"{a.day} Nov"
        ax.text(x0 + r["days"] / 2, 0, f"{r['name']}\n{when}", ha="center", va="center", fontsize=19, weight="bold", color="white")
        ax.text(x0 + r["days"] / 2, -0.4, r["label"].replace(" impressions", "\nimpressions"), ha="center", va="top", fontsize=17)
    ax.set_xticks([k + 0.5 for k in range(total)], [f"{(start + pd.Timedelta(days=k)).day} Nov" for k in range(total)])
    ax.tick_params(axis="x", length=0, pad=10)
    ax.xaxis.tick_top()
    ax.set_xlim(0, total)
    ax.set_ylim(-0.95, 0.55)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ps.save(fig, out / "time_split.png")
    return d


def model_pairs(out):
    rows = [("Meaning models", "M2_sbert", "M3b_plus"), ("LightGBM rankers", "M4v6_R1", "M5v6_R1"),
            ("Neural rankers", "M6_nrms", "M7d_nrms_emotion_fusion"), ("Combined rankers", "B0_R1", "B1_R1_same_weight"),
            ("Baselines", "M0_popularity", "M1_tfidf")]                 # the final pairs (D109)
    name = {**DISPLAY, "M3b_plus": "Meaning + emotion", "B0_R1": "Combined ranker"}
    code = {**CODE, "B1_R1_same_weight": "B1 (same weight)"}
    d = ps.write_csv(pd.DataFrame([{"row": r, "left": name[a], "left_code": code[a], "right": name[b], "right_code": code[b]}
                                   for r, a, b in rows]), out / "model_pairs.csv")
    fig = ps.figure("Every emotion model has a twin without emotion",
                    "Each pair differs only by the emotion part, so the gain of the orange model over its blue twin is the effect of emotion.")
    ax = fig.add_axes([0.03, 0.12, 0.94, 0.75])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.text(4.3, 5.15, "Without emotion", ha="center", fontsize=19, weight="bold", color=BLUE)
    ax.text(8.15, 5.15, "With emotion", ha="center", fontsize=19, weight="bold", color=VERMILION)
    for i, r in d.iterrows():
        y = 4.4 - i * 0.98
        ax.text(0.05, y, r["row"], ha="left", va="center", fontsize=17, weight="bold")
        base = r["row"] == "Baselines"
        for x, name, code, face, edge in ((4.3, r["left"], r["left_code"], "#f2f2f2" if base else "#eef4fa", GREY if base else BLUE),
                                          (8.15, r["right"], r["right_code"], "#f2f2f2" if base else "#fdf1dc", GREY if base else ORANGE)):
            box(ax, x, y, 3.3, 0.66, name, face, edge, size=16)
            ax.text(x + 1.6, y - 0.27, code, ha="right", va="bottom", fontsize=12, color=MUTED)
        if not base:
            arrow(ax, (5.98, y), (6.47, y))
            ax.text(6.22, y + 0.37, "+ emotion", ha="center", va="bottom", fontsize=14, color=MUTED)
        else:
            ax.text(6.22, y + 0.42, "reference points, no emotion", ha="center", fontsize=14, color=MUTED)
    ps.save(fig, out / "model_pairs.png")
    return d


# ======================================================================= 2_data
def dataset_overview(out):
    t = tab("final_dataset_overview.csv")
    long = t.melt(id_vars=["name"], value_vars=["impressions", "users", "clicks"], var_name="measure", value_name="count")
    d = ps.write_csv(long.assign(label=long["count"].map(lambda v: f"{v:,}"), articles_total=int(t["articles_total"].iloc[0])),
                     out / "dataset_overview.csv")
    n_art = int(d["articles_total"].iloc[0])
    fig = ps.figure(f"MIND-small: {n_art:,} news articles and about {int(t['impressions'].sum()) // 1000}k impressions over seven days",
                    "Impressions = lists shown to a user; clicks = articles clicked in them. Each user is counted once per split.")
    ax = fig.add_axes([0.08, 0.17, 0.89, 0.66])
    ps.tidy(ax)
    measures, cols = ["impressions", "users", "clicks"], [BLUE, SKY, ORANGE]
    w = 0.26
    names = list(t["name"])
    for j, (m, c) in enumerate(zip(measures, cols)):
        sub = d[d["measure"] == m].set_index("name").loc[names]
        x = np.arange(len(names)) + (j - 1) * w
        ax.bar(x, sub["count"], width=w * 0.95, color=c, label=m)
        for xx, (_, r) in zip(x, sub.iterrows()):
            ax.text(xx, r["count"] * 1.01 + 2000, r["label"], ha="center", va="bottom", fontsize=13.5, weight="bold")
    days = [f"{a}\n({pd.Timestamp(f).day}-{pd.Timestamp(l).day} Nov)" if f != l else f"{a}\n({pd.Timestamp(f).day} Nov)"
            for a, f, l in zip(t["name"], t["first_day"], t["last_day"])]
    ax.set_xticks(np.arange(len(names)), days, fontsize=16)
    ax.set_ylabel("Count")
    ax.set_ylim(0, float(d["count"].max()) * 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.legend(loc="upper right", frameon=False)
    ps.save(fig, out / "dataset_overview.png")
    return d


EMO_COLOURS = [("neutral", LIGHT), ("joy", ORANGE), ("sadness", BLUE), ("surprise", SKY), ("anger", VERMILION), ("fear", "#CC79A7")]


def neutral_fix(out):
    """Full emotion mix before and after the labelling fix; the neutral shares are checked against the tables that chose the rule."""
    base = tab("emotion_weighted_vs_combined.json")
    t = float(tab("emotion_v2_choice.json")["chosen_t"])
    grid = tab("emotion_label_variants_grid.csv")
    after = grid[(grid["variant"] == "v2b") & np.isclose(grid["t"], t)]
    if len(after) != 1:
        raise Missing("results/tables/emotion_label_variants_grid.csv: v2b row at the chosen t")
    mix = tab("story_emotion_mix.csv").set_index("Unnamed: 0")
    stages = [("Before the fix\n(top label only)", "v1 (1/3 title, argmax)", float(base["weighted"]["dominant_pct"]["neutral"])),
              (f"After the fix\n(any emotion above {t:g})", "v2b (v2 without stance labels)", float(after["pct_neutral"].iloc[0]))]
    rows = []
    for stage, key, neutral_check in stages:
        if key not in mix.index:
            raise Missing(f"results/tables/story_emotion_mix.csv: row {key}")
        assert abs(float(mix.loc[key, "neutral"]) - neutral_check) < 0.05, f"neutral share differs for {key}"
        for emo, _ in EMO_COLOURS:
            v = float(mix.loc[key, emo])
            rows.append({"stage": stage.replace("\n", " | "), "emotion": emo, "pct": v, "label": f"{v:.0f}%",
                         "source": f"story_emotion_mix.csv '{key}'"})
    d = ps.write_csv(pd.DataFrame(rows), out / "neutral_fix.csv")
    neu = d[d["emotion"] == "neutral"]["label"].tolist()
    fig = ps.figure(f"After the labelling fix, far fewer articles count as neutral ({neu[0]} to {neu[1]})",
                    "Share of all articles by main emotion label. Same classifier, new rule: an article is emotional if any emotion "
                    "label scores above the threshold (stance labels excluded).")
    ax = fig.add_axes([0.1, 0.2, 0.66, 0.65])
    ps.tidy(ax)
    st = list(dict.fromkeys(d["stage"]))
    bottom = np.zeros(len(st))
    for emo, col in EMO_COLOURS:
        v = d[d["emotion"] == emo].set_index("stage").loc[st]
        ax.bar(range(len(st)), v["pct"], bottom=bottom, width=0.5, color=col, ec="white", lw=1.5, label=emo)
        for i, (_, r) in enumerate(v.iterrows()):
            if r["pct"] >= 3:
                ax.text(i, bottom[i] + r["pct"] / 2, f"{emo} {r['label']}", ha="center", va="center", fontsize=16, weight="bold",
                        color="white" if emo in ("sadness", "anger") else INK)
        bottom += v["pct"].to_numpy()
    ax.set_xticks(range(len(st)), [s.replace(" | ", "\n") for s in st], fontsize=17)
    ax.set_xlim(-0.6, len(st) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of all articles (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=16, reverse=True)
    ps.save(fig, out / "neutral_fix.png")
    return d


def emotion_validation(out):
    t = tab("semeval2007_validation.csv")
    gold = [("valence", "go_vad_valence", "vad_valence")] + [(e, "goemotions_group", "nrc_emolex")
                                                             for e in ("sadness", "anger", "fear", "joy", "surprise")]
    rows = []
    for e, go, nrc in gold:
        for src, name in ((go, "GoEmotions (our article scores)"), (nrc, "NRC word lists")):
            r = one(t, "semeval2007_validation.csv", gold=e, source=src, kind="correlation")
            rows.append({"emotion": e, "source": name, "source_code": src, "spearman": r["spearman"], "ci_low": r["spearman_low"],
                         "ci_high": r["spearman_high"], "n": int(r["n"]), "label": f"{r['spearman']:.2f}"})
    d = ps.write_csv(pd.DataFrame(rows), out / "emotion_validation.csv")
    fig = ps.figure("Our emotion scores agree with human ratings better than the NRC word lists",
                    f"Spearman correlation with SemEval-2007 human ratings of {d['n'].iloc[0]:,} news headlines, 95% CIs. NRC = EmoLex for the "
                    "five emotions, VAD lexicon for valence. 0 = no agreement.")
    ax = fig.add_axes([0.08, 0.21, 0.89, 0.62])
    ps.tidy(ax)
    w = 0.38
    emos = [g[0] for g in gold]
    for j, (src, c) in enumerate((("GoEmotions (our article scores)", ORANGE), ("NRC word lists", GREY))):
        sub = d[d["source"] == src].reset_index(drop=True)
        x = np.arange(len(emos)) + (j - 0.5) * w
        ax.bar(x, sub["spearman"], width=w * 0.95, color=c, label=src)
        ax.errorbar(x, sub["spearman"], yerr=[sub["spearman"] - sub["ci_low"], sub["ci_high"] - sub["spearman"]], fmt="none", ecolor=INK,
                    elinewidth=1.5, capsize=5)
        for xx, (_, r) in zip(x, sub.iterrows()):
            ax.text(xx, max(r["ci_high"], 0) + 0.015, r["label"], ha="center", va="bottom", fontsize=15, weight="bold")
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(np.arange(len(emos)), ["Valence\n(positive vs negative)"] + [e.capitalize() for e in emos[1:]], fontsize=16)
    ax.set_ylabel("Agreement with human ratings\n(Spearman correlation)")
    ax.set_ylim(min(0, float(d["ci_low"].min())) - 0.05, 0.85)
    ax.legend(loc="upper right", frameon=False)
    ps.save(fig, out / "emotion_validation.png")
    return d


def emotion_match_signal(out):
    """Before any model: is the article closer to the reader's emotion profile when it is clicked? (D-analysis, fit and valid only)."""
    t = tab("emotion_signal_v2.csv")
    order = [("cong_pct_cos", "Plain match"), ("cong_pct_cos_personal", "Personal match\n(minus the average reader)"),
             ("cong_pct_cos_userspecific", "Strict personal match\n(minus another reader)")]
    rows = []
    for part, pname in (("fit", "Training days (9-13 Nov)"), ("valid", "Validation day (14 Nov)")):
        for f, name in order:
            r = one(t, "emotion_signal_v2.csv", feature=f, part=part)
            rows.append({"part": pname, "feature": f, "name": name.replace("\n", " | "), "dz": r["dz"], "ci_low": r["dz_ci_low"],
                         "ci_high": r["dz_ci_high"], "impressions": int(r["n_groups"]), "significant": bool(r["significant_holm"]),
                         "label": f"{r['dz']:.2f}"})
    d = ps.write_csv(pd.DataFrame(rows), out / "emotion_match_signal.csv")
    fig = ps.figure("Readers click articles whose emotions match what they read before",
                    "Effect size (dz) of the emotion match of clicked minus non-clicked articles in the same list, 95% CIs. Measured before "
                    "any model was built; the test day is not used. 0 = no difference.")
    ax = fig.add_axes([0.09, 0.2, 0.88, 0.63])
    ps.tidy(ax)
    w = 0.36
    for j, (part, c) in enumerate(zip(dict.fromkeys(d["part"]), (BLUE, ORANGE))):
        s = d[d["part"] == part].reset_index(drop=True)
        x = np.arange(len(s)) + (j - 0.5) * w
        ax.bar(x, s["dz"], width=w * 0.95, color=c, label=f"{part}, {s['impressions'].iloc[0]:,} lists")
        ax.errorbar(x, s["dz"], yerr=[s["dz"] - s["ci_low"], s["ci_high"] - s["dz"]], fmt="none", ecolor=INK, elinewidth=1.6, capsize=6)
        for xx, (_, r) in zip(x, s.iterrows()):
            ax.text(xx, r["ci_high"] + 0.006, r["label"], ha="center", va="bottom", fontsize=17, weight="bold")
    ax.set_xticks(range(len(order)), [n for _, n in order], fontsize=16)
    ax.set_ylim(0, float(d["ci_high"].max()) * 1.3)
    ax.set_ylabel("Clicked minus non-clicked\n(effect size dz)")
    ax.legend(loc="upper right", frameon=False)
    ps.save(fig, out / "emotion_match_signal.png")
    return d


# ======================================================================= 6_supporting_evidence (emotion_validation and not_topic too)
def two_settings_all_metrics(out):
    g = gains()
    rows = []
    for setting, pair in ((STD, "LightGBM + emotion vs LightGBM (Standard)"), (RT, "LightGBM + emotion vs LightGBM (Real-time)")):
        for k in RANK8:
            r = one(g, "final_twin_gains_all_metrics.csv", pair=pair, metric=k)
            rows.append({"setting": SETTING[setting], "pair": pair, "metric": k, "metric_name": METRIC_LABEL[k], "gain": r["gain"],
                         "ci_low": r["ci_low"], "ci_high": r["ci_high"], "user_ci_low": r["user_ci_low"], "user_ci_high": r["user_ci_high"],
                         "p_holm": r["p_holm"], "significant": bool(r["significant_holm"]), "label": gain_txt(r["gain"])})
    d = ps.write_csv(pd.DataFrame(rows), out / "two_settings_all_metrics.csv")
    fig = ps.figure("With same-day clicks, emotion makes the top of the list slightly worse",
                    "LightGBM + emotion minus LightGBM on each metric, final test day, 95% CIs, Holm over all 70 tests. The combined ranker "
                    "loses on the same top-5 metrics in the real-time setting (final_twin_gains_all_metrics.csv).")
    axes = [fig.add_axes([0.13, 0.2, 0.34, 0.6]), fig.add_axes([0.63, 0.2, 0.34, 0.6])]
    lo, hi = float(d["ci_low"].min()), float(d["ci_high"].max())
    for ax, setting in zip(axes, dict.fromkeys(d["setting"])):
        t = d[d["setting"] == setting].reset_index(drop=True)
        hbar_gains(ax, t, [n + ("" if s else "\nn.s.") for n, s in zip(t["metric_name"], t["significant"])], label_size=13)
        span = hi - lo
        ax.set_xlim(lo - 0.45 * span, hi + 0.45 * span)
        ax.locator_params(axis="x", nbins=5)
        ax.set_title(setting, fontsize=17, weight="bold", loc="left", pad=12)
        ax.set_xlabel("gain over the twin without emotion")
    fig.legend(handles=[Patch(color=ORANGE, label="significant gain"), Patch(color=VERMILION, label="significant loss"),
                        Patch(color=LIGHT, label=f"{NS} (n.s.)")], loc="upper right", bbox_to_anchor=(0.98, 0.9), ncol=3, frameon=False)
    ps.save(fig, out / "two_settings_all_metrics.png")
    return d


def same_day_check(out):
    m = final_metrics().set_index("model")
    sf = one(tab("v7_single_feature_auc.csv"), "v7_single_feature_auc.csv", feature="ctr_24h")
    early = one(tab("summary.csv"), "summary.csv", model="M4_lightgbm", part="dev")
    rows = [{"panel": "A", "name": "LightGBM ranker\nstandard setting\n(previous days only)", "auc": m.loc["M4v6_R1", "auc"],
             "source": "final_all_metrics.csv M4v6_R1"},
            {"panel": "A", "name": "LightGBM ranker\nreal-time setting\n(with same-day clicks)", "auc": m.loc["M4v6", "auc"],
             "source": "final_all_metrics.csv M4v6"},
            {"panel": "B", "name": "Click rate\nwith same-day clicks", "auc": sf["same_day_auc_R2"], "source": "v7_single_feature_auc.csv (valid day)"},
            {"panel": "B", "name": "Click rate\nprevious days only", "auc": sf["previous_days_auc_R1"], "source": "v7_single_feature_auc.csv (valid day)"}]
    d = ps.write_csv(pd.DataFrame(rows).assign(label=lambda x: x["auc"].map(auc_txt), name=lambda x: x["name"].str.replace("\n", " | "),
                                               earlier_lightgbm_auc=round(float(early["auc"]), 3)), out / "same_day_check.csv")
    fig = ps.figure("LightGBM's big jump in the real-time setting comes from same-day clicks",
                    "A: final-test AUC of LightGBM without emotion. B: one feature alone, the article's 24-hour click rate, validation day. "
                    "Dashed = random.")
    ax1, ax2 = fig.add_axes([0.07, 0.22, 0.45, 0.58]), fig.add_axes([0.62, 0.22, 0.35, 0.58])
    for ax, t, ttl, ylab in ((ax1, d[d["panel"] == "A"], "A. LightGBM ranker, final test day", "AUC (0.50 = random)"),
                             (ax2, d[d["panel"] == "B"], "B. Click rate alone, validation day", "AUC (0.50 = random)")):
        t = t.reset_index(drop=True)
        ps.tidy(ax)
        x = np.arange(len(t))
        ax.bar(x, t["auc"], width=0.55, color=[BLUE if "same-day" in n else SKY for n in t["name"]])
        for i, r in t.iterrows():
            ax.text(i, r["auc"] + 0.004, r["label"], ha="center", va="bottom", fontsize=18, weight="bold")
        ax.axhline(0.5, color=INK, ls="--", lw=1.5)
        ax.set_xticks(x, [n.replace(" | ", "\n") for n in t["name"]], fontsize=14)
        ax.set_ylim(0.45, 0.75)
        ax.set_xlim(-0.6, len(t) - 0.4)
        ax.set_title(ttl, fontsize=17, loc="left", weight="bold", pad=12)
        ax.set_ylabel(ylab)
    ax1.legend(handles=[Patch(color=BLUE, label="uses same-day clicks"), Patch(color=SKY, label="previous days only")], loc="upper left",
               frameon=False)
    fig.text(0.035, 0.085, f"An earlier LightGBM without emotion scored {d['earlier_lightgbm_auc'].iloc[0]:.3f} in the standard setting; "
             "see the full results table.", fontsize=14.5, color=MUTED)
    ps.save(fig, out / "same_day_check.png")
    return d


def fold_evidence(out):
    fe = tab("v7_fold_evidence.csv")
    fm = tab("v7_fold_means.csv").set_index("model")
    rows = []
    for reg, setting, twin in (("R1", STD, "M4v6_R1"), ("R2", RT, "M4v6")):
        t = fe[fe["comparison"] == reg]
        if len(t) != 4:
            raise Missing(f"results/tables/v7_fold_evidence.csv: {reg}")
        for _, r in t.iterrows():
            rows.append({"setting": SETTING[setting], "fold": r["fold"], "gain": r["gain_seed_mean"], "label": gain_txt(r["gain_seed_mean"]),
                         "seed_noise_sd": fm.loc[twin, "seed_sd"]})
    d = ps.write_csv(pd.DataFrame(rows), out / "fold_evidence.csv")
    fig = ps.figure("In the standard setting the emotion gain repeats on every validation fold",
                    "LightGBM + emotion minus LightGBM on four rolling test days (mean of seeds). Shaded: +/-1 seed-noise SD of the twin.")
    ax = fig.add_axes([0.08, 0.17, 0.89, 0.66])
    ps.tidy(ax)
    x = np.arange(4)
    for k, (setting, col, ls, mk) in enumerate(((SETTING[STD], ORANGE, "-", "o"), (SETTING[RT], MUTED, "--", "s"))):
        t = d[d["setting"] == setting].reset_index(drop=True)
        sd = float(t["seed_noise_sd"].iloc[0])
        ax.axhspan(-sd, sd, color=ORANGE if k == 0 else GREY, alpha=0.16 if k == 0 else 0.25, lw=0)
        ax.plot(x, t["gain"], ls=ls, marker=mk, ms=12, lw=3, color=col)
        for i, r in t.iterrows():
            up = k == 0 or i == 3
            ax.text(i + (0.08 if up else -0.08), r["gain"] + (0.0004 if up else -0.0004), r["label"], ha="left" if up else "right",
                    va="bottom" if up else "top", fontsize=15, weight="bold", color=INK if k == 0 else MUTED)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(x, [f"{f}\n(test day {day} Nov)" for f, day in zip(d["fold"].unique(), (11, 12, 13, 14))], fontsize=15)
    ax.set_xlim(-0.3, 3.6)
    ax.set_ylabel(GAIN_AXIS)
    sds = d.groupby("setting", sort=False)["seed_noise_sd"].first()
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="o", lw=3, ms=11, label=SETTING[STD]),
                       Line2D([], [], color=MUTED, marker="s", ls="--", lw=3, ms=11, label=SETTING[RT]),
                       Patch(color=ORANGE, alpha=0.3, label=f"seed noise, standard (SD {sds.iloc[0]:.4f})"),
                       Patch(color=GREY, alpha=0.4, label=f"seed noise, real-time (SD {sds.iloc[1]:.4f})")], loc="upper right", frameon=False)
    ps.save(fig, out / "fold_evidence.png")
    return d


def controls(out):
    fm = final_metrics().set_index("model")
    sh = tab("v7_dev_shuffled_controls.csv").set_index("model")
    s = tab("summary.csv")
    rows = []
    for code in ("M4v6_R1", "M5v6_R1", "B0_R1", "B1_R1"):
        if code not in sh.index:
            raise Missing(f"results/tables/v7_dev_shuffled_controls.csv: {code}")
        for kind, v, src in (("real clicks", fm.loc[code, "auc"], "final_all_metrics.csv"),
                             ("clicks shuffled", sh.loc[code, "dev_auc_shuffled_labels"], "v7_dev_shuffled_controls.csv")):
            rows.append({"panel": "A", "model": code, "name": DISPLAY[code], "kind": kind, "emotion": code in ("M5v6_R1", "B1_R1"),
                         "auc": float(v), "label": f"{float(v):.3f}", "source": src})
    for code, name, kind in (("M6_nrms", "Neural ranker (NRMS)", "no emotion"), ("M7b_nrms_emotion_gated", "Neural + emotion\n(earlier version)", "real emotion"),
                             ("M7ctrl_nrms_permuted", "Neural + shuffled emotion\n(control)", "shuffled emotion")):
        v = float(fm.loc[code, "auc"]) if code in fm.index else float(one(s, "summary.csv", model=code, part="dev")["auc"])
        rows.append({"panel": "B", "model": code, "name": name.replace("\n", " | "), "kind": kind, "emotion": code != "M6_nrms", "auc": v,
                     "label": f"{v:.4f}", "source": "final_all_metrics.csv" if code in fm.index else "summary.csv (dev)"})
    d = ps.write_csv(pd.DataFrame(rows), out / "controls.csv")
    fig = ps.figure("Two checks: no leak, and the earlier neural + emotion version gains nothing",
                    "A: final-test AUC of the standard-setting rankers, and the same scores with the clicks shuffled inside each list (must be "
                    "0.50). B: the earlier neural + emotion version scores the same with real and shuffled article emotions; the final Neural + "
                    "emotion passed its shuffled-emotion check on validation (D106).")
    ax1, ax2 = fig.add_axes([0.07, 0.22, 0.5, 0.58]), fig.add_axes([0.66, 0.22, 0.31, 0.58])
    A = d[d["panel"] == "A"]
    names = list(dict.fromkeys(A["name"]))
    w = 0.38
    ps.tidy(ax1)
    for j, kind in enumerate(("real clicks", "clicks shuffled")):
        t = A[A["kind"] == kind].set_index("name").loc[names]
        x = np.arange(len(names)) + (j - 0.5) * w
        cols = [LIGHT if j else (ORANGE if e else BLUE) for e in t["emotion"]]
        ax1.bar(x, t["auc"] - 0.45, bottom=0.45, width=w * 0.95, color=cols, hatch="//" if j else None, ec=MUTED if j else "none", lw=0.6)
        for xx, (_, r) in zip(x, t.iterrows()):
            ax1.text(xx, r["auc"] + 0.003, r["label"], ha="center", va="bottom", fontsize=14, weight="bold")
    ax1.axhline(0.5, color=INK, ls="--", lw=1.5)
    ax1.set_xticks(range(len(names)), [n.replace("Combined ranker (LightGBM + neural)", "Combined ranker").replace(" + ", "\n+ ").replace(" (own", "\n(own") for n in names],
                   fontsize=14)
    ax1.set_ylim(0.45, 0.72)
    ax1.set_ylabel("AUC (0.50 = random)")
    ax1.set_title("A. Shuffled clicks fall to chance", fontsize=17, loc="left", weight="bold", pad=12)
    ax1.legend(handles=[Patch(color=BLUE, label="real clicks"), Patch(fc=LIGHT, ec=MUTED, hatch="//", label="clicks shuffled")],
               loc="upper right", frameon=False)
    B = d[d["panel"] == "B"].reset_index(drop=True)
    ps.tidy(ax2)
    for i, r in B.iterrows():
        ctrl = r["kind"] == "shuffled emotion"
        ax2.bar(i, r["auc"] - 0.6, bottom=0.6, width=0.6, color=LIGHT if ctrl else (ORANGE if r["emotion"] else BLUE),
                hatch="//" if ctrl else None, ec=MUTED if ctrl else "none", lw=0.6)
        ax2.text(i, r["auc"] + 0.0004, r["label"], ha="center", va="bottom", fontsize=15, weight="bold")
    ax2.set_xticks(range(3), [n.replace(" | ", "\n").replace(" (NRMS)", "").replace("Neural + ", "Neural +\n") for n in B["name"]], fontsize=13)
    ax2.set_ylim(0.6, 0.615)
    ax2.set_ylabel("AUC (axis zoomed)")
    ax2.set_title("B. Earlier neural + emotion version", fontsize=17, loc="left", weight="bold", pad=12)
    ps.save(fig, out / "controls.png")
    return d


# ======================================================================= 4_analysis
def dev_sub(split):
    t = tab("v7_subgroups.csv")
    return t[(t["part"] == "dev") & (t["regime"] == "R1") & (t["split"] == split)].copy()


def gain_by_consistency(out):
    t = dev_sub("consistency tertile")
    order = [("low", "Most varied readers"), ("mid", "Middle"), ("high", "Most consistent readers")]
    rows = [one(t, "v7_subgroups.csv", group=g) for g, _ in order]
    d = ps.write_csv(pd.DataFrame([{"group": r["group"], "name": n, "impressions": int(r["impressions"]), "gain": r["gain"], "ci_low": r["ci_low"],
                                    "ci_high": r["ci_high"], "p_holm": r["p_holm"], "significant": bool(r["p_holm"] < 0.05),
                                    "label": gain_txt(r["gain"])} for r, (_, n) in zip(rows, order)]), out / "gain_by_consistency.csv")
    fig = ps.figure("Emotion helps all readers, most of all those with consistent emotional tastes",
                    "LightGBM + emotion minus LightGBM, standard setting, final test day, by how consistent a reader's clicked emotions are. 95% CIs.")
    ax = fig.add_axes([0.08, 0.2, 0.89, 0.63])
    ps.tidy(ax)
    x = np.arange(len(d))
    ax.bar(x, d["gain"], width=0.55, color=[ps.gain_colour(g, s) for g, s in zip(d["gain"], d["significant"])])
    ax.errorbar(x, d["gain"], yerr=[d["gain"] - d["ci_low"], d["ci_high"] - d["gain"]], fmt="none", ecolor=INK, elinewidth=1.8, capsize=8)
    for i, r in d.iterrows():
        ax.text(i, r["ci_high"] + 0.0002, r["label"], ha="center", va="bottom", fontsize=19, weight="bold")
    ax.set_xticks(x, [f"{r['name']}\n({r['impressions']:,} impressions)" for _, r in d.iterrows()], fontsize=16)
    ax.set_ylim(0, float(d["ci_high"].max()) * 1.2)
    ax.set_ylabel(GAIN_AXIS)
    ps.save(fig, out / "gain_by_consistency.png")
    return d


def gain_by_category(out):
    t = dev_sub("clicked category").sort_values("gain", ascending=False)
    d = ps.write_csv(pd.DataFrame({"group": t["group"], "impressions": t["impressions"].astype(int), "gain": t["gain"], "ci_low": t["ci_low"],
                                   "ci_high": t["ci_high"], "p_holm": t["p_holm"], "significant": t["p_holm"] < 0.05,
                                   "label": t["gain"].map(gain_txt)}), out / "gain_by_category.csv")
    names = [f"{r['group']} ({r['impressions']:,})" + ("" if r["significant"] else f"\n{NS}") for _, r in d.iterrows()]
    fig = ps.figure("Gains are largest for TV, news and sports clicks; music clicks lose",
                    "LightGBM + emotion minus LightGBM, standard setting, final test day, by the clicked article's category (impressions).")
    ax = fig.add_axes([0.2, 0.17, 0.76, 0.67])
    hbar_gains(ax, d, names)
    ax.set_xlabel(GAIN_AXIS)
    ax.legend(handles=[Patch(color=ORANGE, label="significant gain"), Patch(color=VERMILION, label="significant loss"),
                       Patch(color=LIGHT, label=NS)], loc="lower right", frameon=False)
    ps.save(fig, out / "gain_by_category.png")
    return d


def not_topic(out):
    a = tab("behaviour_e5_within_category_auc.csv")
    emo = one(a, "behaviour_e5_within_category_auc.csv", group="all", part="valid", score="personal emotion match alone")
    ctl = one(a, "behaviour_e5_within_category_auc.csv", group="all", part="valid", score="labels shuffled (control)")
    g = tab("behaviour_e5_m3_gain_within_category.csv")
    gv = one(g, "behaviour_e5_m3_gain_within_category.csv", group="all", part="valid")
    gd = one(g, "behaviour_e5_m3_gain_within_category.csv", group="all", part="dev")
    rows = [("A", "Emotion match alone", emo, auc_txt), ("A", "Same, labels shuffled\n(control)", ctl, auc_txt),
            ("B", "Validation day\n(14 Nov)", gv, gain_txt), ("B", "Final test day\n(15 Nov)", gd, gain_txt)]
    d = ps.write_csv(pd.DataFrame([{"panel": p, "name": n.replace("\n", " | "), "value": r["mean"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                    "n": int(r["n"]), "label": f(r["mean"])} for p, n, r, f in rows]).assign(
        significant=lambda x: x["ci_low"] > np.where(x["panel"] == "A", 0.5, 0.0)), out / "not_topic.csv")
    fig = ps.figure("Emotion still ranks clicks among articles of the same category",
                    "Only candidates of one category are compared, pooled. A: AUC vs chance (0.50). B: Meaning + emotion minus Meaning match.")
    ax1, ax2 = fig.add_axes([0.08, 0.2, 0.38, 0.6]), fig.add_axes([0.59, 0.2, 0.38, 0.6])
    A, B = d[d["panel"] == "A"].reset_index(drop=True), d[d["panel"] == "B"].reset_index(drop=True)
    for ax, t, colors, ylim, base, ttl, ylab in (
            (ax1, A, [ORANGE, GREY], (0.45, 0.58), 0.5, "A. Emotion match alone", "AUC (0.50 = random)"),
            (ax2, B, [ps.gain_colour(v, s) for v, s in zip(B["value"], B["significant"])], (-0.001, 0.0065), 0.0,
             "B. Meaning + emotion minus Meaning match", "AUC gain")):
        ps.tidy(ax)
        x = np.arange(len(t))
        ax.bar(x, t["value"] - base, bottom=base, width=0.5, color=colors)
        ax.errorbar(x, t["value"], yerr=[t["value"] - t["ci_low"], t["ci_high"] - t["value"]], fmt="none", ecolor=INK, elinewidth=1.8, capsize=8)
        for i, r in t.iterrows():
            ax.text(i, r["ci_high"] + (ylim[1] - ylim[0]) * 0.02, r["label"] + ("" if r["significant"] or ax is ax1 else f"\n{NS}"),
                    ha="center", va="bottom", fontsize=17, weight="bold")
        ax.axhline(base, color=INK, lw=1.5, ls="--" if base == 0.5 else "-")
        ax.set_xticks(x, [f"{n.replace(' | ', chr(10))}\n({k:,} lists)" for n, k in zip(t["name"], t["n"])], fontsize=14)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(ttl, fontsize=17, loc="left", weight="bold", pad=12)
        ax.set_ylabel(ylab)
    ax1.text(1.48, 0.502, "chance", ha="right", va="bottom", fontsize=14)
    ps.save(fig, out / "not_topic.png")
    return d


CHARTS = [("1_method", "pipeline", pipeline), ("1_method", "time_split", time_split), ("1_method", "model_pairs", model_pairs),
          ("2_data", "dataset_overview", dataset_overview), ("2_data", "neutral_fix", neutral_fix),
          ("2_data", "emotion_match_signal", emotion_match_signal),
          ("4_analysis", "gain_by_consistency", gain_by_consistency), ("4_analysis", "gain_by_category", gain_by_category),
          (SUPPORT, "emotion_validation", emotion_validation), (SUPPORT, "two_settings_all_metrics", two_settings_all_metrics),
          (SUPPORT, "same_day_check", same_day_check), (SUPPORT, "fold_evidence", fold_evidence), (SUPPORT, "controls", controls),
          (SUPPORT, "not_topic", not_topic)]
# The charts superseded by the week-9 set (D110, D119) and list_quality (earlier models, replaced by diversity_final, D114) are in
# archive/figures/; their code was removed in the reorganisation (docs/history/path_changes.md names the last commit that has it).


def check_labels(name, d):
    """Every label string equals the formatted value in the same CSV row."""
    rules = {"gain_by_consistency": ("gain", gain_txt), "gain_by_category": ("gain", gain_txt), "fold_evidence": ("gain", gain_txt),
             "same_day_check": ("auc", auc_txt), "emotion_validation": ("spearman", lambda v: f"{v:.2f}"),
             "emotion_match_signal": ("dz", lambda v: f"{v:.2f}"), "two_settings_all_metrics": ("gain", gain_txt),
             "neutral_fix": ("pct", lambda v: f"{v:.0f}%")}
    if name == "controls":
        assert all(f"{v:.{3 if p == 'A' else 4}f}" == lab for v, p, lab in zip(d["auc"], d["panel"], d["label"])), "controls: label differs"
    if name in rules:
        col, f = rules[name]
        assert (d[col].map(f) == d["label"]).all(), f"{name}: a label differs from its CSV value"


def main(out=FIGURES):
    data, skipped = {}, []
    for folder, name, fn in CHARTS:
        d_out = out / folder
        d_out.mkdir(parents=True, exist_ok=True)
        try:
            d = fn(d_out)
        except Missing as e:
            skipped.append((name, str(e)))
            print(f"skipped {name}: missing {e}")
            continue
        check_labels(name, d)
        data[name] = d
        print("wrote", f"{folder}/{name}.png")
    return data, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(FIGURES))
    main(type(FIGURES)(ap.parse_args().out))
