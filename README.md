# Beyond Keywords: Emotion-Aware News Ranking

**Does the emotional tone of what a reader has recently clicked help rank what they click next, beyond matching the content?**

MSc Data Analytics Research Practicum, National College of Ireland. Data: MIND-small (Microsoft News). Demo platform built on this work:
[AURA](https://github.com/smit-savaliya-dev/aura-ai-powered-emotion-aware-ad-recommender-platform).

## In short

Recommenders usually match *what* an article is about. This project tests whether *how it feels* adds anything. Every article gets
emotion scores from its title and abstract; every reader gets an emotion profile from their last 50 clicks; the match between the two is
added to four kinds of ranker. Each ranker is built twice, without and with emotion, tuned the same way, and the twins are compared on one
held-out day of news clicks.

**Answer: yes, a little, and reliably.** Emotion improves all four rankers on the test day (+0.0023 to +0.0053 AUC), 29 of 32
ranker x metric gains are significant after Holm correction, and none is a significant loss. The effect is small; for the LightGBM ranker
it repeats on four rolling time folds and disappears once the ranker also sees same-day clicks, and with shuffled clicks the rankers fall to
chance.

## Key results

Test day (15 Nov 2019; 73,152 impressions, 50,000 users), standard setting: features use previous days only. Gain = emotion model minus
its twin on the same lists, 95% CI clustered by user, Holm over 4 pairs x 8 metrics.

| Approach | Without emotion (AUC) | With emotion (AUC) | Gain in AUC (95% CI) | nDCG@10 without / with |
|---|---|---|---|---|
| Popularity (baseline) | 0.5890 | | | 0.3506 |
| Keyword match, TF-IDF (baseline) | 0.5744 | | | 0.3554 |
| Meaning match (Sentence-BERT) | 0.6253 | 0.6293 | **+0.0040** (+0.0034 to +0.0046) | 0.3850 / 0.3865 |
| LightGBM ranker | 0.6645 | **0.6696** | **+0.0051** (+0.0043 to +0.0058) | 0.4164 / **0.4198** |
| Neural ranker (NRMS) | 0.6082 | 0.6136 | **+0.0053** (+0.0046 to +0.0061) | 0.3658 / 0.3687 |
| Combined (LightGBM + NRMS) | 0.6628 | 0.6651 | **+0.0023** (+0.0016 to +0.0030) | 0.4159 / 0.4177 |

All four AUC gains have Holm p below 1e-8; effect sizes are small (dz 0.024-0.051). Sources: `results/tables/final_metrics_all_models.csv`,
`final_emotion_gains_all_metrics.csv`; all 8 metrics (AUC, MRR, nDCG@5/10, P@5, R@10, HR@5/10) and every earlier model version are in
[docs/results/final_results_table.md](docs/results/final_results_table.md).

<p align="center">
  <img src="results/figures/3_results/03_auc.png" width="49%" alt="AUC of every final model, without and with emotion">
  <img src="results/figures/3_results/11_emotion_gain_auc.png" width="49%" alt="AUC gain from emotion per approach with 95% intervals">
</p>

## Findings

| # | Finding | Evidence |
|---|---|---|
| 1 | A signal exists before any model: clicked articles match the reader's emotion profile better than skipped ones in the same list (personal match dz 0.25 on training days, 0.24 on validation) | `2_data/emotion_match_signal.png` |
| 2 | Emotion beats a fairly tuned twin for every approach, on 29 of 32 ranker x metric pairs, with no significant loss | `3_results/02_emotion_gain_table.png` |
| 3 | The LightGBM gain repeats on all four rolling time folds, above seed noise; with clicks shuffled inside each list the LightGBM and Combined rankers score 0.501-0.502 (chance) | `6_supporting_evidence/fold_evidence.png`, `controls.png` |
| 4 | With same-day clicks available (real-time setting) the LightGBM gain shrinks to +0.0007 AUC, not significant (Holm p 0.069): recent clicks already carry the signal | `3_results/10_two_settings.png` |
| 5 | Readers click emotionally *similar* news: in 63.2% of validation lists the clicked article is the more similar one (50.8% with shuffled clicks), and the click rate rises 2.41x from the least to the most similar decile. No sign of mood repair | `4_analysis/congruence_curve.png`, `mood_repair.png` |
| 6 | The gain is largest when the clicked article is sad, angry or fearful and smallest for joyful ones (validation, exploratory) | `4_analysis/gain_by_segment_all_pairs.png` |
| 7 | The cost is small: the share of the reader's own emotion in the top 10 rises by 0.6-3.1%, emotional variety changes by under 1%, catalogue coverage never falls | `4_analysis/diversity_final.png` |

Chart paths are under `results/figures/`; [results/figures/README.md](results/figures/README.md) lists every chart with its take-away.

**What the evidence does not support.** Emotion does not give the best recommender: an earlier LightGBM without emotion scored 0.6739
on the test day, above the final twin pair, and was correctly not chosen because the choice was made on validation. The claim is that
emotion beats its fairly tuned twin. Congruence is an observed association, not a cause. See the claims allowed and not allowed in
[final_results_table.md](docs/results/final_results_table.md).

## Method

```mermaid
flowchart LR
    A[MIND-small click logs<br/>9-15 Nov 2019] --> B[Article text<br/>title + abstract]
    B --> C[Article emotion scores<br/>GoEmotions + NRC lexicons]
    A --> D[Reader history<br/>last 50 clicks]
    C --> E[Reader emotion profile]
    D --> E
    C --> F[Personal emotion match<br/>reader vs article, minus corpus average]
    E --> F
    A --> G[Base rankers<br/>Meaning, LightGBM, Neural, Combined]
    G --> H[Twin without emotion]
    G --> I[Twin with emotion]
    F --> I
    H --> J[Paired test-day comparison<br/>8 metrics, user-clustered CIs, Holm]
    I --> J
```

What this shows:
Article emotions and the reader's recent clicks give a personal emotion match. Each base ranker is built twice, with and without that match, and the two twins are compared on the same test-day lists.

- **Emotion layer.** GoEmotions (RoBERTa, 28 labels) scores title and abstract separately; scores become 8 emotion percentiles per
  article; NRC EmoLex and VAD lexicons are a second source. Checked against human ratings on SemEval-2007 headlines: Spearman 0.19-0.72,
  higher than the lexicons on every emotion (`6_supporting_evidence/emotion_validation.png`).
- **Personal match.** cos(article, reader profile) - cos(article, corpus mean): how much closer an article is to *this* reader than to the
  average article. Readers without history get the corpus profile, so their match is 0.
- **Twins.** Meaning match (Sentence-BERT) vs + emotion by late fusion; LightGBM LambdaRank vs + reader-relative emotion features; NRMS vs +
  emotion by late fusion per seed; Combined blends. Within each pair only the emotion part differs (the LightGBM twins also share their
  search budget and seeds).
- **Evaluation design.** Train on 9-13 Nov (126,695 impressions), choose settings on 14 Nov (30,270), test once on 15 Nov (73,152).
  Settings are frozen and committed before the single test-day run of each model. Rolling time folds, shuffled-label and shuffled-emotion
  controls, and a previous-days-only feature setting guard against leakage and item memorisation.

Every choice, with its alternatives and evidence, is in the decision log ([docs/decisions.md](docs/decisions.md), D01-D133).

## For researchers and practitioners

- **Reusable emotion re-ranker.** [`src/ranking/emotion_rerank.py`](src/ranking/emotion_rerank.py) adds a capped emotion signal to any
  ranker's candidate list (numpy only). Its presets reproduce our Meaning + emotion and Neural + emotion scores exactly on all 30,270
  validation impressions (1,222,429 candidates, `results/tables/rerank_equivalence_valid.json`). Guide, settings and when not to use it:
  [docs/guides/reranker.md](docs/guides/reranker.md).

  ```python
  from src.ranking.emotion_rerank import emotion_rerank
  r = emotion_rerank(base_scores, candidate_emotions, history_emotions, corpus_mean=catalogue_mean, weight=0.2)  # weight capped at 0.3
  r.order, r.rank_change, r.emotion_contribution
  ```
- **Evaluation checklist.** [docs/guides/evaluation_checklist.md](docs/guides/evaluation_checklist.md): eight checks that kept this study
  honest (twin models, rolling folds, same-day leakage, item-ID features, shuffled controls, freeze then test once, clustered statistics,
  reporting every variant), each with our evidence and a minimum version for small projects.

## Quick start

```bash
git clone https://github.com/smit-savaliya-dev/beyond-keywords-emotion-aware-rec-sys.git
cd beyond-keywords-emotion-aware-rec-sys
python -m venv .venv && .venv\Scripts\activate       # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt                      # requirements-lock.txt: the exact versions used
python scripts/tools/check_setup.py                  # what is installed, what is missing, which run level works

python -m pytest -q                                  # 322 tests; no data, GPU or internet needed
python scripts/show_results.py --final               # the final table, from saved results
python scripts/demo.py rerank-example                # the re-ranker on a 5-article example
```

| Level | Needs | What you can run | Time |
|---|---|---|---|
| 1 | Python 3.11 + packages | tests, result summaries, the demo, every chart rebuilt from saved tables | minutes |
| 2 | + MIND-small (0.2 GB) | the CPU smoke path of the pipeline: `python scripts/run_pipeline.py --only 01_02 01_03 01_04 04_01 04_02 --skip-tests` | 5-9 min |
| 3 | + NRC lexicons, GPU recommended, about 35 GB disk | the full pipeline and the weekly scripts | hours |

Step-by-step reproduction: [docs/guides/reproduction.md](docs/guides/reproduction.md). Requirements, timings and troubleshooting:
[docs/guides/configuration_manual_notes.md](docs/guides/configuration_manual_notes.md).

## Setup

Data is not redistributed (MIND and the NRC lexicons have their own licences).
- **MIND-small**: put `news.tsv` and `behaviors.tsv` in `data/raw/train/` and `data/raw/dev/`, or let pipeline step `01_01` download them.
- **NRC lexicons** (research-only licence, never commit): unzip so these files exist:
  `data/external/nrc/NRC-Emotion-Lexicon/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt` ([EmoLex](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm)) and
  `data/external/nrc/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt` ([NRC VAD](https://saifmohammad.com/WebPages/nrc-vad.html)).
- **SemEval-2007 Task 14** (external validation): downloaded by pipeline step `01_05` into `data/external/semeval2007/` (needs `curl`).
- **Settings**: all paths, seeds (42) and experiment constants are in `src/config.py`; frozen model settings in `results/frozen/`. No API
  keys or environment variables are needed.

## Repository structure

```
src/                  all logic
  config.py           every path, seed and experiment setting
  data/               MIND-small parsing, integrity checks, EDA
  emotion/            GoEmotions scoring, NRC lexicons, emotion specification, SemEval validation
  models/             popularity, TF-IDF, Sentence-BERT, LightGBM rankers and features, NRMS
  ranking/            reader profiles, personal emotion match, fusion, reusable re-ranker
  evaluation/         evaluation path, ranking metrics, paired statistics, subgroups
  utils/              pipeline runner, run registry, charts, terminal summary
scripts/              run_pipeline.py, show_results.py, demo.py
  steps/              numbered scripts in run order: 01 data ... 11 final checks
  tools/              setup check, proof tools, optional checks
tests/                unit/ (small fakes) and integration/ (saved results, docs, layout)
results/              tables/, figures/ (PNG, six folders), figure_data/, frozen/
docs/                 START_HERE, CODE_WALKTHROUGH, decisions; results/, method/, guides/, checks/, history/
config/               frozen emotion specifications (hash-locked)
archive/              superseded charts and tables, proof records
```

## Where to read next

| If you want | Read |
|---|---|
| A guided tour of the code | [docs/START_HERE.md](docs/START_HERE.md), [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) |
| Every model version and the claims allowed | [docs/results/final_results_table.md](docs/results/final_results_table.md) |
| Congruence, diversity and the week-10 analyses | [docs/results/week10_findings.md](docs/results/week10_findings.md) |
| Why the method is what it is | [docs/method/methodology_notes.md](docs/method/methodology_notes.md), [docs/method/changes_from_ca2.md](docs/method/changes_from_ca2.md) |
| Limitations and ethics | [docs/method/limitations.md](docs/method/limitations.md), [docs/method/ethics.md](docs/method/ethics.md) |
| The figures for a talk | [docs/guides/figures_guide.md](docs/guides/figures_guide.md) |
| How results were checked | [docs/checks/code_review.md](docs/checks/code_review.md), [docs/checks/reproducibility_check.md](docs/checks/reproducibility_check.md) |

## Limitations

- One public dataset (MIND-small) and one test day. The test day was looked at again in weeks 7-10, still one run per model.
- News clicks, not ads or purchases; offline evaluation only, no A/B test.
- Emotion comes from text models: GoEmotions was trained on Reddit comments, and there are no human emotion labels for MIND headlines
  (SemEval-2007 agreement is moderate).
- The gains are small, and the congruence analysis is observational.

Ethical use (a capped emotion weight, monitoring emotional diversity, telling readers that tone affects their ranking):
[docs/method/ethics.md](docs/method/ethics.md).

## Citation and licences

> Savaliya, S. (2026). *Beyond Keywords: Emotion-Aware News Ranking.* MSc Data Analytics Research Practicum, National College of Ireland.

Built on: MIND (Wu et al., 2020; research use under its own licence), GoEmotions (Demszky et al., 2020), NRC EmoLex (Mohammad & Turney,
2013) and NRC VAD (Mohammad, 2018), SemEval-2007 Task 14 (Strapparava & Mihalcea, 2007), Sentence-BERT (Reimers & Gurevych, 2019),
LightGBM (Ke et al., 2017) and NRMS (Wu et al., 2019).
