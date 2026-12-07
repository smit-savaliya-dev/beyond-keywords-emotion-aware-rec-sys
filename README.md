# Beyond Keywords: Does Emotional Context Improve Engagement-Based Ranking in Recommender Systems? Evidence from a Comparison of Ranking Models with and without Emotion on Microsoft News Click Logs

**Does matching the emotional tone of a news article to the emotions of a reader's recent clicks rank news better than matching the content alone?**

Smit Gandubhai Savaliya (Student ID 25122371), MSc in Data Analytics (MSc Research Practicum), School of Computing, National College of
Ireland. Supervisor: Abid Yaqoob. December 2026.

**Keywords:** emotion-aware recommendation, news recommendation, learning to rank, emotional congruence, re-ranking, offline evaluation,
MIND dataset

## Contents

1. [At a glance](#at-a-glance)
2. [Project deliverables](#project-deliverables)
3. [Motivation and research gap](#motivation-and-research-gap)
4. [Research question, sub-questions and objectives](#research-question-sub-questions-and-objectives)
5. [Method overview](#method-overview)
6. [Data and time-ordered split](#data-and-time-ordered-split)
7. [Emotion layer](#emotion-layer)
8. [Reader profile and personal emotion match](#reader-profile-and-personal-emotion-match)
9. [Ranking models (twin design)](#ranking-models-twin-design)
10. [Evaluation protocol](#evaluation-protocol)
11. [Results](#results)
12. [Findings by experiment](#findings-by-experiment)
13. [Robustness checks and controls](#robustness-checks-and-controls)
14. [Design decisions and lessons learned](#design-decisions-and-lessons-learned)
15. [Limitations and ethical use](#limitations-and-ethical-use)
16. [Reproducing the results](#reproducing-the-results)
17. [Repository structure](#repository-structure)
18. [Reusable components](#reusable-components)
19. [Tech stack](#tech-stack)
20. [Citation and acknowledgements](#citation-and-acknowledgements)
21. [Licence and data note](#licence-and-data-note)

## At a glance

- **Question.** Each of four ranker families (Meaning, LightGBM, Neural, Combined) is built twice, without and with an emotion signal, and
  the twins are compared on the same held-out day of real news clicks (MIND-small, test day 15 Nov 2019: 73,152 impressions, 50,000
  readers).
- **Answer: yes, a small and consistent gain.** Emotion raises test-day AUC for every family: +0.0040 (Meaning), +0.0051 (LightGBM),
  +0.0053 (Neural) and +0.0023 (Combined). 29 of 32 ranker x metric gains are significant after Holm correction, and none is a
  significant loss.
- **It repeats over time.** The LightGBM gain is positive on all four rolling time folds (+0.0129, +0.0052, +0.0049, +0.0050);
  pooled over the folds it is +0.0075 (95% CI 0.0068 to 0.0081).
- **It is a real reader signal.** Readers click emotionally similar articles: on the validation day the clicked article is the more
  similar one in 63.2% of lists (50.8% with shuffled clicks), and the click rate of the most similar decile is 2.41 times that of the
  least similar.
- **What it does not claim.** The effect is small (d<sub>z</sub> 0.024 to 0.051). With same-day clicks available (real-time setting)
  the LightGBM gain falls to +0.0007 and is not significant. Emotion does not produce the best recommender overall, and congruence is an
  observed association, not a cause.

## Project deliverables

- The final report and the configuration manual are submitted separately to the National College of Ireland.
- This repository: https://github.com/smit-savaliya-dev/beyond-keywords-emotion-aware-rec-sys. The submitted code is the `main` branch
  at its final commit.

## Motivation and research gap

News recommenders mostly match what an article is about: its words, its topic, or a learned embedding of its text. Readers also respond to
how a story feels, and emotion-aware recommendation has been proposed many times, but most studies add emotion to a single model and
compare it with a different baseline, so the gain cannot be separated from other changes. This project isolates the emotion signal: every
ranker is paired with a twin that is identical except for emotion, all choices are made on a validation day, and each final model is run
once on a later test day of real click logs.

## Research question, sub-questions and objectives

**Research question.** To what extent does incorporating emotional context, by matching the emotional tone of candidate items to the
emotional profile of user's recent clicks, improve engagement-based ranking performance beyond content matching, compared with semantic,
gradient-boosted, neural and blended rankers that differ only in the emotion signal, and with keyword and popularity baselines, when
evaluated on real user click logs?

- **SQ1:** Does a reader-item emotion signal exist in click behaviour, and do readers prefer emotionally similar or contrasting content?
- **SQ2:** Does including the signal improve each ranker family over its twin, consistently over time?
- **SQ3:** How do we incorporate emotion in the ranker and when does it stop helping?
- **SQ4:** Which readers and articles benefit, and what does the signal cost in diversity?

| Objective | Sub-question | Experiment | Evidence file(s) | Result in one line |
|---|---|---|---|---|
| O1: build an emotion layer for news and validate it against human ratings | - | 1 | `results/tables/semeval2007_validation.csv`, `story_emotion_mix.csv` | GoEmotions valence agrees with human ratings at Spearman 0.72; label agreement kappa 0.296 vs 0.216 before the neutral fix |
| O2: test for emotional congruence in clicks before any model | SQ1 | 2 | `congruence_vs_contrast_within_impression.csv`, `congruence_vs_contrast_summary.csv`, `emotion_signal_v2.csv` | Readers click emotionally similar articles (63.2% vs 50.8% shuffled; 2.41 times the click rate) |
| O3: compare twin pairs for four ranker families, with Holm-corrected gains and rolling time folds | SQ2 | 3 | `final_metrics_all_models.csv`, `final_emotion_gains_all_metrics.csv`, `v7_fold_evidence.csv`, `v7_fold_pooled.csv` | AUC +0.0023 to +0.0053 for every family; 29 of 32 gains significant, none a loss; positive on all four folds (pooled +0.0075) |
| O4: compare ways of adding emotion, with and without same-day clicks | SQ3 | 4 | `m5_controls_valid.csv`, `m4m5_comparison.csv`, `summary.csv`, `final_emotion_gains_all_metrics.csv` | Reader-relative features and late fusion work, raw item emotion scores memorise items; with same-day clicks the gain is +0.0007 (not significant) |
| O5: find who benefits, measure the diversity cost, and package a reusable re-ranker | SQ4 | 5 | `segments_all_pairs_valid.csv`, `diversity_final_valid.csv`, `rerank_equivalence_valid.json` | Larger gains for sad, angry or fearful clicked articles than joyful ones; own-emotion share in the top 10 up 0.6% to 3.1%; the re-ranker reproduces the saved scores exactly |

All evidence files are in [`results/tables/`](results/tables).

## Method overview

```mermaid
flowchart LR
    A[MIND-small logs] --> B[Time-ordered split]
    B --> C[Candidate features]
    C --> D[Signals including emotion]
    D --> E[Base rankers]
    E --> F[Emotion twins]
    F --> G[Selection on validation]
    G --> H[Paired evaluation]
```

The click logs are split by time; candidate features use behaviour from earlier days only; the signals (keyword, meaning, popularity and
emotion) feed four base rankers; each ranker gets an emotion twin that differs only in the emotion signal; every setting is chosen on
validation and frozen; and each frozen model is run once on the test day and compared with its twin on the same lists.

## Data and time-ordered split

MIND-small (Microsoft News), 65,238 articles. The split follows time, so every model is trained on earlier days than it is tested on.
Source: [`results/tables/final_dataset_overview.csv`](results/tables/final_dataset_overview.csv).

| Part | Days (2019) | Impressions | Candidates | Readers | Use |
|---|---|---|---|---|---|
| Fit (train) | 9 to 13 Nov | 126,695 | 4,621,015 | 46,012 | training, emotion layer choices |
| Validation | 14 Nov | 30,270 | 1,222,429 | 20,179 | every model choice, then frozen |
| Test | 15 Nov | 73,152 | 2,740,998 | 50,000 | one run per frozen model |

An impression is one list of candidate articles shown to a reader, with the reader's clicks as labels. For the LightGBM pair, four
rolling time folds (test days 11 to 14 Nov) check that the gain repeats.

## Emotion layer

- **Classifier.** GoEmotions (`SamLowe/roberta-base-go_emotions`, RoBERTa, 28 labels) scores the title and the abstract of every article
  separately; the two are combined with a title share of 0.5, chosen on the fit and validation days
  (`results/tables/emotion_v2_choice.json`).
- **Eight percentile emotions.** Curiosity, desire, excitement, joy (joy and amusement), optimism, nervousness, annoyance and fear, each
  turned into a percentile rank across all articles. This 8-score vector is the article emotion vector $e_a$ used by every model.
- **Six-class distribution.** The 28 labels are also collapsed into joy, sadness, anger, fear, surprise and neutral, normalised to sum to
  1 (used by one LightGBM feature).
- **Valence.** A probability-weighted mean of the NRC VAD valence of the 27 non-neutral GoEmotions label words (used by one LightGBM
  feature).
- **Labelling rule (reporting only).** An article gets the six-class group of its strongest non-neutral GoEmotions label if that label
  scores at least 0.05, otherwise neutral. Labels are used for charts and breakdowns, never as model inputs.
- **Validation against human ratings** (SemEval-2007 Task 14, 1,000 test headlines; `results/tables/semeval2007_validation.csv`):
  valence Spearman 0.72 for GoEmotions vs 0.50 for NRC VAD; six-class label agreement Cohen's kappa 0.296 with the final rule vs 0.216
  with the original top-label rule. The original rule labelled 81.1% of articles neutral; the final rule labels 39.0% neutral
  (`results/tables/story_emotion_mix.csv`).

## Reader profile and personal emotion match

**Reader profile.** The weighted mean of the emotion vectors of the reader's last $K \le 50$ clicked articles with known emotions:

$$p_u = \frac{\sum_{k=0}^{K-1} \delta^{k}\, e_{h_k}}{\sum_{k=0}^{K-1} \delta^{k}}$$

In plain English: an average of what the reader recently clicked, where $h_0$ is the newest click and older clicks count $\delta^k$ times
as much. Meaning + emotion uses $\delta = 1$ (a plain mean); Neural + emotion and the LightGBM features use $\delta = 0.9$. A reader with
no known history gets the catalogue mean $\bar e$.

**Personal emotion match.**

$$m(u, a) = \cos(e_a, p_u) - \cos(e_a, \bar e)$$

In plain English: how much closer an article's emotion is to this reader than to the average article. A reader without history has
$p_u = \bar e$, so the match is 0 for every candidate and the base ranking is kept.

**Late fusion** (Meaning + emotion and Neural + emotion), within each impression:

$$s(u, a) = \alpha \cdot \mathrm{minmax}\big(s_{\mathrm{base}}(u, a)\big) + (1 - \alpha) \cdot \mathrm{minmax}\big(m(u, a)\big)$$

In plain English: both scores are rescaled to 0 to 1 within the list and mixed, with most of the weight on the base ranker.

## Ranking models (twin design)

Within each pair only the emotion part differs. Codes are the names of the frozen settings in [`results/frozen/`](results/frozen) and of
the rows in `results/tables/final_metrics_all_models.csv`.

| Family | Without emotion | With emotion | Base model | How emotion is added |
|---|---|---|---|---|
| Meaning | Meaning match (`M2_sbert`) | Meaning + emotion (`M3b_plus`) | Sentence-BERT (`all-mpnet-base-v2`) similarity between the candidate title and the reader's clicked titles | Late fusion, $\alpha = 0.8$, profile = plain mean of the last 50 clicks |
| LightGBM | LightGBM (`M4v6_R1`) | LightGBM + emotion (`M5v6_R1`) | LightGBM LambdaRank on 29 features: popularity and exposure from previous days, keyword and meaning scores, category affinity, list context, within-list ranks | 13 reader-relative emotion features (42 in total): plain, personal and reader-specific versions of three match measures (8-score cosine, six-class divergence, valence distance), history consistency, a persona cluster and a residual match |
| Neural | Neural (`M6_nrms`) | Neural + emotion (`M7d_nrms_emotion_fusion`) | NRMS, 3 seeds (42, 43, 44) | Late fusion per seed ($\alpha$ = 0.75, 0.8, 0.8, cross-fitted over two halves of the validation readers), mean over seeds |
| Combined | Combined (`B0_R1`) | Combined + emotion (`B1_R1_same_weight`) | Within-list z-scores of LightGBM and Neural, blended with weight 0.6 on LightGBM | The same blend (weight 0.6) of LightGBM + emotion and the earlier gated NRMS emotion variant (`M7b_nrms_emotion_gated`) |
| Baselines | Popularity (`M0_popularity`), Keyword match (`M1_tfidf`, TF-IDF) | - | - | no emotion twin |

**Note on the Combined pair.** Combined + emotion blends LightGBM + emotion with the earlier gated NRMS emotion variant (M7b), not with the
final Neural + emotion (M7d): the Combined pair was fixed at one blend weight (D97, 11 Nov) before M7d was developed (D105 to D107,
16 to 18 Nov). Both Combined twins use the same blend weight, so the pair still differs only in emotion. A later, secondary comparison
that blends with M7d is recorded in D111 to D112 of the decision log (`results/decisions.md`).

## Evaluation protocol

| Metric | Meaning |
|---|---|
| AUC | chance that a clicked article is ranked above a non-clicked one in the same list; 0.50 = random |
| MRR | how high the clicks appear (1 / position of the click) |
| nDCG@5, nDCG@10 | quality of the order of the top 5 / top 10, with more credit for clicks near the top |
| P@5 | share of the top 5 that was clicked |
| R@10 | share of the clicks found in the top 10 |
| HR@5, HR@10 | share of lists with at least one click in the top 5 / top 10 |

- **Paired comparison.** Each metric is computed per impression for both twins on the same lists; the gain is the mean per-impression
  difference (emotion model minus twin).
- **Statistics.** Paired t-test with 95% confidence intervals clustered by reader; Holm correction over all 32 tests of the standard
  setting (4 pairs x 8 metrics; the real-time setting is its own family of 8); effect size Cohen's $d_z$.
- **Leakage rules.** In the standard setting every behaviour feature is counted from previous days only (before 00:00 of the list's
  day). The emotion features of the final LightGBM model are reader-relative; no raw item-level emotion score is a feature.
- **Freeze, then test once.** Every setting is chosen on the validation day, saved with a hash in `results/frozen/`, and recorded in the
  decision log before the single test-day run of that model (a guard in `src/utils/run_registry.py` refuses a test-day run without it).
- **Two settings.** Standard: previous days only (the main setting). Real-time: the LightGBM twins also use earlier clicks from the same
  day.

## Results

Test day (15 Nov 2019; 73,152 impressions, 50,000 readers), standard setting. Gain = emotion model minus its twin on the same lists; 95%
CI clustered by reader; all four AUC gains have Holm p below 1e-8.

| Model | AUC without | AUC with | AUC gain (95% CI) | nDCG@10 without | nDCG@10 with |
|---|---|---|---|---|---|
| Popularity (baseline) | 0.5890 | - | - | 0.3506 | - |
| Keyword match, TF-IDF (baseline) | 0.5744 | - | - | 0.3554 | - |
| Meaning | 0.6253 | 0.6293 | **+0.0040** (+0.0034 to +0.0046) | 0.3850 | 0.3865 |
| LightGBM | 0.6645 | **0.6696** | **+0.0051** (+0.0043 to +0.0058) | 0.4164 | **0.4198** |
| Neural | 0.6082 | 0.6136 | **+0.0053** (+0.0046 to +0.0061) | 0.3658 | 0.3687 |
| Combined | 0.6628 | 0.6651 | **+0.0023** (+0.0016 to +0.0030) | 0.4159 | 0.4177 |
| LightGBM, real-time setting | 0.7111 | 0.7118 | +0.0007 (+0.0001 to +0.0014), Holm p = 0.069, not significant | 0.4626 | 0.4611 |

Sources: [`final_metrics_all_models.csv`](results/tables/final_metrics_all_models.csv) and
[`final_emotion_gains_all_metrics.csv`](results/tables/final_emotion_gains_all_metrics.csv) (all 8 metrics). Of the 32 standard-setting
gains, 29 are significant after Holm correction and none is a significant loss; the three not significant are Meaning on P@5, HR@5 and
HR@10.

![AUC gain from emotion per family with 95% intervals](results/figures/3_results/11_emotion_gain_auc.png)

![Emotion gain on every metric for every family, with Holm-corrected significance](results/figures/3_results/02_emotion_gain_table.png)

Every chart, with its take-away and the script that builds it: [`results/figures/README.md`](results/figures/README.md).

## Findings by experiment

**Experiment 1: the emotion layer (O1).** The original top-label rule called 81.1% of articles neutral; scoring title and abstract
separately with an intensity threshold brings this to 39.0% and raises agreement with human emotion labels from kappa 0.216 to 0.296.
GoEmotions agrees with human ratings better than the NRC lexicons on every emotion, with valence Spearman 0.72.
Figures: `results/figures/2_data/neutral_fix.png`, `results/figures/6_supporting_evidence/emotion_validation.png`.

**Experiment 2: congruence in clicks (O2, SQ1).** Before any model, clicked articles match the reader's profile better than skipped ones
in the same list (personal match $d_z$ 0.25 on the fit days, 0.24 on validation). Readers prefer emotionally similar content: the clicked
article is the more similar one in 63.2% of validation lists (50.8% with shuffled clicks), and the click rate rises 2.41 times from the
least to the most similar decile. The pattern holds within categories and within popularity groups.
Figures: `results/figures/2_data/emotion_match_signal.png`, `results/figures/4_analysis/congruence_curve.png`.

**Experiment 3: twin comparison (O3, SQ2).** Every family gains on the test day (table above). For LightGBM the gain is positive on all
four rolling folds (+0.0129, +0.0052, +0.0049, +0.0050), each above the seed noise of the twin (SD 0.0021); pooled over the four folds
the gain is +0.0075 (95% CI 0.0068 to 0.0081, bootstrap by reader; `results/tables/v7_fold_pooled.csv`).
Figures: `results/figures/3_results/11_emotion_gain_auc.png`, `results/figures/6_supporting_evidence/fold_evidence.png`.

**Experiment 4: how to add emotion, and when it stops helping (O4, SQ3).**
- Raw item emotion scores as LightGBM features gained on validation but lost on the test day (week-6 LightGBM + emotion minus its twin:
  -0.0030 AUC, `m4m5_comparison.csv`): they acted as item identifiers (see the item-identity swap below).
- Reader-relative features (the final LightGBM + emotion) and late fusion (Meaning + emotion, Neural + emotion) give the test-day gains.
- Emotion inside the NRMS network (the gated variant M7b) scored 0.6085 on the test day, no better than the same model with shuffled
  item emotions (0.6091, `summary.csv`); late fusion of the same signal gives +0.0053.
- With same-day clicks (real-time setting) the LightGBM gain shrinks to +0.0007 and is not significant: recent clicks already carry most
  of the signal.

Figure: `results/figures/3_results/10_two_settings.png`.

**Experiment 5: who benefits and at what cost (O5, SQ4).**
- On the validation day (exploratory), the gain is larger when the clicked article's dominant emotion is sadness, anger or fear than when
  it is joy, for the Meaning, LightGBM and Neural pairs (`segments_all_pairs_valid.csv`).
- The diversity cost is small (validation day, `diversity_final_valid.csv`): the share of the reader's own dominant emotion in the top 10
  rises by 0.6% to 3.1%, emotion variety changes by less than 1%, and catalogue coverage does not fall for any pair.
- The reusable re-ranker (below) reproduces the saved Meaning + emotion and Neural + emotion scores exactly on all 30,270 validation
  impressions (1,222,429 candidates, `rerank_equivalence_valid.json`).

Figures: `results/figures/4_analysis/gain_by_segment_all_pairs.png`, `results/figures/4_analysis/diversity_final.png`.

## Robustness checks and controls

| Check | What it shows | Source |
|---|---|---|
| Rolling time folds | The LightGBM gain is positive on four test days (11 to 14 Nov), not only on 15 Nov; pooled +0.0075 (95% CI 0.0068 to 0.0081) | `results/tables/v7_fold_evidence.csv`, `v7_fold_pooled.csv` |
| Seed noise | Each fold gain is larger than the seed-to-seed spread of the twin (SD 0.0021 in the standard setting) | `results/tables/v7_fold_means.csv` |
| Cross-fitted $\alpha$ | The Neural + emotion weight is chosen on one half of the validation readers and checked on the other, so it is not tuned on the readers it is scored on | `results/frozen/M7d_nrms_emotion_fusion.json` |
| Shuffled clicks | With clicks shuffled inside each test-day list, the LightGBM and Combined twins score 0.501 to 0.502 AUC (chance) | `results/tables/v7_dev_shuffled_controls.csv` |
| Shuffled emotion | With the emotion vectors permuted across articles, late fusion loses the gain: 0.6407 on validation, the same as Neural without emotion, vs 0.6468 for Neural + emotion | `results/tables/summary.csv` |
| Item-identity swap | Swapping emotion vectors between articles kept about half of the early LightGBM gain on validation (+0.0076 of +0.0141): raw item emotion scores were memorising articles, which is why the final model uses reader-relative features only | `results/tables/m5_controls_valid.csv` |
| Congruence control | With shuffled clicks the similar-article share falls from 63.2% to 50.8% | `results/tables/congruence_vs_contrast_within_impression.csv` |

## Design decisions and lessons learned

- **Why twins.** A gain over a different baseline mixes emotion with every other change. A twin that differs only in emotion (same data and
  lists and, for the trained models, the same search budget and seeds) makes the gain attributable to emotion.
- **Why a time split.** Recommenders are used on tomorrow's news. Training on 9 to 13 Nov, choosing on 14 Nov and testing on 15 Nov keeps
  every future click out of training and model choice.
- **Why late fusion and reader-relative features beat raw item emotion scores.** Raw item scores let a tree model recognise individual
  articles; that helped on validation, which shares most candidates with the training days, and failed on the test day. A match that is
  defined relative to the reader cannot identify an article on its own.
- **Why a clustered t-test instead of Wilcoxon.** With 1 to 2 clicks against about 35 non-clicks per list, the per-list differences are
  skewed. On the fit days with labels shuffled, Wilcoxon gave 93 false positives out of 101 checks and the t-test gave 0 (decision D09 in
  `results/decisions.md`). Clustering by reader accounts for readers with many lists.
- **Why the best overall model is not claimed.** An earlier LightGBM without emotion (week 6) scored 0.6739 AUC on the test day, above the
  final LightGBM + emotion (0.6696). It was correctly not chosen, because every choice was made on validation. The claim is that emotion
  beats its fairly tuned twin, not that it gives the best recommender.
- **Report every variant.** Variants that did not help (emotion inside NRMS, raw item emotion features) are reported with the ones that did.

## Limitations and ethical use

- One public dataset (MIND-small) and one test day; the test day was analysed again after the first runs, still with one run per model.
- News clicks only, offline evaluation only, no online test.
- Emotion comes from a text model trained on Reddit comments; there are no human emotion labels for MIND headlines, and agreement with
  SemEval-2007 ratings is moderate.
- The gains are small, the segment breakdowns are exploratory, and the congruence analysis is observational.
- **Ethical use.** Matching emotions can reinforce a reader's mood, so the reusable re-ranker caps the emotion weight at 0.3, emotional
  diversity of the top 10 should be monitored, and readers should be told that emotional tone affects their ranking.

## Reproducing the results

**Requirements.** Python 3.11 (results produced with 3.11.9); the packages in `requirements.txt` (exact versions in
`requirements-lock.txt`). A CUDA GPU is optional and only speeds up emotion scoring, Sentence-BERT encoding and NRMS.

```bash
git clone https://github.com/smit-savaliya-dev/beyond-keywords-emotion-aware-rec-sys.git
cd beyond-keywords-emotion-aware-rec-sys
python -m venv .venv
.venv\Scripts\activate                     # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/tools/check_setup.py        # what is installed, what is missing, which run level works
```

| Level | Needs | What you can run |
|---|---|---|
| 1 | Python and packages only | `python -m pytest -q` (322 tests; without the local data, 5 data-dependent tests are skipped), `python scripts/show_results.py --final`, `python scripts/demo.py rerank-example`, and every chart rebuilt from the saved tables (below) |
| 2 | + MIND-small | the CPU path of the pipeline: `python scripts/run_pipeline.py --only 01_02 01_03 01_04 04_01 04_02 --skip-tests` |
| 3 | + NRC lexicons, GPU recommended | `python scripts/run_pipeline.py` and the numbered scripts in `scripts/steps/` in order |

Rebuild the final charts from the saved tables (no training, no test-day scoring):

```bash
python scripts/steps/07_07_final_figures.py
python scripts/steps/08_04_results_figures.py
python scripts/steps/10_01_congruence_contrast.py --figures
python scripts/steps/10_02_diversity_final.py --figures
python scripts/steps/11_02_segments_all_pairs.py --figure
```

**Data setup.** Data is not redistributed.
- **MIND-small:** put `news.tsv` and `behaviors.tsv` in `data/raw/train/` and `data/raw/dev/`, or let pipeline step `01_01` download
  them.
- **NRC EmoLex and NRC VAD** (research-only licence, never commit them): unzip so that
  `data/external/nrc/NRC-Emotion-Lexicon/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt` and
  `data/external/nrc/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt` exist
  ([EmoLex](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm), [NRC VAD](https://saifmohammad.com/WebPages/nrc-vad.html)).
- **SemEval-2007 Task 14:** downloaded by pipeline step `01_05` into `data/external/semeval2007/` (needs `curl`).
- **Settings:** every path, seed (42) and experiment constant is in `src/config.py`; frozen model settings are in `results/frozen/`. No
  API keys or environment variables are needed.

The full step-by-step setup, run times and troubleshooting are in the configuration manual submitted with the report.

## Repository structure

```
src/                      all logic
  config.py               every path, seed and experiment setting
  data/                   MIND-small parsing, integrity checks, exploratory analysis
  emotion/                GoEmotions scoring, NRC lexicons, emotion specification, SemEval validation
  models/                 popularity, TF-IDF, Sentence-BERT, LightGBM rankers and features, NRMS
  ranking/                reader profiles, personal emotion match, fusion, reusable re-ranker
  evaluation/             evaluation path, ranking metrics, paired statistics, subgroups
  utils/                  pipeline runner, run registry, charts, terminal summary
scripts/                  run_pipeline.py, show_results.py, demo.py
  steps/                  numbered scripts in run order (01 data ... 11 final checks)
  tools/                  setup check, logic-unchanged proof, snapshot and optional checks
tests/                    unit/ (small fakes) and integration/ (saved results, layout, links)
results/                  everything the report is built from
  tables/                 every result table
  figures/                final charts in six folders
  figure_data/            the numbers behind each chart
  frozen/                 frozen settings of every model
  decisions.md            the decision log (D01 onwards)
  annotation/, records/   the manual annotation sample and the proof records
config/                   frozen emotion specifications (hash-locked)
data/                     local only, git-ignored (raw MIND-small, lexicons, prepared tables)
```

## Reusable components

**Emotion re-ranker.** [`src/ranking/emotion_rerank.py`](src/ranking/emotion_rerank.py) re-orders any ranker's candidate list by the
personal emotion match (numpy only). The emotion weight is capped at 0.3 so that emotion stays a small adjustment; with an empty history
the base order is kept. Its presets reproduce the project's Meaning + emotion and Neural + emotion scores exactly.

```python
from src.ranking.emotion_rerank import emotion_rerank

r = emotion_rerank(base_scores, candidate_emotions, history_emotions,
                   corpus_mean=catalogue_mean, weight=0.2)   # weight must not exceed max_weight=0.3
r.order, r.rank_change, r.emotion_contribution
```

**Evaluation checklist** for adding any signal to a recommender:

1. **Twin models:** compare with a twin that differs only in the new signal, with the same search budget and seeds.
2. **Rolling folds:** repeat the comparison on several time folds, not one split.
3. **Same-day leakage:** count behaviour features from earlier days only, and report a real-time setting separately.
4. **Item-identity features:** check that the signal cannot identify individual items (swap it between items and see what remains).
5. **Shuffled controls:** shuffle clicks within each list and shuffle the signal across items; both should fall to chance.
6. **Freeze, then test once:** choose everything on validation, save it, then run the test day once per model.
7. **Clustered statistics:** paired tests with intervals clustered by reader, Holm correction, effect sizes.
8. **Report every variant:** include the variants that did not help.

## Tech stack

- **Python 3.11**: the whole project.
- **pandas, NumPy, PyArrow**: data handling and Parquet files.
- **SciPy**: paired tests and statistics.
- **scikit-learn**: TF-IDF baseline and clustering.
- **PyTorch**: NRMS and model inference.
- **Hugging Face Transformers**: GoEmotions emotion scoring.
- **sentence-transformers**: Sentence-BERT encoding (optional checking tool).
- **LightGBM**: LambdaRank learning-to-rank models.
- **Optuna**: hyperparameter search for the LightGBM twins.
- **Matplotlib**: every chart.
- **pytest**: the test suite.

## Citation and acknowledgements

> Savaliya, S.G. (2026) *Beyond Keywords: Does Emotional Context Improve Engagement-Based Ranking in Recommender Systems? Evidence from a
> Comparison of Ranking Models with and without Emotion on Microsoft News Click Logs*. MSc Research Practicum, MSc in Data Analytics.
> School of Computing, National College of Ireland.

Built on: MIND (Wu et al., 2020), GoEmotions (Demszky et al., 2020), NRC EmoLex (Mohammad and Turney, 2013) and NRC VAD (Mohammad, 2018),
SemEval-2007 Task 14 (Strapparava and Mihalcea, 2007), Sentence-BERT (Reimers and Gurevych, 2019), LightGBM (Ke et al., 2017) and NRMS
(Wu et al., 2019). Thanks to my supervisor, Abid Yaqoob, and to the School of Computing, National College of Ireland.

## Licence and data note

The datasets and lexicons are not redistributed in this repository and keep their own licences: MIND under its research licence, the NRC
lexicons under their research-only licence, and SemEval-2007 under its own terms. Model weights are downloaded from their original sources
on first use.
