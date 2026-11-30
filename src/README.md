# Source code (`src/`)

All logic lives here; the scripts in `scripts/` are thin wrappers that call it. Every module has a docstring (its first paragraph is shown).
Settings, paths, seeds and experiment constants are in **`config.py`** only. Imports are absolute: `from src.ranking.fusion import fuse`.
Unit tests: `tests/unit/test_<module>.py` (small fakes); `behaviour_runs`, `eda`, `nrms_runs` and `provenance` are covered through the
integration tests and the scripts that use them. Start with the files marked **(start here)**.

| File | What |
|---|---|
| `config.py` **(start here)** | Every constant of the project in one place: paths, seeds, model grids, emotion settings, chart lists. |

## `data/`: Data loading and preparation: MIND-small parsing, integrity checks and the exploratory analysis.

| Module | What |
|---|---|
| `eda.py` | EDA figures for MIND-small: six individual captioned PNGs plus one combined overview. |
| `mind.py` | MIND-small loading and preparation: news, behaviours, one row per candidate (impression) and the integrity checks. |

## `emotion/`: Emotion detection and labelling: GoEmotions scoring, NRC lexicon features, the emotion specification and its validation on SemEval-2007.

| Module | What |
|---|---|
| `agreement.py` | Agreement between emotion labels: Cohen's kappa with a bootstrap interval, accuracy and macro-F1. |
| `diagnostics.py` | Item-level diagnostics of the emotion feature table: distributions and cross-source correlations. |
| `emotion_features.py` | Weighted title/abstract GoEmotions layer: field texts, weighted raw scores, go_* and go_dist_* features. |
| `emotion_spec.py` | Versioned emotion specification for M3/M5/M7 (config/emotion_spec_v<N>.json) and the replication rule. |
| `emotion_v2.py` | Emotion layer v2: title-weight / threshold grid on saved raw scores, selection rule (D30), labels and intensity. |
| `goemotions.py` | GoEmotions (28 labels) -> 6 emotion classes, plus resumable corpus labelling. |
| `label_thresholds.py` | Threshold views of the emotion labels on the full corpus (item-level, no labels, no clicks). |
| `lexicon.py` | NRC EmoLex and NRC VAD loaders plus the tokeniser used for lexicon matching. |
| `semeval.py` | External validation on SemEval-2007 Task 14 Affective Text (Strapparava & Mihalcea, 2007): loading, gold classes, rules, verdict. Headlines only: this validates the title part of the MIND scoring. Trial selects, test reports (D46-D48). |

## `models/`: Recommendation models: popularity and TF-IDF baselines, Sentence-BERT, LightGBM rankers and their features, NRMS.

| Module | What |
|---|---|
| `baselines.py` | M0 popularity (smoothed CTR) and M1 TF-IDF (history profile cosine). No emotion. |
| `lightgbm_ranker.py` | M4 and M5: LightGBM ranker features, the time-safe popularity feature, negative sampling and training (D63-D67). |
| `ltr_v6.py` | Week-8 tree models (plan v6): the extra no-emotion features of M4v6, the user-relative emotion features of M5v6, rolling-origin folds, Optuna tuning with a fixed budget, fold evaluation and the final retrain on days 9-14. |
| `nrms.py` | NRMS (Wu et al., 2019) for M6, and its emotion variants for M7 (plan v6, stages 3 and 4). |
| `nrms_runs.py` | Data preparation, training (checkpointed, resumable, AMP) and scoring for NRMS M6 and M7 (plan v6). |
| `same_day.py` **(start here)** | Same-day signal audit (final check): which M4v6 features use clicks or impressions from the day being scored, and previous-days-only versions of them. |
| `sbert.py` | M2 Sentence-BERT: resumable corpus encoding and history-profile cosine scores. Encoder pretrained, never fitted (D50). |

## `ranking/`: Ranking and matching logic: reader emotion profiles, the personal emotion match, late fusion and the reusable re-ranker.

| Module | What |
|---|---|
| `behaviour.py` **(start here)** | User-behaviour features for the week-7 experiments (plan v5, spec v5): consistency, window and same-day profiles, drift, item exposure, time slots and personas. Every feature is time-causal: it uses the history column (which ends before the log period) or events with a timestamp strictly earlier than the impression. |
| `behaviour_runs.py` | Shared run context for the week-7 experiments: one part's candidates, profiles, emotion vectors and M2 scores, plus the M3-style fusion and fast evaluation used by every experiment script. |
| `congruence.py` **(start here)** | User emotion profiles from click HISTORY only, and item-profile congruence (cosine, negative KL). |
| `emotion_rerank.py` **(start here)** | Emotion re-ranking: re-order a ranker's candidate list by how well each article matches the reader's emotional reading history. |
| `fusion.py` | M3 late fusion: emotion score variants, per-impression min-max and the checks of D54. |
| `recency.py` | True recency (D39): emotional context from the user's clicks in EARLIER impressions of the log. |

## `evaluation/`: Evaluation: the one evaluation path, ranking metrics, paired statistics, subgroups and click-signal tests.

| Module | What |
|---|---|
| `click_signal.py` | Descriptive click-signal tests: within-impression clicked-minus-unclicked feature differences. |
| `evaluate.py` **(start here)** | The one evaluation path every model goes through. |
| `final_eval.py` | Final multi-metric evaluation from SAVED final dev predictions (no training, no new dev scoring of any model). |
| `metrics.py` **(start here)** | Per-impression ranking metrics (official MIND definitions). |
| `results_tables.py` | Summary tables built from saved per-impression results. |
| `stats.py` **(start here)** | Paired model comparison on per-impression metrics, and Holm correction. |
| `subgroups.py` | Subgroup evaluation for the week-7 experiments: metrics per group, the gain of one model over another per group with a user-level bootstrap CI, trend tests and the shuffled-label control. |
| `where_it_helps.py` | RQ5, descriptive: where one model differs from another on dev (D56, D68). Nothing here selects or changes a model. |

## `utils/`: Shared utilities: the pipeline runner, run registry and frozen settings, provenance, result snapshots, charts and the terminal summary.

| Module | What |
|---|---|
| `behaviour_charts.py` | Charts for the week-7 behaviour experiments: white background, light gridlines, Okabe-Ito colours (no red or green), large fonts, a plain-language title and a one-line caption (what it shows, what to take away). |
| `logic_check.py` | Proof that a presentation-only edit changed no logic: compare Python files as normalised syntax trees. |
| `pipeline.py` | Make-style step runner: a step reruns only when its inputs, code, arguments or outputs changed. |
| `plot_style.py` | One naming and colour scheme for every final chart (scripts/steps/07_07_final_figures.py). |
| `provenance.py` | Provenance helpers: file hashes and the run information (time, versions, git commit) stored with results. |
| `results_charts.py` | The results charts for the supervisor, built from saved tables only, with captions computed from the same numbers. |
| `run_registry.py` | Run log, frozen model settings and the once-only dev guard shared by every model script. |
| `snapshot.py` | Results snapshot: copy tables and emotion outputs, then prove a later rebuild reproduces them. |
| `story_charts.py` | The eight story charts on the data and emotion layer, in one academic style. |
| `terminal_summary.py` | Terminal summary of the project, built only from saved result tables. |
