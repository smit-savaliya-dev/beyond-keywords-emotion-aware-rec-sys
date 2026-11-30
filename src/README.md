# Source modules (`src/`)

All logic lives here; scripts are thin wrappers. Every module has a docstring (its first line is shown). Most have their own test file `tests/test_<module>.py`;
`behaviour_runs`, `eda`, `nrms_runs` and `provenance` are covered only through the scripts and checks that use them. Constants and paths: `config.py` only. Start with the files marked **(start here)**.

## Configuration and running

| Module | What |
|---|---|
| `config.py` **(start here)** | Every constant of the project in one place: paths, seeds, model grids, emotion settings, chart lists. |
| `pipeline.py` | Make-style step runner: a step reruns only when its inputs, code, arguments or outputs changed. |
| `run_registry.py` | Run log, frozen model settings and the once-only dev guard shared by every model script. |
| `provenance.py` | Provenance helpers: file hashes and the run information (time, versions, git commit) stored with results. |
| `snapshot.py` | Results snapshot: copy tables and emotion outputs, then prove a later rebuild reproduces them. |
| `logic_check.py` | Proof that a presentation-only edit changed no logic: compare Python files as normalised syntax trees. |

## Data

| Module | What |
|---|---|
| `data.py` | MIND-small loading and preparation: news, behaviours, one row per candidate (impression) and the integrity checks. |
| `eda.py` | EDA figures for MIND-small: six individual captioned PNGs plus one combined overview. |

## Emotion layer

| Module | What |
|---|---|
| `emotion.py` | GoEmotions (28 labels) -> 6 emotion classes, plus resumable corpus labelling. |
| `emotion_features.py` | Weighted title/abstract GoEmotions layer: field texts, weighted raw scores, go_* and go_dist_* features. |
| `emotion_v2.py` | Emotion layer v2: title-weight / threshold grid on saved raw scores, selection rule (D30), labels and intensity. |
| `emotion_spec.py` | Versioned emotion specification for M3/M5/M7 (config/emotion_spec_v<N>.json) and the replication rule. |
| `lexicon.py` | NRC EmoLex and NRC VAD loaders plus the tokeniser used for lexicon matching. |
| `label_thresholds.py` | Threshold views of the emotion labels on the full corpus (item-level, no labels, no clicks). |
| `agreement.py` | Agreement between emotion labels: Cohen's kappa with a bootstrap interval, accuracy and macro-F1. |
| `semeval.py` | External validation on SemEval-2007 Task 14 Affective Text (Strapparava & Mihalcea, 2007): loading, gold classes, rules, verdict. |
| `diagnostics.py` | Item-level diagnostics of the emotion feature table: distributions and cross-source correlations. |

## Reader profiles, congruence and behavioural features

| Module | What |
|---|---|
| `congruence.py` **(start here)** | User emotion profiles from click HISTORY only, and item-profile congruence (cosine, negative KL). |
| `behaviour.py` **(start here)** | User-behaviour features for the week-7 experiments (plan v5, spec v5): consistency, window and same-day profiles, drift, item exposure, time slots and personas. |
| `behaviour_runs.py` | Shared run context for the week-7 experiments: one part's candidates, profiles, emotion vectors and M2 scores, plus the M3-style fusion and fast evaluation used by every experiment script. |
| `click_signal.py` | Descriptive click-signal tests: within-impression clicked-minus-unclicked feature differences. |
| `recency.py` | True recency (D39): emotional context from the user's clicks in EARLIER impressions of the log. |
| `same_day.py` **(start here)** | Same-day signal audit (final check): which M4v6 features use clicks or impressions from the day being scored, and previous-days-only versions of them. |
| `ltr_v6.py` | Week-8 tree models (plan v6): the extra no-emotion features of M4v6, the user-relative emotion features of M5v6, rolling-origin folds, Optuna tuning with a fixed budget, fold evaluation and the final retrain on days 9-14. |

## Models

| Module | What |
|---|---|
| `baselines.py` | M0 popularity (smoothed CTR) and M1 TF-IDF (history profile cosine). |
| `sbert.py` | M2 Sentence-BERT: resumable corpus encoding and history-profile cosine scores. |
| `fusion.py` | M3 late fusion: emotion score variants, per-impression min-max and the checks of D54. |
| `emotion_rerank.py` | **Reusable** emotion re-ranker for one candidate list (numpy only, no project paths): `build_profile`, `personal_match`, `emotion_rerank`, `PRESETS` for M3b+ and M7d; reproduces both exactly on validation (D124-D125). Guide: `docs/guides/reranker.md`. |
| `lightgbm_ranker.py` | M4 and M5: LightGBM ranker features, the time-safe popularity feature, negative sampling and training (D63-D67). |
| `nrms.py` | NRMS (Wu et al., 2019) for M6, and its emotion variants for M7 (plan v6, stages 3 and 4). |
| `nrms_runs.py` | Data preparation, training (checkpointed, resumable, AMP) and scoring for NRMS M6 and M7 (plan v6). |

## Evaluation

| Module | What |
|---|---|
| `evaluate.py` **(start here)** | The one evaluation path every model goes through. |
| `metrics.py` **(start here)** | Per-impression ranking metrics (official MIND definitions). |
| `final_eval.py` | Final multi-metric evaluation from SAVED final dev predictions (no training, no new dev scoring of any model). |
| `subgroups.py` | Subgroup evaluation for the week-7 experiments: metrics per group, the gain of one model over another per group with a user-level bootstrap CI, trend tests and the shuffled-label control. |
| `where_it_helps.py` | RQ5, descriptive: where one model differs from another on dev (D56, D68). |

## Statistics

| Module | What |
|---|---|
| `stats.py` **(start here)** | Paired model comparison on per-impression metrics, and Holm correction. |

## Charts and summaries

| Module | What |
|---|---|
| `plot_style.py` | One naming and colour scheme for every final chart (scripts/07_final_figures.py). |
| `behaviour_charts.py` | Charts for the week-7 behaviour experiments, white background, light gridlines, Okabe-Ito colours (no red or green), large fonts, a plain-language title and a one-line caption (what it shows, what to take away). |
| `results_charts.py` | The results charts for the supervisor, built from saved tables only, with captions computed from the same numbers. |
| `story_charts.py` | The eight story charts on the data and emotion layer, in one academic style. |
| `results_tables.py` | Summary tables built from saved per-impression results. |
| `terminal_summary.py` | Terminal summary of the project, built only from saved result tables. |
