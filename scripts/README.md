# Scripts

Entry points here: `run_pipeline.py`, `show_results.py`, `demo.py`. The numbered scripts (sections 01-11 below) are in **`steps/`**, run
as `python scripts/steps/<name>.py`; helpers are in `tools/`. Thin scripts in run order; all logic is in `src/`. Step id = file name
without `.py`. Each script's docstring lists what it reads, writes
and its options. **Kind:** *pipeline* = run by `python scripts/run_pipeline.py` (fit and validation only); *by hand* = run once in order,
outside the pipeline; *tool* = helper. **Test day:** how the script touches the test day (15 Nov), if at all.


## 01 Data

| Script | What | Kind | Test day |
|---|---|---|---|
| `01_01_download_mind.py` | Download and unzip MIND-small into data/raw/ (skips what is already there). | pipeline (fit / valid) | never |
| `01_02_prepare_mind.py` | Parse MIND-small into parquet tables and verify the counts and ids. | pipeline (fit / valid) | never |
| `01_03_harness_check.py` | Prove the evaluation harness on real data with fake models whose results are known in advance. | pipeline (fit / valid) | `--part dev` / `--parts dev` by hand only; the pipeline runs valid |
| `01_04_eda.py` | EDA figures for MIND-small. | pipeline (fit / valid) | never |
| `01_05_download_semeval.py` | Download SemEval-2007 Task 14 Affective Text (Strapparava & Mihalcea, 2007) and verify its checksum. | pipeline (fit / valid) | never |

## 02 Emotion layer

| Script | What | Kind | Test day |
|---|---|---|---|
| `02_01_label_combined.py` | Baseline emotion labels: GoEmotions on title + abstract as one text. Resumable (re-run to continue). | pipeline (fit / valid) | never |
| `02_02_score_fields.py` | Score titles and abstracts separately with GoEmotions, combine them with the field weights, build go_* features. | pipeline (fit / valid) | never |
| `02_03_lexicon_features.py` | NRC EmoLex and VAD features (title and abstract weighted) and the classifier-derived go_vad_* features. | pipeline (fit / valid) | never |
| `02_04_merge_features.py` | Merge all item-level emotion features into one table. Uses saved outputs only; no model re-run. | pipeline (fit / valid) | never |
| `02_05_diagnostics.py` | Item-level diagnostics of the emotion features: distributions, cross-source and title-vs-abstract correlations. No clicks. | pipeline (fit / valid) | never |
| `02_06_thresholds.py` | Item-level threshold sensitivity (no labels, no clicks): class shares on the full corpus for every pre-declared threshold. | pipeline (fit / valid) | never |
| `02_07_v2_grid.py` | Title-weight and threshold grid on the saved raw 28 scores (no GPU), with selection rule D30. | pipeline (fit / valid) | never |
| `02_08_v2_features.py` | Build the v2 emotion tables for the setting chosen by D30. New files only; v1 is untouched. | pipeline (fit / valid) | never |
| `02_09_label_variants.py` | Stance-excluded labelling variants (D38): v2b ignores approval and disapproval, v2c also realization. | pipeline (fit / valid) | never |
| `02_10_semeval_score.py` | Score the SemEval-2007 headlines with GoEmotions (same model and max_length as MIND). Resumable; MIND is not touched. | pipeline (fit / valid) | never |

## 03 Analysis (fit and valid)

| Script | What | Kind | Test day |
|---|---|---|---|
| `03_01_click_signal.py` | Does emotion relate to clicks? Descriptive signal analysis on the fit part only (valid and dev are never loaded). | pipeline (fit / valid) | never |
| `03_02_congruence.py` | Congruence signal on the fit part only: is a candidate closer to the user's history profile when clicked (dz > 0) | pipeline (fit / valid) | never |
| `03_03_spec_v1_replication.py` | Valid-set replication of the spec v1 candidates (D27), on the valid part only (dev is never read). | pipeline (fit / valid) | never |
| `03_04_spec_v2_replication.py` | Re-apply the D27 replication rule on the v2 features (fit, then valid; dev is never read), per D32. | pipeline (fit / valid) | never |
| `03_05_context_windows.py` | Which window of the user's reading history carries the emotional context? (D31) | pipeline (fit / valid) | never |
| `03_06_true_recency.py` | True recency test (D39), analysis only, fit and valid (dev is never read). | pipeline (fit / valid) | never |
| `03_07_percentile_robustness.py` | Do the results change if go_pct_* percentiles are fitted on train-split items only? (Q03, D40) | pipeline (fit / valid) | never |
| `03_08_story_charts.py` | The eight story charts on the data and emotion layer, and the data behind them. | pipeline (fit / valid) | never |
| `03_09_semeval_validation.py` | External validation on SemEval-2007 Task 14 Affective Text. Pre-declared in D46-D48. | pipeline (fit / valid) | never |

## 04 Models M0-M5 (weeks 4-6)

| Script | What | Kind | Test day |
|---|---|---|---|
| `04_01_m0_popularity.py` | M0 popularity: Beta-smoothed item CTR (clicks + a*p) / (shown + a) towards the global CTR p; unseen items get p. | pipeline (fit / valid) | `--final-dev`: one test-day run per model, by hand, after freezing |
| `04_02_m1_tfidf.py` | M1 TF-IDF: vectoriser fitted on train-split news only (label-free); user vector = mean or decay-weighted mean of the last | pipeline (fit / valid) | `--final-dev`: one test-day run per model, by hand, after freezing |
| `04_03_compare_baselines.py` | Paired comparison of M1 against M0 on per-impression metrics (paired t-test, 95% CI, dz, Holm across metrics). | pipeline (fit / valid) | `--part dev` / `--parts dev` by hand only; the pipeline runs valid |
| `04_04_m2_encode.py` | Encode every news item with all-mpnet-base-v2, one cache per text variant (D50). GPU, resumable, no labels involved. | pipeline (fit / valid) | never |
| `04_05_m2_sbert.py` | M2 Sentence-BERT, no emotion: user vector = mean or decay-weighted mean of the last 50 history embeddings; | pipeline (fit / valid) | `--final-dev`: one test-day run per model, by hand, after freezing |
| `04_06_m3_fusion.py` | M3 = M2 + emotion by late fusion (spec v3 and v4): final = alpha * norm(M2) + (1 - alpha) * norm(emotion), min-max within each | pipeline (fit / valid) | `--final-dev`: one test-day run per model, by hand, after freezing |
| `04_07_compare_m2m3.py` | Paired comparisons of M2 and M3 (D51, D55): per-impression metrics with Holm, 95% CI and dz; user-level AUC as a robustness check. | pipeline (fit / valid) | `--part dev` / `--parts dev` by hand only; the pipeline runs valid |
| `04_08_where_it_helps.py` | RQ5, descriptive (D56, D68): where does one model beat another on dev? Per-impression AUC difference by clicked category, | by hand | reads saved test-day results (selects nothing) |
| `04_09_ltr_features.py` | Feature tables for M4 and M5 on fit and valid (D63-D65), with check D67b: the valid features must equal the saved M0, M1, M2 scores. | pipeline (fit / valid) | never |
| `04_10_m4m5_lightgbm.py` | M4 LightGBM (no emotion), M5 = M4 + emotion (spec v4), and M5-all (robustness, valid only). D63-D67. | pipeline (fit / valid) | `--final-dev`: one test-day run per model, by hand, after freezing |

## 05 Results (week 6)

| Script | What | Kind | Test day |
|---|---|---|---|
| `05_01_m5_controls.py` | Item-identity controls for M5 (D69): does the M5 gain come from what emotion means, or from emotion scores acting as an item ID? | pipeline (fit / valid) | `--final-dev`: one test-day run per model, by hand, after freezing |
| `05_02_compare_m4m5.py` | Paired comparisons of M4, M5 and the controls (D68): per-impression metrics with Holm, 95% CI and dz; user-level AUC as a robustness check. | pipeline (fit / valid) | `--part dev` / `--parts dev` by hand only; the pipeline runs valid |
| `05_03_feature_importance.py` | Where do the emotion features rank inside M5? LightGBM gain importance and mean /pred_contrib/ on seeded valid impressions (D68). | pipeline (fit / valid) | never |
| `05_04_model_ladder.py` | Mean dev AUC with a 95% CI for every model that has run, from the saved per-impression results. | by hand | reads saved test-day results (selects nothing) |
| `05_05_results_charts.py` | The results charts for the supervisor, from saved tables only. Reads no impression data. | pipeline (fit / valid) | never |

## 06 When does emotion help? (week 7, plan v5)

| Script | What | Kind | Test day |
|---|---|---|---|
| `06_01_e1_consistency.py` | E1 (plan v5): do emotionally consistent users gain more from emotion? Consistency tertiles fixed on fit, gains of M3 over M2 on valid | by hand | reads saved test-day results (selects nothing) |
| `06_02_e2_windows_same_day.py` | E2 (plan v5): short-window and same-day emotion profiles. The history window of the emotion profile and the same-day blend weight are | by hand | never |
| `06_03_e3_drift.py` | E3 (plan v5): emotion drift. Does a short emotion profile matter more for users whose recent reading differs from their older reading? | by hand | never |
| `06_04_e4_new_articles.py` | E4 (plan v5): new articles. Exposure of a candidate = strictly earlier impressions that showed the item (any part, by timestamp). | by hand | reads saved test-day results (selects nothing) |
| `06_05_e5_within_topic.py` | E5 (plan v5): is emotion just topic in disguise? (a) AUC of the personal emotion match among candidates of the same category (fit, valid), | by hand | reads saved test-day results (selects nothing) |
| `06_06_e6_time_patterns.py` | E6 (plan v5, exploratory): ranking quality and the emotion gain by time of day and weekday/weekend, and the emotion of clicked items by hour. | by hand | reads saved test-day results (selects nothing) |
| `06_07_e7_m3b_plus.py` | E7a (plan v5): M3b+ = M2 + emotion with the best pre-declared combination of the E1 and E2 findings, chosen on valid in a fixed order: | by hand | `--final-dev`: one test-day run per model, by hand, after freezing |
| `06_08_e7_m5b.py` | E7b (plan v5): M5b, LightGBM LambdaRank + emotion in five pre-declared variants (V1 to V5), 3 seeds each, each against its reference | by hand | `--final-dev`: one test-day run per model, by hand, after freezing |
| `06_09_e7_final_report.py` | E7 report (plan v5): paired tests of M3b+ and M5b against M2, M3, M4 and M5 on dev (Holm over the 8 pre-declared comparisons), all metrics, | by hand | reads saved test-day results (selects nothing) |
| `06_10_e8_personas.py` | E8 (plan v5): emotional personas. k-means on users' long-term emotion profiles (fit users, k by silhouette), named by their top emotions, | by hand | reads saved test-day results (selects nothing) |
| `06_11_e9_diversity.py` | E9 (plan v5): does emotion matching narrow what users see? Emotion diversity (distinct v2b labels) and category diversity (distinct | by hand | reads saved test-day results (selects nothing) |

## 07 Fair comparison (week 8, plan v6)

| Script | What | Kind | Test day |
|---|---|---|---|
| `07_00_audit.py` | Stage 0 audit (week 8): item overlap, seed noise floor of M4 and M5, M4 feature inventory and ablation, tuning parity, valid-day vs | by hand | reads saved test-day results (selects nothing) |
| `07_02_trees_v6.py` | Stage 2 (plan v6): M4v6 (no emotion) and the M5v6 variants F1-F6 (user-relative emotion), LightGBM LambdaRank on rolling-origin folds. | by hand | `--final-dev`: one test-day run per model, by hand, after freezing |
| `07_03_nrms.py` | Stages 3-4 (plan v6): NRMS M6 and the emotion variants M7a/b/c and M7ctrl. Trained on fit (days 9-13) with early stopping on valid | by hand | `--final-dev`: one test-day run per model, by hand, after freezing |
| `07_04_blends.py` | Stage 5 (plan v6): blends of the tree and NRMS models. B0 = w z(M4v6) + (1 - w) z(M6), B1 = w z(M5v6) + (1 - w) z(M7), z-scores within | by hand | blends saved test-day predictions once (B0, B1; logged in runs_log.csv) |
| `07_05_twin_analysis.py` | Stage 6 (plan v6): where does each final emotion model differ from its no-emotion twin? M5v6 vs M4v6, M7 vs M6, B1 vs B0, on valid | by hand | reads saved test-day results (selects nothing) |
| `07_06_final_report.py` | Stage 7 (plan v6): the pre-declared families (dev, Holm within each), the fold evidence, and the v6 charts. | by hand | reads saved test-day results (selects nothing) |
| `07_07_final_figures.py` | The final chart set (results/figures/), built only from saved tables: no training, no dev scoring. | by hand | reads saved test-day results (selects nothing) |

## 08 Two settings and final evaluation (week 9, plan v7)

| Script | What | Kind | Test day |
|---|---|---|---|
| `08_01_regimes.py` | Plan v7, Step 1: tree models in the two regimes. R1 STANDARD = previous-days-only behavioural features (primary); R2 REAL-TIME = M4v6 / M5v6. | by hand | `--final-dev`: one test-day run per model, by hand, after freezing |
| `08_02_regime_analysis.py` | Plan v7, Steps 1c-1f, 2, 3 and the v7 charts: R1 (previous days only, primary) vs R2 (same-day, secondary). | by hand | `--blends`: blends saved test-day predictions once (B0_R1, B1_R1); other modes read saved results |
| `08_03_final_metrics.py` | Final multi-metric evaluation from the SAVED final dev predictions: part 1 every final model and metric; part 2 one no-emotion model per approach (chosen on VALID AUC, standard setting) and its emotion twin (`--part` runs one). | by hand | reads saved test-day results (selects nothing) |
| `08_04_results_figures.py` | Week-9 figures: one pair per approach (chosen on valid AUC, D109), 8 metrics, emotion gains; built only from saved tables. | by hand | never |

## 09 Final neural model and Combined update (weeks 9-10)

| Script | What | Kind | Test day |
|---|---|---|---|
| `09_01_nrms_v8.py` | Plan v8 (docs/history/plans/experiments_plan_v8.md, D105): improving the neural ranker + emotion. Every choice on valid; dev is read only by | by hand | `--final-dev`: one test-day run per model, by hand, after freezing |
| `09_02_combined_m7d.py` | Week 10, task A (secondary result): Combined + emotion rebuilt with the final neural + emotion model (M7d). | by hand | `--test`: one read of saved test-day predictions, after a freeze commit |

## 10 Week 10 analyses

| Script | What | Kind | Test day |
|---|---|---|---|
| `10_01_congruence_contrast.py` | Week 10, task B: congruence vs contrast. Do readers click articles whose emotion is SIMILAR to their usual emotions, or DIFFERENT? | by hand | never |
| `10_02_diversity_final.py` | Week 10, task C: does emotion matching narrow what readers see? Diversity of the top 10 of the FINAL models. | by hand | saved test-day scores only, no test-day clicks (secondary descriptive check) |

## 11 Final checks (fit / valid)

| Script | What | Kind | Test day |
|---|---|---|---|
| `11_01_congruence_measures_ca2.py` | CA2 congruence measures not evaluated before: dominant-emotion match and per-class affinity, as single click signals (D120). | by hand | never |
| `11_02_segments_all_pairs.py` | Where does emotion help? Segment breakdown of the emotion gain for the three model pairs, on VALIDATION (14 Nov) only. Exploratory (D121). | by hand | never |
| `11_03_error_analysis_m7d.py` | Error-analysis examples for the final neural pair: Neural + emotion (M7d) against Neural (M6), on VALIDATION (14 Nov) only (D122). | by hand | never |
| `11_04_rerank_equivalence.py` | The reusable re-ranker (src/ranking/emotion_rerank.py) recomputes M3b+ and M7d on every VALIDATION impression and is compared with the saved scores and AUC (D125). | by hand | never |

## Tools

| Script | What | Kind | Test day |
|---|---|---|---|
| `tools/check_goemotions.py` | Optional in-domain check: the GoEmotions classifier plus the 28 -> 6 mapping on the GoEmotions test split. | tool | never |
| `tools/check_logic_unchanged.py` | Prove the tidy-up changed no logic: every .py file has the same normalised syntax tree as at the base commit. | tool | never |
| `tools/check_sbert_encoder.py` | Correctness check of D50: saved transformers-based embeddings vs the sentence-transformers package, on random items, both text variants. | tool | never |
| `demo.py` | Live demo for the presentation, from SAVED files only (no model is run, the test day is never read). Each command takes a few seconds. `rerank-example` shows the reusable re-ranker. | tool | never |
| `run_pipeline.py` | Whole pipeline in order, rerunning only what is out of date. Stops at the first failure. | tool | never (no test-day step is ever in the pipeline) |
| `show_results.py` | Print a short summary of the results from saved tables. Reads no impression data, so dev is never loaded. | tool | never |
| `tools/check_setup.py` | Check that this computer can run the project (Python, packages, GPU, memory, disk, data and saved files), say what is missing and which run level works. | tool | never |
| `tools/snapshot_results.py` | Prove that a change did not alter results: --take stores a manifest and copies, --check compares (floats within 1e-9). | tool | never |

`_bootstrap.py` (and `steps/_bootstrap.py`, `tools/_bootstrap.py`) puts the repository root on the import path for every script.
Scripts removed in the reorganisation (D123): `05_presentation_charts.py`, `06_present_charts.py`, `06_12_overview.py` (they only built
retired slide sets; last version in commit `cfb37f5`).
