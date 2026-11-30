# Code walkthrough for the reviewer

## The project in five lines
1. Question: does the emotional context inferred from a reader's recent reading help rank news (standing in for ads) beyond matching content?
2. Data: MIND-small. `fit` (9-13 Nov) trains, `valid` (14 Nov) chooses settings, `dev` (15 Nov) is the final test, run once per model.
3. Emotion layer: GoEmotions scores on title and abstract (soft probabilities), NRC lexicon features as a second source, checked against human
   ratings on SemEval-2007 headlines. A reader's emotional profile is the mean emotion of their last 50 history clicks.
4. Models in twin pairs, each without and with emotion: Popularity and TF-IDF (baselines); Meaning match M2 vs M3b+; LightGBM M4v6_R1 vs
   M5v6_R1; Neural (NRMS) M6 vs M7d; Combined B0_R1 vs B1_R1. Main setting: standard (previous days only); real-time (same-day clicks) is secondary.
5. Result: emotion raises test-day AUC for every pair (+0.0023 to +0.0053, Holm-significant, small effects), 29 of 32 pair x metric gains are
   significant and none is a loss; the best model is LightGBM + emotion (AUC 0.6696). Readers click emotionally congruent news, and emotion
   matching narrows the top 10 only slightly. Full table: `docs/results/final_results_table.md`.

## Folder map
| Folder | Contents |
|---|---|
| `src/` | All logic, 43 modules in `data/` (MIND preparation), `emotion/` (detection and labelling), `models/` (recommenders), `ranking/` (matching and fusion), `evaluation/` (metrics and statistics), `utils/` (shared utilities). `config.py` holds every constant; `utils/pipeline.py` is the step runner; `ranking/emotion_rerank.py` is the stand-alone, reusable re-ranker. |
| `scripts/` | Entry points `run_pipeline.py`, `show_results.py` and `demo.py`; `steps/`: thin scripts named `<stage>_<number>_<what>.py` (run order below); `tools/`: helper tools. |
| `tests/` | `unit/`: one test file per module, with small fakes (no internet, GPU or real data). `integration/`: checks of the final tables, figures, docs links, folder layout and pipeline wiring. |
| `config/` | Frozen emotion specifications `emotion_spec_v1.json` to `v5.json` (hash-locked by a test). |
| `docs/` | `START_HERE.md`, this file, `decisions.md` (D01-D133, every choice and its evidence); `results/` (final results table, week-10 findings, error analysis, NRMS note), `method/` (methodology notes, changes from CA2, limitations, ethics), `guides/` (figures guide, demo script), `checks/` (reproducibility check, final audit), `history/` (progress log, plans v5-v8, weekly reports, path changes). |
| `results/tables/` | Every result table. Final: `final_metrics_all_models.csv`, `final_emotion_gains_all_metrics.csv`; `summary.csv` (model metrics per part), `runs_log.csv` (every run). |
| `results/figures/` | Every final chart, PNG only: `1_method/`, `2_data/`, `3_results/` (week-9 main set `01`-`11`), `4_analysis/`, `5_eda/`, `6_supporting_evidence/` (controls, folds, validation, robustness). Index: `results/figures/README.md`. |
| `results/figure_data/` | The numbers behind each chart, same folders and names. |
| `results/frozen/` | Settings of each model, frozen on valid before its dev run. |
| `archive/` | Superseded charts and tables, the cancelled hand-labelling material and the proof records of the clean-ups (`archive/records/`). |
| `data/` | Raw data, processed tables and caches. Git-ignored. |

## Run order (one line per script)
Step ids are the script names without `.py`. "By hand" = not a pipeline step, because it reads saved dev results or runs a model on dev once.

**01 data**
- `01_01_download_mind` downloads MIND-small. `01_02_prepare_mind` builds the news, behaviour and impression tables and checks them.
- `01_03_harness_check` proves the evaluation harness with fake models. `01_04_eda` draws the EDA figures. `01_05_download_semeval` fetches SemEval-2007.

**02 emotion**
- `02_01_label_combined` GoEmotions on title + abstract as one text (baseline, GPU). `02_02_score_fields` title and abstract scored separately and weighted (GPU).
- `02_03_lexicon_features` NRC EmoLex and VAD features. `02_04_merge_features` merges all item features. `02_05_diagnostics` distributions and cross-source correlations.
- `02_06_thresholds` neutral share per threshold. `02_07_v2_grid` title-weight and threshold grid. `02_08_v2_features` the v2 features and labels.
- `02_09_label_variants` stance-excluded labels. `02_10_semeval_score` scores the SemEval headlines (GPU).

**03 analysis (fit and valid only)**
- `03_01_click_signal` item emotion against clicks. `03_02_congruence` match with the history profile, with controls.
- `03_03_spec_v1_replication`, `03_04_spec_v2_replication` the replication rule behind the emotion specs. `03_05_context_windows` short against long history.
- `03_06_true_recency` earlier log clicks (analysis only). `03_07_percentile_robustness` train-only percentiles. `03_08_story_charts` the 8 story charts.
- `03_09_semeval_validation` selects the labelling rule on SemEval trial and reports on test.

**04 models (weeks 4-6)**
- `04_01_m0_popularity`, `04_02_m1_tfidf` baselines. `04_03_compare_baselines` paired M1 against M0.
- `04_04_m2_encode` embeddings (GPU). `04_05_m2_sbert` M2. `04_06_m3_fusion` M3. `04_07_compare_m2m3` paired comparisons.
- `04_08_where_it_helps` breakdowns on dev (by hand). `04_09_ltr_features` M4 and M5 feature tables. `04_10_m4m5_lightgbm` M4, M5 and M5-all.
- Each model script has `--tune` (valid, in the pipeline) and `--final-dev` (dev, once, by hand).

**05 results (week 6)**
- `05_01_m5_controls` item-identity controls. `05_02_compare_m4m5` paired comparisons. `05_03_feature_importance` what M5 uses.
- `05_04_model_ladder` dev AUC per model (by hand). `05_05_results_charts` the 6 results charts.

**06 when does emotion help? (week 7, plan v5, by hand)**
- `06_01`-`06_06` E1-E6: consistency, short windows and same-day profiles, drift, new articles, emotion within topic, time patterns.
- `06_07_e7_m3b_plus` **M3b+** (the final Meaning + emotion). `06_08_e7_m5b` M5b. `06_09_e7_final_report` the week-7 tests.
- `06_10_e8_personas` emotional personas. `06_11_e9_diversity` first diversity check.

**07 fair comparison (week 8, plan v6)**
- `07_00_audit` item overlap, seed noise and tuning parity. `07_02_trees_v6` M4v6 / M5v6 on rolling folds. `07_03_nrms` **M6** NRMS and M7a/b/c.
- `07_04_blends` the Combined blends B0 / B1. `07_05_twin_analysis`, `07_06_final_report` week-8 analysis. `07_07_final_figures` the final chart set.

**08 two settings and the final evaluation (plan v7, week 9)**
- `08_01_regimes` the standard-setting trees **M4v6_R1 / M5v6_R1**. `08_02_regime_analysis` standard vs real-time, folds, subgroups.
- `08_03_final_metrics` every final model x every metric from saved dev predictions, then the model choice on valid (D109) and
  the final tables `final_metrics_all_models.csv`, `final_emotion_gains_all_metrics.csv`. `08_04_results_figures` figures `3_results/01`-`11`.

**09-11 final neural model, week-10 analyses and final checks**
- `09_01_nrms_v8` **M7d** = M6 fused with the personal emotion match (`--freeze-m7d`, `--final-dev` once).
- `09_02_combined_m7d` Combined + emotion with M7d (secondary result). `10_01_congruence_contrast` congruence vs contrast on fit and valid
  (`--profile m7d` for the robustness check). `10_02_diversity_final` diversity and coverage of the final models.
- `11_01_congruence_measures_ca2` the CA2 congruence measures (fit, valid). `11_02_segments_all_pairs` the gain by segment for three pairs (valid).
  `11_03_error_analysis_m7d` error examples for M7d vs M6 (valid). `11_04_rerank_equivalence` the reusable re-ranker reproduces M3b+ and M7d
  on every validation impression (`docs/guides/reranker.md`).
- `show_results.py` prints the summary from saved tables; `demo.py` is the live demo (`docs/guides/demo_script.md`).
- `scripts/tools/`: `snapshot_results`, `check_logic_unchanged` (proof tools), `check_goemotions`, `check_sbert_encoder` (optional checks).

## Read these first (the six files that explain the pipeline)
1. `src/config.py`: every constant and path, the splits and the frozen choices in one place.
2. `src/evaluation/evaluate.py` and `src/evaluation/metrics.py`: the one evaluation path and the metric definitions every model goes through.
3. `src/ranking/congruence.py` and `src/ranking/behaviour.py` (`window_profiles`, `personal_match`): the reader's emotional profile and the personal match.
4. `src/models/same_day.py`: how behavioural features use previous days only (the standard setting), with its leakage tests.
5. `scripts/steps/09_01_nrms_v8.py` (`freeze_m7d`, `final_dev_m7d`): freeze on valid, then one test-day run.
6. `src/evaluation/stats.py` (`clustered_paired_test`, `holm`) with `scripts/steps/08_03_final_metrics.py`: how the gains, CIs and Holm p in the tables are made.

Then `docs/decisions.md` for why each choice was made, with the data part it came from.

## Where the key results and charts are
| What | Where |
|---|---|
| Final models x 8 metrics (standard setting, test day) | `results/tables/final_metrics_all_models.csv`, `results/figures/3_results/01_metrics_table.png` |
| Emotion gain vs twin, 8 metrics, user-clustered CI, Holm | `results/tables/final_emotion_gains_all_metrics.csv`, `3_results/02_emotion_gain_table.png`, `11_emotion_gain_auc.png` |
| AUC of every final model | `3_results/03_auc.png` (other metrics: `04`-`09`) |
| Standard vs real-time setting | `3_results/10_two_settings.png`, `6_supporting_evidence/two_settings_all_metrics.png`, `same_day_check.png` |
| Every model version, valid and test day | `docs/results/final_results_table.md`, `results/tables/all_versions_full.csv` |
| Robustness: rolling folds, shuffled-label controls, not just topic | `6_supporting_evidence/fold_evidence.png`, `controls.png`, `not_topic.png` |
| Who and where emotion helps (LightGBM pair) | `4_analysis/gain_by_consistency.png`, `gain_by_category.png`, `results/tables/v7_subgroups.csv` |
| Congruence vs contrast, mood repair | `4_analysis/congruence_curve.png`, `mood_repair.png`, `6_supporting_evidence/congruence_controls.png`, `congruence_vs_contrast_*.csv` |
| Diversity and coverage | `4_analysis/diversity_final.png`, `coverage_final.png`, `diversity_final_*.csv` |
| Combined + emotion with M7d (secondary) | `results/figures/3_results/combined_m7d_comparison.png`, `combined_m7d_test.csv` |
| Emotion scores against human ratings (SemEval-2007) | `6_supporting_evidence/emotion_validation.png`, `semeval2007_validation.csv` |
| Every chart, with its takeaway | `results/figures/README.md` |

## How to run
```bash
python scripts/run_pipeline.py     # runs what is out of date (or --dry-run to see the plan), then prints the summary
python scripts/show_results.py     # the summary alone, from saved tables
python -m pytest -q                # all tests (about 2-3 minutes)
```
`--rebuild` reruns every step except GPU scoring; dev runs are never part of the pipeline. Setup and data locations are in the
[README](../README.md#setup); the week 7-10 commands in [guides/reproduction.md](guides/reproduction.md).

## Data-discipline rules
- **fit / valid / dev.** fit trains and is used for analyses, valid chooses settings and replicates findings, dev is the final test. Each model runs on dev once
  (`--final-dev`, refused a second time without a written reason), after its settings are frozen in `results/frozen/` and recorded in `docs/decisions.md`.
- **Selection rules are pre-declared.** Rules and thresholds are written in `docs/decisions.md` (and `docs/experiments_plan_v5`-`v8.md`) and committed
  before the numbers are computed.
- **Leakage rule.** Features are item-level text only, or built from data strictly earlier than what is scored: the user profile uses the history column only, and click
  statistics use days strictly before the row's day (D64, standard setting). `position` is log order and is never a feature.
- **Dev is never used to choose anything.** Analysis scripts that read saved dev results run after the dev runs and select nothing; dev was looked
  at again in weeks 7-10, which `docs/results/final_results_table.md` states as a limitation.
- **Reproducibility.** Seeds are fixed, boosters are checked by hash, and `scripts/tools/snapshot_results.py` proves a rebuild reproduces every table.
- **Wording.** "Emotional context inferred from the user's recent reading", never "the user's emotional state".
