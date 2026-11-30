# Path changes (reorganisation, 30 Nov 2026, D123)

Where each moved file now lives. History documents (`decisions.md`, `history/`, `checks/`) keep the paths as they were written; use
this table to find the file today. Plan: [reorganisation_plan.md](reorganisation_plan.md). Last commit with the old layout: `cfb37f5`.

## Folders

| Old | New |
|---|---|
| `results/figures/EDA/` | `results/figures/5_eda/` |
| `results/figures/week9/` | `results/figures/3_results/` |
| `results/figures/week10/` | `results/figures/4_analysis/` |
| `results/archive/annotation/` | `archive/annotation/` |
| `results/archive/figures/` | `archive/figures/v1_signal/` |
| `results/archive/` | `archive/records/` |
| `results/reports/` | `docs/history/reports/` |
| `docs/reports/` | `docs/history/reports/` |

`results/figures/week9/` and `week10/` held byte-identical copies of charts in the numbered folders; each copy maps to its
original below. Every chart's CSV moved from next to the PNG to `results/figure_data/` (same folder and name).

## Documents

| Old | New |
|---|---|
| `docs/audit_v6.md` | `docs/history/plans/audit_v6.md` |
| `docs/changes_from_ca2.md` | `docs/method/changes_from_ca2.md` |
| `docs/cleanup_plan.md` | `docs/history/plans/cleanup_plan.md` |
| `docs/cleanup_plan_v2.md` | `docs/history/plans/cleanup_plan_v2.md` |
| `docs/demo_script.md` | `docs/guides/demo_script.md` |
| `docs/error_analysis_final.md` | `docs/results/error_analysis_final.md` |
| `docs/ethics.md` | `docs/method/ethics.md` |
| `docs/experiments_plan_v5.md` | `docs/history/plans/experiments_plan_v5.md` |
| `docs/experiments_plan_v6.md` | `docs/history/plans/experiments_plan_v6.md` |
| `docs/experiments_plan_v7.md` | `docs/history/plans/experiments_plan_v7.md` |
| `docs/experiments_plan_v8.md` | `docs/history/plans/experiments_plan_v8.md` |
| `docs/figures_guide.md` | `docs/guides/figures_guide.md` |
| `docs/final_audit_report.md` | `docs/checks/final_audit_report.md` |
| `docs/final_results_table.md` | `docs/results/final_results_table.md` |
| `docs/limitations.md` | `docs/method/limitations.md` |
| `docs/methodology_notes.md` | `docs/method/methodology_notes.md` |
| `docs/nrms_reproduction_note.md` | `docs/results/nrms_reproduction_note.md` |
| `docs/open_questions.md` | `docs/history/open_questions.md` |
| `docs/progress.md` | `docs/history/progress.md` |
| `docs/reports/base_v2_report.md` | `docs/history/reports/base_v2_report.md` |
| `docs/reports/base_v3_report.md` | `docs/history/reports/base_v3_report.md` |
| `docs/reports/base_v4_report.md` | `docs/history/reports/base_v4_report.md` |
| `docs/reports/m2m3_report.md` | `docs/history/reports/m2m3_report.md` |
| `docs/reports/m4m5_report.md` | `docs/history/reports/m4m5_report.md` |
| `docs/reports/week10_findings.md` | `docs/results/week10_findings.md` |
| `docs/reports/week5_report_draft.md` | `docs/history/reports/week5_report_draft.md` |
| `docs/reports/week5_run_report.md` | `docs/history/reports/week5_run_report.md` |
| `docs/reports/week7_behaviour_findings.md` | `docs/history/reports/week7_behaviour_findings.md` |
| `docs/reports/week8_improvement_findings.md` | `docs/history/reports/week8_improvement_findings.md` |
| `docs/reproducibility_check.md` | `docs/checks/reproducibility_check.md` |
| `results/reports/week6_report_draft.md` | `docs/history/reports/week6_report_draft.md` |
| `results/reports/week7_report_draft.md` | `docs/history/reports/week7_report_draft.md` |

## Figures and chart data

| Old | New |
|---|---|
| `results/figures/1_method/12_metrics_explained.csv` | `results/figure_data/1_method/12_metrics_explained.csv` |
| `results/figures/1_method/model_pairs.csv` | `results/figure_data/1_method/model_pairs.csv` |
| `results/figures/1_method/pipeline.csv` | `results/figure_data/1_method/pipeline.csv` |
| `results/figures/1_method/time_split.csv` | `results/figure_data/1_method/time_split.csv` |
| `results/figures/2_data/dataset_overview.csv` | `results/figure_data/2_data/dataset_overview.csv` |
| `results/figures/2_data/emotion_match_signal.csv` | `results/figure_data/2_data/emotion_match_signal.csv` |
| `results/figures/2_data/emotion_validation.csv` | `results/figure_data/6_supporting_evidence/emotion_validation.csv` |
| `results/figures/2_data/emotion_validation.png` | `results/figures/6_supporting_evidence/emotion_validation.png` |
| `results/figures/2_data/neutral_fix.csv` | `results/figure_data/2_data/neutral_fix.csv` |
| `results/figures/3_results/controls.png` | `results/figures/6_supporting_evidence/controls.png` |
| `results/figures/3_results/fold_evidence.png` | `results/figures/6_supporting_evidence/fold_evidence.png` |
| `results/figures/3_results/same_day_check.png` | `results/figures/6_supporting_evidence/same_day_check.png` |
| `results/figures/3_results/two_settings_all_metrics.png` | `results/figures/6_supporting_evidence/two_settings_all_metrics.png` |
| `results/figures/4_analysis/congruence_controls.csv` | `results/figure_data/6_supporting_evidence/congruence_controls.csv` |
| `results/figures/4_analysis/congruence_controls.png` | `results/figures/6_supporting_evidence/congruence_controls.png` |
| `results/figures/4_analysis/congruence_curve.csv` | `results/figure_data/4_analysis/congruence_curve.csv` |
| `results/figures/4_analysis/congruence_within_impression.csv` | `results/figure_data/4_analysis/congruence_within_impression.csv` |
| `results/figures/4_analysis/coverage_final.csv` | `results/figure_data/4_analysis/coverage_final.csv` |
| `results/figures/4_analysis/diversity_final.csv` | `results/figure_data/4_analysis/diversity_final.csv` |
| `results/figures/4_analysis/gain_by_category.csv` | `results/figure_data/4_analysis/gain_by_category.csv` |
| `results/figures/4_analysis/gain_by_consistency.csv` | `results/figure_data/4_analysis/gain_by_consistency.csv` |
| `results/figures/4_analysis/gain_by_segment_all_pairs.csv` | `results/figure_data/4_analysis/gain_by_segment_all_pairs.csv` |
| `results/figures/4_analysis/list_quality.csv` | `archive/figures/week9_superseded/list_quality.csv` |
| `results/figures/4_analysis/list_quality.png` | `archive/figures/week9_superseded/list_quality.png` |
| `results/figures/4_analysis/mood_repair.csv` | `results/figure_data/4_analysis/mood_repair.csv` |
| `results/figures/4_analysis/not_topic.csv` | `results/figure_data/6_supporting_evidence/not_topic.csv` |
| `results/figures/4_analysis/not_topic.png` | `results/figures/6_supporting_evidence/not_topic.png` |
| `results/figures/EDA/01_part_sizes.png` | `results/figures/5_eda/01_part_sizes.png` |
| `results/figures/EDA/02_candidates_per_impression.png` | `results/figures/5_eda/02_candidates_per_impression.png` |
| `results/figures/EDA/03_clicks_per_impression.png` | `results/figures/5_eda/03_clicks_per_impression.png` |
| `results/figures/EDA/04_categories.png` | `results/figures/5_eda/04_categories.png` |
| `results/figures/EDA/05_history_length.png` | `results/figures/5_eda/05_history_length.png` |
| `results/figures/EDA/06_integrity.png` | `results/figures/5_eda/06_integrity.png` |
| `results/figures/EDA/eda_overview.png` | `results/figures/5_eda/eda_overview.png` |
| `results/figures/EDA/eda_stats.json` | `results/figure_data/5_eda/eda_stats.json` |
| `results/figures/EDA/emotion_cross_source_spearman.png` | `results/figures/5_eda/emotion_cross_source_spearman.png` |
| `results/figures/EDA/m5_feature_importance.png` | `archive/figures/results/m5_feature_importance.png` |
| `results/figures/week10/README.md` | `results/figures/README.md` |
| `results/figures/week10/combined_m7d_comparison.csv` | `results/figure_data/3_results/combined_m7d_comparison.csv` |
| `results/figures/week10/combined_m7d_comparison.png` | `results/figures/3_results/combined_m7d_comparison.png` |
| `results/figures/week10/congruence_controls.csv` | `results/figure_data/6_supporting_evidence/congruence_controls.csv` |
| `results/figures/week10/congruence_controls.png` | `results/figures/6_supporting_evidence/congruence_controls.png` |
| `results/figures/week10/congruence_curve.csv` | `results/figure_data/4_analysis/congruence_curve.csv` |
| `results/figures/week10/congruence_curve.png` | `results/figures/4_analysis/congruence_curve.png` |
| `results/figures/week10/congruence_profile_comparison.csv` | `results/figure_data/6_supporting_evidence/congruence_profile_comparison.csv` |
| `results/figures/week10/congruence_profile_comparison.png` | `results/figures/6_supporting_evidence/congruence_profile_comparison.png` |
| `results/figures/week10/congruence_within_impression.csv` | `results/figure_data/4_analysis/congruence_within_impression.csv` |
| `results/figures/week10/congruence_within_impression.png` | `results/figures/4_analysis/congruence_within_impression.png` |
| `results/figures/week10/coverage_final.csv` | `results/figure_data/4_analysis/coverage_final.csv` |
| `results/figures/week10/coverage_final.png` | `results/figures/4_analysis/coverage_final.png` |
| `results/figures/week10/diversity_final.csv` | `results/figure_data/4_analysis/diversity_final.csv` |
| `results/figures/week10/diversity_final.png` | `results/figures/4_analysis/diversity_final.png` |
| `results/figures/week10/mood_repair.csv` | `results/figure_data/4_analysis/mood_repair.csv` |
| `results/figures/week10/mood_repair.png` | `results/figures/4_analysis/mood_repair.png` |
| `results/figures/week9/01_metrics_table.png` | `results/figures/3_results/01_metrics_table.png` |
| `results/figures/week9/02_emotion_gain_table.png` | `results/figures/3_results/02_emotion_gain_table.png` |
| `results/figures/week9/03_auc.png` | `results/figures/3_results/03_auc.png` |
| `results/figures/week9/04_mrr.png` | `results/figures/3_results/04_mrr.png` |
| `results/figures/week9/05_ndcg5.png` | `results/figures/3_results/05_ndcg5.png` |
| `results/figures/week9/06_ndcg10.png` | `results/figures/3_results/06_ndcg10.png` |
| `results/figures/week9/07_precision5.png` | `results/figures/3_results/07_precision5.png` |
| `results/figures/week9/08_recall10.png` | `results/figures/3_results/08_recall10.png` |
| `results/figures/week9/09_hitrate.png` | `results/figures/3_results/09_hitrate.png` |
| `results/figures/week9/10_two_settings.png` | `results/figures/3_results/10_two_settings.png` |
| `results/figures/week9/11_emotion_gain_auc.png` | `results/figures/3_results/11_emotion_gain_auc.png` |
| `results/figures/week9/12_metrics_explained.png` | `results/figures/1_method/12_metrics_explained.png` |
| `results/figures/week9/README.md` | `results/figures/README.md` |

## Archive

| Old | New |
|---|---|
| `results/archive/README.md` | `archive/README.md` |
| `results/archive/annotation/README.md` | `archive/annotation/README.md` |
| `results/archive/annotation/annotation_sheet_functions.py` | `archive/annotation/annotation_sheet_functions.py` |
| `results/archive/annotation/label_tool.py` | `archive/annotation/label_tool.py` |
| `results/archive/annotation/labelling.py` | `archive/annotation/labelling.py` |
| `results/archive/annotation/labelling_guidelines.md` | `archive/annotation/labelling_guidelines.md` |
| `results/archive/annotation/make_annotation_sheet.py` | `archive/annotation/make_annotation_sheet.py` |
| `results/archive/annotation/manual_sample.csv` | `archive/annotation/manual_sample.csv` |
| `results/archive/annotation/test_labelling.py` | `archive/annotation/test_labelling.py` |
| `results/archive/figures/congruence_signal_fit.png` | `archive/figures/v1_signal/congruence_signal_fit.png` |
| `results/archive/figures/emotion_signal_fit.png` | `archive/figures/v1_signal/emotion_signal_fit.png` |
| `results/archive/figures/emotion_threshold_neutral_share.png` | `archive/figures/v1_signal/emotion_threshold_neutral_share.png` |
| `results/archive/pre_cleanup_snapshot.json` | `archive/records/pre_cleanup_snapshot.json` |
| `results/archive/tidy_ast_baseline.json` | `archive/records/tidy_ast_baseline.json` |
| `results/archive/tidy_ast_baseline_step0.json` | `archive/records/tidy_ast_baseline_step0.json` |
| `results/archive/tidy_charts_hashes.json` | `archive/records/tidy_charts_hashes.json` |
| `results/archive/tidy_charts_snapshot.json` | `archive/records/tidy_charts_snapshot.json` |
| `results/archive/tidy_hashes.json` | `archive/records/tidy_hashes.json` |
| `results/archive/tidy_renames.json` | `archive/records/tidy_renames.json` |
| `results/archive/tidy_snapshot.json` | `archive/records/tidy_snapshot.json` |

## Scripts

| Old | New |
|---|---|
| `scripts/check_goemotions.py` | `scripts/tools/check_goemotions.py` |
| `scripts/check_logic_unchanged.py` | `scripts/tools/check_logic_unchanged.py` |
| `scripts/check_sbert_encoder.py` | `scripts/tools/check_sbert_encoder.py` |
| `scripts/snapshot_results.py` | `scripts/tools/snapshot_results.py` |

## Removed (no new place; still in git history at `cfb37f5`)

Retired slide sets and the scripts that only built them, and `archive_v5` (39 copies kept before the week-8 redraw: 30 identical to
charts still in `archive/figures/`, 5 identical to the removed week-6 slides, 4 earlier drafts):

- `archive/figures/archive_v5` (39 files)
- `archive/figures/present` (27 files)
- `archive/figures/presentation` (7 files)
- `archive/figures/v5_behaviour/overview.png`
- `results/figures/.gitkeep`
- `scripts/05_presentation_charts.py`
- `scripts/06_12_overview.py`
- `scripts/06_present_charts.py`
- `tests/test_present_charts.py`

## After the merge of `reuse-pack` (D127)

| Old | New |
|---|---|
| `docs/reranker.md` | `docs/guides/reranker.md` |
| `docs/evaluation_checklist.md` | `docs/guides/evaluation_checklist.md` |
| `docs/plans/reuse_pack_plan.md` | `docs/history/plans/reuse_pack_plan.md` |

## Source code in folders (D129)

Imports changed from `src.<module>` to `src.<folder>.<module>` (e.g. `src.fusion` -> `src.ranking.fusion`).

| Old | New |
|---|---|
| `src/agreement.py` | `src/emotion/agreement.py` |
| `src/baselines.py` | `src/models/baselines.py` |
| `src/behaviour.py` | `src/ranking/behaviour.py` |
| `src/behaviour_charts.py` | `src/utils/behaviour_charts.py` |
| `src/behaviour_runs.py` | `src/ranking/behaviour_runs.py` |
| `src/click_signal.py` | `src/evaluation/click_signal.py` |
| `src/congruence.py` | `src/ranking/congruence.py` |
| `src/data.py` | `src/data/mind.py` |
| `src/diagnostics.py` | `src/emotion/diagnostics.py` |
| `src/eda.py` | `src/data/eda.py` |
| `src/emotion.py` | `src/emotion/goemotions.py` |
| `src/emotion_features.py` | `src/emotion/emotion_features.py` |
| `src/emotion_rerank.py` | `src/ranking/emotion_rerank.py` |
| `src/emotion_spec.py` | `src/emotion/emotion_spec.py` |
| `src/emotion_v2.py` | `src/emotion/emotion_v2.py` |
| `src/evaluate.py` | `src/evaluation/evaluate.py` |
| `src/final_eval.py` | `src/evaluation/final_eval.py` |
| `src/fusion.py` | `src/ranking/fusion.py` |
| `src/label_thresholds.py` | `src/emotion/label_thresholds.py` |
| `src/lexicon.py` | `src/emotion/lexicon.py` |
| `src/lightgbm_ranker.py` | `src/models/lightgbm_ranker.py` |
| `src/logic_check.py` | `src/utils/logic_check.py` |
| `src/ltr_v6.py` | `src/models/ltr_v6.py` |
| `src/metrics.py` | `src/evaluation/metrics.py` |
| `src/nrms.py` | `src/models/nrms.py` |
| `src/nrms_runs.py` | `src/models/nrms_runs.py` |
| `src/pipeline.py` | `src/utils/pipeline.py` |
| `src/plot_style.py` | `src/utils/plot_style.py` |
| `src/provenance.py` | `src/utils/provenance.py` |
| `src/recency.py` | `src/ranking/recency.py` |
| `src/results_charts.py` | `src/utils/results_charts.py` |
| `src/results_tables.py` | `src/evaluation/results_tables.py` |
| `src/run_registry.py` | `src/utils/run_registry.py` |
| `src/same_day.py` | `src/models/same_day.py` |
| `src/sbert.py` | `src/models/sbert.py` |
| `src/semeval.py` | `src/emotion/semeval.py` |
| `src/snapshot.py` | `src/utils/snapshot.py` |
| `src/stats.py` | `src/evaluation/stats.py` |
| `src/story_charts.py` | `src/utils/story_charts.py` |
| `src/subgroups.py` | `src/evaluation/subgroups.py` |
| `src/terminal_summary.py` | `src/utils/terminal_summary.py` |
| `src/where_it_helps.py` | `src/evaluation/where_it_helps.py` |

## Tests in unit/ and integration/ (D129)

| Old | New |
|---|---|
| `tests/test_demo.py` | `tests/integration/test_demo.py` |
| `tests/test_final_metrics.py` | `tests/integration/test_final_metrics.py` |
| `tests/test_layout.py` | `tests/integration/test_layout.py` |
| `tests/test_run_pipeline.py` | `tests/integration/test_run_pipeline.py` |
| `tests/test_week10.py` | `tests/integration/test_week10.py` |
| `tests/test_agreement.py` | `tests/unit/test_agreement.py` |
| `tests/test_behaviour.py` | `tests/unit/test_behaviour.py` |
| `tests/test_behaviour_charts.py` | `tests/unit/test_behaviour_charts.py` |
| `tests/test_click_signal.py` | `tests/unit/test_click_signal.py` |
| `tests/test_congruence.py` | `tests/unit/test_congruence.py` |
| `tests/test_data.py` | `tests/unit/test_data.py` |
| `tests/test_diagnostics.py` | `tests/unit/test_diagnostics.py` |
| `tests/test_emotion.py` | `tests/unit/test_emotion.py` |
| `tests/test_emotion_features.py` | `tests/unit/test_emotion_features.py` |
| `tests/test_emotion_rerank.py` | `tests/unit/test_emotion_rerank.py` |
| `tests/test_emotion_spec.py` | `tests/unit/test_emotion_spec.py` |
| `tests/test_emotion_v2.py` | `tests/unit/test_emotion_v2.py` |
| `tests/test_evaluate.py` | `tests/unit/test_evaluate.py` |
| `tests/test_fusion.py` | `tests/unit/test_fusion.py` |
| `tests/test_label_thresholds.py` | `tests/unit/test_label_thresholds.py` |
| `tests/test_lexicon.py` | `tests/unit/test_lexicon.py` |
| `tests/test_lightgbm_ranker.py` | `tests/unit/test_lightgbm_ranker.py` |
| `tests/test_logic_check.py` | `tests/unit/test_logic_check.py` |
| `tests/test_ltr_v6.py` | `tests/unit/test_ltr_v6.py` |
| `tests/test_metrics.py` | `tests/unit/test_metrics.py` |
| `tests/test_nrms.py` | `tests/unit/test_nrms.py` |
| `tests/test_pipeline.py` | `tests/unit/test_pipeline.py` |
| `tests/test_recency.py` | `tests/unit/test_recency.py` |
| `tests/test_same_day.py` | `tests/unit/test_same_day.py` |
| `tests/test_sbert.py` | `tests/unit/test_sbert.py` |
| `tests/test_semeval.py` | `tests/unit/test_semeval.py` |
| `tests/test_snapshot.py` | `tests/unit/test_snapshot.py` |
| `tests/test_stats_run_registry_baselines.py` | `tests/unit/test_stats_run_registry_baselines.py` |
| `tests/test_story_charts.py` | `tests/unit/test_story_charts.py` |
| `tests/test_subgroups.py` | `tests/unit/test_subgroups.py` |
| `tests/test_terminal_summary.py` | `tests/unit/test_terminal_summary.py` |
| `tests/test_where_it_helps.py` | `tests/unit/test_where_it_helps.py` |
| `tests/test_emotion_rerank.py` | `tests/unit/test_emotion_rerank.py` (rules) and `tests/integration/test_rerank_equivalence.py` (presets, equivalence) |

## Script names with a step number (D132)

Every numbered script is now `<stage>_<step>_<what>.py`; the words (and week numbers) are kept.

| Old | New |
|---|---|
| `scripts/07_final_figures.py` | `scripts/07_07_final_figures.py` |
| `scripts/08_week9_figures.py` | `scripts/08_05_week9_figures.py` |
| `scripts/09_combined_m7d.py` | `scripts/09_02_combined_m7d.py` |
| `scripts/10_congruence_contrast.py` | `scripts/10_01_congruence_contrast.py` |
| `scripts/11_diversity_final.py` | `scripts/10_02_diversity_final.py` |
| `scripts/12_congruence_measures_ca2.py` | `scripts/11_01_congruence_measures_ca2.py` |
| `scripts/13_segments_all_pairs.py` | `scripts/11_02_segments_all_pairs.py` |
| `scripts/14_error_analysis_m7d.py` | `scripts/11_03_error_analysis_m7d.py` |
| `scripts/15_rerank_equivalence.py` | `scripts/11_04_rerank_equivalence.py` |

## Metrics scripts merged, week9 dropped from names, steps in scripts/steps/ (D133)

| Old | New |
|---|---|
| `scripts/08_03_final_metrics.py` + `scripts/08_04_week9_metrics.py` | `scripts/steps/08_03_final_metrics.py` (part 1 and part 2; `--part` runs one) |
| `scripts/08_05_week9_figures.py` | `scripts/steps/08_04_results_figures.py` |
| `scripts/<NN_NN_name>.py` (all 69 numbered scripts) | `scripts/steps/<NN_NN_name>.py` |

`run_pipeline.py`, `show_results.py`, `demo.py` and `tools/` stay in `scripts/`.
