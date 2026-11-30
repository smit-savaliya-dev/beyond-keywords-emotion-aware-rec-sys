# Guide to the figures

The final figure set is in `results/figures/` (index with every chart, its takeaway and source table: `results/figures/README.md`).
Older charts are in `archive/figures/` (the week-5 story-chart guide is `archive/figures/basic/GUIDE.md`). Test day = 15 Nov; validation =
14 Nov; standard setting = previous days only. All charts are built from saved tables only.

## The 10 figures for the presentation, in order

| # | Figure | Takeaway |
|---|---|---|
| 1 | `results/figures/1_method/pipeline.png` | Articles get emotion scores from their text, readers get an emotion profile from their last 50 clicks, and every ranker is compared with and without the match between the two. |
| 2 | `results/figures/1_method/time_split.png` | Train on 9-13 Nov (126,695 impressions), choose settings on 14 Nov, test once on 15 Nov (73,152 impressions). |
| 3 | `results/figures/2_data/emotion_match_signal.png` | Before any model, clicked articles already match the reader's emotional history better than the skipped ones in the same list. |
| 4 | `results/figures/1_method/model_pairs.png` | Every emotion model has a twin that differs only in the emotion part, so the gain measures emotion. |
| 5 | `results/figures/3_results/03_auc.png` | Emotion raises AUC for all four approaches (+0.0023 to +0.0053); the best model is LightGBM + emotion (0.670). |
| 6 | `results/figures/3_results/02_emotion_gain_table.png` | 29 of 32 approach x metric gains are significant after Holm, none is a significant loss. |
| 7 | `results/figures/3_results/10_two_settings.png` | The gain holds when the model knows only previous days (LightGBM +0.0051), not once same-day clicks are available (+0.0007, not significant). |
| 8 | `results/figures/4_analysis/congruence_curve.png` | Readers click emotionally similar articles more: 2.41x click rate from the least to the most similar decile on validation. |
| 9 | `results/figures/4_analysis/gain_by_segment_all_pairs.png` | The gain is largest when the clicked article is sad, angry or fearful and smallest for joyful articles (validation, exploratory). |
| 10 | `results/figures/4_analysis/diversity_final.png` | The cost is small: the share of the reader's own emotion in the top 10 rises by +0.6% to +3.1%, emotion variety changes by less than 1%, coverage never falls. |

Optional 11th: `results/figures/3_results/combined_m7d_comparison.png` (secondary result: Combined + emotion with the final neural + emotion model).

Backups for questions (all in `results/figures/6_supporting_evidence/` unless named): `fold_evidence.png` (robustness over days),
`controls.png` (no leak), `not_topic.png` (emotion is not just topic), `emotion_validation.png` (scores agree with human ratings),
`congruence_controls.png` (topic and popularity controls), `congruence_profile_comparison.png` (another profile), `4_analysis/mood_repair.png`,
`4_analysis/coverage_final.png`, `1_method/12_metrics_explained.png` (what each metric means).

## Every final figure by folder

| Folder | What it answers | Figures |
|---|---|---|
| `1_method/` | How the system and the test work | `pipeline`, `time_split`, `model_pairs`, `12_metrics_explained` |
| `2_data/` | The data, and an emotion signal before any model | `dataset_overview`, `neutral_fix`, `emotion_match_signal` |
| `3_results/` | The main result | `01_metrics_table` ... `11_emotion_gain_auc` (the week-9 main set), `combined_m7d_comparison` (secondary) |
| `4_analysis/` | Where, for whom and at what cost | `gain_by_consistency`, `gain_by_category`, `gain_by_segment_all_pairs`, `congruence_curve`, `congruence_within_impression`, `mood_repair`, `diversity_final`, `coverage_final` |
| `5_eda/` | Exploratory analysis | `01_part_sizes` ... `06_integrity`, `eda_overview`, `emotion_cross_source_spearman` |
| `6_supporting_evidence/` | Is the result real? | `controls`, `fold_evidence`, `same_day_check`, `two_settings_all_metrics`, `not_topic`, `emotion_validation`, `congruence_controls`, `congruence_profile_comparison` |

Which script builds each chart: `results/figures/README.md`.

## How to read the charts

- One colour family per approach: Meaning (purple), LightGBM (blue), Neural (green), Combined (orange), baselines (grey). Light shade = without
  emotion, dark shade = with emotion. Grey with the words "not significant" = Holm p > 0.05.
- Gains are the emotion model minus its twin on the same lists; 95% intervals are clustered by reader (or bootstrapped by reader).
- The numbers behind each chart are in `results/figure_data/` (same folder and name, `.csv`; EDA: `eda_stats.json`).
