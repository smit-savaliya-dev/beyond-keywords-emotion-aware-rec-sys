# Figures

Every final chart of the project, PNG only. The numbers behind each chart (and its exact label text) are in
`results/figure_data/<same folder>/<same name>.csv`; the source tables are in `results/tables/`. All charts are rebuilt from saved tables
only (no training, no test-day scoring) by the script named in each section. Older and superseded charts: `archive/figures/`.
Test day = 15 Nov; validation = 14 Nov; fit = 9-13 Nov. Main results use the standard setting (previous days only). The 10 figures for a
talk, in order: `docs/guides/figures_guide.md`.

| Folder | What it answers | Charts |
|---|---|---|
| [`1_method/`](1_method) | How the system and the test work | 4 |
| [`2_data/`](2_data) | What the data look like and whether an emotion signal exists before any model | 3 |
| [`3_results/`](3_results) | **The main result**: does emotion improve ranking? | 12 |
| [`4_analysis/`](4_analysis) | Where, for whom and at what cost emotion helps | 8 |
| [`5_eda/`](5_eda) | Exploratory data analysis of MIND-small | 8 |
| [`6_supporting_evidence/`](6_supporting_evidence) | Checks that the result is real: controls, repeats, validation, robustness | 8 |

## 1_method

Built by `scripts/steps/07_07_final_figures.py` (`12_metrics_explained`: `scripts/steps/08_04_results_figures.py`).

| Chart | Takeaway |
|---|---|
| `pipeline.png` | Articles get emotion scores, readers get an emotion profile from their last 50 clicks, and their match is added to the content score. |
| `time_split.png` | Train on 126,695 impressions (9-13 Nov), tune on 30,270 (14 Nov), test once on 73,152 (15 Nov). |
| `model_pairs.png` | Each emotion model is compared with a twin that is identical except for emotion. |
| `12_metrics_explained.png` | A worked example (10 articles, clicks at positions 2 and 7) showing what AUC, MRR, nDCG@10, P@5, R@10 and HR@10 measure. |

## 2_data

Built by `scripts/steps/07_07_final_figures.py`.

| Chart | Takeaway |
|---|---|
| `dataset_overview.png` | 65,238 articles; the test day alone has 73,152 impressions. |
| `neutral_fix.png` | The old rule called 81% of articles neutral; the fixed rule calls 39% neutral, so joy, sadness and surprise become visible. |
| `emotion_match_signal.png` | Before any model: clicked articles match the reader's emotion profile better than skipped ones (personal match dz 0.25 training, 0.24 validation). |

## 3_results

Test day, standard setting, one pair per approach chosen on validation AUC (D109). Built by `scripts/steps/08_04_results_figures.py`
(`combined_m7d_comparison`: `scripts/steps/09_02_combined_m7d.py --figure`).

| Chart | Takeaway |
|---|---|
| `01_metrics_table.png` | LightGBM + emotion is best in 6 of 8 columns; every emotion model is above its twin in every column. |
| `02_emotion_gain_table.png` | 29 of 32 gains are significant and positive, none is a significant loss; the not-significant ones are Meaning match P@5, HR@5 and HR@10. |
| `03_auc.png` | Best is LightGBM + emotion (0.670); emotion helps significantly for Meaning match, LightGBM, Neural (NRMS), Combined. |
| `04_mrr.png` | Best is LightGBM + emotion (0.325); emotion helps significantly for all four approaches. |
| `05_ndcg5.png` | Best is LightGBM + emotion (0.358); emotion helps significantly for all four approaches. |
| `06_ndcg10.png` | Best is LightGBM + emotion (0.420); emotion helps significantly for all four approaches. |
| `07_precision5.png` | Best is LightGBM + emotion (0.129); significant for LightGBM, Neural, Combined; Meaning match not significant. |
| `08_recall10.png` | Best is Combined + emotion (0.677); emotion helps significantly for all four approaches. |
| `09_hitrate.png` | Hit rate@5: best LightGBM + emotion (0.581); hit rate@10: best Combined + emotion (0.757); Meaning match not significant on either. |
| `10_two_settings.png` | Emotion adds +0.0051 AUC in the standard setting (significant) and +0.0007 with same-day clicks (not significant). |
| `11_emotion_gain_auc.png` | Emotion adds +0.0040 (Meaning), +0.0051 (LightGBM), +0.0053 (Neural), +0.0023 (Combined) AUC; all significant; the intervals overlap. |
| `combined_m7d_comparison.png` | Secondary result: Combined + emotion built with the final neural + emotion model gains +0.0034 AUC over the Combined ranker (D111-D113). |

## 4_analysis

| Chart | Takeaway | Built by |
|---|---|---|
| `gain_by_consistency.png` | Test day, LightGBM: positive for all readers, largest for the most consistent (+0.0069 vs +0.0040). | `07_07_final_figures.py` |
| `gain_by_category.png` | Test day, LightGBM: largest when the click is tv (+0.0187); music clicks lose (-0.0420). | `07_07_final_figures.py` |
| `gain_by_segment_all_pairs.png` | Validation, three pairs (exploratory): largest when the clicked article is sad, angry or fearful, smallest for joyful ones. | `11_02_segments_all_pairs.py --figure` |
| `congruence_curve.png` | Click rate rises from the least to the most emotionally similar decile (2.73x fit, 2.41x validation). | `10_01_congruence_contrast.py --figures` |
| `congruence_within_impression.png` | In 63.2% of validation lists the clicked article is the more similar one (50.8% with shuffled clicks). | `10_01_congruence_contrast.py --figures` |
| `mood_repair.png` | Readers with a negative history pick similar news at least as often as others: no sign of mood repair. | `10_01_congruence_contrast.py --figures` |
| `diversity_final.png` | Emotion makes the top 10 slightly more like the reader's own emotion (+0.6% to +3.1%); emotion variety changes by less than 1%. | `10_02_diversity_final.py --figures` |
| `coverage_final.png` | Catalogue coverage of the top 10 never falls with emotion (+0.0 to +0.9 points). | `10_02_diversity_final.py --figures` |

## 5_eda

| Chart | Takeaway | Built by |
|---|---|---|
| `01_part_sizes.png` ... `06_integrity.png`, `eda_overview.png` | Size of each part, candidates and clicks per list, categories, history length, integrity checks. | `01_04_eda.py` (pipeline) |
| `emotion_cross_source_spearman.png` | The emotion sources (GoEmotions, NRC word lists, VAD) agree where they should. | `02_05_diagnostics.py` (pipeline) |

`eda_stats.json` (the numbers behind the EDA charts) is in `results/figure_data/5_eda/`.

## 6_supporting_evidence

| Chart | What it checks | Built by |
|---|---|---|
| `controls.png` | No leak: with clicks shuffled every ranker scores 0.501-0.502 (chance); shuffled emotion scores like real emotion in the earlier neural + emotion version (the final one passed this check on validation, D106). | `07_07_final_figures.py` |
| `fold_evidence.png` | The gain repeats: in the standard setting it is positive on all four rolling folds; in real time it stays near the noise. | `07_07_final_figures.py` |
| `same_day_check.png` | Why the real-time setting scores higher: LightGBM 0.711 with same-day clicks vs 0.665 without; the click rate alone falls from 0.647 to 0.557. | `07_07_final_figures.py` |
| `two_settings_all_metrics.png` | Standard: every metric gains significantly. Real-time: AUC is flat and emotion significantly lowers nDCG@5, nDCG@10, Precision@5, Recall@10, Hit rate@5. | `07_07_final_figures.py` |
| `not_topic.png` | Emotion is not just topic: inside one category the emotion match still beats chance (AUC 0.555 vs 0.500). | `07_07_final_figures.py` |
| `emotion_validation.png` | The emotion scores agree with human ratings on SemEval-2007 (Spearman 0.19 to 0.72, highest for valence), higher than the NRC word lists on every emotion. | `07_07_final_figures.py` |
| `congruence_controls.png` | The congruence pattern survives topic and popularity controls. | `10_01_congruence_contrast.py --figures` |
| `congruence_profile_comparison.png` | With the M7d reader profile (recency decay 0.9) congruence still holds: validation share 62.0% vs 63.2%, AUC 0.569 vs 0.574, decile ratio 2.33x vs 2.41x (D116). | `10_01_congruence_contrast.py --profile m7d --figures` |

## Names used in charts

| Display name | Code |
|---|---|
| Popularity | M0 |
| Keyword match (TF-IDF) | M1 |
| Meaning match (Sentence-BERT) | M2 |
| Meaning + emotion | M3b+ (earlier version: M3) |
| LightGBM ranker | M4v6_R1 (standard), M4v6 (real-time) |
| LightGBM + emotion | M5v6_R1 (standard), M5v6 (real-time) |
| Neural ranker (NRMS) | M6 |
| Neural + emotion | M7d (earlier version: M7b) |
| Combined ranker (LightGBM + neural) | B0_R1 |
| Combined + emotion | B1_R1 (with M7d: B1d) |
| Standard setting (previous days only) | R1 |
| Real-time setting (with same-day clicks) | R2 |

## Metrics in simple words

- **AUC**: the chance that a clicked article is ranked above a non-clicked one in the same list; 0.50 = random, 1 = perfect.
- **MRR**: 1 divided by the position of the clicked article (1 = first place), averaged over clicks.
- **nDCG@5 / nDCG@10**: how good the order of the top 5 / top 10 is, giving more credit to clicks near the top (0 to 1).
- **Precision@5**: share of the top 5 that the user clicked. **Recall@10**: share of the user's clicks that appear in the top 10.
- **Hit rate@5 / @10**: share of lists with at least one click in the top 5 / top 10.
- **Gain**: emotion model minus its twin without emotion. **Holm p**: p-value corrected for testing many gains at once; above 0.05 = not
  significant. **CI**: 95% confidence interval, clustered by reader.
