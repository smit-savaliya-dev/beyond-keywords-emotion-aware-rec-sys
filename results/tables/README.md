# Result tables

Every table here is read by code, a test or a document. File names start with the stage or plan that wrote them. "Test day" = 15 Nov (dev),
"valid" = 14 Nov, "fit" = 9-13 Nov.

## Start with these
| File | What |
|---|---|
| `final_metrics_all_models.csv` | **The final models x 8 metrics** on the test day, both settings (`scripts/steps/08_03_final_metrics.py`) |
| `final_emotion_gains_all_metrics.csv` | **Emotion model minus its twin**, 8 metrics, user-clustered 95% CI, p, Holm p, dz |
| `final_model_choice_valid.csv` | How the final pair per approach was chosen on validation AUC (D109) |
| `all_versions_full.csv` | Every model version with validation and test-day AUC, nDCG@10, MRR |
| `summary.csv` | Metrics of every model on every part (one row per model and part) |
| `runs_log.csv` | Every run, with mode, settings hash and git commit; one `final-dev` row per model |

## Prefixes
| Prefix | Meaning | Written by |
|---|---|---|
| `final_*` | Final evaluation of the final models (week 9) | `08_03`, `08_04` |
| `combined_m7d_*` | Combined + emotion rebuilt with M7d (secondary result) | `09_02_combined_m7d` |
| `congruence_vs_contrast_*` (and `_m7d_profile_*`) | Congruence vs contrast and mood repair, fit and valid; robustness with the M7d profile | `10_01_congruence_contrast` |
| `diversity_final_*` | Diversity and coverage of the final models | `10_02_diversity_final` |
| `congruence_measures_ca2.csv` | Dominant-emotion match and per-class affinity as click signals (fit, valid) | `11_01_congruence_measures_ca2` |
| `segments_all_pairs_valid.csv` | Emotion gain by segment for the three model pairs (valid, exploratory) | `11_02_segments_all_pairs` |
| `error_analysis_m7d_valid.csv` | Error-analysis examples for M7d vs M6 (valid) | `11_03_error_analysis_m7d` |
| `rerank_equivalence_valid.json` | The reusable re-ranker against the saved M3b+ and M7d validation scores (D125) | `11_04_rerank_equivalence` |
| `v8_*` | Plan v8: the neural + emotion variants M7d / M7e / M7f, seeds, alpha grid, selection | `09_01_nrms_v8` |
| `v7_*` | Plan v7: the two settings (standard / real-time), folds, Rule 8, subgroups, test-day families, error analysis | `08_01`, `08_02` |
| `v6_*` | Plan v6 (week 8): rolling folds, tree and NRMS selection, blends, twin analysis | `07_02` - `07_06` |
| `behaviour_e*` | Plan v5 (week 7) experiments E1-E9 (consistency, windows, drift, new articles, topic, time, M3b+, M5b, personas, diversity) | `06_*` |
| `m0_*`, `m1_*`, `baselines_*` | Baselines M0 (popularity) and M1 (TF-IDF) | `04_01` - `04_03` |
| `m2_*`, `m3_*`, `m2m3_*`, `sbert_*` | Sentence-BERT (M2) and the first M3, their comparison and the encoder check | `04_04` - `04_08` |
| `m4m5_*`, `m5_*`, `ltr_*`, `M4_*`, `M5_*` | The first LightGBM pair (M4, M5), its controls and feature tables | `04_09` - `05_03` |
| `model_ladder.csv`, `results_chart_captions.json` | Week-6 summary charts | `05_04`, `05_05` |
| `emotion_*`, `lexicon_*`, `token_lengths.json` | Emotion layer: scores, features, thresholds, variants, lexicon coverage | `02_*` |
| `semeval2007_*` | Validation of the emotion scores on SemEval-2007 headlines | `02_10`, `03_09` |
| `congruence_signal_*`, `emotion_signal_*` | Click signal of item emotion and of congruence with the reader's history (fit, valid) | `03_01`, `03_02` |
| `context_windows_*`, `true_recency_*`, `percentile_robustness*` | Short vs long history windows, true recency, train-only percentiles | `03_05` - `03_07` |
| `story_*` | Data for the week-5 story charts | `03_08` |

Tables that were written but never read again are not kept in the final repository (D99; git history has them).
