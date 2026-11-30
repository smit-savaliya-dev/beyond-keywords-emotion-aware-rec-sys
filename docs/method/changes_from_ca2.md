# Changes from the CA2 proposal

The CA2 proposal planned eight models M0-M7 in twin pairs (each without and with emotion) on MIND-small, AUC as the primary metric with
MRR, nDCG@5/10 and precision / recall / hit rate at K, paired tests with Holm correction and effect sizes, segmented, cold-start and error
analyses, an ethics discussion, and four congruence measures (cosine, dominant-emotion match, KL divergence, per-class affinity).
This page lists what changed and why, with the decision ids of `docs/decisions.md` where the evidence is.
(The CA2 document itself is not in this repository; this page follows the commitments as listed by the student. Check it against the CA2
PDF before submission.)

## CA2 commitment by commitment
| CA2 commitment | Planned | Done | Reason for any difference | Decisions |
|---|---|---|---|---|
| Emotion classes | 6 classes (anger, fear, joy, sadness, surprise, neutral) | 6 classes kept for **reporting** (v2b labels, `src/emotion/goemotions.py`); models use soft scores on 8 GoEmotions emotions (`go_pct_*`), mapped to the 6 classes where a class view is needed | A hard label called 76-81% of articles neutral and throws information away; soft scores keep it | D08, D25, D38, D47 |
| Reader profile | Recency profile of the last 50 clicks; corpus profile for new users | Done: last 50 known history clicks; cold start = corpus-mean profile. Final weights: M3b+ equal weights (decay 1.0), M7d recency decay 0.9 | The equal-weight window was 0.0004 better on validation for M3b+ (pre-declared rule) | D11, D77, D107 |
| Fusion formula | score = alpha x content + (1 - alpha) x emotion, alpha in 0-1 | Done: alpha x minmax(content) + (1 - alpha) x minmax(emotion) within each impression, alpha grid 0-1 on validation. M3 alpha 0.8; M3b+ 0.8; M7d 0.75 / 0.80 / 0.80 per seed | - | D53, D58, D77, D107 |
| Congruence measures | Cosine, dominant-emotion match, KL, per-class affinity | Cosine (main), KL (variant and exploratory), valence distance (variant); dominant match and per-class affinity evaluated afterwards as single signals on fit and validation (see "Dominant match and per-class affinity" below) | Soft-probability design (no hard label as a model feature) | D11-D14, D120 |
| Manual validation sample with Cohen's kappa | Hand-label a sample of MIND headlines, kappa vs the model | Replaced by SemEval-2007 Task 14 (1,250 human-rated headlines): kappa for label rules on trial, Spearman per emotion on test (GoEmotions valence 0.72; anger, fear, joy, sadness 0.46-0.60) | Hand labelling was cancelled; SemEval gives independent human ratings | D26, D45-D49 |
| Lexicon as a second labeller | NRC lexicon labels next to GoEmotions | Done: NRC EmoLex and NRC VAD features as source B, checked on SemEval (NRC also passes, D49) and against GoEmotions (cross-source Spearman, `5_eda/emotion_cross_source_spearman.png`) | - | D06, D07, D26, D29, D49 |
| Statistical tests | Paired t-test and Wilcoxon, Holm, effect sizes, seed variance | Paired t-test (user-clustered standard errors for the final tables), Holm, Cohen's dz; Wilcoxon kept as a robustness column only; 3 seeds per model and the twin's seed noise used in the selection rule | Wilcoxon gave 93 false positives out of 101 with shuffled labels here, so it is not the primary test | D09, D83, D86, D108-D109 |
| Experiment tracking | MLflow | Not used. Every run is logged in `results/tables/runs_log.csv`, frozen settings with hashes in `results/frozen/`, decisions in `docs/decisions.md` (all in git) | Lighter, versioned with the code, and enforces one test-day run per model | D19, D72 |
| NRMS reproduction | About 0.66 AUC (static word embeddings) / about 0.69 (language-model embeddings) | Not reached: M6 validation 0.6407 (inside the pre-declared gate), test day 0.6082 | GloVe could not be downloaded (mpnet input embeddings instead), MIND-small, training on fit days only; see `docs/results/nrms_reproduction_note.md` | D80, D86 |
| Business metrics | Precision, recall and hit rate at K | Done: P@5, R@10, HR@5, HR@10 for every final model and every pair | - | D109 |
| Counterfactual explanation | "What if the article's emotion were different" | Not done: future work. Error-analysis examples show where emotion helped and hurt (`docs/results/error_analysis_final.md`) | Time | - |
| Demonstrator | A working demo application | Not built in this repository (the README links a separate platform, AURA). `scripts/demo.py` shows the ranking for one impression from saved files | Time; the thesis is about the offline evaluation | - |

## Kept as planned
| CA2 commitment | Where it is |
|---|---|
| Twin pairs: every emotion model has a twin without emotion | `docs/results/final_results_table.md`, D109 |
| AUC primary; MRR, nDCG@5, nDCG@10, P@5, R@10, HR@5, HR@10 | `results/tables/final_metrics_all_models.csv` |
| Paired tests, Holm, effect size (dz) | `results/tables/final_emotion_gains_all_metrics.csv`, `src/evaluation/stats.py` |
| fit / valid / test split, test once per model | `results/tables/runs_log.csv` (one test-day run per model), D19 |
| Popularity (M0), TF-IDF (M1), Sentence-BERT (M2) baselines | D21-D23, D50-D51, D57 |

## Changed
| Area | CA2 plan | What was done | Why | Decisions |
|---|---|---|---|---|
| Emotion scores | One emotion label per article | Soft GoEmotions probabilities on title and abstract scored separately, combined; percentile features (`go_pct_*`); labels only for reporting | A single label called 76-81% of articles neutral; soft scores keep the information. Supervisor-approved design | D01-D08, D30-D33, D38 |
| Emotion validation | Hand labels on MIND headlines | Validation against human ratings on SemEval-2007 headlines | Hand labelling was cancelled; SemEval gives independent human ratings | D45-D49 |
| Meaning + emotion (M3) | One fusion model | Final model is **M3b+** (late fusion, profile = plain mean of the last 50 clicks); the first M3 is kept as an earlier version | M3b+ was better on validation (pre-declared week-7 rule) | D52-D58, D77 |
| LightGBM pair (M4 / M5) | One pair | Final pair is **M4v6_R1 / M5v6_R1** (fuller features, rolling-origin folds, previous-days-only behavioural features) | The first M5 lost to M4 because emotion scores let the trees memorise items (popularity in disguise); the rebuilt pair compares like with like | D69-D71, D81-D85, D90-D95 |
| Neural pair (M6 / M7) | NRMS with emotion inside the network | M6 = NRMS; final **M7d** = M6 fused late with the personal emotion match. The in-network version (M7b) had no effect and is kept as an earlier version | None of M7a-c passed the pre-declared rule on validation (gains +0.0002 to +0.0014, within seed noise); late fusion gained +0.006 on validation and +0.0053 on the test day | D86-D88, D105-D108 |
| NRMS word embeddings | GloVe (as in the NRMS paper) | Input embeddings from all-mpnet-base-v2 | GloVe could not be downloaded in this environment | D80 |
| Combined models | Not planned | Blends of LightGBM and NRMS (B0 / B1), compared at the same blend weight; B1d (with M7d) as a secondary result | Test whether the two model families add up; same weight so the gain measures emotion, not the weight | D83, D89, D97, D111-D112 |
| Settings | One evaluation setting | Two: **standard** (previous days only, primary) and **real-time** (same-day clicks, secondary) | The real-time features carried same-day click-through, which hid the emotion effect and is not the standard offline protocol | D90-D95 |
| Robustness | Single validation day | Rolling-origin folds (days 11-14), three seeds, a pre-declared "Rule 8" for choosing emotion variants | One validation day was too noisy to choose between variants | D81, D83 |
| Uncertainty | Paired t-test per impression | Paired t-test with the standard error clustered by user, Holm over 4 pairs x 8 metrics | Impressions of the same user are not independent | D108-D109 |
| Congruence measures | Cosine, dominant-emotion match, KL, per-class affinity | Cosine (main), KL (variant and exploratory), valence distance (variant), plus personal and other-user controls; all of these feed the models through the cosine. Dominant-emotion match and per-class affinity were evaluated later as single click signals on fit and validation, not used in the models (section below) | The supervisor-approved design uses soft probabilities everywhere and never a hard label as a model feature; the two label-based measures carry a weaker signal than the cosine | D11-D14, D52-D53, D120 |
| Extra analyses | - | When emotion helps (week 7), congruence vs contrast and mood repair, diversity and coverage of the final models | Questions raised by the results and by the supervisor | D74-D78, D113-D116 |

## Dominant match and per-class affinity (CA2 measures, evaluated afterwards)
Both were tested as single click signals with the same method as the other congruence measures (per-impression clicked-minus-unclicked
t-test, dz, Holm, user-level test, within-impression AUC, shuffled-click control), on fit and validation only
(`scripts/steps/11_01_congruence_measures_ca2.py`, `results/tables/congruence_measures_ca2.csv`, D120).
On validation dz: dominant match 0.068 (personal 0.069), class affinity 0.059 (personal 0.079), cosine personal 0.242; within-impression AUC 0.515 / 0.522 vs 0.569; fit dz 0.055 to 0.148 vs cosine 0.249. All significant at impression and user level (Holm) on both parts; shuffled clicks dz -0.001 to 0.008, AUC 0.500-0.503.
**Reading:** readers do click articles whose dominant emotion matches their own, and articles from emotion classes they read often, but these
hard-label measures carry less signal than the soft cosine on 8 emotions (dz about a quarter to two thirds of it). The cosine therefore stays
the measure used by every emotion model; the two CA2 measures confirm the congruence finding with a simpler, label-based definition.

## Planned but only partly done
| CA2 commitment | Status | Note |
|---|---|---|
| Segmented and cold-start analysis | Done for the LightGBM pair only (`results/tables/v7_subgroups.csv`); item cold start is not testable on MIND | See `docs/method/limitations.md` |
| Gain by article dominant emotion | Done for the first M3 vs M2 only (`results/tables/m3_where_it_helps_dev.csv`) | Not repeated for the final pairs |
| Error analysis and explanation examples | Done for the LightGBM pair (`docs/results/error_analysis_final.md`) | Not for M3b+ or M7d |
| NRMS reproduction | M6 reaches 0.6407 on validation (inside the pre-declared 0.63-0.66 gate) but 0.6082 on the test day, below published NRMS results | Reasons: mpnet instead of GloVe embeddings, MIND-small, training on fit days only, early stopping on one validation day |
| Comparison with Akter et al. | Not done yet | To be written for the thesis discussion |

## Honesty notes
- The test day was looked at again in weeks 7-10 (each model still has one test-day run); every later test-day number is labelled a
  further look, and the rolling folds are the primary evidence for the tree models (D79, `docs/results/final_results_table.md`).
- The shuffled-user control (D13) was added after seeing results, as a stricter check; both are reported, and the stricter user-specific
  measure is the headline so personalisation is not overstated (Q01 in `docs/history/open_questions.md`).
