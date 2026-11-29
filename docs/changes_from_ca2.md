# Changes from the CA2 proposal

The CA2 proposal planned eight models M0-M7 in twin pairs (each without and with emotion) on MIND-small, AUC as the primary metric with
MRR, nDCG@5/10 and precision / recall / hit rate at K, paired tests with Holm correction and effect sizes, segmented, cold-start and error
analyses, an ethics discussion, and four congruence measures (cosine, dominant-emotion match, KL divergence, per-class affinity).
This page lists what changed and why, with the decision ids of `docs/decisions.md` where the evidence is.
(The CA2 document itself is not in this repository; this page follows the commitments as listed by the student. Check it against the CA2
PDF before submission.)

## Kept as planned
| CA2 commitment | Where it is |
|---|---|
| Twin pairs: every emotion model has a twin without emotion | `docs/final_results_table.md`, D109 |
| AUC primary; MRR, nDCG@5, nDCG@10, P@5, R@10, HR@5, HR@10 | `results/tables/final_metrics_all_models.csv` |
| Paired tests, Holm, effect size (dz) | `results/tables/final_emotion_gains_all_metrics.csv`, `src/stats.py` |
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
| Congruence measures | Cosine, dominant-emotion match, KL, per-class affinity | Cosine (main), KL (variant and exploratory), valence distance (variant), plus personal and other-user controls. Dominant-emotion match and per-class affinity were **not** evaluated as congruence measures | The supervisor-approved design uses soft probabilities everywhere and never a hard label as a feature, which rules out a dominant-label match; cosine on the 8 emotion percentiles already compares the per-class profile. Dominant emotions are used for reporting and for the diversity "narrowing" measure | D11-D14, D52-D53 |
| Extra analyses | - | When emotion helps (week 7), congruence vs contrast and mood repair, diversity and coverage of the final models | Questions raised by the results and by the supervisor | D74-D78, D113-D116 |

## Planned but only partly done
| CA2 commitment | Status | Note |
|---|---|---|
| Segmented and cold-start analysis | Done for the LightGBM pair only (`results/tables/v7_subgroups.csv`); item cold start is not testable on MIND | See `docs/limitations.md` |
| Gain by article dominant emotion | Done for the first M3 vs M2 only (`results/tables/m3_where_it_helps_dev.csv`) | Not repeated for the final pairs |
| Error analysis and explanation examples | Done for the LightGBM pair (`docs/error_analysis_final.md`) | Not for M3b+ or M7d |
| NRMS reproduction | M6 reaches 0.6407 on validation (inside the pre-declared 0.63-0.66 gate) but 0.6082 on the test day, below published NRMS results | Reasons: mpnet instead of GloVe embeddings, MIND-small, training on fit days only, early stopping on one validation day |
| Comparison with Akter et al. | Not done yet | To be written for the thesis discussion |

## Honesty notes
- The test day was looked at again in weeks 7-10 (each model still has one test-day run); every later test-day number is labelled a
  further look, and the rolling folds are the primary evidence for the tree models (D79, `docs/final_results_table.md`).
- The shuffled-user control (D13) was added after seeing results, as a stricter check; both are reported, and the stricter user-specific
  measure is the headline so personalisation is not overstated (Q01 in `docs/open_questions.md`).
