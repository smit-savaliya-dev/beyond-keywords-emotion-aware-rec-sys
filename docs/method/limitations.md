# Limitations

Collected from `docs/results/final_results_table.md`, `docs/results/week10_findings.md`, `docs/history/open_questions.md` and the decision log, in one place
for the thesis. Each line says what the limitation is, why it matters and where the evidence is. The checks that guarded against the
usual evaluation mistakes, with our evidence, are in [evaluation_checklist.md](../guides/evaluation_checklist.md).

## Data and evaluation design
| Limitation | Why it matters | Evidence |
|---|---|---|
| One dataset (MIND-small), one test day (15 Nov), one validation day (14 Nov) | Results may not carry over to other days, sites or larger MIND | `docs/results/final_results_table.md` |
| The test day was looked at again in weeks 7-10 (still one run per model) | Later test-day numbers are a further look, not a clean first look; the rolling folds are the primary evidence for the tree models | D79, `results/tables/runs_log.csv` |
| News stands in for ads; MIND has no ads | Any claim about ad ranking is a transfer argument only | `docs/results/final_results_table.md` |
| Item cold start cannot be tested: 21-29% of candidates were never shown before their day, and MIND gives no later outcome for them | The models' behaviour on new items is unknown | `docs/results/final_results_table.md` |
| Validation shares 70.8% of candidates with the training days, the test day only 19.4% | Validation rewards item memorisation; validation gains can overstate test-day gains | Q15, D69 |
| The profile uses the MIND history column only (clicks before the log period) | "Recent reading" means the history list, not live behaviour | Q07, Q09, D39-D42 |

## Emotion layer
| Limitation | Why it matters | Evidence |
|---|---|---|
| GoEmotions was trained on Reddit comments, not news | Domain shift; SemEval-2007 agreement is moderate | D46-D49, `6_supporting_evidence/emotion_validation.png` |
| SemEval validates headlines only; half of the score comes from abstracts | Abstract scoring is not checked against humans | Q10 |
| No human labels on MIND headlines (hand labelling cancelled) | Emotion scores are validated indirectly | D45 |
| Percentile features are ranked over all items, including test-day items (no labels involved) | Transductive, not leakage; changing it moves dz by at most 0.0002 | Q03, D43 |
| Dominant-emotion match and per-class affinity were not evaluated as congruence measures | Two CA2 measures are missing | `docs/method/changes_from_ca2.md` |

## Models
| Limitation | Why it matters | Evidence |
|---|---|---|
| Effects are small (AUC +0.0023 to +0.0053, dz 0.02-0.05) | Statistically clear, practically modest | `results/tables/final_emotion_gains_all_metrics.csv` |
| The final LightGBM pair (0.6645 / 0.6696) is below the week-6 LightGBM (0.6739) on the test day | The claim is "emotion beats its fairly tuned twin", not "emotion gives the best recommender" | `docs/results/final_results_table.md` |
| Part of the standard-setting LightGBM gain is item-level emotion (users with no history also gain +0.011) | The gain is not purely personal matching | `results/tables/v7_subgroups.csv` |
| NRMS is weak (test day 0.6082) and uses mpnet input embeddings instead of GloVe | The neural pair is below the published NRMS level | D80, `docs/method/changes_from_ca2.md` |
| The main Combined + emotion blends with the earlier neural + emotion model (M7b); the version with M7d is a secondary result | It was declared before the test day | D97, D111-D112 |
| The real-time setting uses earlier clicks of the test day itself | Its scores are not comparable with standard offline MIND results | D90 |
| M7d's emotion-permuted control exists on validation only | No test-day control for the final neural pair (a new test-day run is not recommended) | `results/tables/summary.csv` (`M7d_ctrl_permuted`) |

## Analyses
| Limitation | Why it matters | Evidence |
|---|---|---|
| Segment, cold-start and error analyses cover the LightGBM pair only | Who benefits from M3b+ and M7d is not shown | `results/tables/v7_subgroups.csv`, `docs/results/error_analysis_final.md` |
| Congruence vs contrast is observational (readers choose among what they were shown) | It shows association, not cause | D113 |
| The within-list "more similar" share has a chance level slightly above 50% (shuffled clicks about 51%) | The shuffled control, not 50%, is the reference | D113 |
| Diversity is measured on the shown candidate lists, not on the whole catalogue | Narrowing in a live system could differ | D114-D115 |
| Subgroup p-values (`group_gains`) come from a per-impression paired t-test, not clustered by user (their 95% CIs are) | The p-values of the exploratory segment tables are slightly optimistic; read the CIs | `docs/checks/code_review.md`, D130 |
| Precision@5 divides by 5 even for the 7.4% of validation lists with fewer than 5 candidates | Absolute P@5 is a little lower than a per-list cap would give; twin gains are unaffected (same lists) | `docs/checks/code_review.md` |
| Compute: GPU steps and multi-hour tuning are not rerun in the clean-clone check | Those parts rely on saved run files, frozen settings and hashes | `docs/checks/reproducibility_check.md` |
