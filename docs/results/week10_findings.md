# Week-10 findings

Three secondary analyses, built only from saved predictions and saved emotion / profile features (no training, no model rerun).
Decisions: D111-D115 in `docs/decisions.md`. Figures: `results/figures/4_analysis/` (see its README).

## A. Combined + emotion with the final neural + emotion model

- **Question:** does the Combined + emotion blend gain more over the Combined ranker when its neural part is the final neural + emotion model?
- **Finding:** at the ranker's weight (0.6, fixed on validation and committed before the one test-day read), test-day AUC
  0.6628 -> 0.6662 (+0.0034, 95% CI +0.0026 to +0.0041, Holm p 1e-16); nDCG@10 +0.0021
  (Holm p 8e-06). Validation gain +0.0050. Compared with the Combined + emotion in the main results: +0.0010 AUC
  (Holm p 6e-05); nDCG@10 not significantly different.
- **Verdict:** better than the ranker and slightly better than the main-results version; a secondary result.

## B. Congruence vs contrast

- **Question:** do readers click articles whose emotion is similar to their usual emotions, or different?
- **Finding:** click rate rises steadily from the least to the most similar decile (2.73x on fit,
  2.41x on validation). In 63.2% of validation lists the clicked article is the more similar one
  (50.8% with shuffled clicks); similarity alone has a within-list AUC of 0.574. The pattern holds within topic and
  within popularity groups. Negative-history readers are MORE congruent (64.1%) than positive ones (61.9%).
- **Verdict:** congruence, for all readers and for both negative and positive readers; no sign of mood repair.
- **Robustness (D116):** Yes: with the M7d profile the congruence finding holds on fit and validation (validation: decile ratio 2.33x vs 2.41x, more-similar share 62.0% vs 63.2% with 50.7% shuffled, AUC 0.569 vs 0.574), it survives the topic and popularity controls, and negative readers stay more congruent than positive ones (+3.4 pts), so still no mood repair.

## C. Diversity with the final models

- **Question:** does emotion matching narrow what readers see?
- **Finding (validation):** the share of the top 10 in the reader's own dominant emotion rises (Meaning +2.7%, LightGBM +0.6%, Neural +3.1%, Combined +1.7%) and the emotional distance
  within the top 10 falls (Meaning -2.9%, LightGBM -1.7%, Neural -5.4%, Combined -3.4%); the number and entropy of distinct emotions change by less than 1%; catalogue coverage never falls
  (Meaning +0.0 pts, LightGBM +0.1 pts, Neural +0.9 pts, Combined +0.6 pts). The test-day check agrees.
- **Verdict:** narrows slightly for all four approaches (a few percent of the twin's value), by the rule fixed before the test-day check.

## What to claim in the thesis

- The emotion gain of the Combined ranker is larger with the final neural + emotion model (+0.0034 test-day AUC), as a secondary
  result computed after the main results; the main tables keep the pre-declared Combined + emotion.
- Readers click emotionally congruent news: a clear, monotone pattern on fit and validation that survives topic and popularity controls and
  the shuffled-click control.
- Emotion matching makes lists slightly more emotionally homogeneous (own-emotion share up by about 1-3%), without reducing catalogue
  coverage; this is a small, measurable trade-off worth discussing ethically.

## What NOT to claim

- Not that the new Combined + emotion replaces the main result: it was built after the test day had been seen for its neural part.
- Not that congruence is causal: the analysis is observational (readers chose among the articles they were shown).
- Not that emotion matching creates filter bubbles: the narrowing is a few percent, emotion variety barely changes and coverage does not fall.
- Not mood repair: negative-history readers pick similar news at least as often as others (no test day was used for task B).
- Not that the 50% line is the exact chance level of the within-list share: the shuffled-click control (about 51%) is the right reference.
