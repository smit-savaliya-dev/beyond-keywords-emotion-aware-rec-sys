# Code review: correctness, leakage and error handling (30 Nov 2026)

A line-by-line review of the code every result depends on, looking for code that works in one case and fails in another: metric
definitions, ties, statistics, data leakage, edge cases and error handling. Static check: `pyflakes` over `src/`, `scripts/` and `tests/`
is clean (one report, `folds` in `scripts/08_01_regimes.py`, is a false positive: the closure runs inside `study.optimize`, before `del`).
Decision D130.

## Findings

| Area | What was checked | Result | Action |
|---|---|---|---|
| AUC (`src/evaluation/metrics.py`) | Mann-Whitney form with average ranks for ties, against `sklearn.metrics.roc_auc_score` (the MIND reference) | correct; NaN for a list with one label class (counted and warned by `evaluate`) | none |
| MRR | sum of 1 / rank over the clicked articles divided by the number of clicks (MIND `mrr_score`) | correct | none |
| nDCG@5 / @10 | gains 2^y - 1, discounts log2(rank + 1), ideal order from the labels (MIND `ndcg_score`) | correct; NaN without a click (no validation or test list has none) | none |
| Precision@k | clicks in the top k divided by k | standard convention; for the 7.4% of validation lists with fewer than 5 candidates (2,239 of 30,270) P@5 cannot reach 1. Every model is scored on the same lists, so twin gains are unaffected | documented here |
| Recall@k, hit rate@k | clicks in the top k / all clicks; at least one click in the top k | correct | none |
| Ties (`src/evaluation/metrics.py`, `evaluate.py`) | ordered by a seeded random key, never by log order (`position` is never used); AUC does not depend on ties | correct | none |
| Evaluation contract (`evaluate.attach_scores`) | every candidate scored once, no NaN or inf, no duplicate keys, nothing unscored | raises a clear error for each | none |
| Holm (`src/evaluation/stats.py`) | step-down, monotone, capped at 1, input order kept | correct | none |
| User-clustered paired test | CR1 cluster-robust standard error, t with clusters - 1 df; equals the paired t-test with one pair per user (unit test) | correct | none |
| Zero-spread edge case | `paired_test` and `clustered_paired_test` returned p = 1 when every difference was identical and NON-zero (no spread), the opposite of the truth | **fixed**: p = 0 then, p = 1 only when all differences are 0. No saved table had such a row (all `results/tables/*.csv` checked), so no result changed | unit test added |
| Subgroup gains (`src/evaluation/subgroups.group_gains`) | CI by user bootstrap; p from the per-impression paired t-test | p is not clustered by user, so it is slightly optimistic; these tables are labelled exploratory and their CIs are clustered | documented here and in the limitations |
| Time windows (`src/models/ltr_v6.window_counts`) | events counted in [t - width, t): strictly earlier, the row's own impression excluded | correct; the key-time packing assumed non-negative keys and times below 10^7 s without checking | **guard added** (ValueError); no result changes |
| Previous-days-only features (`src/models/same_day.py`) | every count cut at 00:00 of the row's day | correct (unit test: no event of the row's own day is seen) | none |
| Popularity (`src/models/lightgbm_ranker.past_popularity`) | click rates from days strictly before the row's day; first day gets the fixed prior | correct | none |
| Reader profiles (`src/ranking/congruence.py`, `behaviour.py`) | built from the MIND history column only (clicks before the logging period); unknown items skipped; empty history = corpus mean | correct | none |
| Same-day profiles (`behaviour.same_day_profiles`) | only clicks in strictly earlier impressions of the same day (`merge_asof`, `allow_exact_matches=False`) | correct | none |
| Selection and the test day | settings chosen on validation, frozen with a hash, one test-day run per model (`src/utils/run_registry.check_final_dev` refuses a second run without a written reason) | correct | none |
| Min-max fusion (`src/ranking/fusion.py`) | a constant list becomes 0, no division by zero | correct | none |
| Saved models | checkpoints hold state dictionaries only, no pickled project classes | moving modules cannot break loading | none |
| Seeds | `SEED = 42` and the per-model seed lists in `src/config.py`; LightGBM and NRMS seeds 42-44; tie-break seed 42; charts saved with fixed metadata | reproducible | none |

## Not changed, on purpose

Decision-reference comments stay: they explain why a value is what it is. Same-named functions in different scripts (`tune`, `final_dev`,
`select`) do different work for different models and are not duplicates; the only true duplicates (four copies of a per-impression reader)
now share `src.evaluation.evaluate.load_per_impression`.
