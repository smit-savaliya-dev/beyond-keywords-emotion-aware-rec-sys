# Evaluation checklist for recommender experiments

**For:** anyone who adds a new signal (emotion, sentiment, context, a new feature family) to a recommender and wants to know if the gain
is real. **Why evaluations go wrong:** offline gains are small, data are time-ordered, items repeat between days, and many variants are
tried on the same day, so a model can look better because it memorised items, saw the future, was tuned more, or got lucky. Each check
below says what to do, why, how, what it showed in this project (MIND-small news clicks; test day 15 Nov, validation 14 Nov, training
9-13 Nov), where the code is, and a three-line minimum version for small projects. Every number is listed with its source at the end.

## 1. Compare twin models

**What.** Build the model twice, without and with the new signal, with the same features otherwise, the same tuning budget and the same seeds.

**Why it matters.** A gain over a weaker or differently tuned model is not a gain from the signal. A strong earlier model that happens to
score higher on the test day is not the right comparison either.

**How.** (1) Freeze one feature list and add only the new signal for the twin. (2) Give both the same search budget (we used 8 Optuna trials
each) and the same seeds. (3) Choose the pair on validation only, by a rule written down before. (4) Report the gain of each twin pair.

**Our evidence.** Every emotion claim is a twin comparison: test-day AUC gains +0.0040 (Meaning), +0.0051 (LightGBM), +0.0053 (Neural),
+0.0023 (Combined), all Holm-significant. The week-4 LightGBM scores 0.6739 on the test day, above the final LightGBM twin (0.6645), but
on validation it was lower (0.6745 vs 0.6762), so the pre-declared validation rule (D109) correctly did not pick it; choosing it after
seeing the test day would have been selection on the test set. Its own emotion twin also lost on the test day (-0.0030, D71). Before the
week-8 audit the twins were NOT equal: Meaning match had 4 settings tried and Meaning + emotion 44 (`docs/history/plans/audit_v6.md`, section e).

**Code.** `scripts/steps/08_03_final_metrics.py` (choice on validation, gains); `scripts/steps/07_02_trees_v6.py` and `src/ltr_v6.search_space` (same
Optuna budget for both twins); `src/stats.clustered_paired_test`.

**Minimum version.** Train A and A + signal with identical settings and seeds.
Pick them on validation by a rule you wrote first.
Report B - A, not B against your best-ever model.

## 2. Use rolling time folds, not one validation day

**What.** Evaluate on several consecutive days, each time training on the days before it.

**Why it matters.** One validation day can share many items with training, so a model that memorises items looks good there and fails later.

**How.** (1) Define folds: test on day d, train on days before d (we used four: 11, 12, 13, 14 Nov). (2) Train each model on every fold with
several seeds. (3) Count fold wins and compare the gain with the seed noise. (4) Measure the item overlap between training and each test day.

**Our evidence.** M5b (LightGBM + raw emotion features) beat the week-4 LightGBM by +0.0093 AUC on validation and lost by -0.0092 on the
test day. The audit found why: 70.8% of validation candidate rows were articles already shown in training, but only 19.4% of test-day rows.
With rolling folds, the final standard-setting LightGBM gain is positive on all four folds (+0.0129, +0.0052, +0.0049, +0.0050) against a
twin seed noise of SD 0.0021; the real-time gain stays near noise (+0.0036, +0.0011, -0.0006, +0.0007).

**Code.** `src/ltr_v6.fold_masks`, `FOLDS`; `scripts/steps/07_00_audit.py` (`overlap`); `scripts/steps/08_02_regime_analysis.py` (fold evidence).

**Minimum version.** Hold out at least three later days, not one.
Train on the days before each.
Check the gain has the same sign on every fold and is above seed noise.

## 3. Check for same-day leakage and easy signals

**What.** Know which features use information from the day being ranked, and compare with a setting that uses previous days only.

**Why it matters.** Same-day clicks are a very strong, easy signal; they can hide (or fake) the effect of the new signal, and many offline
results quietly use them.

**How.** (1) Build behavioural features twice: from previous days only (standard) and including earlier same-day events (real-time).
(2) Score one such feature alone. (3) Report the new signal's gain in both settings, the standard one as primary.

**Our evidence.** LightGBM without emotion scores 0.711 with same-day clicks and 0.665 with previous days only; the 24-hour click rate
alone scores 0.647 vs 0.557 on validation. Emotion adds +0.0051 AUC in the standard setting (significant) but +0.0007 in the real-time one
(Holm p 0.069, not significant).

**Code.** `src/models/same_day.py` (`prev_day_features`, `same_day_columns`); `scripts/steps/08_01_regimes.py`.

**Minimum version.** List every feature that uses clicks or impressions.
Rebuild them from previous days only and rerun.
If the gain disappears, report that.

## 4. Do not let raw item features act as item IDs

**What.** Check whether a new item-level feature lets the model recognise individual items.

**Why it matters.** A continuous item score with almost one value per item works like an item ID; tree models then learn item popularity
from training clicks, which looks like a gain from the signal on days that share items.

**How.** (1) Count distinct values per item feature. (2) Add a control that gives each item another item's vector (keeps identity,
destroys meaning). (3) Split the gain into items seen and not seen in training. (4) Prefer user-relative features (the match between item and
reader) over raw item scores.

**Our evidence.** One raw emotion column had 6,099 distinct values on 6,144 validation items. The week-4 LightGBM + emotion gained +0.0142
on validation but -0.0030 on the test day; on validation the gain was +0.0145 on items seen in training and +0.0013 (not significant) on
unseen ones (D69, D71). 18.4% of that model's contribution came from raw item emotion columns. The final LightGBM + emotion uses
reader-relative emotion features and gains +0.0051 on the test day.

**Code.** `scripts/steps/05_01_m5_controls.py` (`with_permuted`: the item-swap control); `src/behaviour.personal_match` (reader-relative match).

**Minimum version.** Count distinct values of each new item feature.
Swap item vectors between items and retrain: if the gain stays, it is identity.
Use features that compare item and user.

## 5. Run shuffled-label and shuffled-signal controls

**What.** Rerun the evaluation with clicks shuffled inside each list, and with the new signal shuffled across items.

**Why it matters.** Shuffled clicks must give chance (AUC 0.5); anything else is a leak or a bug. A model with shuffled signal must lose
its gain; if it keeps it, the gain does not come from what the signal means.

**How.** (1) Shuffle labels within each impression and score the saved predictions. (2) Train the model again with item signals permuted
across items. (3) For descriptive analyses, compare with shuffled clicks, not with an assumed 50%.

**Our evidence.** With clicks shuffled, the four final standard-setting rankers score 0.5008-0.5020 on the test day. With article emotions
shuffled, Neural + emotion falls to the plain neural level on validation (0.6407 vs 0.6407; real emotion 0.6468). In the congruence
analysis, the clicked article is the more similar one in 63.2% of validation lists, against 50.8% with shuffled clicks.

**Code.** `src/subgroups.shuffled_labels`; `src/click_signal.permute_within_groups`; `scripts/steps/09_01_nrms_v8.py` (`control_perm`).

**Minimum version.** Shuffle clicks within each list: AUC must be about 0.50.
Shuffle the signal across items: the gain must vanish.
Use the shuffled result as the baseline for percentages.

## 6. Pre-declare, freeze, then test once

**What.** Write the selection rule before computing, freeze the chosen settings, commit, and only then score the test day, once.

**Why it matters.** Every look at the test day is a chance to adapt to it.

**How.** (1) Write the rule and the candidates in the decision log and commit. (2) Choose on validation. (3) Save the settings with a hash
and record the hash in the log. (4) Run the test day once; a second run must need a written reason.

**Our evidence.** Neural + emotion was frozen in commit `3d4a480` (12:54, 18 Nov); its one test-day run is logged at 12:56 under that
commit and the result was committed in `d64b412`. The Combined blend with it was frozen in `755cd42` (14:50:17, 22 Nov) and the test day was
read 5 seconds later (`B1d_test_read.json`). The run log has one test-day row for each of 22 models. Honest note: the test day was looked
at again in weeks 7-10 (still one run per model), so later numbers are a further look, not a clean first look.

**Code.** `src/utils/run_registry.py` (`save_frozen`, `frozen_marker`, `check_final_dev`, `append_run`).

**Minimum version.** Write the rule before you look.
Freeze and commit the settings.
Score the test set once and report every run you made.

## 7. Use the right statistics

**What.** Paired tests per impression, confidence intervals clustered by user, multiple-testing correction, and effect sizes.

**Why it matters.** Impressions of the same user are not independent, many metrics and pairs are tested at once, and a tiny difference can
be "significant" on a million rows.

**How.** (1) Compute the metric per impression for both twins on the same lists. (2) Test the paired difference with user-clustered
standard errors. (3) Correct with Holm over all metrics x pairs of a family. (4) Report dz next to p. (5) Check the test on shuffled labels.

**Our evidence.** Gains use a user-clustered paired t-test with Holm over 4 pairs x 8 metrics; 29 of 32 are significant, effect sizes in
AUC are dz 0.024-0.051 (small). Wilcoxon was dropped as the primary test: with labels shuffled within impressions it flagged 93 of 101
features as significant, the t-test 0 of 101 (D09).

**Code.** `src/evaluation/stats.py` (`clustered_paired_test`, `paired_test`, `holm`); `src/click_signal.signal_test`.

**Minimum version.** Compare per list, paired.
Cluster by user and correct for the number of tests.
Report the effect size, not only p.

## 8. Report every variant, including failures

**What.** Keep a table of every model version with its validation and test-day scores, and label exploratory analyses.

**Why it matters.** Showing only the winner hides how many tries it took; readers need the failures to judge the result.

**How.** (1) Log every run with its settings hash. (2) Publish one table of all versions. (3) Label subgroup and post-hoc results as
exploratory and correct them within their own family.

**Our evidence.** `all_versions_full.csv` lists 42 versions and controls, including the failures: M5b (lost on the test day), the neural
variants M7a-c and M7e (validation 0.6431-0.6437, below the final 0.6468) and M7f (0.6084, below the plain neural 0.6407). The segment
breakdown is labelled "exploratory; Holm within each pair x breakdown".

**Code.** `src/run_registry.append_run` (`results/tables/runs_log.csv`); `scripts/steps/08_03_final_metrics.py` (`all_versions_full.csv`).

**Minimum version.** Log every run.
Publish all versions, not only the best.
Mark anything chosen after looking as exploratory.

## Before you trust a gain

- [ ] The baseline is a twin: same features, tuning budget and seeds, without the signal.
- [ ] The pair was chosen on validation by a rule written before.
- [ ] The gain has the same sign on several later time folds and is above seed noise.
- [ ] Behavioural features use previous days only, or the result is shown in both settings.
- [ ] No new item feature works as an item ID (distinct values checked, item-swap control run).
- [ ] Shuffled clicks give AUC about 0.50; a shuffled signal loses the gain.
- [ ] Settings were frozen and committed before the one test-day run.
- [ ] Tests are paired, clustered by user, Holm-corrected, with effect sizes.
- [ ] Every variant, including failures, is in one table; exploratory results are labelled.

## Red flags

- A big jump right after adding a time-based or click-based feature (check for same-day information).
- Validation much better than the test day (check item overlap and item-ID features).
- A gain that survives shuffled labels or a shuffled signal.
- Many variants tried on one validation day, and the best one reported.
- A gain smaller than the seed-to-seed spread of the model.
- A non-parametric test that flags almost everything on shuffled data.

## Where each number comes from

| Number | Source |
|---|---|
| Gains +0.0040, +0.0051, +0.0053, +0.0023; real-time +0.0007, Holm p 0.069; 29 of 32 significant; dz 0.024-0.051 | `results/tables/final_emotion_gains_all_metrics.csv` |
| Week-4 LightGBM 0.6745 valid / 0.6739 test; final twin 0.6762 / 0.6645; M5b 0.6838 / 0.6647; M7a-c, M7e 0.6431-0.6437; M7f 0.6084; M6 0.6407; M7d 0.6468; 42 versions | `results/tables/all_versions_full.csv` |
| Week-4 LightGBM + emotion -0.0030 test | `results/tables/m4m5_comparison.csv` (M4_lightgbm vs M5_lightgbm_emotion, auc) |
| +0.0142 on validation | `docs/decisions.md` D69 |
| Seen +0.0145, unseen +0.0013 (validation) | `results/tables/m5_fresh_items.csv` |
| 6,099 distinct values on 6,144 items | `docs/decisions.md` D69 |
| 70.8% / 19.4% of candidate rows seen in training | `archive/tables/audit_v6_overlap.csv` |
| 18.4% of contribution from raw item emotion columns | `archive/tables/audit_v6_m5_importance_split.csv` (`contrib_share` 0.1836) |
| 4 vs 44 settings tried | `docs/history/plans/audit_v6.md` section e (validation runs logged 20 vs 180: `archive/tables/audit_v6_tuning_parity.csv`) |
| Fold gains +0.0129, +0.0052, +0.0049, +0.0050 and +0.0036, +0.0011, -0.0006, +0.0007 | `results/tables/v7_fold_evidence.csv` |
| Twin seed noise SD 0.0021 | `results/tables/v7_fold_means.csv` (M4v6_R1 `seed_sd`) |
| LightGBM 0.711 / 0.665 | `results/tables/final_metrics_all_models.csv` (M4v6, M4v6_R1) |
| Click rate alone 0.647 / 0.557 | `results/tables/v7_single_feature_auc.csv` (`ctr_24h`) |
| Shuffled clicks 0.5008-0.5020 | `results/tables/v7_dev_shuffled_controls.csv` |
| Shuffled emotion 0.6407 vs plain 0.6407 | `results/tables/all_versions_full.csv` (M7d_ctrl_permuted, M6_nrms valid) |
| Congruence 63.2% vs 50.8% shuffled | `results/tables/congruence_vs_contrast_within_impression.csv` |
| Freeze and test-day commits, 22 test-day rows | `git log`; `results/frozen/B1d_test_read.json`; `results/tables/runs_log.csv` |
| Wilcoxon 93 of 101, t-test 0 of 101 | `results/tables/emotion_signal_fit.csv` (`null_p_wilcoxon_holm`, `null_p_holm`) |
| "exploratory; Holm within each pair x breakdown" | `results/tables/segments_all_pairs_valid.csv` (`note`) |
