# Final audit report (read-only)

Date: 2026-11-29. Branch `main` at `5b692e5` (5 commits ahead of `origin/main` at `f2ee0a3`, nothing pushed).
This audit changed nothing: it read files, ran the test suite, `show_results.py` and read-only checks, and wrote only this file.
Working tree at the time of the audit (left as found): `results/figures/week9/00_week9_overview.png` deleted (not committed) and an
untracked folder `results/figures/key_results/` (4 PNG copies made by you).

**How to read it:** each section ends with actions. Every action has WHY and a time estimate, and section 8 collects them in priority
order. "Test day" = dev = 15 Nov. No action in this report needs a new test-day run.

---

## 1. Completeness against CA2

The CA2 proposal document itself is **not in the repository** (only referenced in `docs/decisions.md` D61 "CA2 H1"), so this table uses
the commitments listed in your brief.

| CA2 commitment | Status | Evidence | What is missing |
|---|---|---|---|
| 8 models M0-M7 in twin pairs | **Done** (with documented changes) | `docs/final_results_table.md`, `results/tables/final_metrics_all_models.csv`, D109 | M3 became M3b+ (late fusion), M4/M5 became M4v6_R1/M5v6_R1, M7 became M7d; blends B0/B1 added. Needs one "changes from CA2" page (below) |
| AUC primary + MRR, nDCG@5/10, P/R/HR@K | **Done** | `final_metrics_all_models.csv` (8 metrics), figures `3_results/01`-`09` | - |
| Paired tests, Holm, effect sizes | **Done** | `final_emotion_gains_all_metrics.csv` (user-clustered CI, paired t-test, Holm over 32, dz); `src/stats.py` | - |
| Two settings (standard / real-time) | **Done** | `3_results/10_two_settings.png`, D90-D97 | - |
| Segmented analysis | **Partly** | `results/tables/v7_subgroups.csv` (consistency, persona, clicked category, history length, time slot) | Only for the **LightGBM pair** (M4v6_R1 vs M5v6_R1). Not for Meaning (M3b+) or Neural (M7d) |
| Gain by article dominant emotion | **Partly** | `results/tables/m3_where_it_helps_dev.csv` (breakdown by clicked article's emotion: anger, fear, joy, ...) | Only for the **old M3 vs M2** (week 5). Not for any final pair |
| Cold-start analysis | **Partly** | `v7_subgroups.csv` group `no_history` (+0.011 for users with no history); `final_results_table.md` "Item cold start untestable" | User cold start only for the LightGBM pair; item cold start stated as not testable (correct, documented) |
| Error analysis for the FINAL models | **Partly** | `docs/error_analysis_final.md`, `results/tables/v7_error_analysis.csv` | Only **M5v6_R1 vs M4v6_R1**. None for M3b+ vs M2, M7d vs M6, Combined |
| Explanation examples | **Partly** | `error_analysis_final.md` (10 helped / 10 hurt headlines), `m3_where_it_helps_examples_dev.csv` | No examples for M7d (the new final neural model) |
| NRMS reproduction note (below 0.66 target) | **Partly** | D80 (GloVe unavailable, mpnet embeddings), `docs/experiments_plan_v6.md` gate "valid AUC near 0.63-0.66" | No single note: M6 valid 0.6407 passes the declared gate, but test day 0.6082 is well below published NRMS numbers. Needs a short note with the reasons (embeddings, MIND-small, fit-only training, 3 seeds) |
| Changes-from-CA2 document | **Not done** | - | Nothing lists what changed from CA2 and why (decisions are spread over D01-D116) |
| Akter comparison | **Not done** | No mention of "Akter" anywhere in the repo | A short comparison table (their setting/metric vs yours) for the thesis related-work/discussion |
| Congruence measures: cosine | **Done** | `results/tables/congruence_signal_fit.csv` (`cong_pct_cos`, main; dz 0.20 raw, 0.24 personal) | - |
| Congruence measures: KL | **Done (variant)** | `cong_six_negkl` (variant), `cong_pct_negkl` (exploratory, not pre-declared) | - |
| Congruence measures: dominant-emotion match | **Not evaluated as a congruence measure** | Dominant labels exist (`src/emotion.py`, `src/where_it_helps.dominant_emotion`) and are used in week-10 diversity ("narrowing") | Not tested as a click signal; either run it on fit/valid (cheap) or state it was dropped and why |
| Congruence measures: per-class affinity | **Not evaluated** | Nothing in `src/` or tables | State it was dropped (soft cosine on 8 classes covers it), or a small fit/valid analysis |
| Valence distance (extra) | Done | `cong_valence_absdist` | - |
| Congruence vs contrast + mood repair (extra) | Done, robust | `congruence_vs_contrast_*.csv`, D113, D116 | - |
| Diversity / coverage (extra) | Done | `diversity_final_*.csv`, D114-D115 | - |
| Ethics | **Partly** | `docs/reports/week10_findings.md` (what not to claim), `final_results_table.md` "Claims not allowed", wording rule in `project.md`; papers in the parent folder | No `docs/ethics.md`: emotion inference, mood loops, narrowing result (+0.6% to +3.1%), lexicon licences, no "emotional state" claims |
| External validation of emotion scores | Done | SemEval-2007 (`03_09`, D46-D49) | Abstracts not validated (Q10, stated) |

---

## 2. Correctness checks

| Check | Result | Numbers / evidence |
|---|---|---|
| All tests pass | **PASS** | `python -m pytest -q`: **285 passed**, 2 warnings, 335 s. Working tree unchanged afterwards |
| `final_results_table.md` vs `summary.csv` | **PASS** | All 20 model rows: valid and dev AUC equal to `summary.csv` (4 decimals) |
| `final_metrics_all_models.csv` vs `final_all_metrics.csv` | **PASS** | All 8 metrics, every shared model: max difference **0.0** |
| `final_metrics_all_models.csv` AUC vs `summary.csv` | **PASS** | Differences only from 4-decimal rounding in `summary.csv` (< 5e-5); also asserted by `test_week9_metrics_auc_equals_the_final_results_tables` |
| Figures vs their CSVs | **PASS** | Week-9 figures assert every label equals its value at build time (`08_week9_figures.py`, test `test_week9_figures_write_every_file_with_names_not_codes`); week-10 label tests in `tests/test_week10.py` (one per figure set: Combined, congruence, M7d-profile comparison, diversity) pass; `07_final_figures.py` `check_labels` runs in `test_final_figures_write_every_file` |
| One test-day run per model (`runs_log.csv`) | **PASS** | 22 dev rows, 22 models, **no model with more than one**. Dates: M0, M1 26 Oct; M2, M3 30 Oct; M4, M5, 2 controls 2 Nov; M3b+, M5b 5 Nov; M4v6, M5v6, M6, M7b, M7ctrl, B0, B1 6 Nov; M4v6_R1, M5v6_R1, B0_R1, B1_R1 9 Nov; M7d 18 Nov |
| Test-day reads outside `runs_log.csv` | **NOTE** | Not logged as runs (by design, documented): `B1_R1_same_weight` (D97, rebuilt from saved scores), B1d (D111-D112, marker `results/frozen/B1d_test_read.json`, read 14:50:22 after freeze commit 14:50:17), week-10 diversity test-day check (saved scores, no labels). Several analyses (`06_*`, `07_05`, `08_02`) read saved dev results; `final_results_table.md` states dev was "a further look" |
| Leakage tests | **PASS** | e.g. `test_a_row_cannot_see_its_own_day_or_future_days`, `test_same_day_events_never_change_a_row`, `test_later_events_never_change_a_row`, `test_feature_lists_never_contain_position_or_label`, `test_pipeline_never_runs_a_dev_final`, `test_final_dev_guard`, `test_load_part_context_uses_history_and_refuses_dev`, `test_congruence_uses_no_test_day_and_cuts_come_from_fit` |
| Selection code never reads test-day labels | **PASS** | Every `select` / `tune` / `choose` / `freeze` function in `07_02`, `07_03`, `08_01`, `09_01` checked: none mentions the dev part; `08_04 choose()` uses valid AUC from `summary.csv`; `09_combined_m7d.py` refuses `--test` before the freeze commit |
| Shuffled-label controls near 0.50 | **PASS (with one explained exception)** | Final standard models on dev with shuffled labels: 0.5008-0.5020 (`v7_dev_shuffled_controls.csv`); congruence shuffled AUC 0.4996-0.5006 (both profiles). Exception: v6 tree retrains on shuffled labels 0.516-0.572 (`v6_trees_shuffled_controls.csv`), explained by early stopping on true labels (D83) and fixed in v7 (D92: 0.499-0.507) |
| Fresh-clone reproducibility | **PARTLY CURRENT** | `docs/reproducibility_check.md` (9 Nov): clean clone, 264 tests passed, smoke path identical outputs (M0, M1, data tables). **Not re-checked since**: M7d, week 9-10 scripts, 21 new tests. Not reproducible without GPU/time: GoEmotions scoring (`02_01`, `02_02`, `02_10`), SBERT encoding (`04_04`), NRMS training (`07_03`, `09_01`), multi-hour tree tuning (`07_02`, `08_01`, about 4 CPU hours) |
| Robustness: congruence with the M7d profile | **PASS** | D116: validation more-similar share 62.0% (equal-weight 63.2%), AUC 0.569 (0.574), decile ratio 2.33x (2.41x), shuffled 50.7%; verdict congruence for both |

### Inconsistencies found

| # | Where | Problem | Severity |
|---|---|---|---|
| I1 | `README.md`, `docs/START_HERE.md`, `docs/CODE_WALKTHROUGH.md`, `docs/progress.md` ("Resume here") | Entry docs are stale: START_HERE and CODE_WALKTHROUGH say "**M6 and M7 are not built**"; CODE_WALKTHROUGH's result summary is the week-5 one (M5 - M4 = -0.0030); README has no week 9/10, M7d or `09_*`-`11_*` scripts; progress says "Week 8 is the final fair comparison" | **High** (first thing an examiner reads) |
| I2 | `docs/final_results_table.md` "Claims allowed" | "Emotion ... does not help NRMS (M7)" contradicts M7d (+0.0053, Holm p 6.5e-41, row in the same file) | **High** |
| I3 | `final_results_table.md` M7d row | Holm-p column shows 2e-42 (the raw p); the Holm p is 6.5e-41 (`final_emotion_gains_all_metrics.csv`, D108) | Low |
| I4 | `src/plot_style.py` DISPLAY vs `scripts/08_04_week9_metrics.py` DISPLAY | Two name maps: "Meaning + emotion" = **M3b_plus** in week-9 tables/figures, but = the older **M3** in `plot_style.py` (M3b_plus = "Meaning + emotion, tuned profile"), and `4_analysis/list_quality.png` labels M3 "Meaning + emotion" | **Medium** |
| I5 | `results/figures/README.md` line 16, `week9/README.md` line 10, START_HERE | Point to `00_week9_overview.png`, which is deleted in the working tree (root copy deleted and pushed in `f2ee0a3`; week9 copy deleted, not committed) | Medium |
| I6 | `docs/reproducibility_check.md`, `decisions.md` | Cite `docs/reports/tidy_report.md` as rebuild proof, but the file does not exist | Medium |
| I7 | `docs/figures_guide.md` | Describes the week-5 story charts only; nothing about the final set | Medium |
| I8 | "Combined + emotion" | Three versions with different test-day AUC: B1_R1 own weight 0.6689 (`final_results_table.md`), B1_R1 at B0's weight 0.6651 (main figures), B1d 0.6662 (week 10). Each is labelled, but the thesis must name one as primary (the 0.6651 one) | Low (labelled) |
| I9 | `scripts/show_results.py` output | Prints every run (80+ rows); names over 20 characters run into the next column (`M7d_nrms_emotion_fusionvalid`) | Low (matters for the demo) |
| I10 | `docs/CODE_WALKTHROUGH.md` folder map | Says config has `emotion_spec_v1` to `v4`; `v5` exists | Low |
| I11 | Old reports (`docs/reports/base_v*`, `week5_*`, `m2m3`, `m4m5`), `progress.md` | 25 references to files that were renamed or removed in the clean-ups (historical; correct at the time) | Low (add a one-line "historical" banner) |

---

## 3. Final results snapshot

Standard setting (previous days only), test day 15 Nov. Source: `results/tables/final_metrics_all_models.csv`.

| Model (code) | AUC | MRR | nDCG@5 | nDCG@10 | P@5 | R@10 | HR@5 | HR@10 |
|---|---|---|---|---|---|---|---|---|
| Popularity (M0_popularity) | 0.5890 | 0.2749 | 0.2900 | 0.3506 | 0.1028 | 0.5832 | 0.4762 | 0.6599 |
| Keyword match (M1_tfidf) | 0.5744 | 0.2759 | 0.2933 | 0.3554 | 0.1048 | 0.5949 | 0.4849 | 0.6710 |
| Meaning match (M2_sbert) | 0.6253 | 0.2979 | 0.3246 | 0.3850 | 0.1165 | 0.6350 | 0.5342 | 0.7116 |
| Meaning + emotion (M3b_plus) | 0.6293 | 0.2991 | 0.3258 | 0.3865 | 0.1168 | 0.6369 | 0.5356 | 0.7134 |
| LightGBM ranker (M4v6_R1) | 0.6645 | 0.3224 | 0.3547 | 0.4164 | 0.1275 | 0.6709 | 0.5747 | 0.7502 |
| LightGBM + emotion (M5v6_R1) | **0.6696** | **0.3248** | **0.3584** | **0.4198** | **0.1290** | 0.6757 | **0.5811** | 0.7545 |
| Neural ranker (M6_nrms) | 0.6082 | 0.2784 | 0.3001 | 0.3658 | 0.1100 | 0.6257 | 0.5087 | 0.7030 |
| Neural + emotion (M7d_nrms_emotion_fusion) | 0.6136 | 0.2803 | 0.3024 | 0.3687 | 0.1108 | 0.6299 | 0.5120 | 0.7072 |
| Combined ranker (B0_R1) | 0.6628 | 0.3208 | 0.3528 | 0.4159 | 0.1274 | 0.6742 | 0.5752 | 0.7540 |
| Combined + emotion (B1_R1 at B0's weight) | 0.6651 | 0.3218 | 0.3548 | 0.4177 | 0.1283 | **0.6772** | 0.5798 | **0.7571** |

Emotion gain vs twin (AUC and nDCG@10; all 8 metrics in `results/tables/final_emotion_gains_all_metrics.csv`; CI clustered by user;
Holm over 4 pairs x 8 metrics):

| Pair | Metric | Twin | Emotion | Gain | 95% CI | Holm p | dz |
|---|---|---|---|---|---|---|---|
| Meaning | AUC | 0.6253 | 0.6293 | +0.0040 | +0.0034 to +0.0046 | 1.3e-35 | 0.047 |
| Meaning | nDCG@10 | 0.3850 | 0.3865 | +0.0015 | +0.0008 to +0.0023 | 6.8e-04 | 0.015 |
| LightGBM | AUC | 0.6645 | 0.6696 | +0.0051 | +0.0043 to +0.0058 | 7.9e-38 | 0.049 |
| LightGBM | nDCG@10 | 0.4164 | 0.4198 | +0.0035 | +0.0027 to +0.0042 | 4.2e-18 | 0.034 |
| Neural | AUC | 0.6082 | 0.6136 | +0.0053 | +0.0046 to +0.0061 | 6.5e-41 | 0.051 |
| Neural | nDCG@10 | 0.3658 | 0.3687 | +0.0029 | +0.0020 to +0.0038 | 1.1e-08 | 0.023 |
| Combined | AUC | 0.6628 | 0.6651 | +0.0023 | +0.0016 to +0.0030 | 3.2e-09 | 0.024 |
| Combined | nDCG@10 | 0.4159 | 0.4177 | +0.0018 | +0.0011 to +0.0025 | 5.9e-06 | 0.019 |

29 of 32 standard gains are significant and positive, none is a significant loss; not significant: Meaning P@5, HR@5, HR@10.
Real-time LightGBM: AUC +0.0007 (Holm p 0.069); its significant values are small losses on the top-of-list metrics.

### Key findings (one sentence each)

1. Adding emotion raises test-day AUC for every approach by +0.0023 to +0.0053, small effects (dz 0.02-0.05) that are significant after
   Holm (`final_emotion_gains_all_metrics.csv`).
2. The gain holds on 29 of 32 approach x metric checks and is never a significant loss (`final_emotion_gains_all_metrics.csv`).
3. The best standard model is LightGBM + emotion (AUC 0.6696), and the learned rankers beat the content and neural models on every
   metric (`final_metrics_all_models.csv`).
4. With same-day clicks (real-time setting) emotion adds nothing significant (+0.0007 AUC), because same-day click-through already
   carries the signal (`final_emotion_gains_all_metrics.csv`, `final_results_table.md`).
5. Readers click emotionally congruent news: click rate rises 2.41x from the least to the most similar decile on validation, and the
   pattern survives topic, popularity and shuffled-click controls and a second profile definition (`congruence_vs_contrast_summary.csv`,
   D113, D116).
6. Emotion matching narrows lists only slightly (own-emotion share +0.6% to +3.1%, emotion variety within 1%) and never reduces catalogue
   coverage (`diversity_final_valid.csv`, D115).
7. Secondary: Combined + emotion built with the final neural + emotion model gains +0.0034 AUC over the Combined ranker
   (`combined_m7d_test.csv`, D112).

### Flags (things that look wrong or need careful wording)

- **The final LightGBM twin is below the old week-6 LightGBM on the test day** (M4v6_R1 0.6645 vs M4_lightgbm 0.6739), and so is
  LightGBM + emotion (0.6696). It was chosen correctly on validation (0.6762 vs 0.6745, D109), and `final_results_table.md` states it,
  but an examiner will ask. The thesis must say: "emotion beats its fairly tuned twin", not "emotion gives the best recommender".
- **The test day has been looked at many times** (weeks 7-10 analyses read saved dev results). Every model had one run, but the
  "one look" ideal is not met; this is already stated as a limitation and the fold evidence (`fold_evidence.png`) is the strongest support.
- **"Combined + emotion" in the main tables uses the earlier neural + emotion model (M7b)**: correct by the pre-declaration (D97), but say
  it explicitly in the thesis.
- **M7d's emotion-permuted control was run on validation only** (`M7d_ctrl_permuted__valid`: 0.6407 = M6 level); there is no test-day
  control for M7d (no new test-day run is recommended).
- Nothing found that is wrong in the numbers themselves.

---

## 4. Clean-up plan (proposal only, nothing was done)

### Inventory

| Folder | Files | Size | In git | Notes |
|---|---|---|---|---|
| `data/` | 1,468 | 33 GB | no (ignored) | `processed/` 31 GB, `snapshots/` 1.5 GB, `raw/` 200 MB, `external/` 107 MB |
| `results/scores/` | 64 | 1.1 GB | no (ignored) | saved predictions: needed to recompute every metric |
| `results/per_impression/` | 62 | 43 MB | no (ignored) | per-impression metrics |
| `results/tables/` | 159 | 1.3 MB | yes | all referenced by code or docs |
| `results/figures/` | 98 | 18 MB | 95 | + untracked `key_results/` (4 PNGs) |
| `results/archive/` | 20 | 1.3 MB | yes | second archive location |
| `results/frozen/`, `results/reports/` | 22 | 90 KB | yes | |
| `archive/` | 201 | 23 MB | yes | no README |
| `src/` 43 modules, `scripts/` 87 files, `tests/` 37 test files, `docs/` 27 files, `config/` 5 | | 4 MB | yes | |
| `.git` | | 34 MB (pack 24 MB) | | largest blob 0.87 MB (`week9/00_week9_overview.png`); no large files in history |
| Outside the repo (parent folder) | | | | backups `*.bundle`, `beyond-keywords-clone/`, `beyond-keywords-public-clean/`, `beyond-keywords-emotion-aware-ranking/`, `clone_pip_cache/`, logs |

Largest tracked files are PNGs of 0.4-0.55 MB. Unreferenced files: none that matter. Every table, script and `src` module is named in
code, a test or a doc (the four `congruence_vs_contrast_m7d_profile_*` tables are written through a prefix; the `06_*` scripts are cited
as a range).

### Duplicates and superseded material

| Item | Proposal | Why |
|---|---|---|
| `archive/figures/archive_v5/` (35 files byte-identical to `archive/figures/v5_behaviour/`, `results/`, `presentation/`) | **DELETE** the duplicate folder (after checking no doc points into it) | Pure copies; saves about 6 MB and confusion |
| `results/figures/week9/` (11 copies of `3_results/` + `1_method/12`) | **KEEP** or **MOVE to archive/** after the meeting | Copies on purpose for the meeting; the originals live in `3_results/` |
| `results/figures/week10/` vs `4_analysis/` (12 identical files) | **KEEP** `4_analysis/` as the home; **ASK ME** whether to keep `week10/` | Same files in two places |
| `results/figures/key_results/` (untracked) | **ASK ME** | Your presentation copies; either commit as `presentation/` or delete |
| `results/archive/` (20 files) | **MOVE** into `archive/results_archive/` | One archive location is easier to explain |
| `scripts/05_presentation_charts.py`, `06_present_charts.py`, `05_05_results_charts.py`, `03_08_story_charts.py`, `07_06_final_report.py`, `07_00_audit.py` | **KEEP** (or move with their tests) | They rebuild archived charts; two are pipeline steps (`03_08`, `05_05`) and three are imported by tests (`test_present_charts.py`, `test_story_charts.py`); moving them breaks tests |
| Superseded chart functions inside `07_final_figures.py` (`all_models_auc`, `all_models_ndcg10`, `all_metrics_heatmap`, `emotion_gain_all_metrics`, `emotion_gain_auc`, `two_settings`, `overview`) | **KEEP** (documented as rebuild-only) or **MOVE** to an archive module | Dead code for the final set; harmless, documented in the file |
| `docs/cleanup_plan.md`, `docs/cleanup_plan_v2.md`, `docs/audit_v6.md`, `docs/experiments_plan_v5`-`v8.md` | **MOVE** to `docs/history/` (plans to `docs/plans/`) | Plans prove pre-declaration (keep them); clean-up plans are history |
| Old reports `docs/reports/base_v*`, `week5_*`, `m2m3`, `m4m5`, `week7`, `week8` | **KEEP**, add a "historical, names may have changed" banner | They record what was done each week |
| `docs/progress.md` | **KEEP**, update the last section | Development log |
| `data/snapshots/` (1.5 GB, ignored) | **ASK ME** | Proof snapshots for `snapshot_results.py --check`; delete only if you no longer need the proofs |
| `data/processed/ltr_v6_eval_*`, `ltr_runs/` (ignored) | **KEEP** | Recreating them takes hours |
| `__pycache__/`, `.pytest_cache/` | **DELETE** any time | Generated |
| Branches `base-v2` ... `week8-improve`, `week10-final-checks` | **DELETE locally** (all are merged into `main`) after pushing `main` | Merged; history stays in `main` |
| Parent-folder backups (`*.bundle`, clones, `clone_pip_cache/`) | **ASK ME** | Outside the repo; keep the bundles until the thesis is submitted |

### Things that should not be pushed or need a decision

| Item | Status | Proposal |
|---|---|---|
| `data/`, `results/scores/`, `results/per_impression/`, `.venv` | ignored, not in history | OK |
| NRC lexicons, MIND raw | under ignored `data/` | OK (licences) |
| Secrets / tokens / personal absolute paths in tracked files | **none found** (`git grep` for keys, tokens, `C:/Users`, `AppData`) | OK |
| `project.md` ("project notes for Claude") | tracked | **ASK ME**: it reads as AI-assistant instructions. Rename to `docs/project_notes.md` and reword, or remove from the public repo |
| `.backup/settings.json` (AI tool settings) | tracked | **ASK ME**: not project content; remove from the repo |
| Your e-mail address in `docs/decisions.md` (D73) | tracked | **ASK ME**: fine for a private repo; consider removing before making it public |
| `requirements.txt`: `vaderSentiment` | only used by archived annotation code | Move to an "optional" comment |

---

## 5. Proposed final structure

Principle: **move documents and archives, not code.** The code is tightly linked: 524 `src` import lines in 113 files, 10 scripts
imported by other scripts with `importlib`, 250 script paths in docs, and pipeline step ids equal to script names. Splitting `src/` into
sub-packages or renumbering scripts would touch hundreds of lines for little gain and risk breaking tests and the decision log's
references. Use README maps instead.

```
README.md                      overview, research question, key results table (from final_metrics_all_models.csv), how to reproduce, folder map
docs/
  START_HERE.md                (updated) reading order for an examiner
  CODE_WALKTHROUGH.md          (updated) the 6 files to read, run order incl. 08_*-11_*
  method.md                    (= methodology_notes.md, updated)
  decisions.md                 unchanged (D01-D116)
  changes_from_ca2.md          NEW: what changed from CA2 and why, with decision ids
  final_results_table.md       (updated claims section)
  limitations.md               NEW: collected from final_results_table, week10_findings, open_questions
  ethics.md                    NEW
  glossary.md                  NEW (metric glossary exists in results/figures/week9/README.md; reuse it)
  figures_guide.md             (rewritten for the final set, or replaced by results/figures/README.md)
  reproducibility_check.md     (re-run on the final commit)
  reports/                     weekly reports (historical banner) + week10_findings.md + final_audit_report.md
  plans/                       experiments_plan_v5-v8.md (pre-declarations)
  history/                     cleanup_plan*.md, audit_v6.md, progress.md, open_questions.md
src/                           unchanged; add src/README.md grouping modules: data, emotion, features, models, evaluation, stats, plotting
scripts/                       unchanged names; add scripts/README.md (one line per script, in run order, marking pipeline / by hand / test-day)
tests/                         unchanged
config/                        unchanged
results/
  tables/                      unchanged (every table is read by code or docs)
  figures/1_method 2_data 3_results 4_analysis EDA   (final set)
  frozen/  reports/
archive/
  README.md                    NEW: what each folder is and which script rebuilds it
  figures/  tables/  results_archive/ (from results/archive)  presentation/ (week9/, week10/ copies after the meeting)
notebooks/demo.ipynb           optional (or scripts/demo.py, see section 7)
```

### Mapping and risk

| Current | New | Links to update | Risk |
|---|---|---|---|
| `docs/experiments_plan_v5-v8.md` | `docs/plans/` | README (1), START_HERE, decisions.md (several "docs/experiments_plan_v7.md"), final_results_table.md, scripts' docstrings | Medium: decisions.md is a log; better leave the old paths in it and add a note "plans moved to docs/plans/" |
| `docs/cleanup_plan*.md`, `audit_v6.md`, `progress.md`, `open_questions.md` | `docs/history/` | README, START_HERE, CODE_WALKTHROUGH, decisions.md (D-entries cite cleanup_plan_v2) | Low-medium (same note approach) |
| `docs/methodology_notes.md` | `docs/method.md` (optional rename) | START_HERE, CODE_WALKTHROUGH, project.md | Low; renaming is optional |
| `results/archive/` | `archive/results_archive/` | `project.md`, START_HERE, any script writing there (`grep results/archive`) | **Medium**: check `src/config.py` for an archive constant before moving |
| `archive/figures/archive_v5/` | delete (duplicate) | grep for `archive_v5` | Low |
| `results/figures/week9/`, `week10/` | `archive/presentation/` | `scripts/08_week9_figures.py` writes `week9/` (readme function), `09_combined_m7d.py`, `10_*`, `11_*` write `week10/`; tests `test_week9_*`, `test_week10.py` read them | **High**: needs code and test changes; recommended only after the thesis figures are final, or leave as is |
| `project.md`, `.backup/` | remove or `docs/project_notes.md` | none in code | Low |
| `src/*.py` into sub-packages | **not recommended** | 524 import lines, tests, pickled/hashed provenance | High |
| Script renumbering | **not recommended** | pipeline step ids, 250 doc mentions, decisions log | High |

Rename suggestions (docs only): `docs/figures_guide.md` -> `docs/figures_guide_week5.md` (or rewrite); `project.md` -> `docs/project_notes.md`;
`results/tables/v7_*` and `v6_*` prefixes are cryptic but referenced everywhere: explain them in a `results/tables/README.md` instead
of renaming.

---

## 6. Code quality for the examiner

Overall good: every script and `src` module has a docstring (except `src/__init__.py`), only 18 of 739 public `src` functions lack a
docstring, no hard-coded absolute paths (all paths come from `src/config.py`), exact versions in `requirements-lock.txt`, Python 3.11.9.

| Issue | Where | Matters because | Proposal | Time |
|---|---|---|---|---|
| Very long functions | `scripts/run_pipeline.py:build_steps` (182 lines), `03_06_true_recency.main` (140), `07_06_final_report.main` (128), `03_01_click_signal.main` (119), `10_congruence_contrast.figures` (114), `11_diversity_final.figures` (101) | Hard to walk through live | Do not refactor now (risk); in the walkthrough show `src/` functions instead | - |
| Very long figure scripts | `07_final_figures.py` 1,087 lines (incl. 7 superseded chart functions), `06_present_charts.py` 703 | Looks heavy | Mention they are presentation code; optional: move superseded functions to an archive module (needs a test update) | 1 h |
| Two display-name maps | `src/plot_style.DISPLAY` vs `scripts/08_04_week9_metrics.DISPLAY` (I4) | Same name for two models | Make `08_04` import one map from `plot_style`, with "Meaning + emotion" = M3b_plus and M3 = "Meaning + emotion (earlier version)"; rebuild only `list_quality` | 1 h |
| Cryptic model codes | `M4v6_R1`, `M5v6_R1_F3`, `B1_R1_same_weight`, `M7d_nrms_emotion_fusion` | Examiner must decode | A names table already exists (`results/figures/week9/README.md` "Names used"); copy it into README and the thesis appendix | 20 min |
| `requirements.txt` lower bounds (`>=`) | `requirements.txt` | Newer versions could change numbers | Already covered by `requirements-lock.txt`; say "use the lock file" first in README | 5 min |
| Optional dependency | `vaderSentiment` (archived code only), `datasets` (`check_goemotions.py` only) | Unneeded installs | Mark as optional | 5 min |
| Dead code | superseded chart functions in `07_final_figures.py` (documented) | Minor | Leave, or move (above) | - |
| No `scripts/README.md` | `scripts/` (87 files) | The run order is only in README/CODE_WALKTHROUGH and stops at week 8 | Write a one-line-per-script table including `08_*`-`11_*` and which read the test day | 1 h |

---

## 7. Presentation readiness

### Figures that tell the story (in order)

| # | File | Takeaway |
|---|---|---|
| 1 | `results/figures/1_method/pipeline.png` | Articles get emotion scores, readers get an emotional profile from their history, and each ranker is compared with and without the match |
| 2 | `results/figures/1_method/time_split.png` | Train on 9-13 Nov, choose settings on 14 Nov, test once on 15 Nov |
| 3 | `results/figures/2_data/emotion_match_signal.png` | Before any model, clicked articles already match the reader's emotional history better than skipped ones |
| 4 | `results/figures/1_method/model_pairs.png` | Every emotion model has a twin that differs only in the emotion part |
| 5 | `results/figures/3_results/03_auc.png` | Emotion raises AUC for all four approaches; LightGBM + emotion is best (0.670) |
| 6 | `results/figures/3_results/02_emotion_gain_table.png` | 29 of 32 approach x metric gains are significant, none is a loss |
| 7 | `results/figures/3_results/10_two_settings.png` | The gain exists when the model only knows previous days, not once same-day clicks are available |
| 8 | `results/figures/4_analysis/congruence_curve.png` | Readers click emotionally similar articles more often (2.4x top vs bottom decile) |
| 9 | `results/figures/4_analysis/diversity_final.png` | The cost is small: slightly more of the reader's own emotion, variety within 1%, coverage never falls |
| 10 | `results/figures/week10/combined_m7d_comparison.png` (optional) | Secondary: with the final neural part the combined blend gains +0.0034 AUC |

Backups: `3_results/fold_evidence.png` (robustness), `3_results/controls.png` (no leak), `4_analysis/congruence_controls.png`,
`week10/congruence_profile_comparison.png`, `4_analysis/mood_repair.png`, `1_method/12_metrics_explained.png`.

### Five-minute live demo plan

| Step | Command | Expected output | Time measured | Risk |
|---|---|---|---|---|
| 1 Results table | `python scripts/show_results.py` | Data summary, emotion mix, signals, every model's AUC | **2 s** | Output is long (80+ rows) and long names break columns (I9). Better: a demo script printing the 10-row final table from `final_metrics_all_models.csv` |
| 2 Tests | `python -m pytest -q tests/test_metrics.py tests/test_same_day.py tests/test_lightgbm_ranker.py` | `38 passed` (metrics on toy cases + leakage tests) | **22 s** | Full suite takes 5.5 min: never run it live |
| 3 One impression end to end | (does not exist yet) | Candidates of one validation impression, the reader's emotion profile, the neural score, the personal match, the fused M7d score and the rank change of the clicked article | target < 10 s | Needs a new script (below). Use a **validation** impression (no test-day data) |
| 4 Emotion of one headline | (does not exist as a one-liner) | The 8 emotion scores of one headline | 10-30 s on CPU (model load) | GoEmotions is cached at `D:/caches/huggingface`, but the cache location is not set in the shell (`HF_HOME` empty): **fragile live**. Fallback: read the saved scores of the same headline from `data/processed/news_emotion_features_v2.parquet` |
| 5 A figure | open `3_results/03_auc.png` | - | instant | - |

**Proposed lightweight demo script** (not written): `scripts/demo.py` with three sub-commands, all reading saved files only, under
10 s each: `table` (final 10 x 8 table with display names), `impression <imp_key>` (uses `src.behaviour_runs.load_context("valid")`,
`window_profiles`, `personal_match`, saved `M6_nrms__valid` scores and the frozen M7d alpha to show the re-ranking), `headline <news_id>`
(saved go_pct scores; with `--live` it runs GoEmotions with `local_files_only=True` and the cache path set). Add one smoke test.
Time: 2-3 h. Rehearse on the presentation laptop with the network off.

### Code walkthrough order (6 files)

1. `src/config.py`: every constant and path, the splits and the frozen choices in one place.
2. `src/evaluate.py` + `src/metrics.py`: one harness scores every model the same way (tie-breaks, AUC/MRR/nDCG/P/R/HR).
3. `src/congruence.py` + `src/behaviour.py` (`window_profiles`, `personal_match`): the emotion profile and the personal match, the core idea.
4. `src/same_day.py` (or `src/ltr_v6.py`): how behavioural features use previous days only (the standard setting), with its leakage tests.
5. `scripts/09_01_nrms_v8.py` (`freeze_m7d`, `final_dev_m7d`): the freeze-then-test-once discipline on the final neural + emotion model.
6. `src/stats.py` (`clustered_paired_test`, `holm`) with `scripts/08_04_week9_metrics.py`: how the gains, CIs and Holm p in the tables are made.

---

## 8. Action plan

No action needs a new test-day run. Times are estimates for you working alone.

### Must (before the examiner or the presentation sees the repo)

| # | Action | Why | Time | Risk | Test-day run |
|---|---|---|---|---|---|
| M1 | Update `README.md` (final models, key table, week 9-10, how to reproduce incl. `09_*`-`11_*`, names table) | First page; currently stops at week 8 (I1) | 2 h | Low | No |
| M2 | Update `docs/START_HERE.md` and `docs/CODE_WALKTHROUGH.md` (remove "M6/M7 not built", new result summary, run order to `11_*`, spec v5) | They contradict the results (I1, I10) | 2 h | Low | No |
| M3 | Fix `final_results_table.md` claims (M7d helps NRMS) and the M7d Holm-p cell | Wrong claim in the main results doc (I2, I3) | 20 min | Low | No |
| M4 | Write `docs/changes_from_ca2.md` (model, metric, setting and analysis changes, each with decision ids) | Examiners compare against the proposal | 2-3 h | Low | No |
| M5 | Resolve the overview figure: restore `week9/00_week9_overview.png` (`git restore`) or delete it from both READMEs | Docs point to a missing file (I5) | 15 min | Low | No |
| M6 | Fix the "Meaning + emotion" name clash (one display map; rebuild `list_quality` only) | Same name for two models in figures (I4) | 1 h | Low-medium (rebuild one chart, run tests) | No |
| M7 | Decide on `project.md`, `.backup/settings.json` and the e-mail in D73 before pushing publicly | AI-tool notes and personal data in a public repo | 30 min | Low | No |
| M8 | Write `docs/limitations.md` + `docs/ethics.md` (collect the existing text; add the diversity and congruence findings) | CA2 commitment; currently scattered | 2 h | Low | No |

### Should

| # | Action | Why | Time | Risk | Test-day run |
|---|---|---|---|---|---|
| S1 | NRMS reproduction note (gate passed on valid 0.6407, test 0.6082; reasons: mpnet embeddings D80, MIND-small, fit-only, 3 seeds) | Examiner question "why is NRMS weak?" | 1 h | Low | No |
| S2 | Akter comparison table (setting, data, metric, their result vs yours) | CA2 commitment | 2 h | Low | No |
| S3 | Segment / dominant-emotion / cold-start breakdown for M7d vs M6 and M3b+ vs M2 on **validation** (reuse `src/subgroups.py`) | CA2 segmented analysis only covers LightGBM | 3 h | Low | No (validation only; a test-day version would be descriptive from saved predictions, decide first) |
| S4 | Error-analysis examples for M7d vs M6 on validation (reuse `07_05`/error-analysis code) | Explanation examples for the final neural model | 2 h | Low | No |
| S5 | Either evaluate dominant-emotion match and per-class affinity as congruence measures on fit/valid, or document why they were dropped | CA2 listed them | 1-2 h (doc only: 20 min) | Low | No |
| S6 | Write `scripts/demo.py` (table, impression, headline) + smoke test; rehearse offline | Live demo is fragile otherwise | 2-3 h | Low | No |
| S7 | Re-run the fresh-clone check on the final commit (tests + smoke path) and update `reproducibility_check.md`; fix the missing `tidy_report.md` reference (I6) | Last check is from 9 Nov (264 tests) | 1.5 h (mostly waiting) | Low | No |
| S8 | Add `scripts/README.md`, `src/README.md` (module groups), `results/tables/README.md` (prefix meanings), `archive/README.md` | Examiner navigation without moving code | 2 h | Low | No |
| S9 | Rewrite or retire `docs/figures_guide.md` (I7) | Describes week-5 charts only | 1 h | Low | No |
| S10 | Push `main` and the tags; then delete merged local branches | Backup; all branches are merged | 10 min | Low | No |

### Nice to have

| # | Action | Why | Time | Risk | Test-day run |
|---|---|---|---|---|---|
| N1 | Delete `archive/figures/archive_v5/` (35 duplicate files) | Clutter | 15 min | Low | No |
| N2 | Move `results/archive/` into `archive/`; plans to `docs/plans/`, old clean-up docs to `docs/history/` (with notes, not edits, in decisions.md) | One archive, cleaner docs folder | 1.5 h | Medium (paths in docs/config) | No |
| N3 | Historical banner on old weekly reports (I11) | Explains old file names | 20 min | Low | No |
| N4 | `show_results.py --final` (10-row table, wider name column) (I9) | Demo and README | 1 h | Low | No |
| N5 | Mark `vaderSentiment` / `datasets` as optional in `requirements.txt` | Lighter install | 10 min | Low | No |
| N6 | Move week9/ and week10/ presentation copies to `archive/presentation/` after the presentation | Single home for final figures | 2 h (code + tests) | High | No |
| N7 | Test-day emotion-permuted control for M7d | Would complete the M7d controls | - | - | **Not recommended** (new test-day run) |
| N8 | Rebuild the main "Combined + emotion" with M7d | Already done as a secondary result (B1d) | - | - | **Not recommended** (would replace a pre-declared result) |

**Total estimated time:** Must about 10-11 h; Should about 17-19 h; Nice to have about 5 h (excluding N6-N8).
