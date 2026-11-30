# Beyond Keywords: Emotion-Aware Ranking

**Research question.** Does the emotional context inferred from a reader's recent reading improve news click ranking beyond matching
content? Each model is built as a twin pair, without and with emotion, on MIND-small (Microsoft News): trained on 9-13 Nov, settings chosen
on 14 Nov (validation), tested once on 15 Nov (test day). MSc Data Analytics Research Practicum, NCI.
Demo platform: [AURA](https://github.com/smit-savaliya-dev/aura-ai-powered-emotion-aware-ad-recommender-platform).

**Reviewing this project? Read [docs/START_HERE.md](docs/START_HERE.md) and [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) first**
(reading order, folder map, run order, where results live).

## Key results (test day, standard setting: previous days only)
Source: `results/tables/final_metrics_all_models.csv` and `final_emotion_gains_all_metrics.csv` (`scripts/steps/08_03_final_metrics.py`, D109).
Emotion gain = emotion model minus its twin on the same test-day lists; 95% CI clustered by user; Holm over 4 pairs x 8 metrics.

| Model | Code | AUC | nDCG@10 | MRR | HR@10 | Emotion gain in AUC (95% CI, Holm p) |
|---|---|---|---|---|---|---|
| Popularity | M0_popularity | 0.5890 | 0.3506 | 0.2749 | 0.6599 |  |
| Keyword match (TF-IDF) | M1_tfidf | 0.5744 | 0.3554 | 0.2759 | 0.6710 |  |
| Meaning match (Sentence-BERT) | M2_sbert | 0.6253 | 0.3850 | 0.2979 | 0.7116 |  |
| Meaning + emotion | M3b_plus | 0.6293 | 0.3865 | 0.2991 | 0.7134 | +0.0040 (+0.0034 to +0.0046, 1e-35) |
| LightGBM ranker | M4v6_R1 | 0.6645 | 0.4164 | 0.3224 | 0.7502 |  |
| LightGBM + emotion | M5v6_R1 | 0.6696 | 0.4198 | 0.3248 | 0.7545 | +0.0051 (+0.0043 to +0.0058, 8e-38) |
| Neural ranker (NRMS) | M6_nrms | 0.6082 | 0.3658 | 0.2784 | 0.7030 |  |
| Neural + emotion | M7d_nrms_emotion_fusion | 0.6136 | 0.3687 | 0.2803 | 0.7072 | +0.0053 (+0.0046 to +0.0061, 6e-41) |
| Combined ranker | B0_R1 | 0.6628 | 0.4159 | 0.3208 | 0.7540 |  |
| Combined + emotion | B1_R1_same_weight | 0.6651 | 0.4177 | 0.3218 | 0.7571 | +0.0023 (+0.0016 to +0.0030, 3e-09) |

- Emotion raises AUC for every pair; of the 32 pair x metric gains tested (8 metrics), 29 are significant and positive and none is a significant loss.
- With same-day clicks (real-time setting, secondary) emotion adds +0.0007 AUC (Holm p 0.069, not significant).
- Readers click emotionally congruent news (2.4x click rate from the least to the most similar decile on validation), and emotion matching
  narrows the top 10 only slightly (`docs/results/week10_findings.md`).
- Effects are small (dz 0.02-0.05). The final LightGBM pair is below the week-6 LightGBM (0.6739) on the test day, so the claim is "emotion
  beats its fairly tuned twin", not "emotion gives the best recommender" (`docs/results/final_results_table.md`, claims allowed / not allowed).

**More:** every model version: [docs/results/final_results_table.md](docs/results/final_results_table.md) and `results/tables/all_versions_full.csv`;
charts: [results/figures/](results/figures/README.md) (final set; older charts in `archive/figures/`); what changed from the proposal:
[docs/method/changes_from_ca2.md](docs/method/changes_from_ca2.md); [limitations](docs/method/limitations.md); [ethics](docs/method/ethics.md); decisions D01-D133:
[docs/decisions.md](docs/decisions.md).

## Use the re-ranker
`src/ranking/emotion_rerank.py` adds an emotion signal to any ranker's candidate list (numpy only; copy the file if you like). It is the exact
recipe of our Meaning + emotion and Neural + emotion models (identical scores on all 30,270 validation impressions,
`results/tables/rerank_equivalence_valid.json`). Guide, settings and when not to use it: [docs/guides/reranker.md](docs/guides/reranker.md).
```python
from src.emotion_rerank import emotion_rerank, PRESETS
r = emotion_rerank(base_scores, candidate_emotions, history_emotions, corpus_mean=catalogue_mean, weight=0.2)   # weight capped at 0.3
r.order, r.rank_change, r.emotion_contribution
```
`python scripts/demo.py rerank-example` shows a 5-article example.

**Evaluating your own recommender?** [docs/guides/evaluation_checklist.md](docs/guides/evaluation_checklist.md) turns our method into eight checks
(twins, time folds, same-day leakage, item-ID features, shuffled controls, freeze-then-test, statistics, reporting every variant), each
with our evidence and a minimum version for small projects.

## Folder map
| Folder | What |
|---|---|
| `src/` | all logic: `data/` (MIND preparation), `emotion/` (detection and labelling), `models/` (recommenders), `ranking/` (matching and fusion), `evaluation/` (metrics and statistics), `utils/` (shared utilities); `config.py` holds every setting |
| `scripts/` | the three entry points `run_pipeline.py`, `show_results.py`, `demo.py`; `steps/`: the numbered scripts in run order (`01` data ... `11` final checks); `tools/`: helpers |
| `tests/` | `unit/` (one file per module, small fakes) and `integration/` (saved results, docs, pipeline wiring); no data, GPU or internet needed |
| `config/` | frozen emotion specifications |
| `docs/` | `START_HERE.md`, `CODE_WALKTHROUGH.md`, `decisions.md`; `results/`, `method/`, `guides/`, `checks/`, `history/` |
| `results/tables/` | every result table (index in its README) |
| `results/figures/` | every final chart, PNG, in six folders: method, data, results, analysis, EDA, supporting evidence (index in its README) |
| `results/figure_data/` | the numbers behind each chart, same folders and names |
| `results/frozen/` | frozen model settings |
| `archive/` | superseded charts and tables, cancelled hand-labelling material, clean-up proof records |
| `data/` | raw and processed data (git-ignored; not redistributed) |

## Model names
| Name in charts | Code | Built by |
|---|---|---|
| Popularity, Keyword match (TF-IDF) | M0_popularity, M1_tfidf | `04_01`, `04_02` |
| Meaning match (Sentence-BERT) / + emotion | M2_sbert / M3b_plus | `04_05` / `06_07` |
| LightGBM ranker / + emotion (standard setting) | M4v6_R1 / M5v6_R1 | `08_01` |
| LightGBM ranker / + emotion (real-time setting) | M4v6 / M5v6 | `07_02` |
| Neural ranker (NRMS) / + emotion | M6_nrms / M7d_nrms_emotion_fusion | `07_03` / `09_01` |
| Combined ranker / + emotion | B0_R1 / B1_R1 at B0_R1's blend weight | `08_02` (blends), `08_04` |
| Earlier versions (shown as "earlier version") | M3_sbert_emotion, M7b_nrms_emotion_gated, M4/M5_lightgbm, M5b | see `docs/results/final_results_table.md` |

## The commands to know
```bash
python scripts/run_pipeline.py --dry-run     # what would run and why; runs nothing
python scripts/run_pipeline.py               # run what is out of date, then print the summary
python scripts/show_results.py               # only the summary, from saved tables
python -m pytest -q                          # all tests: tests/unit (fakes) and tests/integration (saved results); no data, GPU or internet needed
```

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/tools/check_setup.py                 # what is installed and present, what is missing, which run level works
```
Requirements, run levels with measured times and troubleshooting: [docs/guides/configuration_manual_notes.md](docs/guides/configuration_manual_notes.md).

Put MIND-small in `data/raw/train/` and `data/raw/dev/` (`news.tsv`, `behaviors.tsv`), or let step `01_01_download_mind` download it.
NRC lexicons (research-only licence, git-ignored, never commit). Unzip so these files exist:
- `data/external/nrc/NRC-Emotion-Lexicon/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt` ([EmoLex](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm))
- `data/external/nrc/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt` ([NRC VAD](https://saifmohammad.com/WebPages/nrc-vad.html); v1 also works, set `VAD_PATH`)

External validation data: SemEval-2007 Task 14 Affective Text (Strapparava & Mihalcea, 2007), fetched by step `01_05_download_semeval`
into `data/external/semeval2007/` (git-ignored).

## How the pipeline works
Steps run in order and stop at the first failure. A step reruns only if its data inputs, its code (the script and the `src/` modules it
imports), the config constants it uses, its arguments or its outputs changed (content hashes; state in `data/processed/.pipeline/`).
A step id is the script name without `.py`; a stage (`04`) or a step number (`04_06`) also works where a step is expected.
- `--rebuild` reruns every step except GPU scoring. Dev runs are never in the pipeline.
- GPU steps never start on their own while their outputs exist; run them with `--force-step 02_01`, `02_02`, `02_10` or `04_04`.
- `--force-step 03_01` reruns one step; `--from 03_01` reruns it and everything after; `--only 03_01 03_02` limits the run; `--force` reruns all.
- `--adopt` (once, e.g. after restoring results) records existing outputs as current without rerunning them.
- `--skip-tests`, `--skip-official-check`.

## Run order
| Step | Script | Part | Output |
|---|---|---|---|
| 01_01 | `01_01_download_mind.py` | - | `data/raw` (create-only) |
| 01_02 | `01_02_prepare_mind.py` | all | news, behaviors, impressions parquet |
| 01_03 | `01_03_harness_check.py` | valid | fake-model checks of the harness |
| 01_04 | `01_04_eda.py` | fit | EDA figures |
| 01_05 | `01_05_download_semeval.py` | - | SemEval-2007 Task 14 headlines and gold (create-only, needs `curl`) |
| 02_01 | `02_01_label_combined.py` | items | combined-text GoEmotions baseline (GPU, resumable) |
| 02_02 | `02_02_score_fields.py` | items | title, abstract, weighted GoEmotions, go_* (GPU, resumable) |
| 02_03 | `02_03_lexicon_features.py` | items | nrc_*, vad_*, go_vad_* |
| 02_04 | `02_04_merge_features.py` | items | `news_emotion_features.parquet` |
| 02_05 | `02_05_diagnostics.py` | items | distributions, cross-source correlations |
| 02_06 | `02_06_thresholds.py` | items | neutral share per pre-declared v1 threshold |
| 02_07 | `02_07_v2_grid.py` | fit + valid | title weight and threshold grid, selection rule D30 |
| 02_08 | `02_08_v2_features.py` | items | v2 raw scores, labels, features, 60 examples |
| 02_09 | `02_09_label_variants.py` | items | stance-excluded labels v2b, v2c |
| 02_10 | `02_10_semeval_score.py` | SemEval | GoEmotions on 1,250 headlines (small GPU job, resumable) |
| 03_01 | `03_01_click_signal.py` | fit | item emotion vs clicks |
| 03_02 | `03_02_congruence.py` | fit | history-profile congruence with controls |
| 03_03 | `03_03_spec_v1_replication.py` | valid | evidence behind `config/emotion_spec_v1.json` |
| 03_04 | `03_04_spec_v2_replication.py` | fit + valid | evidence behind `config/emotion_spec_v2.json` |
| 03_05 | `03_05_context_windows.py` | fit + valid | short-term vs long-term context, history column |
| 03_06 | `03_06_true_recency.py` | fit + valid | true recency from earlier log clicks, analysis only |
| 03_07 | `03_07_percentile_robustness.py` | fit + valid | train-only percentile check |
| 03_08 | `03_08_story_charts.py` | saved tables | the 8 charts in `archive/figures/basic/` |
| 03_09 | `03_09_semeval_validation.py` | SemEval | trial selects the rule, test reports correlations, kappa, spec verdict |
| 04_01 | `04_01_m0_popularity.py --tune` | valid | M0 grid, frozen settings |
| 04_02 | `04_02_m1_tfidf.py --tune` | valid | M1 grid, frozen settings |
| 04_03 | `04_03_compare_baselines.py --part valid` | valid | paired M1 vs M0 |
| 04_04 | `04_04_m2_encode.py` | items | all-mpnet-base-v2 embeddings, title and title+abstract (GPU, resumable) |
| 04_05 | `04_05_m2_sbert.py --tune` | valid | M2 grid, frozen settings |
| 04_06 | `04_06_m3_fusion.py --tune` | valid | M3 grid (variant, alpha), checks, frozen settings |
| 04_07 | `04_07_compare_m2m3.py --part valid` | valid | paired M2 vs M1 and M3 vs M2, user-level check |
| 04_09 | `04_09_ltr_features.py` | fit + valid | M4 and M5 feature tables, time-safe popularity, checks against M0-M2 |
| 04_10 | `04_10_m4m5_lightgbm.py --tune` | valid | M4, M5, M5-all grids, seeds, shuffled control, frozen settings |
| 05_01 | `05_01_m5_controls.py --tune` | valid | item-identity controls for M5 (D69) |
| 05_02 | `05_02_compare_m4m5.py --part valid` | valid | paired M5 vs M4, M5 vs M3, M4 vs M2, M5-all vs M5, fairness check, controls, fresh-item split |
| 05_03 | `05_03_feature_importance.py` | valid | gain and mean absolute contribution for M5 |
| 05_05 | `05_05_results_charts.py` | saved tables | the 6 charts in `archive/figures/results/` |
| 90 | `show_results.py` | saved tables | terminal summary (last step) |

`04_08_where_it_helps.py` and `05_04_model_ladder.py` are not pipeline steps: they read dev results and are run once by hand (see below).

**Final test (never run by the pipeline, once per model, after its settings are frozen and recorded in `docs/decisions.md`):**
`python scripts/steps/04_01_m0_popularity.py --final-dev`, `python scripts/steps/04_02_m1_tfidf.py --final-dev`, then
`python scripts/steps/04_03_compare_baselines.py --part dev`. For M2 and M3: `04_05_m2_sbert.py --final-dev`, `04_06_m3_fusion.py --final-dev`,
`04_07_compare_m2m3.py --part dev`, then `04_08_where_it_helps.py` (descriptive, reads dev, so never a pipeline step).
For M4 and M5: `04_10_m4m5_lightgbm.py --final-dev --model M4_lightgbm`, the same with `--model M5_lightgbm_emotion`,
`05_01_m5_controls.py --final-dev --model M5_permuted_items`, the same with `--model M5_congruence_only`, `05_02_compare_m4m5.py --part dev`,
`04_08_where_it_helps.py --base M4_lightgbm --model M5_lightgbm_emotion --out m5_where_it_helps --compact`, then `05_04_model_ladder.py`, which reads
the saved dev results for the ladder chart. M5-all never runs on dev (D65).
A second dev run needs `--rerun-dev "<reason>"`.

**Optional** (in `scripts/tools/`): `check_goemotions.py` (in-domain GoEmotions test, needs internet), `check_sbert_encoder.py` (our M2 embeddings vs the
sentence-transformers package), `04_10_m4m5_lightgbm.py --tune --resume` (reuse finished runs after an interruption),
`02_02_score_fields.py --measure / --smoke / --report`, `02_01_label_combined.py --smoke`.

**Proof tools** (in `scripts/tools/`): `snapshot_results.py --take / --check [--tag NAME]` proves a change did not alter results (tables within 1e-9, scores,
boosters and figures byte for byte); `check_logic_unchanged.py --check` proves a presentation-only change left every file's syntax tree
unchanged. Both were used for the tidy-up of `docs/history/plans/cleanup_plan_v2.md` (old script names are translated there).

## Week 7: when does emotion help? (plan v5)
Pre-declared in `docs/history/plans/experiments_plan_v5.md`; findings in `docs/history/reports/week7_behaviour_findings.md`; charts in `archive/figures/v5_behaviour/`.
Scripts `06_01` to `06_11` are run by hand in order; they read saved dev result files, so they are not pipeline steps (D76).
`06_07_e7_m3b_plus.py` and `06_08_e7_m5b.py` have `--tune` (valid) and `--final-dev` (once).

## Weeks 8-10
- **Week 8 (plan v6, `docs/history/plans/experiments_plan_v6.md`)**: rolling-origin folds, LightGBM M4v6 / M5v6, NRMS M6 and M7a-c, blends B0 / B1
  (`07_*` scripts; report `docs/history/reports/week8_improvement_findings.md`).
- **Week 9 (plans v7-v8)**: the two settings (`08_01`, `08_02`), the final neural + emotion model M7d (`09_01`), and the final multi-metric
  evaluation with one pair per approach chosen on validation (`08_03`, `08_04`, `08_04_results_figures`; D107-D110).
- **Week 10**: Combined + emotion with M7d (secondary), congruence vs contrast, diversity with the final models (`09_02_combined_m7d`,
  `10_01_congruence_contrast`, `10_02_diversity_final`; D111-D116; `docs/results/week10_findings.md`).

## Regimes (plan v7)
**R1 STANDARD (primary).** Every behavioural feature (item click-through, exposure, article age, the user's logged clicks) is computed from
days before the scored day only, so a model never sees a click or impression from the day it ranks. This is the usual offline protocol and
the setting in which the thesis claim is made (`src/models/same_day.py`, models `M4v6_R1`, `M5v6_R1`, `B0_R1`, `B1_R1`).

**R2 REAL-TIME (secondary).** Behavioural features may also use earlier clicks and impressions of the same day, as a live system would
(models `M4v6`, `M5v6`, `B0`, `B1` of week 8). It is time-causal, but on the final test it uses earlier labels of the test day itself, so
its scores are not comparable with standard offline MIND results.

## How to reproduce
1. **Environment** (Python 3.11): `python -m venv .venv`, activate it, then `pip install -r requirements-lock.txt` for the exact versions used
   (or `requirements.txt` for compatible newer ones; a clean clone with newer pandas/torch regenerated the checked tables identically,
   see [docs/checks/reproducibility_check.md](docs/checks/reproducibility_check.md)). GPU: install the CUDA build of torch 2.11 (comment in the lock file).
2. **Data** (not redistributed: MIND and the NRC lexicons have their own licences): put MIND-small `news.tsv` and `behaviors.tsv` in
   `data/raw/train/` and `data/raw/dev/` (or let step `01_01` download them), and the NRC files as in Setup.
3. **Tests**: `python -m pytest -q` (no data, GPU or internet needed; on a fresh clone 5 tests that need `data/processed` are skipped);
   `python -m pytest tests/unit` or `tests/integration` runs one kind.
4. **Pipeline (weeks 1-6, valid only)**: `python scripts/run_pipeline.py`. GPU steps (`02_01`, `02_02`, `02_10`, `04_04`) need
   `--force-step` the first time. Quick CPU smoke path: `python scripts/run_pipeline.py --only 01_02 01_03 01_04 04_01 04_02 --skip-tests`.
5. **Week 7** (`06_*` scripts) and **week 8** (`07_02_trees_v6.py --build/--tune/--evaluate/--select`, `07_03_nrms.py --train/--select`,
   `07_04_blends.py`, `07_05_twin_analysis.py`, `07_06_final_report.py`): run in that order; each script's docstring lists its options.
6. **Plan v7 (regimes)**: `python scripts/steps/08_01_regimes.py --build`, then for each of `T1_M4cols M4v6_R1 M5v6_R1_F2 M5v6_R1_F3 M5v6_R1_F6`:
   `--tune NAME` and `--evaluate NAME`; then `--select` and `--controls`; record the printed frozen markers in `docs/decisions.md`;
   `--final-dev M4v6_R1` and `--final-dev M5v6_R1` (once each); then `python scripts/steps/08_02_regime_analysis.py --blends` and `--report`.
   About 4 CPU hours on a 2024 laptop (heavy jobs one at a time; about 12 GB RAM peak).
7. **Plan v8 (final Neural + emotion, M7d)**: `python scripts/steps/09_01_nrms_v8.py --fusion`, `--select`, `--freeze-m7d`, record the marker in
   `docs/decisions.md`, then `--final-dev` (once). Needs the saved M6 checkpoints from `07_03_nrms.py` (GPU, about one hour per seed).
8. **Final tables and figures (week 9)**: `python scripts/steps/08_03_final_metrics.py` (every final model and metric, then the model choice
   on valid, `final_metrics_all_models.csv`, `final_emotion_gains_all_metrics.csv`), `python scripts/steps/08_04_results_figures.py` and
   `python scripts/steps/07_07_final_figures.py`. All read saved predictions only.
9. **Week 10**: `python scripts/steps/09_02_combined_m7d.py` (valid) and `--figure` (the `--test` step was run once after its freeze, D111-D112),
   `python scripts/steps/10_01_congruence_contrast.py` (fit and valid only; `--profile m7d` for the robustness check),
   `python scripts/steps/10_02_diversity_final.py`. Findings: `docs/results/week10_findings.md`.
   Final checks on fit and validation only: `11_01_congruence_measures_ca2.py`, `11_02_segments_all_pairs.py`, `11_03_error_analysis_m7d.py`,
   `11_04_rerank_equivalence.py` (the reusable re-ranker against the saved M3b+ and M7d validation scores).
   **Every chart again, from saved tables only** (seconds to minutes, nothing is retrained or scored): `07_07_final_figures.py`,
   `08_04_results_figures.py`, `09_02_combined_m7d.py --figure`, `10_01_congruence_contrast.py --figures`, `10_01_congruence_contrast.py --profile m7d
   --figures`, `10_02_diversity_final.py --figures`, `11_02_segments_all_pairs.py --figure`; PNGs go to `results/figures/`, their numbers to
   `results/figure_data/`.
10. **Dev runs** are never part of the pipeline: each model's `--final-dev` refuses to run unless its frozen settings are recorded in
   `docs/decisions.md` and it has no earlier dev run.

## Rules that protect the results
- `fit` trains, `valid` (last day of train) tunes, `dev` is reported once. Never tune on dev.
- Every model returns `imp_key, news_id, score` for all candidates and is scored through `src.evaluation.evaluate`.
- `position` in the impression table is log order. Never use it as a feature.
- Click statistics only use earlier parts: valid is scored with fit statistics, dev with fit + valid.
- Raw 28-label emotion scores are saved, so changing the 28 to 6 mapping never needs a re-run of the model.
- Labelled chunks are tied to model, max length, chunk size and text hash; changed settings are refused.
