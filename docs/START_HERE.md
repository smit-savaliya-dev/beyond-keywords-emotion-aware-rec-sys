# Start here

**Reviewing the project? Open [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md): it has the folder map, the run order, what to read first and where each result lives.**

## What this project is
MSc Data Analytics practicum (National College of Ireland). Recommenders match content context (words and meaning). This project
tests whether emotional context also helps: does the match between a news item and the emotional context inferred from the user's
recent reading improve click ranking? Data: MIND-small (Microsoft News). Design: twin pairs, each model without and with emotion.

**Status: complete.** All models are built, tuned on validation (14 Nov) and tested once on the test day (15 Nov). Final pairs (D109):
Meaning match M2 vs M3b+, LightGBM M4v6_R1 vs M5v6_R1, Neural M6 vs M7d, Combined B0_R1 vs B1_R1; baselines Popularity and TF-IDF.
Emotion raises test-day AUC for every pair (+0.0023 to +0.0053, Holm-significant, small effects), and 29 of 32 pair x metric gains are
significant. Results: [final_results_table.md](final_results_table.md); week-10 analyses: [reports/week10_findings.md](reports/week10_findings.md).
Hand labelling was cancelled (D45), so there are no direct human labels on MIND headlines; the emotion scores are validated on SemEval-2007.

## How to run
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-lock.txt          # exact versions used (requirements.txt = compatible newer ones)
python scripts/run_pipeline.py --dry-run     # what would run and why; runs nothing
python scripts/run_pipeline.py               # run whatever is out of date, then print the summary
python scripts/show_results.py               # only the summary, from saved tables
python scripts/run_pipeline.py --rebuild     # rerun everything except GPU scoring; dev runs are never in the pipeline
python -m pytest -q                          # tests (about 5 minutes)
```
Put MIND-small in `data/raw/train/` and `data/raw/dev/`, and the NRC lexicons in `data/external/nrc/` (never commit them).
Step `01_05_download_semeval` downloads SemEval-2007 into `data/external/semeval2007/` (git-ignored, needs `curl`).
The week 7-10 scripts (`06_*` to `11_*`) are run by hand in order; see the README.

## Where things live
| Path | What |
|---|---|
| `scripts/01_*` - `05_*` | data, emotion, analysis, models M0-M5, results (the pipeline) |
| `scripts/06_*` | week 7: when does emotion help (M3b+ = the final Meaning + emotion) |
| `scripts/07_*` | week 8: rolling folds, NRMS M6, blends, the final chart set (`07_final_figures.py`) |
| `scripts/08_*` | two settings (standard M4v6_R1 / M5v6_R1), final multi-metric tables, week-9 figures |
| `scripts/09_*` - `11_*` | M7d (final Neural + emotion), Combined with M7d, congruence vs contrast, diversity |
| `src/` | all logic; `src/config.py` holds every constant |
| `tests/` | one test file per module (small fakes only) and checks of the final tables and figures |
| `config/` | frozen emotion specifications (hash-locked by a test) |
| `results/tables/final_metrics_all_models.csv` | **the final models x 8 metrics**, test day, both settings |
| `results/tables/final_emotion_gains_all_metrics.csv` | **emotion model minus its twin**, 8 metrics, user-clustered 95% CI, p, Holm p, dz |
| `results/tables/` | every result table; `summary.csv` model metrics, `runs_log.csv` every run, `all_versions_full.csv` every version |
| `results/figures/` | **the final chart set** (`1_method`, `2_data`, `3_results`, `4_analysis`, `EDA`); index in its `README.md` |
| `results/frozen/` | frozen model settings |
| `archive/`, `results/archive/` | older charts and tables, superseded results and proof records |
| `data/processed/` | parquet tables (git-ignored) |

## Reading order
1. [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md): the guide for a reviewer.
2. [final_results_table.md](final_results_table.md): every model and the claims allowed / not allowed.
3. [reports/week10_findings.md](reports/week10_findings.md): congruence, diversity and the Combined + emotion update.
4. [changes_from_ca2.md](changes_from_ca2.md): what changed from the proposal and why.
5. [limitations.md](limitations.md) and [ethics.md](ethics.md); [figures_guide.md](figures_guide.md) for the 10 presentation figures.
6. [methodology_notes.md](methodology_notes.md): why the method is what it is.
7. [decisions.md](decisions.md): every decision, with alternatives and evidence.
8. [final_audit_report.md](final_audit_report.md): the last audit (checks, clean-up and presentation plan).
9. History: `progress.md`, `open_questions.md`, `experiments_plan_v5`-`v8.md`, `cleanup_plan_v2.md` (old-to-new script names), `reports/`.

## Rules that protect the results
- fit trains and analyses, valid chooses settings, dev is the final test: once per model, with settings frozen first.
- Analysis scripts never choose anything from dev. Click statistics use only parts earlier than the one being scored.
- Selection rules are written in `docs/decisions.md` and committed before computing.
- `position` is log order: never a feature.
- Write "emotional context inferred from the user's recent reading", never "the user's emotional state".
