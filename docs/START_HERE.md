# Start here

**Reviewing the project? Open [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md): it has the folder map, the run order, what to read first and where each result lives.**

## What this project is
MSc Data Analytics practicum (National College of Ireland). Recommenders match content context (words and meaning). This project
tests whether emotional context also helps: does the match between a news item and the emotional context inferred from the user's
recent reading improve click ranking? Data: MIND-small (Microsoft News). Design: twin pairs, each model without and with emotion.

**Status: complete.** All models are built, tuned on validation (14 Nov) and tested once on the test day (15 Nov). Final pairs (D109):
Meaning match M2 vs M3b+, LightGBM M4v6_R1 vs M5v6_R1, Neural M6 vs M7d, Combined B0_R1 vs B1_R1; baselines Popularity and TF-IDF.
Emotion raises test-day AUC for every pair (+0.0023 to +0.0053, Holm-significant, small effects), and 29 of 32 pair x metric gains are
significant. Results: [final_results_table.md](results/final_results_table.md); week-10 analyses: [week10_findings.md](results/week10_findings.md).
Hand labelling was cancelled (D45), so there are no direct human labels on MIND headlines; the emotion scores are validated on SemEval-2007.

## How to run
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-lock.txt          # exact versions used (requirements.txt = compatible newer ones)
python scripts/run_pipeline.py --dry-run     # what would run and why; runs nothing
python scripts/run_pipeline.py               # run whatever is out of date, then print the summary
python scripts/show_results.py               # only the summary, from saved tables
python scripts/run_pipeline.py --rebuild     # rerun everything except GPU scoring; dev runs are never in the pipeline
python -m pytest -q                          # tests (about 2-3 minutes; tests/unit and tests/integration)
python scripts/tools/check_setup.py           # what works on this computer, what is missing
```
Put MIND-small in `data/raw/train/` and `data/raw/dev/`, and the NRC lexicons in `data/external/nrc/` (never commit them).
Step `01_05_download_semeval` downloads SemEval-2007 into `data/external/semeval2007/` (git-ignored, needs `curl`).
The week 7-10 scripts (`06_*` to `11_*`) are run by hand in order; see [guides/reproduction.md](guides/reproduction.md).

## Where things live
| Path | What |
|---|---|
| `results/tables/final_metrics_all_models.csv` | **the final models x 8 metrics**, test day, both settings |
| `results/tables/final_emotion_gains_all_metrics.csv` | **emotion model minus its twin**, 8 metrics, user-clustered 95% CI, p, Holm p, dz |
| `results/tables/` | every result table, named by stage; index in its [README](../results/tables/README.md) |
| `results/figures/` | **every final chart** (PNG) in six folders: `1_method`, `2_data`, `3_results`, `4_analysis`, `5_eda`, `6_supporting_evidence`; index in its [README](../results/figures/README.md) |
| `results/figure_data/` | the numbers behind each chart, same folders and names as `results/figures/` |
| `results/frozen/` | frozen model settings |
| `scripts/` | entry points `run_pipeline.py`, `show_results.py`, `demo.py`; `steps/`: the numbered steps in run order (`01_*` data ... `11_*` final checks); `tools/`: helpers; index in its [README](../scripts/README.md) |
| `src/` | all logic in `data/` (MIND preparation), `emotion/` (detection and labelling), `models/` (recommenders), `ranking/` (matching and fusion), `evaluation/` (metrics and statistics), `utils/` (shared utilities); `src/config.py` holds every setting, path and seed; index in its [README](../src/README.md) |
| `tests/` | `unit/`: one file per module, small fakes only; `integration/`: the final tables, figures, docs links, folder layout and pipeline wiring |
| `config/` | frozen emotion specifications (hash-locked by a test) |
| `docs/` | this guide, the walkthrough and the decision log; `results/`, `method/`, `guides/`, `checks/`, `history/` (below) |
| `archive/` | superseded charts and tables, the cancelled hand-labelling material and the clean-up proof records; index in its [README](../archive/README.md) |
| `data/` | raw data, processed tables and caches (git-ignored) |

## Reading order
1. [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md): the guide for a reviewer.
2. **Results** (`docs/results/`): [final_results_table.md](results/final_results_table.md) (every model and the claims allowed / not
   allowed), [week10_findings.md](results/week10_findings.md) (congruence, diversity, Combined + emotion with M7d),
   [error_analysis_final.md](results/error_analysis_final.md), [nrms_reproduction_note.md](results/nrms_reproduction_note.md).
3. **Method** (`docs/method/`): [changes_from_ca2.md](method/changes_from_ca2.md) (what changed from the proposal and why),
   [methodology_notes.md](method/methodology_notes.md), [limitations.md](method/limitations.md), [ethics.md](method/ethics.md).
4. **Guides** (`docs/guides/`): [figures_guide.md](guides/figures_guide.md) (the 10 presentation figures), [demo_script.md](guides/demo_script.md),
   [configuration_manual_notes.md](guides/configuration_manual_notes.md) (install, data, run levels, troubleshooting),
   [reproduction.md](guides/reproduction.md) (pipeline, every step and the weekly scripts in order).
   For other projects: [evaluation_checklist.md](guides/evaluation_checklist.md) (eight checks with our evidence) and [reranker.md](guides/reranker.md)
   (the reusable emotion re-ranker).
5. [decisions.md](decisions.md): every decision, with alternatives and evidence (D01-D133).
6. **Checks** (`docs/checks/`): [reproducibility_check.md](checks/reproducibility_check.md), [final_audit_report.md](checks/final_audit_report.md).
7. **History** (`docs/history/`): [progress.md](history/progress.md), [open_questions.md](history/open_questions.md), the plans
   (`history/plans/`: experiments plans v5-v8, clean-up plans with old-to-new script names, audit v6), the weekly reports (`history/reports/`),
   the [reorganisation plan](history/reorganisation_plan.md) and [path_changes.md](history/path_changes.md) (old file -> new file).

## Rules that protect the results
- fit trains and analyses, valid chooses settings, dev is the final test: once per model, with settings frozen first.
- Analysis scripts never choose anything from dev. Click statistics use only parts earlier than the one being scored.
- Selection rules are written in `docs/decisions.md` and committed before computing.
- `position` is log order: never a feature.
- Write "emotional context inferred from the user's recent reading", never "the user's emotional state".
