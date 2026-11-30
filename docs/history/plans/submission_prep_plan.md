# Plan: submission preparation (branch `submission-prep`, 30 Nov 2026)

Goal: a professor can clone the repository, install it and run it without help, and the code is organised, documented and checked.
No model is retrained, the test day (15 Nov) is not read, and no result table, figure or frozen setting changes (git blob hashes before and
after). Decisions: D128 onwards.

## 1. Audit (done before any change)

| Check | Finding |
|---|---|
| Secrets, API keys, passwords, personal paths, e-mail addresses in tracked files | none |
| Large files | the repository is about 29 MB; the largest file is 0.54 MB; data, model checkpoints and saved scores are git-ignored |
| `.venv`, `__pycache__`, `.pyc` tracked | none; `.gitignore` is a long generic template with the project rules at the end |
| `requirements.txt` vs imports | `vaderSentiment` is listed but never imported; `datasets` and `sentence-transformers` are used only by two optional tools |
| Unused imports / variables (pyflakes) | 20 unused imports and 1 unused variable in 14 scripts and 1 test; 1 report (`folds` in `08_01_regimes.py`) is a false positive: the closure runs before `del` |
| Duplicated functions (syntax-tree hash) | 2 pairs, all the same one-line reader of a saved per-impression file (`06_01`, `06_09`, `07_06`, `08_02`) |
| Commented-out code, TODO / FIXME | none; 503 comments, mostly decision references; 1 stale comment (`behaviour_charts.py` names a removed script) |
| Pickled project classes | none: model checkpoints hold state dicts only, so moving modules cannot break loading |
| Dashboard | the project has no Streamlit app (the AURA demo platform is a separate repository); no `dashboard/` folder is created |

## 2. Operations

1. **Clean-up:** remove the unused imports and variable, replace the four duplicated readers with one `load_per_impression` next to
   `save_results`, fix the stale comment, drop `vaderSentiment` and mark the optional packages in `requirements.txt`, replace `.gitignore` with
   a short project version that ignores the same local files. Proof: every changed module has the same syntax tree apart from import lines.
2. **`src/` in the suggested folders** (file names kept, except two that would repeat their folder name):

| Folder | Modules |
|---|---|
| `src/config.py` | every constant, path, seed and experiment setting (stays at the top: the one configuration file) |
| `src/data/` | `mind.py` (was `data.py`), `eda.py` |
| `src/emotion/` | `goemotions.py` (was `emotion.py`), `emotion_features.py`, `emotion_v2.py`, `emotion_spec.py`, `lexicon.py`, `label_thresholds.py`, `diagnostics.py`, `semeval.py`, `agreement.py` |
| `src/models/` | `baselines.py`, `sbert.py`, `lightgbm_ranker.py`, `ltr_v6.py`, `same_day.py`, `nrms.py`, `nrms_runs.py` |
| `src/ranking/` | `congruence.py`, `behaviour.py`, `recency.py`, `fusion.py`, `emotion_rerank.py`, `behaviour_runs.py` |
| `src/evaluation/` | `evaluate.py`, `metrics.py`, `stats.py`, `subgroups.py`, `click_signal.py`, `final_eval.py`, `where_it_helps.py`, `results_tables.py` |
| `src/utils/` | `pipeline.py`, `run_registry.py`, `provenance.py`, `snapshot.py`, `logic_check.py`, `plot_style.py`, `story_charts.py`, `behaviour_charts.py`, `results_charts.py`, `terminal_summary.py` |

   Imports become absolute (`from src.ranking.fusion import ...`); the pipeline's code-dependency scan learns sub-packages. `scripts/`
   keeps every week-numbered name. Proof: syntax trees equal apart from imports, all tests pass, charts rebuilt byte-identical, the
   re-ranker equivalence reproduced.
3. **`tests/unit/` and `tests/integration/`:** unit = small fakes only; integration = reads the saved results, the docs, the pipeline wiring
   or (when present) `data/processed`. The re-ranker tests are split the same way.
4. **Correctness review** of metrics, statistics, leakage and error handling: `docs/checks/code_review.md`. Guards that change no result
   are added; anything that would change a result is reported, not changed.
5. **Reproducibility:** a fresh clone runs the tests, rebuilds every chart from saved tables (byte-identical), reruns the validation-only
   re-ranker equivalence and the CPU smoke steps, and the regenerated tables are compared with the committed ones.
6. **Configuration-manual preparation:** `scripts/tools/check_setup.py` (Python, packages, GPU, data folders, saved files: what is
   missing and how to get it) and `docs/guides/configuration_manual_notes.md` (measured requirements, run paths with times, the problems we
   actually met and their fixes) as the material for the manual.
7. Docs, READMEs and `docs/history/path_changes.md` updated; every link checked.
