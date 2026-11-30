# Reorganisation plan (30 Nov 2026, branch `reorg`)

Goal: anyone (and the author) can find any result, chart, data file, document or script quickly. Nothing that produced a result is
retrained or rerun: no model, no test-day read. Every result table, frozen setting and saved score keeps its bytes (checked with sha256
before and after). Charts are only moved, or rebuilt from saved tables and checked byte-identical.

## 1. What each thing is worth

| Tier | What | Examples |
|---|---|---|
| **A. Core** (the answer) | Final tables, final charts, frozen settings, the code that builds them, the reading guides | `final_*` tables, `3_results/`, `results/frozen/`, `src/`, pipeline, START_HERE, final_results_table, decisions |
| **B. Support** (why the answer is right) | Checks and robustness charts, analysis tables, method and limits docs, tests, tools | shuffled-click controls, folds, not-topic, SemEval validation, congruence controls, reproducibility check |
| **C. History** (for the record, out of the way) | Weekly reports, plans, progress log, superseded charts and tables, clean-up proofs | `docs/reports/`, plans v5-v8, `archive/` |
| **D. Remove** (no one needs it) | Exact copies, retired slide sets and the code that only built them, dead chart code | `figures/week9/`, `figures/week10/`, `archive/figures/archive_v5/` (mostly copies), `05_presentation_charts.py` |

## 2. Operations

### Results
`results/` keeps one folder per kind of output:

| Folder | Holds |
|---|---|
| `figures/` | PNG charts only, in six folders (below) + one README index |
| `figure_data/` | the numbers behind every chart (CSV / JSON), same six folders, same file names |
| `tables/` | every result table (flat, file-name prefix = stage; 393 code references stay valid) |
| `frozen/` | frozen model settings |
| `scores/`, `per_impression/` | saved predictions (local, git-ignored) |

Chart folders:

| Folder | Charts |
|---|---|
| `1_method/` | pipeline, time split, model pairs, metrics explained |
| `2_data/` | dataset overview, neutral fix, emotion match signal |
| `3_results/` | the week-9 main set 01-11 + Combined + emotion with M7d (from `week10/`) |
| `4_analysis/` | who and where emotion helps, congruence vs contrast, mood repair, diversity, coverage |
| `5_eda/` | exploratory charts (was `EDA/`) |
| `6_supporting_evidence/` | checks that the result is real: shuffled controls, folds, same-day check, two settings on all metrics, not topic, SemEval validation, congruence controls, another profile |

- Delete `week9/` and `week10/` (byte-identical copies of charts in the numbered folders) and the code that copied them.
- Every CSV / JSON moves from the chart folders to `figure_data/`; `src/plot_style.write_csv` writes there (one rule for every chart script).
- Move to `archive/figures/`: `list_quality` (earlier models, replaced by `diversity_final`, D114), `m5_feature_importance` (earlier week-4 model).
- `results/archive/` goes into the single `archive/` folder; `results/reports/` (two week-6/7 drafts) goes to `docs/history/reports/`.
- `results/figures/key_results/` (four untracked copies of final charts) is removed: each file is byte-identical to a chart in the numbered folders.

### Code
- Delete scripts whose only output is a retired slide set: `05_presentation_charts.py`, `06_present_charts.py`, `06_12_overview.py`,
  `archive/figures/presentation/make_charts.py`, and `tests/test_present_charts.py`.
- `07_final_figures.py`: drop the functions of superseded charts (kept only so archived charts could be rebuilt), the retired overview and
  the README writer. `08_week9_figures.py`: drop the week-9 copies, its READMEs and the retired overview. `09`, `10`, `11`: write straight
  into the numbered folders (no `week10/` copy).
- `results/figures/README.md` becomes one hand-kept index; a test checks that it lists every chart and every listed chart exists.
- Helper tools (`check_goemotions`, `check_logic_unchanged`, `check_sbert_encoder`, `snapshot_results`) move to `scripts/tools/`;
  the numbered steps and the three entry points (`run_pipeline`, `show_results`, `demo`) stay in `scripts/`.

### Docs
| Folder | Docs |
|---|---|
| `docs/` | `START_HERE.md`, `CODE_WALKTHROUGH.md`, `decisions.md` (stays: code and tests read it) |
| `docs/results/` | final results table, week-10 findings, error analysis, NRMS reproduction note |
| `docs/method/` | methodology notes, changes from CA2, limitations, ethics |
| `docs/guides/` | figures guide, demo script |
| `docs/checks/` | reproducibility check, final audit report |
| `docs/history/` | progress log, open questions, plans (v5-v8, clean-ups, audit v6), weekly reports, this plan and the path map |

Clickable links are rewritten for the new places and a test checks that every relative link in every Markdown file resolves. Paths
written as text inside history documents (decisions, reports, plans) stay as they were; `docs/history/path_changes.md` maps old to new.

### Not touched
`data/` (git-ignored inputs and caches), `config/`, `results/tables/` contents, `results/frozen/`, saved scores, every model and analysis.

## 3. Proof
1. sha256 of every tracked file, `results/scores/`, `results/per_impression/` and the size / time of every `data/processed/` file before.
2. After: every table, frozen setting and score unchanged; every moved chart identical at its new path; rebuilt charts byte-identical.
3. All tests pass; `run_pipeline.py --dry-run` shows nothing out of date that was up to date before.
