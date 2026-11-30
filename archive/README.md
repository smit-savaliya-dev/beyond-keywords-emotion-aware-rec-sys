# Archive

Superseded material, kept for the record. Nothing here is read by the final results, the final figures or the tests; the final set is in
`results/`. Old file locations: `docs/history/path_changes.md`.

## Figures

| Folder | What | Built by |
|---|---|---|
| `figures/v1_signal/` | The first click-signal, congruence and threshold charts (spec v1), replaced by the week-5 story charts | earlier versions of `03_01`, `03_02`, `02_06` |
| `figures/basic/` | The 8 week-5 story charts (emotion mix, neutral share, congruence effects); guide: `GUIDE.md` | `scripts/steps/03_08_story_charts.py` (pipeline) |
| `figures/results/` | The 6 week-6 results charts (model ladder M0-M5, M3 gain, alpha curve, where M3 helps, SemEval) and the feature importance of the earlier M5 | `scripts/steps/05_05_results_charts.py`, `05_03_feature_importance.py` (pipeline) |
| `figures/v5_behaviour/` | Week-7 charts (plan v5, experiments E1-E9) | `scripts/06_*` |
| `figures/v6_improve/` | Week-8 charts (folds, NRMS, blends, twin analysis) | `scripts/07_00` - `07_06` |
| `figures/v7_final/` | Plan v7 charts (two settings, subgroups, error analysis) | `scripts/steps/08_02_regime_analysis.py` |
| `figures/week9_superseded/` | First final-set charts replaced by the week-9 set (D110, D119), and `list_quality` (earlier models, replaced by `diversity_final`, D114) | `scripts/steps/07_07_final_figures.py` as of commit `cfb37f5` (their code was removed in the reorganisation, D123) |

Each chart in `v5_behaviour/` to `week9_superseded/` has a CSV with its plotted numbers next to it.

## Other records

| Folder | What |
|---|---|
| `tables/` | Tables written but never read again (audit v6, week-7 details) (D99) |
| `annotation/` | The cancelled hand-labelling material (D45): 180-item sheet (its ids still exclude those items from `emotion_examples_v2.csv`), tool, guidelines, sheet maker and their old tests; not part of the active code or test suite |
| `records/` | Proof records of the clean-ups: `pre_cleanup_snapshot.json` (hashes and key numbers of 76 result files before the base-v3 clean-up), `tidy_snapshot.json` / `tidy_hashes.json` / `tidy_charts_*` (the week-8 tidy-up), `tidy_ast_baseline*.json` and `tidy_renames.json` (read by `scripts/tools/check_logic_unchanged.py`) |

Removed in the reorganisation (D123), still in git history (commit `cfb37f5`): the week-6 and week-7 slide sets (`figures/presentation/`,
`figures/present/`) with the scripts that built them (`05_presentation_charts.py`, `06_present_charts.py`, `06_12_overview.py`), and
`figures/archive_v5/` (39 copies kept before the week-8 redraw: 30 identical to charts still in `archive/figures/`, 5 identical to the
removed week-6 slides, 4 earlier drafts of `1_model_scores`, `1_model_ladder`, `e7_final_comparison` and the week-7 overview).
