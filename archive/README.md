# Archive

Superseded material, kept for the record. Nothing here is read by the final results, the final figures or the tests; the final set is in
`results/`. Every chart here can be rebuilt by the script named below (they read saved tables only).

| Folder | What | Built by |
|---|---|---|
| `figures/basic/` | The 8 week-5 story charts (emotion mix, neutral share, congruence effects) | `scripts/03_08_story_charts.py` |
| `figures/results/` | The 6 week-6 results charts (model ladder M0-M5, M3 gain, alpha curve, where M3 helps, SemEval) | `scripts/05_05_results_charts.py` |
| `figures/presentation/` | Week-6 slide charts | `scripts/05_presentation_charts.py` |
| `figures/v5_behaviour/` | Week-7 charts (plan v5, E1-E9, `overview.png`) | `scripts/06_*` |
| `figures/present/` | Week-7 presentation charts | `scripts/06_present_charts.py` |
| `figures/v6_improve/` | Week-8 charts (folds, NRMS, blends, twin analysis) | `scripts/07_*` |
| `figures/v7_final/` | Plan v7 charts (two settings, subgroups, error analysis) | `scripts/08_02_regime_analysis.py` |
| `figures/week9_superseded/` | Final-set charts replaced by the week-9 set (D110) and `all_models_auc_every_run` (D119) | `scripts/07_final_figures.py --out` |
| `figures/archive_v5/` | Byte-identical copies of `v5_behaviour/`, `results/` and `presentation/` charts (left from an earlier tidy-up; safe to delete) | - |
| `tables/` | Tables written but never read again (audit v6, week-7 details) (D99) | the scripts named in their file names |

Other records: `results/archive/` holds the proof records of the clean-ups (`tidy_snapshot.json`, `tidy_hashes.json`, the syntax-tree
baselines), the cancelled hand-labelling material (`annotation/`) and older diagnostic figures; see its own README.
