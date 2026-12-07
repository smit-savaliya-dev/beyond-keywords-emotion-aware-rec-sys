# Results

Everything the project produced, one folder per kind of output. Test day = 15 Nov; validation = 14 Nov; fit = 9-13 Nov.

| Folder | What | Start with |
|---|---|---|
| [`tables/`](tables/README.md) | Every result table (CSV / JSON), named by the stage that wrote it | `final_metrics_all_models.csv`, `final_emotion_gains_all_metrics.csv` |
| [`figures/`](figures/README.md) | Every final chart, PNG only, in six folders: `1_method`, `2_data`, `3_results`, `4_analysis`, `5_eda`, `6_supporting_evidence` | `3_results/03_auc.png`, `3_results/02_emotion_gain_table.png` |
| `figure_data/` | The numbers behind each chart and its exact label text, in the same folders and with the same names as `figures/` (`.csv`; EDA: `eda_stats.json`) | |
| `frozen/` | The settings of each model, frozen on validation before its one test-day run | |
| `scores/`, `per_impression/` | Saved predictions and per-list metrics of every run (local only, git-ignored; rebuilt by the model scripts) | |

Superseded charts and tables are not kept in the final repository (git history has them).
