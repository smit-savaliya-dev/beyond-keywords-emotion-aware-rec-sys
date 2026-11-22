# Week-10 figures

Built by `scripts/09_combined_m7d.py` (task A), `scripts/10_congruence_contrast.py` (task B) and `scripts/11_diversity_final.py` (task C) from
saved prediction files and saved emotion / profile features only (no training, no model rerun). Each PNG has a CSV with the plotted numbers.

## Which Combined + emotion is where

- **Main figures (`3_results/`, `week9/`) and main tables:** "Combined + emotion" = LightGBM + emotion blended with the EARLIER neural +
  emotion model (M7b), at the Combined ranker's weight 0.6. Declared before the test day (D97), unchanged.
- **New, secondary result (this folder, `combined_m7d_comparison.png`):** the same blend with the FINAL neural + emotion model (M7d), same
  weight 0.6, frozen on validation before its one test-day read (D111). Computed after the main results, so it is reported as secondary.

| Figure | Takeaway | Source CSV | Data |
|---|---|---|---|
| `combined_m7d_comparison.png` | With the final neural + emotion part, Combined + emotion gains +0.0034 AUC (95% CI +0.0026 to +0.0041, Holm p 1e-16) and +0.0021 nDCG@10 over the Combined ranker on the test day; vs the main-results version +0.0010 AUC (Holm p 6e-05), nDCG@10 +0.0002 (not significant). Secondary result. | combined_m7d_comparison.csv (from results/tables/combined_m7d_valid.csv, combined_m7d_test.csv) | validation (14 Nov) and test day (15 Nov) |
| `congruence_curve.png` | Click rate rises with emotional similarity: least to most similar decile 2.73x on fit, 2.41x on validation (verdict: congruence). | congruence_curve.csv (results/tables/congruence_vs_contrast_deciles.csv) | fit and validation |
| `congruence_within_impression.png` | The clicked article is the emotionally closer one in 63.2% of validation lists vs 50.8% with shuffled clicks; similarity-only AUC 0.574. | congruence_within_impression.csv (congruence_vs_contrast_within_impression.csv) | fit and validation |
| `congruence_controls.png` | Holding topic or earlier popularity fixed keeps the pattern: validation 2.41x overall, 2.29x within category, 2.41x within popularity groups. | congruence_controls.csv (congruence_vs_contrast_controls.csv) | fit and validation |
| `mood_repair.png` | No mood repair: readers with mostly negative histories pick the more similar article in 64.1% of validation lists, mostly positive readers in 61.9%. | mood_repair.csv (congruence_vs_contrast_mood_repair.csv) | fit and validation |
