# Plan: reusable emotion re-ranker and evaluation checklist (branch `reuse-pack`)

Written for the layout before the reorganisation (D123). After both branches were merged, the outputs moved to `docs/guides/reranker.md`,
`docs/guides/evaluation_checklist.md` and this file to `docs/history/plans/` (D127); the paths below are as planned.

Two reusable outputs for people building recommender systems: (A) a stand-alone emotion re-ranking function that reproduces our Meaning
+ emotion (M3b+) and Neural + emotion (M7d) scores exactly, and (B) an evaluation checklist built from our own evidence. No model is
retrained, the test day (15 Nov) is never read, and no existing code, result, table or figure changes. Decisions: D124 onwards (D123 is
already used on the unmerged `reorg` branch).

## 1. The exact recipe of the two models

Both models re-rank a base ranker's candidates with the **personal emotion match** and a **late fusion** inside each impression.

| Step | Meaning + emotion (M3b+) | Neural + emotion (M7d) | Code |
|---|---|---|---|
| Emotion vector of an article | the 8 `go_pct_*` columns (GoEmotions percentiles, spec v3) of `news_emotion_features_v2.parquet` | same | `src/config.py:147` (`GO_PCT_COLUMNS`), `src/behaviour_runs.py:42-44` |
| Reader history | the reader's history column, oldest to newest; items without an emotion vector are skipped | same | `src/congruence.py:62-69` (`history_index_lists`), `:19` |
| Profile window | newest 50 known items | newest 50 known items | `results/frozen/M3b_plus.json` (`window.size` 50); `scripts/09_01_nrms_v8.py:129, 253` |
| Profile weights | equal (decay 1.0) | decay 0.9: weight 0.9^k, k = 0 newest | `results/frozen/M3b_plus.json` (`window.decay` 1.0); `results/frozen/M7d_nrms_emotion_fusion.json` (`window_profiles(50, 0.9)`) |
| Profile | weighted mean: `bincount` sums of w * v per emotion / sum of w | same | `src/congruence.py:11-34` (`user_profiles`) via `src/behaviour.py:53-56` (`window_profiles`) |
| Empty history | profile = corpus mean (mean of all 65,238 article vectors) | same | `src/congruence.py:25`, `src/behaviour.py:56` |
| Personal match | cos(article, profile) - cos(article, corpus mean); a zero-length vector gives cosine 0 | same | `src/behaviour.py:59-69` (`personal_match`), `src/congruence.py:37-42` (`cosine_rows`) |
| Normalisation | min-max of the base score and of the match, separately, within each impression; a constant list becomes 0 (D53) | same, per seed | `src/fusion.py:14-20` (`minmax_within`) |
| Fusion | alpha * minmax(M2) + (1 - alpha) * minmax(match), alpha = 0.8 for every impression (`alpha_by_tertile` empty, `adaptive_kept` false) | per seed s: alpha_s * minmax(M6 seed s) + (1 - alpha_s) * minmax(match), alpha 0.75 / 0.80 / 0.80 for seeds 42 / 43 / 44 | `src/behaviour_runs.py:94-101` (`fused_scores`, per-impression alpha array); `src/fusion.py:23-25` (`fuse`); `scripts/09_01_nrms_v8.py:138, 255` |
| Seeds | one score (M2 is deterministic) | mean of the three fused seed scores | `scripts/09_01_nrms_v8.py:149` (`save_mean`), `:256` |
| Base scores (validation) | saved M2 scores `results/scores/M2_sbert__valid.parquet` | saved per-seed M6 scores `data/processed/nrms_runs/M6_s{42,43,44}/valid_scores.npy` (best valid epoch of each seed) | `src/behaviour_runs.py:64-71`; `scripts/09_01_nrms_v8.py:77-92` |
| Same-day blend | not used (`blend_a` 1.0) | not used | `results/frozen/M3b_plus.json` |
| Ties | `src/evaluate.py` orders tied scores by a seeded random key (`np.lexsort((rng.random(n), -scores))`, seed 42), never by log order; AUC uses average ranks, so it does not depend on ties | same | `src/metrics.py:9-25`, `src/evaluate.py:52-66` |

Emotion weight in the public API = 1 - alpha: 0.2 for M3b+, 0.25 / 0.20 / 0.20 for M7d. With an empty history the match is 0 for every
candidate, its min-max is 0, and the final order is the base order.

## 2. Public API (`src/emotion_rerank.py`, numpy only)

```python
build_profile(history_emotions, decay=None, window=50, corpus_mean=None) -> np.ndarray          # (d,)
personal_match(candidate_emotions, profile, corpus_mean) -> np.ndarray                         # (n,)
emotion_rerank(base_scores, candidate_emotions, history_emotions, *, weight=0.2, max_weight=0.3, decay=None, window=50,
               corpus_mean=None, normalise="minmax", seed=42) -> RerankResult
PRESETS = {"meaning_plus_emotion": {...}, "neural_plus_emotion": {...}}
```

- One call re-ranks ONE list (one impression). `base_scores` is `(n,)`, or `(k, n)` for k seeds of the same base ranker; `weight` is then a
  number or k numbers, and the final score is the mean of the k fused scores (the M7d recipe).
- `RerankResult` (frozen dataclass): `scores`, `order` (indices, best first), `base_order`, `rank_change` (old rank - new rank; positive =
  moved up), `match`, `emotion_contribution` ((weight) * min-max(match), mean over seeds), `weight` (the weight(s) used).
- `PRESETS`: `meaning_plus_emotion` = weight 0.2, decay 1.0, window 50 (D77, frozen M3b+); `neural_plus_emotion` = weights (0.25, 0.20,
  0.20) for three seeds, decay 0.9, window 50 (D106, D107, frozen M7d). Both use min-max.
- `normalise`: `"minmax"` (our models) or `"zscore"` (the recipe of our Combined blends; a constant list becomes 0).
- `corpus_mean`: the mean emotion vector of the whole catalogue (what our models used). If omitted, the mean of the candidate list is used,
  and the docstring says this differs from our models.

## 3. Where the files go

| File | Why there |
|---|---|
| `src/emotion_rerank.py` | All logic lives in `src/`; one module per topic. Stand-alone: imports numpy only, no `src.config`, so it can be copied into another project. |
| `tests/test_emotion_rerank.py` | One test file per module (the project rule). |
| `scripts/15_rerank_equivalence.py` | The full validation equivalence run (every impression, both models) is an analysis step like `12_*`-`14_*`: a numbered, by-hand script that reads validation only and writes one NEW table, `results/tables/rerank_equivalence_valid.json`, so the numbers quoted in the docs come from a file. |
| `scripts/demo.py rerank-example` | The toy 5-article example and one real validation impression belong with the other live-demo commands (no new script for a demo). |
| `docs/reranker.md`, `docs/evaluation_checklist.md` | Practitioner guides next to `limitations.md` and `ethics.md`. |
| `docs/plans/reuse_pack_plan.md` | This plan. |

README additions: `README.md` (short "Use the re-ranker" section and a checklist link), `src/README.md`, `scripts/README.md`,
`docs/START_HERE.md`, `docs/limitations.md` (one link line each).

## 4. Equivalence test design

1. Load validation only (`src.behaviour_runs.load_context("valid")`): candidate rows in harness order, histories, the 8 `go_pct` vectors.
2. For each impression: base scores (M2, or the three M6 seeds), candidate vectors, the known history vectors (oldest to newest), and the
   corpus mean `vectors.mean(axis=0)`. Call `emotion_rerank` with the preset.
3. Compare with the saved fused scores (`results/scores/M3b_plus__valid.parquet`, `M7d_nrms_emotion_fusion__valid.parquet`): max absolute
   difference must be <= 1e-9.
4. Score the recomputed list with `src.evaluate.evaluate` and compare the per-impression AUC and the mean AUC with the saved
   `results/per_impression/<model>__valid.parquet`: must be equal.
5. Test file: a fixed random sample of 5,000 validation impressions per model (seed 42), skipped when the data are absent. The full run over
   all 30,270 validation impressions: `scripts/15_rerank_equivalence.py`.
6. Unit tests also compare `build_profile` and `personal_match` with the source-of-truth helpers (`src.behaviour.window_profiles`,
   `personal_match`, `src.fusion.minmax_within`, `fuse`) on random data.

To be exact to the last bit, the function repeats the same floating-point steps: `bincount` sums for the profile, the same cosine formula,
min-max as `(x - min) / (max - min)`, fusion as `alpha * base + (1 - alpha) * emotion` with `alpha = 1 - weight`, and `np.mean` over seeds.

## 5. Edge cases

| Case | Behaviour |
|---|---|
| weight = 0 | final = min-max(base); same order as the base (same random tie keys for both orders) |
| weight > max_weight, weight < 0, max_weight > 1 | `ValueError` (the cap is the ethics safeguard) |
| empty history | profile = corpus mean, match 0, base order kept |
| one candidate | scores 0 (min-max of a constant), order [0] |
| all base scores equal / all matches equal | min-max gives 0 for that part, no division by zero |
| NaN or inf in any input | `ValueError` naming the input |
| mismatched lengths or emotion dimensions | `ValueError` with both shapes |
| ties | ordered by a seeded random key, the same rule as `src/metrics.py` (`seed` argument, default 42) |
| zero emotion vector | cosine 0, as in `cosine_rows` |

## 6. Risks and how they are avoided

| Risk | Avoided by |
|---|---|
| Floating-point differences break exact AUC equality (ties) | same arithmetic order as the original helpers (section 4); AUC uses average ranks |
| Changing model code by accident | the module is new and imports nothing from the project; `git diff main -- src scripts` shows only new files and the demo addition |
| Reading the test day | the equivalence script and test call `load_context("valid")` only, which refuses other parts; no `__dev` file is read |
| Results changing | sha256 of `results/tables/`, `results/figures/`, `archive/` before and after; only the new equivalence table is added |
| Memory (the machine ran out of paging space before) | one model at a time, per-impression loop, no copies of the full candidate table |
| Overclaiming in the guides | every number is copied from a results file and listed with its source at the end of each guide |

## 7. Checklist outline and the evidence to cite

| Check | Evidence (source) |
|---|---|
| 1. Twin models | every emotion claim is a twin comparison (`final_emotion_gains_all_metrics.csv`); the week-6 LightGBM 0.6739 vs the final twin 0.6645 and why the earlier one was not kept (`all_versions_full.csv`, `final_model_choice_valid.csv`, D109) |
| 2. Rolling time folds | M5b +0.009 on validation, -0.009 on test (`behaviour_e7_*`, week-8 audit `v6_*`); 71% item overlap between validation and training (`v6_audit_*`) |
| 3. Same-day leakage | LightGBM 0.711 with same-day clicks vs 0.665 without; click rate alone 0.647 vs 0.557 (`final_all_metrics.csv`, `v7_single_feature_auc.csv`) |
| 4. Raw item features as IDs | M5 item-identity controls (`m5_*`, D69); user-relative features in v6 (D-ids of plan v6) |
| 5. Shuffled controls | shuffled clicks 0.501-0.502 (`v7_dev_shuffled_controls.csv`); M7d with shuffled emotions = plain neural (`v8_nrms_seeds_valid.csv`, D106); congruence shuffled about 50% (`congruence_vs_contrast_within_impression.csv`) |
| 6. Pre-declare, freeze, test once | freeze commits before each test-day read (M7d D107, B1d D111-D112); one test-day row per model in `runs_log.csv`; the test day was looked at again (limitation) |
| 7. Right statistics | paired per-impression tests, user-clustered CIs, Holm, dz (`src/stats.py`); Wilcoxon dropped after shuffled-label false positives (decision log) |
| 8. Report every variant | M5b, M7a-c, M7e-f in `all_versions_full.csv`; exploratory labels on subgroup tables (D121) |

Each number will be checked against its file before it is written; the exact files are listed in a table at the end of the checklist.
