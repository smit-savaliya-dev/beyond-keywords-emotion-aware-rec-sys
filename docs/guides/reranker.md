# The emotion re-ranker: a guide for practitioners

`src/ranking/emotion_rerank.py` is a small, stand-alone function (numpy only) that adds an emotion signal to any existing ranker. It is the exact
recipe of this project's Meaning + emotion (M3b+) and Neural + emotion (M7d) models, checked on every validation impression (D124-D125).

## What it does

1. Build the reader's **emotion profile**: the average emotion vector of their last 50 clicked articles (optionally newer clicks count more).
2. Score each candidate by its **personal emotion match**: how much closer its emotions are to this reader's profile than to the average article.
3. Scale the base ranker's scores and the match to 0-1 within the list.
4. Blend them with a **small, capped emotion weight** (default 0.2, never above 0.3): `final = (1 - weight) * base + weight * match`.
5. Return the new order, the old order, each article's rank change, match and emotion share of its score.

```
base ranker  ->  emotion match  ->  capped blend  ->  re-ranked list
```

## When to use it, and when not

**Use it** with content-based or neural rankers, when there is little fresh click data, and for readers whose reading is emotionally
consistent. **Test first, or do not use it:**
- **Real-time systems that already use same-day clicks.** In our real-time setting the LightGBM gain was +0.0007 AUC, not significant
  (Holm p 0.069); recent clicks already carry most of the signal.
- **Advertising.** Our evidence is about news clicks; marketing research suggests an emotional *mismatch* can work better for ads.
- **Categories where it hurt.** On validation, finance (-0.0066 Meaning, -0.0073 Neural) and sports (-0.0067, -0.0058) lost; on the test day
  music clicks lost for the LightGBM pair (-0.0420).

## What to expect (our study)

| Effect | Size | Source |
|---|---|---|
| Test-day AUC gain, Meaning + emotion vs Meaning match | +0.0040 (95% CI +0.0034 to +0.0046) | `results/tables/final_emotion_gains_all_metrics.csv` |
| Test-day AUC gain, Neural + emotion vs Neural | +0.0053 (95% CI +0.0046 to +0.0061) | same |
| By reader consistency (validation, Neural pair) | +0.0088 most consistent vs +0.0028 least consistent | `results/tables/segments_all_pairs_valid.csv` (exploratory) |
| By clicked article's emotion (validation) | sadness +0.0150 (both), anger +0.0118 / +0.0242, fear +0.0055 / +0.0125; joy -0.0069 / +0.0012 (Meaning / Neural) | same (exploratory) |
| Readers without history | no change (the match is 0 for every article) | same |
| Narrowing of the top 10 (validation) | share of the reader's own dominant emotion +2.7% (Meaning), +3.1% (Neural) | `results/tables/diversity_final_valid.csv` |
| Catalogue coverage of the top 10 (validation) | not reduced: +0.0002 (Meaning, not significant), +0.0093 (Neural) | same |

The gains are small (AUC effect sizes dz 0.024-0.051 for the four approaches, same file). The claim is "emotion beats its fairly tuned twin", not "emotion gives the best
recommender"; see `docs/results/final_results_table.md`.

## Recommended settings

- `weight=0.2`, `max_weight=0.3` (the cap raises an error above it, so emotion stays a small adjustment).
- Monitor emotional diversity of the lists (share of the reader's own emotion, number of distinct emotions) and catalogue coverage.
- Run an A/B test before any live use; our evidence is offline.
- Tell readers that part of the ordering uses the emotional tone of what they read (`emotion_contribution` gives the share per article).

## Minimal example

```python
import numpy as np
from src.emotion_rerank import emotion_rerank

base = [0.90, 0.85, 0.80, 0.70, 0.60]                            # any ranker's scores for one list
candidates = [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1],  # emotion vector per article (joy, sadness, anger)
              [0.3, 0.3, 0.4], [0.5, 0.2, 0.3]]
history = [[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.1, 0.9, 0.0]]     # the reader's past clicks, oldest first
r = emotion_rerank(base, candidates, history, weight=0.3, corpus_mean=[0.4, 0.4, 0.2])
print(r.order)          # [2 0 1 3 4]: the sad article moves from 3rd to 1st
```

`python scripts/demo.py rerank-example` prints this example with each article's match and rank change, and
`python scripts/demo.py rerank-example <validation impression key>` runs the Meaning + emotion preset on a real validation list and shows
that it equals the saved M3b+ scores.

**In an existing pipeline:** for each request, take the base ranker's scores for the candidate list, look up each candidate's emotion
vector and the reader's recent clicked articles' vectors, call `emotion_rerank`, and serve `r.order`. Compute `corpus_mean` once as the
mean emotion vector of your whole catalogue. Our presets: `emotion_rerank(..., **PRESETS["meaning_plus_emotion"])` (weight 0.2, equal
weights) and `PRESETS["neural_plus_emotion"]` (three seed scores as a `(3, n)` array, weights 0.25 / 0.20 / 0.20, recency decay 0.9).

## Inputs it needs

- **Emotion vectors per article**: any fixed-length, non-negative emotion scores, e.g. GoEmotions probabilities. Ours are the 8
  `go_pct_*` columns of `news_emotion_features_v2.parquet`: GoEmotions scores of title and abstract, weighted and turned into percentiles
  (`scripts/steps/02_02_score_fields.py`, `02_07_v2_grid.py`, `02_08_v2_features.py`; validated on SemEval-2007, `scripts/steps/03_09_semeval_validation.py`).
- **The reader's click history**: the articles they clicked before, oldest first (articles without an emotion vector are left out).
- **The catalogue mean** of the emotion vectors (if omitted, the mean of the candidate list is used, which our models did not do).

## Proof that it is our models

`python scripts/steps/11_04_rerank_equivalence.py` recomputes both models on all 30,270 validation impressions (1,222,429 candidates): the largest
score difference is 0.0 and every per-impression AUC is identical (mean 0.6503 for M3b+, 0.6468 for M7d;
`results/tables/rerank_equivalence_valid.json`). `tests/integration/test_rerank_equivalence.py` repeats the check on 5,000 impressions, and `tests/unit/test_emotion_rerank.py` tests
every rule above.

## Licence and citation

Cite this project (Savaliya, *Beyond Keywords: Emotion-Aware Ranking*, MSc Data Analytics Research Practicum, National College of Ireland,
2026), GoEmotions (Demszky et al., 2020) for the emotion classifier and MIND (Wu et al., 2020) for the data. MIND is for research use
under its own licence and is not redistributed here; the NRC lexicons have their own research licence.
