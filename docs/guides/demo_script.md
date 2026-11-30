# Demo script (about 5 minutes)

Everything below reads saved files only: no model is run and the test day is never read. Run from the repository root with the project
environment active. Timings measured on the project laptop (2026-11-29). Rehearse once with the network off; nothing needs internet.

| Step | Command | Time | What to say |
|---|---|---|---|
| 1 | `python scripts/demo.py table` (or `python scripts/show_results.py --final`) | under 1 s | The final models on the test day: every emotion model is above its twin |
| 2 | `python scripts/demo.py headline N33828` | under 1 s | How an article gets emotion scores |
| 3 | `python scripts/demo.py impression train-127311` | about 1 s | How Neural + emotion re-ranks one real list |
| 4 | `python scripts/demo.py impression train-58857` | about 1 s | A second example, a reader with a short history |
| 5 | `python -m pytest -q tests/unit/test_metrics.py tests/unit/test_same_day.py tests/integration/test_demo.py` | about 5 s | The metrics and the no-leakage rules are tested |
| 6 | open `results/figures/3_results/03_auc.png` | - | The same result as a chart |

Do not run the full test suite live (about 5 minutes) or any training or `--final-dev` command.

## 1. The final table
```
$ python scripts/demo.py table
Final models, test day (15 Nov), standard setting (previous days only)

Model                                AUC      MRR   nDCG@5  nDCG@10      P@5     R@10     HR@5    HR@10
-------------------------------------------------------------------------------------------------------
Popularity                        0.5890   0.2749   0.2900   0.3506   0.1028   0.5832   0.4762   0.6599
Keyword match (TF-IDF)            0.5744   0.2759   0.2933   0.3554   0.1048   0.5949   0.4849   0.6710
Meaning match (Sentence-BERT)     0.6253   0.2979   0.3246   0.3850   0.1165   0.6350   0.5342   0.7116
Meaning + emotion                 0.6293   0.2991   0.3258   0.3865   0.1168   0.6369   0.5356   0.7134
LightGBM ranker                   0.6645   0.3224   0.3547   0.4164   0.1275   0.6709   0.5747   0.7502
LightGBM + emotion                0.6696   0.3248   0.3584   0.4198   0.1290   0.6757   0.5811   0.7545
Neural ranker (NRMS)              0.6082   0.2784   0.3001   0.3658   0.1100   0.6257   0.5087   0.7030
Neural + emotion                  0.6136   0.2803   0.3024   0.3687   0.1108   0.6299   0.5120   0.7072
Combined ranker                   0.6628   0.3208   0.3528   0.4159   0.1274   0.6742   0.5752   0.7540
Combined + emotion                0.6651   0.3218   0.3548   0.4177   0.1283   0.6772   0.5798   0.7571
```

## 2. One headline's emotion scores
```
$ python scripts/demo.py headline N33828
N33828: Dwayne Johnson Announces 'Black Adam' 2021 Release Date
category: movies; reporting label (v2b): neutral

Emotion scores (GoEmotions, percentile among all 65,238 articles, 0-1):
  excitement    0.91  ##################
  joy           0.85  #################
  desire        0.77  ###############
  curiosity     0.65  #############
  optimism      0.65  #############
  fear          0.49  ##########
  nervousness   0.49  ##########
  annoyance     0.00
```
The scores are percentiles: this headline is more exciting than 91% of all articles. The reporting label is "neutral" because the label
needs an absolute GoEmotions score above 0.05, while percentiles compare articles with each other; the models use the soft scores, never the label.

## 3. Neural + emotion re-ranks one list (validation day)
```
$ python scripts/demo.py impression train-127311
Validation impression train-127311 (14 Nov), 11 candidates, 1 clicked
Reader: 50 known history clicks; emotion profile (last 50, recency-weighted): excitement 0.65, joy 0.56, curiosity 0.54

rank  was  click personal match   neural neural+emo  category       headline
   1    1                -0.072    0.584      0.824  autos          Three Classic Cars Stolen From CA Car Show
   2    7    *           +0.044   -0.651      0.700  movies         Dwayne Johnson Announces 'Black Adam' 2021 Release Date
   3    3                -0.030   -0.229      0.690  music          Aaron Carter admitted to Florida hospital
   4    6                -0.031   -0.338      0.662  music          Celine Dion Shares What She Misses Most About Late Husband R
   5    5                -0.063   -0.309      0.622  news           University of Florida student president faces impeachment fo
   6    8                +0.010   -0.787      0.616  weather        Nor'easter to grind at US East Coast this weekend
   7    4                -0.077   -0.257      0.613  sports         Richard Sherman tells NFL players to save their money and pr
   8    2                -0.099   -0.190      0.598  news           Judge calls USC dad a 'thief,' gives longest prison sentence
   9    9                -0.034   -1.047      0.487  tv             Mo'Nique Files Race and Sex Discrimination Suit Against Netf
  10   10                -0.038   -2.263      0.185  news           Parents, students 'shaking and crying' after California scho
  11   11                -0.012   -2.635      0.134  news           Trump admin preparing to take over private land for border w

Clicked article rank, Neural (M6) -> Neural + emotion (M7d): 7 -> 2
rank = position under Neural + emotion, was = position under Neural; scores are the saved validation scores
```
The reader's history is excited and joyful; the clicked "Black Adam" article is the best emotional match in the list (personal match
+0.044, the highest), so Neural + emotion lifts it from 7th to 2nd. Note: impression keys start with "train-" because the validation day
is the last day of the MIND training file; the script refuses any impression that is not from the validation day.

## 4. A second example
```
$ python scripts/demo.py impression train-58857
Validation impression train-58857 (14 Nov), 15 candidates, 1 clicked
Reader: 10 known history clicks; emotion profile (last 50, recency-weighted): annoyance 0.68, curiosity 0.63, optimism 0.49

rank  was  click personal match   neural neural+emo  category       headline
   1    3                +0.003    0.406      0.853  weather        This Arctic blast is in its final day. But the cold isn't ov
   2    9    *           +0.079   -0.175      0.842  news           Pelosi says Trump has admitted to bribery
   3    2                -0.009    0.409      0.835  news           3 castaway cows swam to North Carolina's Outer Banks to esca
   4    1                -0.028    0.421      0.810  sports         Did Tiger Woods just drop a major hint he plans to play on t
   5    6                +0.031   -0.037      0.800  sports         LSU's Ed Orgeron Is College Football's Best Head Coach Right
   6    4                -0.044    0.288      0.761  lifestyle      Family Brings Snow Inside So Obsessed Indoor Cat Can Play In
   7    8                +0.005   -0.168      0.739  weather        Not so fast: 'Normal' temps remain days away as record-smash
   8    5                -0.035    0.069      0.728  sports         Winners and losers from college basketball's signing day dea
   9   10                +0.002   -0.244      0.718  news           If Trump Were Anyone Else …
  10   12                +0.009   -0.503      0.676  news           Wikipedia co-founder wants to give you an alternative to Fac
  11    7                -0.058   -0.075      0.666  music          Wynonna Judd's Daughter, 23, Released from Prison 6 Years Ea
  12   11                -0.045   -0.260      0.648  news           Wisconsin bus driver saves children wandering in snow, as de
  13   13                +0.002   -0.867      0.591  sports         Giants hire Gabe Kapler as manager to replace Bruce Bochy
  14   14                -0.033   -2.047      0.296  news           Hearing set for man charged in Alabama woman's disappearance
  15   15                +0.091   -3.332      0.217  news           AP FACT CHECK: Trump's wildfire tweets not grounded in facts

Clicked article rank, Neural (M6) -> Neural + emotion (M7d): 9 -> 2
rank = position under Neural + emotion, was = position under Neural; scores are the saved validation scores
```
A reader with only 10 history clicks, mostly annoyance and curiosity; the clicked political story fits that profile and moves from 9th to 2nd.

## Backup if something fails
- The table is also in `README.md` and `results/figures/3_results/01_metrics_table.png`.
- The two impressions are in `docs/results/error_analysis_final.md` (neural pair section, rows 1 and 2 of "helped most").
