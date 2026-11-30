# NRMS reproduction note

**Short version.** The neural ranker M6 (NRMS) reached **0.6407** validation AUC (14 Nov), inside the pre-declared reproduction gate of
0.63-0.66 (`docs/history/plans/experiments_plan_v6.md`), but **0.6082** on the test day (15 Nov). The CA2 proposal expected about **0.66** with static
word embeddings and about **0.69** with language-model embeddings. Neither target was reached on the test day. The emotion comparison is
still fair, because M7d is built on the same three M6 checkpoints (its twin), but the neural pair is the weakest of the learned models.

## Numbers
M6 validation AUC per seed (`results/tables/v6_nrms_seeds_valid.csv`): seed 42 0.6408 (best epoch 5), seed 43 0.6375 (best epoch 4), seed 44 0.6377 (best epoch 5). The model averages the three seeds.

Every content-based model loses AUC from validation to the test day; NRMS loses the most (`results/tables/summary.csv`):

| Model | Kind | Validation AUC (14 Nov) | Test-day AUC (15 Nov) | Change |
|---|---|---|---|---|
| Popularity | baseline | 0.5740 | 0.5890 | +0.0150 |
| Keyword match (TF-IDF) | content | 0.5900 | 0.5744 | -0.0156 |
| Meaning match (Sentence-BERT) | content | 0.6468 | 0.6253 | -0.0215 |
| Meaning + emotion | content | 0.6503 | 0.6293 | -0.0210 |
| Neural ranker (NRMS) | content (learned) | 0.6407 | 0.6082 | -0.0325 |
| Neural + emotion | content (learned) | 0.6468 | 0.6136 | -0.0332 |
| LightGBM ranker | behaviour + content | 0.6762 | 0.6645 | -0.0117 |
| LightGBM + emotion | behaviour + content | 0.6815 | 0.6696 | -0.0119 |

Popularity is the only model that gains (it uses click counts from more days for the test day). The learned content models (NRMS) drop
about 0.03, the fixed content models (TF-IDF, Sentence-BERT) about 0.015-0.02, the LightGBM rankers about 0.012.

## Why NRMS is below the targets
1. **Word embeddings (D80).** GloVe 300-d, used by the NRMS paper, could not be downloaded in this environment. The input-embedding matrix of
   all-mpnet-base-v2 (768-d, its own tokenizer on lower-cased titles) initialises a trainable embedding table instead. This is neither the
   static-embedding setup (about 0.66) nor a full language-model news encoder (about 0.69): only the token embeddings are reused, not the
   transformer layers.
2. **MIND-small.** The published NRMS numbers are mostly reported on the larger MIND; MIND-small has far fewer users and clicks to learn from.
3. **Training on fit days only (9-13 Nov).** The validation day is kept for model choice, so the model never trains on the day closest to
   the test day; the trees, by contrast, are retrained on days 9-14 after tuning (D84, D94).
4. **Early stopping and selection on one validation day.** Each seed stops at its best validation epoch, so the validation AUC is optimistic;
   validation shares 70.8% of its candidates with the training days, the test day only 19.4% (Q15), which hurts a model that learns item
   representations from clicked titles.
5. **Three seeds, a fixed budget.** No hyper-parameter search beyond the declared settings (about 4-5 minutes per epoch on the available GPU,
   `docs/history/plans/experiments_plan_v6.md`).

## What it means for the thesis
- Report M6 as "a reproduced NRMS, below the published level", with the reasons above.
- The neural emotion result (M7d vs M6, +0.0053 AUC on the test day, D108) compares two models that share the same checkpoints, so the weak
  baseline does not bias the gain; it does limit how far the neural result generalises.
- A stronger NRMS (GloVe, or a pretrained news encoder, trained on days 9-14) is future work.
