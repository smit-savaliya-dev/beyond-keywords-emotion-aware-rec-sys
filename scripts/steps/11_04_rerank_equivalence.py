"""Equivalence check of the reusable re-ranker (src/ranking/emotion_rerank.py, D124-D125): recompute the Meaning + emotion (M3b+) and Neural +
emotion (M7d) scores of every VALIDATION impression (14 Nov) with emotion_rerank and its PRESETS, one impression at a time, and compare
them with the saved scores of the original models. The test day is never read; nothing is trained or rescored.

Reads:  data/processed behaviours, impressions and emotion features (valid only, through src.ranking.behaviour_runs.load_context);
        results/scores/{M2_sbert,M3b_plus,M7d_nrms_emotion_fusion}__valid.parquet; the saved per-seed M6 validation scores
        data/processed/nrms_runs/M6_s{42,43,44}/valid_scores.npy; results/per_impression/{M3b_plus,M7d_nrms_emotion_fusion}__valid.parquet.
Writes: results/tables/rerank_equivalence_valid.json (max absolute score difference, identical scores, mean AUC recomputed vs saved).
Run:    python scripts/steps/11_04_rerank_equivalence.py
"""
import json

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src.ranking.behaviour_runs import load_context
from src.config import PROCESSED, RESULTS, TABLES
from src.ranking.emotion_rerank import PRESETS, emotion_rerank
from src.evaluation.evaluate import evaluate
from src.utils.provenance import run_info

MODELS = {"M3b_plus": "meaning_plus_emotion", "M7d_nrms_emotion_fusion": "neural_plus_emotion"}
SEEDS = [42, 43, 44]                                      # the M7d seed order of the frozen alphas


def saved(ctx, name, folder="scores"):
    """A saved validation file aligned to the harness rows (scores) or impressions (per_impression)."""
    t = pd.read_parquet(RESULTS / folder / f"{name}__valid.parquet")
    if folder == "per_impression":
        return t.set_index(t["imp_key"].astype(str))
    keys = ctx.truth[["imp_key", "news_id"]]
    t = t.astype({"imp_key": str, "news_id": str})
    return keys.merge(t, on=["imp_key", "news_id"], how="left", validate="one_to_one")["score"].to_numpy(np.float64)


def base_scores(ctx, model):
    """(k, rows) base scores: the saved M2 scores for M3b+, the three saved M6 seeds for M7d."""
    if model == "M3b_plus":
        return ctx.m2[None, :]
    return np.stack([np.load(PROCESSED / "nrms_runs" / f"M6_s{s}" / "valid_scores.npy").astype(np.float64) for s in SEEDS])


def recompute(ctx, model, imp_positions=None):
    """emotion_rerank per impression -> (row indices, recomputed scores). imp_positions: impressions to do (default all)."""
    vectors = ctx.vectors
    mean = vectors.mean(axis=0)
    base = base_scores(ctx, model)
    if base.shape[1] != len(ctx.truth):
        raise ValueError("base scores are not in harness order")
    known = [np.asarray(h, dtype=np.int64)[np.asarray(h) >= 0] for h in ctx.hist_rows]
    starts = np.flatnonzero(np.r_[True, ctx.imp_codes[1:] != ctx.imp_codes[:-1]])
    ends = np.r_[starts[1:], len(ctx.imp_codes)]
    todo = range(len(starts)) if imp_positions is None else imp_positions
    rows, out = [], []
    preset = PRESETS[MODELS[model]]
    for i in todo:
        a, b = starts[i], ends[i]
        hist = vectors[known[ctx.groups[a]]]
        r = emotion_rerank(base[:, a:b] if len(base) > 1 else base[0, a:b], vectors[ctx.item_idx[a:b]], hist, corpus_mean=mean, **preset)
        rows.append(np.arange(a, b))
        out.append(r.scores)
    return np.concatenate(rows), np.concatenate(out)


def check(ctx, model, imp_positions=None):
    """Compare recomputed and saved scores and per-impression AUC. -> dict."""
    rows, new = recompute(ctx, model, imp_positions)
    old = saved(ctx, model)[rows]
    diff = np.abs(new - old)
    truth = ctx.truth.iloc[rows].reset_index(drop=True)
    per, summ = evaluate(truth, truth[["imp_key", "news_id"]].assign(score=new))
    ref = saved(ctx, model, "per_impression").loc[per["imp_key"].astype(str), "auc"].to_numpy()
    mine = per["auc"].to_numpy()
    same_auc = bool(np.array_equal(mine, ref, equal_nan=True))
    return {"model": model, "preset": MODELS[model], "impressions": int(len(per)), "candidates": int(len(rows)),
            "max_abs_score_diff": float(diff.max()), "scores_bit_identical": int((diff == 0).sum()),
            "per_impression_auc_identical": same_auc, "mean_auc_recomputed": float(np.nanmean(mine)),
            "mean_auc_saved": float(np.nanmean(ref))}


def main():
    ctx = load_context("valid")
    out = [check(ctx, m) for m in MODELS]
    for r in out:
        print(r, flush=True)
        assert r["max_abs_score_diff"] <= 1e-9 and r["per_impression_auc_identical"], f"{r['model']}: not equivalent"
    doc = {"part": "valid (14 Nov); the test day is never read", "tolerance": 1e-9, "results": out, "run_info": run_info()}
    (TABLES / "rerank_equivalence_valid.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("wrote results/tables/rerank_equivalence_valid.json")


if __name__ == "__main__":
    main()
