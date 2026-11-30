"""Emotion re-ranking: re-order a ranker's candidate list by how well each article matches the reader's emotional reading history.

What it does. For ONE list (one page of candidates for one reader) it builds the reader's emotion profile from their history, scores each
candidate by its personal emotion match (cosine with the profile minus cosine with the catalogue average), scales the base scores and the
match within the list, and blends them with a small, capped emotion weight:

    base ranker -> emotion match -> capped blend -> re-ranked list
    final = (1 - weight) * scale(base) + weight * scale(match)        (several base seeds: the mean of one blend per seed)

It reproduces the project's Meaning + emotion (M3b+) and Neural + emotion (M7d) scores exactly with PRESETS (checked on every validation
impression: scripts/steps/11_04_rerank_equivalence.py, tests/integration/test_rerank_equivalence.py; D124-D125).

When to use it: content-based or neural rankers, little fresh click data, readers whose reading is emotionally consistent. When not to, or
test first: real-time systems that already use same-day clicks (our gain there was +0.0007 AUC, not significant), advertising (an
emotional mismatch may work better), and categories where it hurt (finance and sports for the meaning and neural pairs on validation;
music for the LightGBM pair on the test day). Guide: docs/guides/reranker.md.

Empty history: the profile is the catalogue average, so every match is 0 and the base order is kept (as in our models).
Stand-alone: numpy only, no project paths, no file I/O, no global state; copy this file into another project if needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

Weight = Union[float, Sequence[float]]

# The settings of the project's two final emotion models, as keyword arguments of emotion_rerank.
#   meaning_plus_emotion = M3b+ (frozen:M3b_plus:879ce8d778, D77): last 50 known history items, equal weights, emotion weight 0.2
#       (alpha 0.8) on min-max scaled Sentence-BERT scores.
#   neural_plus_emotion = M7d (frozen:M7d_nrms_emotion_fusion:d16a78c868, D106-D107): last 50 known history items, recency decay 0.9,
#       one emotion weight per NRMS seed 42 / 43 / 44 (alpha 0.75 / 0.80 / 0.80), mean of the three blends. Pass the three seed scores
#       as a (3, n) base_scores array in that seed order.
PRESETS = {
    "meaning_plus_emotion": {"weight": 0.2, "decay": None, "window": 50, "normalise": "minmax"},
    "neural_plus_emotion": {"weight": (0.25, 0.2, 0.2), "decay": 0.9, "window": 50, "normalise": "minmax"},
}


@dataclass(frozen=True)
class RerankResult:
    """scores: final score per candidate (input order). order / base_order: candidate indices best first, after / before the re-rank.
    rank_change: old rank - new rank per candidate (positive = moved up; sums to 0). match: personal emotion match per candidate.
    emotion_contribution: the part of each final score that comes from emotion. weight: the emotion weight(s) used."""
    scores: np.ndarray
    order: np.ndarray
    base_order: np.ndarray
    rank_change: np.ndarray
    match: np.ndarray
    emotion_contribution: np.ndarray
    weight: Union[float, tuple]


def _matrix(x, name: str, dims: Optional[int] = None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return np.empty((0, dims or 0), dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (items x emotions), got shape {a.shape}")
    if dims is not None and a.shape[1] != dims:
        raise ValueError(f"{name} has {a.shape[1]} emotions, expected {dims}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or inf")
    return a


def _vector(x, name: str, dims: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (dims,):
        raise ValueError(f"{name} must have shape ({dims},), got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or inf")
    return a


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine; a zero-length row gives 0 (the same steps as src.ranking.congruence.cosine_rows)."""
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    denom = na * nb
    return np.where(denom > 0, (a * b).sum(axis=1) / np.where(denom > 0, denom, 1.0), 0.0)


def _scale(x: np.ndarray, method: str) -> np.ndarray:
    """Scale one list: min-max to 0-1 (our models) or z-score; a constant list becomes 0."""
    if method == "minmax":
        low, high = x.min(), x.max()
        span = high - low
        return np.where(span > 0, (x - low) / np.where(span > 0, span, 1.0), 0.0)
    if method == "zscore":
        sd = x.std()
        return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
    raise ValueError(f"normalise must be 'minmax' or 'zscore', got {method!r}")


def build_profile(history_emotions, decay: Optional[float] = None, window: Optional[int] = 50, corpus_mean=None) -> np.ndarray:
    """The reader's emotion profile: weighted mean of the newest `window` history vectors (rows oldest -> newest), weight decay**k with
    k = 0 for the newest (decay None = equal weights). Empty history -> corpus_mean (required then)."""
    if decay is not None and not 0 < decay <= 1:
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    if window is not None and window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    h = _matrix(history_emotions, "history_emotions")
    if len(h) == 0:
        if corpus_mean is None:
            raise ValueError("empty history: pass corpus_mean (the catalogue's mean emotion vector) to use as the profile")
        mean = np.asarray(corpus_mean, dtype=np.float64)
        if mean.ndim != 1:
            raise ValueError(f"corpus_mean must be 1-D, got shape {mean.shape}")
        return _vector(mean, "corpus_mean", len(mean)).copy()
    if window is not None:
        h = h[-window:]
    w = (1.0 if decay is None else float(decay)) ** np.arange(len(h) - 1, -1, -1, dtype=np.float64)
    rows = np.zeros(len(h), dtype=np.int64)
    wsum = np.bincount(rows, weights=w, minlength=1)
    acc = np.stack([np.bincount(rows, weights=w * h[:, j], minlength=1) for j in range(h.shape[1])], 1)
    return (acc / wsum[:, None])[0]


def personal_match(candidate_emotions, profile, corpus_mean) -> np.ndarray:
    """cos(candidate, profile) - cos(candidate, corpus mean) per candidate: how much closer an article is to THIS reader than to the
    average article. 0 for every candidate when the profile is the corpus mean."""
    c = np.ascontiguousarray(_matrix(candidate_emotions, "candidate_emotions"))
    d = c.shape[1]
    p, m = _vector(profile, "profile", d), _vector(corpus_mean, "corpus_mean", d)
    if len(c) == 0:
        return np.empty(0, dtype=np.float64)
    return _cosine_rows(c, np.tile(p, (len(c), 1))) - _cosine_rows(c, np.broadcast_to(m, c.shape))


def _weights(weight: Weight, k: int, max_weight: float) -> tuple:
    if not 0 <= max_weight <= 1:
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight}")
    w = tuple(float(v) for v in (weight if np.ndim(weight) else [weight] * k))
    if len(w) != k:
        raise ValueError(f"{len(w)} weights for {k} base score rows")
    for v in w:
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"weight must be 0 or more, got {v}")
        if v > max_weight:
            raise ValueError(f"weight {v} is above the cap max_weight={max_weight}; the cap keeps emotion a small adjustment (ethics)")
    return w


def emotion_rerank(base_scores, candidate_emotions, history_emotions, *, weight: Weight = 0.2, max_weight: float = 0.3,
                   decay: Optional[float] = None, window: Optional[int] = 50, corpus_mean=None, normalise: str = "minmax",
                   seed: int = 42) -> RerankResult:
    """Re-rank one candidate list.

    base_scores: (n,) scores of the base ranker, or (k, n) for k seeds of it (then weight may give one value per seed and the final
        score is the mean of the k blends). candidate_emotions: (n, d) emotion vector per candidate (e.g. GoEmotions probabilities).
    history_emotions: (m, d) emotion vectors of the reader's past clicks, oldest -> newest; may be empty.
    weight: emotion weight in [0, max_weight]; 0 keeps the base order. decay / window: see build_profile.
    corpus_mean: the catalogue's mean emotion vector (our models used the mean over all articles). If None, the mean of this list's
        candidates is used instead, which is NOT what our models did.
    normalise: 'minmax' (our models) or 'zscore', within the list. seed: tie-break key, as in src/evaluation/evaluate.py (ties never keep log order).
    """
    c = _matrix(candidate_emotions, "candidate_emotions")
    base = np.asarray(base_scores, dtype=np.float64)
    if base.ndim not in (1, 2) or base.shape[-1] != len(c):
        raise ValueError(f"base_scores shape {base.shape} does not match {len(c)} candidates")
    if len(c) == 0:
        raise ValueError("no candidates")
    if not np.isfinite(base).all():
        raise ValueError("base_scores contains NaN or inf")
    seeds = base[None, :] if base.ndim == 1 else base
    w = _weights(weight, len(seeds), max_weight)
    mean = c.mean(axis=0) if corpus_mean is None else _vector(corpus_mean, "corpus_mean", c.shape[1])
    h = _matrix(history_emotions, "history_emotions", c.shape[1])
    match = personal_match(c, build_profile(h, decay, window, mean), mean)
    emo = _scale(match, normalise)
    fused, contrib, scaled_base = [], [], []
    for b, v in zip(seeds, w):
        alpha = 1.0 - v
        sb = _scale(b, normalise)
        fused.append(alpha * sb + (1.0 - alpha) * emo)
        contrib.append((1.0 - alpha) * emo)
        scaled_base.append(sb)
    if len(seeds) == 1:
        scores, contribution, base_view = fused[0], contrib[0], scaled_base[0]
    else:
        scores, contribution, base_view = np.mean(fused, axis=0), np.mean(contrib, axis=0), np.mean(scaled_base, axis=0)
    keys = np.random.default_rng(seed).random(len(c))
    order, base_order = np.lexsort((keys, -scores)), np.lexsort((keys, -base_view))
    new_rank, old_rank = np.empty(len(c), np.int64), np.empty(len(c), np.int64)
    new_rank[order], old_rank[base_order] = np.arange(len(c)), np.arange(len(c))
    return RerankResult(scores=scores, order=order, base_order=base_order, rank_change=old_rank - new_rank, match=match,
                        emotion_contribution=contribution, weight=w[0] if base.ndim == 1 else w)
