"""The reusable emotion re-ranker (src/ranking/emotion_rerank.py): its rules, its edge cases and the same arithmetic as the project's own
helpers, with small fakes. Equivalence with the saved models: tests/integration/test_rerank_equivalence.py."""
import numpy as np
import pytest

from src.ranking.behaviour import personal_match as project_match
from src.ranking.behaviour import window_profiles
from src.ranking.emotion_rerank import PRESETS, RerankResult, build_profile, emotion_rerank, personal_match
from src.ranking.fusion import fuse, minmax_within

RNG = np.random.default_rng(7)
C, H, M, B = RNG.random((6, 8)), RNG.random((9, 8)), RNG.random(8), RNG.random(6)


def toy():
    """Five articles over three emotions (joy, sadness, anger); the reader mostly clicked sad news."""
    cand = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.5, 0.2, 0.3]])
    hist = np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.1, 0.9, 0.0]])
    base = np.array([0.90, 0.85, 0.80, 0.70, 0.60])
    return base, cand, hist, np.array([0.4, 0.4, 0.2])


# ---------------------------------------------------------------------------------------------------------------- rules
def test_weight_zero_keeps_the_base_order():
    r = emotion_rerank(B, C, H, weight=0, corpus_mean=M)
    assert np.array_equal(r.order, r.base_order) and not r.rank_change.any() and not r.emotion_contribution.any()
    assert np.array_equal(r.base_order, np.argsort(-B))


def test_empty_history_gives_zero_match_and_keeps_the_base_order():
    for hist in ([], np.empty((0, 8))):
        r = emotion_rerank(B, C, hist, corpus_mean=M)
        assert np.array_equal(r.match, np.zeros(6)) and np.array_equal(r.order, r.base_order)
    with pytest.raises(ValueError, match="corpus_mean"):
        build_profile([], corpus_mean=None)


def test_the_cap_and_bad_weights_raise():
    for kwargs in ({"weight": 0.31}, {"weight": 0.5, "max_weight": 0.4}, {"weight": -0.1}, {"weight": 0.2, "max_weight": 1.5},
                   {"weight": (0.2, 0.2)}):
        with pytest.raises(ValueError):
            emotion_rerank(B, C, H, corpus_mean=M, **kwargs)
    assert emotion_rerank(B, C, H, weight=0.3, corpus_mean=M).weight == 0.3


def test_bad_inputs_raise_clear_errors():
    with pytest.raises(ValueError, match="NaN"):
        emotion_rerank(B, np.where(C > 0.9, np.nan, C), H, corpus_mean=M)
    with pytest.raises(ValueError, match="NaN"):
        emotion_rerank(B, C, np.where(H > 0.9, np.nan, H), corpus_mean=M)
    with pytest.raises(ValueError, match="NaN"):
        emotion_rerank(np.r_[B[:-1], np.nan], C, H, corpus_mean=M)
    with pytest.raises(ValueError, match="does not match"):
        emotion_rerank(B[:5], C, H, corpus_mean=M)
    with pytest.raises(ValueError, match="emotions"):
        emotion_rerank(B, C, H[:, :5], corpus_mean=M)
    with pytest.raises(ValueError, match="normalise"):
        emotion_rerank(B, C, H, corpus_mean=M, normalise="rank")


def test_one_candidate_and_constant_lists_do_not_crash():
    r = emotion_rerank([0.5], C[:1], H, corpus_mean=M)
    assert r.order.tolist() == [0] and r.scores.tolist() == [0.0]
    for norm in ("minmax", "zscore"):
        r = emotion_rerank(np.ones(6), C, H, corpus_mean=M, normalise=norm)
        assert np.isfinite(r.scores).all()
        same = emotion_rerank(B, np.tile(C[0], (6, 1)), H, corpus_mean=M, normalise=norm)    # every match equal
        assert np.array_equal(same.order, same.base_order)


def test_output_is_deterministic_and_rank_changes_add_up():
    a, b = emotion_rerank(B, C, H, corpus_mean=M), emotion_rerank(B, C, H, corpus_mean=M)
    assert isinstance(a, RerankResult)
    for f in ("scores", "order", "base_order", "rank_change", "match", "emotion_contribution"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    assert a.rank_change.sum() == 0 and sorted(a.order) == list(range(6))
    assert np.allclose(a.scores, (1 - 0.2) * minmax_within(np.zeros(6), B) + a.emotion_contribution)


def test_ties_are_broken_by_the_seeded_key_never_by_input_order():
    r1, r2 = emotion_rerank(np.zeros(6), C, [], corpus_mean=M, seed=1), emotion_rerank(np.zeros(6), C, [], corpus_mean=M, seed=2)
    keys = np.random.default_rng(1).random(6)
    assert np.array_equal(r1.order, np.lexsort((keys, np.zeros(6)))) and not np.array_equal(r1.order, r2.order)


def test_toy_example_moves_the_strongly_matching_article_up():
    base, cand, hist, mean = toy()
    r = emotion_rerank(base, cand, hist, corpus_mean=mean, weight=0.3)
    assert r.base_order.tolist() == [0, 1, 2, 3, 4]
    assert int(np.argmax(r.match)) == 2 and r.rank_change[2] > 0 and r.order[0] == 2


def test_several_seeds_average_one_blend_per_seed():
    base = RNG.random((3, 6))
    r = emotion_rerank(base, C, H, corpus_mean=M, **PRESETS["neural_plus_emotion"])
    prof = build_profile(H, 0.9, 50, M)
    e = minmax_within(np.zeros(6), personal_match(C, prof, M))
    want = np.mean([fuse(minmax_within(np.zeros(6), base[i]), e, a) for i, a in enumerate((0.75, 0.8, 0.8))], axis=0)
    assert np.array_equal(r.scores, want) and r.weight == (0.25, 0.2, 0.2)


# ------------------------------------------------------------------------------------- same arithmetic as the project helpers
@pytest.mark.parametrize("decay,window", [(1.0, 50), (0.9, 50), (0.9, 3)])
def test_profile_and_match_equal_the_project_helpers_bit_for_bit(decay, window):
    vectors = np.vstack([C, H])
    hist = [np.r_[np.arange(6, 15), -1]]                                  # -1 = an unknown history item, skipped
    prof, _ = window_profiles(hist, vectors, window, decay)
    mine = build_profile(H, None if decay == 1.0 else decay, window, vectors.mean(axis=0))
    assert np.array_equal(prof[0], mine)
    assert np.array_equal(project_match(np.zeros(6, int), np.arange(6), prof, vectors), personal_match(C, mine, vectors.mean(axis=0)))
