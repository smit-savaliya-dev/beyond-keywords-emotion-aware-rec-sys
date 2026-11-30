"""The reusable emotion re-ranker against the project: its PRESETS hold the frozen settings, it needs numpy only, and it reproduces the
saved Meaning + emotion (M3b+) and Neural + emotion (M7d) validation scores exactly (skipped without data/processed)."""
import importlib
import json
import sys

import numpy as np
import pytest

from src.config import PROCESSED, RESULTS, ROOT
from src.ranking.emotion_rerank import PRESETS


def test_presets_hold_the_frozen_settings():
    m3 = json.loads((RESULTS / "frozen" / "M3b_plus.json").read_text(encoding="utf-8"))["config"]
    m7 = json.loads((RESULTS / "frozen" / "M7d_nrms_emotion_fusion.json").read_text(encoding="utf-8"))["config"]
    p3, p7 = PRESETS["meaning_plus_emotion"], PRESETS["neural_plus_emotion"]
    assert m3["window"] == {"size": p3["window"], "decay": 1.0} and p3["decay"] is None and m3["alpha_by_tertile"] == {}
    assert 1.0 - p3["weight"] == m3["alpha_default"] and m3["blend_a"] == 1.0
    assert [1.0 - w for w in p7["weight"]] == [m7["alpha_per_seed"][str(s)] for s in m7["seeds"]] and m7["seeds"] == [42, 43, 44]
    assert "window_profiles(50, 0.9)" in m7["emotion_score"] and p7["window"] == 50 and p7["decay"] == 0.9


def test_the_module_needs_numpy_only():
    text = (ROOT / "src" / "ranking" / "emotion_rerank.py").read_text(encoding="utf-8")
    imports = [l for l in text.splitlines() if l.startswith(("import ", "from "))]
    assert all(l.split()[1] in ("__future__", "dataclasses", "typing", "numpy") for l in imports), imports


# ----------------------------------------------------------------------------------------- equivalence on saved validation scores
HAS_DATA = (PROCESSED / "behaviors.parquet").exists() and (RESULTS / "scores" / "M3b_plus__valid.parquet").exists() and \
    (PROCESSED / "nrms_runs" / "M6_s44" / "valid_scores.npy").exists()


@pytest.fixture(scope="module")
def valid_ctx():
    from src.ranking.behaviour_runs import load_context
    return load_context("valid")


@pytest.mark.skipif(not HAS_DATA, reason="needs data/processed and the saved validation scores")
@pytest.mark.parametrize("model", ["M3b_plus", "M7d_nrms_emotion_fusion"])
def test_presets_reproduce_the_saved_validation_scores_exactly(valid_ctx, model):
    """5,000 random validation impressions (seed 42); the full run over all 30,270 is scripts/steps/11_04_rerank_equivalence.py."""
    sys.path.insert(0, str(ROOT / "scripts" / "steps"))
    eq = importlib.import_module("11_04_rerank_equivalence")
    n_imps = int(valid_ctx.imp_codes.max()) + 1
    sample = np.sort(np.random.default_rng(42).choice(n_imps, 5000, replace=False))
    r = eq.check(valid_ctx, model, sample)
    assert r["impressions"] == 5000
    assert r["max_abs_score_diff"] <= 1e-9 and r["per_impression_auc_identical"]
    assert r["mean_auc_recomputed"] == r["mean_auc_saved"]
