"""Tests for the purged cross-validation in src/raven/model.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven.model import cross_validate, purged_folds  # noqa: E402


def test_no_label_overlap_and_embargo():
    t = np.arange(1000.0)                      # one sample per second
    h, look, emb = 30, 60, 60
    for train, test in purged_folds(t, 5, h, look, emb):
        t0, t1 = t[test[0]], t[test[-1]]
        tr = t[train]
        # no training label window [u, u+h] reaches the test block
        assert not np.any((tr + h >= t0) & (tr <= t1))
        # nothing right after the test block (label overlap, feature lookback, embargo)
        assert not np.any((tr > t1) & (tr <= t1 + h + max(look, emb)))
        assert len(np.intersect1d(train, test)) == 0


def test_ridge_finds_a_planted_signal():
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    df = pd.DataFrame({"t": np.arange(n) * 1_000_000, "x": x, "noise": rng.normal(size=n),
                       "y_5": 0.5 * x + rng.normal(size=n), "book_ok": True})
    res, _ = cross_validate(df, ["x", "noise"], "y_5", horizon_s=5)
    assert (res["r2_vs_zero"] > 0.1).all() and (res["ic"] > 0.3).all()
    assert (res["hit@0.0"] > 0.6).all()
