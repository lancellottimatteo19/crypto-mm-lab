"""Tests for raven.significance (Diebold-Mariano, BH) and raven.online (RLS)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven.online import rls_predict  # noqa: E402
from raven.significance import benjamini_hochberg, diebold_mariano  # noqa: E402


def test_dm_detects_a_better_forecast_and_not_a_copy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20000)
    y = 0.3 * x + rng.normal(size=20000)
    good = diebold_mariano(y, np.zeros_like(y), 0.3 * x, lags=10)
    assert good["dm_t"] > 5 and good["dm_p"] < 1e-6
    same = diebold_mariano(y, 0.3 * x, 0.3 * x + 1e-12, lags=10)
    assert abs(same["dm_t"]) < 3


def test_bh_matches_hand_computation():
    q = benjamini_hochberg([0.01, 0.04, 0.03, np.nan, 0.5])
    assert np.allclose(q[[0, 1, 2, 4]], [0.04, 0.0533333, 0.0533333, 0.5])
    assert np.isnan(q[3])


def test_rls_learns_a_planted_coefficient():
    rng = np.random.default_rng(2)
    n, h = 20000, 5
    X = rng.normal(size=(n, 2))
    y = 0.5 * X[:, 0] + rng.normal(size=n)
    p = rls_predict(X, y, np.ones(n, bool), h, half_life_s=5000, warmup=1000)
    late = slice(5000, None)
    assert np.corrcoef(p[late], 0.5 * X[late, 0])[0, 1] > 0.95


def test_rls_never_uses_a_label_before_it_is_known():
    """Changing y at second j must not change any prediction before second j + h + 1."""
    rng = np.random.default_rng(3)
    n, h, j = 3000, 5, 2000
    X, y = rng.normal(size=(n, 2)), rng.normal(size=n)
    a = rls_predict(X, y, np.ones(n, bool), h, 1000, warmup=500)
    y2 = y.copy()
    y2[j] += 100
    b = rls_predict(X, y2, np.ones(n, bool), h, 1000, warmup=500)
    assert np.array_equal(a[:j + h + 1], b[:j + h + 1], equal_nan=True)
    assert not np.allclose(a[j + h + 1:], b[j + h + 1:])


def test_rls_stays_stable_over_many_days_with_a_dead_input():
    """An input that stops moving must not make the online ridge blow up (wind-up)."""
    rng = np.random.default_rng(4)
    n = 12 * 86400 // 10                     # long run, coarse steps to keep the test quick
    X = rng.normal(size=(n, 3))
    X[n // 3:, 2] = 0.0                       # one input goes flat for the rest of the run
    y = 0.4 * X[:, 0] + rng.normal(size=n)
    p = rls_predict(X, y, np.ones(n, bool), 5, half_life_s=1440, warmup=1000)
    late = p[-20000:]
    assert np.all(np.isfinite(late)) and np.max(np.abs(late)) < 10
    assert np.corrcoef(late, 0.4 * X[-20000:, 0])[0, 1] > 0.9
