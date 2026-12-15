"""Tests for src/raven/conformal.py on simulated errors."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven import conformal  # noqa: E402

S = 1_000_000


def test_static_covers_exchangeable_errors():
    rng = np.random.default_rng(0)
    q = conformal.static_quantile(np.abs(rng.normal(size=5000)), 0.1)
    assert abs((np.abs(rng.normal(size=50000)) <= q).mean() - 0.9) < 0.01


def test_aci_recovers_after_a_volatility_jump():
    rng = np.random.default_rng(1)
    cal = np.abs(rng.normal(size=5000))
    t = np.arange(40000) * S
    scores = np.abs(rng.normal(size=len(t))) * np.where(np.arange(len(t)) < 10000, 1, 3)
    static = (scores <= conformal.static_quantile(cal, 0.1))[10000:].mean()
    q, _ = conformal.aci_quantiles(t, scores, cal, 5, 0.1, 0.005)
    aci = (scores <= q)[10000:].mean()
    assert static < 0.5          # the fixed interval breaks after the jump
    assert abs(aci - 0.9) < 0.02  # ACI brings coverage back near target


def test_rolling_uses_only_known_scores():
    """Changing scores whose label arrives after t must not change q at t."""
    rng = np.random.default_rng(2)
    t = np.arange(2000) * S
    s = np.abs(rng.normal(size=len(t)))
    q1 = conformal.rolling_quantile(t, s, 5, 0.1, 600, 100)
    s2 = s.copy()
    s2[1500:] *= 100
    q2 = conformal.rolling_quantile(t, s2, 5, 0.1, 600, 100)
    assert np.allclose(q1[:1505], q2[:1505], equal_nan=True)
    assert not np.allclose(q1[1506:], q2[1506:])


def test_aci_uses_only_known_errors():
    rng = np.random.default_rng(3)
    t = np.arange(3000) * S
    s = np.abs(rng.normal(size=len(t)))
    cal = np.abs(rng.normal(size=1000))
    q1, _ = conformal.aci_quantiles(t, s, cal, 5, 0.1, 0.01)
    s2 = s.copy()
    s2[2000:] = 50
    q2, _ = conformal.aci_quantiles(t, s2, cal, 5, 0.1, 0.01)
    assert np.array_equal(q1[:2005], q2[:2005])
