import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven.flow import exponential_counts, trade_counts
from raven.as_calibration import ASQuotes, fill_score, fit_fill_curve


def test_trade_at_grid_is_observed_but_next_trade_is_not():
    trades = pd.DataFrame({"ts_local": [1_000_000, 1_000_001], "is_buyer_maker": [False, True]})
    counts = trade_counts(trades, np.array([1_000_000, 2_000_000]))
    assert counts.tolist() == [[1, 0], [0, 1]]
    assert exponential_counts(counts, 10.0)[0, 1] == 0


def test_fill_curve_accounts_for_censored_exposure():
    rows = np.array([[0, 2, 1], [0, 3, 0], [1, 2, 1], [1, 8, 0]])
    a, k = fit_fill_curve(rows)
    assert a == pytest.approx(0.2, rel=1e-5)
    assert k == pytest.approx(np.log(2), rel=1e-5)
    gain, expected = fill_score(rows, 2 / 15, a, k)
    assert gain > 0
    assert expected == pytest.approx(2)


def test_as_spread_scales_inventory_risk_with_order_size():
    quotes = ASQuotes(sigma=8, gamma=0.4, horizon_s=10, size=0.001, k=1)
    bid, ask = quotes(100, 0.01, 0)
    assert (bid + ask) / 2 == pytest.approx(97.44)
    assert (ask - bid) / 2 == pytest.approx(1.12780005)
