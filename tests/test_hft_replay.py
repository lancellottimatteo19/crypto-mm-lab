import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hftbacktest", minversion="2.4.4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_market_making as market
from raven.features import S
from raven.io import to_us


def test_sample_replays_both_hftbacktest_queues():
    start = to_us("2026-12-01T14:49:30Z")
    end = to_us("2026-12-01T14:50:59Z")
    predictions = pd.DataFrame({"t": np.arange(start, end, S), "horizon_s": 5, "gam": 0.0})
    rows = market.quote_replay(ROOT / "sample_data", predictions, start, end)
    assert rows.groupby("queue")["variant"].nunique().to_dict() == {"prudent": 4, "probabilistic": 4}
    assert (rows["fill_qty"] > 0).all()
    np.testing.assert_allclose(rows["net"], rows["gross"] - rows["fee_usdt"])


def test_comparison_requires_same_forecast_seconds(monkeypatch):
    monkeypatch.setattr(market, "load_window", lambda *args: (None, 60_000.0, 0.5, None))
    predictions = pd.DataFrame({"t": [120 * S], "horizon_s": [5], "gam": [1.0], "bybit": [np.nan]})
    with pytest.raises(ValueError, match="same replay seconds"):
        market.quote_replay(None, predictions, 120 * S, 121 * S, comparison_column="bybit")


def _accepted(times, valid, a, b, warmup_s=120):
    """The checks load_window applies to one window, on plain arrays."""
    first = np.searchsorted(times, a, side="right") - 1
    last = np.searchsorted(times, b, side="right")
    if first < 0 or not valid[first:last].all() or times[-1] < b:
        return False
    breaks = np.flatnonzero(~valid[:first])
    warm = int(breaks[-1]) + 1 if breaks.size else 0
    return times[warm] <= a - warmup_s * S


def test_segments_split_a_block_around_a_book_gap():
    from compare_hftbacktest import segments_from_validity
    start, end = 1_000 * S, 4_600 * S
    times = np.arange(start - 600 * S, end + 6 * S, S // 2)
    valid = np.ones(len(times), bool)
    gap = (times >= 2_000 * S) & (times < 2_300 * S)
    valid[gap] = False
    pieces = segments_from_validity(times, valid, start, end)
    assert pieces == [(start, 1_999 * S), (2_420 * S, end)]
    assert all(_accepted(times, valid, a, b) for a, b in pieces)
    assert segments_from_validity(times, np.ones(len(times), bool), start, end) == [(start, end)]


def test_segments_drop_pieces_shorter_than_the_minimum():
    from compare_hftbacktest import segments_from_validity
    start, end = 1_000 * S, 2_000 * S
    times = np.arange(start - 600 * S, end + 6 * S, S)
    valid = np.ones(len(times), bool)
    valid[(times >= 1_500 * S) & (times < 1_510 * S)] = False
    assert segments_from_validity(times, valid, start, end, min_s=600) == []
    pieces = segments_from_validity(times, valid, start, end, min_s=300)
    assert pieces == [(start, 1_499 * S), (1_630 * S, end)]
    assert all(_accepted(times, valid, a, b) for a, b in pieces)


def test_edge_does_not_reward_trading_less():
    pytest.importorskip("xgboost")     # needed by the research scripts only
    sys.path.insert(1, str(ROOT / "research"))
    from adverse_rules_test import block_edges, edges

    rows = pd.DataFrame({"variant": ["control_0", "control_6", "half", "idle", "middle"],
                         "btc": [4.0, 2.0, 1.0, 0.0, 3.0], "net_usdt": [-50.0, -20.0, -10.0, 0.0, -30.0]})
    rows = rows.assign(queue="prudent", period="C", start_us=0, markout_cash=0.0, markout_turnover=1.0)
    for table in (block_edges(rows), edges(rows)):
        edge = table.set_index("variant")["edge"]
        assert edge["half"] == pytest.approx(0.0)      # same loss per BTC as the widest control
        assert edge["idle"] == pytest.approx(0.0)
        assert edge["middle"] == pytest.approx(5.0)    # inside the range: plain interpolation


def test_selected_setting_matches_the_previous_one_with_its_parameters():
    start = to_us("2026-12-01T14:49:30Z")
    end = to_us("2026-12-01T14:50:59Z")
    predictions = pd.DataFrame({"t": np.arange(start, end, S), "horizon_s": 5, "gam": 1.0})
    setting = dict(multiplier=0.25, k=20.0, skew_bps=0.5, live_sigma=False)
    rows = market.quote_replay(ROOT / "sample_data", predictions, start, end, setting=setting, curve_widths=(0, 1.5))
    net = rows.set_index(["variant", "queue"])["net"]
    for new, old in (("as_selected", "as_with_drift"), ("control_0", "as_zero_drift"), ("control_1.5", "as_wider_zero_drift")):
        np.testing.assert_allclose(net[new], net[old])
