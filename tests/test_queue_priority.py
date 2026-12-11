import numpy as np
import pytest

from raven.queue_priority import QueuePriority, retention_blockers


def test_priority_counts_only_received_aggressor_trades_after_entry():
    depth, trade, buy, sell = 1, 2, 256, 512
    data = np.array([
        (depth | buy, 1, 100.0, 0.008),
        (trade | sell, 2, 100.0, 0.004),  # At entry, do not claim priority.
        (depth | buy, 3, 100.0, 0.007),
        (trade | buy, 4, 100.0, 1.0),     # Other side.
        (trade | sell, 5, 100.0, 0.007),
        (depth | buy, 7, 100.0, 0.0),     # The tracked price disappears.
        (depth | buy, 8, 100.0, 0.01),
    ], dtype=[("ev", "i8"), ("local_ts", "i8"), ("px", "f8"), ("qty", "f8")])
    model = QueuePriority(data, 0.01, depth_event=depth, trade_event=trade, buy_event=buy)
    assert model.ahead(True, 10_000, 2, 4) == pytest.approx(0.008)
    assert model.ahead(True, 10_000, 2, 5) == pytest.approx(0.001)
    assert np.isinf(model.ahead(True, 10_000, 2, 8))
    assert model.ahead(True, 10_000, 8, 8) == pytest.approx(0.01)


@pytest.mark.parametrize("overrides, expected", [
    ({"allowed": False}, ("inventory_limit",)),
    ({"target": None}, ("missing_target", "not_one_tick")),
    ({"target": 98}, ("not_one_tick",)),
    ({"best": 101}, ("away_from_touch",)),
    ({"ahead": 0.002}, ("too_much_ahead",)),
    ({"ahead": np.inf}, ("queue_unknown",)),
    ({"forecast": -0.01}, ("adverse_signal",)),
    ({"direction": -1}, ("adverse_signal",)),
    ({"target": 98, "best": 101}, ("away_from_touch", "not_one_tick")),
])
def test_priority_does_not_override_repricing_or_risk_guard(overrides, expected):
    proposed = dict(current=100, target=99, best=100, allowed=True,
                    direction=1, forecast=0.1, ahead=0.001, size=0.001)
    assert not retention_blockers(**proposed)
    assert retention_blockers(**(proposed | overrides)) == expected
