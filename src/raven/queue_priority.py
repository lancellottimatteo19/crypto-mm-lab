"""Conservative queue-position estimates from observable L2 depth and trades."""

from math import isfinite

import numpy as np
import pandas as pd


class QueuePriority:
    """Track only trade-driven progress at an order's visible price level."""

    def __init__(self, events, tick: float, *, depth_event: int, trade_event: int, buy_event: int):
        codes = events["ev"]
        kinds = codes & 0xFF
        is_buy = (codes & buy_event) != 0
        self.levels = {}
        self.trades = {}
        for kind, storage in ((depth_event, self.levels), (trade_event, self.trades)):
            mask = kinds == kind
            # A buy trade consumes the ask queue, and a sell trade the bid queue.
            side = is_buy[mask] if kind == depth_event else ~is_buy[mask]
            grouped = pd.DataFrame({
                "bid": side,
                "tick": np.rint(events["px"][mask] / tick).astype(np.int64),
                "time": events["local_ts"][mask],
                "qty": events["qty"][mask],
            }).groupby(["bid", "tick"], sort=False)
            for key, rows in grouped:
                time = rows["time"].to_numpy()
                qty = rows["qty"].to_numpy()
                storage[key] = (time, qty, time[qty <= 0]) if kind == depth_event else (
                    time, np.r_[0.0, np.cumsum(qty)])

    def ahead(self, bid: bool, price_tick: int, entry: int, now: int) -> float:
        """Return the estimated BTC ahead as of now, or infinity if unobservable."""
        key = (bid, price_tick)
        if entry > now or key not in self.levels:
            return np.inf
        times, sizes, gaps = self.levels[key]
        initial = np.searchsorted(times, entry, side="right") - 1
        if initial < 0 or sizes[initial] <= 0 or (
            np.searchsorted(gaps, now, side="right") > np.searchsorted(gaps, entry, side="right")
        ):
            return np.inf
        if key not in self.trades:
            return float(sizes[initial])
        trade_times, cumulative = self.trades[key]
        left, right = np.searchsorted(trade_times, [entry, now], side="right")
        # Depth decreases never get cancellation credit, avoiding double counting trades.
        return max(0.0, float(sizes[initial] - (cumulative[right] - cumulative[left])))


def retention_blockers(*, current: int, target: int | None, best: int, allowed: bool,
                       direction: int, forecast: float, ahead: float, size: float) -> tuple[str, ...]:
    """List each failing retention condition on a candidate cancellation."""
    known_queue = isfinite(ahead)
    checks = {
        "inventory_limit": allowed,
        "missing_target": target is not None,
        "away_from_touch": current == best,
        "not_one_tick": target is not None and abs(current - target) == 1,
        "adverse_signal": direction * forecast >= 0,
        "queue_unknown": known_queue,
        "too_much_ahead": not known_queue or ahead <= size,
    }
    return tuple(name for name, passed in checks.items() if not passed)

