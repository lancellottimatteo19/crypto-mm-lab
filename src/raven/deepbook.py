"""Deep book quantities at a price level over time.

The 10-level book of raven.book covers well under 1 bps from the mid on BTCUSDT (ticks of
0.01 USDT). Quotes 1-5 bps away need deeper levels. Two facts make that possible:
  - REST snapshots hold 1000 levels per side (>= 24 bps spot, >= 20 bps perp in the first
    hours), every 10 minutes and at each reconnect;
  - depth diffs carry the NEW absolute quantity of every changed level, at any depth.
So the quantity at price P at time t is the most recent piece of information about P,
by Binance update id:
  - the last diff that changed P (its final update id u), or
  - the last snapshot (last update id L) whose price range covers P: P's quantity in it,
    or 0 if P is inside the range but absent.
Only messages with ts_local <= t are used. If neither exists, the quantity is unknown.
Times when the 10-level rebuild says the diff chain is broken (book_valid False) are
unknown too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TICK = 0.01


def _ticks(px: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(px, dtype=float) / TICK).astype(np.int64)


def _explode(df: pd.DataFrame, px_col: str, qty_col: str, side: int, id_col: str):
    if df.empty or px_col not in df:
        return [np.empty(0, np.int64)] * 3 + [np.empty(0)]
    lens = df[px_col].map(len).to_numpy()
    if lens.sum() == 0:
        return [np.empty(0, np.int64)] * 3 + [np.empty(0)]
    px = _ticks(np.concatenate(df[px_col].to_numpy()))
    qty = np.concatenate(df[qty_col].to_numpy()).astype(float)
    ts = np.repeat(df["ts_local"].to_numpy(), lens)
    uid = np.repeat(df[id_col].to_numpy(), lens)
    return side * 10**12 + px, ts, uid, qty


class LevelHistory:
    """Quantity at any (side, price) over time, from diffs + snapshots (one market)."""

    def __init__(self, diffs: pd.DataFrame, snaps: pd.DataFrame,
                 valid_ts: np.ndarray | None = None, valid: np.ndarray | None = None):
        parts = []
        for side, pc, qc in ((1, "bid_px", "bid_qty"), (2, "ask_px", "ask_qty")):
            k, t, u, q = _explode(diffs, pc, qc, side, "final_update_id")
            parts.append((k, t, u, q, np.zeros(len(k), bool)))
            k, t, u, q = _explode(snaps, pc, qc, side, "last_update_id")
            parts.append((k, t, u, q, np.ones(len(k), bool)))
        key = np.concatenate([p[0] for p in parts])
        ts = np.concatenate([p[1] for p in parts])
        uid = np.concatenate([p[2] for p in parts])
        qty = np.concatenate([p[3] for p in parts])
        is_snap = np.concatenate([p[4] for p in parts])
        order = np.lexsort((uid, ts, key))
        key, ts, uid, qty, is_snap = key[order], ts[order], uid[order], qty[order], is_snap[order]
        # drop snapshot entries already superseded: a diff for the same level with a higher
        # update id had arrived before the snapshot (taking the latest by time would be wrong)
        run_max = pd.Series(np.where(is_snap, -1, uid)).groupby(key).cummax().to_numpy()
        prev_max = np.r_[-1, run_max[:-1]]
        prev_max[np.r_[True, key[1:] != key[:-1]]] = -1
        keep = ~(is_snap & (prev_max > uid))
        self.key, self.ts, self.uid, self.qty = key[keep], ts[keep], uid[keep], qty[keep]
        # snapshot coverage: price range per side, to know that absent levels were empty
        self.snap_ts = snaps["ts_local"].to_numpy()
        self.snap_L = snaps["last_update_id"].to_numpy()
        self.snap_lo = {1: _ticks(snaps["bid_px"].map(lambda x: x[-1] if len(x) else np.nan)),
                        2: _ticks(snaps["ask_px"].map(lambda x: x[0] if len(x) else np.nan))}
        self.snap_hi = {1: _ticks(snaps["bid_px"].map(lambda x: x[0] if len(x) else np.nan)),
                        2: _ticks(snaps["ask_px"].map(lambda x: x[-1] if len(x) else np.nan))}
        self.valid_ts, self.valid = valid_ts, valid

    def _block(self, k: int):
        lo = np.searchsorted(self.key, k, side="left")
        hi = np.searchsorted(self.key, k, side="right")
        return lo, hi

    def is_valid(self, t: int) -> bool:
        if self.valid_ts is None:
            return True
        i = np.searchsorted(self.valid_ts, t, side="right") - 1
        return bool(i >= 0 and self.valid[i])

    def qty_at(self, side: str, price: float, t: int) -> float:
        """Visible quantity at `price` as of arrival time t (NaN if unknown)."""
        if not self.is_valid(t):
            return np.nan
        s = 1 if side == "buy" else 2
        p = int(round(price / TICK))
        lo, hi = self._block(s * 10**12 + p)
        j = lo + np.searchsorted(self.ts[lo:hi], t, side="right") - 1
        last_u, last_q = (self.uid[j], self.qty[j]) if j >= lo else (-1, np.nan)
        # newest snapshot already received that covers p
        n = np.searchsorted(self.snap_ts, t, side="right")
        for i in range(n - 1, -1, -1):
            if self.snap_lo[s][i] <= p <= self.snap_hi[s][i]:
                if self.snap_L[i] > last_u:
                    return 0.0                    # covered, newer, and p absent -> empty
                break
        return float(last_q)

    def updates(self, side: str, price: float, t_from: int, t_to: int):
        """(ts, qty) of level updates at `price` with t_from < ts <= t_to."""
        s = 1 if side == "buy" else 2
        lo, hi = self._block(s * 10**12 + int(round(price / TICK)))
        a = lo + np.searchsorted(self.ts[lo:hi], t_from, side="right")
        b = lo + np.searchsorted(self.ts[lo:hi], t_to, side="right")
        return self.ts[a:b], self.qty[a:b]
